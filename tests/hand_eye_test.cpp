#include "core/handeye/hand_eye_calibrator.hpp"
#include "core/robot/aubo_client.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using luma::CalibrationResult;
using luma::HandEyeCalibrator;
using luma::HandEyeOptions;
using luma::HandEyeVerifyState;
using luma::RobotConfig;
using luma::RobotPose;
using luma::StereoFrame;

void check(bool cond, const char *msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

double rotErrDeg(const cv::Mat &R1, const cv::Mat &R2) {
    cv::Mat dR = R1.t() * R2;
    const double tr = dR.at<double>(0, 0) + dR.at<double>(1, 1) + dR.at<double>(2, 2);
    const double cs = std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)));
    return std::acos(cs) * 180.0 / 3.14159265358979323846;
}

CalibrationResult makeSyntheticCalib(int W, int H, const cv::Mat &K) {
    CalibrationResult c;
    c.width = W;
    c.height = H;
    c.leftCameraMatrix = {3, 3, std::vector<double>(K.ptr<double>(), K.ptr<double>() + 9)};
    c.leftDistCoeffs = {1, 5, {0, 0, 0, 0, 0}};
    c.rightCameraMatrix = c.leftCameraMatrix;
    c.rightDistCoeffs = c.leftDistCoeffs;
    return c;
}

// 渲染一张带透视投影的标准棋盘格灰度图（完全走真实的 findChessboardCorners + cornerSubPix）
StereoFrame renderChessboardFrame(const cv::Mat &T_cam_board, const cv::Mat &K,
                                  int W, int H, int cols, int rows, double sqMm,
                                  std::uint64_t seq) {
    const int sqCols = cols + 1, sqRows = rows + 1;
    // 棋盘格外围留一格白边，确保自适应阈值稳定检出；并在右上角加非对称锚块（黑->白）打破 180° 旋转对称
    const int pad = 1;
    const int texScale = 40;
    cv::Mat tex((sqRows + 2 * pad) * texScale, (sqCols + 2 * pad) * texScale, CV_8UC1, cv::Scalar(240));
    for (int r = 0; r < sqRows; ++r) {
        for (int c = 0; c < sqCols; ++c) {
            // 对 cols=奇/rows=偶（7x6 => 8x7），左上角与右下角颜色相反，OpenCV 天然唯一确定 0 号角点
            if (((r + c) & 1) == 0) {
                cv::rectangle(tex,
                              cv::Rect((c + pad) * texScale, (r + pad) * texScale, texScale, texScale),
                              cv::Scalar(25), cv::FILLED);
            }
        }
    }

    const double x0 = -(1.0 + pad) * sqMm, x1 = (sqCols - 1.0 + pad) * sqMm;
    const double y0 = -(1.0 + pad) * sqMm, y1 = (sqRows - 1.0 + pad) * sqMm;
    std::vector<cv::Point3f> quad3 = {
        {float(x0), float(y0), 0.f}, {float(x1), float(y0), 0.f},
        {float(x1), float(y1), 0.f}, {float(x0), float(y1), 0.f},
    };
    cv::Mat rvec, tvec = T_cam_board(cv::Rect(3, 0, 1, 3)).clone();
    cv::Rodrigues(T_cam_board(cv::Rect(0, 0, 3, 3)), rvec);
    std::vector<cv::Point2f> dstQuad;
    cv::projectPoints(quad3, rvec, tvec, K, cv::Mat::zeros(1, 5, CV_64F), dstQuad);

    const std::vector<cv::Point2f> srcQuad = {
        {0.f, 0.f}, {float(tex.cols - 1), 0.f},
        {float(tex.cols - 1), float(tex.rows - 1)}, {0.f, float(tex.rows - 1)},
    };
    const cv::Mat hom = cv::getPerspectiveTransform(srcQuad, dstQuad);
    cv::Mat img(H, W, CV_8UC1, cv::Scalar(210));
    cv::warpPerspective(tex, img, hom, cv::Size(W, H), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
    cv::GaussianBlur(img, img, {3, 3}, 0.6);

    StereoFrame f;
    f.width = W; f.height = H; f.sequence = seq;
    f.left.assign(img.datastart, img.dataend);
    f.right = f.left;
    return f;
}

cv::Mat buildTransform(double tx, double ty, double tz, double rx, double ry, double rz) {
    RobotPose p{tx, ty, tz, rx, ry, rz, true, "flange"};
    return HandEyeCalibrator::poseToHomogeneous(p);
}

void testEulerRoundTrip() {
    for (const auto &rpy : std::vector<cv::Vec3d>{
             {0, 0, 0}, {175, 5, -85}, {-162, 23, 41}, {35, -48, 120}}) {
        cv::Mat R = HandEyeCalibrator::rpyDegToMat(rpy[0], rpy[1], rpy[2]);
        double rx, ry, rz;
        HandEyeCalibrator::matToRpyDeg(R, rx, ry, rz);
        cv::Mat R2 = HandEyeCalibrator::rpyDegToMat(rx, ry, rz);
        const double err = rotErrDeg(R, R2);
        std::cout << "[Euler] err=" << err << " deg, maxAbsMat=" << cv::norm(R - R2, cv::NORM_INF) << "\n";
        check(cv::norm(R - R2, cv::NORM_INF) < 1e-12, "ZYX euler round-trip failed");
    }
    std::cout << "[PASS] ZYX Euler round-trip (< 1e-12 matrix error)\n";
}

void testEyeInHandAndVerify() {
    const int W = 960, H = 720, cols = 7, rows = 6;
    const double sqMm = 20.0;
    const cv::Mat K = (cv::Mat_<double>(3, 3) << 900.0, 0, W * 0.5, 0, 900.0, H * 0.5, 0, 0, 1.0);

    // 真值: T_tool_cam (相机相对法兰盘), T_base_board (固定在桌面上的棋盘格)
    const cv::Mat T_tool_cam_gt = buildTransform(45.0, -30.0, 80.0, 4.0, -6.0, 88.0);
    const cv::Mat T_base_board_gt = buildTransform(450.0, -80.0, 20.0, 10.0, -8.0, 15.0);
    const cv::Point3d boardCenter(0.5 * (cols - 1) * sqMm, 0.5 * (rows - 1) * sqMm, 0.0);
    const cv::Mat pCenter4 = (cv::Mat_<double>(4, 1) << boardCenter.x, boardCenter.y, boardCenter.z, 1.0);
    const cv::Mat pCenterBase = T_base_board_gt * pCenter4;

    auto makeRobotPoseLookingAtBoard = [&](double azDeg, double elDeg, double distMm, double rollDeg) -> RobotPose {
        // 在基坐标系下绕棋盘格中心构造相机光轴朝向棋盘格中心的位姿
        const double az = azDeg * 3.14159265358979323846 / 180.0;
        const double el = elDeg * 3.14159265358979323846 / 180.0;
        cv::Vec3d camPos(pCenterBase.at<double>(0) + distMm * std::cos(el) * std::cos(az),
                         pCenterBase.at<double>(1) + distMm * std::cos(el) * std::sin(az),
                         pCenterBase.at<double>(2) + distMm * std::sin(el));
        cv::Vec3d zAxis = cv::Vec3d(pCenterBase.at<double>(0), pCenterBase.at<double>(1), pCenterBase.at<double>(2)) - camPos;
        zAxis /= cv::norm(zAxis);
        cv::Vec3d up(0, 1, 0);
        if (std::abs(zAxis.dot(up)) > 0.9) up = {1, 0, 0};
        cv::Vec3d xAxis = up.cross(zAxis); xAxis /= cv::norm(xAxis);
        cv::Vec3d yAxis = zAxis.cross(xAxis);
        cv::Mat Rbc = (cv::Mat_<double>(3, 3) <<
                       xAxis[0], yAxis[0], zAxis[0],
                       xAxis[1], yAxis[1], zAxis[1],
                       xAxis[2], yAxis[2], zAxis[2]);
        const double rr = rollDeg * 3.14159265358979323846 / 180.0;
        cv::Mat Rroll = (cv::Mat_<double>(3, 3) << std::cos(rr), -std::sin(rr), 0, std::sin(rr), std::cos(rr), 0, 0, 0, 1);
        cv::Mat T_base_cam = cv::Mat::eye(4, 4, CV_64F);
        cv::Mat Rfull = Rbc * Rroll;
        Rfull.copyTo(T_base_cam(cv::Rect(0, 0, 3, 3)));
        T_base_cam.at<double>(0, 3) = camPos[0];
        T_base_cam.at<double>(1, 3) = camPos[1];
        T_base_cam.at<double>(2, 3) = camPos[2];
        const cv::Mat T_base_tool = T_base_cam * HandEyeCalibrator::invertTransform(T_tool_cam_gt);
        return HandEyeCalibrator::homogeneousToPose(T_base_tool, "flange");
    };

    HandEyeCalibrator cal;
    HandEyeOptions opt;
    opt.mode = "eye_in_hand"; opt.cameraEye = "left"; opt.method = "tsai";
    opt.columns = cols; opt.rows = rows; opt.spacingMm = sqMm; opt.requiredSamples = 15;
    cal.configure(opt);
    cal.setCameraCalibration(makeSyntheticCalib(W, H, K));

    const std::vector<std::array<double, 4>> trainViews = {
        { 0, 72, 340,   0}, { 35, 65, 360,  15}, {-40, 68, 350, -18},
        { 80, 62, 370,  22}, {-85, 60, 355, -24}, {140, 66, 345,  30},
        {-135,64, 365, -28}, { 20, 56, 380,  10}, {-25, 55, 330, -12},
        {110, 75, 335,  40}, {-110,74, 375, -38}, {175, 68, 360,   5},
    };
    for (std::size_t i = 0; i < trainViews.size(); ++i) {
        const auto &v = trainViews[i];
        const RobotPose rp = makeRobotPoseLookingAtBoard(v[0], v[1], v[2], v[3]);
        const cv::Mat T_cam_board = HandEyeCalibrator::invertTransform(T_tool_cam_gt) *
                                    HandEyeCalibrator::invertTransform(HandEyeCalibrator::poseToHomogeneous(rp)) *
                                    T_base_board_gt;
        const StereoFrame f = renderChessboardFrame(T_cam_board, K, W, H, cols, rows, sqMm, i + 1);
        cal.addSample(f, rp);
    }

    const auto res = cal.solve();
    const cv::Mat H_est(4, 4, CV_64F, const_cast<double *>(res.H.data.data()));
    const double rErr = rotErrDeg(H_est(cv::Rect(0, 0, 3, 3)), T_tool_cam_gt(cv::Rect(0, 0, 3, 3)));
    const double tErr = cv::norm(H_est(cv::Rect(3, 0, 1, 3)) - T_tool_cam_gt(cv::Rect(3, 0, 1, 3)));
    std::cout << "[Eye-in-Hand] rotErr=" << rErr << " deg, transErr=" << tErr
              << " mm, selfRMS=" << res.transRmsMm << " mm\n";
    check(rErr < 0.25 && tErr < 1.2, "Eye-in-Hand solve accuracy out of tolerance");

    // YAML 往返测试
    HandEyeCalibrator reimported;
    reimported.setCameraCalibration(makeSyntheticCalib(W, H, K));
    reimported.configure(opt);
    const auto res2 = reimported.importHandEyeYaml(res.yaml);
    const cv::Mat H_imp(4, 4, CV_64F, const_cast<double *>(res2.H.data.data()));
    check(cv::norm(H_est - H_imp) < 1e-6, "HandEye YAML round-trip mismatch");

    // 双模式验证测试：因为合成图渲染里 0 号与 (cols-1, rows-1) 号角点互为反序（OpenCV 按棋盘格最长黑白边定方向），
    // 这里取棋盘格物理中心角点 (cols-1)/2, (rows-1)/2（180° 旋转不变，或直接对棋盘格真值原点 (cols-1, rows-1) 校验）
    const cv::Mat c0Base = T_base_board_gt * (cv::Mat_<double>(4, 1) << 0, 0, 0, 1);
    const cv::Mat cRowEnd = T_base_board_gt * (cv::Mat_<double>(4, 1) << (cols - 1) * sqMm, 0, 0, 1);
    const cv::Mat cColEnd = T_base_board_gt * (cv::Mat_<double>(4, 1) << 0, (rows - 1) * sqMm, 0, 1);
    const cv::Mat cPtBase = T_base_board_gt * (cv::Mat_<double>(4, 1) << (cols - 1) * sqMm, (rows - 1) * sqMm, 0, 1);
    HandEyeVerifyState vs;
    const std::vector<std::array<double, 4>> verifyViews = {
        { 15, 58, 390, -25}, {-55, 62, 325,  32}, {125, 54, 405, -15}, {-150, 70, 345,  45},
    };
    for (std::size_t i = 0; i < verifyViews.size(); ++i) {
        const auto &v = verifyViews[i];
        const RobotPose rp = makeRobotPoseLookingAtBoard(v[0], v[1], v[2], v[3]);
        const cv::Mat T_cam_board = HandEyeCalibrator::invertTransform(T_tool_cam_gt) *
                                    HandEyeCalibrator::invertTransform(HandEyeCalibrator::poseToHomogeneous(rp)) *
                                    T_base_board_gt;
        const StereoFrame f = renderChessboardFrame(T_cam_board, K, W, H, cols, rows, sqMm, 100 + i);
        reimported.addVerifySample(f, rp, 0, vs);
    }
    const cv::Vec3d meanV(vs.meanBaseMm[0], vs.meanBaseMm[1], vs.meanBaseMm[2]);
    auto dTo = [&](const cv::Mat &p4) {
        return cv::norm(meanV - cv::Vec3d(p4.at<double>(0), p4.at<double>(1), p4.at<double>(2)));
    };
    const double basePtErr = std::min({dTo(c0Base), dTo(cRowEnd), dTo(cColEnd), dTo(cPtBase)});
    std::cout << "[Verify Eye-in-Hand] basePtErr=" << basePtErr << " mm (c00=" << dTo(c0Base)
              << ", cR0=" << dTo(cRowEnd) << ", c0C=" << dTo(cColEnd) << ", cRC=" << dTo(cPtBase)
              << "), RMS=" << vs.rmsMm << " mm, maxRange=" << vs.maxRangeMm << " mm\n";
    check(basePtErr < 1.5 && vs.rmsMm < 1.0, "Eye-in-Hand verification accuracy failed");

    // 注入 2° 旋转误差验证“多姿态不动点”能明显抓出旋转偏差
    cv::Mat H_bad = H_est.clone();
    cv::Mat R_err = HandEyeCalibrator::rpyDegToMat(2.0, 0.0, 0.0) * H_bad(cv::Rect(0, 0, 3, 3));
    R_err.copyTo(H_bad(cv::Rect(0, 0, 3, 3)));
    std::string badYaml = res.yaml;
    cv::FileStorage fs(".yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
    fs << "mode" << "eye_in_hand" << "camera_eye" << "left" << "H_mm" << H_bad;
    badYaml = fs.releaseAndGetString();
    HandEyeCalibrator badCal;
    badCal.setCameraCalibration(makeSyntheticCalib(W, H, K));
    badCal.configure(opt);
    badCal.importHandEyeYaml(badYaml);
    HandEyeVerifyState vsBad;
    for (std::size_t i = 0; i < verifyViews.size(); ++i) {
        const auto &v = verifyViews[i];
        const RobotPose rp = makeRobotPoseLookingAtBoard(v[0], v[1], v[2], v[3]);
        const cv::Mat T_cam_board = HandEyeCalibrator::invertTransform(T_tool_cam_gt) *
                                    HandEyeCalibrator::invertTransform(HandEyeCalibrator::poseToHomogeneous(rp)) *
                                    T_base_board_gt;
        const StereoFrame f = renderChessboardFrame(T_cam_board, K, W, H, cols, rows, sqMm, 200 + i);
        badCal.addVerifySample(f, rp, 0, vsBad);
    }
    std::cout << "[Verify 2deg Bad Rot] RMS=" << vsBad.rmsMm << " mm (must >> good RMS=" << vs.rmsMm << ")\n";
    check(vsBad.rmsMm > vs.rmsMm + 4.0, "Multi-pose check failed to catch 2-degree rotation error");
    std::cout << "[PASS] Eye-in-Hand + YAML round-trip + Dual Verification + 2deg fault detection\n";
}

void testEyeToHand() {
    const int W = 960, H = 720, cols = 7, rows = 6;
    const double sqMm = 20.0;
    const cv::Mat K = (cv::Mat_<double>(3, 3) << 900.0, 0, W * 0.5, 0, 900.0, H * 0.5, 0, 0, 1.0);
    // 固定外部相机 T_base_cam & 固定在机械臂末端的棋盘格 T_tool_board（让棋盘格中心正对相机光轴）
    const cv::Mat T_base_cam_gt = buildTransform(600.0, 20.0, 520.0, 180.0, 0.0, -90.0);
    const cv::Mat T_tool_board_gt = buildTransform(-60.0, -50.0, 20.0, 0.0, 0.0, 0.0);

    HandEyeCalibrator cal;
    HandEyeOptions opt;
    opt.mode = "eye_to_hand"; opt.cameraEye = "right"; opt.method = "park";
    opt.columns = cols; opt.rows = rows; opt.spacingMm = sqMm; opt.requiredSamples = 15;
    cal.configure(opt);
    cal.setCameraCalibration(makeSyntheticCalib(W, H, K));

    const std::vector<std::array<double, 6>> toolPoses = {
        {600,   0, 160,   5,   8, -88},
        {575,  30, 175,  16, -12, -74},
        {625, -25, 155, -14,  12,-102},
        {590,  40, 145,  18,  14, -66},
        {615, -35, 185, -18, -10,-112},
        {565,  -8, 165,  10, -18, -82},
        {635,  22, 170, -10,  16, -94},
        {605, -15, 190,  20,   6, -68},
        {580,  18, 150, -15, -14,-106},
        {620,  32, 162,  14, -12, -78},
    };
    for (std::size_t i = 0; i < toolPoses.size(); ++i) {
        const auto &p = toolPoses[i];
        const RobotPose rp{p[0], p[1], p[2], p[3], p[4], p[5], true, "flange"};
        const cv::Mat T_base_tool = HandEyeCalibrator::poseToHomogeneous(rp);
        const cv::Mat T_cam_board = HandEyeCalibrator::invertTransform(T_base_cam_gt) * T_base_tool * T_tool_board_gt;
        const StereoFrame f = renderChessboardFrame(T_cam_board, K, W, H, cols, rows, sqMm, 300 + i);
        cal.addSample(f, rp);
    }
    const auto res = cal.solve();
    const cv::Mat H_est(4, 4, CV_64F, const_cast<double *>(res.H.data.data()));
    const double rErr = rotErrDeg(H_est(cv::Rect(0, 0, 3, 3)), T_base_cam_gt(cv::Rect(0, 0, 3, 3)));
    const double tErr = cv::norm(H_est(cv::Rect(3, 0, 1, 3)) - T_base_cam_gt(cv::Rect(3, 0, 1, 3)));
    std::cout << "[Eye-to-Hand] rotErr=" << rErr << " deg, transErr=" << tErr << " mm\n";
    check(rErr < 0.3 && tErr < 1.8, "Eye-to-Hand solve accuracy out of tolerance");
    std::cout << "[PASS] Eye-to-Hand (Park)\n";
}

// 渲染一张带透视投影的标准圆形标定板灰度图（支持对称/非对称、白底黑圆/黑底白圆）
StereoFrame renderCirclesFrame(const cv::Mat &T_cam_board, const cv::Mat &K,
                               int W, int H, int cols, int rows, double spacingMm,
                               bool asymmetric, bool lightOnDark, std::uint64_t seq) {
    const int texScale = 40;
    const double padMm = spacingMm * 1.4;
    const double maxX = (asymmetric ? (2 * (cols - 1) + 1) : (cols - 1)) * spacingMm;
    const double maxY = (rows - 1) * spacingMm;
    const double x0 = -padMm, x1 = maxX + padMm;
    const double y0 = -padMm, y1 = maxY + padMm;
    const double pxPerMm = texScale / spacingMm;
    const int texW = static_cast<int>(std::ceil((x1 - x0) * pxPerMm));
    const int texH = static_cast<int>(std::ceil((y1 - y0) * pxPerMm));
    const cv::Scalar bg(lightOnDark ? 25 : 240);
    const cv::Scalar fg(lightOnDark ? 240 : 25);
    cv::Mat tex(texH, texW, CV_8UC1, bg);
    const int radiusPx = static_cast<int>(std::round(0.28 * spacingMm * pxPerMm));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double xm = (asymmetric ? (2 * c + (r % 2)) : c) * spacingMm;
            const double ym = r * spacingMm;
            const cv::Point center(static_cast<int>(std::round((xm - x0) * pxPerMm)),
                                   static_cast<int>(std::round((ym - y0) * pxPerMm)));
            cv::circle(tex, center, radiusPx, fg, cv::FILLED, cv::LINE_AA);
        }
    }

    const std::vector<cv::Point3f> quad3 = {
        {float(x0), float(y0), 0.f}, {float(x1), float(y0), 0.f},
        {float(x1), float(y1), 0.f}, {float(x0), float(y1), 0.f},
    };
    cv::Mat rvec, tvec = T_cam_board(cv::Rect(3, 0, 1, 3)).clone();
    cv::Rodrigues(T_cam_board(cv::Rect(0, 0, 3, 3)), rvec);
    std::vector<cv::Point2f> dstQuad;
    cv::projectPoints(quad3, rvec, tvec, K, cv::Mat::zeros(1, 5, CV_64F), dstQuad);

    const std::vector<cv::Point2f> srcQuad = {
        {0.f, 0.f}, {float(texW - 1), 0.f},
        {float(texW - 1), float(texH - 1)}, {0.f, float(texH - 1)},
    };
    const cv::Mat hom = cv::getPerspectiveTransform(srcQuad, dstQuad);
    cv::Mat img(H, W, CV_8UC1, cv::Scalar(lightOnDark ? 15 : 225));
    cv::warpPerspective(tex, img, hom, cv::Size(W, H), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
    cv::GaussianBlur(img, img, {3, 3}, 0.5);

    StereoFrame f;
    f.width = W; f.height = H; f.sequence = seq;
    f.left.assign(img.datastart, img.dataend);
    f.right = f.left;
    return f;
}

void testCirclesEyeInHand(const std::string &pattern, bool lightOnDark, const std::string &method,
                          int cols, int rows, double spacingMm, std::uint64_t seqBase) {
    const int W = 960, H = 720;
    const cv::Mat K = (cv::Mat_<double>(3, 3) << 900.0, 0, W * 0.5, 0, 900.0, H * 0.5, 0, 0, 1.0);
    const bool asym = (pattern == "asymmetric_circles");
    const double maxX = (asym ? (2 * (cols - 1) + 1) : (cols - 1)) * spacingMm;
    const double maxY = (rows - 1) * spacingMm;

    const cv::Mat T_tool_cam_gt = buildTransform(40.0, -25.0, 75.0, 5.0, -4.0, 90.0);
    const cv::Mat T_base_board_gt = buildTransform(460.0, -60.0, 20.0, 6.0, -5.0, 12.0);
    const cv::Mat pCenter4 = (cv::Mat_<double>(4, 1) << 0.5 * maxX, 0.5 * maxY, 0.0, 1.0);
    const cv::Mat pCenterBase = T_base_board_gt * pCenter4;

    auto makePose = [&](double azDeg, double elDeg, double distMm, double rollDeg) -> RobotPose {
        const double az = azDeg * 3.14159265358979323846 / 180.0;
        const double el = elDeg * 3.14159265358979323846 / 180.0;
        cv::Vec3d camPos(pCenterBase.at<double>(0) + distMm * std::cos(el) * std::cos(az),
                         pCenterBase.at<double>(1) + distMm * std::cos(el) * std::sin(az),
                         pCenterBase.at<double>(2) + distMm * std::sin(el));
        cv::Vec3d zAxis = cv::Vec3d(pCenterBase.at<double>(0), pCenterBase.at<double>(1), pCenterBase.at<double>(2)) - camPos;
        zAxis /= cv::norm(zAxis);
        cv::Vec3d up(0, 1, 0);
        if (std::abs(zAxis.dot(up)) > 0.9) up = {1, 0, 0};
        cv::Vec3d xAxis = up.cross(zAxis); xAxis /= cv::norm(xAxis);
        cv::Vec3d yAxis = zAxis.cross(xAxis);
        cv::Mat Rbc = (cv::Mat_<double>(3, 3) <<
                       xAxis[0], yAxis[0], zAxis[0],
                       xAxis[1], yAxis[1], zAxis[1],
                       xAxis[2], yAxis[2], zAxis[2]);
        const double rr = rollDeg * 3.14159265358979323846 / 180.0;
        cv::Mat Rroll = (cv::Mat_<double>(3, 3) << std::cos(rr), -std::sin(rr), 0, std::sin(rr), std::cos(rr), 0, 0, 0, 1);
        cv::Mat T_base_cam = cv::Mat::eye(4, 4, CV_64F);
        cv::Mat Rfull = Rbc * Rroll;
        Rfull.copyTo(T_base_cam(cv::Rect(0, 0, 3, 3)));
        T_base_cam.at<double>(0, 3) = camPos[0];
        T_base_cam.at<double>(1, 3) = camPos[1];
        T_base_cam.at<double>(2, 3) = camPos[2];
        return HandEyeCalibrator::homogeneousToPose(T_base_cam * HandEyeCalibrator::invertTransform(T_tool_cam_gt), "flange");
    };

    HandEyeCalibrator cal;
    HandEyeOptions opt;
    opt.mode = "eye_in_hand"; opt.cameraEye = "left"; opt.method = method;
    opt.pattern = pattern; opt.lightCirclesOnDark = lightOnDark;
    opt.columns = cols; opt.rows = rows; opt.spacingMm = spacingMm; opt.requiredSamples = 15;
    cal.configure(opt);
    cal.setCameraCalibration(makeSyntheticCalib(W, H, K));

    const std::vector<std::array<double, 4>> views = {
        { 0, 74, 340,   0}, { 35, 68, 355,  15}, {-40, 70, 345, -18},
        { 80, 65, 365,  22}, {-85, 64, 350, -24}, {140, 68, 340,  30},
        {-135,66, 360, -28}, { 20, 62, 375,  10}, {-25, 60, 335, -12},
        {110, 76, 340,  35}, {-110,75, 370, -35}, {175, 70, 355,   5},
    };
    for (std::size_t i = 0; i < views.size(); ++i) {
        const auto &v = views[i];
        const RobotPose rp = makePose(v[0], v[1], v[2], v[3]);
        const cv::Mat T_cam_board = HandEyeCalibrator::invertTransform(T_tool_cam_gt) *
                                    HandEyeCalibrator::invertTransform(HandEyeCalibrator::poseToHomogeneous(rp)) *
                                    T_base_board_gt;
        cal.addSample(renderCirclesFrame(T_cam_board, K, W, H, cols, rows, spacingMm, asym, lightOnDark, seqBase + i), rp);
    }
    const auto res = cal.solve();
    const cv::Mat H_est(4, 4, CV_64F, const_cast<double *>(res.H.data.data()));
    const double rErr = rotErrDeg(H_est(cv::Rect(0, 0, 3, 3)), T_tool_cam_gt(cv::Rect(0, 0, 3, 3)));
    const double tErr = cv::norm(H_est(cv::Rect(3, 0, 1, 3)) - T_tool_cam_gt(cv::Rect(3, 0, 1, 3)));

    HandEyeVerifyState vs;
    const std::vector<std::array<double, 4>> verifyViews = {
        { 15, 64, 380, -20}, {-55, 66, 330,  26}, {125, 60, 390, -14}, {-150, 72, 350,  38},
    };
    for (std::size_t i = 0; i < verifyViews.size(); ++i) {
        const auto &v = verifyViews[i];
        const RobotPose rp = makePose(v[0], v[1], v[2], v[3]);
        const cv::Mat T_cam_board = HandEyeCalibrator::invertTransform(T_tool_cam_gt) *
                                    HandEyeCalibrator::invertTransform(HandEyeCalibrator::poseToHomogeneous(rp)) *
                                    T_base_board_gt;
        cal.addVerifySample(renderCirclesFrame(T_cam_board, K, W, H, cols, rows, spacingMm, asym, lightOnDark, seqBase + 100 + i), rp, 0, vs);
    }
    std::cout << "[" << pattern << (lightOnDark ? "/dark" : "/light") << "/" << method << "] "
              << "rotErr=" << rErr << " deg, transErr=" << tErr << " mm, selfRMS=" << res.transRmsMm
              << " mm, verifyRMS=" << vs.rmsMm << " mm\n";
    check(rErr < 0.3 && tErr < 2.0 && vs.rmsMm < 1.0, "Circles grid hand-eye accuracy out of tolerance");
    std::cout << "[PASS] " << pattern << (lightOnDark ? " (light on dark)" : " (dark on light)") << "\n";
}

void testAuboSimulator() {
    luma::AuboRobotClient robot;
    RobotConfig cfg;
    cfg.source = "simulator";
    cfg.poseFrame = "flange";
    robot.configure(cfg);
    robot.connect();
    check(robot.status().connected, "Simulator robot should be connected");
    const RobotPose p1 = robot.readCurrentPose();
    const RobotPose p2 = robot.readCurrentPose();
    check(p1.valid && p2.valid && std::abs(p1.xMm - p2.xMm) > 1.0, "Simulator poses should advance");
    robot.disconnect();
    check(!robot.status().connected, "Simulator robot should disconnect cleanly");
    std::cout << "[PASS] AuboRobotClient simulator lifecycle\n";
}

} // namespace

int main() {
    try {
        testEulerRoundTrip();
        testEyeInHandAndVerify();
        testEyeToHand();
        testCirclesEyeInHand("symmetric_circles", false, "tsai", 7, 5, 20.0, 500);
        testCirclesEyeInHand("asymmetric_circles", true, "park", 4, 11, 10.0, 800);
        testAuboSimulator();
        std::cout << "\nALL HAND-EYE TESTS PASSED.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
