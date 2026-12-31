#include "hand_eye_calibrator.hpp"
#include "../calibration/calibrator.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace luma {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

CalibrationMatrix toCalibMat(const cv::Mat &input) {
    if (input.empty()) return {};
    cv::Mat m;
    input.convertTo(m, CV_64F);
    return {m.rows, m.cols, std::vector<double>(m.ptr<double>(), m.ptr<double>() + m.total())};
}

cv::Mat fromCalibMat(const CalibrationMatrix &m, int rows, int cols) {
    if (m.rows != rows || m.cols != cols || int(m.data.size()) != rows * cols) return {};
    cv::Mat out(rows, cols, CV_64F);
    std::copy(m.data.begin(), m.data.end(), out.ptr<double>());
    return out;
}

cv::Mat makeHomogeneous(const cv::Mat &R, const cv::Mat &t) {
    cv::Mat H = cv::Mat::eye(4, 4, CV_64F);
    cv::Mat r64, t64;
    R.convertTo(r64, CV_64F);
    t.convertTo(t64, CV_64F);
    r64.copyTo(H(cv::Rect(0, 0, 3, 3)));
    t64.reshape(1, 3).copyTo(H(cv::Rect(3, 0, 1, 3)));
    return H;
}

double rotationAngleDeg(const cv::Mat &R1, const cv::Mat &R2) {
    cv::Mat dR = R1.t() * R2;
    const double tr = dR.at<double>(0, 0) + dR.at<double>(1, 1) + dR.at<double>(2, 2);
    const double cs = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    return std::acos(cs) * kRadToDeg;
}

cv::HandEyeCalibrationMethod toCvMethod(const std::string &method) {
    if (method == "tsai") return cv::CALIB_HAND_EYE_TSAI;
    if (method == "park") return cv::CALIB_HAND_EYE_PARK;
    if (method == "horaud") return cv::CALIB_HAND_EYE_HORAUD;
    if (method == "andreff") return cv::CALIB_HAND_EYE_ANDREFF;
    if (method == "daniilidis") return cv::CALIB_HAND_EYE_DANIILIDIS;
    throw std::invalid_argument("未知手眼标定求解器: " + method);
}

bool validMat(const cv::Mat &m, int rows, int cols) {
    return !m.empty() && m.rows == rows && m.cols == cols && m.channels() == 1 &&
           (m.depth() == CV_64F || m.depth() == CV_32F) && cv::checkRange(m);
}

void writeStereoFrameFromBgr(const cv::Mat &bgr, StereoFrame &frame, bool isRight) {
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    frame.width = gray.cols;
    frame.height = gray.rows;
    auto &dst = isRight ? frame.right : frame.left;
    dst.resize(gray.total());
    for (int y = 0; y < gray.rows; ++y) {
        std::copy_n(gray.ptr<std::uint8_t>(y), gray.cols, dst.data() + y * gray.cols);
    }
}

std::string patternDisplayName(const std::string &pattern) {
    if (pattern == "symmetric_circles") return "对称圆点阵";
    if (pattern == "asymmetric_circles") return "非对称圆点阵";
    return "棋盘格";
}

bool detectBoard(const cv::Mat &gray, const HandEyeOptions &o, std::vector<cv::Point2f> &points) {
    const cv::Size board(o.columns, o.rows);
    if (o.pattern == "chessboard") {
        const bool found = cv::findChessboardCorners(
            gray, board, points, cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
        if (found) {
            cv::cornerSubPix(gray, points, {11, 11}, {-1, -1},
                             {cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, 0.001});
        }
        return found;
    }

    // 圆形标定板：黑底白圆先反色为白底黑圆，以统一使用 SimpleBlobDetector 暗斑检测
    cv::Mat work = o.lightCirclesOnDark ? (255 - gray) : gray;
    cv::SimpleBlobDetector::Params params;
    params.minThreshold = 20.f;
    params.maxThreshold = 230.f;
    params.thresholdStep = 10.f;
    params.filterByColor = true;
    params.blobColor = 0;
    params.filterByArea = true;
    params.minArea = 15.f;
    params.maxArea = 100000.f;
    // 大倾角手眼拍摄时圆点会投影成较扁椭圆，放宽圆度与惯性比门槛
    params.filterByCircularity = true;
    params.minCircularity = 0.55f;
    params.filterByInertia = true;
    params.minInertiaRatio = 0.20f;
    params.filterByConvexity = true;
    params.minConvexity = 0.75f;
    auto detector = cv::SimpleBlobDetector::create(params);

    const int baseFlag = (o.pattern == "symmetric_circles")
        ? cv::CALIB_CB_SYMMETRIC_GRID
        : cv::CALIB_CB_ASYMMETRIC_GRID;
    points.clear();
    if (cv::findCirclesGrid(work, board, points, baseFlag | cv::CALIB_CB_CLUSTERING, detector)) {
        return true;
    }
    points.clear();
    return cv::findCirclesGrid(work, board, points, baseFlag, detector);
}

std::string serializeHandEyeYaml(const HandEyeResult &r, const cv::Mat &H) {
    cv::FileStorage fs(".yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
    fs << "mode" << r.mode;
    fs << "camera_eye" << r.cameraEye;
    fs << "pose_frame" << r.poseFrame;
    fs << "method" << r.method;
    fs << "samples" << r.samples;
    fs << "reproj_rms_px" << r.reprojRmsPx;
    fs << "trans_rms_mm" << r.transRmsMm;
    fs << "trans_max_mm" << r.transMaxMm;
    fs << "rot_rms_deg" << r.rotRmsDeg;
    fs << "rot_max_deg" << r.rotMaxDeg;
    fs << "R" << H(cv::Rect(0, 0, 3, 3)).clone();
    fs << "T_mm" << H(cv::Rect(3, 0, 1, 3)).clone();
    fs << "H_mm" << H;
    fs << "tx_mm" << r.txMm;
    fs << "ty_mm" << r.tyMm;
    fs << "tz_mm" << r.tzMm;
    fs << "rx_deg" << r.rxDeg;
    fs << "ry_deg" << r.ryDeg;
    fs << "rz_deg" << r.rzDeg;
    return fs.releaseAndGetString();
}

} // namespace

cv::Mat HandEyeCalibrator::rpyDegToMat(double rxDeg, double ryDeg, double rzDeg) {
    const double rx = rxDeg * kDegToRad;
    const double ry = ryDeg * kDegToRad;
    const double rz = rzDeg * kDegToRad;
    const double cx = std::cos(rx), sx = std::sin(rx);
    const double cy = std::cos(ry), sy = std::sin(ry);
    const double cz = std::cos(rz), sz = std::sin(rz);
    // AUBO ARCS ZYX 欧拉角：R = Rz(rz) * Ry(ry) * Rx(rx)
    const cv::Mat Rx = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, cx, -sx, 0, sx, cx);
    const cv::Mat Ry = (cv::Mat_<double>(3, 3) << cy, 0, sy, 0, 1, 0, -sy, 0, cy);
    const cv::Mat Rz = (cv::Mat_<double>(3, 3) << cz, -sz, 0, sz, cz, 0, 0, 0, 1);
    return Rz * Ry * Rx;
}

void HandEyeCalibrator::matToRpyDeg(const cv::Mat &R, double &rxDeg, double &ryDeg, double &rzDeg) {
    cv::Mat r64;
    R.convertTo(r64, CV_64F);
    const double r00 = r64.at<double>(0, 0), r10 = r64.at<double>(1, 0);
    const double r20 = r64.at<double>(2, 0), r21 = r64.at<double>(2, 1), r22 = r64.at<double>(2, 2);
    const double sy = std::sqrt(r00 * r00 + r10 * r10);
    double rx, ry, rz;
    if (sy > 1e-9) {
        rx = std::atan2(r21, r22);
        ry = std::atan2(-r20, sy);
        rz = std::atan2(r10, r00);
    } else {
        rx = std::atan2(-r64.at<double>(1, 2), r64.at<double>(1, 1));
        ry = std::atan2(-r20, sy);
        rz = 0.0;
    }
    rxDeg = rx * kRadToDeg;
    ryDeg = ry * kRadToDeg;
    rzDeg = rz * kRadToDeg;
}

cv::Mat HandEyeCalibrator::poseToHomogeneous(const RobotPose &pose) {
    cv::Mat H = cv::Mat::eye(4, 4, CV_64F);
    rpyDegToMat(pose.rxDeg, pose.ryDeg, pose.rzDeg).copyTo(H(cv::Rect(0, 0, 3, 3)));
    H.at<double>(0, 3) = pose.xMm;
    H.at<double>(1, 3) = pose.yMm;
    H.at<double>(2, 3) = pose.zMm;
    return H;
}

RobotPose HandEyeCalibrator::homogeneousToPose(const cv::Mat &H, const std::string &poseFrame) {
    cv::Mat h64;
    H.convertTo(h64, CV_64F);
    RobotPose p;
    p.xMm = h64.at<double>(0, 3);
    p.yMm = h64.at<double>(1, 3);
    p.zMm = h64.at<double>(2, 3);
    matToRpyDeg(h64(cv::Rect(0, 0, 3, 3)), p.rxDeg, p.ryDeg, p.rzDeg);
    p.valid = true;
    p.poseFrame = poseFrame;
    return p;
}

cv::Mat HandEyeCalibrator::invertTransform(const cv::Mat &H) {
    cv::Mat h64;
    H.convertTo(h64, CV_64F);
    cv::Mat Rt = h64(cv::Rect(0, 0, 3, 3)).t();
    cv::Mat t = h64(cv::Rect(3, 0, 1, 3));
    cv::Mat inv = cv::Mat::eye(4, 4, CV_64F);
    Rt.copyTo(inv(cv::Rect(0, 0, 3, 3)));
    cv::Mat invT = -Rt * t;
    invT.copyTo(inv(cv::Rect(3, 0, 1, 3)));
    return inv;
}

void HandEyeCalibrator::validate(const HandEyeOptions &o) {
    if (o.mode != "eye_in_hand" && o.mode != "eye_to_hand")
        throw std::invalid_argument("手眼模式必须是 eye_in_hand 或 eye_to_hand");
    if (o.cameraEye != "left" && o.cameraEye != "right")
        throw std::invalid_argument("相机选择必须是 left 或 right");
    if (o.pattern != "chessboard" && o.pattern != "symmetric_circles" && o.pattern != "asymmetric_circles")
        throw std::invalid_argument("标定板类型必须是 chessboard、symmetric_circles 或 asymmetric_circles");
    toCvMethod(o.method);
    if (o.columns < 2 || o.columns > 30 || o.rows < 2 || o.rows > 30 ||
        !std::isfinite(o.spacingMm) || o.spacingMm < 0.01 || o.spacingMm > 1000.0 ||
        o.requiredSamples < 3 || o.requiredSamples > 100) {
        throw std::invalid_argument("标定板行列数(2..30)、格距(mm)或目标样本数(3..100)不合法");
    }
}

void HandEyeCalibrator::configure(HandEyeOptions o) {
    validate(o);
    const bool boardChanged = (o.pattern != settings.pattern ||
                               o.lightCirclesOnDark != settings.lightCirclesOnDark ||
                               o.columns != settings.columns || o.rows != settings.rows ||
                               std::abs(o.spacingMm - settings.spacingMm) > 1e-6 ||
                               o.cameraEye != settings.cameraEye);
    const bool modeChanged = (o.mode != settings.mode);
    settings = std::move(o);
    if (boardChanged) {
        clearSamples();
    } else if (modeChanged) {
        solved = false;
        handEyeH.release();
        report = {};
        verifyPoints.clear();
    }
}

void HandEyeCalibrator::setCameraCalibration(const CalibrationResult &calib) {
    cv::Mat kl = fromCalibMat(calib.leftCameraMatrix, 3, 3);
    cv::Mat dl = fromCalibMat(calib.leftDistCoeffs, calib.leftDistCoeffs.rows, calib.leftDistCoeffs.cols);
    cv::Mat kr = fromCalibMat(calib.rightCameraMatrix, 3, 3);
    cv::Mat dr = fromCalibMat(calib.rightDistCoeffs, calib.rightDistCoeffs.rows, calib.rightDistCoeffs.cols);
    if (kl.empty() && kr.empty()) {
        throw std::invalid_argument("相机标定结果中不包含有效的内参矩阵");
    }
    KLeft = kl; DLeft = dl;
    KRight = kr; DRight = dr;
    calibWidth = calib.width;
    calibHeight = calib.height;
    // 更新已有样本的 solvePnP 预览数据
    for (auto &s : samples) {
        cv::Mat Tcb; double err = 0.0;
        if (solveBoardPose(s.corners, Tcb, err)) {
            s.boardPoseCam = homogeneousToPose(Tcb, "cam");
            s.reprojErrorPx = err;
        }
    }
}

void HandEyeCalibrator::importCameraYaml(const std::string &yaml) {
    Calibrator temp;
    const auto res = temp.importYaml(yaml);
    setCameraCalibration(res);
}

bool HandEyeCalibrator::activeIntrinsics(cv::Mat &K, cv::Mat &D) const {
    if (settings.cameraEye == "right") {
        if (!validMat(KRight, 3, 3)) return false;
        K = KRight; D = DRight;
    } else {
        if (!validMat(KLeft, 3, 3)) return false;
        K = KLeft; D = DLeft;
    }
    return true;
}

bool HandEyeCalibrator::hasCameraIntrinsics() const {
    cv::Mat K, D;
    return activeIntrinsics(K, D);
}

std::string HandEyeCalibrator::intrinsicsSummary() const {
    cv::Mat K, D;
    if (!activeIntrinsics(K, D)) return "未加载" + std::string(settings.cameraEye == "right" ? "右" : "左") + "相机内参";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1)
        << (settings.cameraEye == "right" ? "右" : "左") << "相机内参已就绪 ("
        << calibWidth << "×" << calibHeight
        << ", fx=" << K.at<double>(0, 0) << ", fy=" << K.at<double>(1, 1) << ")";
    return oss.str();
}

std::vector<cv::Point3f> HandEyeCalibrator::boardPoints() const {
    std::vector<cv::Point3f> pts;
    pts.reserve(static_cast<std::size_t>(settings.columns) * settings.rows);
    const bool asym = (settings.pattern == "asymmetric_circles");
    for (int r = 0; r < settings.rows; ++r) {
        for (int c = 0; c < settings.columns; ++c) {
            // 与 Calibrator::boardPoints() 完全一致：非对称圆点 x=(2c + r%2)*d, y=r*d
            const double x = (asym ? (2 * c + (r % 2)) : c) * settings.spacingMm;
            const double y = r * settings.spacingMm;
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.0f);
        }
    }
    return pts;
}

bool HandEyeCalibrator::solveBoardPose(const std::vector<cv::Point2f> &corners,
                                       cv::Mat &T_cam_board, double &reprojErrPx) const {
    cv::Mat K, D;
    if (!activeIntrinsics(K, D)) return false;
    const auto obj = boardPoints();
    if (obj.size() != corners.size()) return false;
    cv::Mat rvec, tvec;
    const bool ok = cv::solvePnP(obj, corners, K, D, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    if (!ok) return false;
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    T_cam_board = makeHomogeneous(R, tvec);

    std::vector<cv::Point2f> projected;
    cv::projectPoints(obj, rvec, tvec, K, D, projected);
    double sumSq = 0.0;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const cv::Point2f diff = corners[i] - projected[i];
        sumSq += double(diff.x) * diff.x + double(diff.y) * diff.y;
    }
    reprojErrPx = std::sqrt(sumSq / std::max<std::size_t>(1, corners.size()));
    return std::isfinite(reprojErrPx);
}

StereoFrame HandEyeCalibrator::renderAnnotated(const cv::Mat &gray,
                                               const std::vector<cv::Point2f> &corners,
                                               int highlightCorner,
                                               const std::string &line1,
                                               const std::string &line2,
                                               std::uint64_t seq) const {
    cv::Mat vis;
    cv::cvtColor(gray, vis, cv::COLOR_GRAY2BGR);
    if (!corners.empty()) {
        cv::drawChessboardCorners(vis, cv::Size(settings.columns, settings.rows), corners, true);
        if (highlightCorner >= 0 && highlightCorner < static_cast<int>(corners.size())) {
            const cv::Point pt(cvRound(corners[highlightCorner].x), cvRound(corners[highlightCorner].y));
            cv::circle(vis, pt, 14, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);
            cv::circle(vis, pt, 10, cv::Scalar(120, 230, 80), 2, cv::LINE_AA);
            cv::line(vis, {pt.x - 20, pt.y}, {pt.x + 20, pt.y}, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
            cv::line(vis, {pt.x, pt.y - 20}, {pt.x, pt.y + 20}, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        }
    }
    if (!line1.empty()) {
        cv::putText(vis, line1, {16, 36}, cv::FONT_HERSHEY_SIMPLEX, 0.85, cv::Scalar(20, 20, 20), 4, cv::LINE_AA);
        cv::putText(vis, line1, {16, 36}, cv::FONT_HERSHEY_SIMPLEX, 0.85, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    }
    if (!line2.empty()) {
        cv::putText(vis, line2, {16, 68}, cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(20, 20, 20), 4, cv::LINE_AA);
        cv::putText(vis, line2, {16, 68}, cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(220, 255, 230), 2, cv::LINE_AA);
    }

    StereoFrame out;
    out.sequence = seq;
    // 将标注后的单目图同时写入 left（若使用 right 则写入 right 并保留 left 空/或镜像给 UI 显示）
    const bool useRight = (settings.cameraEye == "right");
    writeStereoFrameFromBgr(vis, out, useRight);
    if (useRight) out.left = out.right;
    else out.right.clear();
    return out;
}

StereoFrame HandEyeCalibrator::addSample(const StereoFrame &frame, const RobotPose &robotPose) {
    if (!robotPose.valid) {
        throw std::runtime_error("机械臂位姿无效，无法采集手眼样本");
    }
    if (sampleCount() >= settings.requiredSamples) {
        throw std::runtime_error("已达到目标样本数，请删除样本或直接开始标定");
    }
    if (frame.width < 24 || frame.height < 24 || frame.width > 8192 || frame.height > 8192) {
        throw std::runtime_error("未获取到有效的相机全分辨率图像");
    }
    const bool useRight = (settings.cameraEye == "right");
    const auto &src = useRight ? frame.right : frame.left;
    const std::size_t bytes = std::size_t(frame.width) * frame.height;
    if (src.size() != bytes) {
        throw std::runtime_error(useRight ? "当前帧缺少右相机图像" : "当前帧缺少左相机图像");
    }
    const cv::Size sz(frame.width, frame.height);
    if (!samples.empty() && sz != imageSize) {
        throw std::runtime_error("图像分辨率发生变化，请清空样本后重新采集");
    }
    for (const auto &s : samples) {
        if (s.sequence == frame.sequence) {
            throw std::runtime_error("该相机帧已经采集过，请移动机械臂等待新帧后再采");
        }
    }

    cv::Mat gray = cv::Mat(frame.height, frame.width, CV_8UC1,
                           const_cast<std::uint8_t *>(src.data())).clone();
    std::vector<cv::Point2f> corners;
    if (!detectBoard(gray, settings, corners)) {
        throw std::runtime_error("未检测到完整的" + patternDisplayName(settings.pattern) +
                                 "特征点，请核对行列数、极性及光照/角度/距离");
    }

    Sample sample;
    sample.gray = std::move(gray);
    sample.corners = std::move(corners);
    sample.robotPose = robotPose;
    sample.sequence = frame.sequence;

    cv::Mat Tcb;
    double err = 0.0;
    if (solveBoardPose(sample.corners, Tcb, err)) {
        sample.boardPoseCam = homogeneousToPose(Tcb, "cam");
        sample.reprojErrorPx = err;
    }

    imageSize = sz;
    samples.push_back(std::move(sample));
    solved = false;
    handEyeH.release();
    report = {};

    const auto &last = samples.back();
    std::ostringstream l1, l2;
    l1 << "Sample #" << samples.size() << " (" << last.corners.size() << " pts)";
    l2 << std::fixed << std::setprecision(1)
       << "Robot: (" << robotPose.xMm << ", " << robotPose.yMm << ", " << robotPose.zMm << ") mm";
    return renderAnnotated(last.gray, last.corners, 0, l1.str(), l2.str(), last.sequence);
}

StereoFrame HandEyeCalibrator::removeLastSample() {
    if (samples.empty()) throw std::runtime_error("当前没有可撤销的手眼样本");
    samples.pop_back();
    solved = false;
    handEyeH.release();
    report = {};
    if (samples.empty()) {
        imageSize = {};
        return {};
    }
    const auto &last = samples.back();
    return renderAnnotated(last.gray, last.corners, 0,
                           "Sample #" + std::to_string(samples.size()), "", last.sequence);
}

void HandEyeCalibrator::clearSamples() {
    samples.clear();
    imageSize = {};
    solved = false;
    handEyeH.release();
    report = {};
    verifyPoints.clear();
}

std::vector<HandEyeSampleSummary> HandEyeCalibrator::sampleSummaries() const {
    std::vector<HandEyeSampleSummary> out;
    out.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto &s = samples[i];
        out.push_back({static_cast<int>(i + 1), s.sequence, s.robotPose, s.boardPoseCam,
                       s.reprojErrorPx, static_cast<int>(s.corners.size())});
    }
    return out;
}

HandEyeResult HandEyeCalibrator::solve() {
    if (samples.size() < 3) {
        throw std::runtime_error("手眼标定至少需要 3 组不同姿态的棋盘格样本（推荐 10~15 组）");
    }
    if (!hasCameraIntrinsics()) {
        throw std::runtime_error("尚未加载对应相机的内参，请先完成相机标定或导入相机标定 YAML");
    }

    const bool eyeInHand = (settings.mode == "eye_in_hand");
    std::vector<cv::Mat> rGripper, tGripper, rTarget, tTarget;
    std::vector<cv::Mat> tBaseToolList, tCamBoardList;
    rGripper.reserve(samples.size()); tGripper.reserve(samples.size());
    rTarget.reserve(samples.size()); tTarget.reserve(samples.size());
    double sumReprojSq = 0.0;

    for (auto &s : samples) {
        cv::Mat Tcb;
        double err = 0.0;
        if (!solveBoardPose(s.corners, Tcb, err)) {
            throw std::runtime_error("第 " + std::to_string(&s - samples.data() + 1) + " 组样本 solvePnP 求解失败");
        }
        s.boardPoseCam = homogeneousToPose(Tcb, "cam");
        s.reprojErrorPx = err;
        sumReprojSq += err * err;

        const cv::Mat Tbt = poseToHomogeneous(s.robotPose);
        tBaseToolList.push_back(Tbt);
        tCamBoardList.push_back(Tcb);

        // OpenCV calibrateHandEye 约定：
        // Eye-in-Hand: 输入 T_base_gripper 与 T_cam_target，输出 T_gripper_cam
        // Eye-to-Hand: 输入 T_gripper_base (= inv(T_base_gripper)) 与 T_cam_target，输出 T_base_cam
        const cv::Mat gMat = eyeInHand ? Tbt : invertTransform(Tbt);
        rGripper.push_back(gMat(cv::Rect(0, 0, 3, 3)).clone());
        tGripper.push_back(gMat(cv::Rect(3, 0, 1, 3)).clone());
        rTarget.push_back(Tcb(cv::Rect(0, 0, 3, 3)).clone());
        tTarget.push_back(Tcb(cv::Rect(3, 0, 1, 3)).clone());
    }

    cv::Mat R_he, T_he;
    cv::calibrateHandEye(rGripper, tGripper, rTarget, tTarget, R_he, T_he, toCvMethod(settings.method));
    if (!validMat(R_he, 3, 3) || !validMat(T_he, 3, 1)) {
        throw std::runtime_error("OpenCV calibrateHandEye 求解失败，请检查姿态变化是否充分");
    }

    const cv::Mat H = makeHomogeneous(R_he, T_he);

    // 标定自检一致性：不变量姿态应恒定（Eye-in-Hand: T_base_board; Eye-to-Hand: T_tool_board）
    std::vector<cv::Mat> invPoses;
    invPoses.reserve(samples.size());
    cv::Vec3d meanT(0, 0, 0);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const cv::Mat Tinv = eyeInHand
            ? (tBaseToolList[i] * H * tCamBoardList[i])
            : (invertTransform(tBaseToolList[i]) * H * tCamBoardList[i]);
        invPoses.push_back(Tinv);
        meanT += cv::Vec3d(Tinv.at<double>(0, 3), Tinv.at<double>(1, 3), Tinv.at<double>(2, 3));
    }
    meanT /= double(invPoses.size());

    // 平均旋转矩阵（SVD 正交化）
    cv::Mat rSum = cv::Mat::zeros(3, 3, CV_64F);
    for (const auto &Ti : invPoses) rSum += Ti(cv::Rect(0, 0, 3, 3));
    cv::SVD svd(rSum);
    cv::Mat meanR = svd.u * svd.vt;
    if (cv::determinant(meanR) < 0.0) {
        cv::Mat u = svd.u.clone();
        u.col(2) *= -1.0;
        meanR = u * svd.vt;
    }

    double sumTransSq = 0.0, maxTrans = 0.0, sumRotSq = 0.0, maxRot = 0.0;
    for (const auto &Ti : invPoses) {
        const cv::Vec3d ti(Ti.at<double>(0, 3), Ti.at<double>(1, 3), Ti.at<double>(2, 3));
        const double td = cv::norm(ti - meanT);
        sumTransSq += td * td;
        maxTrans = std::max(maxTrans, td);
        const double rd = rotationAngleDeg(meanR, Ti(cv::Rect(0, 0, 3, 3)));
        sumRotSq += rd * rd;
        maxRot = std::max(maxRot, rd);
    }

    HandEyeResult res;
    res.mode = settings.mode;
    res.cameraEye = settings.cameraEye;
    res.poseFrame = samples.front().robotPose.poseFrame;
    res.method = settings.method;
    res.samples = static_cast<int>(samples.size());
    res.reprojRmsPx = std::sqrt(sumReprojSq / double(samples.size()));
    res.transRmsMm = std::sqrt(sumTransSq / double(samples.size()));
    res.transMaxMm = maxTrans;
    res.rotRmsDeg = std::sqrt(sumRotSq / double(samples.size()));
    res.rotMaxDeg = maxRot;
    res.R = toCalibMat(R_he);
    res.T = toCalibMat(T_he);
    res.H = toCalibMat(H);
    res.txMm = H.at<double>(0, 3);
    res.tyMm = H.at<double>(1, 3);
    res.tzMm = H.at<double>(2, 3);
    matToRpyDeg(R_he, res.rxDeg, res.ryDeg, res.rzDeg);
    res.yaml = serializeHandEyeYaml(res, H);

    handEyeH = H.clone();
    report = res;
    solved = true;
    return res;
}

HandEyeResult HandEyeCalibrator::importHandEyeYaml(const std::string &yaml) {
    if (yaml.empty() || yaml.size() > 64 * 1024) {
        throw std::invalid_argument("手眼标定 YAML 大小不合法");
    }
    cv::FileStorage fs(yaml, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    if (!fs.isOpened()) throw std::invalid_argument("无法解析手眼标定 YAML 文件");

    cv::Mat H;
    fs["H_mm"] >> H;
    if (H.empty()) {
        cv::Mat R, T;
        fs["R"] >> R;
        fs["T_mm"] >> T;
        if (!validMat(R, 3, 3) || !validMat(T, 3, 1)) {
            throw std::invalid_argument("YAML 缺少有效的 H_mm 或 R/T_mm 矩阵");
        }
        H = makeHomogeneous(R, T);
    }
    if (!validMat(H, 4, 4)) throw std::invalid_argument("H_mm 必须是 4x4 有效浮点矩阵");
    H.convertTo(H, CV_64F);

    HandEyeResult res;
    fs["mode"] >> res.mode;
    fs["camera_eye"] >> res.cameraEye;
    fs["pose_frame"] >> res.poseFrame;
    fs["method"] >> res.method;
    fs["samples"] >> res.samples;
    fs["reproj_rms_px"] >> res.reprojRmsPx;
    fs["trans_rms_mm"] >> res.transRmsMm;
    fs["trans_max_mm"] >> res.transMaxMm;
    fs["rot_rms_deg"] >> res.rotRmsDeg;
    fs["rot_max_deg"] >> res.rotMaxDeg;
    if (res.mode != "eye_in_hand" && res.mode != "eye_to_hand") res.mode = settings.mode;
    if (res.cameraEye != "left" && res.cameraEye != "right") res.cameraEye = settings.cameraEye;
    if (res.poseFrame.empty()) res.poseFrame = "flange";
    if (res.method.empty()) res.method = "imported";

    settings.mode = res.mode;
    settings.cameraEye = res.cameraEye;

    const cv::Mat R_he = H(cv::Rect(0, 0, 3, 3)).clone();
    const cv::Mat T_he = H(cv::Rect(3, 0, 1, 3)).clone();
    res.R = toCalibMat(R_he);
    res.T = toCalibMat(T_he);
    res.H = toCalibMat(H);
    res.txMm = H.at<double>(0, 3);
    res.tyMm = H.at<double>(1, 3);
    res.tzMm = H.at<double>(2, 3);
    matToRpyDeg(R_he, res.rxDeg, res.ryDeg, res.rzDeg);
    res.yaml = serializeHandEyeYaml(res, H);

    handEyeH = H.clone();
    report = res;
    solved = true;
    verifyPoints.clear();
    return res;
}

StereoFrame HandEyeCalibrator::addVerifySample(const StereoFrame &frame, const RobotPose &robotPose,
                                               int cornerIndex, HandEyeVerifyState &outState) {
    if (!solved || handEyeH.empty()) {
        throw std::runtime_error("请先完成手眼标定求解或导入手眼标定 YAML");
    }
    if (!hasCameraIntrinsics()) {
        throw std::runtime_error("尚未加载相机内参，无法执行验证");
    }
    if (!robotPose.valid) {
        throw std::runtime_error("机械臂位姿无效，无法执行验证");
    }
    const int totalCorners = settings.columns * settings.rows;
    if (cornerIndex < 0 || cornerIndex >= totalCorners) {
        throw std::invalid_argument("角点索引超出范围 (0.." + std::to_string(totalCorners - 1) + ")");
    }
    const bool useRight = (settings.cameraEye == "right");
    const auto &src = useRight ? frame.right : frame.left;
    if (frame.width < 24 || frame.height < 24 || src.size() != std::size_t(frame.width) * frame.height) {
        throw std::runtime_error("未获取到有效的相机全分辨率图像");
    }

    cv::Mat gray = cv::Mat(frame.height, frame.width, CV_8UC1,
                           const_cast<std::uint8_t *>(src.data())).clone();
    std::vector<cv::Point2f> corners;
    if (!detectBoard(gray, settings, corners)) {
        throw std::runtime_error("验证帧未检测到完整的" + patternDisplayName(settings.pattern) + "特征点");
    }

    cv::Mat Tcb;
    double reprojErr = 0.0;
    if (!solveBoardPose(corners, Tcb, reprojErr)) {
        throw std::runtime_error("验证帧 solvePnP 求解失败");
    }

    const auto obj = boardPoints();
    const cv::Point3f &cp = obj[static_cast<std::size_t>(cornerIndex)];
    const cv::Mat pBoard = (cv::Mat_<double>(4, 1) << cp.x, cp.y, cp.z, 1.0);
    const cv::Mat pCam = Tcb * pBoard;
    const cv::Mat Tbt = poseToHomogeneous(robotPose);

    const bool eyeInHand = (settings.mode == "eye_in_hand");
    // Eye-in-Hand: P_base = T_base_tool * H * P_cam，本身就是不动点不变量
    // Eye-to-Hand: P_base = H * P_cam，不动点不变量 P_tool = inv(T_base_tool) * P_base
    const cv::Mat pBase = eyeInHand ? (Tbt * handEyeH * pCam) : (handEyeH * pCam);
    const cv::Mat pInv = eyeInHand ? pBase : (invertTransform(Tbt) * pBase);

    if (!verifyPoints.empty() && verifyPoints.front().cornerIndex != cornerIndex) {
        verifyPoints.clear();
    }

    HandEyeVerifyPoint vp;
    vp.sampleIndex = static_cast<int>(verifyPoints.size()) + 1;
    vp.cornerIndex = cornerIndex;
    vp.robotPose = robotPose;
    vp.camPointMm = {pCam.at<double>(0), pCam.at<double>(1), pCam.at<double>(2)};
    vp.basePointMm = {pBase.at<double>(0), pBase.at<double>(1), pBase.at<double>(2)};
    vp.invariantPointMm = {pInv.at<double>(0), pInv.at<double>(1), pInv.at<double>(2)};
    vp.reprojErrorPx = reprojErr;
    verifyPoints.push_back(vp);

    outState.cornerIndex = cornerIndex;
    outState.samples = verifyPoints;
    outState.latestCamMm = vp.camPointMm;
    outState.latestBaseMm = vp.basePointMm;
    outState.hasLatest = true;
    recomputeVerifyStats(outState);

    std::ostringstream l1, l2;
    l1 << std::fixed << std::setprecision(2)
       << "Verify #" << vp.sampleIndex << " [C" << cornerIndex << "] Base: ("
       << vp.basePointMm[0] << ", " << vp.basePointMm[1] << ", " << vp.basePointMm[2] << ") mm";
    l2 << std::fixed << std::setprecision(3)
       << "RMS: " << outState.rmsMm << " mm  |  MaxRange: " << outState.maxRangeMm << " mm";
    return renderAnnotated(gray, corners, cornerIndex, l1.str(), l2.str(), frame.sequence);
}

void HandEyeCalibrator::clearVerify(HandEyeVerifyState &outState) {
    verifyPoints.clear();
    outState = {};
}

void HandEyeCalibrator::recomputeVerifyStats(HandEyeVerifyState &st) const {
    const std::size_t n = verifyPoints.size();
    st.meanBaseMm = {0.0, 0.0, 0.0};
    st.stdBaseMm = {0.0, 0.0, 0.0};
    st.rmsMm = 0.0;
    st.maxRangeMm = 0.0;
    if (n == 0) return;

    for (const auto &v : verifyPoints) {
        for (int k = 0; k < 3; ++k) st.meanBaseMm[k] += v.invariantPointMm[k];
    }
    for (int k = 0; k < 3; ++k) st.meanBaseMm[k] /= double(n);

    double sumSq3 = 0.0;
    for (const auto &v : verifyPoints) {
        double d2 = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double d = v.invariantPointMm[k] - st.meanBaseMm[k];
            st.stdBaseMm[k] += d * d;
            d2 += d * d;
        }
        sumSq3 += d2;
    }
    for (int k = 0; k < 3; ++k) st.stdBaseMm[k] = std::sqrt(st.stdBaseMm[k] / double(n));
    st.rmsMm = std::sqrt(sumSq3 / double(n));

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double dx = verifyPoints[i].invariantPointMm[0] - verifyPoints[j].invariantPointMm[0];
            const double dy = verifyPoints[i].invariantPointMm[1] - verifyPoints[j].invariantPointMm[1];
            const double dz = verifyPoints[i].invariantPointMm[2] - verifyPoints[j].invariantPointMm[2];
            st.maxRangeMm = std::max(st.maxRangeMm, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    }
}

} // namespace luma
