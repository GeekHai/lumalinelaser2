#pragma once
#include <LumaSensor.hpp>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace luma {

/*
标准 OpenCV 标定板（棋盘格 / 对称圆点阵 / 非对称圆点阵）手眼标定与双模式验证核心（不依赖 Qt 或 AUBO SDK）。
- 姿态约定与 AUBO ARCS 一致：ZYX 内旋欧拉角 (rx, ry, rz)，R = Rz(rz) * Ry(ry) * Rx(rx)，单位度；
- 长度统一为毫米 (mm)；
- Eye-in-Hand 返回 H = T_tool_cam（相机在法兰/TCP 坐标系下的位姿）；
- Eye-to-Hand 返回 H = T_base_cam（相机在机器人基坐标系下的位姿）。
*/
class HandEyeCalibrator final {
public:
    static cv::Mat rpyDegToMat(double rxDeg, double ryDeg, double rzDeg);
    static void matToRpyDeg(const cv::Mat &R, double &rxDeg, double &ryDeg, double &rzDeg);
    static cv::Mat poseToHomogeneous(const RobotPose &pose);
    static RobotPose homogeneousToPose(const cv::Mat &H, const std::string &poseFrame = "flange");
    static cv::Mat invertTransform(const cv::Mat &H);

    static void validate(const HandEyeOptions &options);
    void configure(HandEyeOptions options);
    const HandEyeOptions &options() const { return settings; }

    void setCameraCalibration(const CalibrationResult &calibration);
    void importCameraYaml(const std::string &yaml);
    bool hasCameraIntrinsics() const;
    std::string intrinsicsSummary() const;

    // 采集一组（图像 + 机械臂位姿）棋盘格样本，返回带标注的预览帧
    StereoFrame addSample(const StereoFrame &frame, const RobotPose &robotPose);
    StereoFrame removeLastSample();
    void clearSamples();
    std::vector<HandEyeSampleSummary> sampleSummaries() const;
    int sampleCount() const { return static_cast<int>(samples.size()); }

    // 求解手眼变换矩阵 H
    HandEyeResult solve();
    HandEyeResult importHandEyeYaml(const std::string &yaml);
    bool hasResult() const { return solved; }
    const HandEyeResult &result() const { return report; }

    // 双模式验证：单帧输出选中角点基坐标（供焊丝戳点）+ 多姿态不动点离散度统计
    StereoFrame addVerifySample(const StereoFrame &frame, const RobotPose &robotPose,
                                int cornerIndex, HandEyeVerifyState &outState);
    void clearVerify(HandEyeVerifyState &outState);

private:
    struct Sample {
        cv::Mat gray;
        std::vector<cv::Point2f> corners;
        RobotPose robotPose;
        RobotPose boardPoseCam;
        double reprojErrorPx = 0.0;
        std::uint64_t sequence = 0;
    };

    std::vector<cv::Point3f> boardPoints() const;
    bool activeIntrinsics(cv::Mat &K, cv::Mat &D) const;
    bool solveBoardPose(const std::vector<cv::Point2f> &corners, cv::Mat &T_cam_board,
                        double &reprojErrPx) const;
    StereoFrame renderAnnotated(const cv::Mat &gray, const std::vector<cv::Point2f> &corners,
                                int highlightCorner, const std::string &line1,
                                const std::string &line2, std::uint64_t seq) const;
    void recomputeVerifyStats(HandEyeVerifyState &st) const;

    HandEyeOptions settings;
    cv::Mat KLeft, DLeft, KRight, DRight;
    int calibWidth = 0, calibHeight = 0;
    std::vector<Sample> samples;
    cv::Size imageSize;
    bool solved = false;
    cv::Mat handEyeH; // 4x4 CV_64F
    HandEyeResult report;
    std::vector<HandEyeVerifyPoint> verifyPoints;
};

} // namespace luma
