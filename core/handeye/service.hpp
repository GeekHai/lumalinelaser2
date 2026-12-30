#pragma once
#include <LumaSensor.hpp>
#include <memory>
#include <string>

namespace luma {

/*
手眼标定异步后台服务：
统一管理 AUBO 机械臂连接、位姿读取、棋盘格手眼采样、求解与双模式验证。
所有耗时网络与 OpenCV 计算均运行在独立 QThread 上，不阻塞主 UI 或相机采集线程。
*/
class HandEyeService final {
public:
    HandEyeService();
    ~HandEyeService();

    void configureRobot(RobotConfig config);
    void connectRobot();
    void disconnectRobot();
    void refreshRobotPose();

    void configureHandEye(HandEyeOptions options);
    void setCameraCalibration(const CalibrationResult &calibration);
    void importCameraYaml(std::string yaml);

    void captureSample(Preview snapshot);
    void removeLastSample();
    void clearSamples();
    void runCalibration();
    void importHandEyeYaml(std::string yaml);

    void captureVerify(Preview snapshot, int cornerIndex);
    void clearVerify();

    HandEyeState status() const;
    Preview preview() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace luma
