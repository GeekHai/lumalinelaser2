#pragma once
#include "devices.hpp"
#include "reconstruction/service.hpp"
#include <QTimer>
#include <QElapsedTimer>
#include <memory>

namespace luma {
// All device methods, including initialization and teardown, run on the SensorCore device thread.
class Engine final : public QObject {
public:
    Engine();
    ~Engine() override;
    void initialize(const QString &cameraIni);
    void shutdown();
    void configureCamera(CameraConfig settings);
    void configureMotor(MotorConfig settings);
    void setAcquiring(bool enabled);
    void setSweeping(bool enabled);
    MotorState motorStatus() const;
    std::vector<SerialPortInfo> listSerialPorts() const;
    void configureRs485Motor(Rs485MotorConfig settings);
    void connectMotor();
    void disconnectMotor();
    void startMotorScan();
    void stopMotor();
    void moveMotorTo(double angleDeg);
    void returnMotorToStartFast();

    // 线激光三维重建与中心线提取接口（内部算法运行于独立工作线程，线程安全）
    ReconstructionState reconstructionStatus() const;
    std::vector<CenterlineAlgorithmInfo> listCenterlineAlgorithms() const;
    void configureCenterline(CenterlineConfig config);
    void loadReconstructionCalibration(const CalibrationResult &calibration);
    void loadReconstructionCalibrationYaml(const std::string &yaml);
    void clearPointCloud();
    Cloud fullPointCloud() const;

    Status status() const;
    Preview preview() const;
private:
    void tick();
    void maybeStartReconstructionSession();
    void maybeFinishReconstructionSession();
    void persistRs485Config(const Rs485MotorConfig &config) const;
    void persistCenterlineConfig(const CenterlineConfig &config) const;
    QTimer *timer = nullptr;
    Devices devices;
    std::unique_ptr<ReconstructionService> reconstruction;
    bool feedingReconstruction = false;
    Status state;
    QString motorIniPath;
    QString reconstructionIniPath;
    std::string motorSource = "simulator";
    std::string motorFault;
    StereoFrame frame;
    QElapsedTimer captureClock;
    std::uint64_t captureCount = 0;
};
}
