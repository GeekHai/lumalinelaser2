#pragma once
#include "recorder.hpp"
#include "../core/devices.hpp"
#include <QElapsedTimer>
#include <QObject>
#include <QString>
#include <QTimer>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace luma::capture {

struct CaptureSnapshot {
    CameraConfig camera;
    MotorConfig simMotor;
    MotorState motorState;
    RecorderStats recorder;
    bool acquiring = false;
    bool scanRecording = false;
    std::string cameraSource = "unconfigured";
    std::string device;
    std::string cameraFault;
    double captureFps = 0.0;
    std::uint64_t sequence = 0;
    StereoFrame previewFrame;
};

/*
运行在独立 SensorCore QThread 上的采图引擎：
- 持有相机、电机、精确定时器与 CaptureRecorder（RAM 缓冲 + 多线程落盘池）
- 电机正向扫描去程期间零拷贝将双目帧送入内存缓冲区，回程自动停采并后台刷盘
- 线程安全发布低频预览快照供 Qt 主界面显示，不阻塞高速采图
*/
class CaptureEngine final : public QObject {
public:
    CaptureEngine();
    ~CaptureEngine() override;

    void initialize(const QString &cameraIniPath);
    void shutdown();

    void configureCamera(CameraConfig cfg);
    void setAcquiring(bool enabled);

    std::vector<SerialPortInfo> listSerialPorts() const;
    void configureMotor(MotorConfig cfg);
    void configureRs485Motor(Rs485MotorConfig cfg);
    void connectMotor();
    void disconnectMotor();
    void stopMotor();
    void moveMotorTo(double angleDeg);
    void returnMotorToStartFast();

    // 启动「电机扫描 + 全程高速缓存保存」，返回本次扫描保存目录
    std::string startScanCapture(const SaveConfig &saveConfig);
    void stopScanCapture();
    void waitForFlush();

    SaveConfig loadSavedCaptureConfig() const;
    void persistCaptureConfig(const SaveConfig &cfg) const;

    // 线程安全：供 UI 定时轮询最新状态与预览图像，不阻塞设备线程
    CaptureSnapshot snapshot(std::uint64_t lastPreviewSeq) const;

private:
    void tick();
    void publishStateLocked();
    void persistRs485Config(const Rs485MotorConfig &cfg) const;
    void persistCameraConfig(const CameraConfig &cfg) const;

    QTimer *timer = nullptr;
    Devices devices;
    CaptureRecorder recorder;

    QString motorIniPath;
    QString captureIniPath;
    CameraConfig cameraCfg{10000, 3, 20}; // 默认 10000 us 避免室内 50Hz 灯光频闪
    MotorConfig simMotorCfg;
    std::string cameraSource = "unconfigured";
    std::string motorSource = "simulator";
    std::string deviceName;
    std::string cameraFault;
    std::string motorFault;
    bool acquiring = false;
    bool scanRecording = false;
    std::uint64_t sequence = 0;
    double captureFps = 0.0;
    QElapsedTimer captureClock;
    QElapsedTimer previewClock;
    std::uint64_t captureCount = 0;

    mutable std::mutex snapshotMutex;
    CaptureSnapshot published;
};

}
