#include "session.hpp"
#include "../core/motor/rs485.hpp"
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QSettings>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace luma::capture {
namespace {
void readRs485Settings(QSettings &ini, Rs485MotorConfig &cfg) {
    if (ini.contains("motor/port"))
        cfg.portName = ini.value("motor/port").toString().trimmed().toStdString();
    if (ini.contains("motor/baudRate"))
        cfg.baudRate = ini.value("motor/baudRate", cfg.baudRate).toInt();
    if (ini.contains("motor/deviceAddress"))
        cfg.deviceAddress = ini.value("motor/deviceAddress", cfg.deviceAddress).toInt();
    if (ini.contains("motor/speedDegPerSec"))
        cfg.speedDegPerSec = ini.value("motor/speedDegPerSec", cfg.speedDegPerSec).toDouble();
    if (ini.contains("motor/startAngleDeg"))
        cfg.startAngleDeg = ini.value("motor/startAngleDeg", cfg.startAngleDeg).toDouble();
    if (ini.contains("motor/endAngleDeg"))
        cfg.endAngleDeg = ini.value("motor/endAngleDeg", cfg.endAngleDeg).toDouble();
    if (ini.contains("motor/testAngleDeg"))
        cfg.testAngleDeg = ini.value("motor/testAngleDeg", cfg.testAngleDeg).toDouble();
}

QString formatToKey(SaveFormat fmt) {
    switch (fmt) {
    case SaveFormat::PngFast: return "png";
    case SaveFormat::Bmp: return "bmp";
    case SaveFormat::Pgm: return "pgm";
    }
    return "png";
}

SaveFormat keyToFormat(const QString &key) {
    const QString k = key.trimmed().toLower();
    if (k == "bmp") return SaveFormat::Bmp;
    if (k == "pgm") return SaveFormat::Pgm;
    return SaveFormat::PngFast;
}
}

CaptureEngine::CaptureEngine() = default;
CaptureEngine::~CaptureEngine() = default;

void CaptureEngine::initialize(const QString &cameraIniPath) {
    timer = new QTimer(this);
    timer->setTimerType(Qt::PreciseTimer);
    connect(timer, &QTimer::timeout, this, &CaptureEngine::tick);

    const QFileInfo iniInfo(cameraIniPath);
    motorIniPath = iniInfo.dir().filePath("motor.ini");
    captureIniPath = iniInfo.dir().filePath("capture_tool.ini");

    // 恢复上次保存的采图软件相机参数（默认 10000 us / 3 dB / 20 fps）
    if (QFileInfo(captureIniPath).isReadable()) {
        QSettings saved(captureIniPath, QSettings::IniFormat);
        saved.setFallbacksEnabled(false);
        if (saved.status() == QSettings::NoError) {
            cameraCfg.exposureUs = saved.value("camera/exposureUs", cameraCfg.exposureUs).toInt();
            cameraCfg.gainDb = saved.value("camera/gainDb", cameraCfg.gainDb).toInt();
            cameraCfg.fps = saved.value("camera/fps", cameraCfg.fps).toInt();
        }
    }

    QSettings ini(cameraIniPath, QSettings::IniFormat);
    ini.setFallbacksEnabled(false);
    const bool iniReadable = iniInfo.isReadable() && ini.status() == QSettings::NoError;

    // 1. 初始化电机
    try {
        const auto mSource = iniReadable
            ? ini.value("motor/source", "rs485").toString().trimmed().toLower()
            : QStringLiteral("rs485");
        if (mSource != "simulator" && mSource != "rs485")
            throw std::runtime_error("Invalid [motor] source (rs485/simulator): " + mSource.toStdString());
        motorSource = mSource.toStdString();
        if (motorSource == "rs485") {
            devices.motor = makeRs485Motor();
            Rs485MotorConfig cfg;
            if (iniReadable) readRs485Settings(ini, cfg);
            if (QFileInfo(motorIniPath).isReadable()) {
                QSettings saved(motorIniPath, QSettings::IniFormat);
                saved.setFallbacksEnabled(false);
                if (saved.status() == QSettings::NoError) readRs485Settings(saved, cfg);
            }
            devices.motor->configureRs485(cfg);
            if (!cfg.portName.empty()) {
                try {
                    devices.motor->connect();
                    motorFault.clear();
                } catch (const std::exception &e) {
                    motorFault = e.what();
                }
            }
        } else {
            devices.motor = makeSimMotor();
            devices.motor->configure(simMotorCfg);
        }
    } catch (const std::exception &e) {
        motorFault = e.what();
        devices.motor.reset();
    }

    const std::string motorLabel = motorSource == "rs485" ? "RS485Motor" : "SimMirror";

    // 2. 初始化相机
    try {
        const auto source = ini.value("camera/source").toString().trimmed().toLower();
        if (!iniReadable || (source != "simulator" && source != "daheng"))
            throw std::runtime_error("缺少或无效的 [camera] source 配置: " + cameraIniPath.toStdString());
        cameraSource = source.toStdString();
        if (source == "daheng") {
            std::string name;
            devices.camera = makeDahengCamera(
                name, ini.value("camera/leftSerial").toString().trimmed().toStdString(),
                ini.value("camera/rightSerial").toString().trimmed().toStdString(),
                ini.value("camera/layout", "side_by_side").toString().trimmed().toLower().toStdString());
            deviceName = name + " + " + motorLabel;
        } else {
            devices.camera = makeSimCamera();
            deviceName = "SimStereo + " + motorLabel;
        }
        configureCamera(cameraCfg);
        setAcquiring(true);
    } catch (const std::exception &e) {
        cameraFault = e.what();
        devices.camera.reset();
    }

    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::configureCamera(CameraConfig c) {
    if (c.exposureUs < 100 || c.exposureUs > 50000 || c.gainDb < 0 || c.gainDb > 24 ||
        c.fps < 1 || c.fps > 90 || static_cast<std::int64_t>(c.fps) * c.exposureUs > 1000000)
        throw std::invalid_argument("相机参数越界，或曝光时间超过单帧周期（曝光 × 帧率 ≤ 1,000,000）");
    if (!devices.camera) throw std::runtime_error(cameraFault.empty() ? "相机不可用" : cameraFault);
    devices.camera->configure(c);
    cameraCfg = c;
    persistCameraConfig(c);
    timer->setInterval(qRound(1000.0 / c.fps));
    captureClock.start();
    captureCount = 0;
    captureFps = 0.0;
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::setAcquiring(bool enabled) {
    if (enabled == acquiring) return;
    if (enabled) {
        if (!devices.camera) throw std::runtime_error(cameraFault.empty() ? "相机不可用" : cameraFault);
        try {
            devices.camera->start();
        } catch (const std::exception &e) {
            cameraFault = e.what();
            std::lock_guard<std::mutex> lock(snapshotMutex);
            publishStateLocked();
            throw;
        }
        acquiring = true;
        cameraFault.clear();
        captureClock.start();
        previewClock.start();
        captureCount = 0;
        timer->start();
        tick();
    } else {
        stopScanCapture();
        timer->stop();
        if (devices.camera) devices.camera->stop();
        acquiring = false;
        captureFps = 0.0;
        std::lock_guard<std::mutex> lock(snapshotMutex);
        publishStateLocked();
    }
}

std::vector<SerialPortInfo> CaptureEngine::listSerialPorts() const {
    return rs485::listSerialPorts();
}

void CaptureEngine::configureMotor(MotorConfig m) {
    if (!(m.amplitudeDeg >= 1 && m.amplitudeDeg <= 20 && m.frequencyHz >= 0.05 && m.frequencyHz <= 5))
        throw std::invalid_argument("模拟振镜摆幅或频率越界");
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "电机不可用" : motorFault);
    devices.motor->configure(m);
    simMotorCfg = m;
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::configureRs485Motor(Rs485MotorConfig cfg) {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "电机不可用" : motorFault);
    devices.motor->configureRs485(cfg);
    motorFault.clear();
    persistRs485Config(cfg);
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::connectMotor() {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "电机不可用" : motorFault);
    try {
        devices.motor->connect();
        motorFault.clear();
    } catch (const std::exception &e) {
        motorFault = e.what();
        std::lock_guard<std::mutex> lock(snapshotMutex);
        publishStateLocked();
        throw;
    }
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::disconnectMotor() {
    stopScanCapture();
    if (devices.motor) devices.motor->disconnect();
    motorFault.clear();
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::stopMotor() {
    stopScanCapture();
    if (devices.motor) devices.motor->stop();
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::moveMotorTo(double angleDeg) {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "电机不可用" : motorFault);
    try {
        devices.motor->moveTo(angleDeg);
        motorFault.clear();
    } catch (const std::exception &e) {
        motorFault = e.what();
        std::lock_guard<std::mutex> lock(snapshotMutex);
        publishStateLocked();
        throw;
    }
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::returnMotorToStartFast() {
    stopScanCapture();
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "电机不可用" : motorFault);
    try {
        devices.motor->returnToStartFast();
        motorFault.clear();
    } catch (const std::exception &e) {
        motorFault = e.what();
        std::lock_guard<std::mutex> lock(snapshotMutex);
        publishStateLocked();
        throw;
    }
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

std::string CaptureEngine::startScanCapture(const SaveConfig &saveConfig) {
    if (!acquiring || !devices.camera)
        throw std::runtime_error("请先确保相机正常连接并开启采集。");
    if (!devices.motor)
        throw std::runtime_error(motorFault.empty() ? "电机未初始化" : motorFault);
    if (!devices.motor->isConnected())
        throw std::runtime_error("电机尚未连接，请先点击「电机配置」连接串口。");

    persistCaptureConfig(saveConfig);
    const std::string sessionDir = recorder.startSession(saveConfig);
    try {
        devices.motor->start();
        motorFault.clear();
        scanRecording = true;
    } catch (const std::exception &e) {
        recorder.finishRecording();
        motorFault = e.what();
        std::lock_guard<std::mutex> lock(snapshotMutex);
        publishStateLocked();
        throw;
    }
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
    return sessionDir;
}

void CaptureEngine::stopScanCapture() {
    if (scanRecording) {
        scanRecording = false;
        recorder.finishRecording();
    }
    if (devices.motor && devices.motor->isRunning()) {
        devices.motor->stop();
    }
    std::lock_guard<std::mutex> lock(snapshotMutex);
    publishStateLocked();
}

void CaptureEngine::waitForFlush() {
    recorder.waitForFlush();
}

SaveConfig CaptureEngine::loadSavedCaptureConfig() const {
    SaveConfig cfg;
    cfg.outputDir = QDir(QCoreApplication::applicationDirPath()).filePath("captures").toStdString();
    if (!captureIniPath.isEmpty() && QFileInfo(captureIniPath).isReadable()) {
        QSettings saved(captureIniPath, QSettings::IniFormat);
        saved.setFallbacksEnabled(false);
        if (saved.status() == QSettings::NoError) {
            const QString dir = saved.value("save/outputDir").toString().trimmed();
            if (!dir.isEmpty()) cfg.outputDir = dir.toStdString();
            cfg.createSessionFolder = saved.value("save/createSessionFolder", cfg.createSessionFolder).toBool();
            cfg.separateFolders = saved.value("save/separateFolders", cfg.separateFolders).toBool();
            cfg.leftPrefix = saved.value("save/leftPrefix", "l").toString().toStdString();
            cfg.rightPrefix = saved.value("save/rightPrefix", "r").toString().toStdString();
            cfg.startIndex = saved.value("save/startIndex", 1).toInt();
            cfg.zeroPadWidth = saved.value("save/zeroPadWidth", 0).toInt();
            cfg.format = keyToFormat(saved.value("save/format", "png").toString());
            cfg.maxBufferMB = saved.value("save/maxBufferMB", 2048).toInt();
        }
    }
    return cfg;
}

void CaptureEngine::persistCaptureConfig(const SaveConfig &cfg) const {
    if (captureIniPath.isEmpty()) return;
    QDir().mkpath(QFileInfo(captureIniPath).absolutePath());
    QSettings saved(captureIniPath, QSettings::IniFormat);
    saved.setFallbacksEnabled(false);
    saved.setValue("save/outputDir", QString::fromStdString(cfg.outputDir));
    saved.setValue("save/createSessionFolder", cfg.createSessionFolder);
    saved.setValue("save/separateFolders", cfg.separateFolders);
    saved.setValue("save/leftPrefix", QString::fromStdString(cfg.leftPrefix));
    saved.setValue("save/rightPrefix", QString::fromStdString(cfg.rightPrefix));
    saved.setValue("save/startIndex", cfg.startIndex);
    saved.setValue("save/zeroPadWidth", cfg.zeroPadWidth);
    saved.setValue("save/format", formatToKey(cfg.format));
    saved.setValue("save/maxBufferMB", cfg.maxBufferMB);
    saved.sync();
}

void CaptureEngine::persistCameraConfig(const CameraConfig &cfg) const {
    if (captureIniPath.isEmpty()) return;
    QDir().mkpath(QFileInfo(captureIniPath).absolutePath());
    QSettings saved(captureIniPath, QSettings::IniFormat);
    saved.setFallbacksEnabled(false);
    saved.setValue("camera/exposureUs", cfg.exposureUs);
    saved.setValue("camera/gainDb", cfg.gainDb);
    saved.setValue("camera/fps", cfg.fps);
    saved.sync();
}

void CaptureEngine::persistRs485Config(const Rs485MotorConfig &cfg) const {
    if (motorIniPath.isEmpty()) return;
    QDir().mkpath(QFileInfo(motorIniPath).absolutePath());
    QSettings saved(motorIniPath, QSettings::IniFormat);
    saved.setFallbacksEnabled(false);
    saved.setValue("motor/port", QString::fromStdString(cfg.portName));
    saved.setValue("motor/baudRate", cfg.baudRate);
    saved.setValue("motor/deviceAddress", cfg.deviceAddress);
    saved.setValue("motor/speedDegPerSec", cfg.speedDegPerSec);
    saved.setValue("motor/startAngleDeg", cfg.startAngleDeg);
    saved.setValue("motor/endAngleDeg", cfg.endAngleDeg);
    saved.setValue("motor/testAngleDeg", cfg.testAngleDeg);
    saved.sync();
}

void CaptureEngine::tick() {
    try {
        const double angle = devices.motor ? devices.motor->angleDeg() : 0.0;
        StereoFrame next = devices.camera->capture(angle);
        next.sequence = ++sequence;

        // UI 预览按 ~30 FPS 限频复制，避免高帧率采图时每帧多拷贝一次 2.5MB
        const bool updatePreview = !previewClock.isValid() || previewClock.elapsed() >= 33;
        StereoFrame previewCopy;
        if (updatePreview) {
            previewCopy = next;
            previewClock.restart();
        }

        // 电机处于正向扫描去程时，零拷贝将图像送入内存高速缓冲队列；
        // 去程结束后（进入高速回程或空闲）立即停止采图并由后台写盘线程池继续刷完缓冲区。
        if (scanRecording) {
            if (devices.motor && devices.motor->isScanning()) {
                recorder.enqueue(std::move(next));
            } else {
                scanRecording = false;
                recorder.finishRecording();
            }
        }

        ++captureCount;
        const auto elapsed = captureClock.elapsed();
        if (elapsed >= 1000) {
            captureFps = captureCount * 1000.0 / elapsed;
            captureCount = 0;
            captureClock.restart();
        }

        std::lock_guard<std::mutex> lock(snapshotMutex);
        if (updatePreview) published.previewFrame = std::move(previewCopy);
        publishStateLocked();
    } catch (const std::exception &e) {
        cameraFault = e.what();
        scanRecording = false;
        recorder.finishRecording();
        timer->stop();
        if (devices.camera) devices.camera->stop();
        acquiring = false;
        captureFps = 0.0;
        std::lock_guard<std::mutex> lock(snapshotMutex);
        published.previewFrame = {};
        publishStateLocked();
    }
}

void CaptureEngine::publishStateLocked() {
    published.camera = cameraCfg;
    published.simMotor = simMotorCfg;
    published.acquiring = acquiring;
    published.scanRecording = scanRecording;
    published.cameraSource = cameraSource;
    published.device = deviceName;
    published.cameraFault = cameraFault;
    published.captureFps = captureFps;
    published.sequence = sequence;
    published.recorder = recorder.stats();

    MotorState ms;
    ms.source = motorSource;
    ms.fault = motorFault;
    if (!devices.motor) {
        ms.mode = "unavailable";
    } else {
        ms.source = devices.motor->source();
        ms.mode = devices.motor->mode();
        ms.stage = devices.motor->stage();
        ms.connected = devices.motor->isConnected();
        ms.running = devices.motor->isRunning();
        ms.scanning = devices.motor->isScanning();
        ms.angleDeg = devices.motor->angleDeg();
        ms.rs485 = devices.motor->rs485Config();
    }
    published.motorState = std::move(ms);
}

CaptureSnapshot CaptureEngine::snapshot(std::uint64_t lastPreviewSeq) const {
    std::lock_guard<std::mutex> lock(snapshotMutex);
    CaptureSnapshot out = published;
    // 如果 UI 已经绘制过当前预览帧，跳过大像素数组拷贝
    if (published.previewFrame.sequence == lastPreviewSeq) {
        out.previewFrame.left.clear();
        out.previewFrame.right.clear();
    }
    return out;
}

void CaptureEngine::shutdown() {
    stopScanCapture();
    if (devices.motor) {
        devices.motor->stop();
        devices.motor->disconnect();
    }
    if (timer) timer->stop();
    if (devices.camera) devices.camera->stop();
    acquiring = false;
    // 确保退出前内存缓冲区里所有已采集图像全部写完落盘
    recorder.waitForFlush();
}

}
