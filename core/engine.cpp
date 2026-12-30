#include "engine.hpp"
#include "motor/rs485.hpp"
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSettings>
#include <cmath>
#include <stdexcept>

namespace luma {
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

void readCenterlineSettings(QSettings &ini, CenterlineConfig &cfg) {
    if (ini.contains("reconstruction/algorithm"))
        cfg.algorithm = ini.value("reconstruction/algorithm").toString().trimmed().toStdString();
    if (ini.contains("reconstruction/grayThreshold"))
        cfg.grayThreshold = ini.value("reconstruction/grayThreshold", cfg.grayThreshold).toInt();
    if (ini.contains("reconstruction/gaussianKernelSize"))
        cfg.gaussianKernelSize = ini.value("reconstruction/gaussianKernelSize", cfg.gaussianKernelSize).toInt();
    if (ini.contains("reconstruction/minimumBrightPixels"))
        cfg.minimumBrightPixels = ini.value("reconstruction/minimumBrightPixels", cfg.minimumBrightPixels).toInt();
}
}

Engine::Engine() : reconstruction(std::make_unique<ReconstructionService>()) {}
Engine::~Engine() = default;

void Engine::initialize(const QString &cameraIni) {
    timer = new QTimer(this);
    timer->setTimerType(Qt::PreciseTimer);
    connect(timer, &QTimer::timeout, this, &Engine::tick);

    const QFileInfo iniInfo(cameraIni);
    motorIniPath = iniInfo.dir().filePath("motor.ini");
    reconstructionIniPath = iniInfo.dir().filePath("reconstruction.ini");

    QSettings ini(cameraIni, QSettings::IniFormat);
    ini.setFallbacksEnabled(false);
    const bool iniReadable = iniInfo.isReadable() && ini.status() == QSettings::NoError;

    // 0. 可选加载中心线配置与启动标定文件
    {
        CenterlineConfig clCfg;
        if (iniReadable) readCenterlineSettings(ini, clCfg);
        if (QFileInfo(reconstructionIniPath).isReadable()) {
            QSettings saved(reconstructionIniPath, QSettings::IniFormat);
            saved.setFallbacksEnabled(false);
            if (saved.status() == QSettings::NoError) readCenterlineSettings(saved, clCfg);
        }
        try {
            reconstruction->configureCenterline(clCfg);
        } catch (...) {
        }
    }
    if (iniReadable) {
        const QString calibFile = ini.value("reconstruction/calibrationFile").toString().trimmed();
        if (!calibFile.isEmpty()) {
            const QString resolved = QFileInfo(calibFile).isAbsolute()
                ? calibFile : iniInfo.dir().filePath(calibFile);
            QFile file(resolved);
            if (file.open(QIODevice::ReadOnly) && file.size() <= 128 * 1024) {
                try {
                    reconstruction->loadCalibrationYaml(file.readAll().toStdString());
                } catch (...) {
                }
            }
        }
    }

    // 1. 初始化扫描电机（未配置 [motor] 时默认使用 simulator，保持既有配置与测试兼容）
    try {
        const auto mSource = iniReadable
            ? ini.value("motor/source", "simulator").toString().trimmed().toLower()
            : QStringLiteral("simulator");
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
            configureMotor(state.motor);
        }
    } catch (const std::exception &e) {
        motorFault = e.what();
        devices.motor.reset();
    }

    const std::string motorLabel = motorSource == "rs485" ? "RS485Motor" : "SimMirror";

    // 2. 初始化相机（相机异常与电机异常互相隔离）
    try {
        const auto source = ini.value("camera/source").toString().trimmed().toLower();
        if (!iniReadable || (source != "simulator" && source != "daheng"))
            throw std::runtime_error("Invalid or missing [camera] source (daheng/simulator): " + cameraIni.toStdString());
        state.cameraSource = source.toStdString();
        if (source == "daheng") {
            state.device = "Daheng";
            std::string name;
            devices.camera = makeDahengCamera(name, ini.value("camera/leftSerial").toString().trimmed().toStdString(),
                                              ini.value("camera/rightSerial").toString().trimmed().toStdString(),
                                              ini.value("camera/layout", "side_by_side").toString().trimmed().toLower().toStdString());
            state.device = name + " + " + motorLabel;
        } else {
            devices.camera = makeSimCamera();
            state.device = "SimStereo + " + motorLabel;
        }
        configureCamera(state.camera);
        setAcquiring(true);
        // 仅模拟振镜在启动时自动摆动；真实 RS485 电机需人工确认后再启动，避免上电误动。
        if (state.acquiring && motorSource == "simulator") setSweeping(true);
    } catch (const std::exception &e) {
        state.fault = e.what();
        devices.camera.reset();
    }
}

void Engine::maybeStartReconstructionSession() {
    if (state.acquiring && reconstruction && reconstruction->hasCalibration()) {
        reconstruction->beginSession();
        feedingReconstruction = true;
    } else {
        feedingReconstruction = false;
    }
}

void Engine::maybeFinishReconstructionSession() {
    if (feedingReconstruction && reconstruction) {
        reconstruction->finishSession();
        feedingReconstruction = false;
    }
}

void Engine::configureCamera(CameraConfig c) {
    if (c.exposureUs < 100 || c.exposureUs > 20000 || c.gainDb < 0 || c.gainDb > 24 ||
        c.fps < 1 || c.fps > 90 || c.fps * c.exposureUs > 1000000)
        throw std::invalid_argument("Invalid camera settings or exposure longer than frame period");
    if (!devices.camera) throw std::runtime_error(state.fault);
    devices.camera->configure(c);
    state.camera = c;
    timer->setInterval(qRound(1000. / c.fps));
    captureClock.start();
    captureCount = 0;
    state.captureFps = 0;
}

void Engine::configureMotor(MotorConfig m) {
    if (!(m.amplitudeDeg >= 1 && m.amplitudeDeg <= 20 && m.frequencyHz >= .05 && m.frequencyHz <= 5))
        throw std::invalid_argument("Invalid mirror amplitude or frequency");
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    devices.motor->configure(m);
    state.motor = m;
}

void Engine::setAcquiring(bool enabled) {
    if (enabled == state.acquiring) return;
    if (enabled) {
        if (!devices.camera) throw std::runtime_error(state.fault);
        try {
            devices.camera->start();
        } catch (const std::exception &e) {
            state.fault = e.what();
            frame = {};
            throw;
        }
        state.acquiring = true;
        state.fault.clear();
        captureClock.start();
        captureCount = 0;
        timer->start();
        tick();
        if (!state.acquiring) throw std::runtime_error(state.fault);
    } else {
        maybeFinishReconstructionSession();
        timer->stop();
        if (devices.camera) devices.camera->stop();
        state.acquiring = false;
        state.captureFps = 0;
    }
}

void Engine::setSweeping(bool enabled) {
    if (!devices.motor) {
        if (!enabled) { state.sweeping = false; return; }
        throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    }
    if (enabled) {
        if (devices.motor->isRunning()) return;
        try {
            devices.motor->start();
            motorFault.clear();
            state.sweeping = true;
            maybeStartReconstructionSession();
        } catch (const std::exception &e) {
            motorFault = e.what();
            throw;
        }
    } else {
        maybeFinishReconstructionSession();
        devices.motor->stop();
        state.sweeping = false;
    }
}

MotorState Engine::motorStatus() const {
    MotorState s;
    s.source = motorSource;
    s.fault = motorFault;
    if (!devices.motor) {
        s.mode = "unavailable";
        return s;
    }
    s.source = devices.motor->source();
    s.mode = devices.motor->mode();
    s.stage = devices.motor->stage();
    s.connected = devices.motor->isConnected();
    s.running = devices.motor->isRunning();
    s.scanning = devices.motor->isScanning();
    s.angleDeg = devices.motor->angleDeg();
    s.rs485 = devices.motor->rs485Config();
    return s;
}

std::vector<SerialPortInfo> Engine::listSerialPorts() const {
    return rs485::listSerialPorts();
}

void Engine::persistRs485Config(const Rs485MotorConfig &config) const {
    if (motorIniPath.isEmpty()) return;
    QDir().mkpath(QFileInfo(motorIniPath).absolutePath());
    QSettings saved(motorIniPath, QSettings::IniFormat);
    saved.setFallbacksEnabled(false);
    saved.setValue("motor/port", QString::fromStdString(config.portName));
    saved.setValue("motor/baudRate", config.baudRate);
    saved.setValue("motor/deviceAddress", config.deviceAddress);
    saved.setValue("motor/speedDegPerSec", config.speedDegPerSec);
    saved.setValue("motor/startAngleDeg", config.startAngleDeg);
    saved.setValue("motor/endAngleDeg", config.endAngleDeg);
    saved.setValue("motor/testAngleDeg", config.testAngleDeg);
    saved.sync();
}

void Engine::configureRs485Motor(Rs485MotorConfig settings) {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    devices.motor->configureRs485(settings);
    motorFault.clear();
    persistRs485Config(settings);
}

void Engine::connectMotor() {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    try {
        devices.motor->connect();
        motorFault.clear();
    } catch (const std::exception &e) {
        motorFault = e.what();
        throw;
    }
}

void Engine::disconnectMotor() {
    maybeFinishReconstructionSession();
    if (!devices.motor) return;
    devices.motor->disconnect();
    state.sweeping = false;
    motorFault.clear();
}

void Engine::startMotorScan() {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    try {
        devices.motor->start();
        motorFault.clear();
        state.sweeping = devices.motor->isRunning();
        maybeStartReconstructionSession();
    } catch (const std::exception &e) {
        motorFault = e.what();
        throw;
    }
}

void Engine::stopMotor() {
    maybeFinishReconstructionSession();
    if (!devices.motor) return;
    devices.motor->stop();
    state.sweeping = false;
}

void Engine::moveMotorTo(double angleDeg) {
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    try {
        devices.motor->moveTo(angleDeg);
        motorFault.clear();
        state.sweeping = devices.motor->isRunning();
    } catch (const std::exception &e) {
        motorFault = e.what();
        throw;
    }
}

void Engine::returnMotorToStartFast() {
    maybeFinishReconstructionSession();
    if (!devices.motor) throw std::runtime_error(motorFault.empty() ? "Motor unavailable" : motorFault);
    try {
        devices.motor->returnToStartFast();
        motorFault.clear();
        state.sweeping = devices.motor->isRunning();
    } catch (const std::exception &e) {
        motorFault = e.what();
        throw;
    }
}

ReconstructionState Engine::reconstructionStatus() const {
    return reconstruction ? reconstruction->status() : ReconstructionState{};
}

std::vector<CenterlineAlgorithmInfo> Engine::listCenterlineAlgorithms() const {
    return reconstruction ? reconstruction->listAlgorithms() : std::vector<CenterlineAlgorithmInfo>{};
}

void Engine::persistCenterlineConfig(const CenterlineConfig &config) const {
    if (reconstructionIniPath.isEmpty()) return;
    QDir().mkpath(QFileInfo(reconstructionIniPath).absolutePath());
    QSettings saved(reconstructionIniPath, QSettings::IniFormat);
    saved.setFallbacksEnabled(false);
    saved.setValue("reconstruction/algorithm", QString::fromStdString(config.algorithm));
    saved.setValue("reconstruction/grayThreshold", config.grayThreshold);
    saved.setValue("reconstruction/gaussianKernelSize", config.gaussianKernelSize);
    saved.setValue("reconstruction/minimumBrightPixels", config.minimumBrightPixels);
    saved.sync();
}

void Engine::configureCenterline(CenterlineConfig config) {
    if (!reconstruction) throw std::runtime_error("Reconstruction service unavailable");
    reconstruction->configureCenterline(config);
    persistCenterlineConfig(config);
}

void Engine::loadReconstructionCalibration(const CalibrationResult &calibration) {
    if (reconstruction) reconstruction->loadCalibration(calibration);
}

void Engine::loadReconstructionCalibrationYaml(const std::string &yaml) {
    if (!reconstruction) throw std::runtime_error("Reconstruction service unavailable");
    reconstruction->loadCalibrationYaml(yaml);
}

void Engine::clearPointCloud() {
    if (reconstruction) reconstruction->clearCloud();
}

Cloud Engine::fullPointCloud() const {
    return reconstruction ? reconstruction->fullCloud() : Cloud{};
}

void Engine::tick() {
    try {
        const double angle = devices.motor ? devices.motor->angleDeg() : 0.0;
        auto next = devices.camera->capture(angle);
        next.sequence = state.sequence + 1;

        // 电机处于正向扫描去程且相机正在采集时，持续把双目帧非阻塞投递给独立算法线程；
        // 去程结束后（进入高速回程或空闲）立即结束投递，由算法线程处理完队列剩余帧。
        if (feedingReconstruction && reconstruction) {
            if (devices.motor && devices.motor->isScanning()) {
                reconstruction->enqueueFrame(next);
            } else {
                maybeFinishReconstructionSession();
            }
        }

        state.sequence = next.sequence;
        frame = std::move(next);
        ++captureCount;
        const auto elapsed = captureClock.elapsed();
        if (elapsed >= 1000) {
            state.captureFps = captureCount * 1000. / elapsed;
            captureCount = 0;
            captureClock.restart();
        }
    } catch (const std::exception &e) {
        state.fault = e.what();
        frame = {};
        shutdown();
    }
}

Status Engine::status() const {
    Status s = state;
    s.motorState = motorStatus();
    s.reconstruction = reconstructionStatus();
    s.algorithmReady = s.reconstruction.calibrationLoaded;
    s.angleDeg = s.motorState.angleDeg;
    s.sweeping = s.motorState.running;
    return s;
}

Preview Engine::preview() const {
    return {status(), frame, reconstruction ? reconstruction->previewCloud() : Cloud{}};
}

void Engine::shutdown() {
    maybeFinishReconstructionSession();
    if (devices.motor) {
        devices.motor->stop();
        devices.motor->disconnect();
    }
    state.sweeping = false;
    setAcquiring(false);
}
}
