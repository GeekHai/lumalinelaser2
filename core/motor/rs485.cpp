#include "rs485.hpp"
#include "../devices.hpp"
#include <QByteArray>
#include <QElapsedTimer>
#include <QFile>
#include <QIODevice>
#include <QObject>
#include <QSerialPort>
#include <QSerialPortInfo>
#include <QTimer>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace luma {
namespace rs485 {
namespace {
void appendLittleEndian(std::vector<std::uint8_t> &out, std::uint64_t value, int byteCount) {
    for (int i = 0; i < byteCount; ++i)
        out.push_back(static_cast<std::uint8_t>((value >> (i * 8)) & 0xFFu));
}

bool isCh340Port(const QSerialPortInfo &info) {
    const QString text = info.description() + " " + info.manufacturer();
    const bool namedCh340 = text.contains("CH340", Qt::CaseInsensitive);
    const bool commonId = info.hasVendorIdentifier() && info.vendorIdentifier() == 0x1A86 &&
                          info.hasProductIdentifier() && info.productIdentifier() == 0x7523;
    return namedCh340 || commonId;
}

bool fixtureEnabled() {
    return !qEnvironmentVariable("LUMA_MOTOR_FIXTURE").isEmpty();
}
}

std::uint8_t checksum(const std::vector<std::uint8_t> &data) {
    std::uint8_t sum = 0;
    for (const auto b : data) sum = static_cast<std::uint8_t>(sum + b);
    return sum;
}

double protocolAngle(double angleDeg) {
    return std::clamp(angleDeg, 0.0, 359.99);
}

std::uint32_t degreesToRawAngle(double angleDeg) {
    return static_cast<std::uint32_t>(std::llround(protocolAngle(angleDeg) * 100.0));
}

std::uint32_t speedToRaw(double speedDegPerSec) {
    return static_cast<std::uint32_t>(std::llround(std::max(0.0, speedDegPerSec) * 100.0));
}

double scanDistanceDeg(double startAngleDeg, double endAngleDeg) {
    const double distance = endAngleDeg - startAngleDeg;
    return distance >= 0.0 ? distance : distance + 360.0;
}

int expectedDurationMs(double distanceDeg, double speedDegPerSec) {
    const double dps = std::max(1.0, speedDegPerSec);
    return std::max(1, static_cast<int>(std::llround(distanceDeg / dps * 1000.0)));
}

void validateConfig(const Rs485MotorConfig &c) {
    if (c.baudRate < 1 || c.baudRate > 4000000)
        throw std::invalid_argument("波特率必须在 1 到 4000000 之间。");
    if (c.deviceAddress < 1 || c.deviceAddress > 32)
        throw std::invalid_argument("电机地址必须在 1 到 32 之间。");
    if (!std::isfinite(c.speedDegPerSec) || c.speedDegPerSec < 0.01 || c.speedDegPerSec > 3600.0)
        throw std::invalid_argument("电机速度必须在 0.01 到 3600 度/秒之间。");
    for (const double angle : {c.startAngleDeg, c.endAngleDeg, c.testAngleDeg}) {
        if (!std::isfinite(angle) || angle < 0.0 || angle > 360.0)
            throw std::invalid_argument("角度参数必须在 0 到 360 度之间。");
    }
}

std::vector<std::uint8_t> makeFrame(std::uint8_t command, std::uint8_t deviceAddress,
                                    const std::vector<std::uint8_t> &payload) {
    if (payload.size() > 255)
        throw std::invalid_argument("RS485 payload is too large.");
    std::vector<std::uint8_t> frame;
    frame.reserve(5 + payload.size() + (payload.empty() ? 0 : 1));
    frame.push_back(kFrameHeader);
    frame.push_back(command);
    frame.push_back(deviceAddress);
    frame.push_back(static_cast<std::uint8_t>(payload.size()));
    frame.push_back(checksum(frame));
    if (!payload.empty()) {
        frame.insert(frame.end(), payload.begin(), payload.end());
        frame.push_back(checksum(payload));
    }
    return frame;
}

std::vector<std::uint8_t> makeStopFrame(std::uint8_t deviceAddress) {
    return makeFrame(kMotorStop, deviceAddress, {});
}

std::vector<std::uint8_t> makePositionFrame(std::uint8_t deviceAddress, double angleDeg,
                                            bool reverse, double speedDegPerSec) {
    std::vector<std::uint8_t> payload;
    payload.reserve(8);
    payload.push_back(reverse ? 0x01u : 0x00u);
    appendLittleEndian(payload, degreesToRawAngle(angleDeg), 3);
    appendLittleEndian(payload, speedToRaw(speedDegPerSec), 4);
    return makeFrame(kSingleLoopAngleControl2, deviceAddress, payload);
}

std::vector<SerialPortInfo> listSerialPorts() {
    if (fixtureEnabled()) {
        return {
            {"COM_TEST", "USB-SERIAL CH340 (Virtual Fixture)", "wch.cn", true},
            {"COM_AUX", "Virtual Auxiliary Serial Port", "Test", false},
        };
    }
    std::vector<SerialPortInfo> result;
    for (const auto &info : QSerialPortInfo::availablePorts()) {
        result.push_back({
            info.portName().toStdString(),
            info.description().toStdString(),
            info.manufacturer().toStdString(),
            isCh340Port(info),
        });
    }
    return result;
}
}

namespace {
class ISerialTransport {
public:
    virtual ~ISerialTransport() = default;
    virtual void open(const std::string &portName, int baudRate) = 0;
    virtual void close() noexcept = 0;
    virtual bool isOpen() const = 0;
    virtual void write(const std::vector<std::uint8_t> &frame) = 0;
};

class QtSerialTransport final : public ISerialTransport {
public:
    QtSerialTransport() {
        // 当前版本不解析位置状态回复，只清空串口接收缓冲，避免缓冲区持续增长。
        QObject::connect(&port_, &QSerialPort::readyRead, [this] { port_.readAll(); });
    }
    void open(const std::string &portName, int baudRate) override {
        if (port_.isOpen()) return;
        port_.setPortName(QString::fromStdString(portName));
        port_.setBaudRate(baudRate);
        port_.setDataBits(QSerialPort::Data8);
        port_.setParity(QSerialPort::NoParity);
        port_.setStopBits(QSerialPort::OneStop);
        port_.setFlowControl(QSerialPort::NoFlowControl);
        if (!port_.open(QIODevice::ReadWrite))
            throw std::runtime_error("电机串口打开失败: " + port_.errorString().toStdString());
    }
    void close() noexcept override {
        if (port_.isOpen()) port_.close();
    }
    bool isOpen() const override { return port_.isOpen(); }
    void write(const std::vector<std::uint8_t> &frame) override {
        const QByteArray bytes(reinterpret_cast<const char *>(frame.data()), int(frame.size()));
        const qint64 written = port_.write(bytes);
        if (written != bytes.size() || !port_.waitForBytesWritten(500))
            throw std::runtime_error("电机指令发送失败: " + port_.errorString().toStdString());
    }
private:
    QSerialPort port_;
};

// 仅在隔离测试环境变量 LUMA_MOTOR_FIXTURE 开启时启用，不访问任何真实串口。
class FixtureSerialTransport final : public ISerialTransport {
public:
    void open(const std::string &portName, int baudRate) override {
        if (open_) return;
        if (portName != "COM_TEST" && portName != "COM_AUX")
            throw std::runtime_error("电机串口打开失败: 虚拟测试串口不存在 (" + portName + ")");
        if (baudRate < 1 || baudRate > 4000000)
            throw std::runtime_error("电机串口打开失败: 波特率无效");
        open_ = true;
    }
    void close() noexcept override { open_ = false; }
    bool isOpen() const override { return open_; }
    void write(const std::vector<std::uint8_t> &frame) override {
        if (!open_) throw std::runtime_error("电机串口尚未连接。");
        const auto logPath = qEnvironmentVariable("LUMA_MOTOR_FRAME_LOG");
        if (logPath.isEmpty()) return;
        QFile file(logPath);
        if (file.open(QIODevice::WriteOnly | QIODevice::Append)) {
            const QByteArray hex = QByteArray(reinterpret_cast<const char *>(frame.data()),
                                              int(frame.size())).toHex(' ').toUpper();
            file.write(hex + "\n");
        }
    }
private:
    bool open_ = false;
};

class Rs485Motor final : public IMotor {
public:
    explicit Rs485Motor(std::unique_ptr<ISerialTransport> transport)
        : transport_(std::move(transport)) {
        movementTimer_.setSingleShot(true);
        movementTimer_.setTimerType(Qt::PreciseTimer);
        QObject::connect(&movementTimer_, &QTimer::timeout, [this] { handleTimedArrival(); });
    }
    ~Rs485Motor() override { disconnect(); }

    std::string source() const override { return "rs485"; }
    std::string mode() const override { return "Single Loop Angle Control2 (0xA6)"; }
    std::string stage() const override {
        switch (stage_) {
        case Stage::Idle: return "idle";
        case Stage::MoveOnly: return "move";
        case Stage::Outward: return "outward";
        case Stage::Returning: return "returning";
        }
        return "idle";
    }
    bool isConnected() const override { return transport_->isOpen(); }
    bool isRunning() const override { return running_; }
    bool isScanning() const override { return running_ && stage_ == Stage::Outward; }
    double angleDeg() const override {
        if (!running_ || !moveClock_.isValid() || moveDurationMs_ <= 0) return currentAngleDeg_;
        const double progress = std::clamp(double(moveClock_.elapsed()) / moveDurationMs_, 0.0, 1.0);
        if (stage_ == Stage::Outward) {
            const double angle = std::fmod(moveOriginAngle_ + moveDistance_ * progress, 360.0);
            return angle < 0.0 ? angle + 360.0 : angle;
        }
        if (stage_ == Stage::Returning) {
            const double angle = std::fmod(moveOriginAngle_ - moveDistance_ * progress, 360.0);
            return angle < 0.0 ? angle + 360.0 : angle;
        }
        return moveTargetAngle_;
    }
    Rs485MotorConfig rs485Config() const override { return settings_; }

    void configure(MotorConfig) override {
        throw std::invalid_argument("当前电机源为 rs485，请使用 RS485 电机配置接口或将 camera.ini 中 [motor] source 改为 simulator。");
    }
    void configureRs485(const Rs485MotorConfig &config) override {
        rs485::validateConfig(config);
        const bool reopen = settings_.portName != config.portName || settings_.baudRate != config.baudRate;
        settings_ = config;
        if (reopen && transport_->isOpen()) disconnect();
    }
    void connect() override {
        if (transport_->isOpen()) return;
        if (settings_.portName.empty())
            throw std::runtime_error("电机串口未选择。");
        transport_->open(settings_.portName, settings_.baudRate);
    }
    void disconnect() noexcept override {
        finishMove();
        transport_->close();
    }
    void start() override {
        requireConnected();
        startAngle_ = rs485::protocolAngle(settings_.startAngleDeg);
        endAngle_ = rs485::protocolAngle(settings_.endAngleDeg);
        if (rs485::degreesToRawAngle(startAngle_) == rs485::degreesToRawAngle(endAngle_))
            throw std::invalid_argument("起始角度和终止角度不能相同。");
        // 扫描固定正向到终止位，理论到时后自动高速返回起始位。
        beginMove(startAngle_, endAngle_, false, Stage::Outward,
                  rs485::scanDistanceDeg(startAngle_, endAngle_), settings_.speedDegPerSec);
    }
    void stop() noexcept override {
        currentAngleDeg_ = angleDeg();
        finishMove();
        if (transport_->isOpen()) {
            try {
                transport_->write(rs485::makeStopFrame(static_cast<std::uint8_t>(settings_.deviceAddress)));
            } catch (...) {
            }
        }
    }
    void moveTo(double angleDeg) override {
        if (!std::isfinite(angleDeg) || angleDeg < 0.0 || angleDeg > 360.0)
            throw std::invalid_argument("目标角度必须在 0 到 360 度之间。");
        requireConnected();
        const double target = rs485::protocolAngle(angleDeg);
        beginMove(currentAngleDeg_, target, false, Stage::MoveOnly, 360.0, settings_.speedDegPerSec);
    }
    void returnToStartFast() override {
        requireConnected();
        const double startAngle = rs485::protocolAngle(settings_.startAngleDeg);
        const double endAngle = rs485::protocolAngle(settings_.endAngleDeg);
        const double distance = rs485::scanDistanceDeg(startAngle, endAngle);
        beginMove(currentAngleDeg_, startAngle, true, Stage::Returning,
                  distance > 0.0 ? distance : 360.0, rs485::kFastReturnSpeedDegPerSec);
    }

private:
    enum class Stage { Idle, MoveOnly, Outward, Returning };

    void requireConnected() const {
        if (!transport_->isOpen())
            throw std::runtime_error("电机串口尚未连接。");
    }
    void beginMove(double originAngle, double targetAngle, bool reverse, Stage stage,
                   double distance, double speedDegPerSec) {
        transport_->write(rs485::makePositionFrame(
            static_cast<std::uint8_t>(settings_.deviceAddress), targetAngle, reverse, speedDegPerSec));
        stage_ = stage;
        running_ = true;
        moveOriginAngle_ = originAngle;
        moveTargetAngle_ = targetAngle;
        moveDistance_ = distance;
        moveDurationMs_ = rs485::expectedDurationMs(distance, speedDegPerSec);
        moveClock_.restart();
        movementTimer_.start(moveDurationMs_);
    }
    void handleTimedArrival() {
        currentAngleDeg_ = moveTargetAngle_;
        if (stage_ == Stage::Outward) {
            try {
                beginMove(endAngle_, startAngle_, true, Stage::Returning,
                          rs485::scanDistanceDeg(startAngle_, endAngle_), rs485::kFastReturnSpeedDegPerSec);
            } catch (...) {
                finishMove();
            }
            return;
        }
        finishMove();
    }
    void finishMove() noexcept {
        movementTimer_.stop();
        stage_ = Stage::Idle;
        running_ = false;
        moveDurationMs_ = 0;
    }

    std::unique_ptr<ISerialTransport> transport_;
    Rs485MotorConfig settings_;
    QTimer movementTimer_;
    QElapsedTimer moveClock_;
    Stage stage_ = Stage::Idle;
    bool running_ = false;
    double startAngle_ = 0.0;
    double endAngle_ = 359.99;
    double currentAngleDeg_ = 0.0;
    double moveOriginAngle_ = 0.0;
    double moveTargetAngle_ = 0.0;
    double moveDistance_ = 0.0;
    int moveDurationMs_ = 0;
};
}

std::unique_ptr<IMotor> makeRs485Motor() {
    if (rs485::fixtureEnabled())
        return std::make_unique<Rs485Motor>(std::make_unique<FixtureSerialTransport>());
    return std::make_unique<Rs485Motor>(std::make_unique<QtSerialTransport>());
}
}
