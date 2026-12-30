#include "core/devices.hpp"
#include "core/motor/rs485.hpp"
#include <QCoreApplication>
#include <QEventLoop>
#include <QFile>
#include <QTemporaryDir>
#include <QTimer>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void testProtocolFrames() {
    using namespace luma::rs485;

    // 1. Stop frame: 0x3E 0x81 addr=1 len=0 sum=(0x3E+0x81+0x01+0x00)=0xC0
    const auto stop = makeStopFrame(1);
    const std::vector<std::uint8_t> expectedStop{0x3E, 0x81, 0x01, 0x00, 0xC0};
    require(stop == expectedStop, "Stop frame mismatch");

    // 2. Position frame: addr=1, angle=90.00 deg (9000 = 0x002328), reverse=false, speed=180.00 dps (18000 = 0x004650)
    // Header: 3E A6 01 08 -> sum = (0x3E + 0xA6 + 0x01 + 0x08) & 0xFF = 0xED
    // Payload: 00 | 28 23 00 | 50 46 00 00 -> sum = (0x28 + 0x23 + 0x50 + 0x46) & 0xFF = 0xE1
    const auto pos = makePositionFrame(1, 90.0, false, 180.0);
    const std::vector<std::uint8_t> expectedPos{
        0x3E, 0xA6, 0x01, 0x08, 0xED,
        0x00, 0x28, 0x23, 0x00, 0x50, 0x46, 0x00, 0x00, 0xE1
    };
    require(pos == expectedPos, "Forward position frame mismatch");

    // 3. Fast return frame: addr=2, angle=0.0, reverse=true (0x01), speed=72000 dps (7200000 = 0x006DDD00)
    // Header: 3E A6 02 08 -> sum = 0xEE
    // Payload: 01 | 00 00 00 | 00 DD 6D 00 -> sum = (0x01 + 0xDD + 0x6D) & 0xFF = 0x4B
    const auto fastRet = makePositionFrame(2, 0.0, true, kFastReturnSpeedDegPerSec);
    const std::vector<std::uint8_t> expectedFastRet{
        0x3E, 0xA6, 0x02, 0x08, 0xEE,
        0x01, 0x00, 0x00, 0x00, 0x00, 0xDD, 0x6D, 0x00, 0x4B
    };
    require(fastRet == expectedFastRet, "Fast return frame mismatch");

    // 4. Angle clamping (360.0 -> 359.99 -> 35999) and wrap-around distance
    require(degreesToRawAngle(360.0) == 35999, "Angle clamp mismatch");
    require(std::abs(scanDistanceDeg(350.0, 10.0) - 20.0) < 1e-9, "Wrap distance mismatch");
    require(expectedDurationMs(90.0, 180.0) == 500, "Expected duration mismatch");

    // 5. Validation checks
    luma::Rs485MotorConfig bad;
    bad.deviceAddress = 33;
    bool threw = false;
    try { validateConfig(bad); } catch (const std::invalid_argument &) { threw = true; }
    require(threw, "Expected invalid_argument for address=33");

    bad = {};
    bad.speedDegPerSec = 0.0;
    threw = false;
    try { validateConfig(bad); } catch (const std::invalid_argument &) { threw = true; }
    require(threw, "Expected invalid_argument for speed=0");
}

void testStateMachineWithFixture(int argc, char **argv) {
    QTemporaryDir dir;
    require(dir.isValid(), "Failed to create temp dir");
    const QString logPath = dir.filePath("frames.log");
    qputenv("LUMA_MOTOR_FIXTURE", "1");
    qputenv("LUMA_MOTOR_FRAME_LOG", logPath.toUtf8());

    QCoreApplication app(argc, argv);
    auto ports = luma::rs485::listSerialPorts();
    require(ports.size() == 2 && ports[0].portName == "COM_TEST" && ports[0].ch340, "Fixture ports mismatch");

    auto motor = luma::makeRs485Motor();
    require(motor->source() == "rs485" && !motor->isConnected() && motor->stage() == "idle", "Initial state mismatch");

    luma::Rs485MotorConfig cfg;
    cfg.portName = "COM_TEST";
    cfg.baudRate = 115200;
    cfg.deviceAddress = 1;
    cfg.speedDegPerSec = 360.0; // 36 deg -> 100 ms outward stroke
    cfg.startAngleDeg = 10.0;
    cfg.endAngleDeg = 46.0;
    cfg.testAngleDeg = 25.0;
    motor->configureRs485(cfg);
    motor->connect();
    require(motor->isConnected(), "Motor should be connected");

    // Start scan -> outward -> auto fast return -> idle
    motor->start();
    require(motor->isRunning() && motor->isScanning() && motor->stage() == "outward", "Should be in outward stage");

    QEventLoop loop;
    QTimer::singleShot(300, &loop, &QEventLoop::quit);
    loop.exec();
    require(!motor->isRunning() && !motor->isScanning() && motor->stage() == "idle", "Should finish return to idle");

    // Single-point move then immediate stop
    motor->moveTo(25.0);
    require(motor->isRunning() && !motor->isScanning() && motor->stage() == "move", "Should be in move stage");
    motor->stop();
    require(!motor->isRunning() && motor->stage() == "idle", "Should stop immediately");
    motor->disconnect();
    require(!motor->isConnected(), "Should disconnect cleanly");

    QFile log(logPath);
    require(log.open(QIODevice::ReadOnly), "Failed to read fixture frame log");
    const QList<QByteArray> lines = log.readAll().trimmed().split('\n');
    // Expected 4 frames: outward 0xA6, auto fast-return 0xA6, moveTo 0xA6, stop 0x81
    require(lines.size() == 4, "Expected 4 transmitted RS485 frames");
    require(lines[0].startsWith("3E A6 01 08 ED 00"), "Frame 0 should be forward 0xA6");
    require(lines[1].startsWith("3E A6 01 08 ED 01"), "Frame 1 should be reverse fast-return 0xA6");
    require(lines[2].startsWith("3E A6 01 08 ED 00"), "Frame 2 should be moveTo 0xA6");
    require(lines[3] == "3E 81 01 00 C0", "Frame 3 should be stop 0x81");
}
}

int main(int argc, char **argv) {
    try {
        testProtocolFrames();
        testStateMachineWithFixture(argc, argv);
        std::cout << "PASS: RS485 protocol frames and state machine verified\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
