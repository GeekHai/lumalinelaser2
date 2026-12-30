#pragma once
#include <LumaMotor.hpp>
#include <cstdint>
#include <memory>
#include <vector>

namespace luma {
class IMotor;

namespace rs485 {
// 控越 RS485 单圈位置控制协议常量（与老工程 src/adapters/motor/rs485_motor.cpp 保持一致）
inline constexpr std::uint8_t kFrameHeader = 0x3E;
inline constexpr std::uint8_t kMotorStop = 0x81;
inline constexpr std::uint8_t kSingleLoopAngleControl2 = 0xA6;
inline constexpr double kFastReturnSpeedDegPerSec = 72000.0;

std::uint8_t checksum(const std::vector<std::uint8_t> &data);
double protocolAngle(double angleDeg);
std::uint32_t degreesToRawAngle(double angleDeg);
std::uint32_t speedToRaw(double speedDegPerSec);
double scanDistanceDeg(double startAngleDeg, double endAngleDeg);
int expectedDurationMs(double distanceDeg, double speedDegPerSec);
void validateConfig(const Rs485MotorConfig &config);

std::vector<std::uint8_t> makeFrame(std::uint8_t command, std::uint8_t deviceAddress,
                                    const std::vector<std::uint8_t> &payload);
std::vector<std::uint8_t> makeStopFrame(std::uint8_t deviceAddress);
std::vector<std::uint8_t> makePositionFrame(std::uint8_t deviceAddress, double angleDeg,
                                            bool reverse, double speedDegPerSec);

std::vector<SerialPortInfo> listSerialPorts();
}

std::unique_ptr<IMotor> makeRs485Motor();
}
