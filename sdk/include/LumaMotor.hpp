#pragma once
#include <string>
#include <vector>

namespace luma {

// 模拟振镜摆动配置（[motor] source=simulator 时使用）
struct MotorConfig {
    double amplitudeDeg = 8;   // 摆动幅度（对称围绕零点来回扫），单位：度
    double frequencyHz = 0.25; // 摆动频率，单位：Hz
};

// 控越 RS485 单圈位置控制电机配置（[motor] source=rs485，0xA6 / 0x81 协议）
struct Rs485MotorConfig {
    std::string portName;          // 串口名称，如 "COM3"
    int baudRate = 115200;         // 串口波特率，默认 115200
    int deviceAddress = 1;         // 从站地址 1..32
    double speedDegPerSec = 90.0;  // 扫描角速度（度/秒），0.01..3600
    double startAngleDeg = 0.0;    // 扫描起始角度 0..360°
    double endAngleDeg = 360.0;    // 扫描终止角度 0..360°
    double testAngleDeg = 0.0;     // 单点测试定位角度 0..360°
};

// 服务端主机可用串口信息（不暴露 Qt 类型给买家 SDK）
struct SerialPortInfo {
    std::string portName;
    std::string description;
    std::string manufacturer;
    bool ch340 = false;
};

// 电机运行状态快照
struct MotorState {
    std::string source = "simulator"; // "rs485" 或 "simulator"
    std::string mode = "simulator";   // "simulator" 或 "Single Loop Angle Control2 (0xA6)"
    std::string stage = "idle";       // "idle", "sweeping", "move", "outward", "returning"
    bool connected = false;           // 串口是否已打开（模拟器恒为 true）
    bool running = false;             // 电机是否处于运行中
    bool scanning = false;            // 仅正向扫描去程为 true，高速回程与定点定位为 false
    double angleDeg = 0.0;            // 当前角度（模拟器为实时角，RS485 为理论推算角）
    std::string fault;                // 电机故障信息（独立于相机故障）
    Rs485MotorConfig rs485;           // 当前生效的 RS485 电机配置
};

}
