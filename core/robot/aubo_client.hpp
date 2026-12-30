#pragma once
#include <LumaHandEye.hpp>
#include <memory>

namespace luma {

/*
AUBO ARCS (0.24.1, 30004) 机械臂客户端适配器（线程安全，内置离线仿真模式）。
通过 pimpl 隐藏 <aubo_sdk/rpc.h>，避免污染调用方与 Qt 宏。
*/
class AuboRobotClient final {
public:
    AuboRobotClient();
    ~AuboRobotClient();

    static void validate(const RobotConfig &config);
    void configure(RobotConfig config);
    void connect();
    void disconnect();
    RobotPose readCurrentPose();
    RobotState status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace luma
