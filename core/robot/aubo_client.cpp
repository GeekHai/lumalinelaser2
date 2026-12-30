#include "aubo_client.hpp"
#include <aubo_sdk/rpc.h>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace luma {
namespace {

constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

std::string formatRobotMode(arcs::common_interface::RobotModeType mode) {
    using arcs::common_interface::RobotModeType;
    switch (mode) {
    case RobotModeType::NoController: return "NoController";
    case RobotModeType::Disconnected: return "Disconnected";
    case RobotModeType::ConfirmSafety: return "ConfirmSafety";
    case RobotModeType::Booting: return "Booting";
    case RobotModeType::PowerOff: return "PowerOff";
    case RobotModeType::PowerOn: return "PowerOn";
    case RobotModeType::Idle: return "Idle";
    case RobotModeType::BrakeReleasing: return "BrakeReleasing";
    case RobotModeType::BackDrive: return "BackDrive";
    case RobotModeType::Running: return "Running";
    case RobotModeType::Maintaince: return "Maintaince";
    case RobotModeType::Error: return "Error";
    case RobotModeType::PowerOffing: return "PowerOffing";
    default: return "Unknown(" + std::to_string(static_cast<int>(mode)) + ")";
    }
}

// 16 组差异充分的 6-DOF 仿真位姿（mm + deg），用于无真机全流程联调
constexpr std::array<std::array<double, 6>, 16> kSimPoses = {{
    {420.0, -120.0, 380.0,  175.0,   5.0,  -85.0},
    {390.0,  -80.0, 400.0,  162.0,  14.0,  -72.0},
    {450.0,  -90.0, 360.0, -166.0, -12.0, -102.0},
    {410.0, -170.0, 355.0,  170.0, -18.0,  -78.0},
    {440.0,  -60.0, 415.0, -168.0,  16.0,  -95.0},
    {380.0, -145.0, 395.0,  156.0,  -8.0,  -62.0},
    {465.0, -135.0, 370.0,  168.0,  22.0, -112.0},
    {405.0,  -55.0, 345.0, -158.0,   9.0,  -88.0},
    {435.0, -185.0, 405.0,  152.0,  11.0,  -70.0},
    {395.0, -110.0, 430.0, -172.0, -19.0, -105.0},
    {455.0,  -75.0, 350.0,  164.0, -15.0,  -66.0},
    {425.0, -155.0, 335.0, -162.0,  20.0,  -98.0},
    {370.0, -125.0, 375.0,  174.0,  18.0,  -82.0},
    {475.0, -115.0, 420.0, -174.0, -10.0,  -92.0},
    {415.0,  -95.0, 365.0,  158.0, -21.0,  -74.0},
    {445.0, -140.0, 390.0, -155.0,  13.0, -108.0},
}};

} // namespace

struct AuboRobotClient::Impl {
    mutable std::mutex mutex;
    RobotState state;
    arcs::aubo_sdk::RpcClientPtr rpc;
    std::string activeRobotName;
    std::size_t simIndex = 0;

    Impl() {
        state.config = RobotConfig{};
        state.message = "未连接机械臂（请选择 AUBO ARCS 或离线仿真）";
    }

    ~Impl() {
        try {
            disconnectUnlocked();
        } catch (...) {
        }
    }

    void disconnectUnlocked() {
        if (rpc) {
            try {
                if (rpc->hasLogined()) rpc->logout();
            } catch (...) {}
            try {
                if (rpc->hasConnected()) rpc->disconnect();
            } catch (...) {}
            rpc.reset();
        }
        activeRobotName.clear();
        state.connected = false;
        state.robotName.clear();
        state.robotMode.clear();
        state.pose = {};
    }

    RobotPose readPoseUnlocked() {
        if (!state.connected) {
            throw std::runtime_error("机械臂尚未连接，请先点击“连接机械臂”");
        }
        const std::string frame = state.config.poseFrame;

        if (state.config.source == "simulator") {
            const auto &p = kSimPoses[simIndex % kSimPoses.size()];
            ++simIndex;
            RobotPose pose;
            pose.xMm = p[0];
            pose.yMm = p[1];
            pose.zMm = p[2] + (frame == "tcp" ? -120.0 : 0.0);
            pose.rxDeg = p[3];
            pose.ryDeg = p[4];
            pose.rzDeg = p[5];
            pose.valid = true;
            pose.poseFrame = frame;
            state.pose = pose;
            state.steady = true;
            state.robotMode = "SimRunning";
            state.fault.clear();
            state.message = "已读取仿真位姿 #" + std::to_string(simIndex);
            return pose;
        }

        if (!rpc || !rpc->hasConnected()) {
            disconnectUnlocked();
            throw std::runtime_error("AUBO RPC 连接已断开，请重新连接");
        }
        try {
            auto robot = rpc->getRobotInterface(activeRobotName);
            if (!robot) throw std::runtime_error("无法获取机械臂接口: " + activeRobotName);
            auto rs = robot->getRobotState();
            if (!rs) throw std::runtime_error("无法获取机械臂状态接口");

            const std::vector<double> rawPose = (frame == "tcp") ? rs->getTcpPose() : rs->getToolPose();
            if (rawPose.size() < 6) {
                throw std::runtime_error("机械臂返回的位姿维度不足 6");
            }
            for (int i = 0; i < 6; ++i) {
                if (!std::isfinite(rawPose[i])) {
                    throw std::runtime_error("机械臂返回了非有限位姿数值");
                }
            }
            RobotPose pose;
            // AUBO ARCS 返回单位: x/y/z 为 m，rx/ry/rz 为 ZYX 欧拉角 rad
            pose.xMm = rawPose[0] * 1000.0;
            pose.yMm = rawPose[1] * 1000.0;
            pose.zMm = rawPose[2] * 1000.0;
            pose.rxDeg = rawPose[3] * kRadToDeg;
            pose.ryDeg = rawPose[4] * kRadToDeg;
            pose.rzDeg = rawPose[5] * kRadToDeg;
            pose.valid = true;
            pose.poseFrame = frame;

            state.pose = pose;
            state.steady = rs->isSteady();
            state.robotMode = formatRobotMode(rs->getRobotModeType());
            state.fault.clear();
            state.message = "已读取 AUBO 实时位姿（" + std::string(frame == "tcp" ? "TCP" : "法兰盘") + "）";
            return pose;
        } catch (const std::exception &e) {
            state.fault = e.what();
            throw std::runtime_error(std::string("读取 AUBO 位姿失败: ") + e.what());
        }
    }
};

AuboRobotClient::AuboRobotClient() : impl(std::make_unique<Impl>()) {}
AuboRobotClient::~AuboRobotClient() = default;

void AuboRobotClient::validate(const RobotConfig &c) {
    if (c.source != "aubo_arcs" && c.source != "simulator") {
        throw std::invalid_argument("不支持的机械臂类型: " + c.source);
    }
    if (c.poseFrame != "flange" && c.poseFrame != "tcp") {
        throw std::invalid_argument("poseFrame 必须是 flange 或 tcp");
    }
    if (c.source == "aubo_arcs") {
        if (c.host.empty()) throw std::invalid_argument("请输入 AUBO 机械臂 IP 地址");
        if (c.port < 1 || c.port > 65535) throw std::invalid_argument("端口号必须在 1..65535 之间");
    }
}

void AuboRobotClient::configure(RobotConfig config) {
    validate(config);
    std::lock_guard<std::mutex> lock(impl->mutex);
    const bool needReconnect = impl->state.connected &&
        (impl->state.config.source != config.source ||
         impl->state.config.host != config.host ||
         impl->state.config.port != config.port ||
         impl->state.config.username != config.username ||
         impl->state.config.password != config.password);
    if (needReconnect) impl->disconnectUnlocked();
    impl->state.config = std::move(config);
    impl->state.fault.clear();
    impl->state.message = impl->state.connected
        ? "已更新位姿坐标系配置"
        : "配置已更新，请点击“连接机械臂”";
}

void AuboRobotClient::connect() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    validate(impl->state.config);
    impl->disconnectUnlocked();
    impl->state.fault.clear();

    if (impl->state.config.source == "simulator") {
        impl->simIndex = 0;
        impl->state.connected = true;
        impl->state.robotName = "AUBO-Sim";
        impl->state.robotMode = "SimRunning";
        impl->state.steady = true;
        impl->readPoseUnlocked();
        impl->state.message = "已连接离线仿真机械臂（无真机测试模式）";
        return;
    }

    try {
        auto cli = std::make_shared<arcs::aubo_sdk::RpcClient>();
        cli->setRequestTimeout(3000);
        const int cret = cli->connect(impl->state.config.host, impl->state.config.port);
        if (cret != 0) {
            throw std::runtime_error("RPC 连接失败（错误码 " + std::to_string(cret) +
                                     "），请确认 IP/端口 30004 及 ARCS 版本匹配");
        }
        const int lret = cli->login(impl->state.config.username, impl->state.config.password);
        if (lret != 0) {
            cli->disconnect();
            throw std::runtime_error("AUBO 登录失败（错误码 " + std::to_string(lret) + "），请核对用户名密码");
        }
        const auto names = cli->getRobotNames();
        if (names.empty()) {
            cli->logout();
            cli->disconnect();
            throw std::runtime_error("AUBO 控制器未返回可用机械臂实例");
        }
        impl->rpc = std::move(cli);
        impl->activeRobotName = names.front();
        impl->state.connected = true;
        impl->state.robotName = impl->activeRobotName;
        impl->readPoseUnlocked();
        impl->state.message = "已连接 AUBO ARCS：" + impl->activeRobotName +
                              " (" + impl->state.config.host + ":" + std::to_string(impl->state.config.port) + ")";
    } catch (const std::exception &e) {
        impl->disconnectUnlocked();
        impl->state.fault = e.what();
        impl->state.message = "连接失败";
        throw;
    }
}

void AuboRobotClient::disconnect() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    impl->disconnectUnlocked();
    impl->state.fault.clear();
    impl->state.message = "已断开机械臂连接";
}

RobotPose AuboRobotClient::readCurrentPose() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->readPoseUnlocked();
}

RobotState AuboRobotClient::status() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->state;
}

} // namespace luma
