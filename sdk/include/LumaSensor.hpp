#pragma once
#include "LumaCalibration.hpp"
#include "LumaHandEye.hpp"
#include "LumaMotor.hpp"
#include "LumaReconstruction.hpp"
#include <cstdint>
#include <string>
#include <vector>

/*
对外类型、配置单位及 Client 方法。
从 Status、StereoFrame 到 Preview 查看设备状态与图像快照的区别。这个头文件不依赖 Qt。
*/

namespace luma {
// 相机参数配置：曝光、增益、帧率
struct CameraConfig {
    int exposureUs = 4000;   // 曝光时间，单位：微秒
    int gainDb = 3;          // 模拟增益，单位：dB
    int fps = 20;            // 目标采集帧率
};

// 设备整体状态结构体
struct Status {
    CameraConfig camera;     // 当前相机配置
    MotorConfig motor;       // 当前模拟振镜摆动配置
    MotorState motorState;   // 电机完整状态（含 RS485 配置、连接与阶段）
    ReconstructionState reconstruction; // 三维重建与中心线提取状态
    bool acquiring = false; // 是否正在采集图像
    bool sweeping = false;   // 是否开启电机运行/摆动扫描
    bool algorithmReady = false; // 算法模块是否就绪
    double angleDeg = 0;     // 当前电机角度，单位：度
    std::uint64_t sequence = 0; // 帧序号/序列号，单调递增
    std::string device;      // 设备标识
    std::string fault;       // 相机故障信息，为空代表无故障
    std::string cameraSource = "unconfigured"; // 文件选定的来源，不代表设备已连接
    double captureFps = 0;   // 最近统计窗口内成功取得完整帧的速率
};

// 双目图像帧数据
struct StereoFrame {
    int width = 0, height = 0; // 图像宽高
    std::uint64_t sequence = 0; // 和状态对应的序列号
    double angleDeg = 0;        // 曝光瞬间对应的电机角度（不是实时电机位置）
    std::vector<std::uint8_t> left, right; // Gray8，单相机模式下 right 为空
};

// 三维点，单位毫米
struct Point { float x, y, z; }; // mm
using Cloud = std::vector<Point>; // 点云：一组三维点

// 将点云保存为标准 PCD（二进制/ASCII）或 PLY 文件，不依赖 PCL。
void savePointCloud(const Cloud &cloud, const std::string &path,
                    PointCloudFormat format = PointCloudFormat::PcdBinary);

// 预览包：一次性带回状态、原图、点云，供UI刷新
struct Preview {
    Status status;
    StereoFrame frame;
    Cloud cloud;
};

// 同步 JSON-RPC 客户端。传输错误、设备异常会直接抛出 std::exception
class Client {
public:
    // 构造 RPC 客户端：目标地址、端口、鉴权 token
    explicit Client(std::string host = "127.0.0.1", int port = 18686, std::string token = {});

    // 查询当前设备整体状态，Client 有一个叫 status() 的方法，不需要参数，返回 Status
    Status status() const;

    // 设置相机参数
    void configureCamera(CameraConfig config) const;

    // 设置电机摆动参数（模拟振镜）
    void configureMotor(MotorConfig config) const;

    // 查询电机详细状态（RS485 / 模拟振镜通用）
    MotorState motorStatus() const;

    // 枚举服务端主机可用串口
    std::vector<SerialPortInfo> listSerialPorts() const;

    // 配置 RS485 电机参数（端口、波特率、地址、速度、起止/测试角度）
    void configureRs485Motor(Rs485MotorConfig config) const;

    // 连接/断开 RS485 电机串口
    void connectMotor() const;
    void disconnectMotor() const;

    // 控制 RS485 电机：启动扫描（正向去程 + 自动高速回程）、停止、单点定位、高速回初始位
    void startMotorScan() const;
    void stopMotor() const;
    void moveMotorTo(double angleDeg) const;
    void returnMotorToStartFast() const;

    // 开启/关闭图像采集
    void setAcquiring(bool enabled) const;

    // 开启/关闭电机摆动扫描
    void setSweeping(bool enabled) const;

    // 获取一次预览数据（状态 + 双目帧 + 点云）
    Preview preview() const;
    // 只缩小预览图像，不改变相机 ROI 或采集分辨率。maxWidth: 160..1920。
    Preview preview(int maxWidth) const;

    // Commands submit a background job; poll calibrationStatus() until busy is false.
    void configureCalibration(CalibrationOptions options) const;
    void captureCalibration() const;
    void removeCalibrationSample() const;
    void clearCalibration() const;
    void runCalibration() const;
    void importCalibration(const std::string &yaml) const;
    CalibrationState calibrationStatus() const;
    Preview calibrationPreview() const;

    // 线激光三维重建与中心线提取接口
    ReconstructionState reconstructionStatus() const;
    std::vector<CenterlineAlgorithmInfo> listCenterlineAlgorithms() const;
    void configureCenterline(CenterlineConfig config) const;
    void loadReconstructionCalibration(const std::string &yaml) const;
    void clearPointCloud() const;
    Cloud fullPointCloud() const;

    // AUBO 机械臂与标准 OpenCV 棋盘格手眼标定/验证接口
    HandEyeState handEyeStatus() const;
    Preview handEyePreview() const;
    void configureRobot(RobotConfig config) const;
    void connectRobot() const;
    void disconnectRobot() const;
    void refreshRobotPose() const;
    void configureHandEye(HandEyeOptions options) const;
    void importHandEyeCameraCalibration(const std::string &yaml) const;
    void captureHandEyeSample() const;
    void removeHandEyeSample() const;
    void clearHandEyeSamples() const;
    void runHandEyeCalibration() const;
    void importHandEyeCalibration(const std::string &yaml) const;
    void captureHandEyeVerify(int cornerIndex = 0) const;
    void clearHandEyeVerify() const;

private:
    std::string host_;
    std::string token_;
    int port_;
};
}
