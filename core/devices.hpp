#pragma once   // 头文件保护，防止同一头文件被重复包含
#include <LumaSensor.hpp>
#include <memory>

/*定义双目相机、扫描电机与重建算法接口。
Devices 用独占指针管理适配器。真实驱动应在工作线程创建和释放，并保证 stop/disconnect 不抛异常。*/

namespace luma {
// 双目相机抽象接口：定义相机具备的行为，屏蔽不同硬件相机差异
class IStereoCamera {
public:
    virtual ~IStereoCamera() = default; // 虚析构，保证派生类对象通过基类指针安全析构
    virtual void configure(CameraConfig config) = 0; // 设置相机参数：曝光、增益、帧率
    virtual void start() = 0;                        // 启动相机采集
    virtual StereoFrame capture(double angleDeg) = 0;// 采集一帧双目图像，传入当前电机角度
    virtual void stop() noexcept = 0;               // 停止相机采集，noexcept 保证不抛异常
};

// 扫描电机抽象接口（同时适配模拟振镜与控越 RS485 单圈位置控制电机）
class IMotor {
public:
    virtual ~IMotor() = default;
    virtual std::string source() const = 0;
    virtual std::string mode() const = 0;
    virtual std::string stage() const = 0;
    virtual bool isConnected() const = 0;
    virtual bool isRunning() const = 0;
    virtual bool isScanning() const = 0;
    virtual double angleDeg() const = 0;
    virtual MotorConfig simConfig() const { return {}; }
    virtual Rs485MotorConfig rs485Config() const { return {}; }
    virtual void configure(MotorConfig config) = 0;                  // 配置模拟振镜摆动参数
    virtual void configureRs485(const Rs485MotorConfig &config) = 0; // 配置 RS485 电机参数
    virtual void connect() = 0;                                      // 打开串口/连接电机
    virtual void disconnect() noexcept = 0;                          // 关闭串口/断开电机
    virtual void start() = 0;                                        // 启动摆动或扫描去程
    virtual void stop() noexcept = 0;                                // 立即停止电机，不抛异常
    virtual void moveTo(double angleDeg) = 0;                        // 单点定位到指定角度
    virtual void returnToStartFast() = 0;                            // 高速返回起始角度
};

// 三维重建算法抽象接口
class IReconstructor {
public:
    virtual ~IReconstructor() = default;
    virtual Cloud process(const StereoFrame &pair) = 0; // 输入双目帧，输出点云
};

// 设备集合结构体：把相机、电机、重建算法打包成一套设备实例
struct Devices {
    std::unique_ptr<IStereoCamera> camera;     // 双目相机实例（智能指针自动释放）
    std::unique_ptr<IMotor> motor;             // 电机实例
    std::unique_ptr<IReconstructor> algorithm; // 重建算法实例
};

std::unique_ptr<IMotor> makeSimMotor();
std::unique_ptr<IMotor> makeRs485Motor();
std::unique_ptr<IStereoCamera> makeSimCamera();
std::unique_ptr<IStereoCamera> makeDahengCamera(std::string &name, const std::string &left,
                                                const std::string &right, const std::string &layout);
}
