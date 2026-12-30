#include <cpp-httplib/httplib.h>
#include <jsonrpccxx/client.hpp>
#include <windows.h>
#include <wincrypt.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include "../rpc/wire.hpp"

/*
把 C++ 方法转换成 HTTP JSON-RPC 请求。
跟踪 Connection::Send 与 CallMethodNamed。读取图像时校验 Gray8 长度，使用 Windows Crypt32 解码 Base64。
*/

namespace luma {
namespace {
// 引入 json-rpc-cxx 命名空间
using namespace jsonrpccxx;

/**
 * @brief RPC 底层 HTTP 连接实现，实现 json-rpc-cxx 的发送接口
 */
class Connection final : public IClientConnector {
    httplib::Client http; // cpp-httplib 的 HTTP 客户端
public:
    /**
     * @brief 构造 HTTP 连接
     * @param host 服务端地址
     * @param port 服务端口
     * @param token 鉴权令牌，为空则不携带鉴权头
     */
    Connection(const std::string &host, int port, const std::string &token) : http(host, port) {
        http.set_tcp_nodelay(true);
        http.set_keep_alive(true);
        http.set_connection_timeout(1); // 连接超时 1 秒
        http.set_read_timeout(10);      // 接收数据超时 10 秒（兼容完整点云拉取）
        http.set_write_timeout(5);      // 发送数据超时 5 秒
        // 如果有 token，设置默认请求头：Authorization: Bearer xxx
        if (!token.empty()) http.set_default_headers({{"Authorization", "Bearer " + token}});
    }

    /**
     * @brief 实现 IClientConnector 的发送接口：把 payload POST 发给 /jsonrpc
     * @param payload JSON-RPC 请求报文
     * @return 服务端返回的响应正文
     */
    std::string Send(const std::string &payload) override {
        // POST 到 /jsonrpc，Content-Type: application/json
        auto response = http.Post("/jsonrpc", payload, "application/json");
        // response 为空代表网络层面失败（连不上、超时等）
        if (!response) throw std::runtime_error("LumaLineSensor RPC unavailable");
        // HTTP 返回码不是 200，抛出异常
        if (response->status != 200) throw std::runtime_error("HTTP " + std::to_string(response->status));
        return std::move(response->body);
    }

    /**
     * @brief 封装 JSON-RPC 调用
     * @param method RPC 方法名
     * @param params 命名参数表
     * @return 返回 json 对象
     */
    json call(const std::string &method, const named_parameter &params = {}) {
        JsonRpcClient rpc(*this, version::v2);
        return rpc.CallMethodNamed<json>(1, method, params);
    }
};

// One reusable connection per calling thread; copied Client values never share a socket.
Connection &connection(const std::string &host, int port, const std::string &token) {
    thread_local std::string activeHost, activeToken;
    thread_local int activePort = 0;
    thread_local std::unique_ptr<Connection> active;
    if (!active || host != activeHost || port != activePort || token != activeToken) {
        active = std::make_unique<Connection>(host, port, token);
        activeHost = host;
        activePort = port;
        activeToken = token;
    }
    return *active;
}

/**
 * @brief base64 解码图像数据，得到 uint8 灰度字节数组
 * @param text base64 编码字符串
 * @param size 预期解码后的字节数量
 * @return 解码后的二进制数组
 */
std::vector<std::uint8_t> decode(const std::string &text, DWORD size) {
    // 目标大小为 0 且输入为空，直接返回空数组
    if (size == 0 && text.empty()) return {};
    // base64 长度校验：4 个字符编码 3 字节
    if (text.size() != 4 * ((size + 2) / 3)) throw std::runtime_error("Invalid frame length");
    std::vector<std::uint8_t> bytes(size);
    DWORD n = size;
    // Windows API 进行 base64 解码
    if (!CryptStringToBinaryA(text.data(), DWORD(text.size()), CRYPT_STRING_BASE64, bytes.data(),
                              &n, nullptr, nullptr) || n != size)
        throw std::runtime_error("Invalid Gray8 data");
    return bytes;
}
Preview parsePreview(const json &result) {
    auto &f = result.at("frame");
    Preview p;
    p.status = result.at("status").get<Status>();
    p.cloud = result.at("cloud").get<Cloud>();
    p.frame.width = f.at("width");
    p.frame.height = f.at("height");
    p.frame.sequence = f.at("sequence");
    p.frame.angleDeg = f.at("angleDeg");
    if (f.at("format") != "Gray8" || p.frame.width < 0 || p.frame.height < 0 ||
        p.frame.width > 8192 || p.frame.height > 8192) throw std::runtime_error("Invalid frame format");
    DWORD size = p.frame.width * p.frame.height;
    p.frame.left = decode(f.at("left"), size);
    p.frame.right = decode(f.at("right"), f.value("mono", false) ? 0 : size);
    return p;
}
}

/**
 * @brief RPC 客户端构造函数
 * @param host 服务地址
 * @param port 端口
 * @param token 鉴权 token
 */
Client::Client(std::string host, int port, std::string token)
    : host_(std::move(host)), token_(std::move(token)), port_(port) {
    // 简单校验地址和端口合法性
    if (host_.empty() || port < 1 || port > 65535) throw std::invalid_argument("Invalid endpoint");
}

/**
 * @brief RPC：查询传感器整体状态
 * @return 填充好的 Status 结构体
 */
Status Client::status() const {
    return connection(host_, port_, token_).call("sensor.status").get<Status>();
}

/**
 * @brief RPC：配置相机参数
 * @param c 相机配置结构体（曝光、增益、帧率）
 */
void Client::configureCamera(CameraConfig c) const {
    connection(host_, port_, token_).call("camera.configure",
                                          {{"exposureUs", c.exposureUs}, {"gainDb", c.gainDb}, {"fps", c.fps}});
}

/**
 * @brief RPC：配置摆动电机参数
 * @param m 电机配置结构体（幅度、频率）
 */
void Client::configureMotor(MotorConfig m) const {
    connection(host_, port_, token_).call("motor.configure",
                                          {{"amplitudeDeg", m.amplitudeDeg}, {"frequencyHz", m.frequencyHz}});
}

MotorState Client::motorStatus() const {
    return connection(host_, port_, token_).call("motor.status").get<MotorState>();
}

std::vector<SerialPortInfo> Client::listSerialPorts() const {
    return connection(host_, port_, token_).call("motor.ports").get<std::vector<SerialPortInfo>>();
}

void Client::configureRs485Motor(Rs485MotorConfig config) const {
    connection(host_, port_, token_).call("motor.configureRs485", {{"config", config}});
}

void Client::connectMotor() const {
    connection(host_, port_, token_).call("motor.connect");
}

void Client::disconnectMotor() const {
    connection(host_, port_, token_).call("motor.disconnect");
}

void Client::startMotorScan() const {
    connection(host_, port_, token_).call("motor.start");
}

void Client::stopMotor() const {
    connection(host_, port_, token_).call("motor.stop");
}

void Client::moveMotorTo(double angleDeg) const {
    connection(host_, port_, token_).call("motor.moveTo", {{"angleDeg", angleDeg}});
}

void Client::returnMotorToStartFast() const {
    connection(host_, port_, token_).call("motor.returnToStartFast");
}

/**
 * @brief RPC：开启/关闭相机采集
 * @param enabled true=开始采集，false=停止采集
 */
void Client::setAcquiring(bool enabled) const {
    connection(host_, port_, token_).call("camera.enable", {{"enabled", enabled}});
}

/**
 * @brief RPC：开启/关闭电机摆动扫描
 * @param enabled true=开始摆动，false=停止摆动
 */
void Client::setSweeping(bool enabled) const {
    connection(host_, port_, token_).call("motor.enable", {{"enabled", enabled}});
}

/**
 * @brief RPC：获取一次预览快照（状态 + 双目图像 + 点云）
 * @return 填充好的 Preview 结构体
 */
Preview Client::preview() const {
    return preview(0);
}

Preview Client::preview(int maxWidth) const {
    if (maxWidth != 0 && (maxWidth < 160 || maxWidth > 1920))
        throw std::invalid_argument("Preview width must be 160..1920, or 0 for original size");
    auto result = maxWidth == 0
        ? connection(host_, port_, token_).call("sensor.preview")
        : connection(host_, port_, token_).call("sensor.previewScaled", {{"maxWidth", maxWidth}});
    return parsePreview(result);
}
void Client::configureCalibration(CalibrationOptions options) const {
    connection(host_, port_, token_).call("calibration.configure", {{"options", options}});
}
void Client::captureCalibration() const { connection(host_, port_, token_).call("calibration.capture"); }
void Client::removeCalibrationSample() const { connection(host_, port_, token_).call("calibration.removeLast"); }
void Client::clearCalibration() const { connection(host_, port_, token_).call("calibration.clear"); }
void Client::runCalibration() const { connection(host_, port_, token_).call("calibration.run"); }
void Client::importCalibration(const std::string &yaml) const {
    connection(host_, port_, token_).call("calibration.import", {{"yaml", yaml}});
}
CalibrationState Client::calibrationStatus() const {
    return connection(host_, port_, token_).call("calibration.status").get<CalibrationState>();
}
Preview Client::calibrationPreview() const {
    return parsePreview(connection(host_, port_, token_).call("calibration.preview"));
}

ReconstructionState Client::reconstructionStatus() const {
    return connection(host_, port_, token_).call("reconstruction.status").get<ReconstructionState>();
}

std::vector<CenterlineAlgorithmInfo> Client::listCenterlineAlgorithms() const {
    return connection(host_, port_, token_).call("reconstruction.algorithms")
        .get<std::vector<CenterlineAlgorithmInfo>>();
}

void Client::configureCenterline(CenterlineConfig config) const {
    connection(host_, port_, token_).call("reconstruction.configureCenterline", {{"config", config}});
}

void Client::loadReconstructionCalibration(const std::string &yaml) const {
    connection(host_, port_, token_).call("reconstruction.loadCalibration", {{"yaml", yaml}});
}

void Client::clearPointCloud() const {
    connection(host_, port_, token_).call("reconstruction.clear");
}

Cloud Client::fullPointCloud() const {
    static_assert(sizeof(Point) == 12, "Point must be tightly packed 3x float32");
    const auto result = connection(host_, port_, token_).call("reconstruction.cloud");
    if (result.at("format") != "XYZ32F")
        throw std::runtime_error("Unsupported point cloud wire format");
    const std::size_t count = result.at("count").get<std::size_t>();
    if (count == 0) return {};
    if (count > 20000000) throw std::runtime_error("Point cloud size exceeds transfer limit");
    const auto bytes = decode(result.at("data").get<std::string>(), DWORD(count * sizeof(Point)));
    Cloud cloud(count);
    std::memcpy(cloud.data(), bytes.data(), bytes.size());
    return cloud;
}

HandEyeState Client::handEyeStatus() const {
    return connection(host_, port_, token_).call("handeye.status").get<HandEyeState>();
}
Preview Client::handEyePreview() const {
    return parsePreview(connection(host_, port_, token_).call("handeye.preview"));
}
void Client::configureRobot(RobotConfig config) const {
    connection(host_, port_, token_).call("handeye.robot.configure", {{"config", config}});
}
void Client::connectRobot() const {
    connection(host_, port_, token_).call("handeye.robot.connect");
}
void Client::disconnectRobot() const {
    connection(host_, port_, token_).call("handeye.robot.disconnect");
}
void Client::refreshRobotPose() const {
    connection(host_, port_, token_).call("handeye.robot.refresh");
}
void Client::configureHandEye(HandEyeOptions options) const {
    connection(host_, port_, token_).call("handeye.configure", {{"options", options}});
}
void Client::importHandEyeCameraCalibration(const std::string &yaml) const {
    connection(host_, port_, token_).call("handeye.importCamera", {{"yaml", yaml}});
}
void Client::captureHandEyeSample() const {
    connection(host_, port_, token_).call("handeye.capture");
}
void Client::removeHandEyeSample() const {
    connection(host_, port_, token_).call("handeye.removeLast");
}
void Client::clearHandEyeSamples() const {
    connection(host_, port_, token_).call("handeye.clear");
}
void Client::runHandEyeCalibration() const {
    connection(host_, port_, token_).call("handeye.run");
}
void Client::importHandEyeCalibration(const std::string &yaml) const {
    connection(host_, port_, token_).call("handeye.import", {{"yaml", yaml}});
}
void Client::captureHandEyeVerify(int cornerIndex) const {
    connection(host_, port_, token_).call("handeye.verifyCapture", {{"cornerIndex", cornerIndex}});
}
void Client::clearHandEyeVerify() const {
    connection(host_, port_, token_).call("handeye.verifyClear");
}

void savePointCloud(const Cloud &cloud, const std::string &path, PointCloudFormat format) {
    if (path.empty()) throw std::invalid_argument("点云保存路径不能为空。");
    Cloud valid;
    valid.reserve(cloud.size());
    for (const auto &p : cloud) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
            valid.push_back(p);
    }
    if (valid.empty()) throw std::invalid_argument("没有可保存的有效三维点。");

    std::ofstream out(std::filesystem::u8path(path),
                      format == PointCloudFormat::PcdBinary
                          ? (std::ios::out | std::ios::binary | std::ios::trunc)
                          : (std::ios::out | std::ios::trunc));
    if (!out) throw std::runtime_error("无法打开点云输出文件: " + path);

    if (format == PointCloudFormat::PcdBinary || format == PointCloudFormat::PcdAscii) {
        out << "# .PCD v0.7 - Point Cloud Data file format\n"
            << "VERSION 0.7\n"
            << "FIELDS x y z\n"
            << "SIZE 4 4 4\n"
            << "TYPE F F F\n"
            << "COUNT 1 1 1\n"
            << "WIDTH " << valid.size() << "\n"
            << "HEIGHT 1\n"
            << "VIEWPOINT 0 0 0 1 0 0 0\n"
            << "POINTS " << valid.size() << "\n"
            << "DATA " << (format == PointCloudFormat::PcdBinary ? "binary\n" : "ascii\n");
        if (format == PointCloudFormat::PcdBinary) {
            static_assert(sizeof(Point) == 12, "Point must be packed float32 xyz");
            out.write(reinterpret_cast<const char *>(valid.data()),
                      static_cast<std::streamsize>(valid.size() * sizeof(Point)));
        } else {
            out << std::fixed << std::setprecision(4);
            for (const auto &p : valid)
                out << p.x << ' ' << p.y << ' ' << p.z << '\n';
        }
    } else if (format == PointCloudFormat::PlyAscii) {
        out << "ply\n"
            << "format ascii 1.0\n"
            << "element vertex " << valid.size() << "\n"
            << "property float x\n"
            << "property float y\n"
            << "property float z\n"
            << "end_header\n"
            << std::fixed << std::setprecision(4);
        for (const auto &p : valid)
            out << p.x << ' ' << p.y << ' ' << p.z << '\n';
    } else {
        throw std::invalid_argument("不支持的点云导出格式。");
    }

    if (!out.good()) throw std::runtime_error("点云文件写入失败: " + path);
}
}
