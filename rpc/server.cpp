#include <cpp-httplib/httplib.h>
#include <jsonrpccxx/server.hpp>
#include "server.hpp"
#include "wire.hpp"
#include "../core/engine.hpp"
#include "../core/calibration/service.hpp"
#include "../core/handeye/service.hpp"
#include <thread>

namespace luma {
namespace {//匿名命名空间，把不对外公开的内部实现细节藏起来，实现信息隐藏
using namespace jsonrpccxx;

/**
 * @brief 将二进制字节数组编码为 base64 字符串，用于网络传输图像
 * @param bytes 原始灰度图像字节
 * @return base64 编码字符串
 */
std::string encode(const std::vector<std::uint8_t> &bytes) {
    return QByteArray::fromRawData(reinterpret_cast<const char *>(bytes.data()), int(bytes.size()))
    .toBase64().toStdString();
}

std::string encodeCloud(const Cloud &cloud) {
    static_assert(sizeof(Point) == 12, "Point must be tightly packed 3x float32");
    if (cloud.empty()) return {};
    return QByteArray::fromRawData(reinterpret_cast<const char *>(cloud.data()),
                                   int(cloud.size() * sizeof(Point)))
        .toBase64().toStdString();
}

/**
 * @brief 把 Preview 预览结构体序列化为 json，返回给 RPC 客户端
 * @param p 预览数据：状态、点云、双目帧
 * @return 组装好的 json 对象，图像左右通道做 base64
 */
json serialize(const Preview &p) {
    const auto &f = p.frame;
    return {{"status", p.status}, {"cloud", p.cloud},
            {"frame", {{"width", f.width}, {"height", f.height}, {"sequence", f.sequence},
                       {"angleDeg", f.angleDeg}, {"format", "Gray8"}, {"mono", f.right.empty() && !f.left.empty()},
                       {"left", encode(f.left)}, {"right", encode(f.right)}}}};
}

void resizePreview(StereoFrame &frame, int maxWidth) {
    if (frame.width <= maxWidth || frame.left.empty()) return;
    const int w = maxWidth, h = qMax(1, frame.height * w / frame.width);
    for (auto *eye : {&frame.left, &frame.right}) {
        if (eye->empty()) continue;
        std::vector<std::uint8_t> scaled(w * h);
        for (int y = 0; y < h; ++y) {
            const auto *row = eye->data() + (y * frame.height / h) * frame.width;
            for (int x = 0; x < w; ++x)
                scaled[y * w + x] = row[x * frame.width / w];
        }
        *eye = std::move(scaled);
    }
    frame.width = w;
    frame.height = h;
}

/**
 * @brief 封装安全调用设备引擎，转发异常，禁止异常跨 Qt 事件循环
 * 注释原文：Do not let C++ exceptions cross Qt's event loop.
 * @tparam F 执行函数类型
 * @param device 传感器引擎实例
 * @param fn 在引擎线程运行的业务函数
 * @return 业务函数返回结果
 */
template<class F> auto onDevice(Engine &device, F fn) {
    decltype(fn()) result{};
    std::exception_ptr failure;
    // 阻塞队列方式，在引擎所属子线程执行，主线程等待完成
    if (!QMetaObject::invokeMethod(&device, [&] {
            try { result = fn(); } catch (...) { failure = std::current_exception(); }
        }, Qt::BlockingQueuedConnection)) throw std::runtime_error("Device thread unavailable");

    // 如果子线程抛出异常，重新抛出，并转为 RPC 标准异常
    if (failure) {
        try { std::rethrow_exception(failure); }
        catch (const std::invalid_argument &e) { throw JsonRpcException(invalid_params, e.what()); }
    }
    return result;
}

/**
 * @brief 校验 json 值是非负整数，返回 int
 * @param v 待校验 json 值
 * @return 合法整数
 */
int integer(const json &v) {
    if (!v.is_number_integer() || v.get<double>() < 0 || v.get<double>() > 1000000)
        throw JsonRpcException(invalid_params, "Expected a nonnegative integer");
    return v.get<int>();
}
}

// Server 的内部实现类，pimpl 模式隔离细节
struct Server::Impl {
    httplib::Server http;       // HTTP 服务实例
    JsonRpc2Server rpc;         // json-rpc-cxx RPC 服务对象
    std::thread listener;       // 后台监听线程
    CalibrationService calibration;
    HandEyeService handEye;

    explicit Impl(Engine &engine)
        : calibration([this, &engine](const CalibrationResult &result) {
              // 标定求解或导入双目 YAML 成功后，自动同步外参/基线/Q 矩阵到重建引擎与手眼模块。
              engine.loadReconstructionCalibration(result);
              handEye.setCameraCalibration(result);
          }) {}

    /**
     * @brief 注册全部 RPC 方法，增加参数数量校验包装
     * @param engine 传感器引擎引用
     */
    void bindMethods(Engine &engine) {
        // 辅助包装：注册方法 + 自动校验参数个数
        auto add = [&](const char *name, NamedParamMapping names, MethodHandle handler) {
            const auto count = names.size();
            MethodHandle checked = [count, handler](const json &args) {
                if (args.size() != count) throw JsonRpcException(invalid_params, "Wrong argument count");
                try { return handler(args); }
                catch (const std::invalid_argument &e) { throw JsonRpcException(invalid_params, e.what()); }
            };
            if (!rpc.Add(name, checked, names)) throw std::logic_error("Duplicate RPC method");
        };

        // 查询传感器状态
        add("sensor.status", {}, [&](const json &) {
            return json(onDevice(engine, [&] { return engine.status(); }));
        });
        // 获取一次预览快照（图像+点云+状态）
        add("sensor.preview", {}, [&](const json &) {
            return serialize(onDevice(engine, [&] { return engine.preview(); }));
        });
        add("sensor.previewScaled", {"maxWidth"}, [&](const json &a) {
            const int width = integer(a[0]);
            if (width < 160 || width > 1920)
                throw JsonRpcException(invalid_params, "Preview width must be 160..1920");
            auto snapshot = onDevice(engine, [&] { return engine.preview(); });
            resizePreview(snapshot.frame, width);
            return serialize(snapshot);
        });
        // 配置相机：曝光、增益、帧率
        add("camera.configure", {"exposureUs", "gainDb", "fps"}, [&](const json &a) {
            CameraConfig c{integer(a[0]), integer(a[1]), integer(a[2])};
            return onDevice(engine, [&] { engine.configureCamera(c); return true; });
        });
        // 配置摆动电机：幅度、频率
        add("motor.configure", {"amplitudeDeg", "frequencyHz"}, [&](const json &a) {
            if (!a[0].is_number() || !a[1].is_number()) throw JsonRpcException(invalid_params, "Expected numbers");
            MotorConfig m{a[0].get<double>(), a[1].get<double>()};
            return onDevice(engine, [&] { engine.configureMotor(m); return true; });
        });
        // 开启/关闭相机采集
        add("camera.enable", {"enabled"}, [&](const json &a) {
            const bool enabled = a[0].get<bool>();
            return onDevice(engine, [&] { engine.setAcquiring(enabled); return true; });
        });
        // 开启/关闭电机摆动扫描
        add("motor.enable", {"enabled"}, [&](const json &a) {
            const bool enabled = a[0].get<bool>();
            return onDevice(engine, [&] { engine.setSweeping(enabled); return true; });
        });
        // 查询电机详细状态
        add("motor.status", {}, [&](const json &) {
            return json(onDevice(engine, [&] { return engine.motorStatus(); }));
        });
        // 枚举服务端主机串口列表
        add("motor.ports", {}, [&](const json &) {
            return json(onDevice(engine, [&] { return engine.listSerialPorts(); }));
        });
        // 配置 RS485 扫描电机参数
        add("motor.configureRs485", {"config"}, [&](const json &a) {
            if (!a[0].is_object()) throw JsonRpcException(invalid_params, "Expected config object");
            for (const auto *field : {"portName", "baudRate", "deviceAddress",
                                      "speedDegPerSec", "startAngleDeg", "endAngleDeg", "testAngleDeg"})
                if (!a[0].contains(field))
                    throw JsonRpcException(invalid_params, std::string("Missing motor field: ") + field);
            if (!a[0]["portName"].is_string())
                throw JsonRpcException(invalid_params, "Expected string portName");
            if (!a[0]["baudRate"].is_number_integer() || !a[0]["deviceAddress"].is_number_integer())
                throw JsonRpcException(invalid_params, "Expected integer baudRate and deviceAddress");
            for (const auto *field : {"speedDegPerSec", "startAngleDeg", "endAngleDeg", "testAngleDeg"})
                if (!a[0][field].is_number())
                    throw JsonRpcException(invalid_params, std::string("Expected number: ") + field);
            const auto cfg = a[0].get<Rs485MotorConfig>();
            return onDevice(engine, [&] { engine.configureRs485Motor(cfg); return true; });
        });
        // 连接/断开 RS485 电机串口
        add("motor.connect", {}, [&](const json &) {
            return onDevice(engine, [&] { engine.connectMotor(); return true; });
        });
        add("motor.disconnect", {}, [&](const json &) {
            return onDevice(engine, [&] { engine.disconnectMotor(); return true; });
        });
        // 启动 RS485 扫描（去程 + 自动高速回程）、停止、单点定位、高速回初始位
        add("motor.start", {}, [&](const json &) {
            return onDevice(engine, [&] { engine.startMotorScan(); return true; });
        });
        add("motor.stop", {}, [&](const json &) {
            return onDevice(engine, [&] { engine.stopMotor(); return true; });
        });
        add("motor.moveTo", {"angleDeg"}, [&](const json &a) {
            if (!a[0].is_number()) throw JsonRpcException(invalid_params, "Expected numeric angleDeg");
            const double angle = a[0].get<double>();
            return onDevice(engine, [&] { engine.moveMotorTo(angle); return true; });
        });
        add("motor.returnToStartFast", {}, [&](const json &) {
            return onDevice(engine, [&] { engine.returnMotorToStartFast(); return true; });
        });
        add("calibration.status", {}, [this](const json &) { return json(calibration.status()); });
        add("calibration.preview", {}, [this](const json &) { return serialize(calibration.preview()); });
        add("calibration.configure", {"options"}, [this](const json &a) {
            if (!a[0].is_object()) throw JsonRpcException(invalid_params, "Expected options object");
            for (const auto *field : {"mode", "pattern", "columns", "rows", "requiredSamples", "spacingMm"})
                if (!a[0].contains(field)) throw JsonRpcException(invalid_params, std::string("Missing option: ") + field);
            for (const auto *field : {"columns", "rows", "requiredSamples"})
                integer(a[0][field]);
            calibration.configure(a[0].get<CalibrationOptions>()); return true;
        });
        add("calibration.capture", {}, [this, &engine](const json &) {
            calibration.capture(onDevice(engine, [&] { return engine.preview(); })); return true;
        });
        add("calibration.removeLast", {}, [this](const json &) { calibration.removeLast(); return true; });
        add("calibration.clear", {}, [this](const json &) { calibration.clear(); return true; });
        add("calibration.run", {}, [this](const json &) { calibration.run(); return true; });
        add("calibration.import", {"yaml"}, [this](const json &a) {
            if (!a[0].is_string()) throw JsonRpcException(invalid_params, "Expected YAML text");
            calibration.importYaml(a[0].get<std::string>()); return true;
        });
        // 线激光中心线提取与三维重建 RPC
        add("reconstruction.status", {}, [&engine](const json &) {
            return json(engine.reconstructionStatus());
        });
        add("reconstruction.algorithms", {}, [&engine](const json &) {
            return json(engine.listCenterlineAlgorithms());
        });
        add("reconstruction.configureCenterline", {"config"}, [&engine](const json &a) {
            if (!a[0].is_object()) throw JsonRpcException(invalid_params, "Expected config object");
            for (const auto *field : {"algorithm", "grayThreshold", "gaussianKernelSize", "minimumBrightPixels"})
                if (!a[0].contains(field))
                    throw JsonRpcException(invalid_params, std::string("Missing centerline field: ") + field);
            if (!a[0]["algorithm"].is_string())
                throw JsonRpcException(invalid_params, "Expected string algorithm");
            for (const auto *field : {"grayThreshold", "gaussianKernelSize", "minimumBrightPixels"})
                integer(a[0][field]);
            engine.configureCenterline(a[0].get<CenterlineConfig>());
            return true;
        });
        add("reconstruction.loadCalibration", {"yaml"}, [&engine](const json &a) {
            if (!a[0].is_string()) throw JsonRpcException(invalid_params, "Expected YAML text");
            engine.loadReconstructionCalibrationYaml(a[0].get<std::string>());
            return true;
        });
        add("reconstruction.clear", {}, [&engine](const json &) {
            engine.clearPointCloud();
            return true;
        });
        add("reconstruction.cloud", {}, [&engine](const json &) {
            const auto cloud = engine.fullPointCloud();
            return json{{"count", cloud.size()}, {"format", "XYZ32F"}, {"data", encodeCloud(cloud)}};
        });

        // AUBO 机械臂与标准 OpenCV 棋盘格手眼标定/验证 RPC
        add("handeye.status", {}, [this](const json &) { return json(handEye.status()); });
        add("handeye.preview", {}, [this](const json &) { return serialize(handEye.preview()); });
        add("handeye.robot.configure", {"config"}, [this](const json &a) {
            if (!a[0].is_object()) throw JsonRpcException(invalid_params, "Expected config object");
            for (const auto *field : {"source", "host", "port", "username", "password", "poseFrame"})
                if (!a[0].contains(field))
                    throw JsonRpcException(invalid_params, std::string("Missing robot field: ") + field);
            integer(a[0]["port"]);
            handEye.configureRobot(a[0].get<RobotConfig>());
            return true;
        });
        add("handeye.robot.connect", {}, [this](const json &) { handEye.connectRobot(); return true; });
        add("handeye.robot.disconnect", {}, [this](const json &) { handEye.disconnectRobot(); return true; });
        add("handeye.robot.refresh", {}, [this](const json &) { handEye.refreshRobotPose(); return true; });
        add("handeye.configure", {"options"}, [this](const json &a) {
            if (!a[0].is_object()) throw JsonRpcException(invalid_params, "Expected options object");
            for (const auto *field : {"mode", "cameraEye", "method", "columns", "rows", "spacingMm", "requiredSamples"})
                if (!a[0].contains(field))
                    throw JsonRpcException(invalid_params, std::string("Missing handeye option: ") + field);
            for (const auto *field : {"columns", "rows", "requiredSamples"}) integer(a[0][field]);
            HandEyeOptions opt;
            opt.mode = a[0].at("mode").get<std::string>();
            opt.cameraEye = a[0].at("cameraEye").get<std::string>();
            opt.method = a[0].at("method").get<std::string>();
            opt.pattern = a[0].contains("pattern") ? a[0].at("pattern").get<std::string>() : "chessboard";
            if (a[0].contains("lightCirclesOnDark") && !a[0].at("lightCirclesOnDark").is_boolean())
                throw JsonRpcException(invalid_params, "Expected boolean lightCirclesOnDark");
            opt.lightCirclesOnDark = a[0].value("lightCirclesOnDark", false);
            opt.columns = a[0].at("columns").get<int>();
            opt.rows = a[0].at("rows").get<int>();
            opt.spacingMm = a[0].at("spacingMm").get<double>();
            opt.requiredSamples = a[0].at("requiredSamples").get<int>();
            handEye.configureHandEye(std::move(opt));
            return true;
        });
        add("handeye.importCamera", {"yaml"}, [this](const json &a) {
            if (!a[0].is_string()) throw JsonRpcException(invalid_params, "Expected YAML text");
            handEye.importCameraYaml(a[0].get<std::string>());
            return true;
        });
        add("handeye.capture", {}, [this, &engine](const json &) {
            handEye.captureSample(onDevice(engine, [&] { return engine.preview(); }));
            return true;
        });
        add("handeye.removeLast", {}, [this](const json &) { handEye.removeLastSample(); return true; });
        add("handeye.clear", {}, [this](const json &) { handEye.clearSamples(); return true; });
        add("handeye.run", {}, [this](const json &) { handEye.runCalibration(); return true; });
        add("handeye.import", {"yaml"}, [this](const json &a) {
            if (!a[0].is_string()) throw JsonRpcException(invalid_params, "Expected YAML text");
            handEye.importHandEyeYaml(a[0].get<std::string>());
            return true;
        });
        add("handeye.verifyCapture", {"cornerIndex"}, [this, &engine](const json &a) {
            const int idx = integer(a[0]);
            handEye.captureVerify(onDevice(engine, [&] { return engine.preview(); }), idx);
            return true;
        });
        add("handeye.verifyClear", {}, [this](const json &) { handEye.clearVerify(); return true; });
    }
};

/**
 * @brief RPC 服务构造函数
 * @param device 传感器引擎实例
 * @param bind 绑定地址
 * @param port 监听端口
 * @param token 鉴权令牌
 */
Server::Server(Engine &device, const std::string &bind, int port, const std::string &token)
    : impl(std::make_unique<Impl>(device)) {
    // 如果绑定局域网地址，要求 token 至少 24 字节，提高安全门槛
    if (bind != "127.0.0.1" && token.size() < 24)
        throw std::runtime_error("LAN binding requires LUMA_TOKEN (at least 24 bytes)");

    // 注册所有 RPC 接口
    impl->bindMethods(device);
    auto &http = impl->http;

    // Keep-alive clients must not occupy the listener and block other customers.
    http.new_task_queue = [] { return new httplib::ThreadPool(4); };
    http.set_tcp_nodelay(true);

    // 设置套接字选项：独占端口，避免 TIME_WAIT 抢占问题
    http.set_socket_options([](socket_t s) {
        const int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char *>(&yes), sizeof(yes));
    });

    http.set_keep_alive_max_count(256);
    http.set_keep_alive_timeout(1);
    http.set_read_timeout(5);          // 读超时 5s
    http.set_write_timeout(10);        // 写超时 10s（支持大点云 Base64 导出）
    http.set_payload_max_length(256 * 1024); // Includes escaped calibration YAML, limited again by the service.

    // /jsonrpc 统一处理 RPC POST 请求
    http.Post("/jsonrpc", [this, token](const httplib::Request &r, httplib::Response &res) {
        // 校验 Bearer token
        if (!token.empty() && r.get_header_value("Authorization") != "Bearer " + token) {
            res.status = 401;
            return;
        }
        // 校验 Content-Type 必须是 application/json
        if (r.get_header_value("Content-Type").find("application/json") != 0) {
            res.status = 415;
            return;
        }
        // 禁止批量请求，防止预览接口被批量放大流量
        auto start = r.body.find_first_not_of(" \t\r\n");
        if (start != std::string::npos && r.body[start] == '[') { res.status = 400; return; }

        // 交给 json-rpc-cxx 处理，返回 json 结果
        res.set_content(impl->rpc.HandleRequest(r.body), "application/json");
    });

    // 绑定端口校验 + 启动监听
    if (port < 1 || port > 65535 || !http.bind_to_port(bind.c_str(), port))
        throw std::runtime_error("Cannot bind " + bind + ":" + std::to_string(port) + " (LUMA_PORT)");

    // 后台线程执行 http 监听循环
    impl->listener = std::thread([&http] { http.listen_after_bind(); });
    // 自旋等待服务启动成功
    while (!http.is_running()) std::this_thread::yield();
}

/**
 * @brief 析构：停止 http 服务，等待监听线程退出
 */
Server::~Server() {
    impl->http.stop();
    impl->listener.join();
}
}
