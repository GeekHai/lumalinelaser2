#include "core/engine.hpp"
#include "rpc/server.hpp"
#include "ui/window.hpp"
#include <QApplication>
#include <QMessageBox>
#include <QThread>
#include <QThreadPool>

/*
创建 Qt 应用、设备工作线程和内置 RPC。
先让 Engine 归属工作线程，再创建设备。退出时按窗口、RPC、设备的顺序回收，监听线程退出时设备事件循环仍可用。
*/

int main(int argc, char **argv) {
    // 开启Qt高DPI缩放适配，高分屏界面不会模糊
    QApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    // 创建Qt应用实例
    QApplication app(argc, argv);
    // 设置应用名称
    app.setApplicationName("LumaLineSensor");
    // 使用Fusion样式，跨平台外观统一
    app.setStyle("Fusion");

    // 新建工作线程，用来跑传感器核心引擎，避免阻塞UI
    QThread worker;
    worker.setObjectName("SensorCore");

    // 创建传感器核心引擎对象
    auto *engine = new luma::Engine;
    // 将engine对象移动到worker子线程，后续它的槽函数在子线程执行
    engine->moveToThread(&worker);

    // 线程结束时，延时销毁engine对象，安全释放资源
    QObject::connect(&worker, &QThread::finished, engine, &QObject::deleteLater);

    // 启动工作线程
    worker.start();

    // 默认退出码为1（异常退出标记）
    int exitCode = 1;

    try {
        // 保存异常捕获点，用于跨线程传递异常
        std::exception_ptr failure;

        // 阻塞队列方式调用engine初始化函数：
        // 代码在worker线程执行，主线程阻塞等待执行完成
        //`QMetaObject::invokeMethod` 是 Qt 元对象系统提供的静态函数，用来通过元对象动态调用一个 QObject 的可调用方法
        QMetaObject::invokeMethod(engine, [&] {
            try {
                engine->initialize(QCoreApplication::applicationDirPath() + "/config/camera.ini");
            } catch (...) {
                // 如果子线程内部抛出异常，保存异常信息
                failure = std::current_exception();
            }
        }, Qt::BlockingQueuedConnection);

        // 如果子线程捕获到异常，主线程重新抛出
        if (failure) std::rethrow_exception(failure);

        // 读取环境变量：绑定地址、安全令牌、端口号，带默认值
        auto bind = qEnvironmentVariable("LUMA_BIND", "127.0.0.1").toStdString();
        auto token = qEnvironmentVariable("LUMA_TOKEN").toStdString();
        int port = qEnvironmentVariable("LUMA_PORT", "18686").toInt();

        // 启动RPC服务，绑定引擎、地址、端口、鉴权token
        luma::Server server(*engine, bind, port, token);

        // 如果绑定0.0.0.0，客户端本地连接用127.0.0.1
        const std::string host = bind == "0.0.0.0" ? "127.0.0.1" : bind;

        // 创建客户端，打开主窗口，传入客户端和地址文本
        luma::Window window(luma::Client(host, port, token), QString::fromStdString(bind) + ":" + QString::number(port));
        window.show();

        // 启动Qt事件循环，UI开始运行
        exitCode = app.exec();

        // 等待全局线程池所有任务执行完毕
        QThreadPool::globalInstance()->waitForDone();
    } catch (const std::exception &e) {
        // 捕获异常，弹窗提示用户启动失败并打印异常详情
        QMessageBox::critical(nullptr, "LumaLineSensor", QStringLiteral("启动失败，请检查端口及配置。\n") + QString::fromUtf8(e.what()));
    }

    // 阻塞调用引擎shutdown，在子线程安全执行关闭逻辑
    QMetaObject::invokeMethod(engine, &luma::Engine::shutdown, Qt::BlockingQueuedConnection);
    // 请求工作线程退出事件循环
    worker.quit();
    // 主线程等待worker线程彻底退出
    worker.wait();

    // 返回退出码
    return exitCode;
}
