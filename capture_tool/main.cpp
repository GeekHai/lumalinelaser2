#include "capture_window.hpp"
#include "session.hpp"
#include <QApplication>
#include <QMessageBox>
#include <QThread>
#include <exception>

int main(int argc, char **argv) {
    QApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QApplication app(argc, argv);
    app.setApplicationName("LumaCaptureTool");
    app.setStyle("Fusion");

    QThread worker;
    worker.setObjectName("CaptureSensorCore");

    auto *engine = new luma::capture::CaptureEngine;
    engine->moveToThread(&worker);
    QObject::connect(&worker, &QThread::finished, engine, &QObject::deleteLater);
    worker.start();

    int exitCode = 1;
    try {
        std::exception_ptr failure;
        QMetaObject::invokeMethod(engine, [&] {
            try {
                engine->initialize(QCoreApplication::applicationDirPath() + "/config/camera.ini");
            } catch (...) {
                failure = std::current_exception();
            }
        }, Qt::BlockingQueuedConnection);
        if (failure) std::rethrow_exception(failure);

        luma::capture::CaptureWindow window(*engine);
        window.show();
        exitCode = app.exec();
    } catch (const std::exception &e) {
        QMessageBox::critical(nullptr, "LumaCaptureTool",
                              QStringLiteral("启动失败：\n") + QString::fromUtf8(e.what()));
    }

    QMetaObject::invokeMethod(engine, &luma::capture::CaptureEngine::shutdown, Qt::BlockingQueuedConnection);
    worker.quit();
    worker.wait();
    return exitCode;
}
