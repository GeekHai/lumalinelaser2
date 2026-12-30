#include "service.hpp"
#include "hand_eye_calibrator.hpp"
#include "../robot/aubo_client.hpp"
#include <QObject>
#include <QThread>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace luma {

struct HandEyeService::Impl {
    QThread worker;
    QObject *context = new QObject;
    mutable std::mutex mutex;
    HandEyeState published;
    Preview publishedPreview;
    AuboRobotClient robot;
    HandEyeCalibrator calibrator;

    Impl() {
        worker.setObjectName("HandEyeWorker");
        context->moveToThread(&worker);
        QObject::connect(&worker, &QThread::finished, context, &QObject::deleteLater);
        worker.start();
        published.robot = robot.status();
        published.options = calibrator.options();
        published.hasCameraIntrinsics = calibrator.hasCameraIntrinsics();
        published.intrinsicsSummary = calibrator.intrinsicsSummary();
        published.message = "请先连接机械臂并加载相机内参，然后多姿态采集棋盘格样本";
    }

    ~Impl() {
        QMetaObject::invokeMethod(context, [] {}, Qt::BlockingQueuedConnection);
        worker.quit();
        worker.wait();
    }

    void launch(const std::string &op, std::function<void(HandEyeState &, Preview &)> job) {
        std::lock_guard<std::mutex> lock(mutex);
        if (published.busy) throw std::runtime_error("手眼标定模块正在处理上一项任务");
        published.busy = true;
        published.operation = op;
        published.error.clear();
        QMetaObject::invokeMethod(context, [this, op, job = std::move(job)] {
            HandEyeState next;
            Preview img;
            {
                std::lock_guard<std::mutex> lock(mutex);
                next = published;
                img = publishedPreview;
            }
            try {
                job(next, img);
            } catch (const std::exception &e) {
                next.error = e.what();
                next.message = "操作失败：" + op;
            } catch (...) {
                next.error = "未知手眼标定异常";
                next.message = "操作失败：" + op;
            }
            next.robot = robot.status();
            next.options = calibrator.options();
            next.hasCameraIntrinsics = calibrator.hasCameraIntrinsics();
            next.intrinsicsSummary = calibrator.intrinsicsSummary();
            next.samples = calibrator.sampleSummaries();
            next.hasResult = calibrator.hasResult();
            if (next.hasResult) next.result = calibrator.result();
            next.busy = false;
            ++next.revision;
            img.frame.sequence = next.revision;
            {
                std::lock_guard<std::mutex> lock(mutex);
                published = std::move(next);
                publishedPreview = std::move(img);
            }
        }, Qt::QueuedConnection);
    }
};

HandEyeService::HandEyeService() : impl(std::make_unique<Impl>()) {}
HandEyeService::~HandEyeService() = default;

void HandEyeService::configureRobot(RobotConfig config) {
    AuboRobotClient::validate(config);
    impl->launch("configureRobot", [this, config = std::move(config)](HandEyeState &s, Preview &) {
        impl->robot.configure(config);
        s.message = "机械臂参数已更新";
    });
}

void HandEyeService::connectRobot() {
    impl->launch("connectRobot", [this](HandEyeState &s, Preview &) {
        impl->robot.connect();
        s.message = impl->robot.status().message;
    });
}

void HandEyeService::disconnectRobot() {
    impl->launch("disconnectRobot", [this](HandEyeState &s, Preview &) {
        impl->robot.disconnect();
        s.message = "已断开机械臂连接";
    });
}

void HandEyeService::refreshRobotPose() {
    impl->launch("refreshRobotPose", [this](HandEyeState &s, Preview &) {
        impl->robot.readCurrentPose();
        s.message = "已刷新机械臂实时位姿";
    });
}

void HandEyeService::configureHandEye(HandEyeOptions options) {
    HandEyeCalibrator::validate(options);
    impl->launch("configureHandEye", [this, options = std::move(options)](HandEyeState &s, Preview &) {
        impl->calibrator.configure(options);
        if (!impl->calibrator.hasResult()) s.result = {};
        s.message = "手眼标定参数已应用";
    });
}

void HandEyeService::setCameraCalibration(const CalibrationResult &calibration) {
    // 来自 CalibrationService 完成回调的自动同步，若当前正忙也排队执行以免丢失
    QMetaObject::invokeMethod(impl->context, [this, calibration] {
        try {
            impl->calibrator.setCameraCalibration(calibration);
            std::lock_guard<std::mutex> lock(impl->mutex);
            impl->published.hasCameraIntrinsics = impl->calibrator.hasCameraIntrinsics();
            impl->published.intrinsicsSummary = impl->calibrator.intrinsicsSummary();
            impl->published.samples = impl->calibrator.sampleSummaries();
            ++impl->published.revision;
        } catch (...) {
        }
    }, Qt::QueuedConnection);
}

void HandEyeService::importCameraYaml(std::string yaml) {
    if (yaml.empty() || yaml.size() > 128 * 1024) {
        throw std::invalid_argument("相机标定 YAML 文件大小不合法");
    }
    impl->launch("importCameraYaml", [this, yaml = std::move(yaml)](HandEyeState &s, Preview &) {
        impl->calibrator.importCameraYaml(yaml);
        s.message = "已成功导入相机标定内参 YAML";
    });
}

void HandEyeService::captureSample(Preview snapshot) {
    if (!snapshot.status.acquiring || !snapshot.status.fault.empty()) {
        throw std::runtime_error("请先在主界面开启相机采集，且确保相机无故障");
    }
    impl->launch("captureSample", [this, snapshot = std::move(snapshot)](HandEyeState &s, Preview &p) {
        const RobotPose pose = impl->robot.readCurrentPose();
        auto annotated = impl->calibrator.addSample(snapshot.frame, pose);
        p = {snapshot.status, std::move(annotated), {}};
        s.result = {};
        s.message = "采集成功！已配对机械臂位姿，当前共 " +
                    std::to_string(impl->calibrator.sampleCount()) + " 组样本";
    });
}

void HandEyeService::removeLastSample() {
    impl->launch("removeLastSample", [this](HandEyeState &s, Preview &p) {
        p.frame = impl->calibrator.removeLastSample();
        s.result = {};
        s.message = "已撤销最后一组手眼样本";
    });
}

void HandEyeService::clearSamples() {
    impl->launch("clearSamples", [this](HandEyeState &s, Preview &p) {
        impl->calibrator.clearSamples();
        s.result = {};
        s.verify = {};
        p = {};
        s.message = "已清空全部手眼样本与结果";
    });
}

void HandEyeService::runCalibration() {
    impl->launch("runCalibration", [this](HandEyeState &s, Preview &) {
        s.result = impl->calibrator.solve();
        s.hasResult = true;
        s.message = "手眼标定完成！可导出 YAML 或立即在下方进行验证";
    });
}

void HandEyeService::importHandEyeYaml(std::string yaml) {
    if (yaml.empty() || yaml.size() > 64 * 1024) {
        throw std::invalid_argument("手眼标定 YAML 文件大小不合法");
    }
    impl->launch("importHandEyeYaml", [this, yaml = std::move(yaml)](HandEyeState &s, Preview &) {
        s.result = impl->calibrator.importHandEyeYaml(yaml);
        s.hasResult = true;
        s.verify = {};
        s.message = "已导入手眼标定矩阵 YAML，可直接进行验证";
    });
}

void HandEyeService::captureVerify(Preview snapshot, int cornerIndex) {
    if (!snapshot.status.acquiring || !snapshot.status.fault.empty()) {
        throw std::runtime_error("请先开启相机采集，且确保相机无故障");
    }
    impl->launch("captureVerify", [this, snapshot = std::move(snapshot), cornerIndex](HandEyeState &s, Preview &p) {
        const RobotPose pose = impl->robot.readCurrentPose();
        auto annotated = impl->calibrator.addVerifySample(snapshot.frame, pose, cornerIndex, s.verify);
        p = {snapshot.status, std::move(annotated), {}};
        s.message = "验证采样完成（当前共 " + std::to_string(s.verify.samples.size()) + " 组验证点）";
    });
}

void HandEyeService::clearVerify() {
    impl->launch("clearVerify", [this](HandEyeState &s, Preview &) {
        impl->calibrator.clearVerify(s.verify);
        s.message = "已清空验证记录";
    });
}

HandEyeState HandEyeService::status() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->published;
}

Preview HandEyeService::preview() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->publishedPreview;
}

} // namespace luma
