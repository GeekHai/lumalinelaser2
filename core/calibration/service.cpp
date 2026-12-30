#include "service.hpp"
#include "calibrator.hpp"
#include <QThread>
#include <QObject>
#include <functional>
#include <mutex>
#include <stdexcept>

namespace luma {
struct CalibrationService::Impl {
    QThread worker;
    QObject *context = new QObject;
    mutable std::mutex mutex;
    CalibrationState published;
    Preview publishedPreview;
    Calibrator calibrator;
    std::string device;
    StereoReadyCallback onStereoReady;

    explicit Impl(StereoReadyCallback cb) : onStereoReady(std::move(cb)) {
        worker.setObjectName("CalibrationWorker");
        context->moveToThread(&worker);
        QObject::connect(&worker, &QThread::finished, context, &QObject::deleteLater);
        worker.start();
        published.message = "Configure board and capture varied poses";
    }
    ~Impl() {
        // Drain the sole in-flight job before destroying algorithm state.
        QMetaObject::invokeMethod(context, [] {}, Qt::BlockingQueuedConnection);
        worker.quit();
        worker.wait();
    }
    void launch(const std::string &operation, std::function<void(CalibrationState &, Preview &)> job) {
        std::lock_guard<std::mutex> lock(mutex);
        if (published.busy) throw std::runtime_error("Calibration is busy");
        published.busy = true;
        published.operation = operation;
        published.error.clear();
        QMetaObject::invokeMethod(context, [this, job = std::move(job)] {
            CalibrationState next;
            Preview image;
            {
                std::lock_guard<std::mutex> lock(mutex);
                next = published;
                image = publishedPreview;
            }
            try {
                job(next, image);
            } catch (const std::exception &e) {
                next.error = e.what();
                next.message = "Calibration operation failed";
            } catch (...) {
                next.error = "Unknown calibration error";
            }
            next.options = calibrator.options();
            next.samples = calibrator.sampleCount();
            next.device = device;
            next.busy = false;
            ++next.revision;
            // Previews use a revision sequence: solving changes the image without a new camera frame.
            image.frame.sequence = next.revision;
            {
                std::lock_guard<std::mutex> lock(mutex);
                published = std::move(next);
                publishedPreview = std::move(image);
            }
        }, Qt::QueuedConnection);
    }
};

CalibrationService::CalibrationService(StereoReadyCallback onStereoReady)
    : impl(std::make_unique<Impl>(std::move(onStereoReady))) {}
CalibrationService::~CalibrationService() = default;

void CalibrationService::configure(CalibrationOptions options) {
    Calibrator::validate(options);
    impl->launch("configure", [this, options](CalibrationState &s, Preview &p) {
        impl->calibrator.configure(options);
        impl->device.clear();
        s.result = {}; s.hasResult = false; p = {};
        s.message = "Board configured; samples cleared";
    });
}
void CalibrationService::capture(Preview snapshot) {
    if (!snapshot.status.acquiring || !snapshot.status.fault.empty())
        throw std::runtime_error("Camera must be acquiring without a fault");
    impl->launch("capture", [this, snapshot = std::move(snapshot)](CalibrationState &s, Preview &p) {
        if (!impl->device.empty() && impl->device != snapshot.status.device)
            throw std::runtime_error("Camera identity changed; clear samples");
        auto image = impl->calibrator.add(snapshot.frame);
        impl->device = snapshot.status.device;
        p = {snapshot.status, std::move(image), {}};
        s.result = {}; s.hasResult = false;
        s.message = "Complete board detected; sample accepted";
    });
}
void CalibrationService::removeLast() {
    impl->launch("removeLast", [this](CalibrationState &s, Preview &p) {
        p.frame = impl->calibrator.removeLast();
        if (!impl->calibrator.sampleCount()) impl->device.clear();
        s.result = {}; s.hasResult = false;
        s.message = "Last sample removed";
    });
}
void CalibrationService::clear() {
    impl->launch("clear", [this](CalibrationState &s, Preview &p) {
        impl->calibrator.clear();
        impl->device.clear();
        s.result = {}; s.hasResult = false; p = {};
        s.message = "Samples and result cleared";
    });
}
void CalibrationService::run() {
    impl->launch("run", [this](CalibrationState &s, Preview &p) {
        auto result = impl->calibrator.solve();
        auto corrected = impl->calibrator.corrected();
        s.result = std::move(result);
        s.hasResult = true;
        p.frame = std::move(corrected);
        s.message = "Calibration complete; export YAML to keep the result";
        if (impl->onStereoReady && impl->calibrator.options().mode == "stereo") {
            try { impl->onStereoReady(s.result); } catch (...) {}
        }
    });
}
void CalibrationService::importYaml(std::string yaml) {
    if (yaml.empty() || yaml.size() > 128 * 1024)
        throw std::invalid_argument("YAML size must be 1..131072 bytes");
    impl->launch("import", [this, yaml = std::move(yaml)](CalibrationState &s, Preview &p) {
        // Validate in a temporary object; a bad file must preserve the existing session.
        Calibrator imported;
        auto result = imported.importYaml(yaml);
        impl->calibrator = std::move(imported);
        impl->device.clear();
        s.result = std::move(result); s.hasResult = true; p = {};
        s.message = "YAML imported; no captured images are stored in YAML";
        if (impl->onStereoReady && impl->calibrator.options().mode == "stereo") {
            try { impl->onStereoReady(s.result); } catch (...) {}
        }
    });
}
CalibrationState CalibrationService::status() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->published;
}
Preview CalibrationService::preview() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->publishedPreview;
}
}
