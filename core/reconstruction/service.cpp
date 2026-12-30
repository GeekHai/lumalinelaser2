#include "service.hpp"
#include "centerline.hpp"
#include "reconstructor.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace luma {
namespace {
constexpr std::size_t kMaxQueueFrames = 64;
constexpr std::size_t kMaxPreviewPoints = 24000;
constexpr std::size_t kMaxFullCloudPoints = 5000000;

Cloud downsampleCloud(const Cloud &source, std::size_t maxPoints) {
    if (source.size() <= maxPoints) return source;
    Cloud result;
    const std::size_t stride = std::max<std::size_t>(1, (source.size() + maxPoints - 1) / maxPoints);
    result.reserve((source.size() + stride - 1) / stride);
    for (std::size_t i = 0; i < source.size(); i += stride)
        result.push_back(source[i]);
    return result;
}
}

struct ReconstructionService::Impl {
    mutable std::mutex mutex;
    std::condition_variable cv;
    StereoReconstructor reconstructor;
    ReconstructionState published;
    std::deque<StereoFrame> queue;
    Cloud fullCloud;
    Cloud previewCloud;
    bool stopping = false;
    bool workerBusy = false;
    std::uint64_t activeSessionId = 0;
    std::thread worker;

    explicit Impl(std::unique_ptr<ICenterlineExtractor> extractor)
        : reconstructor(std::move(extractor)) {
        published.centerline = reconstructor.centerlineConfig();
        published.message = "请先完成或导入双目标定，然后开启采集并启动电机扫描";
        worker = std::thread([this] { run(); });
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            queue.clear();
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    void publishPreviewLocked() {
        previewCloud = downsampleCloud(fullCloud, kMaxPreviewPoints);
        published.totalPoints = fullCloud.size();
        ++published.revision;
    }

    void run() {
        auto lastPublish = std::chrono::steady_clock::now();
        for (;;) {
            StereoFrame frame;
            std::uint64_t jobSession = 0;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stopping || !queue.empty(); });
                if (stopping) return;
                frame = std::move(queue.front());
                queue.pop_front();
                jobSession = activeSessionId;
                workerBusy = true;
                published.processing = true;
            }

            Cloud framePoints;
            FrameTriangulationStats stats;
            std::string errorText;
            try {
                // Reconstructor calibration/config only mutated while queue is drained under mutex;
                // hold a short lock around process() to guarantee calibration reload safety.
                std::lock_guard<std::mutex> lock(mutex);
                if (jobSession == activeSessionId && reconstructor.isReady())
                    framePoints = reconstructor.process(frame, stats);
            } catch (const std::exception &e) {
                errorText = e.what();
            } catch (...) {
                errorText = "三维重建算法发生未知异常";
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (jobSession == activeSessionId) {
                    if (!errorText.empty()) {
                        published.error = errorText;
                        published.message = "重建处理出错";
                    } else {
                        ++published.processedFrames;
                        published.matchedRows += stats.matchedRows;
                        published.zeroDisparityCount += stats.zeroDisparityCount;
                        published.invalidProjectionCount += stats.invalidProjectionCount;
                        published.nonPositiveDepthCount += stats.nonPositiveDepthCount;

                        if (!framePoints.empty() && fullCloud.size() < kMaxFullCloudPoints) {
                            const std::size_t remain = kMaxFullCloudPoints - fullCloud.size();
                            const std::size_t count = std::min(remain, framePoints.size());
                            fullCloud.insert(fullCloud.end(), framePoints.begin(), framePoints.begin() + count);
                        }
                        const auto now = std::chrono::steady_clock::now();
                        const bool queueEmpty = queue.empty();
                        if (queueEmpty || now - lastPublish >= std::chrono::milliseconds(80)) {
                            publishPreviewLocked();
                            lastPublish = now;
                        } else {
                            published.totalPoints = fullCloud.size();
                        }
                        if (published.active) {
                            published.message = "扫描重建中";
                        } else if (queueEmpty) {
                            if (fullCloud.empty() && published.processedFrames > 0) {
                                published.message = "扫描完成但未生成有效三维点，请检查激光阈值、左右图顺序与双目标定";
                            } else {
                                published.message = "扫描重建完成，可预览或保存点云";
                            }
                        }
                    }
                }
                workerBusy = !queue.empty();
                published.processing = workerBusy;
                if (!workerBusy && !published.active && jobSession == activeSessionId) {
                    // Ensure final state & preview cloud are always published when last frame completes.
                    publishPreviewLocked();
                }
            }
        }
    }
};

ReconstructionService::ReconstructionService()
    : impl(std::make_unique<Impl>(makeIntensityCentroidExtractor())) {}

ReconstructionService::ReconstructionService(std::unique_ptr<ICenterlineExtractor> extractor)
    : impl(std::make_unique<Impl>(std::move(extractor))) {}

ReconstructionService::~ReconstructionService() = default;

bool ReconstructionService::hasCalibration() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->published.calibrationLoaded;
}

void ReconstructionService::loadCalibration(const CalibrationResult &calibration) {
    std::lock_guard<std::mutex> lock(impl->mutex);
    impl->reconstructor.loadCalibration(calibration);
    impl->published.calibrationLoaded = true;
    impl->published.calibrationWidth = impl->reconstructor.calibrationWidth();
    impl->published.calibrationHeight = impl->reconstructor.calibrationHeight();
    impl->published.baselineMm = impl->reconstructor.baselineMm();
    impl->published.error.clear();
    impl->published.message = "双目标定已加载，开启采集并启动电机扫描即可实时重建";
}

void ReconstructionService::loadCalibrationYaml(const std::string &yaml) {
    // Parse and validate outside lock to avoid blocking status reads, then commit atomically.
    StereoReconstructor probe;
    probe.loadCalibrationYaml(yaml);
    std::lock_guard<std::mutex> lock(impl->mutex);
    impl->reconstructor.loadCalibrationYaml(yaml);
    impl->published.calibrationLoaded = true;
    impl->published.calibrationWidth = impl->reconstructor.calibrationWidth();
    impl->published.calibrationHeight = impl->reconstructor.calibrationHeight();
    impl->published.baselineMm = impl->reconstructor.baselineMm();
    impl->published.error.clear();
    impl->published.message = "双目标定 YAML 已加载，开启采集并启动电机扫描即可实时重建";
}

std::vector<CenterlineAlgorithmInfo> ReconstructionService::listAlgorithms() const {
    return defaultCenterlineRegistry().available();
}

void ReconstructionService::configureCenterline(const CenterlineConfig &config) {
    validateCenterlineConfig(config);
    std::lock_guard<std::mutex> lock(impl->mutex);
    impl->reconstructor.configureCenterline(config);
    impl->published.centerline = impl->reconstructor.centerlineConfig();
    impl->published.error.clear();
}

void ReconstructionService::setExtractor(std::unique_ptr<ICenterlineExtractor> extractor) {
    if (!extractor) throw std::invalid_argument("中心线提取器不能为空。");
    std::lock_guard<std::mutex> lock(impl->mutex);
    impl->reconstructor.setExtractor(std::move(extractor));
    impl->published.centerline = impl->reconstructor.centerlineConfig();
}

void ReconstructionService::beginSession() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    if (!impl->published.calibrationLoaded)
        throw std::runtime_error("尚未加载双目标定参数，无法开始三维重建。");
    ++impl->activeSessionId;
    impl->queue.clear();
    impl->fullCloud.clear();
    impl->previewCloud.clear();
    impl->published.sessionId = impl->activeSessionId;
    impl->published.active = true;
    impl->published.processedFrames = 0;
    impl->published.droppedFrames = 0;
    impl->published.totalPoints = 0;
    impl->published.matchedRows = 0;
    impl->published.zeroDisparityCount = 0;
    impl->published.invalidProjectionCount = 0;
    impl->published.nonPositiveDepthCount = 0;
    impl->published.error.clear();
    impl->published.message = "扫描重建中";
    ++impl->published.revision;
}

void ReconstructionService::enqueueFrame(StereoFrame frame) {
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        if (!impl->published.active || !impl->published.calibrationLoaded) return;
        if (impl->queue.size() >= kMaxQueueFrames) {
            impl->queue.pop_front();
            ++impl->published.droppedFrames;
        }
        impl->queue.push_back(std::move(frame));
        impl->published.processing = true;
    }
    impl->cv.notify_one();
}

void ReconstructionService::finishSession() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    if (!impl->published.active) return;
    impl->published.active = false;
    if (!impl->workerBusy && impl->queue.empty()) {
        impl->publishPreviewLocked();
        if (impl->fullCloud.empty() && impl->published.processedFrames > 0) {
            impl->published.message = "扫描完成但未生成有效三维点，请检查激光阈值、左右图顺序与双目标定";
        } else if (impl->fullCloud.empty()) {
            impl->published.message = "扫描已结束（未收到可处理图像）";
        } else {
            impl->published.message = "扫描重建完成，可预览或保存点云";
        }
    } else {
        impl->published.message = "电机扫描已结束，正在完成剩余帧重建…";
    }
}

void ReconstructionService::clearCloud() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    ++impl->activeSessionId;
    impl->queue.clear();
    impl->fullCloud.clear();
    impl->previewCloud.clear();
    impl->published.active = false;
    impl->published.processedFrames = 0;
    impl->published.droppedFrames = 0;
    impl->published.totalPoints = 0;
    impl->published.matchedRows = 0;
    impl->published.zeroDisparityCount = 0;
    impl->published.invalidProjectionCount = 0;
    impl->published.nonPositiveDepthCount = 0;
    impl->published.error.clear();
    impl->published.message = impl->published.calibrationLoaded
        ? "点云已清空，点击启动电机扫描可重新重建"
        : "请先完成或导入双目标定";
    ++impl->published.revision;
}

ReconstructionState ReconstructionService::status() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->published;
}

Cloud ReconstructionService::previewCloud() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->previewCloud;
}

Cloud ReconstructionService::fullCloud() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->fullCloud;
}

}
