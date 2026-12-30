#include "recorder.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace luma::capture {
namespace {

bool hasInvalidFilenameChars(const std::string &s) {
    static const std::string forbidden = "/\\:*?\"<>|";
    return s.find_first_of(forbidden) != std::string::npos;
}

std::string makeTimestampFolder() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif
    std::ostringstream oss;
    oss << "scan_" << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

void writeAllBytes(const std::filesystem::path &path, const void *data, std::size_t size) {
    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("无法创建图像文件: " + path.u8string());
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
    if (!out.good()) throw std::runtime_error("写入图像文件失败: " + path.u8string());
}

// 零压缩 8-bit 灰度 BMP 写入（Top-Down 负高度，避免逐行翻转开销）
void writeGrayBmp(const std::filesystem::path &path, int width, int height, const std::uint8_t *pixels) {
    const std::uint32_t stride = (static_cast<std::uint32_t>(width) + 3u) & ~3u;
    const std::uint32_t pixelBytes = stride * static_cast<std::uint32_t>(height);
    const std::uint32_t paletteBytes = 256u * 4u;
    const std::uint32_t headerBytes = 14u + 40u + paletteBytes;
    const std::uint32_t fileSize = headerBytes + pixelBytes;

    std::uint8_t header[54]{};
    header[0] = 'B';
    header[1] = 'M';
    auto put32 = [&](int offset, std::uint32_t v) {
        header[offset + 0] = static_cast<std::uint8_t>(v & 0xFFu);
        header[offset + 1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
        header[offset + 2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
        header[offset + 3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
    };
    auto put16 = [&](int offset, std::uint16_t v) {
        header[offset + 0] = static_cast<std::uint8_t>(v & 0xFFu);
        header[offset + 1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    };
    put32(2, fileSize);
    put32(10, headerBytes);
    put32(14, 40);
    put32(18, static_cast<std::uint32_t>(width));
    put32(22, static_cast<std::uint32_t>(-height)); // 负高度表示从上到下存储
    put16(26, 1);
    put16(28, 8);
    put32(30, 0);
    put32(34, pixelBytes);
    put32(46, 256);

    std::uint8_t palette[256 * 4];
    for (int i = 0; i < 256; ++i) {
        palette[i * 4 + 0] = static_cast<std::uint8_t>(i);
        palette[i * 4 + 1] = static_cast<std::uint8_t>(i);
        palette[i * 4 + 2] = static_cast<std::uint8_t>(i);
        palette[i * 4 + 3] = 0;
    }

    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("无法创建 BMP 文件: " + path.u8string());
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(palette), sizeof(palette));
    if (stride == static_cast<std::uint32_t>(width)) {
        out.write(reinterpret_cast<const char *>(pixels), static_cast<std::streamsize>(pixelBytes));
    } else {
        const std::uint8_t pad[3]{0, 0, 0};
        const std::uint32_t padLen = stride - static_cast<std::uint32_t>(width);
        for (int y = 0; y < height; ++y) {
            out.write(reinterpret_cast<const char *>(pixels + static_cast<std::size_t>(y) * width), width);
            out.write(reinterpret_cast<const char *>(pad), padLen);
        }
    }
    if (!out.good()) throw std::runtime_error("写入 BMP 文件失败: " + path.u8string());
}

void writeGrayPgm(const std::filesystem::path &path, int width, int height, const std::uint8_t *pixels) {
    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("无法创建 PGM 文件: " + path.u8string());
    const std::string header = "P5\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char *>(pixels),
              static_cast<std::streamsize>(static_cast<std::size_t>(width) * height));
    if (!out.good()) throw std::runtime_error("写入 PGM 文件失败: " + path.u8string());
}

void writeGrayPngFast(const std::filesystem::path &path, int width, int height, const std::uint8_t *pixels) {
    const cv::Mat gray(height, width, CV_8UC1, const_cast<std::uint8_t *>(pixels));
    std::vector<std::uint8_t> encoded;
    // PNG compression level 1：无损且比默认级别快约 3 倍，配合多线程可满足高帧率采图
    static const std::vector<int> params{cv::IMWRITE_PNG_COMPRESSION, 1};
    if (!cv::imencode(".png", gray, encoded, params))
        throw std::runtime_error("PNG 编码失败: " + path.u8string());
    writeAllBytes(path, encoded.data(), encoded.size());
}

void writeGrayImage(const std::filesystem::path &path, int width, int height,
                    const std::vector<std::uint8_t> &pixels, SaveFormat format) {
    if (pixels.empty()) return;
    if (pixels.size() != static_cast<std::size_t>(width) * height)
        throw std::runtime_error("图像像素缓冲区大小与宽高不匹配");
    switch (format) {
    case SaveFormat::PngFast:
        writeGrayPngFast(path, width, height, pixels.data());
        break;
    case SaveFormat::Bmp:
        writeGrayBmp(path, width, height, pixels.data());
        break;
    case SaveFormat::Pgm:
        writeGrayPgm(path, width, height, pixels.data());
        break;
    }
}

}

std::string formatExtension(SaveFormat format) {
    switch (format) {
    case SaveFormat::PngFast: return ".png";
    case SaveFormat::Bmp: return ".bmp";
    case SaveFormat::Pgm: return ".pgm";
    }
    return ".png";
}

std::string formatImageFilename(const std::string &prefix, std::uint64_t index,
                                int zeroPadWidth, SaveFormat format) {
    std::ostringstream oss;
    oss << prefix;
    if (zeroPadWidth > 0) oss << std::setw(zeroPadWidth) << std::setfill('0');
    oss << index << formatExtension(format);
    return oss.str();
}

void validateSaveConfig(const SaveConfig &c) {
    if (c.outputDir.empty())
        throw std::invalid_argument("请先设置图像保存目录。");
    if (c.leftPrefix.empty() || c.rightPrefix.empty())
        throw std::invalid_argument("左右相机文件名前缀不能为空。");
    if (hasInvalidFilenameChars(c.leftPrefix) || hasInvalidFilenameChars(c.rightPrefix))
        throw std::invalid_argument("文件名前缀不能包含路径或非法字符（/ \\ : * ? \" < > |）。");
    if (!c.separateFolders && c.leftPrefix == c.rightPrefix)
        throw std::invalid_argument("未开启左右分目录时，左图和右图前缀不能相同。");
    if (c.startIndex < 0)
        throw std::invalid_argument("起始编号不能为负数。");
    if (c.zeroPadWidth < 0 || c.zeroPadWidth > 10)
        throw std::invalid_argument("编号补零位数必须在 0 到 10 之间。");
    if (c.maxBufferMB < 64 || c.maxBufferMB > 16384)
        throw std::invalid_argument("内存缓冲上限必须在 64 MB 到 16384 MB 之间。");
}

std::pair<std::string, std::string> previewRelativePaths(const SaveConfig &config) {
    const std::string leftName = formatImageFilename(config.leftPrefix.empty() ? "l" : config.leftPrefix,
                                                     static_cast<std::uint64_t>(std::max(0, config.startIndex)),
                                                     std::clamp(config.zeroPadWidth, 0, 10), config.format);
    const std::string rightName = formatImageFilename(config.rightPrefix.empty() ? "r" : config.rightPrefix,
                                                      static_cast<std::uint64_t>(std::max(0, config.startIndex)),
                                                      std::clamp(config.zeroPadWidth, 0, 10), config.format);
    if (config.separateFolders) return {"left/" + leftName, "right/" + rightName};
    return {leftName, rightName};
}

struct CaptureRecorder::Impl {
    struct QueuedFrame {
        std::uint64_t index = 0;
        StereoFrame frame;
        std::size_t bytes = 0;
    };

    mutable std::mutex mutex;
    std::condition_variable queueCv;
    std::condition_variable drainedCv;
    std::vector<std::thread> workers;
    bool stopping = false;

    SaveConfig activeConfig;
    std::filesystem::path sessionPath;
    std::filesystem::path leftDir;
    std::filesystem::path rightDir;
    std::ofstream manifest;

    std::deque<QueuedFrame> queue;
    std::uint64_t nextIndex = 1;
    std::uint64_t activeWorkers = 0;
    RecorderStats state;

    std::chrono::steady_clock::time_point rateWindowStart = std::chrono::steady_clock::now();
    std::uint64_t rateWindowSaved = 0;

    void stopWorkers() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        queueCv.notify_all();
        for (auto &t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
        std::lock_guard<std::mutex> lock(mutex);
        stopping = false;
        if (manifest.is_open()) {
            manifest.flush();
            manifest.close();
        }
    }

    void ensureWorkersLocked(int desired) {
        if (!workers.empty()) return;
        const int count = desired > 0
            ? std::clamp(desired, 1, 8)
            : std::clamp(static_cast<int>(std::thread::hardware_concurrency() / 2), 2, 4);
        workers.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i)
            workers.emplace_back([this] { workerLoop(); });
    }

    void workerLoop() {
        for (;;) {
            QueuedFrame item;
            SaveConfig cfg;
            std::filesystem::path lDir, rDir;
            {
                std::unique_lock<std::mutex> lock(mutex);
                queueCv.wait(lock, [&] { return stopping || !queue.empty(); });
                if (queue.empty()) {
                    if (stopping) return;
                    continue;
                }
                item = std::move(queue.front());
                queue.pop_front();
                state.bufferedFrames = queue.size();
                state.bufferedBytes = state.bufferedBytes >= item.bytes ? state.bufferedBytes - item.bytes : 0;
                ++activeWorkers;
                cfg = activeConfig;
                lDir = leftDir;
                rDir = rightDir;
            }

            std::string leftRel, rightRel, err;
            try {
                if (!item.frame.left.empty()) {
                    const std::string name = formatImageFilename(cfg.leftPrefix, item.index,
                                                                 cfg.zeroPadWidth, cfg.format);
                    writeGrayImage(lDir / std::filesystem::u8path(name),
                                   item.frame.width, item.frame.height, item.frame.left, cfg.format);
                    leftRel = cfg.separateFolders ? ("left/" + name) : name;
                }
                if (!item.frame.right.empty()) {
                    const std::string name = formatImageFilename(cfg.rightPrefix, item.index,
                                                                 cfg.zeroPadWidth, cfg.format);
                    writeGrayImage(rDir / std::filesystem::u8path(name),
                                   item.frame.width, item.frame.height, item.frame.right, cfg.format);
                    rightRel = cfg.separateFolders ? ("right/" + name) : name;
                }
            } catch (const std::exception &e) {
                err = e.what();
            } catch (...) {
                err = "图像落盘发生未知错误";
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!err.empty()) {
                    state.lastError = err;
                } else {
                    ++state.savedFrames;
                    ++rateWindowSaved;
                    if (manifest.is_open()) {
                        manifest << item.index << ',' << item.frame.sequence << ','
                                 << std::fixed << std::setprecision(3) << item.frame.angleDeg << ','
                                 << leftRel << ',' << rightRel << '\n';
                    }
                }
                const auto now = std::chrono::steady_clock::now();
                const double sec = std::chrono::duration<double>(now - rateWindowStart).count();
                if (sec >= 0.5) {
                    state.writeFps = rateWindowSaved / sec;
                    rateWindowSaved = 0;
                    rateWindowStart = now;
                }
                if (activeWorkers > 0) --activeWorkers;
                if (!state.recording && queue.empty() && activeWorkers == 0) {
                    state.flushing = false;
                    if (manifest.is_open()) {
                        manifest.flush();
                        manifest.close();
                    }
                    drainedCv.notify_all();
                }
            }
        }
    }
};

CaptureRecorder::CaptureRecorder() : impl(std::make_unique<Impl>()) {}

CaptureRecorder::~CaptureRecorder() {
    finishRecording();
    impl->stopWorkers();
}

std::string CaptureRecorder::startSession(const SaveConfig &config) {
    validateSaveConfig(config);

    std::lock_guard<std::mutex> lock(impl->mutex);
    if (impl->state.recording || impl->state.flushing || !impl->queue.empty() || impl->activeWorkers > 0)
        throw std::runtime_error("上一轮图像仍在保存中，请等待缓存落盘完成后再开始新扫描。");

    std::filesystem::path base = std::filesystem::u8path(config.outputDir);
    std::filesystem::path session = config.createSessionFolder ? (base / makeTimestampFolder()) : base;
    if (config.createSessionFolder && std::filesystem::exists(session)) {
        for (int suffix = 1; suffix < 1000; ++suffix) {
            const auto candidate = base / (makeTimestampFolder() + "_" + std::to_string(suffix));
            if (!std::filesystem::exists(candidate)) {
                session = candidate;
                break;
            }
        }
    }

    const std::filesystem::path lDir = config.separateFolders ? (session / "left") : session;
    const std::filesystem::path rDir = config.separateFolders ? (session / "right") : session;
    std::filesystem::create_directories(lDir);
    std::filesystem::create_directories(rDir);

    if (impl->manifest.is_open()) impl->manifest.close();
    impl->manifest.open(session / "frames.csv", std::ios::out | std::ios::trunc);
    if (impl->manifest.is_open())
        impl->manifest << "frame_index,sequence,angle_deg,left_file,right_file\n";

    impl->activeConfig = config;
    impl->sessionPath = session;
    impl->leftDir = lDir;
    impl->rightDir = rDir;
    impl->nextIndex = static_cast<std::uint64_t>(config.startIndex);
    impl->rateWindowStart = std::chrono::steady_clock::now();
    impl->rateWindowSaved = 0;

    impl->state = {};
    impl->state.recording = true;
    impl->state.flushing = false;
    impl->state.maxBufferBytes = static_cast<std::uint64_t>(config.maxBufferMB) * 1024ull * 1024ull;
    impl->state.activeSessionDir = session.u8string();

    impl->ensureWorkersLocked(config.writerThreads);
    return impl->state.activeSessionDir;
}

bool CaptureRecorder::enqueue(StereoFrame frame) {
    const std::size_t bytes = frame.left.size() + frame.right.size();
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        if (!impl->state.recording) return false;
        if (impl->state.bufferedBytes + bytes > impl->state.maxBufferBytes) {
            ++impl->state.droppedFrames;
            impl->state.lastError = "内存缓冲区已达上限，部分帧已丢弃；建议改用 BMP 格式或增大缓冲上限。";
            return false;
        }
        const std::uint64_t idx = impl->nextIndex++;
        impl->queue.push_back({idx, std::move(frame), bytes});
        ++impl->state.capturedFrames;
        impl->state.bufferedFrames = impl->queue.size();
        impl->state.bufferedBytes += bytes;
    }
    impl->queueCv.notify_one();
    return true;
}

void CaptureRecorder::finishRecording() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    if (!impl->state.recording) return;
    impl->state.recording = false;
    impl->state.flushing = !impl->queue.empty() || impl->activeWorkers > 0;
    if (!impl->state.flushing) {
        if (impl->manifest.is_open()) {
            impl->manifest.flush();
            impl->manifest.close();
        }
        impl->drainedCv.notify_all();
    }
}

void CaptureRecorder::waitForFlush() {
    std::unique_lock<std::mutex> lock(impl->mutex);
    impl->drainedCv.wait(lock, [&] {
        return !impl->state.recording && impl->queue.empty() && impl->activeWorkers == 0;
    });
}

RecorderStats CaptureRecorder::stats() const {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->state;
}

}
