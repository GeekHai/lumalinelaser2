#pragma once
#include "centerline.hpp"
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace luma::unet_rt {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr int kNetW = 640;
constexpr int kNetH = 512;
constexpr float kDefaultProbThresh = 0.5f;

namespace fs = std::filesystem;

inline Ort::Env &sharedOrtEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "LumaLineSensor_ORT");
    return env;
}

inline fs::path getExecutableDir() {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0)
            return {};
        if (len < buf.size() - 1) {
            buf.resize(len);
            return fs::path(buf).parent_path();
        }
        buf.resize(buf.size() * 2);
    }
}

inline std::wstring getEnvVarW(const wchar_t *name) {
    if (!name)
        return {};
    const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
    if (needed == 0)
        return {};
    std::wstring val(needed, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, val.data(), needed);
    if (got == 0)
        return {};
    val.resize(got);
    return val;
}

inline fs::path resolveModelPath(const wchar_t *modelFileName,
                                 const wchar_t *envVarName,
                                 const char *tag) {
    std::vector<fs::path> candidates;

    const std::wstring envPath = getEnvVarW(envVarName);
    if (!envPath.empty())
        candidates.emplace_back(envPath);

    const fs::path exeDir = getExecutableDir();
    if (!exeDir.empty()) {
        candidates.push_back(exeDir / L"models" / modelFileName);
        candidates.push_back(exeDir / L".." / L"models" / modelFileName);
        candidates.push_back(exeDir / L".." / L".." / L"models" / modelFileName);
    }

#ifdef LUMA_DEFAULT_MODEL_DIR
    candidates.push_back(fs::u8path(LUMA_DEFAULT_MODEL_DIR) / modelFileName);
#endif

    for (const auto &p : candidates) {
        std::error_code ec;
        if (!p.empty() && fs::exists(p, ec) && fs::is_regular_file(p, ec))
            return fs::weakly_canonical(p, ec);
    }

    std::string msg = std::string("[") + tag + "] 未找到 ONNX 模型文件 " +
                      fs::path(modelFileName).u8string() + "，已尝试路径：";
    for (const auto &p : candidates)
        msg += "\n  - " + p.u8string();
    throw std::runtime_error(msg);
}

// 线程安全惰性初始化的共享模型推理会话（全局复用同一个 Ort::Env，避免多 Env 析构冲突）
class SharedOnnxSession {
public:
    SharedOnnxSession(const wchar_t *modelFileName,
                      const wchar_t *envVarName,
                      const char *tag)
        : modelFileName_(modelFileName),
          envVarName_(envVarName),
          tag_(tag),
          memInfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        // 确保全局 Ort::Env 必然先于本 Session 构造，从而在程序退出时后于所有 Session 析构（避免 UAF 崩溃）
        (void)sharedOrtEnv();
    }

    void run(const float *inputData, int batch, std::vector<float> &outputData) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensureInitializedLocked();

        const int64_t inShape[4] = {batch, 1, kNetH, kNetW};
        const std::size_t elemCount = static_cast<std::size_t>(batch) * kNetH * kNetW;
        Ort::Value inTensor = Ort::Value::CreateTensor<float>(
            memInfo_, const_cast<float *>(inputData), elemCount, inShape, 4);

        const char *inNames[] = {"input"};
        const char *outNames[] = {"prob"};
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, inNames, &inTensor, 1, outNames, 1);

        if (outputs.empty() || !outputs[0].IsTensor())
            throw std::runtime_error(std::string("[") + tag_ + "] ONNX 推理输出无效。");

        const float *outPtr = outputs[0].GetTensorData<float>();
        const std::size_t outCount = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (outCount != elemCount)
            throw std::runtime_error(std::string("[") + tag_ + "] ONNX 输出元素数量与预期不符。");

        outputData.assign(outPtr, outPtr + outCount);
    }

    bool usingCuda() {
        std::lock_guard<std::mutex> lock(mutex_);
        ensureInitializedLocked();
        return usingCuda_;
    }

    std::string modelPath() {
        std::lock_guard<std::mutex> lock(mutex_);
        ensureInitializedLocked();
        return modelPath_.u8string();
    }

private:
    void ensureInitializedLocked() {
        if (session_)
            return;

        modelPath_ = resolveModelPath(modelFileName_, envVarName_, tag_);
        const std::wstring wModelPath = modelPath_.wstring();
        Ort::Env &env = sharedOrtEnv();

        bool cudaAttached = false;
        try {
            Ort::SessionOptions cudaOpts;
            cudaOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            OrtCUDAProviderOptions cudaProvOpts{};
            cudaProvOpts.device_id = 0;
            cudaProvOpts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            cudaOpts.AppendExecutionProvider_CUDA(cudaProvOpts);
            cudaAttached = true;

            session_ = std::make_unique<Ort::Session>(env, wModelPath.c_str(), cudaOpts);
            usingCuda_ = true;
            std::cerr << "[LumaLineSensor][" << tag_
                      << "] ONNX Runtime session initialized with CUDAExecutionProvider (GPU). Model: "
                      << modelPath_.u8string() << std::endl;
        } catch (const Ort::Exception &e) {
            std::cerr << "[LumaLineSensor][" << tag_ << "] WARNING: CUDA EP "
                      << (cudaAttached ? "session creation" : "registration")
                      << " failed (" << e.what()
                      << "), falling back to CPUExecutionProvider." << std::endl;
            session_.reset();
            usingCuda_ = false;
        }

        if (!session_) {
            Ort::SessionOptions cpuOpts;
            cpuOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            cpuOpts.SetIntraOpNumThreads(4);
            session_ = std::make_unique<Ort::Session>(env, wModelPath.c_str(), cpuOpts);
            usingCuda_ = false;
            std::cerr << "[LumaLineSensor][" << tag_
                      << "] ONNX Runtime session initialized with CPUExecutionProvider (4 threads). Model: "
                      << modelPath_.u8string() << std::endl;
        }

        // Batch=2 预热 2 次消除首帧延迟尖峰
        const std::size_t warmElems = static_cast<std::size_t>(2) * kNetH * kNetW;
        std::vector<float> warmIn(warmElems, 0.0f);
        const int64_t warmShape[4] = {2, 1, kNetH, kNetW};
        Ort::Value warmTensor = Ort::Value::CreateTensor<float>(
            memInfo_, warmIn.data(), warmElems, warmShape, 4);
        const char *inNames[] = {"input"};
        const char *outNames[] = {"prob"};
        for (int i = 0; i < 2; ++i)
            (void)session_->Run(Ort::RunOptions{nullptr}, inNames, &warmTensor, 1, outNames, 1);
    }

    const wchar_t *modelFileName_;
    const wchar_t *envVarName_;
    const char *tag_;
    std::mutex mutex_;
    Ort::MemoryInfo memInfo_;
    std::unique_ptr<Ort::Session> session_;
    fs::path modelPath_;
    bool usingCuda_ = false;
};

struct QParams {
    double q00 = 0.0, q03 = 0.0;
    double q11 = 0.0, q13 = 0.0;
    double q23 = 0.0;
    double q32 = 0.0, q33 = 0.0;
    double crX = 0.0;
    double baseline = 0.0;
    double minZ = 10.0;
    double maxZ = 1200.0;
    bool valid = false;
};

inline QParams parseQ(const cv::Mat &Q) {
    QParams qp;
    if (Q.empty() || Q.rows != 4 || Q.cols != 4)
        return qp;
    cv::Mat q64;
    if (Q.type() == CV_64F)
        q64 = Q;
    else
        Q.convertTo(q64, CV_64F);
    if (!cv::checkRange(q64))
        return qp;
    qp.q00 = q64.at<double>(0, 0);
    qp.q03 = q64.at<double>(0, 3);
    qp.q11 = q64.at<double>(1, 1);
    qp.q13 = q64.at<double>(1, 3);
    qp.q23 = q64.at<double>(2, 3);
    qp.q32 = q64.at<double>(3, 2);
    qp.q33 = q64.at<double>(3, 3);
    if (std::abs(qp.q32) < 1e-12 || !std::isfinite(qp.q23))
        return qp;
    qp.crX = 1.0 / qp.q32;
    qp.baseline = std::abs(qp.crX);
    qp.minZ = std::max(10.0, 0.25 * qp.baseline);
    qp.maxZ = std::max(1200.0, 35.0 * qp.baseline);
    qp.valid = (qp.baseline > 1e-3 && qp.baseline < 10000.0);
    return qp;
}

inline bool triangulate(const QParams &qp, double uL, double uR, double y, cv::Vec3d &p3) {
    const double w = qp.q32 * (uL - uR) + qp.q33;
    if (std::abs(w) < 1e-9)
        return false;
    const double z = qp.q23 / w;
    if (!std::isfinite(z) || z < qp.minZ || z > qp.maxZ)
        return false;
    p3[0] = (qp.q00 * uL + qp.q03) / w;
    p3[1] = (qp.q11 * y + qp.q13) / w;
    p3[2] = z;
    return std::isfinite(p3[0]) && std::isfinite(p3[1]);
}

inline void preprocessOne(const cv::Mat &gray, float *dst) {
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(kNetW, kNetH), 0.0, 0.0, cv::INTER_AREA);
    constexpr float kInv255 = 1.0f / 255.0f;
    cv::parallel_for_(cv::Range(0, kNetH), [&](const cv::Range &rng) {
        for (int y = rng.start; y < rng.end; ++y) {
            const auto *srcRow = resized.ptr<std::uint8_t>(y);
            float *dstRow = dst + static_cast<std::size_t>(y) * kNetW;
            for (int x = 0; x < kNetW; ++x)
                dstRow[x] = static_cast<float>(srcRow[x]) * kInv255;
        }
    });
}

inline std::vector<double> extractSubpixelByRow(const cv::Mat &gray,
                                                const float *probMap,
                                                const CenterlineConfig &config,
                                                float probThresh = kDefaultProbThresh) {
    const int H = gray.rows;
    const int W = gray.cols;
    std::vector<double> centers(static_cast<std::size_t>(H), kNan);
    if (H <= 0 || W <= 0)
        return centers;

    const float scaleX = static_cast<float>(kNetW) / static_cast<float>(W);
    const float scaleY = static_cast<float>(kNetH) / static_cast<float>(H);

    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range &range) {
        std::vector<float> rowProb(static_cast<std::size_t>(W));
        for (int y = range.start; y < range.end; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * scaleY - 0.5f;
            fy = std::min(std::max(fy, 0.0f), static_cast<float>(kNetH - 1));
            const int y0 = static_cast<int>(std::floor(fy));
            const int y1 = std::min(y0 + 1, kNetH - 1);
            const float dy = fy - static_cast<float>(y0);
            const float *pr0 = probMap + static_cast<std::size_t>(y0) * kNetW;
            const float *pr1 = probMap + static_cast<std::size_t>(y1) * kNetW;

            int bestS = -1, bestE = -1;
            float bestScore = 0.0f;
            int curS = -1, curE = -1;
            float curScore = 0.0f;
            int gap = 0;

            for (int x = 0; x < W; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * scaleX - 0.5f;
                fx = std::min(std::max(fx, 0.0f), static_cast<float>(kNetW - 1));
                const int x0 = static_cast<int>(std::floor(fx));
                const int x1 = std::min(x0 + 1, kNetW - 1);
                const float dx = fx - static_cast<float>(x0);
                const float top = pr0[x0] + (pr0[x1] - pr0[x0]) * dx;
                const float bot = pr1[x0] + (pr1[x1] - pr1[x0]) * dx;
                const float p = top + (bot - top) * dy;
                rowProb[static_cast<std::size_t>(x)] = p;

                if (p >= probThresh) {
                    if (curS < 0) {
                        curS = x; curE = x; curScore = p; gap = 0;
                    } else {
                        curE = x; curScore += p; gap = 0;
                    }
                } else if (curS >= 0) {
                    if (++gap > 2) {
                        if (curScore > bestScore) {
                            bestScore = curScore; bestS = curS; bestE = curE;
                        }
                        curS = -1; curScore = 0.0f;
                    }
                }
            }
            if (curS >= 0 && curScore > bestScore) {
                bestScore = curScore; bestS = curS; bestE = curE;
            }
            if (bestS < 0)
                continue;

            const int wx0 = std::max(0, bestS - 1);
            const int wx1 = std::min(W - 1, bestE + 1);
            const auto *rawRow = gray.ptr<std::uint8_t>(y);

            int validPx = 0;
            float minV = 255.0f, maxV = 0.0f;
            for (int x = wx0; x <= wx1; ++x) {
                if (rowProb[static_cast<std::size_t>(x)] >= probThresh)
                    ++validPx;
                const float v = static_cast<float>(rawRow[x]);
                if (v < minV) minV = v;
                if (v > maxV) maxV = v;
            }
            if (validPx < config.minimumBrightPixels)
                continue;
            if (config.grayThreshold > 80 && maxV < static_cast<float>(config.grayThreshold - 40))
                continue;

            const float contrast = maxV - minV;
            double sumWX = 0.0, sumW = 0.0;
            for (int x = wx0; x <= wx1; ++x) {
                const float p = rowProb[static_cast<std::size_t>(x)];
                double w = static_cast<double>(p);
                if (contrast > 5.0f) {
                    const float netI = static_cast<float>(rawRow[x]) - minV - 0.2f * contrast;
                    w = static_cast<double>(netI > 0.0f ? netI : 0.0f) * static_cast<double>(p);
                }
                sumWX += static_cast<double>(x) * w;
                sumW += w;
            }
            if (sumW > 1e-5)
                centers[static_cast<std::size_t>(y)] = sumWX / sumW;
        }
    });
    return centers;
}

inline void filter3dSegments(const QParams &qp, int H, StereoCenterlineResult &res,
                             int minSegLen = 4, double distBase = 3.5, double distSlope = 0.5) {
    if (!qp.valid || H <= 0)
        return;
    std::vector<std::vector<int>> segs;
    std::vector<int> cur;
    cv::Vec3d lastP3(0.0, 0.0, 0.0);

    for (int y = 0; y < H; ++y) {
        const std::size_t idx = static_cast<std::size_t>(y);
        if (!std::isfinite(res.left[idx]) || !std::isfinite(res.right[idx]))
            continue;
        cv::Vec3d p3;
        if (!triangulate(qp, res.left[idx], res.right[idx], static_cast<double>(y), p3)) {
            res.left[idx] = kNan;
            res.right[idx] = kNan;
            continue;
        }
        if (cur.empty()) {
            cur.push_back(y);
            lastP3 = p3;
        } else {
            const int dy = y - cur.back();
            if (dy <= 6 && cv::norm(p3 - lastP3) <= distBase + distSlope * static_cast<double>(dy)) {
                cur.push_back(y);
                lastP3 = p3;
            } else {
                segs.push_back(std::move(cur));
                cur = {y};
                lastP3 = p3;
            }
        }
    }
    if (!cur.empty())
        segs.push_back(std::move(cur));

    std::vector<std::uint8_t> keep(static_cast<std::size_t>(H), 0);
    for (const auto &sg : segs) {
        if (static_cast<int>(sg.size()) >= minSegLen) {
            for (int y : sg)
                keep[static_cast<std::size_t>(y)] = 1;
        }
    }
    for (int y = 0; y < H; ++y) {
        const std::size_t idx = static_cast<std::size_t>(y);
        if (!keep[idx]) {
            res.left[idx] = kNan;
            res.right[idx] = kNan;
        }
    }
}

} // namespace luma::unet_rt
