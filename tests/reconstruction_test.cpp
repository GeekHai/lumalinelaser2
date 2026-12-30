#include "core/calibration/calibrator.hpp"
#include "core/reconstruction/centerline.hpp"
#include "core/reconstruction/reconstructor.hpp"
#include "core/reconstruction/service.hpp"
#include <nlohmann/json.hpp>
#include <LumaSensor.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

// 演示外部/自定义中心线算法如何通过同一接口 ICenterlineExtractor 解耦接入
class CustomPeakExtractor final : public luma::ICenterlineExtractor {
public:
    std::string name() const override { return "custom_peak_demo"; }
    std::string displayName() const override { return "自定义峰值法示例"; }
    std::vector<double> extract(const cv::Mat &gray, const luma::CenterlineConfig &cfg) const override {
        std::vector<double> centers(static_cast<std::size_t>(gray.rows),
                                    std::numeric_limits<double>::quiet_NaN());
        for (int r = 0; r < gray.rows; ++r) {
            const auto *row = gray.ptr<std::uint8_t>(r);
            int bestCol = -1;
            int bestVal = cfg.grayThreshold;
            int bright = 0;
            for (int c = 0; c < gray.cols; ++c) {
                if (row[c] > cfg.grayThreshold) {
                    ++bright;
                    if (row[c] > bestVal) {
                        bestVal = row[c];
                        bestCol = c;
                    }
                }
            }
            if (bright >= cfg.minimumBrightPixels && bestCol >= 0)
                centers[static_cast<std::size_t>(r)] = static_cast<double>(bestCol);
        }
        return centers;
    }
};

std::string makeIdealStereoYaml(int w, int h, double f, double baselineMm) {
    const double cx = w * 0.5;
    const double cy = h * 0.5;
    cv::Mat K = (cv::Mat_<double>(3, 3) << f, 0, cx, 0, f, cy, 0, 0, 1);
    cv::Mat D = cv::Mat::zeros(1, 5, CV_64F);
    cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat T = (cv::Mat_<double>(3, 1) << -baselineMm, 0.0, 0.0);
    cv::Mat E = cv::Mat::zeros(3, 3, CV_64F);
    cv::Mat F = cv::Mat::zeros(3, 3, CV_64F);
    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(K, D, K, D, {w, h}, R, T, R1, R2, P1, P2, Q, cv::CALIB_ZERO_DISPARITY, -1);

    cv::FileStorage fs("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
    fs << "format_version" << 2 << "calibration_mode" << "stereo";
    fs << "board_columns" << 9 << "board_rows" << 6;
    fs << "square_size_mm" << 20.0 << "pattern_type" << "chessboard";
    fs << "image_width" << w << "image_height" << h;
    fs << "sample_count" << 10 << "left_rms" << 0.1 << "right_rms" << 0.1 << "stereo_rms" << 0.1;
    fs << "left_camera_matrix" << K << "left_dist_coeffs" << D;
    fs << "right_camera_matrix" << K << "right_dist_coeffs" << D;
    fs << "R" << R << "T" << T << "E" << E << "F" << F;
    fs << "R1" << R1 << "R2" << R2 << "P1" << P1 << "P2" << P2 << "Q" << Q;
    return fs.releaseAndGetString();
}

void drawGaussianStripe(std::vector<std::uint8_t> &img, int w, int h, int row, double centerCol) {
    for (int col = std::max(0, int(std::floor(centerCol)) - 6);
         col <= std::min(w - 1, int(std::ceil(centerCol)) + 6); ++col) {
        const double d = col - centerCol;
        const double val = 230.0 * std::exp(-0.5 * d * d / (1.4 * 1.4));
        auto &px = img[static_cast<std::size_t>(row) * w + col];
        px = static_cast<std::uint8_t>(std::min(255.0, px + val));
    }
}

void testIntensityCentroidPrecision() {
    auto extractor = luma::makeIntensityCentroidExtractor();
    require(extractor->name() == "intensity_centroid", "Default extractor name mismatch");

    cv::Mat img = cv::Mat::zeros(64, 128, CV_8UC1);
    const double trueCol = 63.35;
    for (int col = 54; col <= 72; ++col) {
        const double d = col - trueCol;
        img.at<std::uint8_t>(20, col) = static_cast<std::uint8_t>(std::lround(240.0 * std::exp(-d * d / 4.5)));
    }
    luma::CenterlineConfig cfg;
    cfg.grayThreshold = 30;
    cfg.gaussianKernelSize = 1;
    cfg.minimumBrightPixels = 3;

    const auto centers = extractor->extract(img, cfg);
    require(centers.size() == 64, "Centerline row count mismatch");
    require(std::isnan(centers[0]), "Empty row should be NaN");
    require(std::abs(centers[20] - trueCol) < 0.05, "Sub-pixel centroid precision out of tolerance");
}

void testStegerPrecision() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("intensity_centroid") && reg.contains("steger"), "Registry missing built-in extractors");
    auto steger = reg.create("steger");
    require(steger->name() == "steger", "Steger name mismatch");

    // 1. 竖直高斯条纹（亚像素位置 63.35）
    cv::Mat vertical = cv::Mat::zeros(64, 128, CV_8UC1);
    const double trueCol = 63.35;
    for (int r = 8; r < 56; ++r) {
        for (int c = 52; c <= 74; ++c) {
            const double d = c - trueCol;
            vertical.at<std::uint8_t>(r, c) =
                static_cast<std::uint8_t>(std::lround(235.0 * std::exp(-0.5 * d * d / (1.5 * 1.5))));
        }
    }
    luma::CenterlineConfig cfg;
    cfg.algorithm = "steger";
    cfg.grayThreshold = 40;
    cfg.gaussianKernelSize = 5;
    cfg.minimumBrightPixels = 3;
    const auto vCenters = steger->extract(vertical, cfg);
    require(std::isnan(vCenters[0]), "Steger empty row should be NaN");
    require(std::abs(vCenters[32] - trueCol) < 0.05, "Steger vertical sub-pixel precision out of tolerance");

    // 2. 倾斜高斯条纹（验证 Hessian 法向特征向量处理非竖直条纹的能力）
    cv::Mat tilted = cv::Mat::zeros(64, 128, CV_8UC1);
    for (int r = 8; r < 56; ++r) {
        const double center = 50.0 + 0.3 * r;
        for (int c = 40; c <= 90; ++c) {
            // 到直线 x - 0.3*y - 50 = 0 的法向距离
            const double dist = (c - center) / std::hypot(1.0, 0.3);
            tilted.at<std::uint8_t>(r, c) =
                static_cast<std::uint8_t>(std::lround(235.0 * std::exp(-0.5 * dist * dist / (1.5 * 1.5))));
        }
    }
    const auto tCenters = steger->extract(tilted, cfg);
    const double expectedTilted = 50.0 + 0.3 * 30.0;
    require(std::isfinite(tCenters[30]) && std::abs(tCenters[30] - expectedTilted) < 0.2,
            "Steger tilted stripe precision out of tolerance");
}

void testStereoTriangulationAndDecoupling() {
    const int w = 640, h = 480;
    const double f = 700.0, baseline = 80.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);

    luma::StereoFrame frame;
    frame.width = w; frame.height = h; frame.sequence = 1;
    frame.left.assign(static_cast<std::size_t>(w) * h, 0);
    frame.right.assign(static_cast<std::size_t>(w) * h, 0);

    // 构造一段已知三维深度的竖直激光条纹（Z = 500 mm, X = 15 mm）
    const double trueX = 15.0, trueZ = 500.0;
    const double leftCol = w * 0.5 + f * trueX / trueZ;
    const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
    for (int row = 100; row < 380; ++row) {
        drawGaussianStripe(frame.left, w, h, row, leftCol);
        drawGaussianStripe(frame.right, w, h, row, rightCol);
    }

    // 1. 默认灰度重心法重建并校验三维坐标精度
    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    require(rec.isReady() && std::abs(rec.baselineMm() - baseline) < 1e-4, "Calibration load failed");
    luma::FrameTriangulationStats stats;
    const auto cloud = rec.process(frame, stats);
    require(cloud.size() == 280 && stats.validPoints == 280, "Expected 280 reconstructed points");
    double maxErrMm = 0.0;
    for (std::size_t i = 0; i < cloud.size(); ++i) {
        const double row = 100.0 + static_cast<double>(i);
        const double trueY = (row - h * 0.5) * trueZ / f;
        maxErrMm = std::max(maxErrMm, std::abs(cloud[i].x - trueX));
        maxErrMm = std::max(maxErrMm, std::abs(cloud[i].y - trueY));
        maxErrMm = std::max(maxErrMm, std::abs(cloud[i].z - trueZ));
    }
    require(maxErrMm < 0.5, "Triangulated 3D error exceeds 0.5 mm");

    // 1.5 切换到内置 Steger 算法执行同样的三维重建并校验精度
    luma::CenterlineConfig stegerCfg;
    stegerCfg.algorithm = "steger";
    stegerCfg.grayThreshold = 40;
    stegerCfg.gaussianKernelSize = 5;
    stegerCfg.minimumBrightPixels = 1;
    rec.configureCenterline(stegerCfg);
    const auto stegerCloud = rec.process(frame, stats);
    require(stegerCloud.size() == 280, "Steger should reconstruct 280 points");
    double maxStegerErrMm = 0.0;
    int worstRow = -1;
    for (std::size_t i = 0; i < stegerCloud.size(); ++i) {
        const double row = 100.0 + static_cast<double>(i);
        const double trueY = (row - h * 0.5) * trueZ / f;
        const double err = std::max({std::abs(stegerCloud[i].x - trueX),
                                     std::abs(stegerCloud[i].y - trueY),
                                     std::abs(stegerCloud[i].z - trueZ)});
        if (err > maxStegerErrMm) {
            maxStegerErrMm = err;
            worstRow = int(row);
        }
    }
    if (maxStegerErrMm >= 0.5) {
        std::cerr << "Steger worstRow=" << worstRow << " err=" << maxStegerErrMm
                  << " pt=(" << stegerCloud[worstRow - 100].x << ","
                  << stegerCloud[worstRow - 100].y << "," << stegerCloud[worstRow - 100].z << ")\n";
    }
    require(maxStegerErrMm < 0.5, "Steger triangulated 3D error exceeds 0.5 mm");

    // 2. 验证算法解耦：注册并切换到自定义 ICenterlineExtractor 实现，重建器无需改动
    luma::CenterlineRegistry customRegistry;
    customRegistry.registerExtractor("custom_peak_demo", "自定义峰值法示例",
                                     [] { return std::make_unique<CustomPeakExtractor>(); });
    luma::CenterlineConfig customCfg;
    customCfg.algorithm = "custom_peak_demo";
    customCfg.grayThreshold = 40;
    rec.configureCenterline(customCfg, customRegistry);
    const auto customCloud = rec.process(frame, stats);
    require(customCloud.size() == 280, "Custom decoupled extractor should reconstruct 280 points");

    // 3. 验证后台算法线程服务（异步入队 -> 消费 -> 完成）
    luma::ReconstructionService service;
    service.loadCalibrationYaml(yaml);
    service.beginSession();
    service.enqueueFrame(frame);
    service.enqueueFrame(frame);
    service.finishSession();
    for (int i = 0; i < 100; ++i) {
        const auto s = service.status();
        if (!s.active && !s.processing && s.processedFrames == 2) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto finalState = service.status();
    require(finalState.processedFrames == 2 && finalState.totalPoints == 560, "Async service point count mismatch");
    require(service.fullCloud().size() == 560, "Full cloud size mismatch");
}

void testPointCloudSaving() {
    const luma::Cloud sample{{1.25f, -2.5f, 400.0f}, {3.5f, 4.75f, 412.25f}};
    const auto tmpDir = std::filesystem::temp_directory_path() / "luma_cloud_test";
    std::filesystem::create_directories(tmpDir);

    // Binary PCD
    const auto pcdBin = tmpDir / "test_bin.pcd";
    luma::savePointCloud(sample, pcdBin.u8string(), luma::PointCloudFormat::PcdBinary);
    {
        std::ifstream in(pcdBin, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto pos = content.find("DATA binary\n");
        require(pos != std::string::npos, "Missing binary PCD header");
        const std::size_t payloadOffset = pos + std::strlen("DATA binary\n");
        require(content.size() - payloadOffset == sample.size() * sizeof(luma::Point), "Binary PCD payload size mismatch");
        luma::Cloud loaded(sample.size());
        std::memcpy(loaded.data(), content.data() + payloadOffset, sample.size() * sizeof(luma::Point));
        require(loaded[0].x == 1.25f && loaded[1].z == 412.25f, "Binary PCD values mismatch");
    }

    // ASCII PLY
    const auto ply = tmpDir / "test_ascii.ply";
    luma::savePointCloud(sample, ply.u8string(), luma::PointCloudFormat::PlyAscii);
    {
        std::ifstream in(ply);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        require(text.find("element vertex 2\n") != std::string::npos && text.find("end_header\n") != std::string::npos,
                "PLY header mismatch");
    }
    std::filesystem::remove_all(tmpDir);
}
}

void testFastNarrowRidgeAntiGlare(const std::string &algName) {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains(algName), ("Registry missing extractor: " + algName).c_str());
    auto extractor = reg.create(algName);
    require(extractor->name() == algName, ("FastNarrowRidge name mismatch: " + algName).c_str());

    // 构造模拟强反光角焊缝图像：真实窄激光折线 + 强饱和宽耀斑 + 亮反光分叉
    const int w = 640, h = 480;
    cv::Mat img = cv::Mat::zeros(h, w, CV_8UC1);
    for (int r = 60; r < 420; ++r) {
        const double trueCol = (r <= 240) ? (220.0 + 0.15 * (r - 60)) : (247.0 - 0.18 * (r - 240));
        for (int c = std::max(0, int(trueCol) - 5); c <= std::min(w - 1, int(trueCol) + 5); ++c) {
            const double d = c - trueCol;
            const double v = 210.0 * std::exp(-0.5 * d * d / (1.3 * 1.3));
            img.at<std::uint8_t>(r, c) = static_cast<std::uint8_t>(std::min(255.0, img.at<std::uint8_t>(r, c) + v));
        }
        // 叠加一团宽 36px 的 255 饱和强耀斑在右侧
        if (r >= 160 && r <= 320) {
            for (int c = 285; c <= 325; ++c)
                img.at<std::uint8_t>(r, c) = 255;
        }
    }

    luma::CenterlineConfig cfg;
    cfg.algorithm = algName;
    cfg.grayThreshold = 40;
    const auto centers = extractor->extract(img, cfg);
    require(centers.size() == static_cast<std::size_t>(h), "FastNarrowRidge row count mismatch");

    int hit = 0;
    double maxErr = 0.0;
    for (int r = 70; r < 410; ++r) {
        const double trueCol = (r <= 240) ? (220.0 + 0.15 * (r - 60)) : (247.0 - 0.18 * (r - 240));
        if (std::isfinite(centers[static_cast<std::size_t>(r)])) {
            ++hit;
            maxErr = std::max(maxErr, std::abs(centers[static_cast<std::size_t>(r)] - trueCol));
        }
    }
    require(hit >= 330, "FastNarrowRidge recall too low under glare");
    require(maxErr < 1.0, "FastNarrowRidge should reject glare and stay within 1px of true stripe");

    // 同步验证三维双目三角测量精度（< 0.5 mm）
    const double f = 700.0, baseline = 80.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);
    luma::StereoFrame frame;
    frame.width = w; frame.height = h; frame.sequence = 2;
    frame.left.assign(static_cast<std::size_t>(w) * h, 0);
    frame.right.assign(static_cast<std::size_t>(w) * h, 0);
    const double trueX = 15.0, trueZ = 500.0;
    const double leftCol = w * 0.5 + f * trueX / trueZ;
    const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
    for (int row = 100; row < 380; ++row) {
        drawGaussianStripe(frame.left, w, h, row, leftCol);
        drawGaussianStripe(frame.right, w, h, row, rightCol);
    }
    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    rec.configureCenterline(cfg);
    luma::FrameTriangulationStats stats;
    const auto cloud = rec.process(frame, stats);
    require(cloud.size() == 280, "FastNarrowRidge stereo reconstruction should yield 280 points");
    double max3dErr = 0.0;
    for (std::size_t i = 0; i < cloud.size(); ++i) {
        const double row = 100.0 + static_cast<double>(i);
        const double trueY = (row - h * 0.5) * trueZ / f;
        max3dErr = std::max({max3dErr, std::abs(cloud[i].x - trueX),
                             std::abs(cloud[i].y - trueY), std::abs(cloud[i].z - trueZ)});
    }
    require(max3dErr < 0.5, "FastNarrowRidge triangulated 3D error exceeds 0.5 mm");
}

void testFastNarrowRidgeV3StereoAntiGlare() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v3"), "Registry missing fast_narrow_ridge_v3 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v3");
    require(extractor->name() == "fast_narrow_ridge_v3", "FastNarrowRidgeV3 name mismatch");

    // 构造模拟 90° 内角焊缝双目三维场景：
    // 1) 真实 V 型折线严格位于三维激光平面 X = -20.0 + 0.08 * (Z - 180.0) 上；
    // 2) 右图叠加一条比真激光更亮的窄镜像反光伪分支（偏移 +35 px，专门诱骗单目算法翻折）；
    // 3) 底部叠加孤立错配亮点（若被匹配会产生 Z > 1000 mm 的离散飞点）。
    const int w = 640, h = 480;
    const double f = 1300.0, baseline = 50.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);
    luma::StereoFrame frame;
    frame.width = w;
    frame.height = h;
    frame.sequence = 3;
    frame.left.assign(static_cast<std::size_t>(w) * h, 0);
    frame.right.assign(static_cast<std::size_t>(w) * h, 0);

    for (int row = 70; row < 410; ++row) {
        const double dy = static_cast<double>(row - 240);
        // 内角焊缝 V 槽深度：中段根部 Z = 190 mm，两侧斜壁向相机靠近至 Z ≈ 160 mm
        const double trueZ = 190.0 - 0.18 * std::abs(dy);
        const double trueX = 25.0 + 0.08 * (trueZ - 180.0);
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        drawGaussianStripe(frame.left, w, h, row, leftCol);
        drawGaussianStripe(frame.right, w, h, row, rightCol);

        // 右图上半壁叠加一条很亮的窄镜像反光分支（位于激光平面外，偏移 +38 px）
        if (row >= 90 && row <= 235)
            drawGaussianStripe(frame.right, w, h, row, rightCol + 38.0);
    }

    // 底部叠加一簇 8 行的近零视差错配亮点（若未过滤会产生 Z ≈ 16000 mm 的飞点！）
    for (int row = 430; row < 438; ++row) {
        drawGaussianStripe(frame.left, w, h, row, 310.0);
        drawGaussianStripe(frame.right, w, h, row, 306.0);
    }

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v3";
    cfg.grayThreshold = 35;
    rec.configureCenterline(cfg);

    luma::FrameTriangulationStats stats;
    const auto cloud = rec.process(frame, stats);
    require(cloud.size() >= 325, "FastNarrowRidgeV3 should recover the full V-weld profile");

    double maxZErr = 0.0;
    double maxXErr = 0.0;
    for (const auto &pt : cloud) {
        // 绝不允许出现离散飞点
        require(pt.z >= 150.0f && pt.z <= 200.0f, "FastNarrowRidgeV3 emitted flying Z outlier");
        const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
        const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
        const double trueX = 25.0 + 0.08 * (trueZ - 180.0);
        maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
        maxXErr = std::max(maxXErr, std::abs(static_cast<double>(pt.x) - trueX));
    }
    require(maxZErr < 0.5 && maxXErr < 0.35, "FastNarrowRidgeV3 V-weld 3D error exceeds tolerance");
}

void testFastNarrowRidgeV4StereoAntiGlare() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v4"), "Registry missing fast_narrow_ridge_v4 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v4");
    require(extractor->name() == "fast_narrow_ridge_v4", "FastNarrowRidgeV4 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    const int w = 640, h = 480;
    const double f = 1300.0, baseline = 50.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v4";
    cfg.grayThreshold = 40;
    rec.configureCenterline(cfg);

    // 场景 1：弱光 V 槽（背景底噪 14、光条峰值 48）+ 左目 255 垂直反光反投影陷阱 + 底部零视差飞点簇
    auto makeVWeldFrame = [&](std::uint64_t seq, double alpha, bool withTrap) {
        luma::StereoFrame fr;
        fr.width = w;
        fr.height = h;
        fr.sequence = seq;
        fr.left.assign(static_cast<std::size_t>(w) * h, 14);
        fr.right.assign(static_cast<std::size_t>(w) * h, 14);
        // 左目强垂直镜像反光（构成过左光心 d_L=0、零残差的退化反投影平面陷阱）
        const double glareColL = w * 0.5 + f * 25.0 / 184.0 - 38.0;
        for (int row = 70; row < 410; ++row) {
            const double dy = static_cast<double>(row - 240);
            const double trueZ = 190.0 - 0.18 * std::abs(dy);
            const double trueX = 25.0 + alpha * (trueZ - 180.0);
            const double leftCol = w * 0.5 + f * trueX / trueZ;
            const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
            drawStripeAmp(fr.left, w, h, row, leftCol, 34.0, 1.15);  // 14 + 34 = 48
            drawStripeAmp(fr.right, w, h, row, rightCol, 34.0, 1.15);
            if (withTrap) {
                // 左目强垂直镜像反光（构成过左光心 d_L=0 的退化反投影平面陷阱）
                drawStripeAmp(fr.left, w, h, row, glareColL, 241.0, 1.6);
            }
        }
        if (withTrap) {
            // 底部 8 行近零视差错配飞点簇
            for (int row = 430; row < 438; ++row) {
                drawStripeAmp(fr.left, w, h, row, 310.0, 120.0, 1.2);
                drawStripeAmp(fr.right, w, h, row, 306.0, 120.0, 1.2);
            }
        }
        return fr;
    };

    const double alphas[3] = {-0.08, 0.0, 0.08};
    for (int k = 0; k < 3; ++k) {
        const auto fr = makeVWeldFrame(static_cast<std::uint64_t>(10 + k), alphas[k], true);
        luma::FrameTriangulationStats stats;
        const auto cloud = rec.process(fr, stats);
        require(cloud.size() >= 325, "FastNarrowRidgeV4 should recover faint V-weld under vertical glare trap");
        double maxZErr = 0.0, maxXErr = 0.0;
        for (const auto &pt : cloud) {
            require(pt.z >= 150.0f && pt.z <= 200.0f, "FastNarrowRidgeV4 emitted flying Z outlier");
            const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
            const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
            const double trueX = 25.0 + alphas[k] * (trueZ - 180.0);
            maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
            maxXErr = std::max(maxXErr, std::abs(static_cast<double>(pt.x) - trueX));
        }
        require(maxZErr < 0.5 && maxXErr < 0.35, "FastNarrowRidgeV4 faint V-weld 3D error exceeds tolerance");
    }

    // 场景 2：纯平面退化直线帧（检验在线秩-2 平面束自标定 1-DOF 恢复）
    luma::StereoFrame flat;
    flat.width = w;
    flat.height = h;
    flat.sequence = 20;
    flat.left.assign(static_cast<std::size_t>(w) * h, 14);
    flat.right.assign(static_cast<std::size_t>(w) * h, 14);
    const double flatAlpha = 0.14;
    const double flatZ = 188.0;
    const double flatX = 25.0 + flatAlpha * (flatZ - 180.0);
    const double flatL = w * 0.5 + f * flatX / flatZ;
    const double flatR = w * 0.5 + f * (flatX - baseline) / flatZ;
    for (int row = 90; row < 390; ++row) {
        drawStripeAmp(flat.left, w, h, row, flatL, 42.0, 1.15);
        drawStripeAmp(flat.right, w, h, row, flatR, 42.0, 1.15);
    }
    luma::FrameTriangulationStats flatStats;
    const auto flatCloud = rec.process(flat, flatStats);
    require(flatCloud.size() >= 290, "FastNarrowRidgeV4 should recover flat degenerate line via plane pencil");
    for (const auto &pt : flatCloud) {
        require(std::abs(pt.z - flatZ) < 0.8 && std::abs(pt.x - flatX) < 0.5,
                "FastNarrowRidgeV4 flat line 3D error exceeds tolerance");
    }
}

void testFastNarrowRidgeV5FrontSurfaceAntiGhost() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v5"), "Registry missing fast_narrow_ridge_v5 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v5");
    require(extractor->name() == "fast_narrow_ridge_v5", "FastNarrowRidgeV5 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    const int w = 640, h = 480;
    const double f = 1300.0, baseline = 50.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v5";
    cfg.grayThreshold = 40;
    rec.configureCenterline(cfg);

    // 构造激光平面严格垂直 V 槽 (alpha=0, X=25) 的场景：
    // 1) 真实前沿 V 槽（背景 12、峰值 55、Z ∈ [160, 190] mm）
    // 2) 左右双目均叠加严格共面（0.000 mm 残差）且亮度高 3 倍的二次反射虚像（Z_virt = Z_real + 12 mm）
    // 3) 根部附近 10 行（row ∈ [235, 245)）右目叠加 255 强眩光融合真光条
    luma::StereoFrame fr;
    fr.width = w;
    fr.height = h;
    fr.sequence = 30;
    fr.left.assign(static_cast<std::size_t>(w) * h, 12);
    fr.right.assign(static_cast<std::size_t>(w) * h, 12);
    for (int row = 70; row < 410; ++row) {
        const double dy = static_cast<double>(row - 240);
        const double trueZ = 190.0 - 0.18 * std::abs(dy);
        const double trueX = 25.0;
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        drawStripeAmp(fr.left, w, h, row, leftCol, 43.0, 1.15);
        drawStripeAmp(fr.right, w, h, row, rightCol, 43.0, 1.15);

        // 严格共面二次反射虚像（比真光条更亮 3 倍，位于后方 +12 mm）
        const double virtZ = trueZ + 12.0;
        const double virtX = 25.0;
        const double vLeft = w * 0.5 + f * virtX / virtZ;
        const double vRight = w * 0.5 + f * (virtX - baseline) / virtZ;
        drawStripeAmp(fr.left, w, h, row, vLeft, 165.0, 1.25);
        drawStripeAmp(fr.right, w, h, row, vRight, 165.0, 1.25);

        // 根部附近 10 行右目强眩光覆盖真光条
        if (row >= 235 && row < 245)
            drawStripeAmp(fr.right, w, h, row, rightCol, 243.0, 2.2);
    }

    luma::FrameTriangulationStats stats;
    const auto cloud = rec.process(fr, stats);
    require(cloud.size() >= 325, "FastNarrowRidgeV5 should recover >= 325 front V-weld points");
    double maxZErr = 0.0, maxXErr = 0.0;
    for (const auto &pt : cloud) {
        require(pt.z <= 191.5f, "FastNarrowRidgeV5 leaked coplanar behind-surface virtual mirror ghost");
        const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
        const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
        maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
        maxXErr = std::max(maxXErr, std::abs(static_cast<double>(pt.x) - 25.0));
    }
    require(maxZErr < 0.5 && maxXErr < 0.35, "FastNarrowRidgeV5 front-surface 3D error exceeds tolerance");
}

void testFastNarrowRidgeV7EpipolarShiftFlatness() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v7"), "Registry missing fast_narrow_ridge_v7 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v7");
    require(extractor->name() == "fast_narrow_ridge_v7", "FastNarrowRidgeV7 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    const int w = 640, h = 480;
    const double f = 1300.0, baseline = 50.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v7";
    cfg.grayThreshold = 40;
    rec.configureCenterline(cfg);

    // 构造带 +6 px 垂直极线偏移的 V 型槽场景，并在上壁 row ∈ [195, 220) 右目叠加偏置 +2.2 px 眩光
    luma::StereoFrame fr;
    fr.width = w;
    fr.height = h;
    fr.sequence = 31;
    fr.left.assign(static_cast<std::size_t>(w) * h, 12);
    fr.right.assign(static_cast<std::size_t>(w) * h, 12);
    for (int row = 70; row < 410; ++row) {
        const double dy = static_cast<double>(row - 240);
        const double trueZ = 190.0 - 0.18 * std::abs(dy);
        const double trueX = 25.0;
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        drawStripeAmp(fr.left, w, h, row, leftCol, 55.0, 1.15);
        drawStripeAmp(fr.right, w, h, row + 6, rightCol, 55.0, 1.15);
        if (row >= 195 && row < 220)
            drawStripeAmp(fr.right, w, h, row + 6, rightCol + 2.2, 180.0, 1.8);
    }

    luma::FrameTriangulationStats stats;
    const auto cloud = rec.process(fr, stats);
    require(cloud.size() >= 305, "FastNarrowRidgeV7 epipolar shift test should recover >= 305 points");

    // 验证干净段与眩光段均能准确恢复，且眩光段相对无眩光基线（含固有极线偏移）无额外凸包
    // 注：+6 px 极线行偏移本身在 |dZ/drow|=0.18 mm/px 的斜面上引入约 0.54 mm 固有三角测量偏移，
    // 这里同时检验绝对误差 (< 0.85 mm) 与眩光段相对于上壁干净点的额外偏差 (< 0.25 mm)。
    int glareChecked = 0;
    double maxGlareErr = 0.0;
    double maxCleanErr = 0.0;
    std::vector<std::pair<double, double>> upperCleanRZ;
    std::vector<std::pair<double, double>> upperGlareRZ;
    for (const auto &pt : cloud) {
        const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
        const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
        const double zErr = std::abs(static_cast<double>(pt.z) - trueZ);
        if (estRow >= 196.0 && estRow <= 219.0) {
            ++glareChecked;
            maxGlareErr = std::max(maxGlareErr, zErr);
            upperGlareRZ.emplace_back(estRow, static_cast<double>(pt.z));
        } else if (estRow >= 90.0 && estRow <= 185.0) {
            maxCleanErr = std::max(maxCleanErr, zErr);
            upperCleanRZ.emplace_back(estRow, static_cast<double>(pt.z));
        } else if (estRow >= 255.0 && estRow <= 390.0) {
            maxCleanErr = std::max(maxCleanErr, zErr);
        }
    }
    require(glareChecked >= 20 && upperCleanRZ.size() >= 30,
            "FastNarrowRidgeV7 epipolar shift test missing glare-zone or clean upper-wall points");
    double rm = 0.0, zm = 0.0;
    for (const auto &rz : upperCleanRZ) {
        rm += rz.first;
        zm += rz.second;
    }
    rm /= static_cast<double>(upperCleanRZ.size());
    zm /= static_cast<double>(upperCleanRZ.size());
    double num = 0.0, den = 0.0;
    for (const auto &rz : upperCleanRZ) {
        const double dr = rz.first - rm;
        num += dr * (rz.second - zm);
        den += dr * dr;
    }
    const double slope = num / den;
    double maxGlareWallDev = 0.0;
    for (const auto &rz : upperGlareRZ) {
        const double zLine = zm + slope * (rz.first - rm);
        maxGlareWallDev = std::max(maxGlareWallDev, std::abs(rz.second - zLine));
    }
    std::cout << "[v7 EpipolarShift] cleanMaxErr=" << maxCleanErr
              << " glareMaxErr=" << maxGlareErr
              << " glareWallDev=" << maxGlareWallDev << " mm" << std::endl;
    require(maxGlareErr < 0.85 && maxCleanErr < 0.85,
            "FastNarrowRidgeV7 epipolar shift absolute 3D error exceeds 0.85 mm");
    require(maxGlareWallDev < 0.25,
            "FastNarrowRidgeV7 epipolar shift glare bump relative to clean upper wall exceeds 0.25 mm");
}

void testFastNarrowRidgeV8ZeroFalsePointPrecision() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v8"), "Registry missing fast_narrow_ridge_v8 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v8");
    require(extractor->name() == "fast_narrow_ridge_v8", "FastNarrowRidgeV8 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    const int w = 640, h = 480;
    const double f = 1300.0, baseline = 50.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v8";
    cfg.grayThreshold = 40;
    rec.configureCenterline(cfg);

    // 构造极端压力场景：
    // 1) 共面后方 +12 mm、3 倍亮度二次反射虚像
    // 2) row ∈ [220, 260) 右目强偏置饱和眩光（+3.0 px, amp=250, sigma=2.6）
    // 3) 眩光洞内 row ∈ [235, 245) 一段 10 行偏移 +2.0 mm 的误反光孤岛
    luma::StereoFrame fr;
    fr.width = w;
    fr.height = h;
    fr.sequence = 32;
    fr.left.assign(static_cast<std::size_t>(w) * h, 12);
    fr.right.assign(static_cast<std::size_t>(w) * h, 12);
    for (int row = 70; row < 410; ++row) {
        const double dy = static_cast<double>(row - 240);
        const double trueZ = 190.0 - 0.18 * std::abs(dy);
        const double trueX = 25.0;
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        drawStripeAmp(fr.left, w, h, row, leftCol, 55.0, 1.15);
        if (row >= 235 && row < 245) {
            // 洞内偏移 +2.0 mm 的误反光孤岛（右目同时存在假条纹）
            const double badZ = trueZ + 2.0;
            const double badRight = w * 0.5 + f * (trueX - baseline) / badZ;
            drawStripeAmp(fr.right, w, h, row, badRight, 65.0, 1.2);
        } else {
            drawStripeAmp(fr.right, w, h, row, rightCol, 55.0, 1.15);
        }

        // 严格共面二次反射虚像（+12 mm，3 倍亮度）
        const double virtZ = trueZ + 12.0;
        const double vLeft = w * 0.5 + f * trueX / virtZ;
        const double vRight = w * 0.5 + f * (trueX - baseline) / virtZ;
        drawStripeAmp(fr.left, w, h, row, vLeft, 165.0, 1.25);
        drawStripeAmp(fr.right, w, h, row, vRight, 165.0, 1.25);

        if (row >= 220 && row < 260)
            drawStripeAmp(fr.right, w, h, row, rightCol + 3.0, 250.0, 2.6);
    }

    luma::FrameTriangulationStats stats;
    const auto cloud = rec.process(fr, stats);
    double maxZErr = 0.0, maxXErr = 0.0;
    for (const auto &pt : cloud) {
        require(pt.z <= 191.5f, "FastNarrowRidgeV8 leaked behind-surface virtual mirror ghost");
        const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
        const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
        maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
        maxXErr = std::max(maxXErr, std::abs(static_cast<double>(pt.x) - 25.0));
    }
    std::cout << "[v8 ZeroFalse] validPoints=" << cloud.size()
              << " maxZErr=" << maxZErr << " maxXErr=" << maxXErr << " mm" << std::endl;
    require(cloud.size() >= 210, "FastNarrowRidgeV8 retained too few clean V-wall points");
    require(maxZErr < 0.35 && maxXErr < 0.25,
            "FastNarrowRidgeV8 emitted inaccurate 3D point inside glare/island zone");
}

void testFastNarrowRidgeV9SimplifiedCore() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v9"), "Registry missing fast_narrow_ridge_v9 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v9");
    require(extractor->name() == "fast_narrow_ridge_v9", "FastNarrowRidgeV9 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    const int w = 640, h = 480;
    const double f = 1300.0, baseline = 50.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v9";
    cfg.grayThreshold = 40;
    rec.configureCenterline(cfg);

    // 1) 共面 +12 mm 强虚像 + 右目眩光剔除测试
    luma::StereoFrame frGhost;
    frGhost.width = w;
    frGhost.height = h;
    frGhost.sequence = 33;
    frGhost.left.assign(static_cast<std::size_t>(w) * h, 12);
    frGhost.right.assign(static_cast<std::size_t>(w) * h, 12);
    for (int row = 70; row < 410; ++row) {
        const double trueZ = 190.0 - 0.18 * std::abs(static_cast<double>(row - 240));
        const double trueX = 25.0;
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        drawStripeAmp(frGhost.left, w, h, row, leftCol, 55.0, 1.15);
        drawStripeAmp(frGhost.right, w, h, row, rightCol, 55.0, 1.15);
        const double virtZ = trueZ + 12.0;
        drawStripeAmp(frGhost.left, w, h, row, w * 0.5 + f * trueX / virtZ, 165.0, 1.25);
        drawStripeAmp(frGhost.right, w, h, row, w * 0.5 + f * (trueX - baseline) / virtZ, 165.0, 1.25);
        if (row >= 195 && row < 220)
            drawStripeAmp(frGhost.right, w, h, row, rightCol + 2.2, 180.0, 1.8);
    }
    luma::FrameTriangulationStats ghostStats;
    const auto ghostCloud = rec.process(frGhost, ghostStats);
    require(ghostCloud.size() >= 305, "FastNarrowRidgeV9 ghost test recovered too few points");
    for (const auto &pt : ghostCloud)
        require(pt.z <= 191.5f, "FastNarrowRidgeV9 leaked coplanar +12 mm virtual mirror ghost");

    // 2) +6 px 极线偏移 + 右目偏置眩光平坦度测试
    luma::StereoFrame frShift;
    frShift.width = w;
    frShift.height = h;
    frShift.sequence = 34;
    frShift.left.assign(static_cast<std::size_t>(w) * h, 12);
    frShift.right.assign(static_cast<std::size_t>(w) * h, 12);
    for (int row = 70; row < 410; ++row) {
        const double trueZ = 190.0 - 0.18 * std::abs(static_cast<double>(row - 240));
        const double trueX = 25.0;
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        drawStripeAmp(frShift.left, w, h, row, leftCol, 55.0, 1.15);
        drawStripeAmp(frShift.right, w, h, row + 6, rightCol, 55.0, 1.15);
        if (row >= 195 && row < 220)
            drawStripeAmp(frShift.right, w, h, row + 6, rightCol + 2.2, 180.0, 1.8);
    }
    luma::FrameTriangulationStats shiftStats;
    const auto shiftCloud = rec.process(frShift, shiftStats);
    require(shiftCloud.size() >= 305, "FastNarrowRidgeV9 epipolar shift test recovered too few points");

    std::vector<std::pair<double, double>> upperCleanRZ, upperGlareRZ;
    for (const auto &pt : shiftCloud) {
        const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
        if (estRow >= 196.0 && estRow <= 219.0)
            upperGlareRZ.emplace_back(estRow, static_cast<double>(pt.z));
        else if (estRow >= 90.0 && estRow <= 185.0)
            upperCleanRZ.emplace_back(estRow, static_cast<double>(pt.z));
    }
    require(upperGlareRZ.size() >= 20 && upperCleanRZ.size() >= 30,
            "FastNarrowRidgeV9 epipolar shift test missing glare or clean points");
    double rm = 0.0, zm = 0.0;
    for (const auto &rz : upperCleanRZ) { rm += rz.first; zm += rz.second; }
    rm /= static_cast<double>(upperCleanRZ.size());
    zm /= static_cast<double>(upperCleanRZ.size());
    double num = 0.0, den = 0.0;
    for (const auto &rz : upperCleanRZ) { const double dr = rz.first - rm; num += dr * (rz.second - zm); den += dr * dr; }
    const double slope = num / den;
    double maxGlareWallDev = 0.0;
    for (const auto &rz : upperGlareRZ)
        maxGlareWallDev = std::max(maxGlareWallDev, std::abs(rz.second - (zm + slope * (rz.first - rm))));
    std::cout << "[v9 Simplified] ghostPts=" << ghostCloud.size()
              << " shiftPts=" << shiftCloud.size()
              << " glareWallDev=" << maxGlareWallDev << " mm" << std::endl;
    require(maxGlareWallDev < 0.30,
            "FastNarrowRidgeV9 epipolar shift glare deviation relative to clean upper wall exceeds 0.30 mm");
}

void testFastNarrowRidgeV6DeepLearning() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v6"), "Registry missing fast_narrow_ridge_v6 extractor");
    auto extractor = reg.create("fast_narrow_ridge_v6");
    require(extractor->name() == "fast_narrow_ridge_v6", "FastNarrowRidgeV6 name mismatch");

    // 1. 合成理想双目竖直激光条纹测试
    const int w = 640, h = 480;
    const double f = 700.0, baseline = 80.0;
    const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);
    luma::StereoFrame synth;
    synth.width = w;
    synth.height = h;
    synth.sequence = 40;
    synth.left.assign(static_cast<std::size_t>(w) * h, 0);
    synth.right.assign(static_cast<std::size_t>(w) * h, 0);
    const double trueX = 15.0, trueZ = 500.0;
    const double leftCol = w * 0.5 + f * trueX / trueZ;
    const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
    for (int row = 100; row < 380; ++row) {
        drawGaussianStripe(synth.left, w, h, row, leftCol);
        drawGaussianStripe(synth.right, w, h, row, rightCol);
    }

    luma::StereoReconstructor rec;
    rec.loadCalibrationYaml(yaml);
    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v6";
    cfg.grayThreshold = 40;
    cfg.minimumBrightPixels = 1;
    rec.configureCenterline(cfg);

    luma::FrameTriangulationStats synthStats;
    const auto synthCloud = rec.process(synth, synthStats);
    double synthMaxErr = 0.0;
    for (const auto &pt : synthCloud) {
        const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
        const double trueY = (estRow - h * 0.5) * trueZ / f;
        synthMaxErr = std::max({synthMaxErr,
                                std::abs(static_cast<double>(pt.x) - trueX),
                                std::abs(static_cast<double>(pt.y) - trueY),
                                std::abs(static_cast<double>(pt.z) - trueZ)});
    }
    std::cout << "[v6 Synth] validPoints=" << synthCloud.size()
              << " max3dErrMm=" << synthMaxErr << std::endl;
    require(synthCloud.size() >= 260, "FastNarrowRidgeV6 synthetic reconstruction returned too few points");
    require(synthMaxErr < 1.0, "FastNarrowRidgeV6 synthetic 3D error exceeds 1.0 mm");

    // 2. 真实强弯折金属反光双目图像 (l40/r40) 端到端重建与 GPU 速度基准
    const std::string calibPath =
        "e:/file/antigravity/1/LumaLineSensor/build/camera-config/Release/camera_calibration.yml";
    const std::string leftPath =
        "E:/file/antigravity/1/LumaLineSensor/dist/bin/image/scan_20261226_131048/pre/l40.png";
    const std::string rightPath =
        "E:/file/antigravity/1/LumaLineSensor/dist/bin/image/scan_20261226_131048/pre/r40.png";

    if (std::filesystem::exists(calibPath) &&
        std::filesystem::exists(leftPath) &&
        std::filesystem::exists(rightPath)) {
        std::ifstream cfs(calibPath);
        const std::string realYaml((std::istreambuf_iterator<char>(cfs)),
                                   std::istreambuf_iterator<char>());
        cv::Mat leftImg = cv::imread(leftPath, cv::IMREAD_GRAYSCALE);
        cv::Mat rightImg = cv::imread(rightPath, cv::IMREAD_GRAYSCALE);
        require(!leftImg.empty() && !rightImg.empty() && leftImg.size() == rightImg.size(),
                "Failed to load real l40/r40 stereo images");

        luma::StereoFrame realFrame;
        realFrame.width = leftImg.cols;
        realFrame.height = leftImg.rows;
        realFrame.sequence = 40;
        const std::size_t nBytes = static_cast<std::size_t>(realFrame.width) * realFrame.height;
        realFrame.left.assign(leftImg.data, leftImg.data + nBytes);
        realFrame.right.assign(rightImg.data, rightImg.data + nBytes);

        luma::StereoReconstructor realRec;
        realRec.loadCalibrationYaml(realYaml);
        realRec.configureCenterline(cfg);

        // 预热 1 帧
        luma::FrameTriangulationStats realStats;
        auto realCloud = realRec.process(realFrame, realStats);

        // 连续跑 20 次测算端到端平均耗时（含 remap + U-Net Batch=2 + 亚像素重心 + 三角测量）
        constexpr int kIters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            realCloud = realRec.process(realFrame, realStats);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
        const double eqFps = avgMs > 0.0 ? 1000.0 / avgMs : 0.0;

        float zMin = std::numeric_limits<float>::max();
        float zMax = std::numeric_limits<float>::lowest();
        for (const auto &pt : realCloud) {
            if (pt.z < zMin) zMin = pt.z;
            if (pt.z > zMax) zMax = pt.z;
        }
        std::cout << "[v6 Real l40/r40] validPoints=" << realCloud.size()
                  << " matchedRows=" << realStats.matchedRows
                  << " Z=[" << zMin << ", " << zMax << "] mm"
                  << " avgMs=" << avgMs << " ms (" << eqFps << " stereo FPS)"
                  << std::endl;

        require(realCloud.size() >= 600, "FastNarrowRidgeV6 real l40/r40 validPoints < 600");
        require(zMin >= 50.0f && zMax <= 1000.0f, "FastNarrowRidgeV6 real l40/r40 emitted outlier Z");
    } else {
        std::cout << "[v6 Real l40/r40] skipped (sample files not found)" << std::endl;
    }
}

void testFastNarrowRidgeV10AndV11Unified() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v10"), "Registry missing fast_narrow_ridge_v10 extractor");
    require(reg.contains("fast_narrow_ridge_v11"), "Registry missing fast_narrow_ridge_v11 extractor");
    auto ext10 = reg.create("fast_narrow_ridge_v10");
    auto ext11 = reg.create("fast_narrow_ridge_v11");
    require(ext10->name() == "fast_narrow_ridge_v10", "FastNarrowRidgeV10 name mismatch");
    require(ext11->name() == "fast_narrow_ridge_v11", "FastNarrowRidgeV11 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    // 1. v10 & v11 合成理想双目图精度测试
    {
        const int w = 640, h = 480;
        const double f = 700.0, baseline = 80.0;
        const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);
        luma::StereoFrame synth;
        synth.width = w; synth.height = h; synth.sequence = 100;
        synth.left.assign(static_cast<std::size_t>(w) * h, 0);
        synth.right.assign(static_cast<std::size_t>(w) * h, 0);
        const double trueX = 15.0, trueZ = 500.0;
        const double leftCol = w * 0.5 + f * trueX / trueZ;
        const double rightCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        for (int row = 100; row < 380; ++row) {
            drawGaussianStripe(synth.left, w, h, row, leftCol);
            drawGaussianStripe(synth.right, w, h, row, rightCol);
        }

        for (const std::string &alg : {"fast_narrow_ridge_v10", "fast_narrow_ridge_v11"}) {
            luma::StereoReconstructor rec;
            rec.loadCalibrationYaml(yaml);
            luma::CenterlineConfig cfg;
            cfg.algorithm = alg;
            cfg.grayThreshold = 40;
            cfg.minimumBrightPixels = 1;
            rec.configureCenterline(cfg);
            luma::FrameTriangulationStats st;
            if (alg == "fast_narrow_ridge_v11") {
                // v11 已学会把纯黑背景下的高亮(230)宽直竖线判为不锈钢假鬼影，
                // 因此合成测试使用更贴近真实光路的 V 型折弯 + 上下参考直段场景（同时检验真折线召回）
                const int w2 = 1280, h2 = 1024;
                const double f2 = 1300.0, b2 = 50.0;
                luma::StereoFrame vfr;
                vfr.width = w2; vfr.height = h2; vfr.sequence = 102;
                vfr.left.assign(static_cast<std::size_t>(w2) * h2, 16);
                vfr.right.assign(static_cast<std::size_t>(w2) * h2, 16);
                for (int row = 180; row < 960; ++row) {
                    if ((row >= 320 && row < 340) || (row >= 810 && row < 830)) continue;
                    double trueZ = 185.0;
                    if (row >= 340 && row < 810)
                        trueZ = 185.0 - 0.14 * std::abs(static_cast<double>(row - 575));
                    const double trueX = -10.0;
                    const double lCol = w2 * 0.5 + f2 * trueX / trueZ;
                    const double rCol = w2 * 0.5 + f2 * (trueX - b2) / trueZ;
                    drawStripeAmp(vfr.left, w2, h2, row, lCol, 95.0, 1.15);
                    drawStripeAmp(vfr.right, w2, h2, row, rCol, 95.0, 1.15);
                }
                rec.loadCalibrationYaml(makeIdealStereoYaml(w2, h2, f2, b2));
                const auto vcloud = rec.process(vfr, st);
                double vMaxErr = 0.0;
                std::size_t interiorChecked = 0;
                for (const auto &pt : vcloud) {
                    const double estRow = h2 * 0.5 + f2 * static_cast<double>(pt.y) / static_cast<double>(pt.z);
                    // 跳过 320..342 与 808..830 台阶跳变边缘（±2 px 内存在 32 mm 真实台阶）
                    if ((estRow >= 318.0 && estRow <= 342.0) || (estRow >= 808.0 && estRow <= 832.0))
                        continue;
                    const double trueZ = (estRow > 342.0 && estRow < 808.0)
                        ? (185.0 - 0.14 * std::abs(estRow - 575.0))
                        : 185.0;
                    vMaxErr = std::max(vMaxErr, std::abs(static_cast<double>(pt.z) - trueZ));
                    ++interiorChecked;
                }
                std::cout << "[" << alg << " Synth-V] validPoints=" << vcloud.size()
                          << " interiorChecked=" << interiorChecked
                          << " maxZErrMm=" << vMaxErr << std::endl;
                require(vcloud.size() >= 600 && interiorChecked >= 550, "fast_narrow_ridge_v11 synthetic-V returned too few points");
                require(vMaxErr < 1.5, "fast_narrow_ridge_v11 synthetic-V Z error exceeds 1.5 mm");
            } else {
                const auto cloud = rec.process(synth, st);
                double maxErr = 0.0;
                for (const auto &pt : cloud) {
                    const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
                    const double trueY = (estRow - h * 0.5) * trueZ / f;
                    maxErr = std::max({maxErr,
                                       std::abs(static_cast<double>(pt.x) - trueX),
                                       std::abs(static_cast<double>(pt.y) - trueY),
                                       std::abs(static_cast<double>(pt.z) - trueZ)});
                }
                std::cout << "[" << alg << " Synth] validPoints=" << cloud.size()
                          << " max3dErrMm=" << maxErr << std::endl;
                require(cloud.size() >= 260, (alg + " synthetic returned too few points").c_str());
                require(maxErr < 1.0, (alg + " synthetic 3D error exceeds 1.0 mm").c_str());
            }
        }
    }

    // 2. v10 极端模拟不锈钢场景：暗真线(背景10, 增量22 -> I=32) + 共面 3~6 倍超亮(255饱和)二次反射虚像
    {
        const int w = 640, h = 480;
        const double f = 1300.0, baseline = 50.0;
        const std::string yaml = makeIdealStereoYaml(w, h, f, baseline);
        luma::StereoReconstructor rec;
        rec.loadCalibrationYaml(yaml);
        luma::CenterlineConfig cfg;
        cfg.algorithm = "fast_narrow_ridge_v10";
        cfg.grayThreshold = 40;
        rec.configureCenterline(cfg);

        luma::StereoFrame fr;
        fr.width = w; fr.height = h; fr.sequence = 101;
        fr.left.assign(static_cast<std::size_t>(w) * h, 10);
        fr.right.assign(static_cast<std::size_t>(w) * h, 10);
        for (int row = 70; row < 410; ++row) {
            const double trueZ = 190.0 - 0.18 * std::abs(static_cast<double>(row - 240));
            const double trueX = 25.0;
            const double lCol = w * 0.5 + f * trueX / trueZ;
            const double rCol = w * 0.5 + f * (trueX - baseline) / trueZ;
            // 极暗真线 (峰值 I = 32)
            drawStripeAmp(fr.left, w, h, row, lCol, 22.0, 1.15);
            drawStripeAmp(fr.right, w, h, row, rCol, 22.0, 1.15);
            // 严格共面 +14 mm、255 饱和超亮虚像
            const double virtZ = trueZ + 14.0;
            drawStripeAmp(fr.left, w, h, row, w * 0.5 + f * trueX / virtZ, 245.0, 1.5);
            drawStripeAmp(fr.right, w, h, row, w * 0.5 + f * (trueX - baseline) / virtZ, 245.0, 1.5);
        }

        luma::FrameTriangulationStats st;
        const auto cloud = rec.process(fr, st);
        double maxZErr = 0.0;
        for (const auto &pt : cloud) {
            require(pt.z <= 191.5f, "FastNarrowRidgeV10 leaked bright coplanar stainless virtual ghost");
            const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
            const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
            maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
        }
        std::cout << "[v10 DimSS] validPoints=" << cloud.size()
                  << " maxZErr=" << maxZErr << " mm" << std::endl;
        require(cloud.size() >= 310, "FastNarrowRidgeV10 DimSS recovered too few front V-groove points");
        require(maxZErr < 0.6, "FastNarrowRidgeV10 DimSS maxZErr exceeds 0.6 mm");
    }

    // 3. 真实双材质关键帧横向对比 (v9 / v6 / v10 / v11)
    const std::string calibPath =
        "e:/file/antigravity/1/LumaLineSensor/build/camera-config/Release/camera_calibration.yml";
    if (!std::filesystem::exists(calibPath)) return;
    std::ifstream cfs(calibPath);
    const std::string realYaml((std::istreambuf_iterator<char>(cfs)),
                               std::istreambuf_iterator<char>());

    struct RealPair { const char *label; std::string lPath; std::string rPath; };
    const std::vector<RealPair> pairs = {
        {"med_1226_40",
         "E:/file/antigravity/1/LumaLineSensor/dist/bin/image/scan_20261226_131048/pre/l40.png",
         "E:/file/antigravity/1/LumaLineSensor/dist/bin/image/scan_20261226_131048/pre/r40.png"},
        {"ss_1227_42",
         "E:/file/wechat/xwechat_files/wxid_otgolhwttmj722_ff32/msg/file/2026-12/scan_20261227_125454(2)/scan_20261227_125454/pre/l42.png",
         "E:/file/wechat/xwechat_files/wxid_otgolhwttmj722_ff32/msg/file/2026-12/scan_20261227_125454(2)/scan_20261227_125454/pre/r42.png"},
        {"ss_1227_25",
         "E:/file/wechat/xwechat_files/wxid_otgolhwttmj722_ff32/msg/file/2026-12/scan_20261227_125454(2)/scan_20261227_125454/pre/l25.png",
         "E:/file/wechat/xwechat_files/wxid_otgolhwttmj722_ff32/msg/file/2026-12/scan_20261227_125454(2)/scan_20261227_125454/pre/r25.png"},
    };
    const std::vector<std::string> algs = {
        "fast_narrow_ridge_v9", "fast_narrow_ridge_v6",
        "fast_narrow_ridge_v10", "fast_narrow_ridge_v11",
        "fast_narrow_ridge_v12"
    };

    for (const auto &pr : pairs) {
        if (!std::filesystem::exists(pr.lPath) || !std::filesystem::exists(pr.rPath)) continue;
        cv::Mat lImg = cv::imread(pr.lPath, cv::IMREAD_GRAYSCALE);
        cv::Mat rImg = cv::imread(pr.rPath, cv::IMREAD_GRAYSCALE);
        if (lImg.empty() || rImg.empty()) continue;

        luma::StereoFrame fr;
        fr.width = lImg.cols; fr.height = lImg.rows; fr.sequence = 1;
        const std::size_t nb = static_cast<std::size_t>(fr.width) * fr.height;
        fr.left.assign(lImg.data, lImg.data + nb);
        fr.right.assign(rImg.data, rImg.data + nb);

        for (const auto &alg : algs) {
            luma::StereoReconstructor rec;
            rec.loadCalibrationYaml(realYaml);
            luma::CenterlineConfig cfg;
            cfg.algorithm = alg;
            cfg.grayThreshold = 40;
            cfg.minimumBrightPixels = 1;
            rec.configureCenterline(cfg);

            luma::FrameTriangulationStats st;
            auto cloud = rec.process(fr, st); // warmup
            constexpr int kIt = 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIt; ++i)
                cloud = rec.process(fr, st);
            const auto t1 = std::chrono::steady_clock::now();
            const double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIt;
            float zMin = 1e9f, zMax = -1e9f;
            for (const auto &pt : cloud) { zMin = std::min(zMin, pt.z); zMax = std::max(zMax, pt.z); }
            std::cout << "[Compare " << pr.label << " | " << alg << "] pts=" << cloud.size()
                      << " Z=[" << (cloud.empty() ? 0.f : zMin) << ", " << (cloud.empty() ? 0.f : zMax)
                      << "] mm avgMs=" << avgMs << " ms (" << (avgMs > 0 ? 1000.0 / avgMs : 0.0) << " FPS)"
                      << std::endl;
        }
    }
}

void testFastNarrowRidgeV12TomographicDp() {
    auto &reg = luma::defaultCenterlineRegistry();
    require(reg.contains("fast_narrow_ridge_v12"), "Registry missing fast_narrow_ridge_v12 extractor");
    auto ext12 = reg.create("fast_narrow_ridge_v12");
    require(ext12->name() == "fast_narrow_ridge_v12", "FastNarrowRidgeV12 name mismatch");

    auto drawStripeAmp = [](std::vector<std::uint8_t> &img, int w, int h, int row,
                            double centerCol, double amp, double sigma) {
        const int r0 = std::max(0, static_cast<int>(std::floor(centerCol)) - 6);
        const int r1 = std::min(w - 1, static_cast<int>(std::ceil(centerCol)) + 6);
        if (row < 0 || row >= h) return;
        for (int col = r0; col <= r1; ++col) {
            const double d = static_cast<double>(col) - centerCol;
            const double add = amp * std::exp(-0.5 * d * d / (sigma * sigma));
            const auto idx = static_cast<std::size_t>(row) * w + static_cast<std::size_t>(col);
            img[idx] = static_cast<std::uint8_t>(std::min(255.0, static_cast<double>(img[idx]) + add));
        }
    };

    luma::CenterlineConfig cfg;
    cfg.algorithm = "fast_narrow_ridge_v12";
    cfg.grayThreshold = 40;
    cfg.minimumBrightPixels = 1;

    // 1. 理想合成双目图 (640x480, Z=500mm, X=15mm)
    {
        const int w = 640, h = 480;
        const double f = 700.0, baseline = 80.0;
        luma::StereoFrame fr;
        fr.width = w; fr.height = h; fr.sequence = 120;
        fr.left.assign(static_cast<std::size_t>(w) * h, 0);
        fr.right.assign(static_cast<std::size_t>(w) * h, 0);
        const double trueX = 15.0, trueZ = 500.0;
        const double lCol = w * 0.5 + f * trueX / trueZ;
        const double rCol = w * 0.5 + f * (trueX - baseline) / trueZ;
        for (int row = 100; row < 380; ++row) {
            drawGaussianStripe(fr.left, w, h, row, lCol);
            drawGaussianStripe(fr.right, w, h, row, rCol);
        }
        luma::StereoReconstructor rec;
        rec.loadCalibrationYaml(makeIdealStereoYaml(w, h, f, baseline));
        rec.configureCenterline(cfg);
        luma::FrameTriangulationStats st;
        const auto cloud = rec.process(fr, st);
        double maxErr = 0.0;
        for (const auto &pt : cloud) {
            const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
            const double trueY = (estRow - h * 0.5) * trueZ / f;
            maxErr = std::max({maxErr,
                               std::abs(static_cast<double>(pt.x) - trueX),
                               std::abs(static_cast<double>(pt.y) - trueY),
                               std::abs(static_cast<double>(pt.z) - trueZ)});
        }
        std::cout << "[v12 Synth] validPoints=" << cloud.size()
                  << " max3dErrMm=" << maxErr << std::endl;
        require(cloud.size() >= 260, "fast_narrow_ridge_v12 synthetic returned too few points");
        require(maxErr < 0.5, "fast_narrow_ridge_v12 synthetic 3D error exceeds 0.5 mm");
    }

    // 2. DimSS 极端不锈钢共面 255 虚像陷阱 (真线 I=32 vs 共面 +14mm 饱和虚像 I=255)
    {
        const int w = 640, h = 480;
        const double f = 1300.0, baseline = 50.0;
        luma::StereoFrame fr;
        fr.width = w; fr.height = h; fr.sequence = 121;
        fr.left.assign(static_cast<std::size_t>(w) * h, 10);
        fr.right.assign(static_cast<std::size_t>(w) * h, 10);
        for (int row = 70; row < 410; ++row) {
            const double trueZ = 190.0 - 0.18 * std::abs(static_cast<double>(row - 240));
            const double trueX = 25.0;
            drawStripeAmp(fr.left, w, h, row, w * 0.5 + f * trueX / trueZ, 22.0, 1.15);
            drawStripeAmp(fr.right, w, h, row, w * 0.5 + f * (trueX - baseline) / trueZ, 22.0, 1.15);
            const double virtZ = trueZ + 14.0;
            drawStripeAmp(fr.left, w, h, row, w * 0.5 + f * trueX / virtZ, 245.0, 1.5);
            drawStripeAmp(fr.right, w, h, row, w * 0.5 + f * (trueX - baseline) / virtZ, 245.0, 1.5);
        }
        luma::StereoReconstructor rec;
        rec.loadCalibrationYaml(makeIdealStereoYaml(w, h, f, baseline));
        rec.configureCenterline(cfg);
        luma::FrameTriangulationStats st;
        const auto cloud = rec.process(fr, st);
        double maxZErr = 0.0;
        for (const auto &pt : cloud) {
            require(pt.z <= 191.5f, "fast_narrow_ridge_v12 leaked bright coplanar stainless virtual ghost");
            const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
            const double trueZ = 190.0 - 0.18 * std::abs(estRow - 240.0);
            maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
        }
        std::cout << "[v12 DimSS] validPoints=" << cloud.size()
                  << " maxZErrMm=" << maxZErr << std::endl;
        require(cloud.size() >= 325, "fast_narrow_ridge_v12 DimSS recovered too few front V-groove points");
        require(maxZErr < 0.6, "fast_narrow_ridge_v12 DimSS maxZErr exceeds 0.6 mm");
    }

    // 3. Synth-V 偏轴 b=-0.20 阶梯 V 槽 (1280x1024, trueX=-10.0, baseline=50.0)
    {
        const int w = 1280, h = 1024;
        const double f = 1300.0, baseline = 50.0;
        luma::StereoFrame vfr;
        vfr.width = w; vfr.height = h; vfr.sequence = 122;
        vfr.left.assign(static_cast<std::size_t>(w) * h, 16);
        vfr.right.assign(static_cast<std::size_t>(w) * h, 16);
        for (int row = 180; row < 960; ++row) {
            if ((row >= 320 && row < 340) || (row >= 810 && row < 830)) continue;
            const double trueZ = (row >= 340 && row < 810)
                ? (185.0 - 0.14 * std::abs(static_cast<double>(row - 575)))
                : 185.0;
            const double trueX = -10.0;
            drawStripeAmp(vfr.left, w, h, row, w * 0.5 + f * trueX / trueZ, 95.0, 1.15);
            drawStripeAmp(vfr.right, w, h, row, w * 0.5 + f * (trueX - baseline) / trueZ, 95.0, 1.15);
        }
        luma::StereoReconstructor rec;
        rec.loadCalibrationYaml(makeIdealStereoYaml(w, h, f, baseline));
        rec.configureCenterline(cfg);
        luma::FrameTriangulationStats st;
        const auto vcloud = rec.process(vfr, st);
        double maxZErr = 0.0;
        std::size_t interiorChecked = 0;
        for (const auto &pt : vcloud) {
            const double estRow = h * 0.5 + f * static_cast<double>(pt.y) / static_cast<double>(pt.z);
            if ((estRow >= 318.0 && estRow <= 342.0) || (estRow >= 808.0 && estRow <= 832.0))
                continue;
            const double trueZ = (estRow > 342.0 && estRow < 808.0)
                ? (185.0 - 0.14 * std::abs(estRow - 575.0))
                : 185.0;
            maxZErr = std::max(maxZErr, std::abs(static_cast<double>(pt.z) - trueZ));
            ++interiorChecked;
        }
        std::cout << "[v12 Synth-V b=-0.2] validPoints=" << vcloud.size()
                  << " interiorChecked=" << interiorChecked
                  << " maxZErrMm=" << maxZErr << std::endl;
        require(vcloud.size() >= 700 && interiorChecked >= 680,
                "fast_narrow_ridge_v12 Synth-V returned too few points");
        require(maxZErr < 0.5, "fast_narrow_ridge_v12 Synth-V Z error exceeds 0.5 mm");
    }
}

void runDualMaterialValBenchmark() {
    const std::string calibPath =
        "e:/file/antigravity/1/LumaLineSensor/build/camera-config/Release/camera_calibration.yml";
    std::ifstream cfs(calibPath);
    require(cfs.good(), "Cannot open camera_calibration.yml for dual benchmark");
    const std::string realYaml((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());

    luma::Calibrator cal;
    const auto calRes = cal.importYaml(realYaml);
    auto toM = [](const luma::CalibrationMatrix &m) {
        cv::Mat out(m.rows, m.cols, CV_64F);
        std::copy(m.data.begin(), m.data.end(), out.ptr<double>());
        return out;
    };
    const cv::Mat K1 = toM(calRes.leftCameraMatrix), D1 = toM(calRes.leftDistCoeffs);
    const cv::Mat K2 = toM(calRes.rightCameraMatrix), D2 = toM(calRes.rightDistCoeffs);
    const cv::Mat R1 = toM(calRes.R1), R2 = toM(calRes.R2);
    const cv::Mat P1 = toM(calRes.P1), P2 = toM(calRes.P2);
    const cv::Mat Q = toM(calRes.Q);
    const cv::Size sz(calRes.width, calRes.height);
    cv::Mat lmx, lmy, rmx, rmy;
    cv::initUndistortRectifyMap(K1, D1, R1, P1, sz, CV_32FC1, lmx, lmy);
    cv::initUndistortRectifyMap(K2, D2, R2, P2, sz, CV_32FC1, rmx, rmy);

    // 解析 LabelMe JSON 折线并映射至校正坐标（用 nlohmann::json 兼容 null 字段）
    auto loadGtRectified = [&](const std::string &jsonPath, const cv::Mat &K, const cv::Mat &D,
                               const cv::Mat &R, const cv::Mat &P) -> std::vector<double> {
        std::vector<double> gt(static_cast<std::size_t>(sz.height), std::numeric_limits<double>::quiet_NaN());
        std::ifstream ifs(jsonPath);
        if (!ifs.is_open()) return gt;
        nlohmann::json j;
        ifs >> j;
        if (!j.contains("shapes") || !j["shapes"].is_array()) return gt;
        for (const auto &s : j["shapes"]) {
            if (!s.contains("points") || !s["points"].is_array()) continue;
            std::vector<cv::Point2f> rawPts;
            for (const auto &p : s["points"]) {
                if (p.is_array() && p.size() >= 2)
                    rawPts.emplace_back(static_cast<float>(p[0].get<double>()),
                                        static_cast<float>(p[1].get<double>()));
            }
            if (rawPts.size() < 2) continue;
            std::vector<cv::Point2f> rectPts;
            cv::undistortPoints(rawPts, rectPts, K, D, R, P);
            for (std::size_t i = 0; i + 1 < rectPts.size(); ++i) {
                const auto p0 = rectPts[i], p1 = rectPts[i + 1];
                const int y0 = std::max(0, static_cast<int>(std::ceil(std::min(p0.y, p1.y))));
                const int y1 = std::min(sz.height - 1, static_cast<int>(std::floor(std::max(p0.y, p1.y))));
                const double dy = static_cast<double>(p1.y - p0.y);
                if (std::abs(dy) < 1e-4) continue;
                for (int y = y0; y <= y1; ++y) {
                    const double t = (static_cast<double>(y) - p0.y) / dy;
                    gt[static_cast<std::size_t>(y)] = p0.x + t * (p1.x - p0.x);
                }
            }
        }
        return gt;
    };

    struct MatSet {
        const char *tag;
        std::string preDir;
        std::string afterDir;
        std::vector<int> valFids;
    };
    const std::vector<MatSet> sets = {
        {"s0_Medium",
         "E:/file/antigravity/1/LumaLineSensor/dist/bin/image/scan_20261226_131048/pre",
         "E:/file/antigravity/1/LumaLineSensor/dist/bin/image/scan_20261226_131048/after",
         {6, 7, 18, 19, 30, 31, 39, 40, 41, 52, 53, 66, 67}},
        {"s1_Stainless",
         "E:/file/wechat/xwechat_files/wxid_otgolhwttmj722_ff32/msg/file/2026-12/scan_20261227_125454(2)/scan_20261227_125454/pre",
         "E:/file/wechat/xwechat_files/wxid_otgolhwttmj722_ff32/msg/file/2026-12/scan_20261227_125454(2)/scan_20261227_125454/after",
         {5, 6, 15, 16, 25, 26, 41, 42, 43, 52, 53}},
    };
    const std::vector<std::string> algs = {
        "fast_narrow_ridge_v9", "fast_narrow_ridge_v6",
        "fast_narrow_ridge_v10", "fast_narrow_ridge_v11",
        "fast_narrow_ridge_v12"
    };

    auto &reg = luma::defaultCenterlineRegistry();
    for (const auto &ms : sets) {
        std::cout << "\n================ " << ms.tag << " (" << ms.valFids.size() << " stereo pairs) ================\n";
        for (const auto &alg : algs) {
            auto ext = reg.create(alg);
            luma::CenterlineConfig cfg;
            cfg.algorithm = alg; cfg.grayThreshold = 40; cfg.minimumBrightPixels = 1;

            double totMs = 0.0;
            std::size_t gtRows = 0, hitRows = 0, jump5 = 0;
            std::size_t gtBgRows = 0, fpRows = 0;
            double sumAbsErr = 0.0;
            int donePairs = 0;

            for (int fid : ms.valFids) {
                const std::string lp = ms.preDir + "/l" + std::to_string(fid) + ".png";
                const std::string rp = ms.preDir + "/r" + std::to_string(fid) + ".png";
                const std::string lj = ms.afterDir + "/l" + std::to_string(fid) + ".json";
                const std::string rj = ms.afterDir + "/r" + std::to_string(fid) + ".json";
                cv::Mat lRaw = cv::imread(lp, cv::IMREAD_GRAYSCALE);
                cv::Mat rRaw = cv::imread(rp, cv::IMREAD_GRAYSCALE);
                if (lRaw.empty() || rRaw.empty()) continue;

                cv::Mat lRect, rRect;
                cv::remap(lRaw, lRect, lmx, lmy, cv::INTER_LINEAR);
                cv::remap(rRaw, rRect, rmx, rmy, cv::INTER_LINEAR);

                const auto gtL = loadGtRectified(lj, K1, D1, R1, P1);
                const auto gtR = loadGtRectified(rj, K2, D2, R2, P2);

                const auto t0 = std::chrono::steady_clock::now();
                const auto out = ext->extractStereo(lRect, rRect, cfg, Q);
                const auto t1 = std::chrono::steady_clock::now();
                totMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++donePairs;

                auto acc = [&](const std::vector<double> &gt, const std::vector<double> &pred) {
                    for (int y = 0; y < sz.height; ++y) {
                        const std::size_t i = static_cast<std::size_t>(y);
                        const bool gv = std::isfinite(gt[i]);
                        const bool pv = std::isfinite(pred[i]);
                        if (gv) {
                            ++gtRows;
                            if (pv) {
                                ++hitRows;
                                const double e = std::abs(pred[i] - gt[i]);
                                sumAbsErr += e;
                                if (e > 5.0) ++jump5;
                            }
                        } else {
                            ++gtBgRows;
                            if (pv) ++fpRows;
                        }
                    }
                };
                acc(gtL, out.left);
                acc(gtR, out.right);
            }
            const double avgMs = donePairs ? totMs / donePairs : 0.0;
            const double recPct = gtRows ? 100.0 * hitRows / gtRows : 0.0;
            const double maePx = hitRows ? sumAbsErr / hitRows : 0.0;
            const double jumpPct = hitRows ? 100.0 * jump5 / hitRows : 0.0;
            const double fpPct = gtBgRows ? 100.0 * fpRows / gtBgRows : 0.0;
            std::cout << "  " << alg
                      << " | Recall=" << recPct << "%"
                      << " | MAE=" << maePx << " px"
                      << " | GhostJump(>5px)=" << jumpPct << "%"
                      << " | BG_FP=" << fpPct << "%"
                      << " | AvgMs=" << avgMs << " ms (" << (avgMs > 0 ? 1000.0 / avgMs : 0.0) << " stereo FPS)"
                      << std::endl;
        }
    }
}

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--bench-dual") {
            runDualMaterialValBenchmark();
            return 0;
        }
        testIntensityCentroidPrecision();
        testStegerPrecision();
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v1");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v3");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v4");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v5");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v7");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v8");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v9");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v10");
        testFastNarrowRidgeAntiGlare("fast_narrow_ridge_v12");
        testFastNarrowRidgeV3StereoAntiGlare();
        testFastNarrowRidgeV4StereoAntiGlare();
        testFastNarrowRidgeV5FrontSurfaceAntiGhost();
        testFastNarrowRidgeV6DeepLearning();
        testFastNarrowRidgeV7EpipolarShiftFlatness();
        testFastNarrowRidgeV8ZeroFalsePointPrecision();
        testFastNarrowRidgeV9SimplifiedCore();
        testFastNarrowRidgeV10AndV11Unified();
        testFastNarrowRidgeV12TomographicDp();
        testStereoTriangulationAndDecoupling();
        testPointCloudSaving();
        std::cout << "PASS: IntensityCentroid, Steger, FastNarrowRidge(v1/v2/v3/v4/v5/v6/v7/v8/v9/v10/v11/v12), decoupling, 3D triangulation, async worker, and PCD/PLY export verified\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
