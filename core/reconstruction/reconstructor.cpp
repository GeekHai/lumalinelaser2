#include "reconstructor.hpp"
#include "../calibration/calibrator.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <future>
#include <stdexcept>
#include <utility>

namespace luma {
namespace {

cv::Mat toMat64(const CalibrationMatrix &m, int expectedRows, int expectedCols, const char *name) {
    if (m.rows != expectedRows || m.cols != expectedCols ||
        m.data.size() != static_cast<std::size_t>(expectedRows) * expectedCols)
        throw std::invalid_argument(std::string("双目标定矩阵尺寸无效: ") + name);
    cv::Mat out(m.rows, m.cols, CV_64F);
    std::copy(m.data.begin(), m.data.end(), out.ptr<double>());
    if (!cv::checkRange(out))
        throw std::invalid_argument(std::string("双目标定矩阵含非法数值: ") + name);
    return out;
}

cv::Mat toDist64(const CalibrationMatrix &m, const char *name) {
    if (m.rows <= 0 || m.cols <= 0 || (m.rows != 1 && m.cols != 1) ||
        m.data.size() != static_cast<std::size_t>(m.rows) * m.cols)
        throw std::invalid_argument(std::string("双目畸变系数无效: ") + name);
    cv::Mat out(m.rows, m.cols, CV_64F);
    std::copy(m.data.begin(), m.data.end(), out.ptr<double>());
    if (!cv::checkRange(out))
        throw std::invalid_argument(std::string("双目畸变系数含非法数值: ") + name);
    return out;
}

cv::Vec4d reprojectWithQ(const cv::Mat &q, double col, double row, double disparity) {
    const cv::Vec4d imgPt(col, row, disparity, 1.0);
    cv::Vec4d world(0.0, 0.0, 0.0, 0.0);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            world[r] += q.at<double>(r, c) * imgPt[c];
    return world;
}

}

StereoReconstructor::StereoReconstructor(std::unique_ptr<ICenterlineExtractor> extractor)
    : extractor_(std::move(extractor)) {
    if (!extractor_)
        throw std::invalid_argument("中心线提取器不能为空。");
    config_.algorithm = extractor_->name();
}

void StereoReconstructor::setExtractor(std::unique_ptr<ICenterlineExtractor> extractor) {
    if (!extractor)
        throw std::invalid_argument("中心线提取器不能为空。");
    config_.algorithm = extractor->name();
    extractor_ = std::move(extractor);
}

void StereoReconstructor::configureCenterline(const CenterlineConfig &config,
                                              const CenterlineRegistry &registry) {
    validateCenterlineConfig(config, registry);
    if (!extractor_ || extractor_->name() != config.algorithm)
        extractor_ = registry.create(config.algorithm);
    config_ = config;
}

void StereoReconstructor::loadCalibration(const CalibrationResult &cal) {
    if (cal.width < 24 || cal.height < 24 || cal.width > 8192 || cal.height > 8192)
        throw std::invalid_argument("标定图像分辨率无效。");
    if (cal.leftCameraMatrix.data.empty() || cal.rightCameraMatrix.data.empty() ||
        cal.Q.data.empty() || cal.R1.data.empty() || cal.R2.data.empty() ||
        cal.P1.data.empty() || cal.P2.data.empty())
        throw std::invalid_argument("重建需要双目标定参数（缺少左右内参或 R1/R2/P1/P2/Q 矩阵）。");

    const cv::Mat k1 = toMat64(cal.leftCameraMatrix, 3, 3, "K1");
    const cv::Mat d1 = toDist64(cal.leftDistCoeffs, "D1");
    const cv::Mat k2 = toMat64(cal.rightCameraMatrix, 3, 3, "K2");
    const cv::Mat d2 = toDist64(cal.rightDistCoeffs, "D2");
    const cv::Mat r1 = toMat64(cal.R1, 3, 3, "R1");
    const cv::Mat r2 = toMat64(cal.R2, 3, 3, "R2");
    const cv::Mat p1 = toMat64(cal.P1, 3, 4, "P1");
    const cv::Mat p2 = toMat64(cal.P2, 3, 4, "P2");
    const cv::Mat q = toMat64(cal.Q, 4, 4, "Q");

    const cv::Size size(cal.width, cal.height);
    cv::Mat lmx, lmy, rmx, rmy;
    cv::initUndistortRectifyMap(k1, d1, r1, p1, size, CV_32FC1, lmx, lmy);
    cv::initUndistortRectifyMap(k2, d2, r2, p2, size, CV_32FC1, rmx, rmy);
    // 转换为定点映射表（CV_16SC2 + 1/32 像素插值表），cv::remap 速度约提升 2~3 倍，
    // 采样位置量化误差 ≤ 1/64 像素，对亚像素中心线精度影响可忽略
    cv::Mat lm1, lm2, rm1, rm2;
    cv::convertMaps(lmx, lmy, lm1, lm2, CV_16SC2);
    cv::convertMaps(rmx, rmy, rm1, rm2, CV_16SC2);

    imageSize_ = size;
    baselineMm_ = cal.baselineMm;
    leftMapX_ = std::move(lm1);
    leftMapY_ = std::move(lm2);
    rightMapX_ = std::move(rm1);
    rightMapY_ = std::move(rm2);
    Q_ = q;
    ready_ = true;
}

void StereoReconstructor::loadCalibrationYaml(const std::string &yaml) {
    Calibrator parser;
    const auto result = parser.importYaml(yaml);
    if (parser.options().mode != "stereo")
        throw std::invalid_argument("三维重建仅支持双目标定 YAML（当前为单目标定）。");
    loadCalibration(result);
}

void StereoReconstructor::clearCalibration() {
    leftMapX_.release(); leftMapY_.release();
    rightMapX_.release(); rightMapY_.release();
    Q_.release();
    imageSize_ = {};
    baselineMm_ = 0.0;
    ready_ = false;
}

Cloud StereoReconstructor::process(const StereoFrame &frame) {
    FrameTriangulationStats stats;
    return process(frame, stats);
}

Cloud StereoReconstructor::process(const StereoFrame &frame, FrameTriangulationStats &stats) const {
    stats = {};
    if (!ready_)
        throw std::runtime_error("尚未加载双目标定参数，无法执行三维重建。");
    if (!extractor_)
        throw std::runtime_error("中心线提取器未初始化。");
    if (frame.width != imageSize_.width || frame.height != imageSize_.height)
        throw std::runtime_error("双目图像分辨率 (" + std::to_string(frame.width) + "x" +
                                 std::to_string(frame.height) + ") 与标定分辨率 (" +
                                 std::to_string(imageSize_.width) + "x" +
                                 std::to_string(imageSize_.height) + ") 不一致。");
    const std::size_t expectedBytes = static_cast<std::size_t>(frame.width) * frame.height;
    if (frame.left.size() != expectedBytes || frame.right.size() != expectedBytes)
        throw std::runtime_error("三维重建需要完整的双目 Gray8 左右图像。");

    const cv::Mat leftRaw(frame.height, frame.width, CV_8UC1,
                          const_cast<std::uint8_t *>(frame.left.data()));
    const cv::Mat rightRaw(frame.height, frame.width, CV_8UC1,
                           const_cast<std::uint8_t *>(frame.right.data()));

    cv::Mat leftRect, rightRect;
    std::vector<double> leftCenters, rightCenters;
    // cv::remap 内部已使用 OpenCV 多线程并行（定点映射下单图仅 ~1.1 ms），
    // 顺序调用两次可避免外层 std::async 与 OpenCV 内部线程池嵌套争抢（实测可降耗 50% 以上）
    cv::remap(leftRaw, leftRect, leftMapX_, leftMapY_, cv::INTER_LINEAR);
    cv::remap(rightRaw, rightRect, rightMapX_, rightMapY_, cv::INTER_LINEAR);

    if (extractor_->name() == "fast_narrow_ridge_v3" ||
        extractor_->name() == "fast_narrow_ridge_v4" ||
        extractor_->name() == "fast_narrow_ridge_v5" ||
        extractor_->name() == "fast_narrow_ridge_v6" ||
        extractor_->name() == "fast_narrow_ridge_v7" ||
        extractor_->name() == "fast_narrow_ridge_v8" ||
        extractor_->name() == "fast_narrow_ridge_v9" ||
        extractor_->name() == "fast_narrow_ridge_v10" ||
        extractor_->name() == "fast_narrow_ridge_v11" ||
        extractor_->name() == "fast_narrow_ridge_v12") {
        auto stereoRes = extractor_->extractStereo(leftRect, rightRect, config_, Q_);
        leftCenters = std::move(stereoRes.left);
        rightCenters = std::move(stereoRes.right);
    } else if (extractor_->name() == "fast_narrow_ridge" || extractor_->name() == "fast_narrow_ridge_v1") {
        auto rightFuture = std::async(std::launch::async, [&] {
            return extractor_->extract(rightRect, config_);
        });
        leftCenters = extractor_->extract(leftRect, config_);
        rightCenters = rightFuture.get();
    } else {
        leftCenters = extractor_->extract(leftRect, config_);
        rightCenters = extractor_->extract(rightRect, config_);
    }
    if (static_cast<int>(leftCenters.size()) != imageSize_.height ||
        static_cast<int>(rightCenters.size()) != imageSize_.height)
        throw std::runtime_error("中心线提取算法返回的行数与图像高度不匹配。");

    Cloud points;
    points.reserve(static_cast<std::size_t>(imageSize_.height));
    for (int row = 0; row < imageSize_.height; ++row) {
        const double leftCol = leftCenters[static_cast<std::size_t>(row)];
        const double rightCol = rightCenters[static_cast<std::size_t>(row)];
        if (!std::isfinite(leftCol) || !std::isfinite(rightCol))
            continue;
        ++stats.matchedRows;

        const double disparity = leftCol - rightCol;
        if (std::abs(disparity) < 1e-6) {
            ++stats.zeroDisparityCount;
            continue;
        }

        // 使用完整标定 Q 矩阵（由双目内外参、旋转平移与基线计算得到）进行三角测量
        const cv::Vec4d h = reprojectWithQ(Q_, leftCol, row, disparity);
        if (!std::isfinite(h[3]) || std::abs(h[3]) < 1e-12) {
            ++stats.invalidProjectionCount;
            continue;
        }
        const double x = h[0] / h[3];
        const double y = h[1] / h[3];
        const double z = h[2] / h[3];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            ++stats.invalidProjectionCount;
            continue;
        }
        if (z <= 0.0) {
            ++stats.nonPositiveDepthCount;
            continue;
        }
        points.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)});
    }
    stats.validPoints = points.size();
    return points;
}

}
