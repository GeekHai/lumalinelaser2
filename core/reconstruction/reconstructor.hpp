#pragma once
#include "centerline.hpp"
#include "../devices.hpp"
#include <LumaSensor.hpp>
#include <opencv2/core.hpp>
#include <cstdint>
#include <memory>
#include <string>

namespace luma {

struct FrameTriangulationStats {
    std::uint64_t matchedRows = 0;
    std::uint64_t zeroDisparityCount = 0;
    std::uint64_t invalidProjectionCount = 0;
    std::uint64_t nonPositiveDepthCount = 0;
    std::uint64_t validPoints = 0;
};

/*
双目线激光三维重建器（实现 IReconstructor 接口）。
算法端完全解耦：通过 ICenterlineExtractor 抽象接口注入中心线提取器，
本类只负责极线校正、同行匹配以及基于双目标定外参/基线（Q 矩阵）的三维三角测量，
不依赖 Qt、RPC、相机或电机驱动。
*/
class StereoReconstructor final : public IReconstructor {
public:
    explicit StereoReconstructor(
        std::unique_ptr<ICenterlineExtractor> extractor = makeIntensityCentroidExtractor());

    // 替换中心线提取算法实例（解耦注入入口）
    void setExtractor(std::unique_ptr<ICenterlineExtractor> extractor);
    void configureCenterline(const CenterlineConfig &config,
                             const CenterlineRegistry &registry = defaultCenterlineRegistry());
    const CenterlineConfig &centerlineConfig() const { return config_; }

    // 加载双目标定结果（内参、畸变、R1/R2/P1/P2/Q、基线）
    void loadCalibration(const CalibrationResult &calibration);
    void loadCalibrationYaml(const std::string &yaml);
    void clearCalibration();

    bool isReady() const { return ready_; }
    int calibrationWidth() const { return imageSize_.width; }
    int calibrationHeight() const { return imageSize_.height; }
    double baselineMm() const { return baselineMm_; }

    // IReconstructor：输入一帧双目 Gray8 图像，输出本帧重建出的三维点云（mm）
    Cloud process(const StereoFrame &frame) override;
    Cloud process(const StereoFrame &frame, FrameTriangulationStats &stats) const;

private:
    std::unique_ptr<ICenterlineExtractor> extractor_;
    CenterlineConfig config_;
    cv::Size imageSize_;
    double baselineMm_ = 0.0;
    cv::Mat leftMapX_, leftMapY_;
    cv::Mat rightMapX_, rightMapY_;
    cv::Mat Q_;
    bool ready_ = false;
};

}
