#pragma once
#include <LumaReconstruction.hpp>
#include <opencv2/core.hpp>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace luma {

struct StereoCenterlineResult {
    std::vector<double> left;
    std::vector<double> right;
};

/*
中心线提取算法解耦接口。
任何新算法（如 Steger、灰度峰值、阈值中点、深度学习等）只需继承 ICenterlineExtractor
并在 CenterlineRegistry 中注册，即可无缝接入三维重建流水线，无需改动极线校正或三角测量代码。
*/
class ICenterlineExtractor {
public:
    virtual ~ICenterlineExtractor() = default;
    virtual std::string name() const = 0;
    virtual std::string displayName() const = 0;

    // 输入：单通道 8-bit 极线校正灰度图 (CV_8UC1) 及通用参数配置。
    // 输出：长度为 rectifiedGray.rows 的向量，每行给出亚像素列坐标；无有效激光点时填 NaN。
    virtual std::vector<double> extract(const cv::Mat &rectifiedGray,
                                        const CenterlineConfig &config) const = 0;

    // 可选双目协同提取接口：默认独立调用左右单目 extract；
    // 双目协同算法（如 v3 激光平面协同法）可重写本接口，结合 Q 矩阵与极线-激光平面几何联合抑制反光与飞点。
    virtual StereoCenterlineResult extractStereo(const cv::Mat &leftRectifiedGray,
                                                 const cv::Mat &rightRectifiedGray,
                                                 const CenterlineConfig &config,
                                                 const cv::Mat &Q = cv::Mat()) const;
};

using CenterlineExtractorFactory = std::function<std::unique_ptr<ICenterlineExtractor>()>;

// 中心线提取算法注册表：按名称动态创建算法实例，实现算法与重建引擎完全解耦。
class CenterlineRegistry {
public:
    void registerExtractor(std::string name, std::string displayName, CenterlineExtractorFactory factory);
    bool contains(const std::string &name) const;
    std::unique_ptr<ICenterlineExtractor> create(const std::string &name) const;
    std::vector<CenterlineAlgorithmInfo> available() const;

private:
    struct Entry {
        std::string name;
        std::string displayName;
        CenterlineExtractorFactory factory;
    };
    mutable std::mutex mutex_;
    std::vector<Entry> entries_;
};

// 全局默认算法注册表（默认已注册 "intensity_centroid" 灰度重心法）。
CenterlineRegistry &defaultCenterlineRegistry();

// 校验中心线提取参数，确保阈值、高斯核、最少像素数和算法名均合法。
void validateCenterlineConfig(const CenterlineConfig &config,
                              const CenterlineRegistry &registry = defaultCenterlineRegistry());

// 默认内置算法：灰度重心法（Intensity Centroid）、Steger 亚像素中心线、一维窄脊带通竞争法 v1/v2、双目激光平面协同法 v3/v4/v5/v7/v8/v9/v10、深度学习去反光法 v6/v11。
std::unique_ptr<ICenterlineExtractor> makeIntensityCentroidExtractor();
std::unique_ptr<ICenterlineExtractor> makeStegerExtractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV1Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeExtractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV3Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV4Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV5Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV6Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV7Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV8Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV9Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV10Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV11Extractor();
std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV12Extractor();

}
