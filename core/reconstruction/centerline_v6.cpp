#include "centerline.hpp"
#include "ort_runtime.hpp"

#include <stdexcept>
#include <vector>

namespace luma {
namespace {

unet_rt::SharedOnnxSession &v6Session() {
    static unet_rt::SharedOnnxSession session(
        L"laser_repunet_dyn_640x512.onnx",
        L"LUMA_UNET_MODEL_PATH",
        "v6");
    return session;
}

class FastNarrowRidgeV6Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v6"; }
    std::string displayName() const override {
        return "深度学习去反光提取法 v6 (U-Net GPU·90FPS+)";
    }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");

        const std::size_t planeElems = static_cast<std::size_t>(unet_rt::kNetH) * unet_rt::kNetW;
        std::vector<float> inputBuf(planeElems);
        std::vector<float> outputBuf;
        unet_rt::preprocessOne(rectifiedGray, inputBuf.data());

        v6Session().run(inputBuf.data(), 1, outputBuf);
        return unet_rt::extractSubpixelByRow(rectifiedGray, outputBuf.data(), config);
    }

    StereoCenterlineResult extractStereo(const cv::Mat &leftRectifiedGray,
                                         const cv::Mat &rightRectifiedGray,
                                         const CenterlineConfig &config,
                                         const cv::Mat &Q) const override {
        if (leftRectifiedGray.empty() || leftRectifiedGray.type() != CV_8UC1 ||
            rightRectifiedGray.empty() || rightRectifiedGray.type() != CV_8UC1) {
            throw std::invalid_argument("双目中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");
        }
        if (leftRectifiedGray.size() != rightRectifiedGray.size())
            throw std::invalid_argument("双目左右图像尺寸不一致。");

        const std::size_t planeElems = static_cast<std::size_t>(unet_rt::kNetH) * unet_rt::kNetW;
        std::vector<float> inputBuf(2 * planeElems);
        std::vector<float> outputBuf;
        unet_rt::preprocessOne(leftRectifiedGray, inputBuf.data());
        unet_rt::preprocessOne(rightRectifiedGray, inputBuf.data() + planeElems);

        // 合并为 Batch=2 一次性推理左右两张图，充分发挥 GPU 并行吞吐
        v6Session().run(inputBuf.data(), 2, outputBuf);

        StereoCenterlineResult result;
        result.left = unet_rt::extractSubpixelByRow(leftRectifiedGray, outputBuf.data(), config);
        result.right = unet_rt::extractSubpixelByRow(rightRectifiedGray, outputBuf.data() + planeElems, config);

        const auto qp = unet_rt::parseQ(Q);
        if (qp.valid)
            unet_rt::filter3dSegments(qp, leftRectifiedGray.rows, result, 4, 3.5, 0.5);

        return result;
    }
};

} // namespace

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV6Extractor() {
    return std::make_unique<FastNarrowRidgeV6Extractor>();
}

} // namespace luma
