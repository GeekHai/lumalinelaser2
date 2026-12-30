#include "centerline.hpp"
#include "ort_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace luma {
namespace {

unet_rt::SharedOnnxSession &v11Session() {
    static unet_rt::SharedOnnxSession session(
        L"laser_repunet_v11_dyn_640x512.onnx",
        L"LUMA_UNET_V11_MODEL_PATH",
        "v11");
    return session;
}

inline bool v11ValidPlane(const cv::Vec3d &nv, double dv, const unet_rt::QParams &qp) {
    return nv[0] >= 0.60 && std::abs(nv[1]) <= 0.25 &&
           std::abs(dv) >= 0.15 * qp.baseline &&
           std::abs(nv[0] * qp.crX + dv) >= 0.15 * qp.baseline;
}

inline double v11Median(std::vector<double> &v) {
    if (v.empty()) return 0.0;
    const std::size_t n = v.size(), mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double hi = v[mid];
    if (n & 1) return hi;
    return 0.5 * (*std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid)) + hi);
}

// 轻量 3D 激光平面 RANSAC + 2 轮加权 PCA + 离群剔除 + 单目干净侧眩光补洞（< 0.3 ms）
void applyV11LaserPlaneFusion(const cv::Mat &leftRect,
                              const cv::Mat &rightRect,
                              const unet_rt::QParams &qp,
                              StereoCenterlineResult &res) {
    const int H = leftRect.rows;
    const int W = leftRect.cols;

    struct ValidPt {
        int y;
        cv::Vec3d p3;
    };
    std::vector<ValidPt> pts;
    pts.reserve(static_cast<std::size_t>(H));
    for (int y = 0; y < H; ++y) {
        const std::size_t idx = static_cast<std::size_t>(y);
        if (!std::isfinite(res.left[idx]) || !std::isfinite(res.right[idx]))
            continue;
        cv::Vec3d p3;
        if (unet_rt::triangulate(qp, res.left[idx], res.right[idx], static_cast<double>(y), p3))
            pts.push_back({y, p3});
    }

    if (pts.size() >= 25) {
        std::mt19937_64 rng(20261229ULL ^ (static_cast<std::uint64_t>(pts.size()) * 2654435761ULL));
        std::uniform_int_distribution<std::size_t> dist(0, pts.size() - 1);

        int bestInl = 0;
        cv::Vec3d bestN(1.0, 0.0, 0.0);
        double bestD = 0.0;
        for (int it = 0; it < 40; ++it) {
            const std::size_t i0 = dist(rng);
            const std::size_t i1 = dist(rng);
            const std::size_t i2 = dist(rng);
            if (i0 == i1 || i1 == i2 || i0 == i2) continue;
            const cv::Vec3d &p0 = pts[i0].p3;
            cv::Vec3d nv = (pts[i1].p3 - p0).cross(pts[i2].p3 - p0);
            const double nm = cv::norm(nv);
            if (nm < 10.0) continue;
            nv /= nm;
            if (nv[0] < 0.0) nv = -nv;
            const double dv = -nv.dot(p0);
            if (!v11ValidPlane(nv, dv, qp)) continue;

            int inl = 0;
            for (const auto &vp : pts) {
                if (std::abs(nv.dot(vp.p3) + dv) < 0.45)
                    ++inl;
            }
            if (inl > bestInl) {
                bestInl = inl;
                bestN = nv;
                bestD = dv;
            }
        }

        if (bestInl >= 20) {
            bool planeOk = false;
            cv::Vec3d curN = bestN;
            double curD = bestD;
            double medRes = 0.25;
            double curTol = 0.50;

            // 2 轮 Huber 加权 PCA 精化瞬时光平面
            for (int st = 0; st < 2; ++st) {
                std::vector<std::size_t> sel;
                sel.reserve(pts.size());
                for (std::size_t i = 0; i < pts.size(); ++i) {
                    if (std::abs(curN.dot(pts[i].p3) + curD) < curTol)
                        sel.push_back(i);
                }
                if (sel.size() < 20) break;

                cv::Vec3d mu(0.0, 0.0, 0.0);
                double wSum = 0.0;
                std::vector<double> ws(sel.size());
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    const double d = std::abs(curN.dot(pts[sel[i]].p3) + curD);
                    ws[i] = 1.0 / (1.0 + (d / 0.15) * (d / 0.15));
                    mu += ws[i] * pts[sel[i]].p3;
                    wSum += ws[i];
                }
                if (wSum <= 1e-12) break;
                mu /= wSum;

                cv::Mat cov = cv::Mat::zeros(3, 3, CV_64F), evals, evecs;
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    const cv::Vec3d df = pts[sel[i]].p3 - mu;
                    const double wn = ws[i] / wSum;
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            cov.at<double>(r, c) += wn * df[r] * df[c];
                }
                cv::eigen(cov, evals, evecs);
                cv::Vec3d nv(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
                const double sv1 = std::sqrt(std::max(0.0, evals.at<double>(1, 0)));
                const double nm = cv::norm(nv);
                if (sv1 < 1.2 || nm < 1e-12) break;
                nv /= nm;
                if (nv[0] < 0.0) nv = -nv;
                const double dv = -nv.dot(mu);
                if (!v11ValidPlane(nv, dv, qp)) break;

                curN = nv; curD = dv;
                planeOk = true;
                std::vector<double> rb;
                rb.reserve(sel.size());
                for (std::size_t idx : sel)
                    rb.push_back(std::abs(curN.dot(pts[idx].p3) + curD));
                medRes = v11Median(rb);
                curTol = std::max(0.35, 3.5 * medRes);
            }

            if (planeOk) {
                const double rejectThr = std::max(0.8, 4.5 * medRes);
                // 1) 剔除偏离光平面的偶发离群误匹配点
                for (const auto &vp : pts) {
                    if (std::abs(curN.dot(vp.p3) + curD) > rejectThr) {
                        const std::size_t idx = static_cast<std::size_t>(vp.y);
                        res.left[idx] = unet_rt::kNan;
                        res.right[idx] = unet_rt::kNan;
                    }
                }

                // 2) 单目干净侧补洞：仅左或仅右有效时，用光平面反投影预测对侧列并核验局部亮度 >= 25
                const double aE = curN[0] * qp.q00 + curD * qp.q32;
                const double bE = -curD * qp.q32;
                const double cE = curN[1] * qp.q11;
                const double kE = curN[0] * qp.q03 + curN[1] * qp.q13 + curN[2] * qp.q23 + curD * qp.q33;
                for (int y = 0; y < H; ++y) {
                    const std::size_t idx = static_cast<std::size_t>(y);
                    const bool okL = std::isfinite(res.left[idx]);
                    const bool okR = std::isfinite(res.right[idx]);
                    if (okL == okR) continue;

                    if (okL && !okR && std::abs(bE) > 1e-6) {
                        const double uR = -(aE * res.left[idx] + cE * static_cast<double>(y) + kE) / bE;
                        const int ir = static_cast<int>(std::lround(uR));
                        if (ir >= 2 && ir <= W - 3) {
                            const auto *rr = rightRect.ptr<std::uint8_t>(y);
                            const int peak = std::max({rr[ir - 2], rr[ir - 1], rr[ir], rr[ir + 1], rr[ir + 2]});
                            cv::Vec3d p3;
                            if (peak >= 25 && unet_rt::triangulate(qp, res.left[idx], uR, static_cast<double>(y), p3))
                                res.right[idx] = uR;
                        }
                    } else if (!okL && okR && std::abs(aE) > 1e-6) {
                        const double uL = -(bE * res.right[idx] + cE * static_cast<double>(y) + kE) / aE;
                        const int il = static_cast<int>(std::lround(uL));
                        if (il >= 2 && il <= W - 3) {
                            const auto *rl = leftRect.ptr<std::uint8_t>(y);
                            const int peak = std::max({rl[il - 2], rl[il - 1], rl[il], rl[il + 1], rl[il + 2]});
                            cv::Vec3d p3;
                            if (peak >= 25 && unet_rt::triangulate(qp, uL, res.right[idx], static_cast<double>(y), p3))
                                res.left[idx] = uL;
                        }
                    }
                }
            }
        }
    }

    // 3) 3D 连续段去孤立毛刺
    unet_rt::filter3dSegments(qp, H, res, 4, 3.5, 0.5);
}

class FastNarrowRidgeV11Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v11"; }
    std::string displayName() const override {
        return "深度学习+光面融合法 v11 (中/强反光 U-Net·GPU)";
    }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");

        const std::size_t planeElems = static_cast<std::size_t>(unet_rt::kNetH) * unet_rt::kNetW;
        std::vector<float> inputBuf(planeElems);
        std::vector<float> outputBuf;
        unet_rt::preprocessOne(rectifiedGray, inputBuf.data());

        v11Session().run(inputBuf.data(), 1, outputBuf);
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

        // Batch=2 合并 GPU 推理
        v11Session().run(inputBuf.data(), 2, outputBuf);

        StereoCenterlineResult result;
        result.left = unet_rt::extractSubpixelByRow(leftRectifiedGray, outputBuf.data(), config);
        result.right = unet_rt::extractSubpixelByRow(rightRectifiedGray, outputBuf.data() + planeElems, config);

        const auto qp = unet_rt::parseQ(Q);
        if (qp.valid)
            applyV11LaserPlaneFusion(leftRectifiedGray, rightRectifiedGray, qp, result);

        return result;
    }
};

} // namespace

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV11Extractor() {
    return std::make_unique<FastNarrowRidgeV11Extractor>();
}

} // namespace luma
