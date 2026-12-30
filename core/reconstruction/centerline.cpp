#include "centerline.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>

namespace luma {
namespace {

class IntensityCentroidExtractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "intensity_centroid"; }
    std::string displayName() const override { return "灰度重心法"; }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");

        cv::Mat work;
        if (config.gaussianKernelSize > 1) {
            cv::GaussianBlur(rectifiedGray, work,
                             cv::Size(config.gaussianKernelSize, config.gaussianKernelSize), 0.0);
        } else {
            work = rectifiedGray;
        }

        cv::Mat thresholded;
        cv::threshold(work, thresholded, config.grayThreshold, 255.0, cv::THRESH_TOZERO);

        std::vector<double> centers(static_cast<std::size_t>(thresholded.rows),
                                    std::numeric_limits<double>::quiet_NaN());
        for (int row = 0; row < thresholded.rows; ++row) {
            const auto *pixels = thresholded.ptr<std::uint8_t>(row);
            double sumIntensity = 0.0;
            double weightedColumn = 0.0;
            int brightPixels = 0;
            for (int col = 0; col < thresholded.cols; ++col) {
                const std::uint8_t v = pixels[col];
                if (v == 0) continue;
                sumIntensity += v;
                weightedColumn += static_cast<double>(col) * v;
                ++brightPixels;
            }
            if (brightPixels >= config.minimumBrightPixels && sumIntensity > 0.0)
                centers[static_cast<std::size_t>(row)] = weightedColumn / sumIntensity;
        }
        return centers;
    }
};

// 构建 1D 高斯及其一阶/二阶导数核（面向 cv::sepFilter2D 的相关性运算符号约定）
void makeGaussianDerivativeKernels(double sigma, cv::Mat &g0, cv::Mat &g1, cv::Mat &g2) {
    const int radius = std::max(2, static_cast<int>(std::ceil(3.0 * sigma)));
    const int len = 2 * radius + 1;
    g0.create(1, len, CV_32F);
    g1.create(1, len, CV_32F);
    g2.create(1, len, CV_32F);

    const double s2 = sigma * sigma;
    const double s4 = s2 * s2;
    double sum0 = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double w = std::exp(-0.5 * (i * i) / s2);
        g0.at<float>(0, i + radius) = static_cast<float>(w);
        sum0 += w;
    }
    g0 /= static_cast<float>(sum0);

    // 相关性运算 sum f[x+u]*k[u]：对于斜坡 f(x)=x 需给出 +1，因此一阶核取 +u/sigma^2 * g0(u)
    double sum1Ramp = 0.0;
    double sum2Mean = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double w = g0.at<float>(0, i + radius);
        const double d1 = (static_cast<double>(i) / s2) * w;
        const double d2 = ((static_cast<double>(i) * i - s2) / s4) * w;
        g1.at<float>(0, i + radius) = static_cast<float>(d1);
        g2.at<float>(0, i + radius) = static_cast<float>(d2);
        sum1Ramp += static_cast<double>(i) * d1;
        sum2Mean += d2;
    }
    if (std::abs(sum1Ramp) > 1e-9) g1 /= static_cast<float>(sum1Ramp);

    // 消除离散截断引入的二阶核直流偏置，并归一化使二次函数 0.5*x^2 的响应为 +1
    const float mean2 = static_cast<float>(sum2Mean / len);
    double sum2Quad = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        g2.at<float>(0, i + radius) -= mean2;
        sum2Quad += 0.5 * static_cast<double>(i) * i * g2.at<float>(0, i + radius);
    }
    if (std::abs(sum2Quad) > 1e-9) g2 /= static_cast<float>(sum2Quad);
}

class StegerExtractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "steger"; }
    std::string displayName() const override { return "Steger 中心线"; }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");

        // Steger 基于高斯一阶/二阶导数；核尺寸为 1 时采用默认 sigma=1.2，否则随核尺寸自适应
        const double sigma = config.gaussianKernelSize > 1
            ? std::max(0.8, 0.3 * ((config.gaussianKernelSize - 1) * 0.5 - 1.0) + 0.8)
            : 1.2;

        cv::Mat g0, g1, g2;
        makeGaussianDerivativeKernels(sigma, g0, g1, g2);

        cv::Mat src32;
        rectifiedGray.convertTo(src32, CV_32F);

        cv::Mat rx, ry, rxx, ryy, rxy;
        cv::sepFilter2D(src32, rx, CV_32F, g1, g0, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
        cv::sepFilter2D(src32, ry, CV_32F, g0, g1, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
        cv::sepFilter2D(src32, rxx, CV_32F, g2, g0, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
        cv::sepFilter2D(src32, ryy, CV_32F, g0, g2, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
        cv::sepFilter2D(src32, rxy, CV_32F, g1, g1, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);

        std::vector<double> centers(static_cast<std::size_t>(rectifiedGray.rows),
                                    std::numeric_limits<double>::quiet_NaN());

        for (int row = 0; row < rectifiedGray.rows; ++row) {
            const auto *grayRow = rectifiedGray.ptr<std::uint8_t>(row);
            const auto *rxRow = rx.ptr<float>(row);
            const auto *ryRow = ry.ptr<float>(row);
            const auto *rxxRow = rxx.ptr<float>(row);
            const auto *ryyRow = ryy.ptr<float>(row);
            const auto *rxyRow = rxy.ptr<float>(row);

            int brightPixels = 0;
            bool found = false;
            double bestScore = -1.0;
            double bestColumn = std::numeric_limits<double>::quiet_NaN();

            for (int col = 0; col < rectifiedGray.cols; ++col) {
                const int grayVal = static_cast<int>(grayRow[col]);
                if (grayVal <= config.grayThreshold) continue;
                ++brightPixels;

                const double xx = rxxRow[col];
                const double yy = ryyRow[col];
                const double xy = rxyRow[col];

                // 2x2 对称 Hessian 矩阵闭式特征分解，取最小（最负）特征值对应亮条纹法向
                const double trace = xx + yy;
                const double diff = xx - yy;
                const double disc = std::hypot(diff, 2.0 * xy);
                const double lambda1 = 0.5 * (trace - disc);
                const double lambda2 = 0.5 * (trace + disc);
                if (lambda1 >= -1e-4) continue;

                double nx = 1.0, ny = 0.0;
                if (std::abs(xy) > 1e-12) {
                    const double vx1 = xy, vy1 = lambda1 - xx;
                    const double vx2 = lambda1 - yy, vy2 = xy;
                    const double n1 = std::hypot(vx1, vy1);
                    const double n2 = std::hypot(vx2, vy2);
                    if (n1 >= n2 && n1 > 1e-12) {
                        nx = vx1 / n1;
                        ny = vy1 / n1;
                    } else if (n2 > 1e-12) {
                        nx = vx2 / n2;
                        ny = vy2 / n2;
                    }
                } else if (yy < xx) {
                    nx = 0.0;
                    ny = 1.0;
                }

                // 沿给定法向做二阶泰勒展开求亚像素中心；在条纹端点处若主方向为截断边，回退检查正交负曲率方向
                auto tryDirection = [&](double dirX, double dirY, double curvature) {
                    if (curvature >= -1e-4) return false;
                    const double rn = dirX * rxRow[col] + dirY * ryRow[col];
                    const double rnn = dirX * dirX * xx + 2.0 * dirX * dirY * xy + dirY * dirY * yy;
                    if (rnn >= -1e-6) return false;
                    const double t = -rn / rnn;
                    const double dx = t * dirX;
                    const double dy = t * dirY;
                    if (std::abs(dx) <= 0.55 && std::abs(dy) <= 0.55) {
                        const double candidateCol = static_cast<double>(col) + dx;
                        if (candidateCol >= 0.0 && candidateCol < rectifiedGray.cols) {
                            // 综合灰度与负曲率强度，避免端点处偏离中心的角点压过真实条纹脊线
                            const double score = static_cast<double>(grayVal) * std::abs(curvature);
                            if (!found || score > bestScore) {
                                found = true;
                                bestScore = score;
                                bestColumn = candidateCol;
                            }
                            return true;
                        }
                    }
                    return false;
                };

                if (!tryDirection(nx, ny, lambda1) && lambda2 < -1e-4) {
                    tryDirection(-ny, nx, lambda2);
                }
            }

            if (found && brightPixels >= config.minimumBrightPixels)
                centers[static_cast<std::size_t>(row)] = bestColumn;
        }
        return centers;
    }
};

// ---------------- 一维窄脊带通与光条链竞争提取（FNR-TC v2，抗反光·90FPS+） ----------------
struct FastRidgeParams {
    int boxRadius = 15;
    int minGray = 26;
    int minFaintGray = 10;
    float minDog = 7.5f;
    float minProm = 11.0f;
    float maxFwhm = 19.0f;
    int maxSatWidth = 24;
    int minSpacing = 5;

    int maxTrackGap = 6;
    float maxDxBase = 4.5f;
    float maxChordSlopeDiff = 0.30f;
    float junctionDist = 5.5f;

    int minTrackLen = 8;
    float minSeedPeak = 85.0f;
    bool enableRefinement = true;
};

struct FastRowPoint {
    int y = 0;
    float x = 0.0f;
    float peak = 0.0f;
    float dog = 0.0f;
    float prom = 0.0f;
    float fwhm = 0.0f;
    float runW = 0.0f;
    float dogW = 0.0f;
    float bgMin = 0.0f;
    float bgMax = 0.0f;
    float score = 0.0f;
    bool bridged = false;
    bool valid = false;
};

struct FastLineModel {
    float slope = 0.0f;
    float intercept = 0.0f;
};

struct FastTracklet {
    int id = 0;
    std::vector<FastRowPoint> pts;
    int lastY = 0;
    float lastX = 0.0f;
    float slope = 0.0f;
    float intercept = 0.0f;
    bool hasSlope = false;

    int y0 = 0;
    int y1 = 0;
    float xm = 0.0f;
    FastLineModel line;
    float p85Peak = 0.0f;
    float medFwhm = 0.0f;
    float medDogW = 0.0f;
    float medDog = 0.0f;
    float medProm = 0.0f;
    float medBgMin = 0.0f;
    float medBgMax = 0.0f;
    float medResid = 0.0f;
    float quality = 0.0f;
    bool isFaint = false;

    float predictX(int y) const {
        return hasSlope ? (slope * static_cast<float>(y) + intercept) : lastX;
    }

    void add(const FastRowPoint &pt) {
        pts.push_back(pt);
        lastY = pt.y;
        lastX = pt.x;
        const int n = static_cast<int>(pts.size());
        if (n >= 4) {
            const int start = std::max(0, n - 22);
            const int cnt = n - start;
            float sy = 0.0f;
            float sx = 0.0f;
            for (int i = start; i < n; ++i) {
                sy += static_cast<float>(pts[static_cast<std::size_t>(i)].y);
                sx += pts[static_cast<std::size_t>(i)].x;
            }
            const float ym = sy / static_cast<float>(cnt);
            const float xmVal = sx / static_cast<float>(cnt);
            float num = 0.0f;
            float den = 0.0f;
            for (int i = start; i < n; ++i) {
                const float dy = static_cast<float>(pts[static_cast<std::size_t>(i)].y) - ym;
                num += dy * (pts[static_cast<std::size_t>(i)].x - xmVal);
                den += dy * dy;
            }
            if (den > 1e-6f) {
                slope = num / den;
                intercept = xmVal - slope * ym;
                hasSlope = true;
            }
        }
    }
};

struct FastRidgeWorkspace {
    std::vector<std::int32_t> prefix;
    std::vector<float> smoothRow;
    std::vector<float> dogRow;
    std::vector<std::uint8_t> blocked;
    std::vector<std::vector<FastRowPoint>> rowCands;
    std::vector<FastRowPoint> rowTmp;
    std::vector<float> scratchStats;

    void ensure(int width, int height) {
        if (static_cast<int>(prefix.size()) < width + 1)
            prefix.resize(static_cast<std::size_t>(width + 1));
        if (static_cast<int>(smoothRow.size()) < width)
            smoothRow.resize(static_cast<std::size_t>(width));
        if (static_cast<int>(dogRow.size()) < width)
            dogRow.resize(static_cast<std::size_t>(width));
        if (static_cast<int>(blocked.size()) < width)
            blocked.resize(static_cast<std::size_t>(width));
        if (static_cast<int>(rowCands.size()) != height)
            rowCands.resize(static_cast<std::size_t>(height));
        for (int y = 0; y < height; ++y)
            rowCands[static_cast<std::size_t>(y)].clear();
    }
};

float fastPercentileInPlace(std::vector<float> &values, float q) {
    if (values.empty())
        return 0.0f;
    const std::size_t idx = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::floor(q * static_cast<float>(values.size() - 1))));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx),
                     values.end());
    return values[idx];
}

FastLineModel fastRobustLineFit(const std::vector<FastRowPoint> &pts,
                                int begin, int end, int iters = 4) {
    const int n = end - begin;
    if (n <= 0)
        return {};
    if (n == 1)
        return {0.0f, pts[static_cast<std::size_t>(begin)].x};

    std::vector<float> w(static_cast<std::size_t>(n), 1.0f);
    FastLineModel model;
    for (int it = 0; it < iters; ++it) {
        float sw = 0.0f;
        float sy = 0.0f;
        float sx = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float wi = w[static_cast<std::size_t>(i)];
            const FastRowPoint &pt = pts[static_cast<std::size_t>(begin + i)];
            sw += wi;
            sy += wi * static_cast<float>(pt.y);
            sx += wi * pt.x;
        }
        if (sw < 1e-6f)
            break;
        const float ym = sy / sw;
        const float xm = sx / sw;
        float num = 0.0f;
        float den = 0.0f;
        for (int i = 0; i < n; ++i) {
            const FastRowPoint &pt = pts[static_cast<std::size_t>(begin + i)];
            const float dy = static_cast<float>(pt.y) - ym;
            num += w[static_cast<std::size_t>(i)] * dy * (pt.x - xm);
            den += w[static_cast<std::size_t>(i)] * dy * dy;
        }
        model.slope = (den > 1e-9f) ? (num / den) : 0.0f;
        model.intercept = xm - model.slope * ym;
        for (int i = 0; i < n; ++i) {
            const FastRowPoint &pt = pts[static_cast<std::size_t>(begin + i)];
            const float res = std::abs(
                pt.x - (model.slope * static_cast<float>(pt.y) + model.intercept));
            w[static_cast<std::size_t>(i)] = (res <= 1.2f) ? 1.0f : (1.2f / res);
        }
    }
    return model;
}

float fastLocalTentDog(const std::uint8_t *row, int width, int x, int radius) {
    const float invW = 1.0f / static_cast<float>(2 * radius + 1);
    const int xm2 = std::max(0, x - 2);
    const int xm1 = std::max(0, x - 1);
    const int xp1 = std::min(width - 1, x + 1);
    const int xp2 = std::min(width - 1, x + 2);
    const float s = static_cast<float>(row[xm2] + 2 * row[xm1] + 3 * row[x] +
                                       2 * row[xp1] + row[xp2]) *
                    (1.0f / 9.0f);
    int sum = 0;
    for (int k = -radius; k <= radius; ++k)
        sum += row[std::clamp(x + k, 0, width - 1)];
    return s - static_cast<float>(sum) * invW;
}

class FastNarrowRidgeExtractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge"; }
    std::string displayName() const override { return "一维窄脊带通竞争法 v2 (升级抗反光·90FPS+)"; }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");

        const int H = rectifiedGray.rows;
        const int W = rectifiedGray.cols;
        std::vector<double> centers(static_cast<std::size_t>(H),
                                    std::numeric_limits<double>::quiet_NaN());
        if (W < 8 || H < 8)
            return centers;

        FastRidgeParams cfg;
        // 兼容界面阈值调节：默认 40 时保持经 1225 数据集验证的最优抗反光自适应门限；
        // 当用户主动把阈值调高超过 60 时，同步抬高常规像素门槛以适应极亮场景。
        if (config.grayThreshold > 60)
            cfg.minGray = std::min(160, config.grayThreshold - 20);
        else if (config.grayThreshold < 26)
            cfg.minGray = std::max(10, config.grayThreshold);

        thread_local FastRidgeWorkspace ws;
        ws.ensure(W, H);
        std::vector<FastRowPoint> rowOut(static_cast<std::size_t>(H));

        const int R = cfg.boxRadius;
        const float invBoxW = 1.0f / static_cast<float>(2 * R + 1);
        constexpr float inv9 = 1.0f / 9.0f;
        std::int32_t *pref = ws.prefix.data();
        float *sRow = ws.smoothRow.data();
        float *dRow = ws.dogRow.data();
        std::uint8_t *blk = ws.blocked.data();

        // 步骤 1：L1 缓存驻留的单遍 1D 五点三角平滑 + 31 宽盒带通 + 双模态窄峰检测
        for (int y = 0; y < H; ++y) {
            const auto *row = rectifiedGray.ptr<std::uint8_t>(y);

            std::uint8_t rowMax = 0;
            for (int x = 0; x < W; ++x)
                if (row[x] > rowMax) rowMax = row[x];
            if (rowMax < cfg.minFaintGray)
                continue;

            pref[0] = 0;
            for (int x = 0; x < W; ++x)
                pref[x + 1] = pref[x] + row[x];

            for (int x = 0; x <= R && x < W; ++x) {
                const int xm2 = std::max(0, x - 2);
                const int xm1 = std::max(0, x - 1);
                const int xp1 = std::min(W - 1, x + 1);
                const int xp2 = std::min(W - 1, x + 2);
                const float s = static_cast<float>(row[xm2] + 2 * row[xm1] + 3 * row[x] +
                                                   2 * row[xp1] + row[xp2]) * inv9;
                const int sum = (R - x) * row[0] + pref[std::min(W, x + R + 1)];
                sRow[x] = s;
                dRow[x] = s - static_cast<float>(sum) * invBoxW;
            }
            const int xEnd = W - 1 - R;
            for (int x = R + 1; x <= xEnd; ++x) {
                const float s = static_cast<float>(row[x - 2] + 2 * row[x - 1] + 3 * row[x] +
                                                   2 * row[x + 1] + row[x + 2]) * inv9;
                const int sum = pref[x + R + 1] - pref[x - R];
                sRow[x] = s;
                dRow[x] = s - static_cast<float>(sum) * invBoxW;
            }
            for (int x = std::max(R + 1, xEnd + 1); x < W; ++x) {
                const int xm2 = std::max(0, x - 2);
                const int xm1 = std::max(0, x - 1);
                const int xp1 = std::min(W - 1, x + 1);
                const int xp2 = std::min(W - 1, x + 2);
                const float s = static_cast<float>(row[xm2] + 2 * row[xm1] + 3 * row[x] +
                                                   2 * row[xp1] + row[xp2]) * inv9;
                const int rightPad = (x + R) - (W - 1);
                const int sum = (pref[W] - pref[std::max(0, x - R)]) + rightPad * row[W - 1];
                sRow[x] = s;
                dRow[x] = s - static_cast<float>(sum) * invBoxW;
            }

            auto &tmp = ws.rowTmp;
            tmp.clear();
            const bool hasSat = (rowMax >= 248);
            if (hasSat) {
                std::fill(blk, blk + W, std::uint8_t(0));
                for (int x = 0; x < W;) {
                    if (row[x] < 248) { ++x; continue; }
                    const int ls = x;
                    while (x + 1 < W && row[x + 1] >= 248) ++x;
                    const int rs = x++;
                    const int sw = rs - ls + 1;
                    if (sw > cfg.maxSatWidth) {
                        for (int k = std::max(0, ls - 1); k <= std::min(W - 1, rs + 1); ++k)
                            blk[k] = 1;
                        continue;
                    }
                    if (sw >= 3) {
                        for (int k = std::max(0, ls - 2); k <= std::min(W - 1, rs + 2); ++k)
                            blk[k] = 1;
                        std::uint8_t lbg = 255;
                        std::uint8_t rbg = 255;
                        for (int k = std::max(0, ls - 14); k <= std::max(0, ls - 3); ++k)
                            if (row[k] < lbg) lbg = row[k];
                        for (int k = std::min(W - 1, rs + 3); k <= std::min(W - 1, rs + 14); ++k)
                            if (row[k] < rbg) rbg = row[k];
                        const float bgMin = static_cast<float>(std::min(lbg, rbg));
                        const float bgAvg = 0.5f * static_cast<float>(int(lbg) + int(rbg));
                        const float bgMax = static_cast<float>(std::max(lbg, rbg));
                        const float prom = 255.0f - bgAvg;
                        if (prom < 25.0f) continue;

                        const float half = bgAvg + 0.5f * prom;
                        int lx = ls;
                        int rx = rs;
                        while (lx > 0 && static_cast<float>(row[lx - 1]) >= half && (ls - lx) < 20) --lx;
                        while (rx < W - 1 && static_cast<float>(row[rx + 1]) >= half && (rx - rs) < 20) ++rx;
                        const float fwhm = static_cast<float>(rx - lx + 1);
                        if (fwhm > cfg.maxFwhm + 4.0f) continue;

                        float wSum = 0.0f;
                        float xwSum = 0.0f;
                        for (int k = std::max(0, lx - 1); k <= std::min(W - 1, rx + 1); ++k) {
                            const float wk = static_cast<float>(row[k]) - bgAvg;
                            if (wk > 0.0f) { wSum += wk; xwSum += wk * static_cast<float>(k); }
                        }
                        const float xSub = (wSum > 1e-6f) ? (xwSum / wSum)
                                                          : 0.5f * static_cast<float>(ls + rs);
                        float dv = prom * 0.5f;
                        for (int k = ls; k <= rs; ++k)
                            if (dRow[k] > dv) dv = dRow[k];
                        int dl = ls;
                        int dr = rs;
                        while (dl > 0 && dRow[dl - 1] > 0.25f * dv && (ls - dl) < 20) --dl;
                        while (dr < W - 1 && dRow[dr + 1] > 0.25f * dv && (dr - rs) < 20) ++dr;
                        const float dogW = static_cast<float>(dr - dl + 1);
                        const float glarePen = 1.0f / (1.0f + 0.015f * std::max(0.0f, bgMin - 25.0f));
                        const float nScore = (dv * 0.7f + prom * 0.3f) * glarePen /
                                             (1.0f + 0.35f * std::max(0.0f, fwhm - 2.0f));

                        FastRowPoint rp;
                        rp.y = y; rp.x = xSub; rp.peak = 255.0f; rp.dog = dv; rp.prom = prom;
                        rp.fwhm = fwhm; rp.dogW = dogW; rp.bgMin = bgMin; rp.bgMax = bgMax;
                        rp.score = nScore; rp.valid = true;
                        tmp.push_back(rp);
                    }
                }
            }

            for (int x = 3; x < W - 3; ++x) {
                if (hasSat && blk[x]) continue;
                const float dv = dRow[x];
                if (dv < 4.8f || row[x] < cfg.minFaintGray) continue;
                if (dv < dRow[x - 1] || dv <= dRow[x + 1]) continue;
                if (dRow[x - 3] > dv || dRow[x - 2] > dv || dRow[x + 2] > dv || dRow[x + 3] > dv) continue;

                const float pv = static_cast<float>(row[x]);
                const float sv = sRow[x];

                std::uint8_t lbg = 255;
                std::uint8_t rbg = 255;
                for (int k = std::max(0, x - 15); k <= std::max(0, x - 5); ++k)
                    if (row[k] < lbg) lbg = row[k];
                for (int k = std::min(W - 1, x + 5); k <= std::min(W - 1, x + 15); ++k)
                    if (row[k] < rbg) rbg = row[k];

                const float bgMin = static_cast<float>(std::min(lbg, rbg));
                const float bgAvg = 0.5f * static_cast<float>(int(lbg) + int(rbg));
                const float bgMax = static_cast<float>(std::max(lbg, rbg));
                const float prom = sv - bgAvg;

                const bool isStd = (pv >= static_cast<float>(cfg.minGray) &&
                                    dv >= cfg.minDog && prom >= cfg.minProm);
                const bool isFaintDark = (pv >= static_cast<float>(cfg.minFaintGray) &&
                                          bgMax <= 5.0f && dv >= 4.8f && prom >= 7.5f &&
                                          (prom / (bgAvg + 2.5f)) >= 2.2f);
                if (!isStd && !isFaintDark) continue;
                if (bgMin > 120.0f && dv < 35.0f) continue;

                const float baseLvl = std::min(bgAvg, pv - 6.0f);
                const float half = baseLvl + 0.5f * (pv - baseLvl);
                int lx = x;
                int rx = x;
                while (lx > 0 && static_cast<float>(row[lx - 1]) >= half && (x - lx) < 28) --lx;
                while (rx < W - 1 && static_cast<float>(row[rx + 1]) >= half && (rx - x) < 28) ++rx;
                const float fwhm = static_cast<float>(rx - lx + 1);
                if (fwhm > (isStd ? cfg.maxFwhm : 8.0f)) continue;

                const float qThr = 0.25f * dv;
                int dl = x;
                int dr = x;
                while (dl > 0 && dRow[dl - 1] >= qThr && (x - dl) < 25) --dl;
                while (dr < W - 1 && dRow[dr + 1] >= qThr && (dr - x) < 25) ++dr;
                const float dogW = static_cast<float>(dr - dl + 1);

                const int rad = std::min(4, std::max(2, static_cast<int>(fwhm * 0.5f) + 1));
                float wSum = 0.0f;
                float xwSum = 0.0f;
                for (int k = std::max(0, x - rad); k <= std::min(W - 1, x + rad); ++k) {
                    const float wk = dRow[k];
                    if (wk > 0.0f) { wSum += wk; xwSum += wk * static_cast<float>(k); }
                }
                const float xSub = (wSum > 1e-6f) ? (xwSum / wSum) : static_cast<float>(x);

                const float glarePen = 1.0f / (1.0f + 0.015f * std::max(0.0f, bgMin - 25.0f));
                const float nScore = (dv * 0.7f + prom * 0.3f) * glarePen /
                                     (1.0f + 0.35f * std::max(0.0f, fwhm - 2.0f));

                FastRowPoint rp;
                rp.y = y; rp.x = xSub; rp.peak = pv; rp.dog = dv; rp.prom = prom;
                rp.fwhm = fwhm; rp.dogW = dogW; rp.bgMin = bgMin; rp.bgMax = bgMax;
                rp.score = nScore; rp.valid = true;
                tmp.push_back(rp);
            }

            auto &outCands = ws.rowCands[static_cast<std::size_t>(y)];
            if (tmp.size() <= 1) {
                outCands = tmp;
            } else {
                std::sort(tmp.begin(), tmp.end(), [](const FastRowPoint &a, const FastRowPoint &b) {
                    return a.score > b.score;
                });
                for (const auto &c : tmp) {
                    bool ok = true;
                    for (const auto &k : outCands) {
                        if (std::abs(c.x - k.x) < static_cast<float>(cfg.minSpacing)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) outCands.push_back(c);
                }
                std::sort(outCands.begin(), outCands.end(), [](const FastRowPoint &a, const FastRowPoint &b) {
                    return a.x < b.x;
                });
            }
        }

        // 步骤 2：抗散斑弦斜率跟踪 + X 交叉口断链
        std::vector<FastTracklet> active;
        std::vector<FastTracklet> finished;
        active.reserve(32);
        finished.reserve(64);
        int nextId = 0;

        struct FastMatchPair { float cost; int ti; int ci; };
        std::vector<FastMatchPair> pairs;
        std::vector<float> preds;
        std::vector<int> candTrackCnt;
        std::vector<int> trackCandCnt;
        std::vector<std::uint8_t> splitTrack;
        std::vector<std::uint8_t> usedT;
        std::vector<std::uint8_t> usedC;

        for (int y = 0; y < H; ++y) {
            for (int i = static_cast<int>(active.size()) - 1; i >= 0; --i) {
                if (y - active[static_cast<std::size_t>(i)].lastY > cfg.maxTrackGap) {
                    finished.push_back(std::move(active[static_cast<std::size_t>(i)]));
                    active.erase(active.begin() + i);
                }
            }

            const auto &cands = ws.rowCands[static_cast<std::size_t>(y)];
            if (cands.empty()) continue;

            const int nA = static_cast<int>(active.size());
            const int nC = static_cast<int>(cands.size());
            preds.resize(static_cast<std::size_t>(nA));
            for (int ti = 0; ti < nA; ++ti)
                preds[static_cast<std::size_t>(ti)] = active[static_cast<std::size_t>(ti)].predictX(y);

            candTrackCnt.assign(static_cast<std::size_t>(nC), 0);
            trackCandCnt.assign(static_cast<std::size_t>(nA), 0);
            pairs.clear();

            for (int ti = 0; ti < nA; ++ti) {
                const auto &tr = active[static_cast<std::size_t>(ti)];
                const int dy = y - tr.lastY;
                const float pred = preds[static_cast<std::size_t>(ti)];
                const float gate = cfg.maxDxBase + (tr.hasSlope ? 0.9f : 1.8f) * static_cast<float>(dy);
                const bool est = tr.pts.size() >= 10;
                for (int ci = 0; ci < nC; ++ci) {
                    const auto &c = cands[static_cast<std::size_t>(ci)];
                    const float dist = std::abs(c.x - pred);
                    if (dist <= gate) {
                        if (std::abs(c.x - tr.lastX) <= std::max(4.8f, 3.5f * static_cast<float>(dy))) {
                            bool slopeOk = true;
                            if (tr.hasSlope && tr.pts.size() >= 10) {
                                const auto &anc = tr.pts[tr.pts.size() - 9];
                                const int cdy = y - anc.y;
                                if (cdy >= 6) {
                                    const float chordSlope = (c.x - anc.x) / static_cast<float>(cdy);
                                    if (std::abs(chordSlope - tr.slope) >
                                        cfg.maxChordSlopeDiff + 2.2f / static_cast<float>(cdy))
                                        slopeOk = false;
                                }
                            }
                            if (slopeOk) {
                                const float cost = dist + 0.12f * std::abs(c.fwhm - tr.pts.back().fwhm);
                                pairs.push_back({cost, ti, ci});
                            }
                        }
                    }
                    if (est && dist <= cfg.junctionDist) {
                        ++candTrackCnt[static_cast<std::size_t>(ci)];
                        ++trackCandCnt[static_cast<std::size_t>(ti)];
                    }
                }
            }

            splitTrack.assign(static_cast<std::size_t>(nA), 0);
            bool anySplit = false;
            for (int ti = 0; ti < nA; ++ti) {
                if (active[static_cast<std::size_t>(ti)].pts.size() < 10) continue;
                if (trackCandCnt[static_cast<std::size_t>(ti)] >= 2) {
                    splitTrack[static_cast<std::size_t>(ti)] = 1;
                    anySplit = true;
                    continue;
                }
                for (int ci = 0; ci < nC; ++ci) {
                    if (candTrackCnt[static_cast<std::size_t>(ci)] >= 2 &&
                        std::abs(cands[static_cast<std::size_t>(ci)].x - preds[static_cast<std::size_t>(ti)]) <=
                            cfg.junctionDist) {
                        splitTrack[static_cast<std::size_t>(ti)] = 1;
                        anySplit = true;
                        break;
                    }
                }
            }
            for (int i = 0; i < nA; ++i) {
                if (active[static_cast<std::size_t>(i)].pts.size() < 10) continue;
                for (int j = i + 1; j < nA; ++j) {
                    if (active[static_cast<std::size_t>(j)].pts.size() < 10) continue;
                    if (std::abs(preds[static_cast<std::size_t>(i)] - preds[static_cast<std::size_t>(j)]) < 5.0f) {
                        splitTrack[static_cast<std::size_t>(i)] = 1;
                        splitTrack[static_cast<std::size_t>(j)] = 1;
                        anySplit = true;
                    }
                }
            }

            std::sort(pairs.begin(), pairs.end(), [](const FastMatchPair &a, const FastMatchPair &b) {
                return a.cost < b.cost;
            });

            usedT.assign(static_cast<std::size_t>(nA), 0);
            usedC.assign(static_cast<std::size_t>(nC), 0);
            for (int ti = 0; ti < nA; ++ti)
                if (splitTrack[static_cast<std::size_t>(ti)]) usedT[static_cast<std::size_t>(ti)] = 1;

            for (const auto &pr : pairs) {
                if (usedT[static_cast<std::size_t>(pr.ti)] || usedC[static_cast<std::size_t>(pr.ci)]) continue;
                usedT[static_cast<std::size_t>(pr.ti)] = 1;
                usedC[static_cast<std::size_t>(pr.ci)] = 1;
                active[static_cast<std::size_t>(pr.ti)].add(cands[static_cast<std::size_t>(pr.ci)]);
            }

            if (anySplit) {
                for (int ti = nA - 1; ti >= 0; --ti) {
                    if (splitTrack[static_cast<std::size_t>(ti)]) {
                        finished.push_back(std::move(active[static_cast<std::size_t>(ti)]));
                        active.erase(active.begin() + ti);
                    }
                }
            }

            for (int ci = 0; ci < nC; ++ci) {
                if (!usedC[static_cast<std::size_t>(ci)]) {
                    FastTracklet tr;
                    tr.id = nextId++;
                    tr.pts.reserve(64);
                    tr.add(cands[static_cast<std::size_t>(ci)]);
                    active.push_back(std::move(tr));
                }
            }
        }
        for (auto &tr : active) finished.push_back(std::move(tr));

        // 步骤 2B：非交叉口共线碎片合并
        std::vector<FastTracklet> candsT;
        candsT.reserve(finished.size());
        for (auto &tr : finished)
            if (static_cast<int>(tr.pts.size()) >= 5) candsT.push_back(std::move(tr));

        std::sort(candsT.begin(), candsT.end(), [](const FastTracklet &a, const FastTracklet &b) {
            return a.pts.front().y < b.pts.front().y;
        });

        auto updateFit = [&](FastTracklet &t) {
            t.y0 = t.pts.front().y;
            t.y1 = t.pts.back().y;
            t.line = fastRobustLineFit(t.pts, 0, static_cast<int>(t.pts.size()), 4);
            ws.scratchStats.resize(t.pts.size());
            for (std::size_t i = 0; i < t.pts.size(); ++i) ws.scratchStats[i] = t.pts[i].fwhm;
            t.medFwhm = fastPercentileInPlace(ws.scratchStats, 0.5f);
        };
        for (auto &t : candsT) updateFit(t);

        bool merged = true;
        while (merged && candsT.size() > 1) {
            merged = false;
            int bi = -1;
            int bj = -1;
            float bestErr = 1e9f;
            const int m = static_cast<int>(candsT.size());
            for (int i = 0; i < m; ++i) {
                const auto &a = candsT[static_cast<std::size_t>(i)];
                for (int j = i + 1; j < m; ++j) {
                    const auto &b = candsT[static_cast<std::size_t>(j)];
                    const int gap = b.y0 - a.y1;
                    if (gap <= 0 || gap > 55) continue;
                    if (std::abs(a.line.slope - b.line.slope) > 0.12f) continue;
                    const float predB0 = a.line.slope * static_cast<float>(b.y0) + a.line.intercept;
                    const float predA1 = b.line.slope * static_cast<float>(a.y1) + b.line.intercept;
                    const float err = 0.5f * (std::abs(predB0 - b.pts.front().x) +
                                              std::abs(predA1 - a.pts.back().x));
                    if (err > 4.5f || err >= bestErr) continue;
                    if (std::abs(a.medFwhm - b.medFwhm) > 5.0f) continue;

                    bool hasJunction = false;
                    for (int k = 0; k < m; ++k) {
                        if (k == i || k == j || candsT[static_cast<std::size_t>(k)].pts.size() < 10) continue;
                        const auto &c = candsT[static_cast<std::size_t>(k)];
                        if (c.y1 < a.y1 - 10 || c.y0 > b.y0 + 10) continue;
                        const float ym = std::max(static_cast<float>(c.y0),
                                                  std::min(static_cast<float>(c.y1),
                                                           0.5f * static_cast<float>(a.y1 + b.y0)));
                        const float xk = c.line.slope * ym + c.line.intercept;
                        const float xc = 0.5f * ((a.line.slope * ym + a.line.intercept) +
                                                 (b.line.slope * ym + b.line.intercept));
                        if (std::abs(xk - xc) < 20.0f) { hasJunction = true; break; }
                    }
                    if (hasJunction) continue;
                    bestErr = err; bi = i; bj = j;
                }
            }
            if (bi >= 0) {
                auto &dst = candsT[static_cast<std::size_t>(bi)];
                const auto &src = candsT[static_cast<std::size_t>(bj)];
                dst.pts.insert(dst.pts.end(), src.pts.begin(), src.pts.end());
                std::sort(dst.pts.begin(), dst.pts.end(),
                          [](const FastRowPoint &p1, const FastRowPoint &p2) { return p1.y < p2.y; });
                updateFit(dst);
                candsT.erase(candsT.begin() + bj);
                merged = true;
            }
        }

        // 步骤 3：链级物理品质评分与暗背景微弱激光校验
        std::vector<FastTracklet> valid;
        std::vector<FastTracklet> faintCands;
        valid.reserve(candsT.size());
        for (auto &t : candsT) {
            const int n = static_cast<int>(t.pts.size());
            if (n < cfg.minTrackLen) continue;

            float sx = 0.0f;
            for (int i = 0; i < n; ++i) sx += t.pts[static_cast<std::size_t>(i)].x;
            t.xm = sx / static_cast<float>(n);

            ws.scratchStats.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].peak;
            t.p85Peak = fastPercentileInPlace(ws.scratchStats, 0.85f);

            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].bgMin;
            t.medBgMin = fastPercentileInPlace(ws.scratchStats, 0.5f);
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].bgMax;
            t.medBgMax = fastPercentileInPlace(ws.scratchStats, 0.5f);
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].dog;
            t.medDog = fastPercentileInPlace(ws.scratchStats, 0.5f);
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].fwhm;
            t.medFwhm = fastPercentileInPlace(ws.scratchStats, 0.5f);
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].dogW;
            t.medDogW = fastPercentileInPlace(ws.scratchStats, 0.5f);
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = t.pts[static_cast<std::size_t>(i)].prom;
            t.medProm = fastPercentileInPlace(ws.scratchStats, 0.5f);
            for (int i = 0; i < n; ++i)
                ws.scratchStats[static_cast<std::size_t>(i)] = std::abs(
                    t.pts[static_cast<std::size_t>(i)].x -
                    (t.line.slope * static_cast<float>(t.pts[static_cast<std::size_t>(i)].y) + t.line.intercept));
            t.medResid = fastPercentileInPlace(ws.scratchStats, 0.5f);

            const float ySpan = static_cast<float>(t.y1 - t.y0 + 1);
            const float density = static_cast<float>(n) / std::max(1.0f, ySpan);
            const float narrowness = 1.0f / (1.0f + 0.65f * std::max(0.0f, t.medFwhm - 2.0f) +
                                             0.25f * std::max(0.0f, t.medDogW - 4.0f));
            const float floorClean = 1.0f / (1.0f + 0.035f * std::max(0.0f, t.medBgMin - 18.0f));
            const float linearity = 1.0f / (1.0f + 0.5f * t.medResid);
            const float lengthW = std::pow(std::min(static_cast<float>(n), 380.0f), 0.78f);
            t.quality = lengthW * (t.medDog * 0.65f + t.medProm * 0.35f) * narrowness *
                        floorClean * linearity * (0.4f + 0.6f * density);

            const bool passesSeed =
                (t.p85Peak >= cfg.minSeedPeak) ||
                (n >= 60 && t.p85Peak >= 55.0f && t.medDog >= 18.0f && t.medBgMin <= 22.0f);
            if (passesSeed) {
                if (t.medBgMin > 35.0f && n < 55) continue;
                if (t.medDog < 12.0f && n < 25) continue;
                if (t.medResid > 3.0f && n < 45) continue;
                t.isFaint = false;
                valid.push_back(std::move(t));
            } else if (n >= 22 && t.medBgMax <= 5.0f && t.p85Peak >= 13.0f &&
                       t.medResid <= 2.5f && density >= 0.45f && t.medFwhm <= 9.5f) {
                t.isFaint = true;
                faintCands.push_back(std::move(t));
            }
        }

        if (valid.empty())
            return centers;

        std::sort(valid.begin(), valid.end(), [](const FastTracklet &a, const FastTracklet &b) {
            return a.quality > b.quality;
        });

        if (!faintCands.empty()) {
            float xMinBand = 1e9f;
            float xMaxBand = -1e9f;
            const int lim = std::min<int>(3, static_cast<int>(valid.size()));
            for (int i = 0; i < lim; ++i) {
                if (valid[static_cast<std::size_t>(i)].quality >= 0.15f * valid[0].quality) {
                    for (const auto &p : valid[static_cast<std::size_t>(i)].pts) {
                        if (p.x < xMinBand) xMinBand = p.x;
                        if (p.x > xMaxBand) xMaxBand = p.x;
                    }
                }
            }
            xMinBand -= 220.0f;
            xMaxBand += 220.0f;
            for (auto &ft : faintCands)
                if (ft.xm >= xMinBand && ft.xm <= xMaxBand)
                    valid.push_back(std::move(ft));
        }

        const float primaryFwhm = valid[0].medFwhm;
        const float primaryDogW = valid[0].medDogW;
        const float maxQuality = valid[0].quality;

        // 步骤 4：两级行互斥竞争 + 双侧洁净切线精修、交点桥接与暗尾段延伸
        struct FastSelectedSeg {
            std::vector<FastRowPoint> pts;
            int y0 = 0;
            int y1 = 0;
            FastLineModel topLine;
            FastLineModel botLine;
            bool isStraight = false;
        };

        auto purifySegment = [&](std::vector<FastRowPoint> &&pts) -> FastSelectedSeg {
            std::sort(pts.begin(), pts.end(), [](const FastRowPoint &a, const FastRowPoint &b) {
                return a.y < b.y;
            });
            const int n = static_cast<int>(pts.size());
            ws.scratchStats.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = pts[static_cast<std::size_t>(i)].fwhm;
            const float cleanWLim = std::max(4.5f, fastPercentileInPlace(ws.scratchStats, 0.5f) + 2.0f);
            for (int i = 0; i < n; ++i) ws.scratchStats[static_cast<std::size_t>(i)] = pts[static_cast<std::size_t>(i)].dogW;
            const float cleanDwLim = std::max(6.5f, fastPercentileInPlace(ws.scratchStats, 0.5f) + 2.5f);

            std::vector<FastRowPoint> clean;
            clean.reserve(static_cast<std::size_t>(n));
            for (const auto &p : pts)
                if (p.fwhm <= cleanWLim && p.bgMax <= 24.0f) clean.push_back(p);
            if (static_cast<int>(clean.size()) < std::max(15, n / 5)) {
                clean.clear();
                for (const auto &p : pts)
                    if (p.fwhm <= cleanWLim && p.dogW <= cleanDwLim && p.bgMin <= 35.0f) clean.push_back(p);
                if (static_cast<int>(clean.size()) < std::max(8, n / 4))
                    clean = pts;
            }

            const int nc = static_cast<int>(clean.size());
            const FastLineModel lineAll = fastRobustLineFit(clean, 0, nc, 4);
            FastLineModel topLine = fastRobustLineFit(clean, 0, std::min(nc, 90), 4);
            FastLineModel botLine = fastRobustLineFit(clean, std::max(0, nc - 90), nc, 4);

            ws.scratchStats.resize(static_cast<std::size_t>(nc));
            for (int i = 0; i < nc; ++i)
                ws.scratchStats[static_cast<std::size_t>(i)] = std::abs(
                    clean[static_cast<std::size_t>(i)].x -
                    (lineAll.slope * static_cast<float>(clean[static_cast<std::size_t>(i)].y) +
                     lineAll.intercept));
            const float cleanRes = (nc >= 12) ? fastPercentileInPlace(ws.scratchStats, 0.5f) : 9.9f;
            const bool isStraight = (nc >= 18 && cleanRes < 1.1f);
            if (nc >= 25 && cleanRes < 0.75f) {
                topLine = lineAll;
                botLine = lineAll;
            }

            if (cfg.enableRefinement && isStraight) {
                const int yFirst = pts.front().y;
                const int yLast = pts.back().y;
                for (auto &p : pts) {
                    if (p.fwhm > cleanWLim || p.dogW > cleanDwLim || p.bgMax > 28.0f) {
                        const FastLineModel &lm = (p.y - yFirst < yLast - p.y) ? topLine : botLine;
                        const float pred = lm.slope * static_cast<float>(p.y) + lm.intercept;
                        if (std::abs(p.x - pred) > 1.6f) {
                            const int c0 = std::max(1, static_cast<int>(std::floor(pred - 2.0f)));
                            const int c1 = std::min(W - 2, static_cast<int>(std::ceil(pred + 2.0f)));
                            const auto *row = rectifiedGray.ptr<std::uint8_t>(p.y);
                            std::uint8_t maxG = 0;
                            float bestD = -1e9f;
                            int bestK = -1;
                            for (int k = c0; k <= c1; ++k) {
                                if (row[k] > maxG) maxG = row[k];
                                const float dk = fastLocalTentDog(row, W, k, R);
                                if (dk > bestD) { bestD = dk; bestK = k; }
                            }
                            if (maxG >= 30) {
                                if (bestK >= 0 && bestD > 8.0f) {
                                    float wSum = 0.0f;
                                    float xwSum = 0.0f;
                                    for (int k = std::max(0, bestK - 1); k <= std::min(W - 1, bestK + 1); ++k) {
                                        const float dk = fastLocalTentDog(row, W, k, R);
                                        if (dk > 0.0f) { wSum += dk; xwSum += dk * static_cast<float>(k); }
                                    }
                                    p.x = (wSum > 1e-6f) ? (xwSum / wSum) : static_cast<float>(bestK);
                                } else {
                                    p.x = pred;
                                }
                            }
                        }
                    }
                }
            }
            FastSelectedSeg seg;
            seg.y0 = pts.front().y;
            seg.y1 = pts.back().y;
            seg.pts = std::move(pts);
            seg.topLine = topLine;
            seg.botLine = botLine;
            seg.isStraight = isStraight;
            return seg;
        };

        std::vector<int> rowOwner(static_cast<std::size_t>(H), -1);
        std::vector<FastSelectedSeg> tier1Segs;
        std::vector<int> tier2Indices;

        for (int idx = 0; idx < static_cast<int>(valid.size()); ++idx) {
            const auto &t = valid[static_cast<std::size_t>(idx)];
            const bool primaryLike = (!t.isFaint &&
                                      static_cast<int>(t.pts.size()) >= 45 &&
                                      t.quality >= 0.14f * maxQuality &&
                                      t.medFwhm <= std::max(6.0f, primaryFwhm * 1.9f) &&
                                      t.medDogW <= std::max(9.0f, primaryDogW * 2.0f));
            if (!primaryLike && idx > 0) {
                tier2Indices.push_back(idx);
                continue;
            }
            std::vector<FastRowPoint> freePts;
            freePts.reserve(t.pts.size());
            for (const auto &p : t.pts)
                if (rowOwner[static_cast<std::size_t>(p.y)] == -1) freePts.push_back(p);
            if (1.0f - static_cast<float>(freePts.size()) / static_cast<float>(t.pts.size()) > 0.38f ||
                freePts.size() < 12)
                continue;

            FastSelectedSeg seg = purifySegment(std::move(freePts));
            for (const auto &p : seg.pts) {
                rowOwner[static_cast<std::size_t>(p.y)] = idx;
                rowOut[static_cast<std::size_t>(p.y)] = p;
            }
            tier1Segs.push_back(std::move(seg));
        }

        if (cfg.enableRefinement && tier1Segs.size() >= 2) {
            std::sort(tier1Segs.begin(), tier1Segs.end(),
                      [](const FastSelectedSeg &a, const FastSelectedSeg &b) { return a.y0 < b.y0; });
            for (std::size_t i = 0; i + 1 < tier1Segs.size(); ++i) {
                const auto &a = tier1Segs[i];
                const auto &b = tier1Segs[i + 1];
                const int gap = b.y0 - a.y1 - 1;
                if (gap <= 0 || gap > 340) continue;

                const float sa = a.botLine.slope, ia = a.botLine.intercept;
                const float sb = b.topLine.slope, ib = b.topLine.intercept;
                const float ymid = 0.5f * static_cast<float>(a.y1 + b.y0);
                const bool collinear = std::abs(sa - sb) < 0.12f &&
                                       std::abs((sa * ymid + ia) - (sb * ymid + ib)) < 12.0f;

                bool hasJoin = false;
                float yJoin = ymid;
                if (collinear) {
                    hasJoin = true;
                } else if (std::abs(sa - sb) > 0.045f) {
                    const float yInt = (ib - ia) / (sa - sb);
                    if (yInt >= static_cast<float>(a.y1 - 35) && yInt <= static_cast<float>(b.y0 + 35)) {
                        const float xInt = sa * yInt + ia;
                        if (xInt >= 0.0f && xInt < static_cast<float>(W)) { yJoin = yInt; hasJoin = true; }
                    }
                }
                if (!hasJoin) continue;

                const int yStart = std::min(a.y1 + 1, std::max(a.y0 + 10, static_cast<int>(std::floor(yJoin)) - 5));
                const int yEnd = std::max(b.y0, std::min(b.y1 - 10, static_cast<int>(std::ceil(yJoin)) + 6));
                int brightRows = 0;
                const int totalGapRows = std::max(1, b.y0 - a.y1 - 1);
                std::vector<FastRowPoint> bridgePts;
                bridgePts.reserve(static_cast<std::size_t>(std::max(0, yEnd - yStart + 1)));

                for (int y = yStart; y < yEnd; ++y) {
                    float pred = 0.0f;
                    if (collinear) {
                        const float t = std::clamp(
                            static_cast<float>(y - a.y1) / static_cast<float>(std::max(1, b.y0 - a.y1)),
                            0.0f, 1.0f);
                        pred = (1.0f - t) * (sa * static_cast<float>(y) + ia) +
                               t * (sb * static_cast<float>(y) + ib);
                    } else {
                        pred = (static_cast<float>(y) <= yJoin)
                                   ? (sa * static_cast<float>(y) + ia)
                                   : (sb * static_cast<float>(y) + ib);
                    }
                    const int c0 = std::max(1, static_cast<int>(std::floor(pred - 2.5f)));
                    const int c1 = std::min(W - 2, static_cast<int>(std::ceil(pred + 2.5f)));
                    if (c1 < c0) continue;

                    const auto *row = rectifiedGray.ptr<std::uint8_t>(y);
                    std::uint8_t maxG = 0;
                    float bestD = -1e9f;
                    int bestK = -1;
                    for (int k = c0; k <= c1; ++k) {
                        if (row[k] > maxG) maxG = row[k];
                        const float dk = fastLocalTentDog(row, W, k, R);
                        if (dk > bestD) { bestD = dk; bestK = k; }
                    }
                    if (maxG >= 30) {
                        if (y > a.y1 && y < b.y0) ++brightRows;
                        float xVal = pred;
                        if (bestK >= 0 && bestD > 10.0f && row[bestK] >= 35) {
                            std::uint8_t lbg = 255;
                            std::uint8_t rbg = 255;
                            for (int k = std::max(0, bestK - 12); k <= std::max(0, bestK - 5); ++k)
                                if (row[k] < lbg) lbg = row[k];
                            for (int k = std::min(W - 1, bestK + 5); k <= std::min(W - 1, bestK + 12); ++k)
                                if (row[k] < rbg) rbg = row[k];
                            if (std::max(lbg, rbg) <= 35) {
                                float wSum = 0.0f;
                                float xwSum = 0.0f;
                                for (int k = std::max(0, bestK - 1); k <= std::min(W - 1, bestK + 1); ++k) {
                                    const float dk = fastLocalTentDog(row, W, k, R);
                                    if (dk > 0.0f) { wSum += dk; xwSum += dk * static_cast<float>(k); }
                                }
                                if (wSum > 1e-6f) xVal = xwSum / wSum;
                            }
                        }
                        FastRowPoint bp;
                        bp.y = y; bp.x = xVal; bp.peak = static_cast<float>(maxG);
                        bp.bridged = true; bp.valid = true;
                        bridgePts.push_back(bp);
                    }
                }
                if (brightRows >= 0.75f * static_cast<float>(totalGapRows)) {
                    for (const auto &bp : bridgePts) {
                        rowOwner[static_cast<std::size_t>(bp.y)] = 999999;
                        rowOut[static_cast<std::size_t>(bp.y)] = bp;
                    }
                }
            }
        }

        for (int idx : tier2Indices) {
            const auto &t = valid[static_cast<std::size_t>(idx)];
            std::vector<FastRowPoint> freePts;
            freePts.reserve(t.pts.size());
            for (const auto &p : t.pts)
                if (rowOwner[static_cast<std::size_t>(p.y)] == -1) freePts.push_back(p);
            const int minReq = t.isFaint ? 18 : 10;
            if (1.0f - static_cast<float>(freePts.size()) / static_cast<float>(t.pts.size()) > 0.35f ||
                static_cast<int>(freePts.size()) < minReq)
                continue;
            if (!t.isFaint && freePts.size() < 45 && t.medBgMin > 18.0f)
                continue;
            FastSelectedSeg seg = purifySegment(std::move(freePts));
            for (const auto &p : seg.pts) {
                rowOwner[static_cast<std::size_t>(p.y)] = idx;
                rowOut[static_cast<std::size_t>(p.y)] = p;
            }
        }

        if (cfg.enableRefinement) {
            for (const auto &seg : tier1Segs) {
                if (!seg.isStraight) continue;
                for (int dir : {-1, +1}) {
                    const int yAnchor = (dir < 0) ? seg.y0 : seg.y1;
                    const FastLineModel &lm = (dir < 0) ? seg.topLine : seg.botLine;
                    int misses = 0;
                    for (int step = 1; step < 40; ++step) {
                        const int y = yAnchor + dir * step;
                        if (y < 0 || y >= H || rowOwner[static_cast<std::size_t>(y)] != -1) break;
                        const float pred = lm.slope * static_cast<float>(y) + lm.intercept;
                        const int c0 = std::max(2, static_cast<int>(std::floor(pred - 2.5f)));
                        const int c1 = std::min(W - 3, static_cast<int>(std::ceil(pred + 2.5f)));
                        if (c1 < c0) break;
                        const auto *row = rectifiedGray.ptr<std::uint8_t>(y);
                        float bestD = -1e9f;
                        int bestK = -1;
                        for (int k = c0; k <= c1; ++k) {
                            const float dk = fastLocalTentDog(row, W, k, R);
                            if (dk > bestD) { bestD = dk; bestK = k; }
                        }
                        if (bestK >= 0 && row[bestK] >= 12 && bestD >= 4.5f) {
                            float wSum = 0.0f;
                            float xwSum = 0.0f;
                            for (int k = std::max(0, bestK - 1); k <= std::min(W - 1, bestK + 1); ++k) {
                                const float dk = fastLocalTentDog(row, W, k, R);
                                if (dk > 0.0f) { wSum += dk; xwSum += dk * static_cast<float>(k); }
                            }
                            FastRowPoint tp;
                            tp.y = y;
                            tp.x = (wSum > 1e-6f) ? (xwSum / wSum) : static_cast<float>(bestK);
                            tp.peak = static_cast<float>(row[bestK]);
                            tp.bridged = false;
                            tp.valid = true;
                            rowOwner[static_cast<std::size_t>(y)] = 888888;
                            rowOut[static_cast<std::size_t>(y)] = tp;
                            misses = 0;
                        } else if (++misses >= 3) {
                            break;
                        }
                    }
                }
            }
        }

        for (int y = 0; y < H; ++y) {
            const FastRowPoint &p = rowOut[static_cast<std::size_t>(y)];
            if (p.valid)
                centers[static_cast<std::size_t>(y)] =
                    std::clamp(static_cast<double>(p.x), 0.0, static_cast<double>(W - 1));
        }
        return centers;
    }
};

// 第一版一维窄脊带通竞争法 (FNR-TC v1)：3 抽头平滑 + 25 抽头前缀和带通 + X 交叉分裂 + 双层行级竞争
float fastLocal3TapDog(const std::uint8_t *row, int width, int x, int radius) {
    const float invW = 1.0f / static_cast<float>(2 * radius + 1);
    const int xm1 = std::max(0, x - 1);
    const int xp1 = std::min(width - 1, x + 1);
    const float s = 0.25f * static_cast<float>(row[xm1]) +
                    0.50f * static_cast<float>(row[x]) +
                    0.25f * static_cast<float>(row[xp1]);
    int sum = 0;
    for (int k = -radius; k <= radius; ++k)
        sum += row[std::clamp(x + k, 0, width - 1)];
    return s - static_cast<float>(sum) * invW;
}

class FastNarrowRidgeV1Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v1"; }
    std::string displayName() const override { return "一维窄脊带通竞争法 v1 (基础版·90FPS+)"; }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");

        const int H = rectifiedGray.rows;
        const int W = rectifiedGray.cols;
        std::vector<double> centers(static_cast<std::size_t>(H),
                                    std::numeric_limits<double>::quiet_NaN());
        if (H < 8 || W < 32)
            return centers;

        // 保留 config 参数接口兼容性
        const int minGray = std::clamp(config.grayThreshold > 0 ? std::min(config.grayThreshold, 28) : 28, 12, 80);
        constexpr int boxRadius = 12; // 25-tap box mean
        constexpr float minDog = 8.5f;
        constexpr float maxFwhm = 18.0f;
        constexpr int minSpacing = 5;
        constexpr int maxGap = 5;
        constexpr float maxDxBase = 3.5f;
        constexpr float maxSlopeDiff = 0.28f;
        constexpr float junctionDist = 5.5f;
        constexpr int minTrackLen = 8;
        constexpr float minSeedPeak = 95.0f;

        thread_local FastRidgeWorkspace ws;
        ws.ensure(W, H);
        auto &prefix = ws.prefix;
        auto &smoothRow = ws.smoothRow;
        auto &dogRow = ws.dogRow;
        auto &rowCands = ws.rowCands;
        auto &rowTmp = ws.rowTmp;
        auto &scratch = ws.scratchStats;

        const float invBoxW = 1.0f / static_cast<float>(2 * boxRadius + 1);

        // 阶段 1：逐行 3-tap 平滑 + 25-tap 前缀和带通 + 局部窄脊峰值筛选
        for (int y = 0; y < H; ++y) {
            const std::uint8_t *row = rectifiedGray.ptr<std::uint8_t>(y);
            prefix[0] = 0;
            for (int x = 0; x < W; ++x)
                prefix[static_cast<std::size_t>(x + 1)] = prefix[static_cast<std::size_t>(x)] + row[x];

            smoothRow[0] = static_cast<float>(row[0]);
            for (int x = 1; x < W - 1; ++x) {
                smoothRow[static_cast<std::size_t>(x)] =
                    0.25f * static_cast<float>(row[x - 1]) +
                    0.50f * static_cast<float>(row[x]) +
                    0.25f * static_cast<float>(row[x + 1]);
            }
            smoothRow[static_cast<std::size_t>(W - 1)] = static_cast<float>(row[W - 1]);

            for (int x = 0; x < W; ++x) {
                const int xl = x - boxRadius;
                const int xr = x + boxRadius;
                int sum = 0;
                if (xl >= 0 && xr < W) {
                    sum = prefix[static_cast<std::size_t>(xr + 1)] - prefix[static_cast<std::size_t>(xl)];
                } else {
                    const int cl = std::max(0, xl);
                    const int cr = std::min(W - 1, xr);
                    sum = prefix[static_cast<std::size_t>(cr + 1)] - prefix[static_cast<std::size_t>(cl)];
                    if (xl < 0)
                        sum += (-xl) * static_cast<int>(row[0]);
                    if (xr >= W)
                        sum += (xr - (W - 1)) * static_cast<int>(row[W - 1]);
                }
                dogRow[static_cast<std::size_t>(x)] =
                    smoothRow[static_cast<std::size_t>(x)] - static_cast<float>(sum) * invBoxW;
            }

            rowTmp.clear();
            for (int x = 3; x < W - 3; ++x) {
                if (row[x] < minGray)
                    continue;
                const float dv = dogRow[static_cast<std::size_t>(x)];
                if (dv < minDog)
                    continue;
                if (dv < dogRow[static_cast<std::size_t>(x - 1)] ||
                    dv <= dogRow[static_cast<std::size_t>(x + 1)])
                    continue;

                const int x0 = std::max(0, x - 3);
                const int x1 = std::min(W - 1, x + 3);
                bool isLocalMax = true;
                for (int k = x0; k <= x1; ++k) {
                    if (dogRow[static_cast<std::size_t>(k)] > dv) {
                        isLocalMax = false;
                        break;
                    }
                }
                if (!isLocalMax)
                    continue;

                const float pv = static_cast<float>(row[x]);
                const float sv = smoothRow[static_cast<std::size_t>(x)];

                const int l0 = std::max(0, x - 15);
                const int l1 = std::max(1, x - 4);
                const int r0 = std::min(W - 1, x + 5);
                const int r1 = std::min(W, x + 16);
                std::uint8_t lbgU = 255;
                for (int k = l0; k < l1; ++k)
                    lbgU = std::min(lbgU, row[k]);
                std::uint8_t rbgU = 255;
                for (int k = r0; k < r1; ++k)
                    rbgU = std::min(rbgU, row[k]);

                const float lbg = static_cast<float>(lbgU);
                const float rbg = static_cast<float>(rbgU);
                const float bgMin = std::min(lbg, rbg);
                const float bgAvg = 0.5f * (lbg + rbg);
                const float bgMax = std::max(lbg, rbg);

                if (bgMin > 120.0f && dv < 35.0f)
                    continue;
                const float prom = sv - bgAvg;
                if (prom < 12.0f)
                    continue;

                const float baseLvl = std::min(bgAvg, pv - 10.0f);
                const float half = baseLvl + 0.5f * (pv - baseLvl);
                int lx = x;
                while (lx > 0 && static_cast<float>(row[lx - 1]) >= half && (x - lx) < 28)
                    --lx;
                int rx = x;
                while (rx < W - 1 && static_cast<float>(row[rx + 1]) >= half && (rx - x) < 28)
                    ++rx;
                const float fwhm = static_cast<float>(rx - lx + 1);
                if (fwhm > maxFwhm)
                    continue;

                if (row[x] >= 250) {
                    int ls = x;
                    while (ls > 0 && row[ls - 1] >= 250 && (x - ls) < 28)
                        --ls;
                    int rs = x;
                    while (rs < W - 1 && row[rs + 1] >= 250 && (rs - x) < 28)
                        ++rs;
                    if (rs - ls + 1 > 22)
                        continue;
                }

                const float thrW = std::max(30.0f, bgMin + 22.0f);
                int lw = x;
                while (lw > 0 && static_cast<float>(row[lw - 1]) >= thrW && (x - lw) < 40)
                    --lw;
                int rw = x;
                while (rw < W - 1 && static_cast<float>(row[rw + 1]) >= thrW && (rw - x) < 40)
                    ++rw;
                const float runW = static_cast<float>(rw - lw + 1);

                const int rad = std::min(4, std::max(2, static_cast<int>(fwhm * 0.5f) + 1));
                const int cx0 = std::max(0, x - rad);
                const int cx1 = std::min(W - 1, x + rad);
                double wsum = 0.0;
                double csum = 0.0;
                for (int k = cx0; k <= cx1; ++k) {
                    const double wk = std::max(0.0, static_cast<double>(dogRow[static_cast<std::size_t>(k)]));
                    wsum += wk;
                    csum += wk * static_cast<double>(k);
                }
                const float xSub = (wsum > 1e-6) ? static_cast<float>(csum / wsum) : static_cast<float>(x);

                const float glarePen = 1.0f / (1.0f + 0.015f * std::max(0.0f, bgMin - 25.0f));
                const float score = (dv * 0.7f + prom * 0.3f) * glarePen /
                                    (1.0f + 0.35f * std::max(0.0f, fwhm - 2.0f));

                FastRowPoint pt;
                pt.y = y;
                pt.x = xSub;
                pt.peak = pv;
                pt.dog = dv;
                pt.prom = prom;
                pt.fwhm = fwhm;
                pt.runW = runW;
                pt.bgMin = bgMin;
                pt.bgMax = bgMax;
                pt.score = score;
                pt.valid = true;
                rowTmp.push_back(pt);
            }

            auto &kept = rowCands[static_cast<std::size_t>(y)];
            if (rowTmp.size() <= 1) {
                kept = rowTmp;
            } else {
                std::sort(rowTmp.begin(), rowTmp.end(),
                          [](const FastRowPoint &a, const FastRowPoint &b) { return a.score > b.score; });
                for (const FastRowPoint &c : rowTmp) {
                    bool tooClose = false;
                    for (const FastRowPoint &k : kept) {
                        if (std::abs(c.x - k.x) < static_cast<float>(minSpacing)) {
                            tooClose = true;
                            break;
                        }
                    }
                    if (!tooClose)
                        kept.push_back(c);
                }
                std::sort(kept.begin(), kept.end(),
                          [](const FastRowPoint &a, const FastRowPoint &b) { return a.x < b.x; });
            }
        }

        // 阶段 2：轨迹段追踪 + X 交叉分裂
        struct TrackV1 {
            int id = 0;
            std::vector<FastRowPoint> pts;
            int lastY = 0;
            float lastX = 0.0f;
            float slope = 0.0f;
            bool hasSlope = false;

            int y0 = 0;
            int y1 = 0;
            FastLineModel line;
            float p85Peak = 0.0f;
            float medFwhm = 0.0f;
            float medRunW = 0.0f;
            float medDog = 0.0f;
            float medProm = 0.0f;
            float medBgMin = 0.0f;
            float medResid = 0.0f;
            float quality = 0.0f;

            float predictX(int y) const {
                const float dy = static_cast<float>(y - lastY);
                return lastX + (hasSlope ? slope * dy : 0.0f);
            }

            void add(const FastRowPoint &pt) {
                pts.push_back(pt);
                lastY = pt.y;
                lastX = pt.x;
                const int n = static_cast<int>(pts.size());
                if (n >= 3) {
                    const int start = std::max(0, n - 18);
                    const int cnt = n - start;
                    float sy = 0.0f, sx = 0.0f;
                    for (int i = start; i < n; ++i) {
                        sy += static_cast<float>(pts[static_cast<std::size_t>(i)].y);
                        sx += pts[static_cast<std::size_t>(i)].x;
                    }
                    const float ym = sy / static_cast<float>(cnt);
                    const float xm = sx / static_cast<float>(cnt);
                    float num = 0.0f, den = 0.0f;
                    for (int i = start; i < n; ++i) {
                        const float dy = static_cast<float>(pts[static_cast<std::size_t>(i)].y) - ym;
                        num += dy * (pts[static_cast<std::size_t>(i)].x - xm);
                        den += dy * dy;
                    }
                    if (den > 1e-6f) {
                        slope = num / den;
                        hasSlope = true;
                    }
                }
            }
        };

        std::vector<TrackV1> active;
        std::vector<TrackV1> finished;
        active.reserve(32);
        finished.reserve(256);
        int nextId = 0;

        struct PairMatch {
            float cost;
            int ti;
            int ci;
        };
        std::vector<PairMatch> pairs;
        std::vector<float> preds;
        std::vector<int> candTrackCnt;
        std::vector<int> trackCandCnt;
        std::vector<std::uint8_t> splitTracks;
        std::vector<std::uint8_t> usedT;
        std::vector<std::uint8_t> usedC;

        for (int y = 0; y < H; ++y) {
            std::size_t writeIdx = 0;
            for (std::size_t i = 0; i < active.size(); ++i) {
                if (y - active[i].lastY > maxGap) {
                    finished.push_back(std::move(active[i]));
                } else {
                    if (writeIdx != i)
                        active[writeIdx] = std::move(active[i]);
                    ++writeIdx;
                }
            }
            active.resize(writeIdx);

            const auto &cands = rowCands[static_cast<std::size_t>(y)];
            if (cands.empty())
                continue;

            const int nA = static_cast<int>(active.size());
            const int nC = static_cast<int>(cands.size());
            preds.resize(static_cast<std::size_t>(nA));
            for (int ti = 0; ti < nA; ++ti)
                preds[static_cast<std::size_t>(ti)] = active[static_cast<std::size_t>(ti)].predictX(y);

            candTrackCnt.assign(static_cast<std::size_t>(nC), 0);
            trackCandCnt.assign(static_cast<std::size_t>(nA), 0);
            pairs.clear();

            for (int ti = 0; ti < nA; ++ti) {
                const auto &tr = active[static_cast<std::size_t>(ti)];
                const float dy = static_cast<float>(y - tr.lastY);
                const float pred = preds[static_cast<std::size_t>(ti)];
                const float gate = maxDxBase + (tr.hasSlope ? 1.2f : 1.8f) * dy;
                for (int ci = 0; ci < nC; ++ci) {
                    const auto &c = cands[static_cast<std::size_t>(ci)];
                    const float dist = std::abs(c.x - pred);
                    if (dist <= gate) {
                        const float instSlope = (c.x - tr.lastX) / dy;
                        if (std::abs(instSlope) <= 3.5f) {
                            const bool slopeBad =
                                tr.hasSlope && tr.pts.size() >= 6 &&
                                std::abs(instSlope - tr.slope) > maxSlopeDiff + 1.2f / dy;
                            if (!slopeBad) {
                                const float cost = dist + 0.15f * std::abs(c.fwhm - tr.pts.back().fwhm);
                                pairs.push_back({cost, ti, ci});
                            }
                        }
                    }
                    if (dist <= junctionDist && tr.pts.size() >= 8) {
                        ++candTrackCnt[static_cast<std::size_t>(ci)];
                        ++trackCandCnt[static_cast<std::size_t>(ti)];
                    }
                }
            }

            splitTracks.assign(static_cast<std::size_t>(nA), 0);
            bool anySplit = false;
            for (int ti = 0; ti < nA; ++ti) {
                if (trackCandCnt[static_cast<std::size_t>(ti)] >= 2) {
                    splitTracks[static_cast<std::size_t>(ti)] = 1;
                    anySplit = true;
                }
            }
            for (int ci = 0; ci < nC; ++ci) {
                if (candTrackCnt[static_cast<std::size_t>(ci)] >= 2) {
                    for (int ti = 0; ti < nA; ++ti) {
                        if (active[static_cast<std::size_t>(ti)].pts.size() >= 8 &&
                            std::abs(cands[static_cast<std::size_t>(ci)].x -
                                     preds[static_cast<std::size_t>(ti)]) <= junctionDist) {
                            splitTracks[static_cast<std::size_t>(ti)] = 1;
                            anySplit = true;
                        }
                    }
                }
            }
            for (int i = 0; i < nA; ++i) {
                if (active[static_cast<std::size_t>(i)].pts.size() < 8)
                    continue;
                for (int j = i + 1; j < nA; ++j) {
                    if (active[static_cast<std::size_t>(j)].pts.size() < 8)
                        continue;
                    if (std::abs(preds[static_cast<std::size_t>(i)] -
                                 preds[static_cast<std::size_t>(j)]) < 5.0f) {
                        splitTracks[static_cast<std::size_t>(i)] = 1;
                        splitTracks[static_cast<std::size_t>(j)] = 1;
                        anySplit = true;
                    }
                }
            }

            if (anySplit) {
                for (int ti = 0; ti < nA; ++ti) {
                    if (splitTracks[static_cast<std::size_t>(ti)])
                        finished.push_back(active[static_cast<std::size_t>(ti)]);
                }
            }

            std::sort(pairs.begin(), pairs.end(),
                      [](const PairMatch &a, const PairMatch &b) { return a.cost < b.cost; });
            usedT = splitTracks;
            usedC.assign(static_cast<std::size_t>(nC), 0);
            for (const auto &pm : pairs) {
                if (usedT[static_cast<std::size_t>(pm.ti)] || usedC[static_cast<std::size_t>(pm.ci)])
                    continue;
                usedT[static_cast<std::size_t>(pm.ti)] = 1;
                usedC[static_cast<std::size_t>(pm.ci)] = 1;
                active[static_cast<std::size_t>(pm.ti)].add(cands[static_cast<std::size_t>(pm.ci)]);
            }

            if (anySplit) {
                std::size_t wIdx = 0;
                for (int ti = 0; ti < nA; ++ti) {
                    if (!splitTracks[static_cast<std::size_t>(ti)]) {
                        if (wIdx != static_cast<std::size_t>(ti))
                            active[wIdx] = std::move(active[static_cast<std::size_t>(ti)]);
                        ++wIdx;
                    }
                }
                active.resize(wIdx);
            }

            for (int ci = 0; ci < nC; ++ci) {
                if (!usedC[static_cast<std::size_t>(ci)]) {
                    TrackV1 tr;
                    tr.id = nextId++;
                    tr.add(cands[static_cast<std::size_t>(ci)]);
                    active.push_back(std::move(tr));
                }
            }
        }
        for (auto &tr : active)
            finished.push_back(std::move(tr));

        // 阶段 3：非交叉共线合并
        std::vector<TrackV1> mergedList;
        mergedList.reserve(finished.size());
        for (auto &tr : finished) {
            if (tr.pts.size() >= 5)
                mergedList.push_back(std::move(tr));
        }
        std::sort(mergedList.begin(), mergedList.end(),
                  [](const TrackV1 &a, const TrackV1 &b) { return a.pts.front().y < b.pts.front().y; });

        struct MergeInfo {
            int y0, y1;
            float x0, x1;
            FastLineModel line;
            float medFwhm;
        };
        bool didMerge = true;
        while (didMerge && mergedList.size() > 1) {
            didMerge = false;
            std::vector<MergeInfo> infos(mergedList.size());
            for (std::size_t i = 0; i < mergedList.size(); ++i) {
                const auto &pts = mergedList[i].pts;
                infos[i].y0 = pts.front().y;
                infos[i].y1 = pts.back().y;
                infos[i].x0 = pts.front().x;
                infos[i].x1 = pts.back().x;
                infos[i].line = fastRobustLineFit(pts, 0, static_cast<int>(pts.size()), 3);
                scratch.clear();
                for (const auto &p : pts)
                    scratch.push_back(p.fwhm);
                infos[i].medFwhm = fastPercentileInPlace(scratch, 0.5f);
            }

            int bestI = -1, bestJ = -1;
            float bestErr = 1e9f;
            for (std::size_t i = 0; i < mergedList.size(); ++i) {
                for (std::size_t j = i + 1; j < mergedList.size(); ++j) {
                    const int gap = infos[j].y0 - infos[i].y1;
                    if (gap <= 0 || gap > 45)
                        continue;
                    if (std::abs(infos[i].line.slope - infos[j].line.slope) > 0.12f)
                        continue;
                    const float predB0 = infos[i].line.slope * static_cast<float>(infos[j].y0) + infos[i].line.intercept;
                    const float predA1 = infos[j].line.slope * static_cast<float>(infos[i].y1) + infos[j].line.intercept;
                    const float err = 0.5f * (std::abs(predB0 - infos[j].x0) + std::abs(predA1 - infos[i].x1));
                    if (err > 4.5f || err >= bestErr)
                        continue;

                    bool hasJunction = false;
                    for (std::size_t k = 0; k < mergedList.size(); ++k) {
                        if (k == i || k == j)
                            continue;
                        if (infos[k].y1 < infos[i].y1 - 12 || infos[k].y0 > infos[j].y0 + 12)
                            continue;
                        const float ym = std::clamp(0.5f * static_cast<float>(infos[i].y1 + infos[j].y0),
                                                    static_cast<float>(infos[k].y0),
                                                    static_cast<float>(infos[k].y1));
                        const float xk = infos[k].line.slope * ym + infos[k].line.intercept;
                        const float xc = 0.5f * ((infos[i].line.slope * ym + infos[i].line.intercept) +
                                                 (infos[j].line.slope * ym + infos[j].line.intercept));
                        if (std::abs(xk - xc) < 22.0f) {
                            hasJunction = true;
                            break;
                        }
                    }
                    if (hasJunction)
                        continue;

                    if (std::abs(infos[i].medFwhm - infos[j].medFwhm) <= 4.0f) {
                        bestErr = err;
                        bestI = static_cast<int>(i);
                        bestJ = static_cast<int>(j);
                    }
                }
            }

            if (bestI >= 0) {
                auto &dst = mergedList[static_cast<std::size_t>(bestI)].pts;
                const auto &src = mergedList[static_cast<std::size_t>(bestJ)].pts;
                dst.insert(dst.end(), src.begin(), src.end());
                std::sort(dst.begin(), dst.end(),
                          [](const FastRowPoint &a, const FastRowPoint &b) { return a.y < b.y; });
                mergedList[static_cast<std::size_t>(bestI)].lastY = dst.back().y;
                mergedList[static_cast<std::size_t>(bestI)].lastX = dst.back().x;
                mergedList.erase(mergedList.begin() + bestJ);
                didMerge = true;
            }
        }

        // 阶段 4：计算轨迹段质量评分
        std::vector<TrackV1> valid;
        valid.reserve(mergedList.size());
        for (auto &tr : mergedList) {
            const int n = static_cast<int>(tr.pts.size());
            if (n < minTrackLen)
                continue;

            auto computeStat = [&](auto getter, float q) {
                scratch.clear();
                scratch.reserve(tr.pts.size());
                for (const auto &p : tr.pts)
                    scratch.push_back(getter(p));
                return fastPercentileInPlace(scratch, q);
            };

            const float p85Peak = computeStat([](const FastRowPoint &p) { return p.peak; }, 0.85f);
            const float medFwhm = computeStat([](const FastRowPoint &p) { return p.fwhm; }, 0.5f);
            const float medRunW = computeStat([](const FastRowPoint &p) { return p.runW; }, 0.5f);
            const float medDog = computeStat([](const FastRowPoint &p) { return p.dog; }, 0.5f);
            const float medProm = computeStat([](const FastRowPoint &p) { return p.prom; }, 0.5f);
            const float medBgMin = computeStat([](const FastRowPoint &p) { return p.bgMin; }, 0.5f);
            const float ySpan = static_cast<float>(tr.pts.back().y - tr.pts.front().y + 1);
            const float density = static_cast<float>(n) / std::max(1.0f, ySpan);

            if (p85Peak < minSeedPeak)
                continue;
            if (medBgMin > 35.0f && n < 55)
                continue;
            if (medDog < 13.0f && n < 25)
                continue;

            const FastLineModel line = fastRobustLineFit(tr.pts, 0, n, 3);
            scratch.clear();
            for (const auto &p : tr.pts)
                scratch.push_back(std::abs(p.x - (line.slope * static_cast<float>(p.y) + line.intercept)));
            const float medResid = fastPercentileInPlace(scratch, 0.5f);
            if (medResid > 3.0f && n < 45)
                continue;

            const float narrowness = 1.0f / (1.0f + 0.65f * std::max(0.0f, medFwhm - 2.0f) +
                                             0.15f * std::max(0.0f, medRunW - 4.0f));
            const float floorClean = 1.0f / (1.0f + 0.035f * std::max(0.0f, medBgMin - 18.0f));
            const float linearity = 1.0f / (1.0f + 0.5f * medResid);
            const float lengthW = std::pow(std::min(static_cast<float>(n), 360.0f), 0.78f);
            const float quality = lengthW * (medDog * 0.65f + medProm * 0.35f) *
                                  narrowness * floorClean * linearity * (0.4f + 0.6f * density);

            tr.y0 = tr.pts.front().y;
            tr.y1 = tr.pts.back().y;
            tr.line = line;
            tr.p85Peak = p85Peak;
            tr.medFwhm = medFwhm;
            tr.medRunW = medRunW;
            tr.medDog = medDog;
            tr.medProm = medProm;
            tr.medBgMin = medBgMin;
            tr.medResid = medResid;
            tr.quality = quality;
            valid.push_back(std::move(tr));
        }

        if (valid.empty())
            return centers;

        std::sort(valid.begin(), valid.end(),
                  [](const TrackV1 &a, const TrackV1 &b) { return a.quality > b.quality; });

        // 阶段 5：双层行级互斥竞争 + 端头提纯 + 亮反光/折角桥接
        std::vector<int> rowOwner(static_cast<std::size_t>(H), -1);
        std::vector<FastRowPoint> rowOut(static_cast<std::size_t>(H));

        const float primaryFwhm = valid.front().medFwhm;
        const float primaryRunW = valid.front().medRunW;
        const float maxQuality = valid.front().quality;

        struct SelectedSegV1 {
            int y0 = 0;
            int y1 = 0;
            FastLineModel topLine;
            FastLineModel botLine;
            std::vector<FastRowPoint> pts;
        };

        auto refineAtRow = [&](int y, float pred, float halfWin) -> float {
            const std::uint8_t *row = rectifiedGray.ptr<std::uint8_t>(y);
            const int c0 = std::max(1, static_cast<int>(std::floor(pred - halfWin)));
            const int c1 = std::min(W - 2, static_cast<int>(std::ceil(pred + halfWin)));
            if (c1 < c0)
                return pred;
            int maxG = 0;
            int bestX = c0;
            float bestD = -1e9f;
            for (int x = c0; x <= c1; ++x) {
                if (row[x] > maxG)
                    maxG = row[x];
                const float d = fastLocal3TapDog(row, W, x, boxRadius);
                if (d > bestD) {
                    bestD = d;
                    bestX = x;
                }
            }
            if (maxG < 35)
                return pred;
            if (bestD > 8.0f && row[bestX] >= 35) {
                const int w0 = std::max(0, bestX - 1);
                const int w1 = std::min(W - 1, bestX + 1);
                double wsum = 0.0, csum = 0.0;
                for (int x = w0; x <= w1; ++x) {
                    const double d = std::max(0.0, static_cast<double>(fastLocal3TapDog(row, W, x, boxRadius)));
                    wsum += d;
                    csum += d * static_cast<double>(x);
                }
                return (wsum > 1e-6) ? static_cast<float>(csum / wsum) : static_cast<float>(bestX);
            }
            return pred;
        };

        auto purifySegment = [&](const std::vector<FastRowPoint> &ptsIn) -> SelectedSegV1 {
            std::vector<FastRowPoint> ptsSorted = ptsIn;
            std::sort(ptsSorted.begin(), ptsSorted.end(),
                      [](const FastRowPoint &a, const FastRowPoint &b) { return a.y < b.y; });

            scratch.clear();
            for (const auto &p : ptsSorted)
                scratch.push_back(p.fwhm);
            const float cleanWLim = std::max(5.0f, fastPercentileInPlace(scratch, 0.5f) + 2.5f);

            scratch.clear();
            for (const auto &p : ptsSorted)
                scratch.push_back(p.runW);
            const float cleanRwLim = std::max(10.0f, fastPercentileInPlace(scratch, 0.5f) + 4.0f);

            std::vector<FastRowPoint> clean;
            clean.reserve(ptsSorted.size());
            for (const auto &p : ptsSorted) {
                if (p.fwhm <= cleanWLim && p.runW <= cleanRwLim && p.bgMin <= 35.0f)
                    clean.push_back(p);
            }
            if (static_cast<int>(clean.size()) < std::max(8, static_cast<int>(ptsSorted.size()) / 4))
                clean = ptsSorted;

            const int nC = static_cast<int>(clean.size());
            const FastLineModel allLine = fastRobustLineFit(clean, 0, nC, 3);
            const FastLineModel topLine = fastRobustLineFit(clean, 0, std::min(nC, 45), 3);
            const FastLineModel botLine = fastRobustLineFit(clean, std::max(0, nC - 45), nC, 3);

            float cleanRes = 9.9f;
            if (nC >= 10) {
                scratch.clear();
                for (const auto &p : clean)
                    scratch.push_back(std::abs(p.x - (allLine.slope * static_cast<float>(p.y) + allLine.intercept)));
                cleanRes = fastPercentileInPlace(scratch, 0.5f);
            }
            const bool isStraight = (nC >= 20 && cleanRes < 1.2f);

            const int yFirst = ptsSorted.front().y;
            const int yLast = ptsSorted.back().y;
            for (auto &p : ptsSorted) {
                if (isStraight && (p.runW > cleanRwLim || p.fwhm > cleanWLim || p.bgMax > 50.0f)) {
                    const FastLineModel &refLine = (p.y - yFirst < yLast - p.y) ? topLine : botLine;
                    const float pred = refLine.slope * static_cast<float>(p.y) + refLine.intercept;
                    if (std::abs(p.x - pred) > 2.2f)
                        p.x = refineAtRow(p.y, pred, 2.5f);
                }
            }

            SelectedSegV1 seg;
            seg.y0 = yFirst;
            seg.y1 = yLast;
            seg.topLine = topLine;
            seg.botLine = botLine;
            seg.pts = std::move(ptsSorted);
            return seg;
        };

        std::vector<SelectedSegV1> tier1Segs;
        std::vector<int> tier2Indices;

        for (int idx = 0; idx < static_cast<int>(valid.size()); ++idx) {
            const auto &tr = valid[static_cast<std::size_t>(idx)];
            const bool isPrimaryLike =
                static_cast<int>(tr.pts.size()) >= 45 &&
                tr.quality >= 0.145f * maxQuality &&
                tr.medFwhm <= std::max(5.0f, primaryFwhm * 1.9f) &&
                tr.medRunW <= std::max(11.0f, primaryRunW * 2.2f);
            if (!isPrimaryLike && idx > 0) {
                tier2Indices.push_back(idx);
                continue;
            }

            std::vector<FastRowPoint> freePts;
            freePts.reserve(tr.pts.size());
            for (const auto &p : tr.pts) {
                if (rowOwner[static_cast<std::size_t>(p.y)] == -1)
                    freePts.push_back(p);
            }
            const float overlap = 1.0f - static_cast<float>(freePts.size()) / static_cast<float>(tr.pts.size());
            if (overlap > 0.38f || static_cast<int>(freePts.size()) < 12)
                continue;

            SelectedSegV1 seg = purifySegment(freePts);
            for (const auto &p : seg.pts) {
                rowOwner[static_cast<std::size_t>(p.y)] = idx;
                rowOut[static_cast<std::size_t>(p.y)] = p;
            }
            tier1Segs.push_back(std::move(seg));
        }

        // Tier-1 之间验证性桥接
        std::sort(tier1Segs.begin(), tier1Segs.end(),
                  [](const SelectedSegV1 &a, const SelectedSegV1 &b) { return a.y0 < b.y0; });
        for (std::size_t i = 0; i + 1 < tier1Segs.size(); ++i) {
            const auto &a = tier1Segs[i];
            const auto &b = tier1Segs[i + 1];
            const int gap = b.y0 - a.y1 - 1;
            if (gap <= 0 || gap > 280)
                continue;
            const float sa = a.botLine.slope, ia = a.botLine.intercept;
            const float sb = b.topLine.slope, ib = b.topLine.intercept;
            const float ymid = 0.5f * static_cast<float>(a.y1 + b.y0);
            const bool collinear =
                std::abs(sa - sb) < 0.12f &&
                std::abs((sa * ymid + ia) - (sb * ymid + ib)) < 12.0f;

            bool hasJoin = false;
            float yJoin = ymid;
            if (collinear) {
                hasJoin = true;
            } else if (std::abs(sa - sb) > 0.05f) {
                const float yInt = (ib - ia) / (sa - sb);
                if (yInt >= static_cast<float>(a.y1 - 25) && yInt <= static_cast<float>(b.y0 + 25)) {
                    const float xInt = sa * yInt + ia;
                    if (xInt >= 0.0f && xInt < static_cast<float>(W)) {
                        yJoin = yInt;
                        hasJoin = true;
                    }
                }
            }
            if (!hasJoin)
                continue;

            int brightRows = 0;
            std::vector<FastRowPoint> bridgeCands;
            bridgeCands.reserve(static_cast<std::size_t>(gap));
            for (int y = a.y1 + 1; y < b.y0; ++y) {
                float pred = 0.0f;
                if (collinear) {
                    const float t = static_cast<float>(y - a.y1) / static_cast<float>(b.y0 - a.y1);
                    pred = (1.0f - t) * (sa * static_cast<float>(y) + ia) +
                           t * (sb * static_cast<float>(y) + ib);
                } else {
                    pred = (static_cast<float>(y) <= yJoin)
                               ? (sa * static_cast<float>(y) + ia)
                               : (sb * static_cast<float>(y) + ib);
                }
                const int c0 = std::max(1, static_cast<int>(std::floor(pred - 3.0f)));
                const int c1 = std::min(W - 2, static_cast<int>(std::ceil(pred + 3.0f)));
                if (c1 < c0)
                    continue;
                const std::uint8_t *row = rectifiedGray.ptr<std::uint8_t>(y);
                int maxG = 0;
                for (int x = c0; x <= c1; ++x)
                    maxG = std::max(maxG, static_cast<int>(row[x]));
                if (maxG >= 35) {
                    ++brightRows;
                    FastRowPoint bp;
                    bp.y = y;
                    bp.x = refineAtRow(y, pred, 3.0f);
                    bp.bridged = true;
                    bp.valid = true;
                    bridgeCands.push_back(bp);
                }
            }

            if (static_cast<float>(brightRows) >= 0.80f * static_cast<float>(gap)) {
                for (const auto &bp : bridgeCands) {
                    rowOwner[static_cast<std::size_t>(bp.y)] = 999999;
                    rowOut[static_cast<std::size_t>(bp.y)] = bp;
                }
            }
        }

        // Tier-2：补选未占用行中的独立有效激光段
        for (int idx : tier2Indices) {
            const auto &tr = valid[static_cast<std::size_t>(idx)];
            std::vector<FastRowPoint> freePts;
            freePts.reserve(tr.pts.size());
            for (const auto &p : tr.pts) {
                if (rowOwner[static_cast<std::size_t>(p.y)] == -1)
                    freePts.push_back(p);
            }
            const float overlap = 1.0f - static_cast<float>(freePts.size()) / static_cast<float>(tr.pts.size());
            if (overlap > 0.35f || static_cast<int>(freePts.size()) < 10)
                continue;
            if (static_cast<int>(freePts.size()) < 45 && tr.medBgMin > 18.0f)
                continue;

            SelectedSegV1 seg = purifySegment(freePts);
            for (const auto &p : seg.pts) {
                rowOwner[static_cast<std::size_t>(p.y)] = idx;
                rowOut[static_cast<std::size_t>(p.y)] = p;
            }
        }

        for (int y = 0; y < H; ++y) {
            const FastRowPoint &p = rowOut[static_cast<std::size_t>(y)];
            if (p.valid)
                centers[static_cast<std::size_t>(y)] =
                    std::clamp(static_cast<double>(p.x), 0.0, static_cast<double>(W - 1));
        }
        return centers;
    }
};

// ============================================================================
// 第三版双目激光平面协同窄脊竞争法 (FNR-SLPC / v3)
// 针对金属内角焊缝场景中的“离散飞点（视差错配导致 Z 爆炸/悬浮碎点）”与“中段偏移（单目反光翻折/根部耀斑拉偏）”，
// 利用单帧三维激光平面方程 n·P + d = 0（等价于极线平面精确仿射关系 a*uL + b*uR + c*y + k = 0），
// 在左右多候选窄脊与轨迹段层进行双目联合竞选、单侧耀斑反投校正、洁净壁面端头提纯、三维折角桥接与轮廓连续性滤波。
// ============================================================================
struct V3SideData {
    // 扁平化 CSR 存储：每帧零小 vector 分配，消除 Windows 多线程堆锁争抢
    std::vector<FastRowPoint> flatCands;
    std::vector<int> rowOff;      // 长度 H + 1，第 y 行候选区间为 [rowOff[y], rowOff[y+1])
    std::vector<float> flatQual;  // 与 flatCands 一一对应的所属轨迹段最高质量
    std::vector<FastTracklet> tracks;

    void reset(int H) {
        flatCands.clear();
        rowOff.assign(static_cast<std::size_t>(H + 1), 0);
        flatQual.clear();
        tracks.clear();
    }
};

struct V3Plane3D {
    bool valid = false;
    double nx = 1.0;
    double ny = 0.0;
    double nz = 0.0;
    double d = 0.0;
    double sv1 = 0.0;
    double medRes = 999.0;
    int inlierRows = 0;
};

struct V3QParams {
    bool valid = false;
    double q00 = 1.0, q03 = 0.0;
    double q11 = 1.0, q13 = 0.0;
    double q23 = 0.0;
    double q32 = 0.0, q33 = 0.0;
    double minZ = 10.0;
    double maxZ = 2000.0;
};

V3QParams parseV3Q(const cv::Mat &Q) {
    V3QParams qp;
    if (Q.empty() || Q.rows != 4 || Q.cols != 4 || Q.type() != CV_64F)
        return qp;
    qp.q00 = Q.at<double>(0, 0);
    qp.q03 = Q.at<double>(0, 3);
    qp.q11 = Q.at<double>(1, 1);
    qp.q13 = Q.at<double>(1, 3);
    qp.q23 = Q.at<double>(2, 3);
    qp.q32 = Q.at<double>(3, 2);
    qp.q33 = Q.at<double>(3, 3);
    if (!std::isfinite(qp.q23) || !std::isfinite(qp.q32) || std::abs(qp.q32) < 1e-12)
        return qp;
    const double baseline = std::abs(1.0 / qp.q32);
    qp.minZ = std::max(10.0, 0.25 * baseline);
    qp.maxZ = std::max(1200.0, 35.0 * baseline);
    qp.valid = true;
    return qp;
}

bool v3Triangulate(const V3QParams &qp, double uL, double uR, int y, cv::Vec3d &out) {
    const double w = qp.q32 * (uL - uR) + qp.q33;
    if (std::abs(w) < 1e-9)
        return false;
    const double x = (qp.q00 * uL + qp.q03) / w;
    const double yy = (qp.q11 * static_cast<double>(y) + qp.q13) / w;
    const double z = qp.q23 / w;
    if (!std::isfinite(x) || !std::isfinite(yy) || !std::isfinite(z))
        return false;
    if (z < qp.minZ || z > qp.maxZ)
        return false;
    out = cv::Vec3d(x, yy, z);
    return true;
}

bool v3RefineSubpixelNear(const cv::Mat &gray, int y, double predX,
                          double halfWin, int minGray, double &outX) {
    const int W = gray.cols;
    const std::uint8_t *row = gray.ptr<std::uint8_t>(y);
    const int c0 = std::max(1, static_cast<int>(std::floor(predX - halfWin)));
    const int c1 = std::min(W - 2, static_cast<int>(std::ceil(predX + halfWin)));
    if (c1 < c0)
        return false;

    int maxG = 0;
    int bestX = -1;
    float bestD = -1e9f;
    for (int x = c0; x <= c1; ++x) {
        const int gv = static_cast<int>(row[x]);
        if (gv > maxG)
            maxG = gv;
        if (gv >= minGray) {
            const float dv = fastLocalTentDog(row, W, x, 15);
            if (dv > bestD) {
                bestD = dv;
                bestX = x;
            }
        }
    }
    if (maxG < minGray || bestX < 0)
        return false;

    if (bestD >= 6.0f) {
        const int w0 = std::max(0, bestX - 1);
        const int w1 = std::min(W - 1, bestX + 1);
        double wsum = 0.0, csum = 0.0;
        for (int x = w0; x <= w1; ++x) {
            const double wk = std::max(0.0, static_cast<double>(fastLocalTentDog(row, W, x, 15)));
            wsum += wk;
            csum += wk * static_cast<double>(x);
        }
        outX = (wsum > 1e-6) ? (csum / wsum) : static_cast<double>(bestX);
        return true;
    }

    // 饱和平顶光条内部 DoG 响应趋平：若预测位置足够亮则直接锁定在激光平面预测坐标上
    const int pxI = std::clamp(static_cast<int>(std::lround(predX)), 0, W - 1);
    if (static_cast<int>(row[pxI]) >= 120) {
        outX = predX;
        return true;
    }
    return false;
}

void extractV3SideCandidatesAndTracklets(const cv::Mat &gray, const CenterlineConfig &config,
                                         V3SideData &out) {
    const int H = gray.rows;
    const int W = gray.cols;
    out.reset(H);
    if (H < 8 || W < 36)
        return;

    FastRidgeParams params;
    if (config.grayThreshold > 60)
        params.minGray = std::min(160, config.grayThreshold - 20);
    else if (config.grayThreshold < 26 && config.grayThreshold > 0)
        params.minGray = std::max(10, config.grayThreshold);

    thread_local FastRidgeWorkspace ws;
    ws.ensure(W, H);
    std::int32_t *pref = ws.prefix.data();
    float *sRow = ws.smoothRow.data();
    float *dRow = ws.dogRow.data();
    std::uint8_t *blk = ws.blocked.data();
    auto &rowTmp = ws.rowTmp;
    auto &scratch = ws.scratchStats;

    const int R = params.boxRadius;
    const float invBoxW = 1.0f / static_cast<float>(2 * R + 1);
    constexpr float inv9 = 1.0f / 9.0f;
    constexpr float kFaintMinDog = 4.8f;

    out.flatCands.reserve(static_cast<std::size_t>(H) * 3);

    // 阶段 1：与 v2 一致的 L1 驻留无分支内循环 5-tap 三角平滑 + 31-tap 前缀和带通 + 多候选窄脊提取
    for (int y = 0; y < H; ++y) {
        out.rowOff[static_cast<std::size_t>(y)] = static_cast<int>(out.flatCands.size());
        const std::uint8_t *row = gray.ptr<std::uint8_t>(y);

        std::uint8_t rowMax = 0;
        for (int x = 0; x < W; ++x)
            if (row[x] > rowMax) rowMax = row[x];
        if (rowMax < params.minFaintGray)
            continue;

        pref[0] = 0;
        for (int x = 0; x < W; ++x)
            pref[x + 1] = pref[x] + row[x];

        for (int x = 0; x <= R && x < W; ++x) {
            const int xm2 = std::max(0, x - 2);
            const int xm1 = std::max(0, x - 1);
            const int xp1 = std::min(W - 1, x + 1);
            const int xp2 = std::min(W - 1, x + 2);
            const float s = static_cast<float>(row[xm2] + 2 * row[xm1] + 3 * row[x] +
                                               2 * row[xp1] + row[xp2]) * inv9;
            const int sum = (R - x) * row[0] + pref[std::min(W, x + R + 1)];
            sRow[x] = s;
            dRow[x] = s - static_cast<float>(sum) * invBoxW;
        }
        const int xEnd = W - 1 - R;
        for (int x = R + 1; x <= xEnd; ++x) {
            const float s = static_cast<float>(row[x - 2] + 2 * row[x - 1] + 3 * row[x] +
                                               2 * row[x + 1] + row[x + 2]) * inv9;
            const int sum = pref[x + R + 1] - pref[x - R];
            sRow[x] = s;
            dRow[x] = s - static_cast<float>(sum) * invBoxW;
        }
        for (int x = std::max(R + 1, xEnd + 1); x < W; ++x) {
            const int xm2 = std::max(0, x - 2);
            const int xm1 = std::max(0, x - 1);
            const int xp1 = std::min(W - 1, x + 1);
            const int xp2 = std::min(W - 1, x + 2);
            const float s = static_cast<float>(row[xm2] + 2 * row[xm1] + 3 * row[x] +
                                               2 * row[xp1] + row[xp2]) * inv9;
            const int rightPad = (x + R) - (W - 1);
            const int sum = (pref[W] - pref[std::max(0, x - R)]) + rightPad * row[W - 1];
            sRow[x] = s;
            dRow[x] = s - static_cast<float>(sum) * invBoxW;
        }

        rowTmp.clear();
        const bool hasSat = (rowMax >= 248);
        if (hasSat) {
            std::fill(blk, blk + W, std::uint8_t(0));
            for (int x = 3; x < W - 3;) {
                if (row[x] < 248) { ++x; continue; }
                const int ls = x;
                while (x + 1 < W - 3 && row[x + 1] >= 248) ++x;
                const int rs = x++;
                const int satW = rs - ls + 1;
                if (satW >= 3) {
                    const int b0 = std::max(0, ls - 2);
                    const int b1 = std::min(W - 1, rs + 2);
                    for (int k = b0; k <= b1; ++k) blk[k] = 1;

                    if (satW <= params.maxSatWidth) {
                        const int xm = (ls + rs) / 2;
                        const int l0 = std::max(0, ls - 16);
                        const int l1 = std::max(1, ls - 4);
                        const int r0 = std::min(W - 1, rs + 5);
                        const int r1 = std::min(W, rs + 17);
                        std::uint8_t lbgU = 255;
                        for (int k = l0; k < l1; ++k) if (row[k] < lbgU) lbgU = row[k];
                        std::uint8_t rbgU = 255;
                        for (int k = r0; k < r1; ++k) if (row[k] < rbgU) rbgU = row[k];
                        const float lbg = static_cast<float>(lbgU);
                        const float rbg = static_cast<float>(rbgU);
                        const float bgMin = std::min(lbg, rbg);
                        const float bgAvg = 0.5f * (lbg + rbg);
                        const float bgMax = std::max(lbg, rbg);

                        float dv = dRow[xm];
                        for (int k = ls; k <= rs; ++k)
                            if (dRow[k] > dv) dv = dRow[k];

                        const float prom = 255.0f - bgAvg;
                        if (!(bgMin > 135.0f && dv < 35.0f) && prom >= 20.0f && dv >= 12.0f) {
                            const float half = bgAvg + 0.5f * (255.0f - bgAvg);
                            int lx = ls;
                            while (lx > 0 && static_cast<float>(row[lx - 1]) >= half && (ls - lx) < 20) --lx;
                            int rx = rs;
                            while (rx < W - 1 && static_cast<float>(row[rx + 1]) >= half && (rx - rs) < 20) ++rx;
                            const float fwhm = static_cast<float>(rx - lx + 1);
                            if (fwhm <= params.maxFwhm + 6.0f) {
                                int dl = ls;
                                while (dl > 0 && dRow[dl - 1] >= 0.45f * dv && (ls - dl) < 16) --dl;
                                int dr = rs;
                                while (dr < W - 1 && dRow[dr + 1] >= 0.45f * dv && (dr - rs) < 16) ++dr;
                                const float dogW = static_cast<float>(dr - dl + 1);
                                const float xSub = 0.5f * static_cast<float>(ls + rs);
                                const float glarePen = 1.0f / (1.0f + 0.015f * std::max(0.0f, bgMin - 25.0f));
                                const float score =
                                    (dv * 0.7f + prom * 0.3f) * glarePen /
                                    (1.0f + 0.30f * std::max(0.0f, dogW - 4.0f));
                                FastRowPoint pt;
                                pt.y = y;
                                pt.x = xSub;
                                pt.peak = 255.0f;
                                pt.dog = dv;
                                pt.prom = prom;
                                pt.fwhm = fwhm;
                                pt.runW = static_cast<float>(satW);
                                pt.dogW = dogW;
                                pt.bgMin = bgMin;
                                pt.bgMax = bgMax;
                                pt.score = score;
                                pt.valid = true;
                                rowTmp.push_back(pt);
                            }
                        }
                    }
                }
            }
        }

        // 1B：常规窄脊 + 暗背景弱激光 Weber 对比度双模检测
        for (int xi = 3; xi < W - 3; ++xi) {
            if (hasSat && blk[xi])
                continue;
            const int gv = static_cast<int>(row[xi]);
            if (gv < params.minFaintGray)
                continue;
            const float dv = dRow[xi];
            if (dv < kFaintMinDog)
                continue;
            if (dv < dRow[xi - 1] || dv <= dRow[xi + 1])
                continue;

            const int x0 = std::max(0, xi - 3);
            const int x1 = std::min(W - 1, xi + 3);
            bool isLocalMax = true;
            for (int k = x0; k <= x1; ++k) {
                if (dRow[k] > dv) { isLocalMax = false; break; }
            }
            if (!isLocalMax)
                continue;

            const int l0 = std::max(0, xi - 16);
            const int l1 = std::max(1, xi - 4);
            const int r0 = std::min(W - 1, xi + 5);
            const int r1 = std::min(W, xi + 17);
            std::uint8_t lbgU = 255;
            for (int k = l0; k < l1; ++k) if (row[k] < lbgU) lbgU = row[k];
            std::uint8_t rbgU = 255;
            for (int k = r0; k < r1; ++k) if (row[k] < rbgU) rbgU = row[k];
            const float lbg = static_cast<float>(lbgU);
            const float rbg = static_cast<float>(rbgU);
            const float bgMin = std::min(lbg, rbg);
            const float bgAvg = 0.5f * (lbg + rbg);
            const float bgMax = std::max(lbg, rbg);

            const float pv = static_cast<float>(gv);
            const float sv = sRow[xi];
            const float prom = sv - bgAvg;
            const bool normalOk = (gv >= params.minGray && dv >= params.minDog && prom >= 10.5f);
            const bool faintOk = (bgMax <= 5.0f && gv >= params.minFaintGray &&
                                  dv >= kFaintMinDog && prom >= 5.0f &&
                                  (sv / std::max(1.0f, bgAvg + 1.0f)) >= 2.2f);
            if (!normalOk && !faintOk)
                continue;
            if (bgMin > 125.0f && dv < 35.0f)
                continue;

            const float baseLvl = std::min(bgAvg, pv - 6.0f);
            const float half = baseLvl + 0.5f * (pv - baseLvl);
            int lx = xi;
            while (lx > 0 && static_cast<float>(row[lx - 1]) >= half && (xi - lx) < 28) --lx;
            int rx = xi;
            while (rx < W - 1 && static_cast<float>(row[rx + 1]) >= half && (rx - xi) < 28) ++rx;
            const float fwhm = static_cast<float>(rx - lx + 1);
            if (fwhm > params.maxFwhm)
                continue;

            int dl = xi;
            while (dl > 0 && dRow[dl - 1] >= 0.45f * dv && (xi - dl) < 20) --dl;
            int dr = xi;
            while (dr < W - 1 && dRow[dr + 1] >= 0.45f * dv && (dr - xi) < 20) ++dr;
            const float dogW = static_cast<float>(dr - dl + 1);

            const int rad = std::min(4, std::max(2, static_cast<int>(fwhm * 0.5f) + 1));
            const int cx0 = std::max(0, xi - rad);
            const int cx1 = std::min(W - 1, xi + rad);
            double wsum = 0.0, csum = 0.0;
            for (int k = cx0; k <= cx1; ++k) {
                const double wk = std::max(0.0, static_cast<double>(dRow[k]));
                wsum += wk;
                csum += wk * static_cast<double>(k);
            }
            const float xSub = (wsum > 1e-6) ? static_cast<float>(csum / wsum) : static_cast<float>(xi);
            const float glarePen = 1.0f / (1.0f + 0.015f * std::max(0.0f, bgMin - 25.0f));
            const float score = (dv * 0.7f + prom * 0.3f) * glarePen /
                                (1.0f + 0.32f * std::max(0.0f, dogW - 3.0f));

            FastRowPoint pt;
            pt.y = y;
            pt.x = xSub;
            pt.peak = pv;
            pt.dog = dv;
            pt.prom = prom;
            pt.fwhm = fwhm;
            pt.runW = 0.0f;
            pt.dogW = dogW;
            pt.bgMin = bgMin;
            pt.bgMax = bgMax;
            pt.score = score;
            pt.valid = true;
            rowTmp.push_back(pt);
        }

        const std::size_t rowBegin = out.flatCands.size();
        if (rowTmp.size() <= 1) {
            if (!rowTmp.empty())
                out.flatCands.push_back(rowTmp[0]);
        } else {
            std::sort(rowTmp.begin(), rowTmp.end(),
                      [](const FastRowPoint &a, const FastRowPoint &b) { return a.score > b.score; });
            for (const FastRowPoint &c : rowTmp) {
                bool tooClose = false;
                for (std::size_t k = rowBegin; k < out.flatCands.size(); ++k) {
                    if (std::abs(c.x - out.flatCands[k].x) < static_cast<float>(params.minSpacing)) {
                        tooClose = true;
                        break;
                    }
                }
                if (!tooClose)
                    out.flatCands.push_back(c);
            }
            std::sort(out.flatCands.begin() + static_cast<std::ptrdiff_t>(rowBegin), out.flatCands.end(),
                      [](const FastRowPoint &a, const FastRowPoint &b) { return a.x < b.x; });
        }
    }
    out.rowOff[static_cast<std::size_t>(H)] = static_cast<int>(out.flatCands.size());

    // 阶段 2：轨迹段追踪 + X 交叉分裂
    std::vector<FastTracklet> active;
    std::vector<FastTracklet> finished;
    active.reserve(32);
    finished.reserve(256);
    int nextId = 0;

    struct PairMatch {
        float cost;
        int ti;
        int ci;
    };
    std::vector<PairMatch> pairs;
    std::vector<float> preds;
    std::vector<int> candTrackCnt;
    std::vector<int> trackCandCnt;
    std::vector<std::uint8_t> splitTracks;
    std::vector<std::uint8_t> usedT;
    std::vector<std::uint8_t> usedC;

    for (int y = 0; y < H; ++y) {
        std::size_t writeIdx = 0;
        for (std::size_t i = 0; i < active.size(); ++i) {
            if (y - active[i].lastY > params.maxTrackGap) {
                finished.push_back(std::move(active[i]));
            } else {
                if (writeIdx != i)
                    active[writeIdx] = std::move(active[i]);
                ++writeIdx;
            }
        }
        active.resize(writeIdx);

        const int rBeg = out.rowOff[static_cast<std::size_t>(y)];
        const int rEnd = out.rowOff[static_cast<std::size_t>(y + 1)];
        const int nC = rEnd - rBeg;
        if (nC <= 0)
            continue;
        const FastRowPoint *cands = out.flatCands.data() + rBeg;

        const int nA = static_cast<int>(active.size());
        preds.resize(static_cast<std::size_t>(nA));
        for (int ti = 0; ti < nA; ++ti)
            preds[static_cast<std::size_t>(ti)] = active[static_cast<std::size_t>(ti)].predictX(y);

        candTrackCnt.assign(static_cast<std::size_t>(nC), 0);
        trackCandCnt.assign(static_cast<std::size_t>(nA), 0);
        pairs.clear();

        for (int ti = 0; ti < nA; ++ti) {
            const FastTracklet &tr = active[static_cast<std::size_t>(ti)];
            const float dy = static_cast<float>(y - tr.lastY);
            const float pred = preds[static_cast<std::size_t>(ti)];
            const float gate = params.maxDxBase + (tr.hasSlope ? 1.1f : 1.7f) * dy;
            for (int ci = 0; ci < nC; ++ci) {
                const FastRowPoint &c = cands[static_cast<std::size_t>(ci)];
                const float dist = std::abs(c.x - pred);
                if (dist <= gate) {
                    const float instSlope = (c.x - tr.lastX) / dy;
                    if (std::abs(instSlope) <= 3.5f) {
                        bool slopeOk = true;
                        if (tr.hasSlope && tr.pts.size() >= 8) {
                            const int nP = static_cast<int>(tr.pts.size());
                            const int refIdx = std::max(0, nP - 8);
                            const float dyRef = static_cast<float>(y - tr.pts[static_cast<std::size_t>(refIdx)].y);
                            const float chordSlope =
                                (c.x - tr.pts[static_cast<std::size_t>(refIdx)].x) / std::max(1.0f, dyRef);
                            if (std::abs(chordSlope - tr.slope) > params.maxChordSlopeDiff + 0.6f / dy)
                                slopeOk = false;
                        }
                        if (slopeOk) {
                            const float cost = dist + 0.12f * std::abs(c.dogW - tr.pts.back().dogW);
                            pairs.push_back({cost, ti, ci});
                        }
                    }
                }
                if (dist <= params.junctionDist && tr.pts.size() >= 8) {
                    ++candTrackCnt[static_cast<std::size_t>(ci)];
                    ++trackCandCnt[static_cast<std::size_t>(ti)];
                }
            }
        }

        splitTracks.assign(static_cast<std::size_t>(nA), 0);
        bool anySplit = false;
        for (int ti = 0; ti < nA; ++ti) {
            if (trackCandCnt[static_cast<std::size_t>(ti)] >= 2) {
                splitTracks[static_cast<std::size_t>(ti)] = 1;
                anySplit = true;
            }
        }
        for (int ci = 0; ci < nC; ++ci) {
            if (candTrackCnt[static_cast<std::size_t>(ci)] >= 2) {
                for (int ti = 0; ti < nA; ++ti) {
                    if (active[static_cast<std::size_t>(ti)].pts.size() >= 8 &&
                        std::abs(cands[static_cast<std::size_t>(ci)].x -
                                 preds[static_cast<std::size_t>(ti)]) <= params.junctionDist) {
                        splitTracks[static_cast<std::size_t>(ti)] = 1;
                        anySplit = true;
                    }
                }
            }
        }
        for (int i = 0; i < nA; ++i) {
            if (active[static_cast<std::size_t>(i)].pts.size() < 8)
                continue;
            for (int j = i + 1; j < nA; ++j) {
                if (active[static_cast<std::size_t>(j)].pts.size() < 8)
                    continue;
                if (std::abs(preds[static_cast<std::size_t>(i)] -
                             preds[static_cast<std::size_t>(j)]) < 5.0f) {
                    splitTracks[static_cast<std::size_t>(i)] = 1;
                    splitTracks[static_cast<std::size_t>(j)] = 1;
                    anySplit = true;
                }
            }
        }

        if (anySplit) {
            for (int ti = 0; ti < nA; ++ti) {
                if (splitTracks[static_cast<std::size_t>(ti)])
                    finished.push_back(active[static_cast<std::size_t>(ti)]);
            }
        }

        std::sort(pairs.begin(), pairs.end(),
                  [](const PairMatch &a, const PairMatch &b) { return a.cost < b.cost; });
        usedT = splitTracks;
        usedC.assign(static_cast<std::size_t>(nC), 0);
        for (const PairMatch &pm : pairs) {
            if (usedT[static_cast<std::size_t>(pm.ti)] || usedC[static_cast<std::size_t>(pm.ci)])
                continue;
            usedT[static_cast<std::size_t>(pm.ti)] = 1;
            usedC[static_cast<std::size_t>(pm.ci)] = 1;
            active[static_cast<std::size_t>(pm.ti)].add(cands[static_cast<std::size_t>(pm.ci)]);
        }

        if (anySplit) {
            std::size_t wIdx = 0;
            for (int ti = 0; ti < nA; ++ti) {
                if (!splitTracks[static_cast<std::size_t>(ti)]) {
                    if (wIdx != static_cast<std::size_t>(ti))
                        active[wIdx] = std::move(active[static_cast<std::size_t>(ti)]);
                    ++wIdx;
                }
            }
            active.resize(wIdx);
        }

        for (int ci = 0; ci < nC; ++ci) {
            if (!usedC[static_cast<std::size_t>(ci)]) {
                FastTracklet tr;
                tr.id = nextId++;
                tr.add(cands[static_cast<std::size_t>(ci)]);
                active.push_back(std::move(tr));
            }
        }
    }
    for (auto &tr : active)
        finished.push_back(std::move(tr));

    // 阶段 3：非交叉共线合并
    std::vector<FastTracklet> mergedList;
    mergedList.reserve(finished.size());
    for (auto &tr : finished) {
        if (tr.pts.size() >= 5)
            mergedList.push_back(std::move(tr));
    }
    std::sort(mergedList.begin(), mergedList.end(),
              [](const FastTracklet &a, const FastTracklet &b) { return a.pts.front().y < b.pts.front().y; });

    struct MergeInfo {
        int y0, y1;
        float x0, x1;
        FastLineModel line;
        float medDogW;
    };
    bool didMerge = true;
    while (didMerge && mergedList.size() > 1) {
        didMerge = false;
        std::vector<MergeInfo> infos(mergedList.size());
        for (std::size_t i = 0; i < mergedList.size(); ++i) {
            const auto &pts = mergedList[i].pts;
            infos[i].y0 = pts.front().y;
            infos[i].y1 = pts.back().y;
            infos[i].x0 = pts.front().x;
            infos[i].x1 = pts.back().x;
            infos[i].line = fastRobustLineFit(pts, 0, static_cast<int>(pts.size()), 4);
            scratch.clear();
            for (const auto &p : pts)
                scratch.push_back(p.dogW);
            infos[i].medDogW = fastPercentileInPlace(scratch, 0.5f);
        }

        int bestI = -1, bestJ = -1;
        float bestErr = 1e9f;
        for (std::size_t i = 0; i < mergedList.size(); ++i) {
            for (std::size_t j = i + 1; j < mergedList.size(); ++j) {
                const int gap = infos[j].y0 - infos[i].y1;
                if (gap <= 0 || gap > 55)
                    continue;
                if (std::abs(infos[i].line.slope - infos[j].line.slope) > 0.14f)
                    continue;
                const float predB0 = infos[i].line.slope * static_cast<float>(infos[j].y0) + infos[i].line.intercept;
                const float predA1 = infos[j].line.slope * static_cast<float>(infos[i].y1) + infos[j].line.intercept;
                const float err = 0.5f * (std::abs(predB0 - infos[j].x0) + std::abs(predA1 - infos[i].x1));
                if (err > 5.0f || err >= bestErr)
                    continue;

                bool hasJunction = false;
                for (std::size_t k = 0; k < mergedList.size(); ++k) {
                    if (k == i || k == j)
                        continue;
                    if (infos[k].y1 < infos[i].y1 - 12 || infos[k].y0 > infos[j].y0 + 12)
                        continue;
                    const float ym = std::clamp(0.5f * static_cast<float>(infos[i].y1 + infos[j].y0),
                                                static_cast<float>(infos[k].y0),
                                                static_cast<float>(infos[k].y1));
                    const float xk = infos[k].line.slope * ym + infos[k].line.intercept;
                    const float xc = 0.5f * ((infos[i].line.slope * ym + infos[i].line.intercept) +
                                             (infos[j].line.slope * ym + infos[j].line.intercept));
                    if (std::abs(xk - xc) < 20.0f) {
                        hasJunction = true;
                        break;
                    }
                }
                if (hasJunction)
                    continue;

                if (std::abs(infos[i].medDogW - infos[j].medDogW) <= 5.0f) {
                    bestErr = err;
                    bestI = static_cast<int>(i);
                    bestJ = static_cast<int>(j);
                }
            }
        }
        if (bestI >= 0) {
            auto &dst = mergedList[static_cast<std::size_t>(bestI)].pts;
            const auto &src = mergedList[static_cast<std::size_t>(bestJ)].pts;
            dst.insert(dst.end(), src.begin(), src.end());
            std::sort(dst.begin(), dst.end(),
                      [](const FastRowPoint &a, const FastRowPoint &b) { return a.y < b.y; });
            mergedList[static_cast<std::size_t>(bestI)].lastY = dst.back().y;
            mergedList[static_cast<std::size_t>(bestI)].lastX = dst.back().x;
            mergedList.erase(mergedList.begin() + bestJ);
            didMerge = true;
        }
    }

    // 阶段 4：轨迹段质量指标评分
    out.tracks.reserve(mergedList.size());
    for (auto &tr : mergedList) {
        const int n = static_cast<int>(tr.pts.size());
        if (n < params.minTrackLen)
            continue;

        auto computeStat = [&](auto getter, float q) {
            scratch.clear();
            scratch.reserve(tr.pts.size());
            for (const auto &p : tr.pts)
                scratch.push_back(getter(p));
            return fastPercentileInPlace(scratch, q);
        };

        const float p85Peak = computeStat([](const FastRowPoint &p) { return p.peak; }, 0.85f);
        const float medFwhm = computeStat([](const FastRowPoint &p) { return p.fwhm; }, 0.5f);
        const float medDogW = computeStat([](const FastRowPoint &p) { return p.dogW; }, 0.5f);
        const float medDog = computeStat([](const FastRowPoint &p) { return p.dog; }, 0.5f);
        const float medProm = computeStat([](const FastRowPoint &p) { return p.prom; }, 0.5f);
        const float medBgMin = computeStat([](const FastRowPoint &p) { return p.bgMin; }, 0.5f);
        const float medBgMax = computeStat([](const FastRowPoint &p) { return p.bgMax; }, 0.5f);
        const float ySpan = static_cast<float>(tr.pts.back().y - tr.pts.front().y + 1);
        const float density = static_cast<float>(n) / std::max(1.0f, ySpan);

        const bool isFaintClean = (medBgMax <= 5.0f && n >= 18 && medDog >= 6.0f && p85Peak >= 14.0f);
        const bool isNormalSeed =
            (p85Peak >= params.minSeedPeak) ||
            (n >= 60 && p85Peak >= 55.0f && medDog >= 18.0f && medBgMin <= 22.0f);
        if (!isNormalSeed && !isFaintClean)
            continue;
        if (medBgMin > 38.0f && n < 55)
            continue;
        if (!isFaintClean && medDog < 12.0f && n < 25)
            continue;

        const FastLineModel line = fastRobustLineFit(tr.pts, 0, n, 4);
        scratch.clear();
        for (const auto &p : tr.pts)
            scratch.push_back(std::abs(p.x - (line.slope * static_cast<float>(p.y) + line.intercept)));
        const float medResid = fastPercentileInPlace(scratch, 0.5f);
        if (medResid > 3.2f && n < 45)
            continue;

        const float narrowness =
            1.0f / (1.0f + 0.45f * std::max(0.0f, medDogW - 4.0f) + 0.18f * std::max(0.0f, medFwhm - 3.0f));
        const float floorClean = 1.0f / (1.0f + 0.032f * std::max(0.0f, medBgMin - 18.0f));
        const float linearity = 1.0f / (1.0f + 0.55f * medResid);
        const float lengthW = std::pow(std::min(static_cast<float>(n), 420.0f), 0.80f);
        const float strength = isFaintClean
                                   ? std::max(medDog * 0.65f + medProm * 0.35f, 18.0f)
                                   : (medDog * 0.65f + medProm * 0.35f);
        const float quality =
            lengthW * strength * narrowness * floorClean * linearity * (0.4f + 0.6f * density);

        tr.y0 = tr.pts.front().y;
        tr.y1 = tr.pts.back().y;
        tr.line = line;
        tr.p85Peak = p85Peak;
        tr.medFwhm = medFwhm;
        tr.medDogW = medDogW;
        tr.medDog = medDog;
        tr.medProm = medProm;
        tr.medBgMin = medBgMin;
        tr.medBgMax = medBgMax;
        tr.medResid = medResid;
        tr.quality = quality;
        tr.isFaint = isFaintClean;
        out.tracks.push_back(std::move(tr));
    }

    std::sort(out.tracks.begin(), out.tracks.end(),
              [](const FastTracklet &a, const FastTracklet &b) { return a.quality > b.quality; });

    // 直接在各侧并行线程内填充扁平化轨迹段归属质量表（零小 vector 分配）
    out.flatQual.assign(out.flatCands.size(), 0.0f);
    for (const auto &tr : out.tracks) {
        for (const auto &pt : tr.pts) {
            const int b = out.rowOff[static_cast<std::size_t>(pt.y)];
            const int e = out.rowOff[static_cast<std::size_t>(pt.y + 1)];
            for (int k = b; k < e; ++k) {
                if (std::abs(out.flatCands[static_cast<std::size_t>(k)].x - pt.x) < 0.05f) {
                    if (tr.quality > out.flatQual[static_cast<std::size_t>(k)])
                        out.flatQual[static_cast<std::size_t>(k)] = tr.quality;
                    break;
                }
            }
        }
    }
}

class FastNarrowRidgeV3Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v3"; }
    std::string displayName() const override { return "双目激光平面协同法 v3 (极净抗反光·90FPS+)"; }

    // 单目调用退化到 v2 提取器（保证单元测试与单目接口兼容）
    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        FastNarrowRidgeExtractor fallback;
        return fallback.extract(rectifiedGray, config);
    }

    StereoCenterlineResult extractStereo(const cv::Mat &leftRectifiedGray,
                                         const cv::Mat &rightRectifiedGray,
                                         const CenterlineConfig &config,
                                         const cv::Mat &Q) const override {
        if (leftRectifiedGray.empty() || leftRectifiedGray.type() != CV_8UC1 ||
            rightRectifiedGray.empty() || rightRectifiedGray.type() != CV_8UC1)
            throw std::invalid_argument("中心线提取输入必须为单通道 8-bit 灰度图 (CV_8UC1)。");
        if (leftRectifiedGray.size() != rightRectifiedGray.size())
            throw std::invalid_argument("左右极线校正图尺寸必须一致。");

        const int H = leftRectifiedGray.rows;
        const int W = leftRectifiedGray.cols;
        const double kNan = std::numeric_limits<double>::quiet_NaN();
        StereoCenterlineResult result;
        result.left.assign(static_cast<std::size_t>(H), kNan);
        result.right.assign(static_cast<std::size_t>(H), kNan);
        if (H < 8 || W < 36)
            return result;

        const V3QParams qp = parseV3Q(Q);
        if (!qp.valid) {
            // 无标定 Q 矩阵时回退双线程并行 v2 单目提取
            FastNarrowRidgeExtractor fallback;
            auto rightFuture = std::async(std::launch::async, [&] {
                return fallback.extract(rightRectifiedGray, config);
            });
            result.left = fallback.extract(leftRectifiedGray, config);
            result.right = rightFuture.get();
            return result;
        }

        // 步骤 1：左右图双线程并行提取多候选窄脊与候选轨迹段（复用 thread_local 扁平化 CSR 缓冲，零逐帧堆锁争抢）
        thread_local V3SideData sideL;
        thread_local V3SideData sideR;
        V3SideData *sideRPtr = &sideR;
        auto rightFuture = std::async(std::launch::async, [&, sideRPtr] {
            extractV3SideCandidatesAndTracklets(rightRectifiedGray, config, *sideRPtr);
        });
        extractV3SideCandidatesAndTracklets(leftRectifiedGray, config, sideL);
        rightFuture.get();

        // 步骤 2：构建双目轨迹段重叠三维样本池，并进行多候选激光平面 RANSAC + 加权协方差精修
        struct PairSample {
            int y = 0;
            cv::Vec3d p3;
            double wNorm = 1.0;
        };
        struct PairGroup {
            double score = 0.0;
            std::vector<int> sampleIndices;
        };

        std::vector<PairSample> samples;
        samples.reserve(2048);
        std::vector<PairGroup> groups;

        const std::size_t topLCount = std::min<std::size_t>(14, sideL.tracks.size());
        const std::size_t topRCount = std::min<std::size_t>(14, sideR.tracks.size());
        std::vector<int> rowMapL(static_cast<std::size_t>(H), -1);

        for (std::size_t ti = 0; ti < topLCount; ++ti) {
            const auto &tl = sideL.tracks[ti];
            for (std::size_t k = 0; k < tl.pts.size(); ++k)
                rowMapL[static_cast<std::size_t>(tl.pts[k].y)] = static_cast<int>(k);

            for (std::size_t tj = 0; tj < topRCount; ++tj) {
                const auto &tr = sideR.tracks[tj];
                std::vector<int> ovIdx;
                ovIdx.reserve(std::min(tl.pts.size(), tr.pts.size()));
                const double baseQ = std::sqrt(static_cast<double>(tl.quality) *
                                               static_cast<double>(tr.quality));

                for (const auto &ptR : tr.pts) {
                    const int idxL = rowMapL[static_cast<std::size_t>(ptR.y)];
                    if (idxL < 0)
                        continue;
                    const auto &ptL = tl.pts[static_cast<std::size_t>(idxL)];
                    cv::Vec3d p3;
                    if (!v3Triangulate(qp, ptL.x, ptR.x, ptR.y, p3))
                        continue;
                    // 对增宽/饱和/高底噪点降权，使洁净窄光条主导激光平面估计
                    const double wL = 1.0 / (1.0 + 0.45 * std::max(0.0, static_cast<double>(ptL.dogW) - 5.0) +
                                             0.05 * std::max(0.0, static_cast<double>(ptL.bgMin) - 15.0) +
                                             0.25 * std::max(0.0, static_cast<double>(ptL.fwhm) - 6.0) +
                                             0.30 * std::max(0.0, static_cast<double>(ptL.runW) - 6.0));
                    const double wR = 1.0 / (1.0 + 0.45 * std::max(0.0, static_cast<double>(ptR.dogW) - 5.0) +
                                             0.05 * std::max(0.0, static_cast<double>(ptR.bgMin) - 15.0) +
                                             0.25 * std::max(0.0, static_cast<double>(ptR.fwhm) - 6.0) +
                                             0.30 * std::max(0.0, static_cast<double>(ptR.runW) - 6.0));
                    const double wNorm = std::sqrt(std::max(1.0, baseQ * wL * wR));
                    ovIdx.push_back(static_cast<int>(samples.size()));
                    samples.push_back({ptR.y, p3, wNorm});
                }

                if (ovIdx.size() >= 12) {
                    PairGroup grp;
                    grp.score = baseQ * static_cast<double>(ovIdx.size());
                    grp.sampleIndices = std::move(ovIdx);
                    groups.push_back(std::move(grp));
                }
            }

            for (const auto &pt : tl.pts)
                rowMapL[static_cast<std::size_t>(pt.y)] = -1;
        }

        // 读取软时间先验（仅在 1 秒内且同分辨率连续扫描时作为平滑加分项，绝不强制锁定旧平面）
        bool hasPrevPlane = false;
        cv::Vec3d prevN(1.0, 0.0, 0.0);
        {
            std::lock_guard<std::mutex> lock(cacheMutex_);
            const auto now = std::chrono::steady_clock::now();
            if (lastPlane_.valid && lastPlane_.width == W && lastPlane_.height == H &&
                std::chrono::duration<double>(now - lastPlane_.stamp).count() < 1.0) {
                hasPrevPlane = true;
                prevN = lastPlane_.n;
            }
        }

        V3Plane3D plane;
        constexpr double kRansacThreshMm = 0.40;
        if (samples.size() >= 20 && !groups.empty()) {
            std::sort(groups.begin(), groups.end(),
                      [](const PairGroup &a, const PairGroup &b) { return a.score > b.score; });
            const std::size_t poolGrpCnt = std::min<std::size_t>(8, groups.size());
            std::vector<int> poolAll;
            for (std::size_t g = 0; g < poolGrpCnt; ++g)
                poolAll.insert(poolAll.end(), groups[g].sampleIndices.begin(), groups[g].sampleIndices.end());

            std::vector<double> rowBestScore(static_cast<std::size_t>(H), 0.0);
            std::vector<int> touchedRows;
            touchedRows.reserve(static_cast<std::size_t>(H));

            // RANSAC 假设评分仅使用均匀子采样（≤ 3000 个样本），最终精修仍使用全部样本，
            // 将评分成本从 O(120 × 数万) 降到 O(120 × 3000)，平面精度不变
            std::vector<int> evalIdx;
            {
                const std::size_t stride = std::max<std::size_t>(1, (samples.size() + 2999) / 3000);
                evalIdx.reserve(samples.size() / stride + 1);
                for (std::size_t k = 0; k < samples.size(); k += stride)
                    evalIdx.push_back(static_cast<int>(k));
            }

            auto evalPlaneCandidate = [&](const cv::Vec3d &nv, double dv) -> double {
                if (nv[0] < 0.55 || std::abs(nv[1]) > 0.40)
                    return -1.0;
                touchedRows.clear();
                for (int ei : evalIdx) {
                    const auto &s = samples[static_cast<std::size_t>(ei)];
                    const double dist = std::abs(nv[0] * s.p3[0] + nv[1] * s.p3[1] + nv[2] * s.p3[2] + dv);
                    if (dist < kRansacThreshMm) {
                        const double sc = s.wNorm * (1.0 - 0.5 * (dist / kRansacThreshMm));
                        const auto ry = static_cast<std::size_t>(s.y);
                        if (rowBestScore[ry] == 0.0)
                            touchedRows.push_back(s.y);
                        if (sc > rowBestScore[ry])
                            rowBestScore[ry] = sc;
                    }
                }
                double total = 0.0;
                for (int y : touchedRows) {
                    total += rowBestScore[static_cast<std::size_t>(y)];
                    rowBestScore[static_cast<std::size_t>(y)] = 0.0;
                }
                // 连续扫描时间先验：若法向与上一帧夹角 < 4°（dot > 0.9975），给予 1.20x 稳定性加权
                if (hasPrevPlane && std::abs(nv.dot(prevN)) > 0.9975)
                    total *= 1.20;
                return total;
            };

            double bestScore = -1.0;
            cv::Vec3d bestN(1.0, 0.0, 0.0);
            double bestD = 0.0;

            // 额外评估 1 个时间先验法向假设（保留 prevN，用当前帧样本中位数估计 d）
            if (hasPrevPlane && !poolAll.empty()) {
                std::vector<double> dVals;
                dVals.reserve(poolAll.size());
                for (int idx : poolAll)
                    dVals.push_back(-prevN.dot(samples[static_cast<std::size_t>(idx)].p3));
                const std::size_t mid = dVals.size() / 2;
                std::nth_element(dVals.begin(), dVals.begin() + static_cast<std::ptrdiff_t>(mid), dVals.end());
                const double dv = dVals[mid];
                const double sc = evalPlaneCandidate(prevN, dv);
                if (sc > bestScore) {
                    bestScore = sc;
                    bestN = prevN;
                    bestD = dv;
                }
            }

            // 确定性 xorshift32 RANSAC（优先跨组采样以覆盖不同壁面，避免单直线退化）
            std::uint32_t rngState = 0x9E3779B9u ^ static_cast<std::uint32_t>(samples.size() * 2654435761u);
            auto nextRand = [&]() -> std::uint32_t {
                rngState ^= rngState << 13;
                rngState ^= rngState >> 17;
                rngState ^= rngState << 5;
                return rngState;
            };

            for (int it = 0; it < 120; ++it) {
                int i0 = -1, i1 = -1, i2 = -1;
                if (poolGrpCnt >= 2 && it < 80) {
                    const std::size_t ga = nextRand() % poolGrpCnt;
                    std::size_t gb = nextRand() % (poolGrpCnt - 1);
                    if (gb >= ga)
                        ++gb;
                    const auto &va = groups[ga].sampleIndices;
                    const auto &vb = groups[gb].sampleIndices;
                    if (va.size() < 2 || vb.empty())
                        continue;
                    const std::size_t a0 = nextRand() % va.size();
                    std::size_t a1 = nextRand() % (va.size() - 1);
                    if (a1 >= a0)
                        ++a1;
                    i0 = va[a0];
                    i1 = va[a1];
                    i2 = vb[nextRand() % vb.size()];
                } else {
                    if (poolAll.size() < 3)
                        break;
                    const std::size_t nP = poolAll.size();
                    const std::size_t k0 = nextRand() % nP;
                    const std::size_t k1 = nextRand() % nP;
                    const std::size_t k2 = nextRand() % nP;
                    if (k0 == k1 || k1 == k2 || k0 == k2)
                        continue;
                    i0 = poolAll[k0];
                    i1 = poolAll[k1];
                    i2 = poolAll[k2];
                }

                const cv::Vec3d &p0 = samples[static_cast<std::size_t>(i0)].p3;
                const cv::Vec3d &p1 = samples[static_cast<std::size_t>(i1)].p3;
                const cv::Vec3d &p2 = samples[static_cast<std::size_t>(i2)].p3;
                cv::Vec3d nv = (p1 - p0).cross(p2 - p0);
                const double nm = cv::norm(nv);
                if (nm < 15.0)
                    continue;
                nv *= (1.0 / nm);
                if (nv[0] < 0.0)
                    nv = -nv;
                const double dv = -nv.dot(p0);
                const double sc = evalPlaneCandidate(nv, dv);
                if (sc > bestScore) {
                    bestScore = sc;
                    bestN = nv;
                    bestD = dv;
                }
            }

            // 加权 3x3 协方差特征分解精修激光平面（每行仅取最佳内点一次）
            if (bestScore > 0.0) {
                std::vector<int> rowBestIdx(static_cast<std::size_t>(H), -1);
                std::vector<double> rowBestW(static_cast<std::size_t>(H), 0.0);
                for (int k = 0; k < static_cast<int>(samples.size()); ++k) {
                    const auto &s = samples[static_cast<std::size_t>(k)];
                    const double dist = std::abs(bestN.dot(s.p3) + bestD);
                    if (dist < kRansacThreshMm) {
                        const auto ry = static_cast<std::size_t>(s.y);
                        if (s.wNorm > rowBestW[ry]) {
                            rowBestW[ry] = s.wNorm;
                            rowBestIdx[ry] = k;
                        }
                    }
                }

                double wSum = 0.0;
                cv::Vec3d mu(0.0, 0.0, 0.0);
                int inCnt = 0;
                for (int y = 0; y < H; ++y) {
                    const int k = rowBestIdx[static_cast<std::size_t>(y)];
                    if (k >= 0) {
                        const auto &s = samples[static_cast<std::size_t>(k)];
                        wSum += s.wNorm;
                        mu += s.p3 * s.wNorm;
                        ++inCnt;
                    }
                }
                if (inCnt >= 15 && wSum > 1e-9) {
                    mu *= (1.0 / wSum);
                    cv::Matx33d cov = cv::Matx33d::zeros();
                    for (int y = 0; y < H; ++y) {
                        const int k = rowBestIdx[static_cast<std::size_t>(y)];
                        if (k >= 0) {
                            const auto &s = samples[static_cast<std::size_t>(k)];
                            const cv::Vec3d d3 = s.p3 - mu;
                            const double wn = s.wNorm / wSum;
                            for (int r = 0; r < 3; ++r)
                                for (int c = 0; c < 3; ++c)
                                    cov(r, c) += wn * d3[r] * d3[c];
                        }
                    }
                    cv::Mat evals, evecs;
                    cv::eigen(cv::Mat(cov), evals, evecs);
                    const double sv1 = std::sqrt(std::max(0.0, evals.at<double>(1, 0)));
                    // sv1 > 1.0 mm 保证三维点不共线（防止平面绕单直线自由旋转退化）
                    if (sv1 > 1.0) {
                        cv::Vec3d nv(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
                        const double nm = cv::norm(nv);
                        if (nm > 1e-9) {
                            nv *= (1.0 / nm);
                            if (nv[0] < 0.0)
                                nv = -nv;
                            if (nv[0] >= 0.55 && std::abs(nv[1]) <= 0.40) {
                                plane.valid = true;
                                plane.nx = nv[0];
                                plane.ny = nv[1];
                                plane.nz = nv[2];
                                plane.d = -nv.dot(mu);
                                plane.sv1 = sv1;
                                plane.inlierRows = inCnt;

                                std::vector<float> resVec;
                                resVec.reserve(static_cast<std::size_t>(inCnt));
                                for (int y = 0; y < H; ++y) {
                                    const int k = rowBestIdx[static_cast<std::size_t>(y)];
                                    if (k >= 0) {
                                        const auto &p3 = samples[static_cast<std::size_t>(k)].p3;
                                        resVec.push_back(static_cast<float>(std::abs(nv.dot(p3) + plane.d)));
                                    }
                                }
                                plane.medRes = static_cast<double>(fastPercentileInPlace(resVec, 0.5f));
                            }
                        }
                    }
                }
            }
        }

        // 若场景为纯单一直线（如完全平整的垂直测试平面，sv1 <= 1.0），回退到 v2 并行提取 + 3D 连续性去飞点
        std::vector<cv::Vec3d> outP3(static_cast<std::size_t>(H), cv::Vec3d(0.0, 0.0, 0.0));
        std::vector<std::uint8_t> outValid(static_cast<std::size_t>(H), 0);
        std::vector<std::uint8_t> outClean(static_cast<std::size_t>(H), 0);

        auto build3DSegs = [&]() {
            std::vector<std::vector<int>> segs;
            std::vector<int> cur;
            for (int y = 0; y < H; ++y) {
                if (!outValid[static_cast<std::size_t>(y)])
                    continue;
                if (cur.empty()) {
                    cur.push_back(y);
                } else {
                    const int py = cur.back();
                    const int dy = y - py;
                    const double dist3 = cv::norm(outP3[static_cast<std::size_t>(y)] -
                                                  outP3[static_cast<std::size_t>(py)]);
                    const double dz = std::abs(outP3[static_cast<std::size_t>(y)][2] -
                                               outP3[static_cast<std::size_t>(py)][2]);
                    if (dy <= 6 && dist3 <= 1.8 + 0.35 * static_cast<double>(dy) &&
                        dz <= 1.6 + 0.30 * static_cast<double>(dy)) {
                        cur.push_back(y);
                    } else {
                        segs.push_back(std::move(cur));
                        cur.clear();
                        cur.push_back(y);
                    }
                }
            }
            if (!cur.empty())
                segs.push_back(std::move(cur));
            return segs;
        };

        if (!plane.valid) {
            FastNarrowRidgeExtractor fallback;
            auto rf = std::async(std::launch::async, [&] {
                return fallback.extract(rightRectifiedGray, config);
            });
            auto lFallback = fallback.extract(leftRectifiedGray, config);
            auto rFallback = rf.get();
            for (int y = 0; y < H; ++y) {
                const double xl = lFallback[static_cast<std::size_t>(y)];
                const double xr = rFallback[static_cast<std::size_t>(y)];
                if (!std::isfinite(xl) || !std::isfinite(xr))
                    continue;
                cv::Vec3d p3;
                if (v3Triangulate(qp, xl, xr, y, p3)) {
                    result.left[static_cast<std::size_t>(y)] = xl;
                    result.right[static_cast<std::size_t>(y)] = xr;
                    outP3[static_cast<std::size_t>(y)] = p3;
                    outValid[static_cast<std::size_t>(y)] = 1;
                }
            }
        } else {
            // 更新软时间先验缓存（仅高置信非共线帧更新）
            if (plane.inlierRows >= 60 && plane.sv1 > 2.0 && plane.medRes < 0.20) {
                std::lock_guard<std::mutex> lock(cacheMutex_);
                lastPlane_.valid = true;
                lastPlane_.n = cv::Vec3d(plane.nx, plane.ny, plane.nz);
                lastPlane_.d = plane.d;
                lastPlane_.width = W;
                lastPlane_.height = H;
                lastPlane_.stamp = std::chrono::steady_clock::now();
            }

            // 激光平面在校正图像坐标系下的精确仿射方程: aEq*uL + bEq*uR + cEq*y + kEq = 0
            const double aEq = plane.nx * qp.q00 + plane.d * qp.q32;
            const double bEq = -plane.d * qp.q32;
            const double cEq = plane.ny * qp.q11;
            const double kEq = plane.nx * qp.q03 + plane.ny * qp.q13 + plane.nz * qp.q23 + plane.d * qp.q33;
            constexpr double kPlaneTolMm = 0.40;

            auto planeDist = [&](const cv::Vec3d &p3) -> double {
                return std::abs(plane.nx * p3[0] + plane.ny * p3[1] + plane.nz * p3[2] + plane.d);
            };

            // 步骤 3A：逐行全候选双目在面联合竞选 + 单侧耀斑拉偏反投校正
            for (int y = 0; y < H; ++y) {
                const int lb = sideL.rowOff[static_cast<std::size_t>(y)];
                const int le = sideL.rowOff[static_cast<std::size_t>(y + 1)];
                const int rb = sideR.rowOff[static_cast<std::size_t>(y)];
                const int re = sideR.rowOff[static_cast<std::size_t>(y + 1)];
                if (lb == le || rb == re)
                    continue;

                int bestLi = -1, bestRi = -1;
                double bestSc = -1.0;
                double bestDpl = 999.0;
                cv::Vec3d bestP3(0.0, 0.0, 0.0);

                for (int li = lb; li < le; ++li) {
                    const auto &pL = sideL.flatCands[static_cast<std::size_t>(li)];
                    const double qL = std::max(5.0, static_cast<double>(sideL.flatQual[static_cast<std::size_t>(li)]));
                    const double sharpL =
                        static_cast<double>(pL.score) / (1.0 + 0.30 * std::max(0.0, static_cast<double>(pL.dogW) - 6.0));
                    for (int ri = rb; ri < re; ++ri) {
                        const auto &pR = sideR.flatCands[static_cast<std::size_t>(ri)];
                        cv::Vec3d p3;
                        if (!v3Triangulate(qp, pL.x, pR.x, y, p3))
                            continue;
                        const double dPl = planeDist(p3);
                        if (dPl > kPlaneTolMm)
                            continue;
                        const double qR = std::max(5.0, static_cast<double>(sideR.flatQual[static_cast<std::size_t>(ri)]));
                        const double sharpR =
                            static_cast<double>(pR.score) /
                            (1.0 + 0.30 * std::max(0.0, static_cast<double>(pR.dogW) - 6.0));
                        const double plW = 1.0 / (1.0 + 4.5 * dPl);
                        const double sc = (sharpL + sharpR) *
                                          (1.0 + 0.15 * std::log1p(qL) + 0.15 * std::log1p(qR)) * plW;
                        if (sc > bestSc) {
                            bestSc = sc;
                            bestLi = li;
                            bestRi = ri;
                            bestDpl = dPl;
                            bestP3 = p3;
                        }
                    }
                }

                if (bestLi >= 0) {
                    const auto &pL = sideL.flatCands[static_cast<std::size_t>(bestLi)];
                    const auto &pR = sideR.flatCands[static_cast<std::size_t>(bestRi)];
                    double xL = pL.x;
                    double xR = pR.x;
                    const bool cleanL = (pL.dogW <= 8.0f && pL.bgMin <= 28.0f && pL.fwhm <= 8.0f && pL.runW <= 8.0f);
                    const bool cleanR = (pR.dogW <= 8.0f && pR.bgMin <= 28.0f && pR.fwhm <= 8.0f && pR.runW <= 8.0f);

                    // 单侧耀斑去拉偏：若一侧极窄洁净而另一侧增宽，则用激光平面反投修正增宽侧亚像素中心
                    if (bestDpl > 0.12) {
                        if (cleanL && !cleanR && std::abs(bEq) > 1e-6) {
                            const double predR = -(aEq * xL + cEq * static_cast<double>(y) + kEq) / bEq;
                            double rx = 0.0;
                            if (std::abs(predR - xR) <= 4.0 &&
                                v3RefineSubpixelNear(rightRectifiedGray, y, predR, 1.8, 24, rx)) {
                                cv::Vec3d p3New;
                                if (v3Triangulate(qp, xL, rx, y, p3New) && planeDist(p3New) < bestDpl) {
                                    xR = rx;
                                    bestP3 = p3New;
                                    bestDpl = planeDist(p3New);
                                }
                            }
                        } else if (cleanR && !cleanL && std::abs(aEq) > 1e-6) {
                            const double predL = -(bEq * xR + cEq * static_cast<double>(y) + kEq) / aEq;
                            double lx = 0.0;
                            if (std::abs(predL - xL) <= 4.0 &&
                                v3RefineSubpixelNear(leftRectifiedGray, y, predL, 1.8, 24, lx)) {
                                cv::Vec3d p3New;
                                if (v3Triangulate(qp, lx, xR, y, p3New) && planeDist(p3New) < bestDpl) {
                                    xL = lx;
                                    bestP3 = p3New;
                                    bestDpl = planeDist(p3New);
                                }
                            }
                        }
                    }

                    result.left[static_cast<std::size_t>(y)] = xL;
                    result.right[static_cast<std::size_t>(y)] = xR;
                    outP3[static_cast<std::size_t>(y)] = bestP3;
                    outValid[static_cast<std::size_t>(y)] = 1;
                    outClean[static_cast<std::size_t>(y)] = (cleanL && cleanR && bestDpl < 0.25) ? 1 : 0;
                }
            }

            // 步骤 3B：跨相机激光平面反投补全（找回单侧被强反光/低亮淹没的真实光条）
            for (int y = 0; y < H; ++y) {
                if (outValid[static_cast<std::size_t>(y)])
                    continue;
                bool found = false;
                double bestQ = -1.0;
                double bestXL = 0.0, bestXR = 0.0;
                cv::Vec3d bestP3(0.0, 0.0, 0.0);

                if (std::abs(bEq) > 1e-6) {
                    const int lb = sideL.rowOff[static_cast<std::size_t>(y)];
                    const int le = sideL.rowOff[static_cast<std::size_t>(y + 1)];
                    for (int li = lb; li < le; ++li) {
                        const float qVal = sideL.flatQual[static_cast<std::size_t>(li)];
                        if (qVal < 30.0f)
                            continue;
                        const auto &pL = sideL.flatCands[static_cast<std::size_t>(li)];
                        const double predR = -(aEq * pL.x + cEq * static_cast<double>(y) + kEq) / bEq;
                        double xR = 0.0;
                        if (predR >= 2.0 && predR <= static_cast<double>(W - 3) &&
                            v3RefineSubpixelNear(rightRectifiedGray, y, predR, 1.8, 22, xR)) {
                            cv::Vec3d p3;
                            if (v3Triangulate(qp, pL.x, xR, y, p3) &&
                                planeDist(p3) <= kPlaneTolMm && qVal > bestQ) {
                                bestQ = qVal;
                                bestXL = pL.x;
                                bestXR = xR;
                                bestP3 = p3;
                                found = true;
                            }
                        }
                    }
                }
                if (std::abs(aEq) > 1e-6) {
                    const int rb = sideR.rowOff[static_cast<std::size_t>(y)];
                    const int re = sideR.rowOff[static_cast<std::size_t>(y + 1)];
                    for (int ri = rb; ri < re; ++ri) {
                        const float qVal = sideR.flatQual[static_cast<std::size_t>(ri)];
                        if (qVal < 30.0f)
                            continue;
                        const auto &pR = sideR.flatCands[static_cast<std::size_t>(ri)];
                        const double predL = -(bEq * pR.x + cEq * static_cast<double>(y) + kEq) / aEq;
                        double xL = 0.0;
                        if (predL >= 2.0 && predL <= static_cast<double>(W - 3) &&
                            v3RefineSubpixelNear(leftRectifiedGray, y, predL, 1.8, 22, xL)) {
                            cv::Vec3d p3;
                            if (v3Triangulate(qp, xL, pR.x, y, p3) &&
                                planeDist(p3) <= kPlaneTolMm && qVal > bestQ) {
                                bestQ = qVal;
                                bestXL = xL;
                                bestXR = pR.x;
                                bestP3 = p3;
                                found = true;
                            }
                        }
                    }
                }
                if (found) {
                    result.left[static_cast<std::size_t>(y)] = bestXL;
                    result.right[static_cast<std::size_t>(y)] = bestXR;
                    outP3[static_cast<std::size_t>(y)] = bestP3;
                    outValid[static_cast<std::size_t>(y)] = 1;
                }
            }

            // 步骤 3C：洁净壁面端头提纯 + 双目三维折角验证性桥接（消除角焊缝根部中段偏移与饱和缺口）
            auto fit1DLine = [](const std::vector<int> &ys, const std::vector<double> &xs) -> FastLineModel {
                std::vector<FastRowPoint> tmp;
                tmp.reserve(ys.size());
                for (int y : ys) {
                    FastRowPoint p;
                    p.y = y;
                    p.x = static_cast<float>(xs[static_cast<std::size_t>(y)]);
                    tmp.push_back(p);
                }
                return fastRobustLineFit(tmp, 0, static_cast<int>(tmp.size()), 4);
            };

            auto segs = build3DSegs();
            std::vector<std::vector<int>> majorSegs;
            for (auto &seg : segs) {
                if (seg.size() < 25)
                    continue;
                // 若主壁面洁净段本身高度笔直（双目中位残差 < 0.9 px），则将端头被耀斑增宽拉偏的非洁净行拉回正轨
                std::vector<int> cleanYs;
                cleanYs.reserve(seg.size());
                for (int y : seg) {
                    if (outClean[static_cast<std::size_t>(y)])
                        cleanYs.push_back(y);
                }
                if (cleanYs.size() >= 22) {
                    const FastLineModel lineL = fit1DLine(cleanYs, result.left);
                    const FastLineModel lineR = fit1DLine(cleanYs, result.right);
                    std::vector<float> resL, resR;
                    resL.reserve(cleanYs.size());
                    resR.reserve(cleanYs.size());
                    for (int y : cleanYs) {
                        resL.push_back(static_cast<float>(
                            std::abs(result.left[static_cast<std::size_t>(y)] -
                                     (lineL.slope * static_cast<float>(y) + lineL.intercept))));
                        resR.push_back(static_cast<float>(
                            std::abs(result.right[static_cast<std::size_t>(y)] -
                                     (lineR.slope * static_cast<float>(y) + lineR.intercept))));
                    }
                    const float medL = fastPercentileInPlace(resL, 0.5f);
                    const float medR = fastPercentileInPlace(resR, 0.5f);
                    if (medL < 0.9f && medR < 0.9f) {
                        const int topCnt = std::min<int>(50, static_cast<int>(cleanYs.size()));
                        const std::vector<int> topClean(cleanYs.begin(), cleanYs.begin() + topCnt);
                        const std::vector<int> botClean(cleanYs.end() - topCnt, cleanYs.end());
                        const FastLineModel topL = fit1DLine(topClean, result.left);
                        const FastLineModel botL = fit1DLine(botClean, result.left);
                        const FastLineModel topR = fit1DLine(topClean, result.right);
                        const FastLineModel botR = fit1DLine(botClean, result.right);
                        const int yFirst = seg.front(), yLast = seg.back();
                        for (int y : seg) {
                            if (outClean[static_cast<std::size_t>(y)])
                                continue;
                            const bool nearTop = (y - yFirst) < (yLast - y);
                            const double pL = static_cast<double>(
                                (nearTop ? topL.slope : botL.slope) * static_cast<float>(y) +
                                (nearTop ? topL.intercept : botL.intercept));
                            const double pR = static_cast<double>(
                                (nearTop ? topR.slope : botR.slope) * static_cast<float>(y) +
                                (nearTop ? topR.intercept : botR.intercept));
                            if (std::abs(result.left[static_cast<std::size_t>(y)] - pL) > 1.5 ||
                                std::abs(result.right[static_cast<std::size_t>(y)] - pR) > 1.5) {
                                double xLNew = pL, xRNew = pR;
                                const bool okL = v3RefineSubpixelNear(leftRectifiedGray, y, pL, 1.5, 30, xLNew);
                                const bool okR = v3RefineSubpixelNear(rightRectifiedGray, y, pR, 1.5, 30, xRNew);
                                cv::Vec3d p3New;
                                if (okL && okR && v3Triangulate(qp, xLNew, xRNew, y, p3New) &&
                                    planeDist(p3New) <= kPlaneTolMm) {
                                    result.left[static_cast<std::size_t>(y)] = xLNew;
                                    result.right[static_cast<std::size_t>(y)] = xRNew;
                                    outP3[static_cast<std::size_t>(y)] = p3New;
                                } else if (std::abs(bEq) > 1e-6) {
                                    const double pRon = -(aEq * pL + cEq * static_cast<double>(y) + kEq) / bEq;
                                    const int iL = std::clamp(static_cast<int>(std::lround(pL)), 0, W - 1);
                                    const int iR = std::clamp(static_cast<int>(std::lround(pRon)), 0, W - 1);
                                    if (std::abs(pRon - pR) <= 2.5 &&
                                        leftRectifiedGray.at<std::uint8_t>(y, iL) >= 45 &&
                                        rightRectifiedGray.at<std::uint8_t>(y, iR) >= 45 &&
                                        v3Triangulate(qp, pL, pRon, y, p3New)) {
                                        result.left[static_cast<std::size_t>(y)] = pL;
                                        result.right[static_cast<std::size_t>(y)] = pRon;
                                        outP3[static_cast<std::size_t>(y)] = p3New;
                                    }
                                }
                            }
                        }
                    }
                }
                majorSegs.push_back(std::move(seg));
            }

            // 相邻主壁面之间的验证性折角桥接（要求双目同时有激光亮度且严格落在激光平面内）
            for (std::size_t i = 0; i + 1 < majorSegs.size(); ++i) {
                const auto &sa = majorSegs[i];
                const auto &sb = majorSegs[i + 1];
                const int yEndA = sa.back();
                const int yBegB = sb.front();
                const int gap = yBegB - yEndA - 1;
                if (gap <= 0 || gap > 160)
                    continue;

                auto getCleanSubset = [&](const std::vector<int> &seg, bool fromEnd) {
                    std::vector<int> cl;
                    for (int y : seg) {
                        if (outClean[static_cast<std::size_t>(y)])
                            cl.push_back(y);
                    }
                    if (cl.size() < 12)
                        cl = seg;
                    const int take = std::min<int>(50, static_cast<int>(cl.size()));
                    if (fromEnd)
                        return std::vector<int>(cl.end() - take, cl.end());
                    return std::vector<int>(cl.begin(), cl.begin() + take);
                };

                const auto aSub = getCleanSubset(sa, true);
                const auto bSub = getCleanSubset(sb, false);
                const FastLineModel laL = fit1DLine(aSub, result.left);
                const FastLineModel lbL = fit1DLine(bSub, result.left);
                const FastLineModel laR = fit1DLine(aSub, result.right);
                const FastLineModel lbR = fit1DLine(bSub, result.right);

                const double yMid = 0.5 * static_cast<double>(yEndA + yBegB);
                const bool colL =
                    std::abs(laL.slope - lbL.slope) < 0.12f &&
                    std::abs((laL.slope * yMid + laL.intercept) - (lbL.slope * yMid + lbL.intercept)) < 10.0;
                const bool colR =
                    std::abs(laR.slope - lbR.slope) < 0.12f &&
                    std::abs((laR.slope * yMid + laR.intercept) - (lbR.slope * yMid + lbR.intercept)) < 10.0;

                bool hasJoin = false;
                double yJoin = yMid;
                if (colL && colR) {
                    hasJoin = true;
                } else {
                    const double dSL = std::abs(static_cast<double>(laL.slope) - lbL.slope);
                    const double dSR = std::abs(static_cast<double>(laR.slope) - lbR.slope);
                    if (std::max(dSL, dSR) > 0.05) {
                        const double yj = (dSL >= dSR)
                                              ? ((lbL.intercept - laL.intercept) / (laL.slope - lbL.slope))
                                              : ((lbR.intercept - laR.intercept) / (laR.slope - lbR.slope));
                        if (yj >= static_cast<double>(yEndA - 25) && yj <= static_cast<double>(yBegB + 25)) {
                            yJoin = yj;
                            hasJoin = true;
                        }
                    }
                }
                if (!hasJoin)
                    continue;

                struct BridgePt {
                    int y;
                    double xL, xR;
                    cv::Vec3d p3;
                };
                std::vector<BridgePt> bPts;
                bPts.reserve(static_cast<std::size_t>(gap));
                int brightBoth = 0;

                for (int y = yEndA + 1; y < yBegB; ++y) {
                    double pLPred = 0.0, pRPred = 0.0;
                    if (colL && colR) {
                        const double t = static_cast<double>(y - yEndA) / static_cast<double>(yBegB - yEndA);
                        pLPred = (1.0 - t) * (laL.slope * y + laL.intercept) + t * (lbL.slope * y + lbL.intercept);
                        pRPred = (1.0 - t) * (laR.slope * y + laR.intercept) + t * (lbR.slope * y + lbR.intercept);
                    } else {
                        const bool useA = (static_cast<double>(y) <= yJoin);
                        pLPred = useA ? (laL.slope * y + laL.intercept) : (lbL.slope * y + lbL.intercept);
                        pRPred = useA ? (laR.slope * y + laR.intercept) : (lbR.slope * y + lbR.intercept);
                    }
                    if (pLPred < 2.0 || pLPred > static_cast<double>(W - 3) ||
                        pRPred < 2.0 || pRPred > static_cast<double>(W - 3))
                        continue;

                    double xLr = 0.0, xRr = 0.0;
                    const bool okL = v3RefineSubpixelNear(leftRectifiedGray, y, pLPred, 1.8, 30, xLr);
                    const bool okR = v3RefineSubpixelNear(rightRectifiedGray, y, pRPred, 1.8, 30, xRr);
                    cv::Vec3d p3;
                    if (okL && okR && v3Triangulate(qp, xLr, xRr, y, p3) && planeDist(p3) <= kPlaneTolMm) {
                        ++brightBoth;
                        bPts.push_back({y, xLr, xRr, p3});
                        continue;
                    }
                    // 饱和核心区回退：双目均明亮时直接取精确激光平面投影交点
                    const int iL = std::clamp(static_cast<int>(std::lround(pLPred)), 0, W - 1);
                    const int iR = std::clamp(static_cast<int>(std::lround(pRPred)), 0, W - 1);
                    if (leftRectifiedGray.at<std::uint8_t>(y, iL) >= 45 &&
                        rightRectifiedGray.at<std::uint8_t>(y, iR) >= 45 &&
                        std::abs(bEq) > 1e-6) {
                        const double pRon = -(aEq * pLPred + cEq * static_cast<double>(y) + kEq) / bEq;
                        if (std::abs(pRon - pRPred) <= 3.0 && v3Triangulate(qp, pLPred, pRon, y, p3)) {
                            ++brightBoth;
                            bPts.push_back({y, pLPred, pRon, p3});
                        }
                    }
                }

                if (static_cast<double>(brightBoth) >= 0.78 * static_cast<double>(gap)) {
                    for (const auto &bp : bPts) {
                        result.left[static_cast<std::size_t>(bp.y)] = bp.xL;
                        result.right[static_cast<std::size_t>(bp.y)] = bp.xR;
                        outP3[static_cast<std::size_t>(bp.y)] = bp.p3;
                        outValid[static_cast<std::size_t>(bp.y)] = 1;
                    }
                }
            }
        }

        // 步骤 4：三维扫描轮廓连续性滤波与孤立飞点/毛刺彻底剔除
        const auto finalSegs = build3DSegs();
        std::vector<std::uint8_t> keep(static_cast<std::size_t>(H), 0);
        int keptTotal = 0;
        for (const auto &seg : finalSegs) {
            if (seg.size() < 12)
                continue;
            for (std::size_t k = 0; k < seg.size(); ++k) {
                const int y = seg[k];
                if (k > 0 && k + 1 < seg.size()) {
                    const int yp = seg[k - 1];
                    const int yn = seg[k + 1];
                    if (yn - yp <= 4) {
                        const cv::Vec3d mid = 0.5 * (outP3[static_cast<std::size_t>(yp)] +
                                                     outP3[static_cast<std::size_t>(yn)]);
                        if (cv::norm(outP3[static_cast<std::size_t>(y)] - mid) > 1.2)
                            continue;
                    }
                }
                keep[static_cast<std::size_t>(y)] = 1;
                ++keptTotal;
            }
        }

        // 若整帧有效三维点数过少（< 20，典型为空帧或纯反光干扰帧），整帧丢弃防止飞点污染点云
        if (keptTotal < 20) {
            std::fill(result.left.begin(), result.left.end(), kNan);
            std::fill(result.right.begin(), result.right.end(), kNan);
            return result;
        }

        for (int y = 0; y < H; ++y) {
            if (!keep[static_cast<std::size_t>(y)]) {
                result.left[static_cast<std::size_t>(y)] = kNan;
                result.right[static_cast<std::size_t>(y)] = kNan;
            } else {
                result.left[static_cast<std::size_t>(y)] =
                    std::clamp(result.left[static_cast<std::size_t>(y)], 0.0, static_cast<double>(W - 1));
                result.right[static_cast<std::size_t>(y)] =
                    std::clamp(result.right[static_cast<std::size_t>(y)], 0.0, static_cast<double>(W - 1));
            }
        }
        return result;
    }

private:
    struct LastPlaneCache {
        bool valid = false;
        cv::Vec3d n{1.0, 0.0, 0.0};
        double d = 0.0;
        int width = 0;
        int height = 0;
        std::chrono::steady_clock::time_point stamp{};
    };
    mutable std::mutex cacheMutex_;
    mutable LastPlaneCache lastPlane_;
};

}

StereoCenterlineResult ICenterlineExtractor::extractStereo(const cv::Mat &leftRectifiedGray,
                                                           const cv::Mat &rightRectifiedGray,
                                                           const CenterlineConfig &config,
                                                           const cv::Mat & /*Q*/) const {
    StereoCenterlineResult res;
    res.left = extract(leftRectifiedGray, config);
    res.right = extract(rightRectifiedGray, config);
    return res;
}

void CenterlineRegistry::registerExtractor(std::string name, std::string displayName,
                                           CenterlineExtractorFactory factory) {
    if (name.empty() || !factory)
        throw std::invalid_argument("算法名称和工厂函数不能为空。");
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &entry : entries_) {
        if (entry.name == name) {
            entry.displayName = std::move(displayName);
            entry.factory = std::move(factory);
            return;
        }
    }
    entries_.push_back({std::move(name), std::move(displayName), std::move(factory)});
}

bool CenterlineRegistry::contains(const std::string &name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::any_of(entries_.begin(), entries_.end(),
                       [&](const Entry &e) { return e.name == name; });
}

std::unique_ptr<ICenterlineExtractor> CenterlineRegistry::create(const std::string &name) const {
    CenterlineExtractorFactory factory;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto &entry : entries_) {
            if (entry.name == name) {
                factory = entry.factory;
                break;
            }
        }
    }
    if (!factory)
        throw std::invalid_argument("未注册的中心线提取算法: " + name);
    return factory();
}

std::vector<CenterlineAlgorithmInfo> CenterlineRegistry::available() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<CenterlineAlgorithmInfo> result;
    result.reserve(entries_.size());
    for (const auto &entry : entries_)
        result.push_back({entry.name, entry.displayName});
    return result;
}

CenterlineRegistry &defaultCenterlineRegistry() {
    static CenterlineRegistry registry;
    static const bool initialized = [] {
        registry.registerExtractor("intensity_centroid", "灰度重心法", &makeIntensityCentroidExtractor);
        registry.registerExtractor("steger", "Steger 中心线", &makeStegerExtractor);
        registry.registerExtractor("fast_narrow_ridge_v1", "一维窄脊带通竞争法 v1 (基础版·90FPS+)",
                                   &makeFastNarrowRidgeV1Extractor);
        registry.registerExtractor("fast_narrow_ridge", "一维窄脊带通竞争法 v2 (升级抗反光·90FPS+)",
                                   &makeFastNarrowRidgeExtractor);
        registry.registerExtractor("fast_narrow_ridge_v3", "双目激光平面协同法 v3 (极净抗反光·90FPS+)",
                                   &makeFastNarrowRidgeV3Extractor);
        registry.registerExtractor("fast_narrow_ridge_v4", "双目自适应激光平面协同法 v4 (全动态抗反光·100FPS+)",
                                   &makeFastNarrowRidgeV4Extractor);
        registry.registerExtractor("fast_narrow_ridge_v5", "双目物理前置面微曲协同法 v5 (消虚像去漏洞·150FPS+)",
                                   &makeFastNarrowRidgeV5Extractor);
        registry.registerExtractor("fast_narrow_ridge_v6", "深度学习去反光提取法 v6 (U-Net GPU·90FPS+)",
                                   &makeFastNarrowRidgeV6Extractor);
        registry.registerExtractor("fast_narrow_ridge_v7", "双目物理光面极线自校正协同法 v7 (平壁去眩光·150FPS+)",
                                   &makeFastNarrowRidgeV7Extractor);
        registry.registerExtractor("fast_narrow_ridge_v8", "双目高置信度零误点法 v8 (宁缺毋滥·极净平面·150FPS+)",
                                   &makeFastNarrowRidgeV8Extractor);
        registry.registerExtractor("fast_narrow_ridge_v9", "双目极简光面协同法 v9 (v7精简核心·200FPS+)",
                                   &makeFastNarrowRidgeV9Extractor);
        registry.registerExtractor("fast_narrow_ridge_v10", "双目全材质前置光面统一法 v10 (中/强反光通用·150FPS+)",
                                   &makeFastNarrowRidgeV10Extractor);
        registry.registerExtractor("fast_narrow_ridge_v11", "深度学习+光面融合法 v11 (中/强反光 U-Net·GPU)",
                                   &makeFastNarrowRidgeV11Extractor);
        registry.registerExtractor("fast_narrow_ridge_v12", "双目激光平面层析动态规划法 v12 (极简物理层析·全材质250FPS+)",
                                   &makeFastNarrowRidgeV12Extractor);
        return true;
    }();
    (void)initialized;
    return registry;
}

void validateCenterlineConfig(const CenterlineConfig &config, const CenterlineRegistry &registry) {
    if (config.algorithm.empty() || !registry.contains(config.algorithm))
        throw std::invalid_argument("未知的中心线提取算法: " + config.algorithm);
    if (config.grayThreshold < 0 || config.grayThreshold > 255)
        throw std::invalid_argument("中心线灰度阈值必须在 0 到 255 之间。");
    if (config.gaussianKernelSize < 1 || config.gaussianKernelSize > 31 ||
        config.gaussianKernelSize % 2 == 0)
        throw std::invalid_argument("高斯平滑核必须是 1 到 31 之间的奇数。");
    if (config.minimumBrightPixels < 1 || config.minimumBrightPixels > 10000)
        throw std::invalid_argument("每行最少有效像素数必须在 1 到 10000 之间。");
}

std::unique_ptr<ICenterlineExtractor> makeIntensityCentroidExtractor() {
    return std::make_unique<IntensityCentroidExtractor>();
}

std::unique_ptr<ICenterlineExtractor> makeStegerExtractor() {
    return std::make_unique<StegerExtractor>();
}

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV1Extractor() {
    return std::make_unique<FastNarrowRidgeV1Extractor>();
}

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeExtractor() {
    return std::make_unique<FastNarrowRidgeExtractor>();
}

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV3Extractor() {
    return std::make_unique<FastNarrowRidgeV3Extractor>();
}

}
