#include "centerline.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace luma {
namespace {

constexpr double kV12Nan = std::numeric_limits<double>::quiet_NaN();
using Sz = std::size_t;

struct V12QParams {
    double q23 = 0.0;
    double q32 = 0.0;
    double q33 = 0.0;
    double baseline = 0.0;
    double minZ = 40.0;
    double maxZ = 1200.0;
    bool closerIsLowJ = true;
    bool valid = false;
};

struct V12PlaneCoef {
    double b = 0.5;
    double c = 0.0;
    double u0 = 0.0;
    double dMode = 0.0;
    bool valid = false;
};

struct V12RidgeMaps {
    int rows = 0;
    int cols = 0;
    std::vector<float> rmapBuf;  // 软饱和且抑制高饱和平台后的窄脊响应
    std::vector<float> env5Buf;  // 5 px 水平容差包络（融合根部眩光偏移）
    std::vector<float> vImgBuf;  // 1x7 纵向三角平滑灰度图
    std::vector<float> rowNoise;

    void ensure(int H, int W) {
        rows = H;
        cols = W;
        const Sz n = static_cast<Sz>(std::max(0, H)) * static_cast<Sz>(std::max(0, W));
        if (rmapBuf.size() < n) rmapBuf.resize(n);
        if (env5Buf.size() < n) env5Buf.resize(n);
        if (vImgBuf.size() < n) vImgBuf.resize(n);
        rowNoise.resize(static_cast<Sz>(std::max(0, H)));
    }

    float *rmapPtr(int y) { return rmapBuf.data() + static_cast<Sz>(y) * static_cast<Sz>(cols); }
    const float *rmapPtr(int y) const { return rmapBuf.data() + static_cast<Sz>(y) * static_cast<Sz>(cols); }
    float *env5Ptr(int y) { return env5Buf.data() + static_cast<Sz>(y) * static_cast<Sz>(cols); }
    float *vImgPtr(int y) { return vImgBuf.data() + static_cast<Sz>(y) * static_cast<Sz>(cols); }

    cv::Mat rmapMat() { return cv::Mat(rows, cols, CV_32F, rmapBuf.data()); }
    cv::Mat env5Mat() { return cv::Mat(rows, cols, CV_32F, env5Buf.data()); }
    cv::Mat vImgMat() { return cv::Mat(rows, cols, CV_32F, vImgBuf.data()); }
};

// 线程局部复用工作区（仅含纯标准容器，避免 MSVC TLS 初始化与 DLL 析构冲突）
struct V12Workspace {
    V12RidgeMaps mL;
    V12RidgeMaps mR;
    std::vector<float> tBuf;
    std::vector<float> sbBuf;
    std::vector<float> tsBuf;
    std::vector<float> sbsBuf;
    std::vector<float> disps;
    std::vector<float> frontBonus;
    std::vector<float> prevDp;
    std::vector<float> curDp;
    std::vector<std::int16_t> back;
    std::vector<int> path;
    std::vector<float> rowTs;
    std::vector<std::uint8_t> lit;
    std::vector<double> candL;
    std::vector<double> candR;
    std::vector<float> promSum;
    std::vector<int> seg;
    std::vector<float> pBuf;
};

V12QParams v12ParseQ(const cv::Mat &Q) {
    V12QParams qp;
    if (Q.empty() || Q.rows != 4 || Q.cols != 4)
        return qp;
    cv::Mat q64 = (Q.type() == CV_64F) ? Q : cv::Mat();
    if (q64.empty())
        Q.convertTo(q64, CV_64F);
    if (!cv::checkRange(q64))
        return qp;
    qp.q23 = q64.at<double>(2, 3);
    qp.q32 = q64.at<double>(3, 2);
    qp.q33 = q64.at<double>(3, 3);
    if (std::abs(qp.q32) < 1e-12 || !std::isfinite(qp.q23))
        return qp;
    qp.baseline = std::abs(1.0 / qp.q32);
    qp.minZ = std::max(40.0, 1.0 * qp.baseline);
    qp.maxZ = std::max(1200.0, 25.0 * qp.baseline);
    qp.closerIsLowJ = (qp.q23 * qp.q32 < 0.0);
    qp.valid = (qp.baseline > 1e-3 && qp.baseline < 10000.0);
    return qp;
}

template <typename T>
inline double v12PercentileInPlace(std::vector<T> &values, double q) {
    if (values.empty())
        return 0.0;
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1);
    const Sz lo = static_cast<Sz>(std::floor(pos));
    const Sz hi = std::min(values.size() - 1, lo + 1);
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(lo), values.end());
    const double vLo = static_cast<double>(values[lo]);
    if (hi == lo)
        return vLo;
    const double vHi = static_cast<double>(
        *std::min_element(values.begin() + static_cast<std::ptrdiff_t>(hi), values.end()));
    return vLo + (vHi - vLo) * (pos - static_cast<double>(lo));
}

// 局部按需计算单行未平滑双侧谷底突起度（仅在最终选中的行上调用）
inline float localValleyProm1(const std::uint8_t *gRow, int W, int x) {
    if (x < 4 || x >= W - 4)
        return 0.0f;
    const bool zL = (x - 12 < 0 || gRow[x - 12] == 0) && (x - 8 < 0 || gRow[x - 8] == 0);
    const bool zR = (x + 8 >= W || gRow[x + 8] == 0) && (x + 12 >= W || gRow[x + 12] == 0);
    if (zL != zR)
        return 0.0f;

    const float sv = 0.25f * static_cast<float>(gRow[x - 1]) +
                     0.50f * static_cast<float>(gRow[x]) +
                     0.25f * static_cast<float>(gRow[x + 1]);
    auto px = [gRow, W](int i) -> float {
        return static_cast<float>(gRow[std::clamp(i, 0, W - 1)]);
    };
    const float minL4 = std::min({px(x - 4), px(x - 3), px(x - 2)});
    const float minR4 = std::min({px(x + 2), px(x + 3), px(x + 4)});
    const float p4 = std::min(sv - minL4, sv - minR4);

    float minL8 = px(x - 8);
    for (int k = -7; k <= -3; ++k)
        minL8 = std::min(minL8, px(x + k));
    float minR8 = px(x + 3);
    for (int k = 4; k <= 8; ++k)
        minR8 = std::min(minR8, px(x + k));
    const float p8 = std::min(sv - minL8, sv - minR8);
    return std::max(0.0f, std::max(p4, p8));
}

// 步骤 1（核融合单遍并行）：1x7 纵向整数三角平滑 + 1x3 横向平滑 + 无凹陷双侧谷底 + O(1) 饱和滑窗 + p80 底噪扣除 + 5px 包络
void computeMoatFreeRidge(const cv::Mat &gray, int grayThreshold, V12RidgeMaps &maps) {
    const int H = gray.rows;
    const int W = gray.cols;
    maps.ensure(H, W);
    if (H <= 0 || W <= 0)
        return;

    const float extraFloor = (grayThreshold > 60) ? static_cast<float>(grayThreshold - 40) * 0.5f : 0.0f;

    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range &rng) {
        std::vector<float> vPad(static_cast<Sz>(W + 16));
        std::vector<float> rawV(static_cast<Sz>(W));
        std::vector<int> satPref(static_cast<Sz>(W + 1));
        std::vector<float> samp;
        samp.reserve(static_cast<Sz>(W / 8 + 4));

        for (int y = rng.start; y < rng.end; ++y) {
            const std::uint8_t *gRows[7];
            for (int k = -3; k <= 3; ++k)
                gRows[k + 3] = gray.ptr<std::uint8_t>(std::clamp(y + k, 0, H - 1));
            const std::uint8_t *gCur = gRows[3];
            float *vOut = maps.vImgPtr(y);

            // 1) 纵向 1x7 整数三角卷积 [1,2,3,4,3,2,1] / 16 + 当前行高饱和 (>=242) 前缀和
            satPref[0] = 0;
            int satRun = 0;
            for (int x = 0; x < W; ++x) {
                const int sum7 =
                    static_cast<int>(gRows[0][x]) +
                    2 * static_cast<int>(gRows[1][x]) +
                    3 * static_cast<int>(gRows[2][x]) +
                    4 * static_cast<int>(gRows[3][x]) +
                    3 * static_cast<int>(gRows[4][x]) +
                    2 * static_cast<int>(gRows[5][x]) +
                    static_cast<int>(gRows[6][x]);
                const float val = static_cast<float>(sum7) * 0.0625f;
                vOut[x] = val;
                vPad[static_cast<Sz>(x + 8)] = val;
                satRun += (gCur[x] >= 242 ? 1 : 0);
                satPref[static_cast<Sz>(x + 1)] = satRun;
            }
            const float vLeft = vOut[0];
            const float vRight = vOut[W - 1];
            for (int k = 0; k < 8; ++k) {
                vPad[static_cast<Sz>(k)] = vLeft;
                vPad[static_cast<Sz>(8 + W + k)] = vRight;
            }

            // 2) 无凹陷双尺度双侧谷底突起度 rawV
            const float *p = vPad.data();
            for (int x = 0; x < W; ++x) {
                if (x < 4 || x >= W - 4) {
                    rawV[static_cast<Sz>(x)] = 0.0f;
                    continue;
                }
                const bool zL = (x - 12 < 0 || gCur[x - 12] == 0) &&
                                (x - 8 < 0 || gCur[x - 8] == 0);
                const bool zR = (x + 8 >= W || gCur[x + 8] == 0) &&
                                (x + 12 >= W || gCur[x + 12] == 0);
                if (zL != zR) {
                    rawV[static_cast<Sz>(x)] = 0.0f;
                    continue;
                }
                const float sv = 0.25f * p[x + 7] + 0.50f * p[x + 8] + 0.25f * p[x + 9];
                const float minL4 = std::min(p[x + 4], std::min(p[x + 5], p[x + 6]));
                const float minR4 = std::min(p[x + 10], std::min(p[x + 11], p[x + 12]));
                const float p4 = std::min(sv - minL4, sv - minR4);

                const float minL8 = std::min(std::min(std::min(p[x], p[x + 1]), p[x + 2]),
                                             std::min(std::min(p[x + 3], p[x + 4]), p[x + 5]));
                const float minR8 = std::min(std::min(std::min(p[x + 11], p[x + 12]), p[x + 13]),
                                             std::min(std::min(p[x + 14], p[x + 15]), p[x + 16]));
                const float p8 = std::min(sv - minL8, sv - minR8);
                rawV[static_cast<Sz>(x)] = std::max(0.0f, std::max(p4, p8));
            }

            // 3) 行内 p80 底噪估计 + 软饱和 + O(1) 饱和平台抑制
            samp.clear();
            const int x0 = (W > 64) ? 24 : 0;
            const int x1 = (W > 64) ? (W - 24) : W;
            for (int x = x0; x < x1; x += 8)
                samp.push_back(rawV[static_cast<Sz>(x)]);
            const float p80 = static_cast<float>(v12PercentileInPlace(samp, 0.80));
            const float rowNoise = std::max({1.65f, 1.40f * p80, extraFloor});
            maps.rowNoise[static_cast<Sz>(y)] = rowNoise;

            float *rmRow = maps.rmapPtr(y);
            for (int x = 0; x < W; ++x) {
                const float netVal = rawV[static_cast<Sz>(x)] - rowNoise;
                if (netVal <= 0.0f) {
                    rmRow[x] = 0.0f;
                    continue;
                }
                const int sLo = x - 3;
                const int sHi = x + 3;
                int sCnt = satPref[static_cast<Sz>(std::min(W, sHi + 1))] -
                           satPref[static_cast<Sz>(std::max(0, sLo))];
                if (sLo < 0 && gCur[0] >= 242) sCnt += -sLo;
                if (sHi >= W && gCur[W - 1] >= 242) sCnt += (sHi - W + 1);
                const float satAvg = static_cast<float>(sCnt) * (1.0f / 7.0f);
                rmRow[x] = (netVal / (netVal + 4.8f)) / (1.0f + 3.5f * satAvg);
            }

            // 4) 同一行驻留 L1 Cache 直接生成 5 px 容差包络
            float *envRow = maps.env5Ptr(y);
            for (int x = 0; x < W; ++x) {
                float m = rmRow[x];
                if (x >= 1) m = std::max(m, 0.90f * rmRow[x - 1]);
                if (x + 1 < W) m = std::max(m, 0.90f * rmRow[x + 1]);
                if (x >= 2) m = std::max(m, 0.70f * rmRow[x - 2]);
                if (x + 2 < W) m = std::max(m, 0.70f * rmRow[x + 2]);
                envRow[x] = m;
            }
        }
    });
}

struct V12Peak {
    double x = 0.0;
    float score = 0.0f;
};

std::vector<std::vector<V12Peak>> extractRowPeaks(const cv::Mat &rmap,
                                                  int stepY,
                                                  int maxK,
                                                  float thr) {
    const int H = rmap.rows;
    const int W = rmap.cols;
    std::vector<std::vector<V12Peak>> peaks(static_cast<Sz>(H));
    if (H < 12 || W < 16)
        return peaks;

    std::vector<int> idxBuf;
    idxBuf.reserve(32);
    for (int y = 4; y < H - 4; y += stepY) {
        const float *r = rmap.ptr<float>(y);
        idxBuf.clear();
        for (int x = 6; x < W - 6; ++x) {
            const float v = r[x];
            if (v >= thr && v >= r[x - 1] && v > r[x + 1] && v >= r[x - 2] && v >= r[x + 2])
                idxBuf.push_back(x);
        }
        if (idxBuf.empty())
            continue;
        if (static_cast<int>(idxBuf.size()) > 1) {
            std::sort(idxBuf.begin(), idxBuf.end(),
                      [r](int a, int b) { return r[a] > r[b]; });
            std::vector<int> kept;
            kept.reserve(static_cast<Sz>(maxK));
            for (int i : idxBuf) {
                bool ok = true;
                for (int k : kept) {
                    if (std::abs(i - k) < 4) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    kept.push_back(i);
                    if (static_cast<int>(kept.size()) >= maxK)
                        break;
                }
            }
            idxBuf.swap(kept);
        }
        auto &dst = peaks[static_cast<Sz>(y)];
        dst.reserve(idxBuf.size());
        for (int i : idxBuf) {
            const float denom = std::min(-1e-5f, r[i - 1] - 2.0f * r[i] + r[i + 1]);
            const float dx = std::clamp(0.5f * (r[i - 1] - r[i + 1]) / denom, -0.5f, 0.5f);
            dst.push_back({static_cast<double>(i) + static_cast<double>(dx), r[i]});
        }
    }
    return peaks;
}

// 步骤 2：无奇异三参数激光平面 uL = b*disp + c*y + u0 的确定性 Radon/Hough 锁定（零 RANSAC）
V12PlaneCoef fitPlaneRadon(const cv::Mat &rL, const cv::Mat &rR, const V12QParams &qp) {
    V12PlaneCoef res;
    const int H = rL.rows;
    const double yMid = 0.5 * static_cast<double>(H);
    const auto pL = extractRowPeaks(rL, 2, 3, 0.18f);
    const auto pR = extractRowPeaks(rR, 2, 3, 0.18f);

    struct RawPair {
        int y;
        double disp;
        double xL;
        double wt;
    };
    std::vector<RawPair> rawPairs;
    rawPairs.reserve(static_cast<Sz>(H * 2));

    double dMin = std::numeric_limits<double>::infinity();
    double dMax = -std::numeric_limits<double>::infinity();
    for (int y = 4; y < H - 4; y += 2) {
        const auto &csL = pL[static_cast<Sz>(y)];
        const auto &csR = pR[static_cast<Sz>(y)];
        if (csL.empty() || csR.empty())
            continue;
        const bool isUnique = (csL.size() == 1 && csR.size() == 1);
        for (const auto &cl : csL) {
            for (const auto &cr : csR) {
                const double disp = cl.x - cr.x;
                const double wProj = qp.q32 * disp + qp.q33;
                if (std::abs(wProj) < 1e-9)
                    continue;
                const double z = qp.q23 / wProj;
                if (z < qp.minZ || z > qp.maxZ)
                    continue;
                const double wt = static_cast<double>(cl.score * cr.score) * (isUnique ? 2.5 : 1.0);
                rawPairs.push_back({y, disp, cl.x, wt});
                dMin = std::min(dMin, disp);
                dMax = std::max(dMax, disp);
            }
        }
    }
    if (rawPairs.size() < 10)
        return res;

    // 20 px 加权视差直方图求主导视差带 dMode
    double dMode = 0.0;
    const double loD = dMin - 1.0;
    const double hiD = dMax + 21.0;
    const int nBinsD = static_cast<int>(std::floor((hiD - loD) / 20.0));
    if (nBinsD >= 2) {
        std::vector<double> hist(static_cast<Sz>(nBinsD), 0.0);
        for (const auto &rp : rawPairs) {
            const int bi = std::clamp(static_cast<int>((rp.disp - loD) / 20.0), 0, nBinsD - 1);
            hist[static_cast<Sz>(bi)] += rp.wt;
        }
        int bestBi = 0;
        double bestH = -1.0;
        for (int bi = 0; bi < nBinsD; ++bi) {
            const double sh = hist[static_cast<Sz>(bi)] +
                              (bi > 0 ? 0.7 * hist[static_cast<Sz>(bi - 1)] : 0.0) +
                              (bi + 1 < nBinsD ? 0.7 * hist[static_cast<Sz>(bi + 1)] : 0.0);
            if (sh > bestH) {
                bestH = sh;
                bestBi = bi;
            }
        }
        dMode = loD + (static_cast<double>(bestBi) + 0.5) * 20.0;
    } else {
        std::vector<double> allD;
        allD.reserve(rawPairs.size());
        for (const auto &rp : rawPairs)
            allD.push_back(rp.disp);
        dMode = v12PercentileInPlace(allD, 0.5);
    }

    struct Pt {
        double disp;
        double dy;
        double uL;
        double wt;
        int rid;
    };
    std::vector<Pt> pts;
    pts.reserve(rawPairs.size());
    std::vector<int> rowToRid(static_cast<Sz>(H), -1);
    int nRows = 0;
    for (const auto &rp : rawPairs) {
        if (std::abs(rp.disp - dMode) > 130.0)
            continue;
        int rid = rowToRid[static_cast<Sz>(rp.y)];
        if (rid < 0) {
            rid = nRows++;
            rowToRid[static_cast<Sz>(rp.y)] = rid;
        }
        pts.push_back({rp.disp, static_cast<double>(rp.y) - yMid, rp.xL, rp.wt, rid});
    }
    if (pts.size() < 10 || nRows < 8)
        return res;

    std::vector<double> u0Vals(pts.size());
    std::vector<double> rowBest(static_cast<Sz>(nRows));
    std::vector<double> histU;

    auto evalBc = [&](double b, double c, double &outU0, int &outRows) -> double {
        const double norm = std::hypot(1.0 - b, b);
        double uMin = std::numeric_limits<double>::infinity();
        double uMax = -std::numeric_limits<double>::infinity();
        for (Sz i = 0; i < pts.size(); ++i) {
            const double v = pts[i].uL - b * pts[i].disp - c * pts[i].dy;
            u0Vals[i] = v;
            uMin = std::min(uMin, v);
            uMax = std::max(uMax, v);
        }
        const double lo = uMin - 2.0;
        const double hi = uMax + 2.0;
        const int nb = std::max(4, static_cast<int>(std::ceil((hi - lo) / 2.0)));
        const double binW = (hi - lo) / static_cast<double>(nb);
        histU.assign(static_cast<Sz>(nb), 0.0);
        for (Sz i = 0; i < pts.size(); ++i) {
            const int bi = std::clamp(static_cast<int>((u0Vals[i] - lo) / binW), 0, nb - 1);
            histU[static_cast<Sz>(bi)] += pts[i].wt;
        }
        int pk = 0;
        double bestH = -1.0;
        for (int bi = 0; bi < nb; ++bi) {
            const double sh = histU[static_cast<Sz>(bi)] +
                              (bi > 0 ? 0.5 * histU[static_cast<Sz>(bi - 1)] : 0.0) +
                              (bi + 1 < nb ? 0.5 * histU[static_cast<Sz>(bi + 1)] : 0.0);
            if (sh > bestH) {
                bestH = sh;
                pk = bi;
            }
        }
        const double u0Init = lo + (static_cast<double>(pk) + 0.5) * binW;

        double wSum = 0.0, uSum = 0.0;
        int cnt1 = 0;
        for (Sz i = 0; i < pts.size(); ++i) {
            if (std::abs(u0Vals[i] - u0Init) / norm < 1.8) {
                wSum += pts[i].wt;
                uSum += u0Vals[i] * pts[i].wt;
                ++cnt1;
            }
        }
        if (cnt1 < 8 || wSum <= 1e-12)
            return -1.0;
        const double u0Ref = uSum / wSum;

        std::fill(rowBest.begin(), rowBest.end(), 0.0);
        int cnt2 = 0;
        for (Sz i = 0; i < pts.size(); ++i) {
            const double err = std::abs(u0Vals[i] - u0Ref) / norm;
            if (err < 1.4) {
                ++cnt2;
                const double sc = pts[i].wt * std::exp(-0.5 * (err / 0.55) * (err / 0.55));
                double &rb = rowBest[static_cast<Sz>(pts[i].rid)];
                if (sc > rb)
                    rb = sc;
            }
        }
        if (cnt2 < 8)
            return -1.0;
        int inlRows = 0;
        double tot = 0.0;
        for (double v : rowBest) {
            if (v > 0.0) {
                ++inlRows;
                tot += v;
            }
        }
        if (inlRows < 8)
            return -1.0;
        outU0 = u0Ref;
        outRows = inlRows;
        return tot;
    };

    // 阶段 1：常规居中双目线激光几何 b in [0.44..0.56]
    double bestSc = -1.0, bestB = 0.5, bestC = 0.0, bestU0 = 0.0;
    int bestRows = 0;
    const double bStage1[] = {0.44, 0.48, 0.50, 0.52, 0.56};
    const double cStage1[] = {-0.045, -0.030, -0.015, -0.005, 0.005, 0.015};
    for (double b : bStage1) {
        for (double c : cStage1) {
            double u0M = 0.0;
            int nr = 0;
            const double sc = evalBc(b, c, u0M, nr);
            if (sc > bestSc) {
                bestSc = sc;
                bestB = b;
                bestC = c;
                bestU0 = u0M;
                bestRows = nr;
            }
        }
    }

    // 阶段 2：偏轴传感器回退搜索（仅当阶段 1 解释行比例 < 60% 时启用）
    if (bestRows < static_cast<int>(std::ceil(0.60 * static_cast<double>(nRows)))) {
        const double bStage2[] = {-0.30, -0.20, 0.22, 0.78, 1.20};
        const double cStage2[] = {-0.03, -0.01, 0.0, 0.01, 0.03};
        const double baseSc = bestSc;
        const int baseRows = bestRows;
        for (double b : bStage2) {
            for (double c : cStage2) {
                double u0M = 0.0;
                int nr = 0;
                const double sc = evalBc(b, c, u0M, nr);
                if (sc > baseSc * 1.25 && nr > baseRows && sc > bestSc) {
                    bestSc = sc;
                    bestB = b;
                    bestC = c;
                    bestU0 = u0M;
                    bestRows = nr;
                }
            }
        }
    }
    if (bestSc <= 0.0)
        return res;

    // 3 轮每行最佳内点加权岭回归精化
    const double bSeed = bestB;
    double curB = bestB, curC = bestC, curU0 = bestU0;
    const double tols[] = {1.6, 1.1, 0.8};
    std::vector<double> bestRowScore(static_cast<Sz>(nRows));
    std::vector<int> bestRowIdx(static_cast<Sz>(nRows));

    for (double tol : tols) {
        const double norm = std::hypot(1.0 - curB, curB);
        std::fill(bestRowScore.begin(), bestRowScore.end(), -1.0);
        std::fill(bestRowIdx.begin(), bestRowIdx.end(), -1);
        for (Sz i = 0; i < pts.size(); ++i) {
            const double err = std::abs(pts[i].uL - (curB * pts[i].disp + curC * pts[i].dy + curU0)) / norm;
            if (err >= tol)
                continue;
            const double s = pts[i].wt / std::max(0.2, err);
            const Sz r = static_cast<Sz>(pts[i].rid);
            if (s > bestRowScore[r]) {
                bestRowScore[r] = s;
                bestRowIdx[r] = static_cast<int>(i);
            }
        }
        int selCnt = 0;
        double sumD = 0.0, sumD2 = 0.0;
        for (int idx : bestRowIdx) {
            if (idx < 0)
                continue;
            const double d = pts[static_cast<Sz>(idx)].disp;
            sumD += d;
            sumD2 += d * d;
            ++selCnt;
        }
        if (selCnt < 8)
            break;
        const double meanD = sumD / static_cast<double>(selCnt);
        const double varD = std::max(0.0, sumD2 / static_cast<double>(selCnt) - meanD * meanD);
        const double regB = (std::sqrt(varD) < 5.0) ? 35.0 : 14.0;

        cv::Mat A = cv::Mat::zeros(3, 3, CV_64F);
        cv::Mat rhs = cv::Mat::zeros(3, 1, CV_64F);
        for (int r = 0; r < nRows; ++r) {
            const int idx = bestRowIdx[static_cast<Sz>(r)];
            if (idx < 0)
                continue;
            const Pt &p = pts[static_cast<Sz>(idx)];
            const double w = bestRowScore[static_cast<Sz>(r)];
            const double m[3] = {p.disp, p.dy, 1.0};
            for (int row = 0; row < 3; ++row) {
                rhs.at<double>(row, 0) += w * m[row] * p.uL;
                for (int col = 0; col < 3; ++col)
                    A.at<double>(row, col) += w * m[row] * m[col];
            }
        }
        A.at<double>(0, 0) += regB;
        A.at<double>(1, 1) += 1.5;
        A.at<double>(2, 2) += 1e-6;
        rhs.at<double>(0, 0) += regB * bSeed;

        cv::Mat sol;
        if (cv::solve(A, rhs, sol, cv::DECOMP_CHOLESKY)) {
            curB = sol.at<double>(0, 0);
            curC = sol.at<double>(1, 0);
            curU0 = sol.at<double>(2, 0);
        }
    }

    const double finalNorm = std::hypot(1.0 - curB, curB);
    std::vector<double> inlDisps;
    inlDisps.reserve(pts.size());
    for (const auto &p : pts) {
        if (std::abs(p.uL - (curB * p.disp + curC * p.dy + curU0)) / finalNorm < 1.2)
            inlDisps.push_back(p.disp);
    }
    if (inlDisps.size() >= 8)
        dMode = v12PercentileInPlace(inlDisps, 0.5);

    res.b = curB;
    res.c = curC;
    res.u0 = curU0 - curC * yMid;
    res.dMode = dMode;
    res.valid = std::isfinite(res.b) && std::isfinite(res.c) && std::isfinite(res.u0);
    return res;
}

inline float sampleBilinearConst0(const cv::Mat &img, int y, float x) {
    const int W = img.cols;
    if (x <= -1.0f || x >= static_cast<float>(W))
        return 0.0f;
    const int x0 = static_cast<int>(std::floor(x));
    const float fx = x - static_cast<float>(x0);
    const float *row = img.ptr<float>(y);
    const float v0 = (x0 >= 0 && x0 < W) ? row[x0] : 0.0f;
    const float v1 = (x0 + 1 >= 0 && x0 + 1 < W) ? row[x0 + 1] : 0.0f;
    return v0 + (v1 - v0) * fx;
}

// 抗饱和 ±2 px 单峰选择与去局部谷底无偏亚像素质心
std::pair<double, float> refineSubpixelSafe(const std::uint8_t *grayRow,
                                            const float *rmapRow,
                                            int W,
                                            double uPred) {
    const int ic = static_cast<int>(std::lround(uPred));
    const int lo = std::max(2, ic - 2);
    const int hi = std::min(W - 3, ic + 2);
    int px = lo;
    float bestR = rmapRow[lo];
    for (int x = lo + 1; x <= hi; ++x) {
        if (rmapRow[x] > bestR) {
            bestR = rmapRow[x];
            px = x;
        }
    }
    const float pr1 = localValleyProm1(grayRow, W, px);
    if (pr1 >= 4.0f && rmapRow[px] >= 0.15f) {
        int maxG = 0;
        for (int x = px - 2; x <= px + 2; ++x)
            maxG = std::max(maxG, static_cast<int>(grayRow[x]));
        if (maxG >= 248) {
            int sl = px, sr = px;
            const int limL = std::max(0, px - 6);
            const int limR = std::min(W - 1, px + 6);
            while (sl > limL && grayRow[sl - 1] >= 245) --sl;
            while (sr < limR && grayRow[sr + 1] >= 245) ++sr;
            return {0.5 * static_cast<double>(sl + sr), pr1};
        }
        int lMin = 255, rMin = 255;
        for (int x = std::max(0, px - 5); x < px - 1; ++x)
            lMin = std::min(lMin, static_cast<int>(grayRow[x]));
        for (int x = px + 2; x < std::min(W, px + 6); ++x)
            rMin = std::min(rMin, static_cast<int>(grayRow[x]));
        const double bgLoc = static_cast<double>(std::min(lMin, rMin));

        double w[5];
        for (int k = 0; k < 5; ++k)
            w[k] = std::max(0.0, static_cast<double>(grayRow[px - 2 + k]) - bgLoc);
        // 仅保留单调主峰瓣，避免邻近高反光裙边拉偏质心
        if (w[0] > w[1]) w[0] = 0.0;
        if (w[4] > w[3]) w[4] = 0.0;
        double sw = 0.0, swx = 0.0;
        for (int k = 0; k < 5; ++k) {
            sw += w[k];
            swx += w[k] * static_cast<double>(px - 2 + k);
        }
        if (sw > 1e-3)
            return {swx / sw, pr1};
    }

    // 弱反光壁回退：使用单调等价的软饱和窄脊响应 rmapRow 加权质心
    double sw2 = 0.0, swx2 = 0.0;
    for (int x = lo; x <= hi; ++x) {
        const double wk = static_cast<double>(rmapRow[x]);
        sw2 += wk;
        swx2 += wk * static_cast<double>(x);
    }
    if (sw2 > 0.05)
        return {swx2 / sw2, pr1};
    return {uPred, pr1};
}

// 单目回退路径：共用无凹陷窄脊特征 + 稀疏峰 1D Viterbi 动态规划
std::vector<double> extractMonoV12(const cv::Mat &gray, const CenterlineConfig &config) {
    const int H = gray.rows;
    const int W = gray.cols;
    std::vector<double> out(static_cast<Sz>(std::max(0, H)), kV12Nan);
    if (H < 8 || W < 12)
        return out;

    thread_local V12RidgeMaps maps;
    computeMoatFreeRidge(gray, config.grayThreshold, maps);

    std::vector<int> rowYs;
    std::vector<std::vector<int>> rowXs;
    rowYs.reserve(static_cast<Sz>(H));
    rowXs.reserve(static_cast<Sz>(H));

    std::vector<int> idxBuf;
    for (int y = 0; y < H; ++y) {
        const float *r = maps.rmapPtr(y);
        const std::uint8_t *gRow = gray.ptr<std::uint8_t>(y);
        idxBuf.clear();
        for (int x = 4; x < W - 4; ++x) {
            if (r[x] >= 0.22f && r[x] >= r[x - 1] && r[x] > r[x + 1] &&
                localValleyProm1(gRow, W, x) >= 4.0f) {
                idxBuf.push_back(x);
            }
        }
        if (idxBuf.empty())
            continue;
        if (idxBuf.size() > 4) {
            std::partial_sort(idxBuf.begin(), idxBuf.begin() + 4, idxBuf.end(),
                              [r](int a, int b) { return r[a] > r[b]; });
            idxBuf.resize(4);
        }
        rowYs.push_back(y);
        rowXs.push_back(idxBuf);
    }
    if (rowYs.empty())
        return out;

    const Sz nR = rowYs.size();
    std::vector<std::vector<double>> dpSc(nR);
    std::vector<std::vector<std::pair<int, int>>> dpPr(nR);
    for (Sz ri = 0; ri < nR; ++ri) {
        const int y = rowYs[ri];
        const auto &cs = rowXs[ri];
        const float *r = maps.rmapPtr(y);
        dpSc[ri].resize(cs.size());
        dpPr[ri].assign(cs.size(), {-1, -1});
        for (Sz k = 0; k < cs.size(); ++k)
            dpSc[ri][k] = static_cast<double>(r[cs[k]]);
        if (ri == 0)
            continue;

        const int dy = y - rowYs[ri - 1];
        const auto &pcs = rowXs[ri - 1];
        const auto &psc = dpSc[ri - 1];
        const int bk = static_cast<int>(
            std::distance(psc.begin(), std::max_element(psc.begin(), psc.end())));
        const double jumpBase = psc[static_cast<Sz>(bk)] - ((dy <= 10) ? 1.8 : 0.0);

        for (Sz k = 0; k < cs.size(); ++k) {
            const double cur = dpSc[ri][k];
            double best = jumpBase + cur;
            std::pair<int, int> frm{static_cast<int>(ri - 1), bk};
            if (dy <= 10) {
                for (Sz pk = 0; pk < pcs.size(); ++pk) {
                    const double dx = static_cast<double>(std::abs(cs[k] - pcs[pk]));
                    if (dx <= 3.0 * static_cast<double>(dy) + 2.0) {
                        const double val = psc[pk] + cur - 0.12 * dx / std::max(1, dy);
                        if (val > best) {
                            best = val;
                            frm = {static_cast<int>(ri - 1), static_cast<int>(pk)};
                        }
                    }
                }
            }
            dpSc[ri][k] = best;
            dpPr[ri][k] = frm;
        }
    }

    int ri = static_cast<int>(nR - 1);
    int ki = static_cast<int>(
        std::distance(dpSc[static_cast<Sz>(ri)].begin(),
                      std::max_element(dpSc[static_cast<Sz>(ri)].begin(),
                                       dpSc[static_cast<Sz>(ri)].end())));
    while (ri >= 0 && ki >= 0) {
        const int y = rowYs[static_cast<Sz>(ri)];
        const int px = rowXs[static_cast<Sz>(ri)][static_cast<Sz>(ki)];
        const std::uint8_t *gRow = gray.ptr<std::uint8_t>(y);
        int lMin = 255, rMin = 255;
        for (int x = std::max(0, px - 5); x < std::max(0, px - 1); ++x)
            lMin = std::min(lMin, static_cast<int>(gRow[x]));
        for (int x = std::min(W, px + 2); x < std::min(W, px + 6); ++x)
            rMin = std::min(rMin, static_cast<int>(gRow[x]));
        const double bg = static_cast<double>(std::min(lMin, rMin));
        double sw = 0.0, swx = 0.0;
        int brightPx = 0;
        for (int x = std::max(0, px - 2); x <= std::min(W - 1, px + 2); ++x) {
            const double w = std::max(0.0, static_cast<double>(gRow[x]) - bg);
            if (w > 1.0)
                ++brightPx;
            sw += w;
            swx += w * static_cast<double>(x);
        }
        if (sw > 1e-6 && brightPx >= std::min(config.minimumBrightPixels, 3))
            out[static_cast<Sz>(y)] = swx / sw;
        const auto pr = dpPr[static_cast<Sz>(ri)][static_cast<Sz>(ki)];
        ri = pr.first;
        ki = pr.second;
    }

    // 去除长度 < 6 的孤立短碎片
    std::vector<int> seg;
    auto flush = [&] {
        if (seg.size() < 6) {
            for (int yy : seg)
                out[static_cast<Sz>(yy)] = kV12Nan;
        }
        seg.clear();
    };
    for (int y = 0; y < H; ++y) {
        if (!std::isfinite(out[static_cast<Sz>(y)]))
            continue;
        if (!seg.empty()) {
            const int dy = y - seg.back();
            if (dy > 6 || std::abs(out[static_cast<Sz>(y)] - out[static_cast<Sz>(seg.back())]) > 4.0 + 1.5 * dy)
                flush();
        }
        seg.push_back(y);
    }
    flush();
    return out;
}

class FastNarrowRidgeV12Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v12"; }
    std::string displayName() const override {
        return "双目激光平面层析动态规划法 v12 (极简物理层析·全材质250FPS+)";
    }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig &config) const override {
        if (rectifiedGray.empty() || rectifiedGray.type() != CV_8UC1)
            return {};
        return extractMonoV12(rectifiedGray, config);
    }

    StereoCenterlineResult extractStereo(const cv::Mat &leftRect,
                                         const cv::Mat &rightRect,
                                         const CenterlineConfig &config,
                                         const cv::Mat &Q) const override {
        StereoCenterlineResult res;
        const int H = leftRect.rows;
        const int W = leftRect.cols;
        res.left.assign(static_cast<Sz>(std::max(0, H)), kV12Nan);
        res.right.assign(static_cast<Sz>(std::max(0, H)), kV12Nan);
        if (leftRect.empty() || rightRect.empty() || leftRect.type() != CV_8UC1 ||
            rightRect.type() != CV_8UC1 || leftRect.size() != rightRect.size() || H < 8 || W < 12) {
            return res;
        }
        const V12QParams qp = v12ParseQ(Q);
        if (!qp.valid) {
            res.left = extractMonoV12(leftRect, config);
            res.right = extractMonoV12(rightRect, config);
            return res;
        }

        thread_local V12Workspace ws;

        // 步骤 1：核融合单遍计算无凹陷双侧谷底突起度窄脊响应图 + 5 px 包络
        computeMoatFreeRidge(leftRect, config.grayThreshold, ws.mL);
        computeMoatFreeRidge(rightRect, config.grayThreshold, ws.mR);

        // 步骤 2：无奇异三参数激光平面确定性 Radon/Hough 锁定
        cv::Mat rmapL = ws.mL.rmapMat();
        cv::Mat rmapR = ws.mR.rmapMat();
        cv::Mat envL = ws.mL.env5Mat();
        cv::Mat envR = ws.mR.env5Mat();
        cv::Mat vImgL = ws.mL.vImgMat();
        cv::Mat vImgR = ws.mR.vImgMat();
        const V12PlaneCoef plane = fitPlaneRadon(rmapL, rmapR, qp);
        if (!plane.valid)
            return res;

        // 步骤 3：二维激光平面层析图 (step_d = 1.0, D <= 201) + 峰值前置面支配 + 1D Viterbi 动态规划
        constexpr float kStepD = 1.0f;
        ws.disps.clear();
        ws.disps.reserve(205);
        for (float d = static_cast<float>(plane.dMode) - 100.0f;
             d <= static_cast<float>(plane.dMode) + 100.0f + 1e-3f;
             d += kStepD) {
            const double wProj = qp.q32 * static_cast<double>(d) + qp.q33;
            if (std::abs(wProj) <= 1e-6)
                continue;
            const double z = qp.q23 / wProj;
            if (z >= qp.minZ && z <= qp.maxZ)
                ws.disps.push_back(d);
        }
        const int D = static_cast<int>(ws.disps.size());
        if (D < 8)
            return res;

        const Sz hd = static_cast<Sz>(H) * static_cast<Sz>(D);
        if (ws.tBuf.size() < hd) ws.tBuf.resize(hd);
        if (ws.sbBuf.size() < hd) ws.sbBuf.resize(hd);
        if (ws.tsBuf.size() < hd) ws.tsBuf.resize(hd);
        if (ws.sbsBuf.size() < hd) ws.sbsBuf.resize(hd);
        cv::Mat T(H, D, CV_32F, ws.tBuf.data());
        cv::Mat strongBoth(H, D, CV_32F, ws.sbBuf.data());
        cv::Mat Ts(H, D, CV_32F, ws.tsBuf.data());
        cv::Mat strongBothS(H, D, CV_32F, ws.sbsBuf.data());
        const float bF = static_cast<float>(plane.b);
        const float cF = static_cast<float>(plane.c);
        const float u0F = static_cast<float>(plane.u0);

        // 捕获主线程的原始指针而非 thread_local 对象 ws，避免 MSVC 下工作线程读取未初始化 TLS 槽崩溃
        const float *dispsPtr = ws.disps.data();
        cv::parallel_for_(cv::Range(0, H), [&](const cv::Range &rng) {
            for (int y = rng.start; y < rng.end; ++y) {
                float *tRow = T.ptr<float>(y);
                float *sbRow = strongBoth.ptr<float>(y);
                const float cyu0 = cF * static_cast<float>(y) + u0F;
                for (int j = 0; j < D; ++j) {
                    const float dd = dispsPtr[j];
                    const float uL = bF * dd + cyu0;
                    const float uR = uL - dd;
                    const float tL = sampleBilinearConst0(envL, y, uL);
                    const float tR = sampleBilinearConst0(envR, y, uR);
                    const float iL = sampleBilinearConst0(vImgL, y, uL);
                    const float iR = sampleBilinearConst0(vImgR, y, uR);

                    const bool hasBoth = (tL > 0.06f && tR > 0.06f);
                    const float B = hasBoth ? (std::sqrt(tL * tR) + 0.35f * (tL + tR)) : 0.0f;
                    const float bridgeL = (tL >= 0.40f && iR >= 80.0f) ? (0.65f * tL) : 0.0f;
                    const float bridgeR = (tR >= 0.40f && iL >= 80.0f) ? (0.65f * tR) : 0.0f;
                    tRow[j] = std::max(B, std::max(bridgeL, bridgeR));
                    sbRow[j] = (tL >= 0.22f && tR >= 0.22f) ? 1.0f : 0.0f;
                }
            }
        });

        cv::GaussianBlur(T, Ts, cv::Size(3, 7), 0.6, 1.5);
        cv::GaussianBlur(strongBoth, strongBothS, cv::Size(1, 5), 0.0, 1.0);

        // 同面前置表面支配：要求触发点为 Ts 局部极大峰，彻底消除高亮光条前缘裙边自遮挡！
        constexpr int kMarginJ = 5;
        for (int y = 0; y < H; ++y) {
            float *tsRow = Ts.ptr<float>(y);
            const float *sbRow = strongBothS.ptr<float>(y);
            if (qp.closerIsLowJ) {
                int jf = -1;
                for (int j = 1; j <= D - 2; ++j) {
                    if (tsRow[j] >= 0.50f && sbRow[j] >= 0.50f &&
                        tsRow[j] >= tsRow[j - 1] && tsRow[j] >= tsRow[j + 1]) {
                        jf = j;
                        break;
                    }
                }
                if (jf >= 0) {
                    for (int j = jf + kMarginJ; j < D; ++j)
                        tsRow[j] *= 0.16f;
                }
            } else {
                int jf = -1;
                for (int j = D - 2; j >= 1; --j) {
                    if (tsRow[j] >= 0.50f && sbRow[j] >= 0.50f &&
                        tsRow[j] >= tsRow[j - 1] && tsRow[j] >= tsRow[j + 1]) {
                        jf = j;
                        break;
                    }
                }
                if (jf >= 0) {
                    const int endJ = jf - kMarginJ;
                    for (int j = 0; j < endJ; ++j)
                        tsRow[j] *= 0.16f;
                }
            }
        }

        // 1D Viterbi 动态规划（状态 0..D-1 为视差槽，状态 D 为 EMPTY 空行）
        ws.frontBonus.resize(static_cast<Sz>(D));
        const float invDm1 = 1.0f / static_cast<float>(std::max(1, D - 1));
        for (int j = 0; j < D; ++j) {
            const float jNorm = static_cast<float>(j) * invDm1;
            ws.frontBonus[static_cast<Sz>(j)] = qp.closerIsLowJ ? (1.0f - jNorm) : jNorm;
        }

        constexpr float kNegInf = -1e9f;
        constexpr float kLamSmooth = 0.105f;
        constexpr float kCStep = 1.50f;
        constexpr float kCOpen = 1.10f;
        constexpr float kCClose = 1.10f;
        constexpr int kMaxStep = 3;

        ws.prevDp.assign(static_cast<Sz>(D + 1), kNegInf);
        ws.curDp.assign(static_cast<Sz>(D + 1), kNegInf);
        ws.prevDp[static_cast<Sz>(D)] = 0.0f;
        ws.back.assign(static_cast<Sz>(H) * static_cast<Sz>(D + 1), static_cast<std::int16_t>(D));

        for (int y = 0; y < H; ++y) {
            const float *tsRow = Ts.ptr<float>(y);
            std::int16_t *bkRow = ws.back.data() + static_cast<Sz>(y) * static_cast<Sz>(D + 1);

            int bestAnyJ = 0;
            float bestAnyVal = ws.prevDp[0];
            for (int j = 1; j < D; ++j) {
                if (ws.prevDp[static_cast<Sz>(j)] > bestAnyVal) {
                    bestAnyVal = ws.prevDp[static_cast<Sz>(j)];
                    bestAnyJ = j;
                }
            }
            const float jumpVal = bestAnyVal - kCStep;
            const float openVal = ws.prevDp[static_cast<Sz>(D)] - kCOpen;

            for (int j = 0; j < D; ++j) {
                float bestVal = kNegInf;
                int bestSrc = j;
                const int k0 = std::max(0, j - kMaxStep);
                const int k1 = std::min(D - 1, j + kMaxStep);
                for (int k = k0; k <= k1; ++k) {
                    const float cand = ws.prevDp[static_cast<Sz>(k)] - kLamSmooth * static_cast<float>(std::abs(k - j));
                    if (cand > bestVal) {
                        bestVal = cand;
                        bestSrc = k;
                    }
                }
                if (jumpVal > bestVal) {
                    bestVal = jumpVal;
                    bestSrc = bestAnyJ;
                }
                if (openVal > bestVal) {
                    bestVal = openVal;
                    bestSrc = D;
                }
                const float tv = tsRow[j];
                const float nodeSc = tv + ((tv > 0.12f) ? 0.03f * ws.frontBonus[static_cast<Sz>(j)] : 0.0f) - 0.18f;
                ws.curDp[static_cast<Sz>(j)] = bestVal + nodeSc;
                bkRow[j] = static_cast<std::int16_t>(bestSrc);
            }

            const float stayEmpty = ws.prevDp[static_cast<Sz>(D)];
            const float closeSeg = bestAnyVal - kCClose;
            if (stayEmpty >= closeSeg) {
                ws.curDp[static_cast<Sz>(D)] = stayEmpty;
                bkRow[D] = static_cast<std::int16_t>(D);
            } else {
                ws.curDp[static_cast<Sz>(D)] = closeSeg;
                bkRow[D] = static_cast<std::int16_t>(bestAnyJ);
            }
            ws.prevDp.swap(ws.curDp);
        }

        int st = 0;
        float bestEnd = ws.prevDp[0];
        for (int j = 1; j <= D; ++j) {
            if (ws.prevDp[static_cast<Sz>(j)] > bestEnd) {
                bestEnd = ws.prevDp[static_cast<Sz>(j)];
                st = j;
            }
        }
        ws.path.assign(static_cast<Sz>(H), D);
        for (int y = H - 1; y >= 0; --y) {
            ws.path[static_cast<Sz>(y)] = st;
            st = static_cast<int>(ws.back[static_cast<Sz>(y) * static_cast<Sz>(D + 1) + static_cast<Sz>(st)]);
        }

        ws.rowTs.assign(static_cast<Sz>(H), 0.0f);
        ws.lit.assign(static_cast<Sz>(H), 0);
        int lastLit = -1;
        for (int y = 0; y < H; ++y) {
            const int j = ws.path[static_cast<Sz>(y)];
            if (j < D) {
                const float tv = Ts.at<float>(y, j);
                ws.rowTs[static_cast<Sz>(y)] = tv;
                if (tv >= 0.16f) {
                    ws.lit[static_cast<Sz>(y)] = 1;
                    if (lastLit >= 0) {
                        const int gap = y - lastLit;
                        if (gap > 1 && gap <= 6 &&
                            std::abs(j - ws.path[static_cast<Sz>(lastLit)]) <= 5) {
                            for (int yy = lastLit + 1; yy < y; ++yy)
                                ws.lit[static_cast<Sz>(yy)] = 1;
                        }
                    }
                    lastLit = y;
                }
            }
        }

        ws.candL.assign(static_cast<Sz>(H), kV12Nan);
        ws.candR.assign(static_cast<Sz>(H), kV12Nan);
        ws.promSum.assign(static_cast<Sz>(H), 0.0f);

        for (int y = 0; y < H; ++y) {
            if (!ws.lit[static_cast<Sz>(y)])
                continue;
            const int j = ws.path[static_cast<Sz>(y)];
            if (j >= D) {
                ws.lit[static_cast<Sz>(y)] = 0;
                continue;
            }
            double dSub = static_cast<double>(ws.disps[static_cast<Sz>(j)]);
            if (j > 0 && j < D - 1) {
                const float *tsRow = Ts.ptr<float>(y);
                const double v0 = tsRow[j - 1], v1 = tsRow[j], v2 = tsRow[j + 1];
                const double den = v0 - 2.0 * v1 + v2;
                if (den < -1e-5)
                    dSub += std::clamp(0.5 * (v0 - v2) / den, -0.5, 0.5) * static_cast<double>(kStepD);
            }
            const double uL0 = plane.b * dSub + plane.c * static_cast<double>(y) + plane.u0;
            const double uR0 = uL0 - dSub;
            if (uL0 < 3.0 || uL0 >= static_cast<double>(W - 3) ||
                uR0 < 3.0 || uR0 >= static_cast<double>(W - 3)) {
                ws.lit[static_cast<Sz>(y)] = 0;
                continue;
            }
            const auto rLeft = refineSubpixelSafe(leftRect.ptr<std::uint8_t>(y),
                                                  ws.mL.rmapPtr(y),
                                                  W, uL0);
            const auto rRight = refineSubpixelSafe(rightRect.ptr<std::uint8_t>(y),
                                                   ws.mR.rmapPtr(y),
                                                   W, uR0);
            ws.candL[static_cast<Sz>(y)] = rLeft.first;
            ws.candR[static_cast<Sz>(y)] = rRight.first;
            ws.promSum[static_cast<Sz>(y)] = rLeft.second + rRight.second;
        }

        // 片段级背景截断与门限过滤
        ws.seg.clear();
        auto flushSeg = [&] {
            if (!ws.seg.empty()) {
                int a = 0;
                int bIdx = static_cast<int>(ws.seg.size()) - 1;
                while (a <= bIdx &&
                       (ws.promSum[static_cast<Sz>(ws.seg[static_cast<Sz>(a)])] < 2.0f ||
                        (ws.promSum[static_cast<Sz>(ws.seg[static_cast<Sz>(a)])] < 9.5f &&
                         ws.rowTs[static_cast<Sz>(ws.seg[static_cast<Sz>(a)])] < 0.42f))) {
                    ++a;
                }
                while (bIdx >= a &&
                       (ws.promSum[static_cast<Sz>(ws.seg[static_cast<Sz>(bIdx)])] < 2.0f ||
                        (ws.promSum[static_cast<Sz>(ws.seg[static_cast<Sz>(bIdx)])] < 9.5f &&
                         ws.rowTs[static_cast<Sz>(ws.seg[static_cast<Sz>(bIdx)])] < 0.42f))) {
                    --bIdx;
                }
                const int segLen = bIdx - a + 1;
                if (segLen >= 7) {
                    ws.pBuf.clear();
                    ws.pBuf.reserve(static_cast<Sz>(segLen));
                    for (int k = a; k <= bIdx; ++k)
                        ws.pBuf.push_back(ws.promSum[static_cast<Sz>(ws.seg[static_cast<Sz>(k)])]);
                    if (v12PercentileInPlace(ws.pBuf, 0.80) >= 12.0) {
                        for (int k = a; k <= bIdx; ++k) {
                            const Sz yy = static_cast<Sz>(ws.seg[static_cast<Sz>(k)]);
                            res.left[yy] = ws.candL[yy];
                            res.right[yy] = ws.candR[yy];
                        }
                    }
                }
                ws.seg.clear();
            }
        };

        for (int y = 0; y < H; ++y) {
            if (!ws.lit[static_cast<Sz>(y)]) {
                flushSeg();
                continue;
            }
            if (!ws.seg.empty() &&
                std::abs(ws.path[static_cast<Sz>(y)] - ws.path[static_cast<Sz>(ws.seg.back())]) > 5) {
                flushSeg();
            }
            ws.seg.push_back(y);
        }
        flushSeg();

        return res;
    }
};

} // namespace

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV12Extractor() {
    return std::make_unique<FastNarrowRidgeV12Extractor>();
}

} // namespace luma
