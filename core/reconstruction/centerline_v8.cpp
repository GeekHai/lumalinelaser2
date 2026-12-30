#include "centerline.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

namespace luma {
namespace {

constexpr double kV8Nan = std::numeric_limits<double>::quiet_NaN();

struct V8Candidate {
    double x = 0.0;
    float peak = 0.0f;
    float dogB = 0.0f;
    float dogN = 0.0f;
    float fwhm = 0.0f;
    float bgMin = 0.0f;
    double score = 0.0;
};

struct V8TrackPt {
    int y = 0;
    int candIdx = 0;
    V8Candidate c;
};

struct V8Tracklet {
    std::vector<V8TrackPt> pts;
    int y0 = 0;
    int y1 = 0;
    double slope = 0.0;
    double qual = 0.0;
    double medPk = 0.0;
    int length = 0;
};

struct V8QParams {
    double q00 = 0.0, q03 = 0.0;
    double q11 = 0.0, q13 = 0.0;
    double q23 = 0.0;
    double q32 = 0.0, q33 = 0.0;
    double baseline = 0.0;
    double crX = 0.0;
    double minZ = 10.0;
    double maxZ = 1200.0;
    bool valid = false;
};

V8QParams v8ParseQ(const cv::Mat &Q) {
    V8QParams qp;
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
    qp.baseline = std::abs(1.0 / qp.q32);
    qp.crX = 1.0 / qp.q32;
    qp.minZ = std::max(10.0, 0.25 * qp.baseline);
    qp.maxZ = std::max(1200.0, 35.0 * qp.baseline);
    qp.valid = (qp.baseline > 1e-3 && qp.baseline < 10000.0);
    return qp;
}

inline bool v8Triangulate(const V8QParams &qp, double uL, double uR, double y, cv::Vec3d &p3) {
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

inline bool v8ValidLaserPlane(const cv::Vec3d &nv, double dv, const V8QParams &qp) {
    if (nv[0] < 0.60 || std::abs(nv[1]) > 0.25)
        return false;
    // 反相机光心平面硬约束：物理激光平面不能经过左光心 (0,0,0) 或右光心 (CR_x, 0, 0)
    const double dL = std::abs(dv);
    const double dR = std::abs(nv[0] * qp.crX + dv);
    return dL >= 0.15 * qp.baseline && dR >= 0.15 * qp.baseline;
}

template <typename T>
inline double v8MedianInPlace(std::vector<T> &v) {
    if (v.empty())
        return 0.0;
    const std::size_t n = v.size();
    const std::size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double hi = static_cast<double>(v[mid]);
    if (n % 2 == 1)
        return hi;
    const auto loIt = std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (static_cast<double>(*loIt) + hi);
}

// 双尺度自适应 SNR 窄脊候选检测（并行逐行前缀和，O(W)/行）
std::vector<std::vector<V8Candidate>> v8ExtractCandidates(const cv::Mat &gray) {
    const int H = gray.rows;
    const int W = gray.cols;
    std::vector<std::vector<V8Candidate>> rowCands(static_cast<std::size_t>(H));
    if (H <= 0 || W < 12)
        return rowCands;

    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range &range) {
        std::vector<float> s3(static_cast<std::size_t>(W));
        std::vector<float> s5(static_cast<std::size_t>(W));
        std::vector<float> pref(static_cast<std::size_t>(W + 1), 0.0f);
        std::vector<float> dogB(static_cast<std::size_t>(W));
        std::vector<float> dogN(static_cast<std::size_t>(W));
        std::vector<float> absSamples;
        absSamples.reserve(static_cast<std::size_t>(W / 8 + 2));

        auto rep = [W](const std::uint8_t *r, int idx) -> float {
            return static_cast<float>(r[std::clamp(idx, 0, W - 1)]);
        };

        for (int y = range.start; y < range.end; ++y) {
            const std::uint8_t *row = gray.ptr<std::uint8_t>(y);
            pref[0] = 0.0f;
            for (int x = 0; x < W; ++x)
                pref[static_cast<std::size_t>(x + 1)] = pref[static_cast<std::size_t>(x)] + static_cast<float>(row[x]);

            auto boxMean = [&](int x, int halfWin, int winLen) -> float {
                const int lo = x - halfWin;
                const int hi = x + halfWin;
                float sum = 0.0f;
                const int clo = std::max(0, lo);
                const int chi = std::min(W - 1, hi);
                if (lo < 0)
                    sum += static_cast<float>(-lo) * static_cast<float>(row[0]);
                if (hi >= W)
                    sum += static_cast<float>(hi - (W - 1)) * static_cast<float>(row[W - 1]);
                sum += pref[static_cast<std::size_t>(chi + 1)] - pref[static_cast<std::size_t>(clo)];
                return sum / static_cast<float>(winLen);
            };

            for (int x = 0; x < W; ++x) {
                const float g0 = static_cast<float>(row[x]);
                const float gl1 = rep(row, x - 1);
                const float gr1 = rep(row, x + 1);
                const float gl2 = rep(row, x - 2);
                const float gr2 = rep(row, x + 2);
                const float v3 = (gl1 + 2.0f * g0 + gr1) * 0.25f;
                const float v8 = (gl2 + 2.0f * gl1 + 3.0f * g0 + 2.0f * gr1 + gr2) / 9.0f;
                s3[static_cast<std::size_t>(x)] = v3;
                s5[static_cast<std::size_t>(x)] = v8;
                dogB[static_cast<std::size_t>(x)] = v8 - boxMean(x, 15, 31);
                dogN[static_cast<std::size_t>(x)] = v3 - boxMean(x, 5, 11);
            }

            absSamples.clear();
            for (int x = 0; x < W; x += 8)
                absSamples.push_back(std::abs(dogB[static_cast<std::size_t>(x)]));
            const float mad = static_cast<float>(v8MedianInPlace(absSamples));
            const float sigma = std::max(1.2f, 1.4826f * mad);
            const float thrB = std::max(4.5f, 2.8f * sigma);
            const float thrN = std::max(5.8f, 3.4f * sigma);

            auto isLocalPeak = [W](const std::vector<float> &arr, int x, float thr) -> bool {
                const float v = arr[static_cast<std::size_t>(x)];
                if (v < thr)
                    return false;
                if (v < arr[static_cast<std::size_t>(x - 1)] || v <= arr[static_cast<std::size_t>(x + 1)])
                    return false;
                const int lo = std::max(0, x - 2);
                const int hi = std::min(W - 1, x + 2);
                for (int k = lo; k <= hi; ++k) {
                    if (arr[static_cast<std::size_t>(k)] > v)
                        return false;
                }
                return true;
            };

            auto &cs = rowCands[static_cast<std::size_t>(y)];
            for (int x = 4; x < W - 4; ++x) {
                const bool pkB = isLocalPeak(dogB, x, thrB);
                const bool pkN = isLocalPeak(dogN, x, thrN);
                if (!pkB && !pkN)
                    continue;

                const float pv = static_cast<float>(row[x]);
                const float db = dogB[static_cast<std::size_t>(x)];
                const float dn = dogN[static_cast<std::size_t>(x)];

                const int lbg0 = std::max(0, x - 14);
                const int lbg1 = std::max(1, x - 3);
                float lbg = static_cast<float>(row[lbg0]);
                for (int k = lbg0 + 1; k < lbg1; ++k)
                    lbg = std::min(lbg, static_cast<float>(row[k]));

                const int rbg0 = std::min(W - 1, x + 4);
                const int rbg1 = std::min(W, x + 15);
                float rbg = static_cast<float>(row[rbg0]);
                for (int k = rbg0 + 1; k < rbg1; ++k)
                    rbg = std::min(rbg, static_cast<float>(row[k]));

                const float bgMin = std::min(lbg, rbg);

                float lval = pv;
                if (x > 0) {
                    const int lv0 = std::max(0, x - 4);
                    lval = static_cast<float>(row[lv0]);
                    for (int k = lv0 + 1; k < x; ++k)
                        lval = std::min(lval, static_cast<float>(row[k]));
                }
                float rval = pv;
                if (x + 1 < W) {
                    const int rv1 = std::min(W, x + 5);
                    rval = static_cast<float>(row[x + 1]);
                    for (int k = x + 2; k < rv1; ++k)
                        rval = std::min(rval, static_cast<float>(row[k]));
                }
                const float vprom = std::min(pv - lval, pv - rval);
                const float mprom = std::max(pv - lval, pv - rval);

                const float pclean = s3[static_cast<std::size_t>(x)] - bgMin;
                if (pclean < std::max(6.0f, 3.8f * sigma))
                    continue;
                if (bgMin > 80.0f && vprom < 12.0f)
                    continue;
                if (db < thrB && (vprom < 8.0f || mprom < 18.0f))
                    continue;

                const float base = std::max(bgMin, std::min(lval, rval));
                const float half = base + 0.5f * std::max(4.0f, pv - base);
                int lx = x, rx = x;
                while (lx > 0 && static_cast<float>(row[lx - 1]) >= half &&
                       static_cast<int>(row[lx - 1]) <= static_cast<int>(row[lx]) + 2 &&
                       x - lx < 18) {
                    --lx;
                }
                while (rx < W - 1 && static_cast<float>(row[rx + 1]) >= half &&
                       static_cast<int>(row[rx + 1]) <= static_cast<int>(row[rx]) + 2 &&
                       rx - x < 18) {
                    ++rx;
                }
                float fw = static_cast<float>(rx - lx + 1);
                if (fw > 18.0f)
                    continue;

                double xSub = static_cast<double>(x);
                if (pv >= 248.0f) {
                    int slx = x, srx = x;
                    while (slx > 0 && row[slx - 1] >= 245 && x - slx < 12)
                        --slx;
                    while (srx < W - 1 && row[srx + 1] >= 245 && srx - x < 12)
                        ++srx;
                    xSub = 0.5 * static_cast<double>(slx + srx);
                    fw = std::max(fw, static_cast<float>(srx - slx + 1));
                } else {
                    const int rad = std::min(2, std::max(1, static_cast<int>(fw * 0.5f)));
                    const int x0 = std::max(0, x - rad);
                    const int x1 = std::min(W, x + rad + 1);
                    double wSum = 0.0, wxSum = 0.0;
                    for (int k = x0; k < x1; ++k) {
                        const double w = (dn >= 6.0f)
                            ? std::max(0.0, static_cast<double>(dogN[static_cast<std::size_t>(k)]))
                            : std::max(0.0, static_cast<double>(row[k]) - static_cast<double>(bgMin));
                        wSum += w;
                        wxSum += w * static_cast<double>(k);
                    }
                    if (wSum > 1e-6)
                        xSub = wxSum / wSum;
                }

                const double eff = std::min(static_cast<double>(pclean), 65.0) * 0.4 +
                                   std::max(std::min(static_cast<double>(db), 55.0),
                                            std::min(static_cast<double>(dn), 55.0)) * 0.6;
                const double satPen = (pv >= 245.0f) ? 0.55 : ((pv >= 210.0f) ? 0.80 : 1.0);
                const double score = eff / (1.0 + 0.30 * std::max(0.0, static_cast<double>(fw) - 3.0)) *
                                     satPen / (1.0 + 0.03 * std::max(0.0, static_cast<double>(bgMin) - 20.0));
                cs.push_back({xSub, pv, db, dn, fw, bgMin, score});
            }

            if (cs.size() > 1) {
                std::sort(cs.begin(), cs.end(), [](const V8Candidate &a, const V8Candidate &b) {
                    return a.score > b.score;
                });
                std::vector<V8Candidate> kept;
                kept.reserve(cs.size());
                for (const auto &c : cs) {
                    bool ok = true;
                    for (const auto &k : kept) {
                        if (std::abs(c.x - k.x) < 2.5) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        kept.push_back(c);
                }
                std::sort(kept.begin(), kept.end(), [](const V8Candidate &a, const V8Candidate &b) {
                    return a.x < b.x;
                });
                cs.swap(kept);
            }
        }
    });
    return rowCands;
}

// 构建带 X 交叉分裂的轨迹段
std::vector<V8Tracklet> v8BuildTracklets(const std::vector<std::vector<V8Candidate>> &rowCands) {
    const int H = static_cast<int>(rowCands.size());
    std::vector<std::vector<V8TrackPt>> active;
    std::vector<std::vector<V8TrackPt>> finished;

    struct LinkPair {
        double dist = 0.0;
        std::size_t ti = 0;
        std::size_t ci = 0;
    };

    for (int y = 0; y < H; ++y) {
        std::vector<std::vector<V8TrackPt>> alive;
        alive.reserve(active.size());
        for (auto &tr : active) {
            if (y - tr.back().y > 6)
                finished.push_back(std::move(tr));
            else
                alive.push_back(std::move(tr));
        }
        active.swap(alive);

        const auto &cs = rowCands[static_cast<std::size_t>(y)];
        if (cs.empty())
            continue;

        const std::size_t nA = active.size();
        const std::size_t nC = cs.size();
        std::vector<double> preds(nA, 0.0);
        for (std::size_t ti = 0; ti < nA; ++ti) {
            const auto &tr = active[ti];
            if (tr.size() >= 4) {
                const std::size_t cnt = std::min<std::size_t>(tr.size(), 18);
                const std::size_t start = tr.size() - cnt;
                double ym = 0.0, xm = 0.0;
                for (std::size_t k = start; k < tr.size(); ++k) {
                    ym += static_cast<double>(tr[k].y);
                    xm += tr[k].c.x;
                }
                ym /= static_cast<double>(cnt);
                xm /= static_cast<double>(cnt);
                double num = 0.0, den = 0.0;
                for (std::size_t k = start; k < tr.size(); ++k) {
                    const double dy = static_cast<double>(tr[k].y) - ym;
                    num += dy * (tr[k].c.x - xm);
                    den += dy * dy;
                }
                const double sl = (den > 1e-6) ? (num / den) : 0.0;
                preds[ti] = xm + sl * (static_cast<double>(y) - ym);
            } else {
                preds[ti] = tr.back().c.x;
            }
        }

        std::vector<LinkPair> pairs;
        std::vector<int> tCnt(nA, 0);
        std::vector<int> cCnt(nC, 0);
        for (std::size_t ti = 0; ti < nA; ++ti) {
            const int dy = y - active[ti].back().y;
            const double px = preds[ti];
            const double gate = 2.8 + 0.9 * static_cast<double>(dy);
            const double stepGate = std::max(3.5, 2.2 * static_cast<double>(dy));
            const double lastX = active[ti].back().c.x;
            for (std::size_t ci = 0; ci < nC; ++ci) {
                const double d = std::abs(cs[ci].x - px);
                if (d <= gate && std::abs(cs[ci].x - lastX) <= stepGate)
                    pairs.push_back({d, ti, ci});
                if (active[ti].size() >= 8 && d <= 5.5) {
                    ++tCnt[ti];
                    ++cCnt[ci];
                }
            }
        }

        std::vector<std::uint8_t> split(nA, 0);
        for (std::size_t ti = 0; ti < nA; ++ti) {
            if (tCnt[ti] >= 2)
                split[ti] = 1;
            if (active[ti].size() >= 8) {
                for (std::size_t ci = 0; ci < nC; ++ci) {
                    if (cCnt[ci] >= 2 && std::abs(cs[ci].x - preds[ti]) <= 5.5) {
                        split[ti] = 1;
                        break;
                    }
                }
            }
        }
        for (std::size_t i = 0; i < nA; ++i) {
            if (active[i].size() < 8)
                continue;
            for (std::size_t j = i + 1; j < nA; ++j) {
                if (active[j].size() >= 8 && std::abs(preds[i] - preds[j]) < 4.5) {
                    split[i] = 1;
                    split[j] = 1;
                }
            }
        }

        std::sort(pairs.begin(), pairs.end(), [](const LinkPair &a, const LinkPair &b) {
            return a.dist < b.dist;
        });
        std::vector<std::uint8_t> usedT = split;
        std::vector<std::uint8_t> usedC(nC, 0);
        for (const auto &p : pairs) {
            if (usedT[p.ti] || usedC[p.ci])
                continue;
            usedT[p.ti] = 1;
            usedC[p.ci] = 1;
            active[p.ti].push_back({y, static_cast<int>(p.ci), cs[p.ci]});
        }

        std::vector<std::vector<V8TrackPt>> nextActive;
        nextActive.reserve(nA + nC);
        for (std::size_t ti = 0; ti < nA; ++ti) {
            if (split[ti])
                finished.push_back(std::move(active[ti]));
            else
                nextActive.push_back(std::move(active[ti]));
        }
        for (std::size_t ci = 0; ci < nC; ++ci) {
            if (!usedC[ci])
                nextActive.push_back({{y, static_cast<int>(ci), cs[ci]}});
        }
        active.swap(nextActive);
    }
    for (auto &tr : active)
        finished.push_back(std::move(tr));

    std::vector<V8Tracklet> out;
    std::vector<double> absRes, bgs, scs, pks;
    for (auto &tr : finished) {
        if (tr.size() < 6)
            continue;
        double ym = 0.0, xm = 0.0;
        for (const auto &p : tr) {
            ym += static_cast<double>(p.y);
            xm += p.c.x;
        }
        const double invN = 1.0 / static_cast<double>(tr.size());
        ym *= invN;
        xm *= invN;
        double num = 0.0, den = 0.0;
        for (const auto &p : tr) {
            const double dy = static_cast<double>(p.y) - ym;
            num += dy * (p.c.x - xm);
            den += dy * dy;
        }
        const double sl = (den > 1e-6) ? (num / den) : 0.0;

        absRes.clear();
        bgs.clear();
        scs.clear();
        pks.clear();
        absRes.reserve(tr.size());
        bgs.reserve(tr.size());
        scs.reserve(tr.size());
        pks.reserve(tr.size());
        for (const auto &p : tr) {
            absRes.push_back(std::abs(p.c.x - (xm + sl * (static_cast<double>(p.y) - ym))));
            bgs.push_back(p.c.bgMin);
            scs.push_back(p.c.score);
            pks.push_back(p.c.peak);
        }
        const double res = v8MedianInPlace(absRes);
        if (res > 2.2 && tr.size() < 40)
            continue;
        const double medBg = v8MedianInPlace(bgs);
        if (medBg > 35.0 && tr.size() < 40)
            continue;
        const double medSc = v8MedianInPlace(scs);
        const double medPk = v8MedianInPlace(pks);
        const int len = static_cast<int>(tr.size());
        const double qual = std::pow(static_cast<double>(std::min(len, 400)), 0.85) * medSc / (1.0 + 0.5 * res);
        V8Tracklet tk;
        tk.y0 = tr.front().y;
        tk.y1 = tr.back().y;
        tk.slope = sl;
        tk.qual = qual;
        tk.medPk = medPk;
        tk.length = len;
        tk.pts = std::move(tr);
        out.push_back(std::move(tk));
    }

    std::sort(out.begin(), out.end(), [](const V8Tracklet &a, const V8Tracklet &b) {
        return a.qual > b.qual;
    });
    return out;
}

// 升级 5：角度多样化在线秩-2 激光平面束（适配 1,500+ 帧慢速实时扫描，防止基向量坍塌）
struct V8PlanePencil {
    std::deque<cv::Vec4d> planes;
    bool hasBasis = false;
    cv::Vec4d b0{0.0, 0.0, 0.0, 0.0};
    cv::Vec4d b1{0.0, 0.0, 0.0, 0.0};

    void clear() {
        planes.clear();
        hasBasis = false;
        b0 = cv::Vec4d(0.0, 0.0, 0.0, 0.0);
        b1 = cv::Vec4d(0.0, 0.0, 0.0, 0.0);
    }

    void add(const cv::Vec3d &nv, double dv) {
        // 角度多样化准入：与库中任一已有平面夹角 >= ~0.20° (|dot| <= 0.999994) 或 |d 差| >= 0.25 mm
        for (const auto &p : planes) {
            const double dotN = std::abs(p[0] * nv[0] + p[1] * nv[1] + p[2] * nv[2]);
            if (dotN > 0.999994 && std::abs(p[3] - dv) < 0.25)
                return;
        }
        planes.emplace_back(nv[0], nv[1], nv[2], dv);
        if (planes.size() > 96)
            planes.pop_front();
        if (planes.size() >= 2) {
            // 仅做 4x4 对称 M^T M 特征分解（O(16*N)），绝不使用 FULL_UV SVD
            cv::Mat MtM = cv::Mat::zeros(4, 4, CV_64F);
            for (const auto &p : planes) {
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        MtM.at<double>(r, c) += p[r] * p[c];
            }
            cv::Mat evals, evecs;
            cv::eigen(MtM, evals, evecs); // 降序排列
            const double s1 = std::sqrt(std::max(0.0, evals.at<double>(1, 0)));
            if (s1 > 0.02) {
                for (int c = 0; c < 4; ++c) {
                    b0[c] = evecs.at<double>(0, c);
                    b1[c] = evecs.at<double>(1, c);
                }
                hasBasis = true;
            }
        }
    }

    bool fit1Dof(const std::vector<cv::Vec3d> &pts,
                 const std::vector<double> &ws,
                 const V8QParams &qp,
                 cv::Vec3d &outN,
                 double &outD,
                 double &outMedRes,
                 int &outInCnt) const {
        if (!hasBasis || pts.size() < 10 || pts.size() != ws.size())
            return false;
        const std::size_t n = pts.size();
        std::vector<double> c0(n), c1(n);
        double s2 = 0.0, c2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const cv::Vec3d &p = pts[i];
            const double v0 = b0[0] * p[0] + b0[1] * p[1] + b0[2] * p[2] + b0[3];
            const double v1 = b1[0] * p[0] + b1[1] * p[1] + b1[2] * p[2] + b1[3];
            c0[i] = v0;
            c1[i] = v1;
            const double ang = std::atan2(-v0, v1);
            s2 += ws[i] * std::sin(2.0 * ang);
            c2 += ws[i] * std::cos(2.0 * ang);
        }
        double th = 0.5 * std::atan2(s2, c2);
        std::vector<double> resBuf;
        resBuf.reserve(n);

        for (int iter = 0; iter < 2; ++iter) {
            const cv::Vec4d vec = std::cos(th) * b0 + std::sin(th) * b1;
            cv::Vec3d nv(vec[0], vec[1], vec[2]);
            const double nm = cv::norm(nv);
            if (nm < 1e-9)
                return false;
            nv /= nm;
            double dv = vec[3] / nm;
            if (nv[0] < 0.0) {
                nv = -nv;
                dv = -dv;
            }
            resBuf.clear();
            for (std::size_t i = 0; i < n; ++i)
                resBuf.push_back(std::abs(nv.dot(pts[i]) + dv));
            const double med = v8MedianInPlace(resBuf);
            const double tol = std::max(0.30, 2.5 * med);

            double a00 = 0.0, a01 = 0.0, a11 = 0.0;
            int inCnt = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (std::abs(nv.dot(pts[i]) + dv) < tol) {
                    const double w = ws[i];
                    a00 += w * c0[i] * c0[i];
                    a01 += w * c0[i] * c1[i];
                    a11 += w * c1[i] * c1[i];
                    ++inCnt;
                }
            }
            if (inCnt < 10)
                break;
            // 2x2 对称矩阵 A^T A 闭式解析最小特征方向（零堆分配）
            th = 0.5 * std::atan2(2.0 * a01, a00 - a11) + 1.5707963267948966;
        }

        const cv::Vec4d vec = std::cos(th) * b0 + std::sin(th) * b1;
        cv::Vec3d nv(vec[0], vec[1], vec[2]);
        const double nm = cv::norm(nv);
        if (nm < 1e-9)
            return false;
        nv /= nm;
        double dv = vec[3] / nm;
        if (nv[0] < 0.0) {
            nv = -nv;
            dv = -dv;
        }
        if (!v8ValidLaserPlane(nv, dv, qp))
            return false;

        resBuf.clear();
        int inCnt = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double r = std::abs(nv.dot(pts[i]) + dv);
            resBuf.push_back(r);
            if (r < 0.30)
                ++inCnt;
        }
        outN = nv;
        outD = dv;
        outMedRes = v8MedianInPlace(resBuf);
        outInCnt = inCnt;
        return true;
    }
};

struct V8PlaneInfo {
    cv::Vec3d n{1.0, 0.0, 0.0};
    double d = 0.0;
    double sv1 = 0.0;
    double medRes = 0.0;
    int inCnt = 0;
};

struct V8SheetModel {
    bool valid = false;
    double yMid = 0.0;
    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0; // c3 为有效极线行偏移 δy (px)
    double mresSheet = 0.0;
};

struct V8TrackRef {
    double qual = 0.0;
    int length = 0;
    double medPk = 255.0;
    double localSlope = 0.0;
    bool hasSlope = false;
};

// 单目 1D Viterbi DP 选线（供 extract() 及无 Q 矩阵场景使用）
std::vector<double> v8ExtractMono(const cv::Mat &gray) {
    const int H = gray.rows;
    std::vector<double> out(static_cast<std::size_t>(H), kV8Nan);
    if (gray.empty() || gray.type() != CV_8UC1 || H <= 0 || gray.cols < 12)
        return out;

    const auto cands = v8ExtractCandidates(gray);
    const auto tracks = v8BuildTracklets(cands);

    std::vector<std::vector<double>> qMap(static_cast<std::size_t>(H));
    for (int y = 0; y < H; ++y)
        qMap[static_cast<std::size_t>(y)].assign(cands[static_cast<std::size_t>(y)].size(), 0.0);
    for (const auto &tr : tracks) {
        for (const auto &p : tr.pts) {
            if (p.candIdx >= 0 && p.candIdx < static_cast<int>(qMap[static_cast<std::size_t>(p.y)].size()))
                qMap[static_cast<std::size_t>(p.y)][static_cast<std::size_t>(p.candIdx)] = tr.qual;
        }
    }

    std::vector<std::vector<double>> dpScores(static_cast<std::size_t>(H));
    std::vector<std::vector<std::pair<int, int>>> dpPrev(static_cast<std::size_t>(H));
    int lastValidY = -1;

    for (int y = 0; y < H; ++y) {
        const auto &cs = cands[static_cast<std::size_t>(y)];
        if (cs.empty())
            continue;
        std::vector<double> curDp(cs.size(), 0.0);
        std::vector<std::pair<int, int>> curPr(cs.size(), {-1, -1});
        for (std::size_t k = 0; k < cs.size(); ++k) {
            const double q = qMap[static_cast<std::size_t>(y)][k];
            curDp[k] = cs[k].score * (0.4 + 0.3 * std::log1p(q));
        }

        if (lastValidY >= 0) {
            const int dy = y - lastValidY;
            const auto &prevCs = cands[static_cast<std::size_t>(lastValidY)];
            const auto &prevDp = dpScores[static_cast<std::size_t>(lastValidY)];
            const int bestPrevK = static_cast<int>(
                std::distance(prevDp.begin(), std::max_element(prevDp.begin(), prevDp.end())));
            if (dy <= 12) {
                const double jumpBase = prevDp[static_cast<std::size_t>(bestPrevK)] - 16.0;
                for (std::size_t k = 0; k < cs.size(); ++k) {
                    const double u = curDp[k];
                    double bestVal = jumpBase + u;
                    std::pair<int, int> bestFrom{lastValidY, bestPrevK};
                    for (std::size_t pk = 0; pk < prevCs.size(); ++pk) {
                        const double dx = std::abs(cs[k].x - prevCs[pk].x);
                        if (dx <= 2.5 * static_cast<double>(dy) + 1.5) {
                            const double v = prevDp[pk] + u - 2.0 * dx / std::max(1.0, static_cast<double>(dy));
                            if (v > bestVal) {
                                bestVal = v;
                                bestFrom = {lastValidY, static_cast<int>(pk)};
                            }
                        }
                    }
                    curDp[k] = bestVal;
                    curPr[k] = bestFrom;
                }
            } else {
                for (std::size_t k = 0; k < cs.size(); ++k) {
                    curDp[k] = prevDp[static_cast<std::size_t>(bestPrevK)] + curDp[k];
                    curPr[k] = {lastValidY, bestPrevK};
                }
            }
        }
        dpScores[static_cast<std::size_t>(y)] = std::move(curDp);
        dpPrev[static_cast<std::size_t>(y)] = std::move(curPr);
        lastValidY = y;
    }

    if (lastValidY >= 0) {
        int y = lastValidY;
        const auto &lastDp = dpScores[static_cast<std::size_t>(y)];
        int k = static_cast<int>(
            std::distance(lastDp.begin(), std::max_element(lastDp.begin(), lastDp.end())));
        while (y >= 0 && k >= 0) {
            out[static_cast<std::size_t>(y)] = cands[static_cast<std::size_t>(y)][static_cast<std::size_t>(k)].x;
            const auto prev = dpPrev[static_cast<std::size_t>(y)][static_cast<std::size_t>(k)];
            y = prev.first;
            k = prev.second;
        }
    }

    std::vector<std::vector<int>> segs;
    std::vector<int> cur;
    for (int y = 0; y < H; ++y) {
        if (!std::isfinite(out[static_cast<std::size_t>(y)]))
            continue;
        if (cur.empty()) {
            cur.push_back(y);
        } else {
            const int py = cur.back();
            const int dy = y - py;
            const double dx = std::abs(out[static_cast<std::size_t>(y)] - out[static_cast<std::size_t>(py)]);
            if (dy <= 6 && dx <= 4.0 + 1.5 * static_cast<double>(dy)) {
                cur.push_back(y);
            } else {
                segs.push_back(std::move(cur));
                cur = {y};
            }
        }
    }
    if (!cur.empty())
        segs.push_back(std::move(cur));

    std::vector<std::uint8_t> keep(static_cast<std::size_t>(H), 0);
    for (const auto &sg : segs) {
        if (sg.size() >= 6) {
            for (int y : sg)
                keep[static_cast<std::size_t>(y)] = 1;
        }
    }
    for (int y = 0; y < H; ++y) {
        if (!keep[static_cast<std::size_t>(y)])
            out[static_cast<std::size_t>(y)] = kV8Nan;
    }
    return out;
}

class FastNarrowRidgeV8Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v8"; }
    std::string displayName() const override {
        return "双目高置信度零误点法 v8 (宁缺毋滥·极净平面·150FPS+)";
    }

    std::vector<double> extract(const cv::Mat &rectifiedGray,
                                const CenterlineConfig & /*config*/) const override {
        return v8ExtractMono(rectifiedGray);
    }

    StereoCenterlineResult extractStereo(const cv::Mat &leftRectifiedGray,
                                         const cv::Mat &rightRectifiedGray,
                                         const CenterlineConfig & /*config*/,
                                         const cv::Mat &Q) const override {
        StereoCenterlineResult result;
        const int H = leftRectifiedGray.rows;
        const int W = leftRectifiedGray.cols;
        result.left.assign(static_cast<std::size_t>(std::max(0, H)), kV8Nan);
        result.right.assign(static_cast<std::size_t>(std::max(0, H)), kV8Nan);
        if (leftRectifiedGray.empty() || rightRectifiedGray.empty() ||
            leftRectifiedGray.type() != CV_8UC1 || rightRectifiedGray.type() != CV_8UC1 ||
            leftRectifiedGray.size() != rightRectifiedGray.size() || H <= 0 || W < 12) {
            return result;
        }

        const V8QParams qp = v8ParseQ(Q);
        if (!qp.valid) {
            result.left = v8ExtractMono(leftRectifiedGray);
            result.right = v8ExtractMono(rightRectifiedGray);
            return result;
        }

        const auto cL = v8ExtractCandidates(leftRectifiedGray);
        const auto cR = v8ExtractCandidates(rightRectifiedGray);
        const auto tL = v8BuildTracklets(cL);
        const auto tR = v8BuildTracklets(cR);

        std::vector<std::vector<V8TrackRef>> qL(static_cast<std::size_t>(H));
        std::vector<std::vector<V8TrackRef>> qR(static_cast<std::size_t>(H));
        for (int y = 0; y < H; ++y) {
            qL[static_cast<std::size_t>(y)].resize(cL[static_cast<std::size_t>(y)].size());
            qR[static_cast<std::size_t>(y)].resize(cR[static_cast<std::size_t>(y)].size());
        }
        auto computeTrackLocalSlope = [](const std::vector<V8TrackPt> &pts, std::size_t idx) -> double {
            const int n = static_cast<int>(pts.size());
            if (n < 4)
                return 0.0;
            const int k = static_cast<int>(idx);
            auto fitWin = [&](int i0, int i1, double &sl, double &meanAbsRes) -> bool {
                const int cnt = i1 - i0 + 1;
                if (cnt < 2)
                    return false;
                double ym = 0.0, xm = 0.0;
                for (int i = i0; i <= i1; ++i) {
                    ym += static_cast<double>(pts[static_cast<std::size_t>(i)].y);
                    xm += pts[static_cast<std::size_t>(i)].c.x;
                }
                const double inv = 1.0 / static_cast<double>(cnt);
                ym *= inv;
                xm *= inv;
                double num = 0.0, den = 0.0;
                for (int i = i0; i <= i1; ++i) {
                    const double dy = static_cast<double>(pts[static_cast<std::size_t>(i)].y) - ym;
                    num += dy * (pts[static_cast<std::size_t>(i)].c.x - xm);
                    den += dy * dy;
                }
                if (den < 1e-6)
                    return false;
                sl = num / den;
                double errSum = 0.0;
                for (int i = i0; i <= i1; ++i) {
                    const double dy = static_cast<double>(pts[static_cast<std::size_t>(i)].y) - ym;
                    errSum += std::abs(pts[static_cast<std::size_t>(i)].c.x - (xm + sl * dy));
                }
                meanAbsRes = errSum * inv;
                return true;
            };
            double slFull = 0.0, resFull = 0.0;
            if (!fitWin(std::max(0, k - 8), std::min(n - 1, k + 8), slFull, resFull))
                return 0.0;
            double bestSl = slFull;
            if (k >= 6 && n - 1 - k >= 6 && resFull > 0.35) {
                double slPre = 0.0, resPre = 1e18;
                double slPost = 0.0, resPost = 1e18;
                const bool okPre = fitWin(std::max(0, k - 10), k, slPre, resPre);
                const bool okPost = fitWin(k, std::min(n - 1, k + 10), slPost, resPost);
                if (okPre && okPost)
                    bestSl = (resPre <= resPost) ? slPre : slPost;
                else if (okPre)
                    bestSl = slPre;
                else if (okPost)
                    bestSl = slPost;
            }
            return std::clamp(bestSl, -2.0, 2.0);
        };

        for (const auto &tr : tL) {
            const bool hasSl = (tr.length >= 8);
            for (std::size_t k = 0; k < tr.pts.size(); ++k) {
                const auto &p = tr.pts[k];
                const double sl = hasSl ? computeTrackLocalSlope(tr.pts, k) : 0.0;
                qL[static_cast<std::size_t>(p.y)][static_cast<std::size_t>(p.candIdx)] = {tr.qual, tr.length, tr.medPk, sl, hasSl};
            }
        }
        for (const auto &tr : tR) {
            const bool hasSl = (tr.length >= 8);
            for (std::size_t k = 0; k < tr.pts.size(); ++k) {
                const auto &p = tr.pts[k];
                const double sl = hasSl ? computeTrackLocalSlope(tr.pts, k) : 0.0;
                qR[static_cast<std::size_t>(p.y)][static_cast<std::size_t>(p.candIdx)] = {tr.qual, tr.length, tr.medPk, sl, hasSl};
            }
        }

        bool hasPrevPlane = false;
        cv::Vec3d prevN(1.0, 0.0, 0.0);
        double prevD = 0.0;
        V8PlanePencil localPencil;
        const auto now = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(cacheMutex_);
            const double ageSec = std::chrono::duration<double>(now - cache_.stamp).count();
            if (cache_.width != W || cache_.height != H ||
                std::abs(cache_.baselineMm - qp.baseline) > 1e-3 ||
                ageSec > 15.0) {
                cache_.hasPrevPlane = false;
                cache_.pencil.clear();
                cache_.width = W;
                cache_.height = H;
                cache_.baselineMm = qp.baseline;
            }
            hasPrevPlane = cache_.hasPrevPlane;
            prevN = cache_.prevN;
            prevD = cache_.prevD;
            localPencil = cache_.pencil;
        }

        // 重叠轨迹段三维采样 + 升级 5：前置表面深度偏置权重
        struct Sample {
            int y = 0;
            cv::Vec3d p3;
            double w = 0.0;
            bool cleanS = false;
            double sL = 0.0;
            double sR = 0.0;
            bool slopeOk = false;
        };
        struct Group {
            double score = 0.0;
            std::vector<int> idx;
        };
        std::vector<Sample> samps;
        std::vector<Group> grps;
        std::vector<double> rowMinZ(static_cast<std::size_t>(H), std::numeric_limits<double>::infinity());
        const std::size_t maxTL = std::min<std::size_t>(tL.size(), 18);
        const std::size_t maxTR = std::min<std::size_t>(tR.size(), 18);
        std::vector<int> lRowToPt(static_cast<std::size_t>(H), -1);

        for (std::size_t li = 0; li < maxTL; ++li) {
            const auto &tl = tL[li];
            for (int k = 0; k < static_cast<int>(tl.pts.size()); ++k)
                lRowToPt[static_cast<std::size_t>(tl.pts[static_cast<std::size_t>(k)].y)] = k;

            for (std::size_t ri = 0; ri < maxTR; ++ri) {
                const auto &tr = tR[ri];
                const double bq = std::sqrt(std::max(0.0, tl.qual * tr.qual));
                std::vector<int> gi;
                for (const auto &pr : tr.pts) {
                    const int lk = lRowToPt[static_cast<std::size_t>(pr.y)];
                    if (lk < 0)
                        continue;
                    const auto &clPt = tl.pts[static_cast<std::size_t>(lk)];
                    const auto &cl = clPt.c;
                    const auto &cr = pr.c;
                    cv::Vec3d p3;
                    if (!v8Triangulate(qp, cl.x, cr.x, static_cast<double>(pr.y), p3))
                        continue;
                    const bool cleanS = (cl.peak < 175.0f && cr.peak < 175.0f &&
                                         cl.fwhm <= 3.8f && cr.fwhm <= 3.8f);
                    const double satL = (cl.peak >= 230.0f) ? 2.5 : ((cl.peak >= 190.0f) ? 0.5 : 0.0);
                    const double satR = (cr.peak >= 230.0f) ? 2.5 : ((cr.peak >= 190.0f) ? 0.5 : 0.0);
                    const double wL = 1.0 / (1.0 + 0.6 * std::max(0.0, static_cast<double>(cl.fwhm) - 3.0) + satL);
                    const double wR = 1.0 / (1.0 + 0.6 * std::max(0.0, static_cast<double>(cr.fwhm) - 3.0) + satR);
                    const double w = std::sqrt(std::max(1.0, bq)) * wL * wR;
                    const auto &infoL = qL[static_cast<std::size_t>(pr.y)][static_cast<std::size_t>(clPt.candIdx)];
                    const auto &infoR = qR[static_cast<std::size_t>(pr.y)][static_cast<std::size_t>(pr.candIdx)];
                    const bool slopeOk = (tl.length >= 10 && tr.length >= 10 && infoL.hasSlope && infoR.hasSlope);
                    gi.push_back(static_cast<int>(samps.size()));
                    samps.push_back({pr.y, p3, w, cleanS, infoL.localSlope, infoR.localSlope, slopeOk});
                    if (tl.length >= 10 && tr.length >= 10 && cl.fwhm <= 5.0f && cr.fwhm <= 5.0f) {
                        double &mz = rowMinZ[static_cast<std::size_t>(pr.y)];
                        if (p3[2] < mz)
                            mz = p3[2];
                    }
                }
                if (gi.size() >= 8)
                    grps.push_back({bq * static_cast<double>(gi.size()), std::move(gi)});
            }

            for (const auto &pl : tl.pts)
                lRowToPt[static_cast<std::size_t>(pl.y)] = -1;
        }
        // 降权同行明显位于前沿真实表面之后的候选样本（抑制后壁/虚像拉偏平面）
        for (auto &s : samps) {
            const double mz = rowMinZ[static_cast<std::size_t>(s.y)];
            if (std::isfinite(mz) && s.p3[2] > mz + 2.5)
                s.w *= 0.25;
        }
        std::sort(grps.begin(), grps.end(), [](const Group &a, const Group &b) {
            return a.score > b.score;
        });

        bool hasPlane = false;
        V8PlaneInfo plane;
        V8SheetModel sheet;

        if (samps.size() >= 20 && !grps.empty()) {
            std::vector<double> rowBestSc(static_cast<std::size_t>(H), -1.0);
            std::vector<int> rowBestIdx(static_cast<std::size_t>(H), -1);
            std::vector<int> touchedRows;
            touchedRows.reserve(static_cast<std::size_t>(H));

            auto scorePlane = [&](const cv::Vec3d &nv, double dv) -> double {
                if (!v8ValidLaserPlane(nv, dv, qp))
                    return -1.0;
                int inlCnt = 0;
                touchedRows.clear();
                for (std::size_t i = 0; i < samps.size(); ++i) {
                    const double d = std::abs(nv.dot(samps[i].p3) + dv);
                    if (d < 0.25) {
                        ++inlCnt;
                        const double sc = samps[i].w * std::exp(-0.5 * (d / 0.10) * (d / 0.10));
                        const int yy = samps[i].y;
                        if (rowBestSc[static_cast<std::size_t>(yy)] < 0.0)
                            touchedRows.push_back(yy);
                        if (sc > rowBestSc[static_cast<std::size_t>(yy)])
                            rowBestSc[static_cast<std::size_t>(yy)] = sc;
                    }
                }
                double tot = 0.0;
                for (int yy : touchedRows) {
                    tot += rowBestSc[static_cast<std::size_t>(yy)];
                    rowBestSc[static_cast<std::size_t>(yy)] = -1.0;
                }
                if (inlCnt < 15)
                    return -1.0;
                if (hasPrevPlane && std::abs(nv.dot(prevN)) > 0.996 && std::abs(dv - prevD) < 3.5)
                    tot *= 1.20;
                return tot;
            };

            double bestSc = -1.0;
            cv::Vec3d bestN(1.0, 0.0, 0.0);
            double bestD = 0.0;

            if (localPencil.hasBasis) {
                std::vector<cv::Vec3d> tp;
                std::vector<double> tw;
                const std::size_t nG = std::min<std::size_t>(grps.size(), 8);
                for (std::size_t g = 0; g < nG; ++g) {
                    for (int idx : grps[g].idx) {
                        tp.push_back(samps[static_cast<std::size_t>(idx)].p3);
                        tw.push_back(samps[static_cast<std::size_t>(idx)].w);
                    }
                }
                if (tp.size() >= 15) {
                    cv::Vec3d fn;
                    double fd = 0.0, fm = 0.0;
                    int fc = 0;
                    if (localPencil.fit1Dof(tp, tw, qp, fn, fd, fm, fc)) {
                        const double sc = scorePlane(fn, fd);
                        if (sc > bestSc) {
                            bestSc = sc;
                            bestN = fn;
                            bestD = fd;
                        }
                    }
                }
            }

            if (hasPrevPlane) {
                std::vector<double> ds;
                ds.reserve(samps.size());
                for (const auto &s : samps)
                    ds.push_back(-prevN.dot(s.p3));
                const double dm = v8MedianInPlace(ds);
                const double sc = scorePlane(prevN, dm);
                if (sc > bestSc) {
                    bestSc = sc;
                    bestN = prevN;
                    bestD = dm;
                }
            }

            std::uint64_t seed = 1234567ULL ^ (static_cast<std::uint64_t>(samps.size()) * 2654435761ULL);
            seed ^= static_cast<std::uint64_t>(std::llround(samps.front().p3[0] * 100.0));
            seed ^= static_cast<std::uint64_t>(std::llround(samps.back().p3[2] * 100.0)) << 16;
            std::mt19937_64 rng(seed);

            const std::size_t nTG = std::min<std::size_t>(grps.size(), 12);
            std::vector<int> pool;
            for (std::size_t g = 0; g < nTG; ++g)
                pool.insert(pool.end(), grps[g].idx.begin(), grps[g].idx.end());

            for (int it = 0; it < 180; ++it) {
                int i0 = -1, i1 = -1, i2 = -1;
                if (nTG >= 2 && it < 130) {
                    std::uniform_int_distribution<std::size_t> dG(0, nTG - 1);
                    const std::size_t ga = dG(rng);
                    std::size_t gb = dG(rng);
                    if (gb == ga)
                        gb = (gb + 1) % nTG;
                    const auto &va = grps[ga].idx;
                    const auto &vb = grps[gb].idx;
                    if (va.size() < 2 || vb.empty())
                        continue;
                    std::uniform_int_distribution<std::size_t> dA(0, va.size() - 1);
                    const std::size_t pA0 = dA(rng);
                    std::size_t pA1 = dA(rng);
                    if (pA1 == pA0)
                        pA1 = (pA1 + 1) % va.size();
                    std::uniform_int_distribution<std::size_t> dB(0, vb.size() - 1);
                    i0 = va[pA0];
                    i1 = va[pA1];
                    i2 = vb[dB(rng)];
                } else {
                    if (pool.size() < 3)
                        break;
                    std::uniform_int_distribution<std::size_t> dP(0, pool.size() - 1);
                    const std::size_t k0 = dP(rng);
                    std::size_t k1 = dP(rng);
                    if (k1 == k0)
                        k1 = (k1 + 1) % pool.size();
                    std::size_t k2 = dP(rng);
                    if (k2 == k0 || k2 == k1)
                        k2 = (k2 + 1) % pool.size();
                    if (k2 == k0 || k2 == k1)
                        k2 = (k2 + 1) % pool.size();
                    i0 = pool[k0];
                    i1 = pool[k1];
                    i2 = pool[k2];
                }

                const cv::Vec3d &p0 = samps[static_cast<std::size_t>(i0)].p3;
                const cv::Vec3d &p1 = samps[static_cast<std::size_t>(i1)].p3;
                const cv::Vec3d &p2 = samps[static_cast<std::size_t>(i2)].p3;
                cv::Vec3d nv = (p1 - p0).cross(p2 - p0);
                const double nm = cv::norm(nv);
                if (nm < 10.0)
                    continue;
                nv /= nm;
                if (nv[0] < 0.0)
                    nv = -nv;
                const double dv = -nv.dot(p0);
                const double sc = scorePlane(nv, dv);
                if (sc > bestSc) {
                    bestSc = sc;
                    bestN = nv;
                    bestD = dv;
                }
            }

            if (bestSc > 0.0) {
                cv::Vec3d curN = bestN;
                double curD = bestD;
                double curTol = 0.25;
                double finalSv1 = 0.0, finalMed = 9.9;
                int finalCnt = 0;

                for (int stage = 0; stage < 2; ++stage) {
                    touchedRows.clear();
                    for (std::size_t i = 0; i < samps.size(); ++i) {
                        const double d = std::abs(curN.dot(samps[i].p3) + curD);
                        if (d < curTol) {
                            const double sk = samps[i].w * std::exp(-0.5 * (d / 0.10) * (d / 0.10));
                            const int yy = samps[i].y;
                            if (rowBestSc[static_cast<std::size_t>(yy)] < 0.0)
                                touchedRows.push_back(yy);
                            if (sk > rowBestSc[static_cast<std::size_t>(yy)]) {
                                rowBestSc[static_cast<std::size_t>(yy)] = sk;
                                rowBestIdx[static_cast<std::size_t>(yy)] = static_cast<int>(i);
                            }
                        }
                    }
                    std::vector<int> sel;
                    sel.reserve(touchedRows.size());
                    for (int yy : touchedRows) {
                        sel.push_back(rowBestIdx[static_cast<std::size_t>(yy)]);
                        rowBestSc[static_cast<std::size_t>(yy)] = -1.0;
                        rowBestIdx[static_cast<std::size_t>(yy)] = -1;
                    }
                    if (sel.size() < 15)
                        break;

                    std::vector<cv::Vec3d> pin;
                    std::vector<double> win;
                    pin.reserve(sel.size());
                    win.reserve(sel.size());
                    cv::Vec3d mu(0.0, 0.0, 0.0);
                    double wSum = 0.0;
                    for (int k : sel) {
                        const auto &s = samps[static_cast<std::size_t>(k)];
                        const double d = std::abs(curN.dot(s.p3) + curD);
                        const double wk = s.w / (1.0 + (d / 0.08) * (d / 0.08));
                        pin.push_back(s.p3);
                        win.push_back(wk);
                        mu += wk * s.p3;
                        wSum += wk;
                    }
                    if (wSum <= 1e-12)
                        break;
                    mu /= wSum;

                    cv::Mat cov = cv::Mat::zeros(3, 3, CV_64F);
                    for (std::size_t i = 0; i < pin.size(); ++i) {
                        const cv::Vec3d dif = pin[i] - mu;
                        const double wn = win[i] / wSum;
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                cov.at<double>(r, c) += wn * dif[r] * dif[c];
                    }
                    cv::Mat evals, evecs;
                    cv::eigen(cov, evals, evecs); // 降序：evals[1] 次大，evecs.row(2) 为法向
                    const double sv1 = std::sqrt(std::max(0.0, evals.at<double>(1, 0)));
                    cv::Vec3d nv(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
                    const double nm = cv::norm(nv);
                    if (nm < 1e-12)
                        break;
                    nv /= nm;
                    if (nv[0] < 0.0)
                        nv = -nv;
                    const double dv = -nv.dot(mu);

                    if (sv1 > 1.2 && v8ValidLaserPlane(nv, dv, qp)) {
                        curN = nv;
                        curD = dv;
                        finalSv1 = sv1;
                        std::vector<double> rBuf;
                        rBuf.reserve(pin.size());
                        for (const auto &p : pin)
                            rBuf.push_back(std::abs(curN.dot(p) + curD));
                        finalMed = v8MedianInPlace(rBuf);
                        finalCnt = static_cast<int>(sel.size());
                        curTol = std::min(0.20, std::max(0.11, 2.5 * finalMed));
                    } else {
                        if (localPencil.hasBasis) {
                            cv::Vec3d fn;
                            double fd = 0.0, fm = 0.0;
                            int fc = 0;
                            if (localPencil.fit1Dof(pin, win, qp, fn, fd, fm, fc)) {
                                curN = fn;
                                curD = fd;
                                finalSv1 = 9.9;
                                finalMed = fm;
                                finalCnt = fc;
                            }
                        }
                        break;
                    }
                }

                if (finalCnt >= 15 && v8ValidLaserPlane(curN, curD, qp)) {
                    plane = {curN, curD, finalSv1, finalMed, finalCnt};
                    hasPlane = true;

                    {
                        std::lock_guard<std::mutex> lock(cacheMutex_);
                        cache_.hasPrevPlane = true;
                        cache_.prevN = curN;
                        cache_.prevD = curD;
                        cache_.width = W;
                        cache_.height = H;
                        cache_.baselineMm = qp.baseline;
                        cache_.stamp = now;
                        if (finalCnt >= 80 && finalSv1 > 2.5 && finalMed < 0.10)
                            cache_.pencil.add(curN, curD);
                    }

                    // 干净点 4 参数物理光面模型拟合（二次微曲 + 极线垂直偏移项 δy·(bE·Z/q23)·sR）
                    sheet.mresSheet = finalMed;
                    const double aEf = curN[0] * qp.q00 + curD * qp.q32;
                    const double bEf = -curD * qp.q32;
                    const double cEf = curN[1] * qp.q11;
                    touchedRows.clear();
                    for (std::size_t i = 0; i < samps.size(); ++i) {
                        if (!samps[i].cleanS)
                            continue;
                        const double sa = curN.dot(samps[i].p3) + curD;
                        const double asa = std::abs(sa);
                        if (asa >= 0.80)
                            continue;
                        const int yy = samps[i].y;
                        if (rowBestSc[static_cast<std::size_t>(yy)] < 0.0) {
                            touchedRows.push_back(yy);
                            rowBestSc[static_cast<std::size_t>(yy)] = asa;
                            rowBestIdx[static_cast<std::size_t>(yy)] = static_cast<int>(i);
                        } else if (asa < rowBestSc[static_cast<std::size_t>(yy)]) {
                            rowBestSc[static_cast<std::size_t>(yy)] = asa;
                            rowBestIdx[static_cast<std::size_t>(yy)] = static_cast<int>(i);
                        }
                    }
                    std::vector<int> sb;
                    sb.reserve(touchedRows.size());
                    for (int yy : touchedRows) {
                        sb.push_back(rowBestIdx[static_cast<std::size_t>(yy)]);
                        rowBestSc[static_cast<std::size_t>(yy)] = -1.0;
                        rowBestIdx[static_cast<std::size_t>(yy)] = -1;
                    }
                    if (sb.size() >= 80) {
                        std::vector<double> ys;
                        ys.reserve(sb.size());
                        double yMin = 1e18, yMax = -1e18;
                        for (int k : sb) {
                            const double yv = samps[static_cast<std::size_t>(k)].p3[1];
                            ys.push_back(yv);
                            yMin = std::min(yMin, yv);
                            yMax = std::max(yMax, yv);
                        }
                        if (yMax - yMin > 40.0) {
                            const double ym = v8MedianInPlace(ys);
                            const std::size_t m = sb.size();
                            std::vector<double> dys(m), rvs(m), phis(m);
                            for (std::size_t i = 0; i < m; ++i) {
                                const auto &s = samps[static_cast<std::size_t>(sb[i])];
                                dys[i] = s.p3[1] - ym;
                                rvs[i] = curN.dot(s.p3) + curD;
                                double phi = 0.0;
                                if (s.slopeOk && std::abs(bEf) > 1e-6) {
                                    const double sRFromL = -(aEf * s.sL + cEf) / bEf;
                                    if (std::abs(s.sR - sRFromL) <= 0.28)
                                        phi = (bEf * s.p3[2] / qp.q23) * s.sR;
                                }
                                phis[i] = phi;
                            }

                            auto solve4 = [&](double cPrev[4], bool usePrev, double cOut[4]) -> bool {
                                cv::Mat AtWA = cv::Mat::zeros(4, 4, CV_64F);
                                cv::Vec4d AtWr(0.0, 0.0, 0.0, 0.0);
                                for (std::size_t i = 0; i < m; ++i) {
                                    const double dy = dys[i];
                                    const double rv = rvs[i];
                                    const double phi = phis[i];
                                    double hw = 1.0;
                                    if (!usePrev) {
                                        hw = 1.0 / (1.0 + (rv / 0.25) * (rv / 0.25));
                                    } else {
                                        const double pred = cPrev[0] + cPrev[1] * dy + cPrev[2] * dy * dy + cPrev[3] * phi;
                                        const double err = rv - pred;
                                        hw = 1.0 / (1.0 + (err / 0.06) * (err / 0.06));
                                    }
                                    const double a[4] = {1.0, dy, dy * dy, phi};
                                    for (int r = 0; r < 4; ++r) {
                                        AtWr[r] += hw * a[r] * rv;
                                        for (int c = 0; c < 4; ++c)
                                            AtWA.at<double>(r, c) += hw * a[r] * a[c];
                                    }
                                }
                                AtWA.at<double>(0, 0) += 10.0;
                                AtWA.at<double>(1, 1) += 1.0;
                                AtWA.at<double>(2, 2) += 100.0;
                                AtWA.at<double>(3, 3) += 2e-4;
                                cv::Mat rhs(4, 1, CV_64F);
                                for (int r = 0; r < 4; ++r)
                                    rhs.at<double>(r, 0) = AtWr[r];
                                cv::Mat coef;
                                if (!cv::solve(AtWA, rhs, coef, cv::DECOMP_CHOLESKY))
                                    return false;
                                for (int r = 0; r < 4; ++r)
                                    cOut[r] = coef.at<double>(r, 0);
                                return true;
                            };

                            double c1[4] = {0.0, 0.0, 0.0, 0.0};
                            double c2v[4] = {0.0, 0.0, 0.0, 0.0};
                            bool ok4 = solve4(c1, false, c1) && solve4(c1, true, c2v);
                            if (ok4 && std::isfinite(c2v[2]) && std::abs(c2v[2]) <= 3.5e-4 &&
                                std::isfinite(c2v[3]) && std::abs(c2v[3]) <= 18.0) {
                                sheet.valid = true;
                                sheet.yMid = ym;
                                sheet.c0 = c2v[0];
                                sheet.c1 = c2v[1];
                                sheet.c2 = c2v[2];
                                sheet.c3 = c2v[3];
                            } else {
                                // 若仅 c3 越界，退回 3 参数二次微曲模型
                                cv::Mat AtWA3 = cv::Mat::zeros(3, 3, CV_64F);
                                cv::Vec3d AtWr3(0.0, 0.0, 0.0);
                                for (std::size_t i = 0; i < m; ++i) {
                                    const double dy = dys[i];
                                    const double rv = rvs[i];
                                    const double hw = 1.0 / (1.0 + (rv / 0.25) * (rv / 0.25));
                                    const double a[3] = {1.0, dy, dy * dy};
                                    for (int r = 0; r < 3; ++r) {
                                        AtWr3[r] += hw * a[r] * rv;
                                        for (int c = 0; c < 3; ++c)
                                            AtWA3.at<double>(r, c) += hw * a[r] * a[c];
                                    }
                                }
                                AtWA3.at<double>(0, 0) += 10.0;
                                AtWA3.at<double>(1, 1) += 1.0;
                                AtWA3.at<double>(2, 2) += 100.0;
                                cv::Mat rhs3(3, 1, CV_64F);
                                for (int r = 0; r < 3; ++r)
                                    rhs3.at<double>(r, 0) = AtWr3[r];
                                cv::Mat coef3;
                                if (cv::solve(AtWA3, rhs3, coef3, cv::DECOMP_CHOLESKY)) {
                                    const double q2 = coef3.at<double>(2, 0);
                                    if (std::isfinite(q2) && std::abs(q2) <= 3.5e-4) {
                                        sheet.valid = true;
                                        sheet.yMid = ym;
                                        sheet.c0 = coef3.at<double>(0, 0);
                                        sheet.c1 = coef3.at<double>(1, 0);
                                        sheet.c2 = q2;
                                        sheet.c3 = 0.0;
                                    }
                                }
                            }
                            if (sheet.valid) {
                                std::vector<double> rSheet;
                                rSheet.reserve(m);
                                for (std::size_t i = 0; i < m; ++i) {
                                    const double dy = dys[i];
                                    const double pred = sheet.c0 + sheet.c1 * dy + sheet.c2 * dy * dy + sheet.c3 * phis[i];
                                    rSheet.push_back(std::abs(rvs[i] - pred));
                                }
                                sheet.mresSheet = v8MedianInPlace(rSheet);
                            }
                        }
                    }
                }
            } else if (localPencil.hasBasis) {
                std::vector<cv::Vec3d> tp;
                std::vector<double> tw;
                const std::size_t nG = std::min<std::size_t>(grps.size(), 4);
                for (std::size_t g = 0; g < nG; ++g) {
                    for (int idx : grps[g].idx) {
                        tp.push_back(samps[static_cast<std::size_t>(idx)].p3);
                        tw.push_back(samps[static_cast<std::size_t>(idx)].w);
                    }
                }
                if (tp.size() >= 15) {
                    cv::Vec3d fn;
                    double fd = 0.0, fm = 0.0;
                    int fc = 0;
                    if (localPencil.fit1Dof(tp, tw, qp, fn, fd, fm, fc)) {
                        plane = {fn, fd, 9.9, fm, fc};
                        hasPlane = true;
                        std::lock_guard<std::mutex> lock(cacheMutex_);
                        cache_.hasPrevPlane = true;
                        cache_.prevN = fn;
                        cache_.prevD = fd;
                        cache_.width = W;
                        cache_.height = H;
                        cache_.baselineMm = qp.baseline;
                        cache_.stamp = now;
                    }
                }
            }
        }

        auto hasConnectedGlare = [W](const std::uint8_t *row, double x0, float bgMin) -> bool {
            const int ix = std::clamp(static_cast<int>(std::lround(x0)), 0, W - 1);
            const int bgI = static_cast<int>(bgMin);
            const int thr3 = std::max(60, bgI + 38);
            const int thrFar = std::max(65, bgI + 38);
            const int valleyThr = bgI + 12;
            for (int dir : {-1, 1}) {
                int valley = static_cast<int>(row[ix]);
                for (int d = 1; d <= 8; ++d) {
                    const int k = ix + dir * d;
                    if (k < 0 || k >= W)
                        break;
                    const int v = static_cast<int>(row[k]);
                    if (d == 3 && v >= thr3 && valley >= valleyThr)
                        return true;
                    if (d >= 4 && v >= thrFar && valley >= valleyThr)
                        return true;
                    valley = std::min(valley, v);
                }
            }
            return false;
        };
        auto maxRaw3 = [W](const std::uint8_t *row, double x0) -> int {
            const int ix = std::clamp(static_cast<int>(std::lround(x0)), 0, W - 1);
            const int lo = std::max(0, ix - 1);
            const int hi = std::min(W - 1, ix + 1);
            int mx = 0;
            for (int k = lo; k <= hi; ++k)
                mx = std::max(mx, static_cast<int>(row[k]));
            return mx;
        };

        if (hasPlane) {
            const cv::Vec3d &nv = plane.n;
            const double dv = plane.d;
            const double mres = plane.medRes;
            const double mresS = sheet.valid ? sheet.mresSheet : mres;
            const double aE = nv[0] * qp.q00 + dv * qp.q32;
            const double bE = -dv * qp.q32;
            const double cE = nv[1] * qp.q11;

            // 4 参数物理光面残差（消除二次微曲与残余极线行偏移）
            auto evalSheet = [&](const cv::Vec3d &p3, double sR) -> double {
                if (!sheet.valid)
                    return 0.0;
                const double dy = p3[1] - sheet.yMid;
                const double phi = (bE * p3[2] / qp.q23) * sR;
                return sheet.c0 + sheet.c1 * dy + sheet.c2 * dy * dy + sheet.c3 * phi;
            };
            auto sresSheet = [&](const cv::Vec3d &p3, double sR) -> double {
                return std::abs((nv.dot(p3) + dv) - evalSheet(p3, sR));
            };

            // 紧光面残差门（宁缺毋滥，拒绝边缘拉偏与重影）
            const double stol = std::min(0.105, std::max(0.065, 3.2 * mresS));
            const double ctol = std::min(0.18, std::max(0.11, 5.0 * mresS));
            const double sigp = std::max(0.030, 1.5 * mresS);

            // 场景有效深度下界（防止孤立极近噪点充当假前置遮挡物）
            std::vector<double> zInl;
            zInl.reserve(samps.size());
            for (const auto &s : samps) {
                if (sresSheet(s.p3, s.slopeOk ? s.sR : 0.0) < 0.30)
                    zInl.push_back(s.p3[2]);
            }
            double zFloorMin = qp.minZ;
            if (zInl.size() >= 20) {
                const std::size_t idx2 = static_cast<std::size_t>(0.02 * static_cast<double>(zInl.size() - 1));
                std::nth_element(zInl.begin(), zInl.begin() + static_cast<std::ptrdiff_t>(idx2), zInl.end());
                zFloorMin = zInl[idx2] - 8.0;
            }

            auto hasCompeting = [](const std::vector<V8Candidate> &cs, double x0, double rad) -> bool {
                for (const auto &c : cs) {
                    const double dx = std::abs(c.x - x0);
                    if (dx > 0.5 && dx <= rad)
                        return true;
                }
                return false;
            };

            // 记录存在眩光/饱和/宽肩干扰的行，用于后续眩光洞口修边
            std::vector<std::uint8_t> rowHadGlare(static_cast<std::size_t>(H), 0);
            for (int y = 0; y < H; ++y) {
                const std::uint8_t *rowL = leftRectifiedGray.ptr<std::uint8_t>(y);
                const std::uint8_t *rowR = rightRectifiedGray.ptr<std::uint8_t>(y);
                const auto &csL = cL[static_cast<std::size_t>(y)];
                const auto &csR = cR[static_cast<std::size_t>(y)];
                for (const auto &c : csL) {
                    if (c.peak >= 185.0f || c.fwhm > 4.2f ||
                        maxRaw3(rowL, c.x) >= 238 ||
                        hasConnectedGlare(rowL, c.x, c.bgMin)) {
                        rowHadGlare[static_cast<std::size_t>(y)] = 1;
                        break;
                    }
                }
                if (!rowHadGlare[static_cast<std::size_t>(y)]) {
                    for (const auto &c : csR) {
                        if (c.peak >= 185.0f || c.fwhm > 4.2f ||
                            maxRaw3(rowR, c.x) >= 238 ||
                            hasConnectedGlare(rowR, c.x, c.bgMin)) {
                            rowHadGlare[static_cast<std::size_t>(y)] = 1;
                            break;
                        }
                    }
                }
            }

            // 层 1 & 层 2：双目严格光学质量准入 + 零脑补（不注入虚拟候选、不做 4A 单侧投影覆盖）
            struct RowPair {
                double xL = 0.0, xR = 0.0;
                cv::Vec3d p3;
                double dpl = 0.0;
                double uScore = 0.0;
                int li = -1, ri = -1;
                bool isOccluder = false;
            };
            std::vector<std::vector<RowPair>> rowPairs(static_cast<std::size_t>(H));
            for (int y = 0; y < H; ++y) {
                const auto &csL = cL[static_cast<std::size_t>(y)];
                const auto &csR = cR[static_cast<std::size_t>(y)];
                if (csL.empty() || csR.empty())
                    continue;
                const std::uint8_t *rowL = leftRectifiedGray.ptr<std::uint8_t>(y);
                const std::uint8_t *rowR = rightRectifiedGray.ptr<std::uint8_t>(y);
                auto &rp = rowPairs[static_cast<std::size_t>(y)];
                for (std::size_t li = 0; li < csL.size(); ++li) {
                    const auto &cl = csL[li];
                    const auto &infoL = qL[static_cast<std::size_t>(y)][li];
                    // 左目严格干净准入
                    if (infoL.length < 10 || cl.peak >= 238.0f || maxRaw3(rowL, cl.x) >= 245 ||
                        cl.fwhm > 4.2f || cl.bgMin > 30.0f ||
                        (cl.peak - cl.bgMin) < 18.0f || cl.score < 7.5 ||
                        hasConnectedGlare(rowL, cl.x, cl.bgMin) ||
                        hasCompeting(csL, cl.x, 8.0)) {
                        continue;
                    }
                    const bool uLOk = (cl.peak < 175.0f && cl.fwhm <= 3.8f && cl.bgMin <= 22.0f &&
                                       !hasCompeting(csL, cl.x, 20.0));
                    for (std::size_t ri = 0; ri < csR.size(); ++ri) {
                        const auto &cr = csR[ri];
                        const auto &infoR = qR[static_cast<std::size_t>(y)][ri];
                        // 右目严格干净准入
                        if (infoR.length < 10 || cr.peak >= 238.0f || maxRaw3(rowR, cr.x) >= 245 ||
                            cr.fwhm > 4.2f || cr.bgMin > 30.0f ||
                            (cr.peak - cr.bgMin) < 18.0f || cr.score < 7.5 ||
                            hasConnectedGlare(rowR, cr.x, cr.bgMin) ||
                            hasCompeting(csR, cr.x, 8.0)) {
                            continue;
                        }
                        cv::Vec3d p3;
                        if (!v8Triangulate(qp, cl.x, cr.x, static_cast<double>(y), p3))
                            continue;
                        if (p3[2] < zFloorMin)
                            continue;

                        // 微分斜率一致性门
                        double sR = 0.0;
                        if (infoL.hasSlope && infoR.hasSlope && std::abs(bE) > 1e-6) {
                            const double sRFromL = -(aE * infoL.localSlope + cE) / bE;
                            if (std::abs(infoR.localSlope - sRFromL) > 0.20)
                                continue;
                            sR = infoR.localSlope;
                        } else if (infoR.hasSlope) {
                            sR = infoR.localSlope;
                        } else if (infoL.hasSlope && std::abs(bE) > 1e-6) {
                            sR = -(aE * infoL.localSlope + cE) / bE;
                        }

                        // 严苛 4 参数光面残差门
                        const double dpl = sresSheet(p3, sR);
                        const bool uROk = (cr.peak < 175.0f && cr.fwhm <= 3.8f && cr.bgMin <= 22.0f &&
                                           !hasCompeting(csR, cr.x, 20.0));
                        double su = sigp;
                        if (uLOk && uROk) {
                            if (dpl > ctol)
                                continue;
                            su = std::max(sigp, 0.10);
                        } else {
                            if (dpl > stol)
                                continue;
                        }
                        const double us = (cl.score + cr.score) *
                                          (0.4 + 0.15 * std::log1p(infoL.qual) + 0.15 * std::log1p(infoR.qual)) *
                                          std::exp(-0.5 * (dpl / su) * (dpl / su));
                        const bool isOcc = (infoL.length >= 10 && infoR.length >= 10 &&
                                            cl.fwhm <= 4.2f && cr.fwhm <= 4.2f &&
                                            cl.score >= 7.5 && cr.score >= 7.5 &&
                                            dpl <= stol && p3[2] >= zFloorMin);
                        rp.push_back({cl.x, cr.x, p3, dpl, us, static_cast<int>(li), static_cast<int>(ri), isOcc});
                    }
                }
            }

            // 层 3：紧前置面支配定律 + 歧义行直接拒识（宁空勿错）
            for (int y = 0; y < H; ++y) {
                auto &rp = rowPairs[static_cast<std::size_t>(y)];
                if (rp.size() < 2)
                    continue;
                bool hasOcc = false;
                double zFront = std::numeric_limits<double>::infinity();
                for (const auto &p : rp) {
                    if (p.isOccluder && p.p3[2] < zFront) {
                        zFront = p.p3[2];
                        hasOcc = true;
                    }
                }
                if (hasOcc) {
                    std::vector<RowPair> kept;
                    kept.reserve(rp.size());
                    for (auto p : rp) {
                        const double dzBehind = p.p3[2] - zFront;
                        if (dzBehind > 1.8)
                            continue;
                        if (dzBehind > 0.8)
                            p.uScore *= std::exp(-2.0 * dzBehind);
                        kept.push_back(p);
                    }
                    rp.swap(kept);
                }
                if (rp.size() >= 2) {
                    std::size_t bestIdx = 0;
                    for (std::size_t i = 1; i < rp.size(); ++i) {
                        if (rp[i].uScore > rp[bestIdx].uScore)
                            bestIdx = i;
                    }
                    std::size_t secondIdx = (bestIdx == 0) ? 1 : 0;
                    for (std::size_t i = 0; i < rp.size(); ++i) {
                        if (i == bestIdx)
                            continue;
                        if (rp[i].uScore > rp[secondIdx].uScore)
                            secondIdx = i;
                    }
                    if (std::abs(rp[bestIdx].p3[2] - rp[secondIdx].p3[2]) > 0.8 &&
                        rp[secondIdx].uScore > 0.55 * rp[bestIdx].uScore) {
                        rp.clear();
                    }
                }
            }

            // 层 4：保守 1D Viterbi DP
            std::vector<std::vector<double>> dpScores(static_cast<std::size_t>(H));
            std::vector<std::vector<std::pair<int, int>>> dpPrev(static_cast<std::size_t>(H));
            int lastValidY = -1;
            for (int y = 0; y < H; ++y) {
                const auto &ps = rowPairs[static_cast<std::size_t>(y)];
                if (ps.empty())
                    continue;
                std::vector<double> curDp(ps.size());
                std::vector<std::pair<int, int>> curPr(ps.size(), {-1, -1});
                for (std::size_t k = 0; k < ps.size(); ++k)
                    curDp[k] = ps[k].uScore;

                if (lastValidY >= 0) {
                    const int dy = y - lastValidY;
                    const auto &prevPs = rowPairs[static_cast<std::size_t>(lastValidY)];
                    const auto &prevDp = dpScores[static_cast<std::size_t>(lastValidY)];
                    const int bestPrevK = static_cast<int>(
                        std::distance(prevDp.begin(), std::max_element(prevDp.begin(), prevDp.end())));
                    if (dy <= 12) {
                        const double jumpBase = prevDp[static_cast<std::size_t>(bestPrevK)] - 16.0;
                        const double prevBestZ = prevPs[static_cast<std::size_t>(bestPrevK)].p3[2];
                        const double fdy = std::max(1.0, static_cast<double>(dy));
                        for (std::size_t k = 0; k < ps.size(); ++k) {
                            const auto &p = ps[k];
                            const double zJumpExtra = (p.p3[2] - prevBestZ > 3.0) ? 8.0 : 0.0;
                            double bestVal = jumpBase + p.uScore - zJumpExtra;
                            std::pair<int, int> bestFrom{lastValidY, bestPrevK};
                            for (std::size_t pk = 0; pk < prevPs.size(); ++pk) {
                                const auto &pp = prevPs[pk];
                                const double duL = std::abs(p.xL - pp.xL);
                                const double duR = std::abs(p.xR - pp.xR);
                                const double dz = std::abs(p.p3[2] - pp.p3[2]);
                                if (duL <= 2.0 * dy + 1.2 && duR <= 2.0 * dy + 1.2 && dz <= 1.0 * dy + 0.8) {
                                    const double v = prevDp[pk] + p.uScore - (1.6 * (duL + duR) + 2.2 * dz) / fdy;
                                    if (v > bestVal) {
                                        bestVal = v;
                                        bestFrom = {lastValidY, static_cast<int>(pk)};
                                    }
                                }
                            }
                            curDp[k] = bestVal;
                            curPr[k] = bestFrom;
                        }
                    } else {
                        for (std::size_t k = 0; k < ps.size(); ++k) {
                            curDp[k] = prevDp[static_cast<std::size_t>(bestPrevK)] + ps[k].uScore;
                            curPr[k] = {lastValidY, bestPrevK};
                        }
                    }
                }
                dpScores[static_cast<std::size_t>(y)] = std::move(curDp);
                dpPrev[static_cast<std::size_t>(y)] = std::move(curPr);
                lastValidY = y;
            }

            std::vector<int> chosenK(static_cast<std::size_t>(H), -1);
            if (lastValidY >= 0) {
                int y = lastValidY;
                const auto &lastDp = dpScores[static_cast<std::size_t>(y)];
                int k = static_cast<int>(
                    std::distance(lastDp.begin(), std::max_element(lastDp.begin(), lastDp.end())));
                while (y >= 0 && k >= 0) {
                    chosenK[static_cast<std::size_t>(y)] = k;
                    const auto prev = dpPrev[static_cast<std::size_t>(y)][static_cast<std::size_t>(k)];
                    y = prev.first;
                    k = prev.second;
                }
            }

            // 直接采用高置信度双目原始测量值（绝不做任何单侧投影改写）
            for (int y = 0; y < H; ++y) {
                const int ck = chosenK[static_cast<std::size_t>(y)];
                if (ck < 0)
                    continue;
                const auto &ch = rowPairs[static_cast<std::size_t>(y)][static_cast<std::size_t>(ck)];
                result.left[static_cast<std::size_t>(y)] = ch.xL;
                result.right[static_cast<std::size_t>(y)] = ch.xR;
            }

            // 层 5：严三维分段 (>=16) + 双向悬空岛守卫 + 眩光洞口修边 (3px) + 局部单侧线性尖刺剔除
            std::vector<std::vector<std::pair<int, cv::Vec3d>>> segs;
            std::vector<std::pair<int, cv::Vec3d>> cur;
            for (int y = 0; y < H; ++y) {
                if (!std::isfinite(result.left[static_cast<std::size_t>(y)]))
                    continue;
                cv::Vec3d p3;
                if (!v8Triangulate(qp, result.left[static_cast<std::size_t>(y)],
                                  result.right[static_cast<std::size_t>(y)],
                                  static_cast<double>(y), p3)) {
                    result.left[static_cast<std::size_t>(y)] = kV8Nan;
                    result.right[static_cast<std::size_t>(y)] = kV8Nan;
                    continue;
                }
                if (cur.empty()) {
                    cur.emplace_back(y, p3);
                } else {
                    const int dy = y - cur.back().first;
                    if (dy <= 4 && cv::norm(p3 - cur.back().second) <= 1.8 + 0.35 * static_cast<double>(dy)) {
                        cur.emplace_back(y, p3);
                    } else {
                        segs.push_back(std::move(cur));
                        cur = {{y, p3}};
                    }
                }
            }
            if (!cur.empty())
                segs.push_back(std::move(cur));

            std::vector<std::uint8_t> dropSeg(segs.size(), 0);
            for (std::size_t si = 0; si < segs.size(); ++si) {
                if (segs[si].size() < 16)
                    dropSeg[si] = 1;
            }

            // 双向悬空岛守卫：剔除两侧强段 (>=30) 夹着且偏差 > 1.5 mm 的悬空短段 (<=45)
            std::vector<double> devBuf;
            for (std::size_t si = 0; si < segs.size(); ++si) {
                if (dropSeg[si])
                    continue;
                const auto &sg = segs[si];
                if (sg.size() > 45)
                    continue;
                int prevIdx = -1, nextIdx = -1;
                for (int j = static_cast<int>(si) - 1; j >= 0; --j) {
                    if (!dropSeg[static_cast<std::size_t>(j)] && segs[static_cast<std::size_t>(j)].size() >= 30) {
                        prevIdx = j;
                        break;
                    }
                }
                for (std::size_t j = si + 1; j < segs.size(); ++j) {
                    if (!dropSeg[j] && segs[j].size() >= 30) {
                        nextIdx = static_cast<int>(j);
                        break;
                    }
                }
                if (prevIdx >= 0 && nextIdx >= 0) {
                    const auto &prevS = segs[static_cast<std::size_t>(prevIdx)];
                    const auto &nextS = segs[static_cast<std::size_t>(nextIdx)];
                    const int gapL = sg.front().first - prevS.back().first;
                    const int gapR = nextS.front().first - sg.back().first;
                    if (gapL <= 35 && gapR <= 35) {
                        const double y0 = static_cast<double>(prevS.back().first);
                        const double z0 = prevS.back().second[2];
                        const double y1 = static_cast<double>(nextS.front().first);
                        const double z1 = nextS.front().second[2];
                        const double span = std::max(1.0, y1 - y0);
                        devBuf.clear();
                        devBuf.reserve(sg.size());
                        for (const auto &pt : sg) {
                            const double t = (static_cast<double>(pt.first) - y0) / span;
                            const double zBridge = z0 + t * (z1 - z0);
                            devBuf.push_back(std::abs(pt.second[2] - zBridge));
                        }
                        if (v8MedianInPlace(devBuf) > 1.5)
                            dropSeg[si] = 1;
                    }
                }
            }

            std::vector<std::uint8_t> keep(static_cast<std::size_t>(H), 0);
            auto fitPredZ = [](const std::vector<std::pair<int, cv::Vec3d>> &sg,
                               std::size_t i0, std::size_t i1, double yQuery) -> double {
                const double cnt = static_cast<double>(i1 - i0);
                double ym = 0.0, zm = 0.0;
                for (std::size_t k = i0; k < i1; ++k) {
                    ym += static_cast<double>(sg[k].first);
                    zm += sg[k].second[2];
                }
                ym /= cnt;
                zm /= cnt;
                double num = 0.0, den = 0.0;
                for (std::size_t k = i0; k < i1; ++k) {
                    const double dy = static_cast<double>(sg[k].first) - ym;
                    num += dy * (sg[k].second[2] - zm);
                    den += dy * dy;
                }
                const double sl = (den > 1e-6) ? (num / den) : 0.0;
                return zm + sl * (yQuery - ym);
            };

            for (std::size_t si = 0; si < segs.size(); ++si) {
                if (dropSeg[si])
                    continue;
                const auto &sg = segs[si];
                std::size_t lo = 0;
                std::size_t hi = sg.size();

                // 眩光洞口修边（各裁去 3 行，仅在相邻 1..4 行存在眩光标记时生效）
                bool glareBefore = false;
                for (int d = 1; d <= 4; ++d) {
                    const int yy = sg.front().first - d;
                    if (yy >= 0 && rowHadGlare[static_cast<std::size_t>(yy)]) {
                        glareBefore = true;
                        break;
                    }
                }
                if (glareBefore)
                    lo = std::min(hi, lo + 3);

                bool glareAfter = false;
                for (int d = 1; d <= 4; ++d) {
                    const int yy = sg.back().first + d;
                    if (yy < H && rowHadGlare[static_cast<std::size_t>(yy)]) {
                        glareAfter = true;
                        break;
                    }
                }
                if (glareAfter)
                    hi = (hi > lo + 3) ? (hi - 3) : lo;

                if (hi - lo < 12)
                    continue;

                // 段内局部单侧线性尖刺剔除（保护真实 V 槽尖角，剔除孤立毛刺）
                for (std::size_t i = lo; i < hi; ++i) {
                    const double yq = static_cast<double>(sg[i].first);
                    const double zq = sg[i].second[2];
                    double minPredErr = std::numeric_limits<double>::infinity();
                    if (i - lo >= 5) {
                        const double zpL = fitPredZ(sg, i - 5, i, yq);
                        minPredErr = std::min(minPredErr, std::abs(zq - zpL));
                    }
                    if (hi - (i + 1) >= 5) {
                        const double zpR = fitPredZ(sg, i + 1, i + 6, yq);
                        minPredErr = std::min(minPredErr, std::abs(zq - zpR));
                    }
                    if (std::isfinite(minPredErr) && minPredErr > 0.35)
                        continue;
                    keep[static_cast<std::size_t>(sg[i].first)] = 1;
                }
            }

            for (int y = 0; y < H; ++y) {
                if (!keep[static_cast<std::size_t>(y)]) {
                    result.left[static_cast<std::size_t>(y)] = kV8Nan;
                    result.right[static_cast<std::size_t>(y)] = kV8Nan;
                } else {
                    result.left[static_cast<std::size_t>(y)] =
                        std::clamp(result.left[static_cast<std::size_t>(y)], 0.0, static_cast<double>(W - 1));
                    result.right[static_cast<std::size_t>(y)] =
                        std::clamp(result.right[static_cast<std::size_t>(y)], 0.0, static_cast<double>(W - 1));
                }
            }
        } else if (tL.size() == 1 && tR.size() == 1) {
            // 绝对无歧义单线冷启动回退（左右目各仅有唯一 1 条轨迹段，且逐行均单峰干净无眩光）
            const auto &tl = tL[0];
            const auto &tr = tR[0];
            std::vector<int> lRowToPt2(static_cast<std::size_t>(H), -1);
            for (int k = 0; k < static_cast<int>(tl.pts.size()); ++k)
                lRowToPt2[static_cast<std::size_t>(tl.pts[static_cast<std::size_t>(k)].y)] = k;

            std::vector<std::tuple<int, double, double, cv::Vec3d>> ov;
            ov.reserve(tr.pts.size());
            for (const auto &pr : tr.pts) {
                const int y = pr.y;
                const int lk = lRowToPt2[static_cast<std::size_t>(y)];
                if (lk < 0)
                    continue;
                const auto &csL = cL[static_cast<std::size_t>(y)];
                const auto &csR = cR[static_cast<std::size_t>(y)];
                if (csL.size() != 1 || csR.size() != 1)
                    continue;
                const auto &cl = tl.pts[static_cast<std::size_t>(lk)].c;
                const auto &cr = pr.c;
                const std::uint8_t *rowL = leftRectifiedGray.ptr<std::uint8_t>(y);
                const std::uint8_t *rowR = rightRectifiedGray.ptr<std::uint8_t>(y);
                if (cl.peak >= 238.0f || cr.peak >= 238.0f ||
                    maxRaw3(rowL, cl.x) >= 245 || maxRaw3(rowR, cr.x) >= 245 ||
                    cl.fwhm > 4.2f || cr.fwhm > 4.2f ||
                    cl.bgMin > 30.0f || cr.bgMin > 30.0f ||
                    (cl.peak - cl.bgMin) < 18.0f || (cr.peak - cr.bgMin) < 18.0f ||
                    cl.score < 7.5 || cr.score < 7.5 ||
                    hasConnectedGlare(rowL, cl.x, cl.bgMin) ||
                    hasConnectedGlare(rowR, cr.x, cr.bgMin)) {
                    continue;
                }
                cv::Vec3d p3;
                if (!v8Triangulate(qp, cl.x, cr.x, static_cast<double>(y), p3))
                    continue;
                ov.emplace_back(y, cl.x, cr.x, p3);
            }

            if (ov.size() >= 20) {
                std::vector<std::vector<std::size_t>> segs;
                std::vector<std::size_t> cur;
                for (std::size_t i = 0; i < ov.size(); ++i) {
                    if (cur.empty()) {
                        cur.push_back(i);
                    } else {
                        const int dy = std::get<0>(ov[i]) - std::get<0>(ov[cur.back()]);
                        const double dist = cv::norm(std::get<3>(ov[i]) - std::get<3>(ov[cur.back()]));
                        if (dy <= 4 && dist <= 1.8 + 0.35 * static_cast<double>(dy)) {
                            cur.push_back(i);
                        } else {
                            segs.push_back(std::move(cur));
                            cur = {i};
                        }
                    }
                }
                if (!cur.empty())
                    segs.push_back(std::move(cur));
                for (const auto &sg : segs) {
                    if (sg.size() < 16)
                        continue;
                    for (std::size_t i : sg) {
                        const int yy = std::get<0>(ov[i]);
                        result.left[static_cast<std::size_t>(yy)] =
                            std::clamp(std::get<1>(ov[i]), 0.0, static_cast<double>(W - 1));
                        result.right[static_cast<std::size_t>(yy)] =
                            std::clamp(std::get<2>(ov[i]), 0.0, static_cast<double>(W - 1));
                    }
                }
            }
        }
        return result;
    }

private:
    struct CacheState {
        bool hasPrevPlane = false;
        cv::Vec3d prevN{1.0, 0.0, 0.0};
        double prevD = 0.0;
        V8PlanePencil pencil;
        int width = 0;
        int height = 0;
        double baselineMm = 0.0;
        std::chrono::steady_clock::time_point stamp{};
    };
    mutable std::mutex cacheMutex_;
    mutable CacheState cache_;
};

} // namespace

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV8Extractor() {
    return std::make_unique<FastNarrowRidgeV8Extractor>();
}

} // namespace luma
