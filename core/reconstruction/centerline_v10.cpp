#include "centerline.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <random>
#include <tuple>
#include <vector>

namespace luma {
namespace {

constexpr double kV10Nan = std::numeric_limits<double>::quiet_NaN();
constexpr float kInv31 = 1.f / 31.f, kInv11 = 1.f / 11.f, kInv9 = 1.f / 9.f;
using Sz = std::size_t;

struct V10Cand {
    double x = 0.0;
    float peak = 0.f, dogB = 0.f, dogN = 0.f, fwhm = 0.f, bgMin = 0.f;
    double score = 0.0;
};
struct V10Track {
    struct Pt { int y = 0, ci = 0; V10Cand c; };
    std::vector<Pt> pts;
    double slope = 0.0, qual = 0.0, medPk = 0.0;
    int length = 0;
};
struct V10QParams {
    double q00 = 0, q03 = 0, q11 = 0, q13 = 0, q23 = 0, q32 = 0, q33 = 0;
    double baseline = 0, crX = 0, minZ = 10, maxZ = 1200;
    bool valid = false;
};
struct V10Sheet {
    bool valid = false;
    double yMid = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0, mresS = 0;
};
struct V10TrackRef {
    double qual = 0, medPk = 255, slope = 0;
    int length = 0;
    bool hasSlope = false;
};
struct V10RowPair {
    double xL = 0, xR = 0, dpl = 0, uScore = 0;
    cv::Vec3d p3;
    int li = -1, ri = -1;
    bool isOcc = false, injected = false;
};

V10QParams v10ParseQ(const cv::Mat &Q) {
    V10QParams qp;
    if (Q.empty() || Q.rows != 4 || Q.cols != 4) return qp;
    cv::Mat q64 = (Q.type() == CV_64F) ? Q : cv::Mat();
    if (q64.empty()) Q.convertTo(q64, CV_64F);
    if (!cv::checkRange(q64)) return qp;
    qp.q00 = q64.at<double>(0, 0); qp.q03 = q64.at<double>(0, 3); qp.q11 = q64.at<double>(1, 1);
    qp.q13 = q64.at<double>(1, 3); qp.q23 = q64.at<double>(2, 3); qp.q32 = q64.at<double>(3, 2); qp.q33 = q64.at<double>(3, 3);
    if (std::abs(qp.q32) < 1e-12 || !std::isfinite(qp.q23)) return qp;
    qp.crX = 1.0 / qp.q32; qp.baseline = std::abs(qp.crX);
    qp.minZ = std::max(10.0, 0.25 * qp.baseline); qp.maxZ = std::max(1200.0, 35.0 * qp.baseline);
    qp.valid = (qp.baseline > 1e-3 && qp.baseline < 10000.0);
    return qp;
}

inline bool v10Tri(const V10QParams &qp, double uL, double uR, double y, cv::Vec3d &p3) {
    const double w = qp.q32 * (uL - uR) + qp.q33;
    if (std::abs(w) < 1e-9) return false;
    const double z = qp.q23 / w;
    if (!std::isfinite(z) || z < qp.minZ || z > qp.maxZ) return false;
    p3 = {(qp.q00 * uL + qp.q03) / w, (qp.q11 * y + qp.q13) / w, z};
    return std::isfinite(p3[0]) && std::isfinite(p3[1]);
}

inline bool v10ValidPlane(const cv::Vec3d &nv, double dv, const V10QParams &qp) {
    return nv[0] >= 0.60 && std::abs(nv[1]) <= 0.25 &&
           std::abs(dv) >= 0.15 * qp.baseline && std::abs(nv[0] * qp.crX + dv) >= 0.15 * qp.baseline;
}

template <typename T>
inline double v10Median(std::vector<T> &v) {
    if (v.empty()) return 0.0;
    const Sz n = v.size(), mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double hi = static_cast<double>(v[mid]);
    return (n & 1) ? hi : 0.5 * (static_cast<double>(*std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid))) + hi);
}

// 角度多样化在线秩-2 激光平面束（O(16N) 4x4 eigen，防止不锈钢连续强反光帧雪崩带偏）
struct V10PlanePencil {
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
        for (const auto &p : planes) {
            const double dotN = std::abs(p[0] * nv[0] + p[1] * nv[1] + p[2] * nv[2]);
            if (dotN > 0.999994 && std::abs(p[3] - dv) < 0.25)
                return;
        }
        planes.emplace_back(nv[0], nv[1], nv[2], dv);
        if (planes.size() > 96)
            planes.pop_front();
        if (planes.size() >= 2) {
            cv::Mat MtM = cv::Mat::zeros(4, 4, CV_64F);
            for (const auto &p : planes) {
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        MtM.at<double>(r, c) += p[r] * p[c];
            }
            cv::Mat evals, evecs;
            cv::eigen(MtM, evals, evecs);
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

    double planeResidualToSpan(const cv::Vec3d &nv, double dv) const {
        if (!hasBasis) return 0.0;
        const cv::Vec4d v(nv[0], nv[1], nv[2], dv);
        const double vn = cv::norm(v);
        if (vn < 1e-9) return 1.0;
        const cv::Vec4d vu = v / vn;
        const double p0 = vu.dot(b0), p1 = vu.dot(b1);
        const cv::Vec4d proj = p0 * b0 + p1 * b1;
        return cv::norm(vu - proj);
    }

    bool fit1Dof(const std::vector<cv::Vec3d> &pts,
                 const std::vector<double> &ws,
                 const V10QParams &qp,
                 cv::Vec3d &outN,
                 double &outD,
                 double &outMedRes,
                 int &outInCnt) const {
        if (!hasBasis || pts.size() < 10 || pts.size() != ws.size())
            return false;
        const Sz n = pts.size();
        std::vector<double> c0(n), c1(n);
        double s2 = 0.0, c2 = 0.0;
        for (Sz i = 0; i < n; ++i) {
            const cv::Vec3d &p = pts[i];
            const double v0 = b0[0] * p[0] + b0[1] * p[1] + b0[2] * p[2] + b0[3];
            const double v1 = b1[0] * p[0] + b1[1] * p[1] + b1[2] * p[2] + b1[3];
            c0[i] = v0; c1[i] = v1;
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
            if (nm < 1e-9) return false;
            nv /= nm;
            double dv = vec[3] / nm;
            if (nv[0] < 0.0) { nv = -nv; dv = -dv; }
            resBuf.clear();
            for (Sz i = 0; i < n; ++i)
                resBuf.push_back(std::abs(nv.dot(pts[i]) + dv));
            const double med = v10Median(resBuf);
            const double tol = std::max(0.30, 2.5 * med);
            double a00 = 0.0, a01 = 0.0, a11 = 0.0;
            int inCnt = 0;
            for (Sz i = 0; i < n; ++i) {
                if (std::abs(nv.dot(pts[i]) + dv) < tol) {
                    const double w = ws[i];
                    a00 += w * c0[i] * c0[i];
                    a01 += w * c0[i] * c1[i];
                    a11 += w * c1[i] * c1[i];
                    ++inCnt;
                }
            }
            if (inCnt < 10) break;
            th = 0.5 * std::atan2(2.0 * a01, a00 - a11) + 1.5707963267948966;
        }
        const cv::Vec4d vec = std::cos(th) * b0 + std::sin(th) * b1;
        cv::Vec3d nv(vec[0], vec[1], vec[2]);
        const double nm = cv::norm(nv);
        if (nm < 1e-9) return false;
        nv /= nm;
        double dv = vec[3] / nm;
        if (nv[0] < 0.0) { nv = -nv; dv = -dv; }
        if (!v10ValidPlane(nv, dv, qp)) return false;

        resBuf.clear();
        int inCnt = 0;
        for (Sz i = 0; i < n; ++i) {
            const double r = std::abs(nv.dot(pts[i]) + dv);
            resBuf.push_back(r);
            if (r < 0.30) ++inCnt;
        }
        outN = nv; outD = dv; outMedRes = v10Median(resBuf); outInCnt = inCnt;
        return true;
    }
};

// 升级 1：去亮度偏置 + 暗真线保护（保住不锈钢灰度 21~35 暗弱真激光，重罚 245+ 粗亮鬼影）
std::vector<std::vector<V10Cand>> v10ExtractCandidates(const cv::Mat &gray) {
    const int H = gray.rows, W = gray.cols;
    std::vector<std::vector<V10Cand>> out(static_cast<Sz>(std::max(0, H)));
    if (H <= 0 || W < 12) return out;
    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range &rng) {
        std::vector<float> s3(static_cast<Sz>(W)), dogB(static_cast<Sz>(W)), dogN(static_cast<Sz>(W)), absS;
        std::vector<int> pref(static_cast<Sz>(W + 1), 0);
        std::vector<V10Cand> kept;
        absS.reserve(static_cast<Sz>(W / 8 + 2)); kept.reserve(16);
        auto rep = [W](const std::uint8_t *r, int i) { return float(r[std::clamp(i, 0, W - 1)]); };
        auto isPk = [W](const std::vector<float> &a, int x, float thr) {
            const float v = a[Sz(x)];
            if (v < thr || v < a[Sz(x - 1)] || v <= a[Sz(x + 1)]) return false;
            for (int k = std::max(0, x - 2); k <= std::min(W - 1, x + 2); ++k) if (a[Sz(k)] > v) return false;
            return true;
        };
        for (int y = rng.start; y < rng.end; ++y) {
            const auto *row = gray.ptr<std::uint8_t>(y);
            pref[0] = 0;
            for (int x = 0; x < W; ++x) pref[Sz(x + 1)] = pref[Sz(x)] + int(row[x]);
            auto boxM = [&](int x, int hw, float invWl) {
                const int lo = x - hw, hi = x + hw, c0 = std::max(0, lo), c1 = std::min(W - 1, hi);
                int s = pref[Sz(c1 + 1)] - pref[Sz(c0)];
                if (lo < 0) s += (-lo) * int(row[0]);
                if (hi >= W) s += (hi - W + 1) * int(row[W - 1]);
                return float(s) * invWl;
            };
            auto doEdge = [&](int x) {
                const float g0 = float(row[x]), l1 = rep(row, x - 1), r1 = rep(row, x + 1);
                const float v3 = (l1 + 2.f * g0 + r1) * 0.25f;
                const float v7 = (rep(row, x - 2) + 2.f * l1 + 3.f * g0 + 2.f * r1 + rep(row, x + 2)) * kInv9;
                s3[Sz(x)] = v3; dogB[Sz(x)] = v7 - boxM(x, 15, kInv31); dogN[Sz(x)] = v3 - boxM(x, 5, kInv11);
            };
            const int mid0 = std::min(W, 15), mid1 = std::max(mid0, W - 15);
            for (int x = 0; x < mid0; ++x) doEdge(x);
            for (int x = mid0; x < mid1; ++x) {
                const float g0 = float(row[x]), l1 = float(row[x - 1]), r1 = float(row[x + 1]);
                const float v3 = (l1 + 2.f * g0 + r1) * 0.25f;
                const float v7 = (float(row[x - 2]) + 2.f * l1 + 3.f * g0 + 2.f * r1 + float(row[x + 2])) * kInv9;
                s3[Sz(x)] = v3;
                dogB[Sz(x)] = v7 - float(pref[Sz(x + 16)] - pref[Sz(x - 15)]) * kInv31;
                dogN[Sz(x)] = v3 - float(pref[Sz(x + 6)] - pref[Sz(x - 5)]) * kInv11;
            }
            for (int x = mid1; x < W; ++x) doEdge(x);
            absS.clear();
            for (int x = 0; x < W; x += 8) absS.push_back(std::abs(dogB[Sz(x)]));
            const float sigma = std::max(1.2f, 1.4826f * float(v10Median(absS)));
            const float thrB = std::max(4.5f, 2.8f * sigma), thrN = std::max(5.8f, 3.4f * sigma);
            const float thrBDark = std::max(3.5f, 2.2f * sigma), thrNDark = std::max(4.2f, 2.6f * sigma);

            auto minR = [&](int a, int b) {
                a = std::clamp(a, 0, W - 1); b = std::clamp(b, a + 1, W);
                std::uint8_t m = row[a];
                for (int k = a + 1; k < b; ++k) if (row[k] < m) m = row[k];
                return float(m);
            };
            auto &cs = out[Sz(y)];
            for (int x = 4; x < W - 4; ++x) {
                const bool pkStd = isPk(dogB, x, thrB) || isPk(dogN, x, thrN);
                const bool pkDark = !pkStd && (isPk(dogB, x, thrBDark) || isPk(dogN, x, thrNDark));
                if (!pkStd && !pkDark) continue;

                const float pv = float(row[x]), db = dogB[Sz(x)], dn = dogN[Sz(x)];
                const float bgMin = std::min(minR(x - 14, x - 3), minR(x + 4, x + 15));
                const float lv = minR(x - 4, x), rv = minR(x + 1, x + 5);
                const float vprom = std::min(pv - lv, pv - rv), mprom = std::max(pv - lv, pv - rv);
                const float pclean = s3[Sz(x)] - bgMin;

                if (pkDark) {
                    // 仅对暗背景（bgMin<=18）下的细窄真线放宽门限，避免背景噪声涌入
                    if (bgMin > 18.f || pclean < std::max(4.5f, 2.8f * sigma) || vprom < 4.0f) continue;
                } else {
                    if (pclean < std::max(6.f, 3.8f * sigma) || (bgMin > 80.f && vprom < 12.f) ||
                        (db < thrB && (vprom < 8.f || mprom < 18.f))) continue;
                }

                const float base = std::max(bgMin, std::min(lv, rv)), half = base + 0.5f * std::max(4.f, pv - base);
                int lx = x, rx = x;
                while (lx > 0 && row[lx - 1] >= half && int(row[lx - 1]) <= int(row[lx]) + 2 && x - lx < 18) --lx;
                while (rx < W - 1 && row[rx + 1] >= half && int(row[rx + 1]) <= int(row[rx]) + 2 && rx - x < 18) ++rx;
                float fw = float(rx - lx + 1);
                if (fw > (pkDark ? 5.5f : 18.f)) continue;

                double xSub = double(x);
                if (pv >= 248.f) {
                    int sl = x, sr = x;
                    while (sl > 0 && row[sl - 1] >= 245 && x - sl < 12) --sl;
                    while (sr < W - 1 && row[sr + 1] >= 245 && sr - x < 12) ++sr;
                    xSub = 0.5 * double(sl + sr); fw = std::max(fw, float(sr - sl + 1));
                } else {
                    const int rad = std::min(2, std::max(1, int(fw * 0.5f)));
                    double ws = 0, wxs = 0;
                    for (int k = std::max(0, x - rad); k < std::min(W, x + rad + 1); ++k) {
                        const double w = (dn >= 5.f) ? std::max(0.0, double(dogN[Sz(k)])) : std::max(0.0, double(row[k]) - double(bgMin));
                        ws += w; wxs += w * double(k);
                    }
                    if (ws > 1e-6) xSub = wxs / ws;
                }

                // 亮度得分软饱和封顶：灰度 45 的细真线与灰度 255 的亮鬼影在亮度上平权，彻底打破“亮=真”偏置
                const double eff = std::min(double(pclean), 35.0) * 0.45 +
                                   std::max(std::min(double(db), 30.0), std::min(double(dn), 30.0)) * 0.55;
                // 重罚饱和/宽鬼影
                double satPen = 1.0;
                if (pv >= 245.f) satPen = 0.25;
                else if (pv >= 210.f && fw >= 4.5f) satPen = 0.45;
                else if (pv >= 210.f) satPen = 0.70;
                const double widthPen = 1.0 + 0.45 * std::max(0.0, double(fw) - 3.0);
                const double bgPen = 1.0 + 0.03 * std::max(0.0, double(bgMin) - 20.0);
                cs.push_back({xSub, pv, db, dn, fw, bgMin, eff * satPen / (widthPen * bgPen)});
            }
            if (cs.size() > 1) {
                std::sort(cs.begin(), cs.end(), [](const V10Cand &a, const V10Cand &b) { return a.score > b.score; });
                kept.clear();
                for (const auto &c : cs) {
                    bool ok = true;
                    for (const auto &k : kept) if (std::abs(c.x - k.x) < 2.5) { ok = false; break; }
                    if (ok) kept.push_back(c);
                }
                std::sort(kept.begin(), kept.end(), [](const V10Cand &a, const V10Cand &b) { return a.x < b.x; });
                cs = kept;
            }
        }
    });
    return out;
}

std::vector<V10Track> v10BuildTracks(const std::vector<std::vector<V10Cand>> &rowCands) {
    const int H = int(rowCands.size());
    std::vector<std::vector<V10Track::Pt>> active, finished, alive, next;
    struct Link { double d; Sz ti, ci; };
    std::vector<Link> links;
    std::vector<double> preds;
    std::vector<int> tCnt, cCnt;
    std::vector<std::uint8_t> split, usedT, usedC;

    for (int y = 0; y < H; ++y) {
        alive.clear();
        for (auto &tr : active)
            if (y - tr.back().y > 6) finished.push_back(std::move(tr)); else alive.push_back(std::move(tr));
        active.swap(alive);
        const auto &cs = rowCands[Sz(y)];
        if (cs.empty()) continue;

        const Sz nA = active.size(), nC = cs.size();
        preds.resize(nA); links.clear(); tCnt.assign(nA, 0); cCnt.assign(nC, 0);
        for (Sz ti = 0; ti < nA; ++ti) {
            const auto &tr = active[ti]; const auto &last = tr.back();
            const double dy = double(y - last.y);
            double px = last.c.x;
            if (tr.size() >= 4) {
                const Sz k0 = tr.size() - std::min<Sz>(tr.size(), 8);
                const double sl = std::clamp((last.c.x - tr[k0].c.x) / std::max(1, last.y - tr[k0].y), -2.0, 2.0);
                px = last.c.x + sl * dy;
            }
            preds[ti] = px;
            const double gate = 2.8 + 0.9 * dy, stepGate = std::max(3.5, 2.2 * dy);
            for (Sz ci = 0; ci < nC; ++ci) {
                const double d = std::abs(cs[ci].x - px);
                if (d <= gate && std::abs(cs[ci].x - last.c.x) <= stepGate) links.push_back({d, ti, ci});
                if (tr.size() >= 8 && d <= 5.5) { ++tCnt[ti]; ++cCnt[ci]; }
            }
        }
        split.assign(nA, 0);
        for (Sz ti = 0; ti < nA; ++ti) {
            if (tCnt[ti] >= 2) split[ti] = 1;
            if (active[ti].size() >= 8)
                for (Sz ci = 0; ci < nC; ++ci)
                    if (cCnt[ci] >= 2 && std::abs(cs[ci].x - preds[ti]) <= 5.5) { split[ti] = 1; break; }
        }
        for (Sz i = 0; i < nA; ++i)
            if (active[i].size() >= 8)
                for (Sz j = i + 1; j < nA; ++j)
                    if (active[j].size() >= 8 && std::abs(preds[i] - preds[j]) < 4.5) split[i] = split[j] = 1;

        std::sort(links.begin(), links.end(), [](const Link &a, const Link &b) { return a.d < b.d; });
        usedT = split; usedC.assign(nC, 0);
        for (const auto &lk : links)
            if (!usedT[lk.ti] && !usedC[lk.ci]) { usedT[lk.ti] = usedC[lk.ci] = 1; active[lk.ti].push_back({y, int(lk.ci), cs[lk.ci]}); }
        next.clear(); next.reserve(nA + nC);
        for (Sz ti = 0; ti < nA; ++ti)
            if (split[ti]) finished.push_back(std::move(active[ti])); else next.push_back(std::move(active[ti]));
        for (Sz ci = 0; ci < nC; ++ci) if (!usedC[ci]) next.push_back({{y, int(ci), cs[ci]}});
        active.swap(next);
    }
    for (auto &tr : active) finished.push_back(std::move(tr));

    std::vector<V10Track> out; std::vector<double> rB, bgB, scB, pkB;
    for (auto &tr : finished) {
        if (tr.size() < 6) continue;
        double ym = 0, xm = 0, num = 0, den = 0;
        for (const auto &p : tr) { ym += double(p.y); xm += p.c.x; }
        ym /= double(tr.size()); xm /= double(tr.size());
        for (const auto &p : tr) { const double dy = double(p.y) - ym; num += dy * (p.c.x - xm); den += dy * dy; }
        const double sl = (den > 1e-6) ? (num / den) : 0.0;
        rB.clear(); bgB.clear(); scB.clear(); pkB.clear();
        for (const auto &p : tr) {
            rB.push_back(std::abs(p.c.x - (xm + sl * (double(p.y) - ym))));
            bgB.push_back(p.c.bgMin); scB.push_back(p.c.score); pkB.push_back(p.c.peak);
        }
        const double res = v10Median(rB);
        if ((res > 2.2 || v10Median(bgB) > 35.0) && tr.size() < 40) continue;
        const int len = int(tr.size());
        const double medPk = v10Median(pkB);
        const double satTrackPen = (medPk >= 225.0) ? 0.45 : ((medPk >= 200.0) ? 0.75 : 1.0);
        out.push_back({std::move(tr), sl,
                       std::pow(double(std::min(len, 400)), 0.85) * v10Median(scB) * satTrackPen / (1.0 + 0.5 * res),
                       medPk, len});
    }
    std::sort(out.begin(), out.end(), [](const V10Track &a, const V10Track &b) { return a.qual > b.qual; });
    return out;
}

std::vector<double> v10ExtractMono(const cv::Mat &gray) {
    const int H = gray.rows;
    std::vector<double> out(static_cast<Sz>(std::max(0, H)), kV10Nan);
    if (gray.empty() || gray.type() != CV_8UC1 || H <= 0 || gray.cols < 12) return out;
    const auto cands = v10ExtractCandidates(gray); const auto tracks = v10BuildTracks(cands);
    std::vector<std::vector<double>> qMap(static_cast<Sz>(H)), dp(static_cast<Sz>(H));
    std::vector<std::vector<std::pair<int, int>>> pr(static_cast<Sz>(H));
    for (int y = 0; y < H; ++y) qMap[Sz(y)].assign(cands[Sz(y)].size(), 0.0);
    for (const auto &tr : tracks) for (const auto &p : tr.pts) qMap[Sz(p.y)][Sz(p.ci)] = tr.qual;
    int lastY = -1;
    for (int y = 0; y < H; ++y) {
        const auto &cs = cands[Sz(y)]; if (cs.empty()) continue;
        std::vector<double> cD(cs.size()); std::vector<std::pair<int, int>> cP(cs.size(), {-1, -1});
        for (Sz k = 0; k < cs.size(); ++k) cD[k] = cs[k].score * (0.4 + 0.3 * std::log1p(qMap[Sz(y)][k]));
        if (lastY >= 0) {
            const int dy = y - lastY; const auto &pCs = cands[Sz(lastY)]; const auto &pDp = dp[Sz(lastY)];
            const int bk = int(std::distance(pDp.begin(), std::max_element(pDp.begin(), pDp.end())));
            const double jBase = pDp[Sz(bk)] - ((dy <= 12) ? 16.0 : 0.0);
            for (Sz k = 0; k < cs.size(); ++k) {
                double best = jBase + cD[k]; std::pair<int, int> from{lastY, bk};
                if (dy <= 12)
                    for (Sz pk = 0; pk < pCs.size(); ++pk) {
                        const double dx = std::abs(cs[k].x - pCs[pk].x);
                        if (dx <= 2.5 * dy + 1.5) {
                            const double v = pDp[pk] + cD[k] - 2.0 * dx / std::max(1.0, double(dy));
                            if (v > best) { best = v; from = {lastY, int(pk)}; }
                        }
                    }
                cD[k] = best; cP[k] = from;
            }
        }
        dp[Sz(y)] = std::move(cD); pr[Sz(y)] = std::move(cP); lastY = y;
    }
    if (lastY >= 0) {
        int y = lastY, k = int(std::distance(dp[Sz(y)].begin(), std::max_element(dp[Sz(y)].begin(), dp[Sz(y)].end())));
        while (y >= 0 && k >= 0) { out[Sz(y)] = cands[Sz(y)][Sz(k)].x; const auto p = pr[Sz(y)][Sz(k)]; y = p.first; k = p.second; }
    }
    std::vector<int> seg;
    auto flush = [&] { if (seg.size() < 6) for (int yy : seg) out[Sz(yy)] = kV10Nan; seg.clear(); };
    for (int y = 0; y < H; ++y) {
        if (!std::isfinite(out[Sz(y)])) continue;
        if (!seg.empty() && (y - seg.back() > 6 || std::abs(out[Sz(y)] - out[Sz(seg.back())]) > 4.0 + 1.5 * (y - seg.back()))) flush();
        seg.push_back(y);
    }
    flush();
    return out;
}

double v10SecantSlope(const std::vector<V10Track::Pt> &pts, int k) {
    const int n = int(pts.size());
    auto sec = [&](int i0, int i1) {
        const double dy = double(pts[Sz(i1)].y - pts[Sz(i0)].y);
        return (std::abs(dy) > 1e-6) ? ((pts[Sz(i1)].c.x - pts[Sz(i0)].c.x) / dy) : 0.0;
    };
    const int lo = std::max(0, k - 6), hi = std::min(n - 1, k + 6);
    double best = sec(lo, hi);
    if (k >= 6 && n - 1 - k >= 6 && std::abs(pts[Sz(k)].c.x - (pts[Sz(lo)].c.x + best * double(pts[Sz(k)].y - pts[Sz(lo)].y))) > 0.35) {
        const double sPre = sec(k - 6, k), sPost = sec(k, k + 6);
        const double ePre = std::abs(pts[Sz(k - 3)].c.x - (pts[Sz(k - 6)].c.x + sPre * double(pts[Sz(k - 3)].y - pts[Sz(k - 6)].y)));
        const double ePost = std::abs(pts[Sz(k + 3)].c.x - (pts[Sz(k)].c.x + sPost * double(pts[Sz(k + 3)].y - pts[Sz(k)].y)));
        best = (ePre <= ePost) ? sPre : sPost;
    }
    return std::clamp(best, -2.0, 2.0);
}

class FastNarrowRidgeV10Extractor final : public ICenterlineExtractor {
public:
    std::string name() const override { return "fast_narrow_ridge_v10"; }
    std::string displayName() const override {
        return "双目全材质前置光面统一法 v10 (中/强反光通用·150FPS+)";
    }
    std::vector<double> extract(const cv::Mat &gray, const CenterlineConfig &) const override {
        return v10ExtractMono(gray);
    }

    StereoCenterlineResult extractStereo(const cv::Mat &leftRect, const cv::Mat &rightRect,
                                         const CenterlineConfig &, const cv::Mat &Q) const override {
        StereoCenterlineResult res;
        const int H = leftRect.rows, W = leftRect.cols;
        res.left.assign(static_cast<Sz>(std::max(0, H)), kV10Nan);
        res.right.assign(static_cast<Sz>(std::max(0, H)), kV10Nan);
        if (leftRect.empty() || rightRect.empty() || leftRect.type() != CV_8UC1 ||
            rightRect.type() != CV_8UC1 || leftRect.size() != rightRect.size() || H <= 0 || W < 12) return res;
        const V10QParams qp = v10ParseQ(Q);
        if (!qp.valid) { res.left = v10ExtractMono(leftRect); res.right = v10ExtractMono(rightRect); return res; }

        const auto cL = v10ExtractCandidates(leftRect), cR = v10ExtractCandidates(rightRect);
        const auto tL = v10BuildTracks(cL), tR = v10BuildTracks(cR);
        std::vector<std::vector<V10TrackRef>> qL(static_cast<Sz>(H)), qR(static_cast<Sz>(H));
        for (int y = 0; y < H; ++y) { qL[Sz(y)].resize(cL[Sz(y)].size()); qR[Sz(y)].resize(cR[Sz(y)].size()); }
        auto fillRefs = [](const std::vector<V10Track> &ts, std::vector<std::vector<V10TrackRef>> &qm) {
            for (const auto &tr : ts) for (int k = 0; k < int(tr.pts.size()); ++k) {
                const auto &p = tr.pts[Sz(k)];
                qm[Sz(p.y)][Sz(p.ci)] = {tr.qual, tr.medPk, (tr.length >= 8) ? v10SecantSlope(tr.pts, k) : 0.0, tr.length, tr.length >= 8};
            }
        };
        fillRefs(tL, qL); fillRefs(tR, qR);

        bool hasPrev = false; cv::Vec3d prevN(1, 0, 0); double prevD = 0;
        V10PlanePencil pencilSnap;
        const auto now = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(cacheMutex_);
            if (cache_.width != W || cache_.height != H || std::abs(cache_.baselineMm - qp.baseline) > 1e-3 ||
                std::chrono::duration<double>(now - cache_.stamp).count() > 15.0) {
                cache_.hasPrev = false;
                cache_.pencil.clear();
                cache_.width = W; cache_.height = H; cache_.baselineMm = qp.baseline;
            }
            hasPrev = cache_.hasPrev; prevN = cache_.prevN; prevD = cache_.prevD;
            pencilSnap = cache_.pencil;
        }

        // 升级 2：Top 16x16 采样 + 无竞争锚点 2.5x 加权 + 前置深度强支配 + 饱和长轨迹降权
        struct Sample { int y; cv::Vec3d p3; double w; bool cleanS; double sL, sR; bool slOk; bool isAnchor; };
        struct Group { double sc; std::vector<int> idx; };
        std::vector<Sample> samps; std::vector<Group> grps;
        std::vector<double> rowMinZ(static_cast<Sz>(H), std::numeric_limits<double>::infinity());
        std::vector<int> lRowToPt(static_cast<Sz>(H), -1);

        for (Sz li = 0; li < std::min<Sz>(tL.size(), 16); ++li) {
            const auto &tl = tL[li];
            for (int k = 0; k < int(tl.pts.size()); ++k) lRowToPt[Sz(tl.pts[Sz(k)].y)] = k;
            for (Sz ri = 0; ri < std::min<Sz>(tR.size(), 16); ++ri) {
                const auto &tr = tR[ri];
                const double bq = std::sqrt(std::max(0.0, tl.qual * tr.qual));
                std::vector<int> gi;
                for (const auto &pr : tr.pts) {
                    const int lk = lRowToPt[Sz(pr.y)]; if (lk < 0) continue;
                    const auto &pl = tl.pts[Sz(lk)]; cv::Vec3d p3;
                    if (!v10Tri(qp, pl.c.x, pr.c.x, pr.y, p3)) continue;
                    const bool cleanS = pl.c.peak < 180.f && pr.c.peak < 180.f && pl.c.fwhm <= 3.8f && pr.c.fwhm <= 3.8f;
                    const bool isAnchor = (cL[Sz(pr.y)].size() == 1 && cR[Sz(pr.y)].size() == 1 &&
                                           pl.c.peak < 230.f && pr.c.peak < 230.f &&
                                           pl.c.fwhm <= 4.5f && pr.c.fwhm <= 4.5f);
                    const double sL = (pl.c.peak >= 235.f) ? 3.5 : ((pl.c.peak >= 195.f) ? 0.7 : 0.0);
                    const double sR = (pr.c.peak >= 235.f) ? 3.5 : ((pr.c.peak >= 195.f) ? 0.7 : 0.0);
                    double w = std::sqrt(std::max(1.0, bq)) / ((1.0 + 0.65 * std::max(0.0, double(pl.c.fwhm) - 3.0) + sL) *
                                                               (1.0 + 0.65 * std::max(0.0, double(pr.c.fwhm) - 3.0) + sR));
                    if (isAnchor) w *= 2.5;
                    else if (tl.medPk >= 215.0 || tr.medPk >= 215.0) w *= 0.25;

                    const auto &iL = qL[Sz(pr.y)][Sz(pl.ci)]; const auto &iR = qR[Sz(pr.y)][Sz(pr.ci)];
                    gi.push_back(int(samps.size()));
                    samps.push_back({pr.y, p3, w, cleanS, iL.slope, iR.slope,
                                     tl.length >= 10 && tr.length >= 10 && iL.hasSlope && iR.hasSlope, isAnchor});
                    // 放宽至 length >= 6，允许不锈钢暗细真线主导 rowMinZ
                    if (tl.length >= 6 && tr.length >= 6 && pl.c.fwhm <= 5.5f && pr.c.fwhm <= 5.5f)
                        rowMinZ[Sz(pr.y)] = std::min(rowMinZ[Sz(pr.y)], p3[2]);
                }
                if (gi.size() >= 6) grps.push_back({bq * double(gi.size()), std::move(gi)});
            }
            for (const auto &pl : tl.pts) lRowToPt[Sz(pl.y)] = -1;
        }
        // 后方鬼影样本权重狠降至 0.08x
        for (auto &s : samps) {
            if (std::isfinite(rowMinZ[Sz(s.y)]) && s.p3[2] > rowMinZ[Sz(s.y)] + 2.0)
                s.w *= 0.08;
        }
        std::sort(grps.begin(), grps.end(), [](const Group &a, const Group &b) { return a.sc > b.sc; });

        bool hasPlane = false; cv::Vec3d planeN(1, 0, 0); double planeD = 0, planeMed = 0; V10Sheet sheet;
        int bestInlCnt = 0;
        if (samps.size() >= 20 && !grps.empty()) {
            std::vector<double> rBSc(static_cast<Sz>(H), -1.0);
            std::vector<int> rBIdx(static_cast<Sz>(H), -1), touched;
            auto scorePl = [&](const cv::Vec3d &nv, double dv, int *outInl = nullptr) -> double {
                if (!v10ValidPlane(nv, dv, qp)) return -1.0;
                int inl = 0; touched.clear();
                for (const auto &s : samps) {
                    const double d = std::abs(nv.dot(s.p3) + dv);
                    if (d < 0.25) {
                        ++inl; const double sc = s.w * std::exp(-0.5 * (d / 0.10) * (d / 0.10));
                        if (rBSc[Sz(s.y)] < 0.0) touched.push_back(s.y);
                        if (sc > rBSc[Sz(s.y)]) rBSc[Sz(s.y)] = sc;
                    }
                }
                double tot = 0.0;
                for (int yy : touched) { tot += rBSc[Sz(yy)]; rBSc[Sz(yy)] = -1.0; }
                if (outInl) *outInl = inl;
                if (inl < 15) return -1.0;
                if (hasPrev && std::abs(nv.dot(prevN)) > 0.996 && std::abs(dv - prevD) < 3.5) tot *= 1.18;
                return tot;
            };
            double bestSc = -1.0, bestD = 0.0; cv::Vec3d bestN(1, 0, 0);
            auto trySeed = [&](const cv::Vec3d &nv, double dv) {
                int inl = 0;
                const double sc = scorePl(nv, dv, &inl);
                if (sc > bestSc) { bestSc = sc; bestN = nv; bestD = dv; bestInlCnt = inl; }
            };
            if (hasPrev) {
                trySeed(prevN, prevD);
                std::vector<double> ds;
                for (Sz g = 0; g < std::min<Sz>(grps.size(), 4); ++g)
                    for (int idx : grps[g].idx) ds.push_back(-prevN.dot(samps[Sz(idx)].p3));
                if (!ds.empty()) trySeed(prevN, v10Median(ds));
            }
            if (pencilSnap.hasBasis) {
                std::vector<cv::Vec3d> pPts; std::vector<double> pWs;
                pPts.reserve(samps.size()); pWs.reserve(samps.size());
                for (const auto &s : samps) { pPts.push_back(s.p3); pWs.push_back(s.w); }
                cv::Vec3d pn; double pd = 0, pm = 0; int pi = 0;
                if (pencilSnap.fit1Dof(pPts, pWs, qp, pn, pd, pm, pi))
                    trySeed(pn, pd);
            }

            std::mt19937_64 rng(20261229ULL ^ (std::uint64_t(samps.size()) * 2654435761ULL) ^
                                std::uint64_t(std::llround(samps.front().p3[0] * 100.0)));
            const Sz nTG = std::min<Sz>(grps.size(), 14);
            std::vector<int> pool;
            for (Sz g = 0; g < nTG; ++g) pool.insert(pool.end(), grps[g].idx.begin(), grps[g].idx.end());
            for (int it = 0; it < 96; ++it) {
                int i0 = -1, i1 = -1, i2 = -1;
                if (nTG >= 2 && it < 72) {
                    std::uniform_int_distribution<Sz> dG(0, nTG - 1);
                    const Sz ga = dG(rng), gb = (ga + 1 + (dG(rng) % (nTG - 1))) % nTG;
                    const auto &va = grps[ga].idx; const auto &vb = grps[gb].idx;
                    if (va.size() < 2 || vb.empty()) continue;
                    std::uniform_int_distribution<Sz> dA(0, va.size() - 1), dB(0, vb.size() - 1);
                    const Sz a0 = dA(rng), a1 = (a0 + 1 + (dA(rng) % (va.size() - 1))) % va.size();
                    i0 = va[a0]; i1 = va[a1]; i2 = vb[dB(rng)];
                } else {
                    if (pool.size() < 3) break;
                    std::uniform_int_distribution<Sz> dP(0, pool.size() - 1);
                    const Sz k0 = dP(rng), k1 = (k0 + 1 + (dP(rng) % (pool.size() - 1))) % pool.size();
                    Sz k2 = dP(rng); while (k2 == k0 || k2 == k1) k2 = (k2 + 1) % pool.size();
                    i0 = pool[k0]; i1 = pool[k1]; i2 = pool[k2];
                }
                const cv::Vec3d &p0 = samps[Sz(i0)].p3;
                cv::Vec3d nv = (samps[Sz(i1)].p3 - p0).cross(samps[Sz(i2)].p3 - p0);
                const double nm = cv::norm(nv); if (nm < 10.0) continue;
                nv /= nm; if (nv[0] < 0.0) nv = -nv;
                trySeed(nv, -nv.dot(p0));
            }
            if (bestSc > 0.0) {
                cv::Vec3d curN = bestN; double curD = bestD, curTol = 0.25;
                int finalSelCnt = 0;
                for (int st = 0; st < 2; ++st) {
                    touched.clear();
                    for (Sz i = 0; i < samps.size(); ++i) {
                        const double d = std::abs(curN.dot(samps[i].p3) + curD);
                        if (d < curTol) {
                            const double sk = samps[i].w * std::exp(-0.5 * (d / 0.10) * (d / 0.10));
                            if (rBSc[Sz(samps[i].y)] < 0.0) touched.push_back(samps[i].y);
                            if (sk > rBSc[Sz(samps[i].y)]) { rBSc[Sz(samps[i].y)] = sk; rBIdx[Sz(samps[i].y)] = int(i); }
                        }
                    }
                    std::vector<int> sel;
                    for (int yy : touched) { sel.push_back(rBIdx[Sz(yy)]); rBSc[Sz(yy)] = -1.0; rBIdx[Sz(yy)] = -1; }
                    if (sel.size() < 15) break;
                    cv::Vec3d mu(0, 0, 0); double wSum = 0; std::vector<double> wk(sel.size());
                    for (Sz i = 0; i < sel.size(); ++i) {
                        const auto &s = samps[Sz(sel[i])]; const double d = std::abs(curN.dot(s.p3) + curD);
                        wk[i] = s.w / (1.0 + (d / 0.08) * (d / 0.08)); mu += wk[i] * s.p3; wSum += wk[i];
                    }
                    if (wSum <= 1e-12) break;
                    mu /= wSum;
                    cv::Mat cov = cv::Mat::zeros(3, 3, CV_64F), evals, evecs;
                    for (Sz i = 0; i < sel.size(); ++i) {
                        const cv::Vec3d df = samps[Sz(sel[i])].p3 - mu; const double wn = wk[i] / wSum;
                        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) cov.at<double>(r, c) += wn * df[r] * df[c];
                    }
                    cv::eigen(cov, evals, evecs);
                    cv::Vec3d nv(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
                    const double sv1 = std::sqrt(std::max(0.0, evals.at<double>(1, 0))), nm = cv::norm(nv);
                    if (nm < 1e-12) break;
                    nv /= nm; if (nv[0] < 0.0) nv = -nv;
                    const double dv = -nv.dot(mu);
                    if (sv1 > 1.2 && v10ValidPlane(nv, dv, qp)) {
                        curN = nv; curD = dv; planeN = nv; planeD = dv; hasPlane = true; finalSelCnt = int(sel.size());
                        std::vector<double> rb; for (int k : sel) rb.push_back(std::abs(curN.dot(samps[Sz(k)].p3) + curD));
                        planeMed = v10Median(rb); curTol = std::min(0.20, std::max(0.11, 2.5 * planeMed));
                    } else {
                        break;
                    }
                }

                // 若 3-DOF 内点不足、残差偏大或偏离已建立的振镜平面束，则回退 1-DOF 平面束锁定
                const bool needPencilFallback =
                    pencilSnap.hasBasis &&
                    (!hasPlane || finalSelCnt < 25 || planeMed > 0.22 ||
                     pencilSnap.planeResidualToSpan(planeN, planeD) > 0.035);
                if (needPencilFallback) {
                    std::vector<cv::Vec3d> pPts; std::vector<double> pWs;
                    pPts.reserve(samps.size()); pWs.reserve(samps.size());
                    for (const auto &s : samps) { pPts.push_back(s.p3); pWs.push_back(s.w); }
                    cv::Vec3d pn; double pd = 0, pm = 0; int pi = 0;
                    if (pencilSnap.fit1Dof(pPts, pWs, qp, pn, pd, pm, pi) &&
                        (!hasPlane || (pi >= 15 && pm <= planeMed + 0.08))) {
                        planeN = pn; planeD = pd; planeMed = pm; hasPlane = true; finalSelCnt = pi;
                    }
                }

                if (hasPlane) {
                    std::lock_guard<std::mutex> lock(cacheMutex_);
                    cache_.hasPrev = true; cache_.prevN = planeN; cache_.prevD = planeD;
                    cache_.width = W; cache_.height = H; cache_.baselineMm = qp.baseline; cache_.stamp = now;
                    // 仅将高置信度干净帧加入在线秩-2 激光平面束
                    if (finalSelCnt >= 40 && planeMed <= 0.14)
                        cache_.pencil.add(planeN, planeD);
                }
            }

            // 4 参数微曲光面 V10Sheet（2 轮 Huber-IRLS 4x4 Cholesky，含极线偏移项 δy）
            if (hasPlane) {
                sheet.mresS = planeMed;
                const double aEf = planeN[0] * qp.q00 + planeD * qp.q32, bEf = -planeD * qp.q32, cEf = planeN[1] * qp.q11;
                touched.clear();
                for (Sz i = 0; i < samps.size(); ++i) {
                    if (!samps[i].cleanS) continue;
                    const double asa = std::abs(planeN.dot(samps[i].p3) + planeD);
                    if (asa < 0.80 && (rBSc[Sz(samps[i].y)] < 0.0 || asa < rBSc[Sz(samps[i].y)])) {
                        if (rBSc[Sz(samps[i].y)] < 0.0) touched.push_back(samps[i].y);
                        rBSc[Sz(samps[i].y)] = asa; rBIdx[Sz(samps[i].y)] = int(i);
                    }
                }
                std::vector<int> sb;
                for (int yy : touched) { sb.push_back(rBIdx[Sz(yy)]); rBSc[Sz(yy)] = -1.0; rBIdx[Sz(yy)] = -1; }
                if (sb.size() >= 80) {
                    std::vector<double> ys; double yMin = 1e18, yMax = -1e18;
                    for (int k : sb) { const double yv = samps[Sz(k)].p3[1]; ys.push_back(yv); yMin = std::min(yMin, yv); yMax = std::max(yMax, yv); }
                    if (yMax - yMin > 40.0) {
                        const double ym = v10Median(ys); const Sz m = sb.size();
                        std::vector<double> dys(m), rvs(m), phis(m, 0.0);
                        for (Sz i = 0; i < m; ++i) {
                            const auto &s = samps[Sz(sb[i])];
                            dys[i] = s.p3[1] - ym; rvs[i] = planeN.dot(s.p3) + planeD;
                            if (s.slOk && std::abs(bEf) > 1e-6 && std::abs(s.sR - (-(aEf * s.sL + cEf) / bEf)) <= 0.28)
                                phis[i] = (bEf * s.p3[2] / qp.q23) * s.sR;
                        }
                        auto solve4 = [&](const double cPrev[4], bool useP, bool usePhi, double cOut[4]) {
                            cv::Mat A = cv::Mat::zeros(4, 4, CV_64F), rhs(4, 1, CV_64F), coef; cv::Vec4d b(0, 0, 0, 0);
                            for (Sz i = 0; i < m; ++i) {
                                const double dy = dys[i], rv = rvs[i], ph = usePhi ? phis[i] : 0.0;
                                const double e = useP ? (rv - (cPrev[0] + cPrev[1] * dy + cPrev[2] * dy * dy + cPrev[3] * ph)) : rv;
                                const double sc = useP ? 0.06 : 0.25, hw = 1.0 / (1.0 + (e / sc) * (e / sc));
                                const double a[4] = {1.0, dy, dy * dy, ph};
                                for (int r = 0; r < 4; ++r) { b[r] += hw * a[r] * rv; for (int c = 0; c < 4; ++c) A.at<double>(r, c) += hw * a[r] * a[c]; }
                            }
                            A.at<double>(0, 0) += 10.0; A.at<double>(1, 1) += 1.0;
                            A.at<double>(2, 2) += 100.0; A.at<double>(3, 3) += usePhi ? 2e-4 : 1.0;
                            for (int r = 0; r < 4; ++r) rhs.at<double>(r, 0) = b[r];
                            if (!cv::solve(A, rhs, coef, cv::DECOMP_CHOLESKY)) return false;
                            for (int r = 0; r < 4; ++r) cOut[r] = coef.at<double>(r, 0);
                            return true;
                        };
                        double c1[4] = {}, c2[4] = {};
                        if (solve4(c1, false, true, c1) && solve4(c1, true, true, c2) &&
                            std::isfinite(c2[2]) && std::abs(c2[2]) <= 3.5e-4 && std::isfinite(c2[3]) && std::abs(c2[3]) <= 18.0)
                            sheet = {true, ym, c2[0], c2[1], c2[2], c2[3], planeMed};
                        else if (solve4(c1, false, false, c2) && std::isfinite(c2[2]) && std::abs(c2[2]) <= 3.5e-4)
                            sheet = {true, ym, c2[0], c2[1], c2[2], 0.0, planeMed};
                        if (sheet.valid) {
                            std::vector<double> rS(m);
                            for (Sz i = 0; i < m; ++i) rS[i] = std::abs(rvs[i] - (sheet.c0 + sheet.c1 * dys[i] + sheet.c2 * dys[i] * dys[i] + sheet.c3 * phis[i]));
                            sheet.mresS = v10Median(rS);
                        }
                    }
                }
            }
        }

        // 升级 3 & 4：强化前置表面支配 + 根部 255 眩光团单目干净侧投影补洞
        if (hasPlane) {
            const cv::Vec3d &nv = planeN; const double dv = planeD;
            const double mresS = sheet.valid ? sheet.mresS : planeMed;
            const double aE = nv[0] * qp.q00 + dv * qp.q32, bE = -dv * qp.q32, cE = nv[1] * qp.q11;
            const double kE = nv[0] * qp.q03 + nv[1] * qp.q13 + nv[2] * qp.q23 + dv * qp.q33;
            auto evalS = [&](const cv::Vec3d &p3, double sR) {
                if (!sheet.valid) return 0.0;
                const double dy = p3[1] - sheet.yMid;
                return sheet.c0 + sheet.c1 * dy + sheet.c2 * dy * dy + sheet.c3 * ((bE * p3[2] / qp.q23) * sR);
            };
            auto sresS = [&](const cv::Vec3d &p3, double sR) { return std::abs((nv.dot(p3) + dv) - evalS(p3, sR)); };
            auto predOpp = [&](bool l2r, double xS, int y, double sS) {
                double p = l2r ? (-(aE * xS + cE * y + kE) / bE) : (-(bE * xS + cE * y + kE) / aE);
                cv::Vec3d p3;
                if (sheet.valid && (l2r ? v10Tri(qp, xS, p, y, p3) : v10Tri(qp, p, xS, y, p3))) {
                    const double sR = l2r ? ((std::abs(bE) > 1e-6) ? (-(aE * sS + cE) / bE) : 0.0) : sS;
                    const double de = dv - evalS(p3, sR), a2 = nv[0] * qp.q00 + de * qp.q32, b2 = -de * qp.q32;
                    const double k2 = nv[0] * qp.q03 + nv[1] * qp.q13 + nv[2] * qp.q23 + de * qp.q33;
                    if (l2r && std::abs(b2) > 1e-6) p = -(a2 * xS + cE * y + k2) / b2;
                    else if (!l2r && std::abs(a2) > 1e-6) p = -(b2 * xS + cE * y + k2) / a2;
                }
                return p;
            };
            auto hasGlare = [W](const std::uint8_t *row, double x0, float bgMin) -> std::uint8_t {
                const int ix = std::clamp(int(std::lround(x0)), 0, W - 1), bgI = int(bgMin);
                const int t3 = std::max(60, bgI + 38), tF = std::max(65, bgI + 38), vt = bgI + 12;
                for (int dir : {-1, 1}) {
                    int val = int(row[ix]);
                    for (int d = 1; d <= 8; ++d) {
                        const int k = ix + dir * d; if (k < 0 || k >= W) break;
                        const int v = int(row[k]);
                        if (((d == 3 && v >= t3) || (d >= 4 && v >= tF)) && val >= vt) return 1;
                        val = std::min(val, v);
                    }
                }
                return 0;
            };
            auto compFlag = [](const std::vector<V10Cand> &cs, Sz i, double rad) -> std::uint8_t {
                for (Sz j = 0; j < cs.size(); ++j)
                    if (j != i && std::abs(cs[j].x - cs[i].x) > 0.5 && std::abs(cs[j].x - cs[i].x) <= rad) return 1;
                return 0;
            };
            // 对侧亮度确认：允许 255 强眩光团内的预测列通过（修补弯折根部空洞）
            auto oppBrightForInject = [W](const std::uint8_t *row, int ix) {
                if (ix < 2 || ix >= W - 2) return false;
                const int op = std::max({row[ix - 2], row[ix - 1], row[ix], row[ix + 1], row[ix + 2]});
                return op >= 28;
            };

            const double stol = std::min(0.24, std::max(0.14, 4.5 * mresS)), ctol = 0.65, sigp = std::max(0.035, 1.8 * mresS);
            const double matchTol = std::max(0.075, 2.8 * mresS), dplVirt = std::max(0.025, 1.2 * mresS);
            std::vector<double> zInl;
            for (const auto &s : samps) if (sresS(s.p3, s.slOk ? s.sR : 0.0) < 0.30) zInl.push_back(s.p3[2]);
            double zFloor = qp.minZ;
            if (zInl.size() >= 20) {
                const Sz i2 = Sz(0.02 * (zInl.size() - 1));
                std::nth_element(zInl.begin(), zInl.begin() + static_cast<std::ptrdiff_t>(i2), zInl.end());
                zFloor = zInl[i2] - 8.0;
            }

            std::vector<std::vector<V10RowPair>> rowPairs(static_cast<Sz>(H));
            std::vector<std::vector<std::uint8_t>> lGlAll(static_cast<Sz>(H)), rGlAll(static_cast<Sz>(H));
            std::vector<std::vector<std::uint8_t>> lCp12All(static_cast<Sz>(H)), rCp12All(static_cast<Sz>(H));
            std::vector<std::uint8_t> mL, mR, lCp16, rCp16;
            for (int y = 0; y < H; ++y) {
                const auto &csL = cL[Sz(y)]; const auto &csR = cR[Sz(y)];
                const auto *rl = leftRect.ptr<std::uint8_t>(y); const auto *rr = rightRect.ptr<std::uint8_t>(y);
                auto &lGl = lGlAll[Sz(y)]; auto &rGl = rGlAll[Sz(y)];
                auto &lCp12 = lCp12All[Sz(y)]; auto &rCp12 = rCp12All[Sz(y)];
                lGl.resize(csL.size()); rGl.resize(csR.size());
                lCp12.resize(csL.size()); rCp12.resize(csR.size());
                lCp16.resize(csL.size()); rCp16.resize(csR.size());
                for (Sz i = 0; i < csL.size(); ++i) {
                    lGl[i] = hasGlare(rl, csL[i].x, csL[i].bgMin);
                    lCp12[i] = compFlag(csL, i, 12.0); lCp16[i] = compFlag(csL, i, 16.0);
                }
                for (Sz i = 0; i < csR.size(); ++i) {
                    rGl[i] = hasGlare(rr, csR[i].x, csR[i].bgMin);
                    rCp12[i] = compFlag(csR, i, 12.0); rCp16[i] = compFlag(csR, i, 16.0);
                }
                auto &rp = rowPairs[Sz(y)];
                for (Sz li = 0; li < csL.size(); ++li) {
                    const auto &cl = csL[li]; const auto &iL = qL[Sz(y)][li];
                    const bool lClS = iL.hasSlope && cl.peak < 185.f && cl.fwhm <= 3.8f && !lGl[li];
                    const bool uLOk = cl.peak < 180.f && cl.fwhm <= 4.f && cl.bgMin <= 24.f && !lCp16[li];
                    for (Sz ri = 0; ri < csR.size(); ++ri) {
                        const auto &cr = csR[ri]; cv::Vec3d p3;
                        if (!v10Tri(qp, cl.x, cr.x, y, p3)) continue;
                        const auto &iR = qR[Sz(y)][ri];
                        const bool rClS = iR.hasSlope && cr.peak < 185.f && cr.fwhm <= 3.8f && !rGl[ri];
                        const double sR = (lClS && !rClS && std::abs(bE) > 1e-6) ? (-(aE * iL.slope + cE) / bE)
                                        : (iR.hasSlope ? iR.slope : ((iL.hasSlope && std::abs(bE) > 1e-6) ? (-(aE * iL.slope + cE) / bE) : 0.0));
                        const double dpl = sresS(p3, sR);
                        const bool uBoth = uLOk && cr.peak < 180.f && cr.fwhm <= 4.f && cr.bgMin <= 24.f && !rCp16[ri];
                        if (dpl > (uBoth ? ctol : stol)) continue;
                        const double su = uBoth ? std::max(sigp, 0.22) : sigp;
                        const double us = (cl.score + cr.score) * (0.4 + 0.15 * std::log1p(iL.qual) + 0.15 * std::log1p(iR.qual)) *
                                          std::exp(-0.5 * (dpl / su) * (dpl / su));
                        // 放宽前沿遮挡者门槛，使暗细真线也拥有合法前置支配权
                        const bool occ = iL.length >= 6 && iR.length >= 6 && cl.fwhm <= 5.5f && cr.fwhm <= 5.5f &&
                                         cl.score >= 3.5 && cr.score >= 3.5 && dpl <= stol && p3[2] >= zFloor;
                        rp.push_back({cl.x, cr.x, dpl, us, p3, int(li), int(ri), occ, false});
                    }
                }
                mL.assign(csL.size(), 0); mR.assign(csR.size(), 0);
                for (const auto &p : rp)
                    if (p.dpl <= matchTol && p.li >= 0 && p.ri >= 0) {
                        if (csR[Sz(p.ri)].peak < 240.f && csR[Sz(p.ri)].fwhm <= 4.5f && !rGl[Sz(p.ri)]) mL[Sz(p.li)] = 1;
                        if (csL[Sz(p.li)].peak < 240.f && csL[Sz(p.li)].fwhm <= 4.5f && !lGl[Sz(p.li)]) mR[Sz(p.ri)] = 1;
                    }
                auto tryInject = [&](bool l2r) {
                    if (std::abs(l2r ? bE : aE) <= 1e-6) return;
                    const auto &sc = l2r ? csL : csR; const auto &sr = l2r ? qL[Sz(y)] : qR[Sz(y)];
                    const auto &mk = l2r ? mL : mR; const auto &gl = l2r ? lGl : rGl;
                    const auto *dRow = l2r ? rr : rl;
                    for (Sz i = 0; i < sc.size(); ++i) {
                        if (mk[i] || sr[i].length < 8 || sr[i].medPk >= 210.0 || sc[i].peak >= 210.f ||
                            sc[i].fwhm > 4.5f || sc[i].bgMin > 26.f || gl[i]) continue;
                        const double pD = predOpp(l2r, sc[i].x, y, sr[i].slope);
                        if (!oppBrightForInject(dRow, int(std::lround(pD)))) continue;
                        const double xL = l2r ? sc[i].x : pD, xR = l2r ? pD : sc[i].x; cv::Vec3d p3;
                        if (v10Tri(qp, xL, xR, y, p3) && p3[2] >= zFloor)
                            rp.push_back({xL, xR, dplVirt,
                                          sc[i].score * 1.15 * (0.4 + 0.20 * std::log1p(sr[i].qual)) * 0.78,
                                          p3, l2r ? int(i) : -1, l2r ? -1 : int(i), true, true});
                    }
                };
                tryInject(true); tryInject(false);
                if (rp.size() >= 2) { // 强化前置表面支配：dz > 1.8 mm 硬剔除（无视 255 亮度）
                    double zF = std::numeric_limits<double>::infinity();
                    for (const auto &p : rp) if (p.isOcc) zF = std::min(zF, p.p3[2]);
                    if (std::isfinite(zF)) {
                        std::vector<V10RowPair> kept;
                        for (auto p : rp) {
                            const double dz = p.p3[2] - zF;
                            if (dz > 1.8) continue;
                            if (dz > 0.9) p.uScore *= std::exp(-1.8 * dz);
                            kept.push_back(p);
                        }
                        rp.swap(kept);
                    }
                }
            }

            // 1D Viterbi DP
            std::vector<std::vector<double>> dpS(static_cast<Sz>(H));
            std::vector<std::vector<std::pair<int, int>>> dpP(static_cast<Sz>(H));
            int lastY = -1;
            for (int y = 0; y < H; ++y) {
                const auto &ps = rowPairs[Sz(y)]; if (ps.empty()) continue;
                std::vector<double> cD(ps.size()); std::vector<std::pair<int, int>> cP(ps.size(), {-1, -1});
                for (Sz k = 0; k < ps.size(); ++k) cD[k] = ps[k].uScore;
                if (lastY >= 0) {
                    const int dy = y - lastY; const auto &pPs = rowPairs[Sz(lastY)]; const auto &pDp = dpS[Sz(lastY)];
                    const int bk = int(std::distance(pDp.begin(), std::max_element(pDp.begin(), pDp.end())));
                    const double jBase = pDp[Sz(bk)] - ((dy <= 12) ? 16.0 : 0.0), pZ = pPs[Sz(bk)].p3[2];
                    for (Sz k = 0; k < ps.size(); ++k) {
                        const auto &p = ps[k];
                        double best = jBase + p.uScore - ((dy <= 12 && p.p3[2] - pZ > 3.0) ? 8.0 : 0.0);
                        std::pair<int, int> from{lastY, bk};
                        if (dy <= 12)
                            for (Sz pk = 0; pk < pPs.size(); ++pk) {
                                const double duL = std::abs(p.xL - pPs[pk].xL), duR = std::abs(p.xR - pPs[pk].xR), dz = std::abs(p.p3[2] - pPs[pk].p3[2]);
                                if (duL <= 2.2 * dy + 1.5 && duR <= 2.2 * dy + 1.5 && dz <= 1.2 * dy + 1.0) {
                                    const double v = pDp[pk] + p.uScore - (1.6 * (duL + duR) + 2.2 * dz) / std::max(1.0, double(dy));
                                    if (v > best) { best = v; from = {lastY, int(pk)}; }
                                }
                            }
                        cD[k] = best; cP[k] = from;
                    }
                }
                dpS[Sz(y)] = std::move(cD); dpP[Sz(y)] = std::move(cP); lastY = y;
            }

            // 回溯 + 4A 去偏
            const double debiasThr = std::max(0.055, 2.5 * mresS);
            if (lastY >= 0) {
                int y = lastY, k = int(std::distance(dpS[Sz(y)].begin(), std::max_element(dpS[Sz(y)].begin(), dpS[Sz(y)].end())));
                while (y >= 0 && k >= 0) {
                    const auto &ch = rowPairs[Sz(y)][Sz(k)];
                    double xL = ch.xL, xR = ch.xR;
                    if (!ch.injected && ch.li >= 0 && ch.ri >= 0) {
                        const Sz li = Sz(ch.li), ri = Sz(ch.ri);
                        const auto &cl = cL[Sz(y)][li]; const auto &cr = cR[Sz(y)][ri];
                        const auto &iL = qL[Sz(y)][li]; const auto &iR = qR[Sz(y)][ri];
                        const bool lGl = lGlAll[Sz(y)][li], rGl = rGlAll[Sz(y)][ri];
                        const bool cLOk = cl.peak < 185.f && cl.fwhm <= 3.8f && cl.bgMin <= 24.f && !lGl;
                        const bool cROk = cr.peak < 185.f && cr.fwhm <= 3.8f && cr.bgMin <= 24.f && !rGl;
                        const bool gL = cl.peak >= 175.f || cl.fwhm >= 4.2f || cl.bgMin >= 26.f || lGl || lCp12All[Sz(y)][li];
                        const bool gR = cr.peak >= 175.f || cr.fwhm >= 4.2f || cr.bgMin >= 26.f || rGl || rCp12All[Sz(y)][ri];
                        const auto *rl = leftRect.ptr<std::uint8_t>(y); const auto *rr = rightRect.ptr<std::uint8_t>(y);
                        if (cLOk && gR && std::abs(bE) > 1e-6) {
                            const double sL = iL.hasSlope ? iL.slope : 0.0;
                            if (sresS(ch.p3, -(aE * sL + cE) / bE) > debiasThr) {
                                const double pr = predOpp(true, xL, y, sL); const int ir = int(std::lround(pr));
                                if (std::abs(pr - xR) <= 4.5 && ir >= 2 && ir < W - 2 && std::max({rr[ir - 1], rr[ir], rr[ir + 1]}) >= 28) xR = pr;
                            }
                        } else if (cROk && gL && std::abs(aE) > 1e-6) {
                            const double sR = iR.hasSlope ? iR.slope : 0.0;
                            if (sresS(ch.p3, sR) > debiasThr) {
                                const double pl = predOpp(false, xR, y, sR); const int il = int(std::lround(pl));
                                if (std::abs(pl - xL) <= 4.5 && il >= 2 && il < W - 2 && std::max({rl[il - 1], rl[il], rl[il + 1]}) >= 28) xL = pl;
                            }
                        }
                    }
                    res.left[Sz(y)] = xL; res.right[Sz(y)] = xR;
                    const auto prev = dpP[Sz(y)][Sz(k)]; y = prev.first; k = prev.second;
                }
            }
        } else {
            struct ColdCand { double rank, medZ; std::vector<std::tuple<int, double, double>> ov; };
            std::vector<ColdCand> cands; std::vector<int> lRow(static_cast<Sz>(H), -1);
            bool hasNear = false; const double farThr = 0.65 * qp.maxZ;
            for (Sz li = 0; li < std::min<Sz>(tL.size(), 5); ++li) {
                for (int k = 0; k < int(tL[li].pts.size()); ++k) lRow[Sz(tL[li].pts[Sz(k)].y)] = k;
                for (Sz ri = 0; ri < std::min<Sz>(tR.size(), 5); ++ri) {
                    std::vector<std::tuple<int, double, double>> ov; std::vector<double> zs;
                    for (const auto &pr : tR[ri].pts) {
                        const int lk = lRow[Sz(pr.y)]; if (lk < 0) continue;
                        const double xl = tL[li].pts[Sz(lk)].c.x, xr = pr.c.x; cv::Vec3d p3;
                        if (v10Tri(qp, xl, xr, pr.y, p3)) { ov.emplace_back(pr.y, xl, xr); zs.push_back(p3[2]); }
                    }
                    if (ov.size() >= 20) {
                        const double mz = v10Median(zs);
                        if (mz <= farThr) hasNear = true;
                        cands.push_back({std::sqrt(std::max(0.0, tL[li].qual * tR[ri].qual)) * double(ov.size()), mz, std::move(ov)});
                    }
                }
                for (const auto &pl : tL[li].pts) lRow[Sz(pl.y)] = -1;
            }
            std::sort(cands.begin(), cands.end(), [](const ColdCand &a, const ColdCand &b) { return a.rank > b.rank; });
            for (const auto &cd : cands) {
                if (hasNear && cd.medZ > farThr) continue;
                for (const auto &t : cd.ov)
                    if (!std::isfinite(res.left[Sz(std::get<0>(t))])) {
                        res.left[Sz(std::get<0>(t))] = std::get<1>(t); res.right[Sz(std::get<0>(t))] = std::get<2>(t);
                    }
            }
        }

        // 单遍三维后滤波：4C 夹心深槽守卫 + 保留段长 >= 6 + 边界裁剪
        std::vector<std::vector<std::pair<int, cv::Vec3d>>> segs;
        std::vector<std::pair<int, cv::Vec3d>> cur;
        for (int y = 0; y < H; ++y) {
            if (!std::isfinite(res.left[Sz(y)])) continue;
            cv::Vec3d p3;
            if (!v10Tri(qp, res.left[Sz(y)], res.right[Sz(y)], y, p3)) { res.left[Sz(y)] = res.right[Sz(y)] = kV10Nan; continue; }
            if (!cur.empty() && (y - cur.back().first > 6 || cv::norm(p3 - cur.back().second) > 2.2 + 0.4 * (y - cur.back().first))) {
                segs.push_back(std::move(cur)); cur.clear();
            }
            cur.emplace_back(y, p3);
        }
        if (!cur.empty()) segs.push_back(std::move(cur));
        std::vector<std::uint8_t> keep(static_cast<Sz>(H), 0); std::vector<double> zs;
        for (Sz si = 0; si < segs.size(); ++si) {
            const auto &sg = segs[si]; if (sg.size() < 6) continue;
            bool drop = false;
            if (sg.size() <= 35) {
                int pI = -1, nI = -1;
                for (int j = int(si) - 1; j >= 0; --j) if (segs[Sz(j)].size() >= 25) { pI = j; break; }
                for (Sz j = si + 1; j < segs.size(); ++j) if (segs[j].size() >= 25) { nI = int(j); break; }
                if (pI >= 0 && nI >= 0 && sg.front().first - segs[Sz(pI)].back().first <= 15 && segs[Sz(nI)].front().first - sg.back().first <= 15) {
                    const double zEnv = std::max(segs[Sz(pI)].back().second[2], segs[Sz(nI)].front().second[2]);
                    zs.clear(); for (const auto &pt : sg) zs.push_back(pt.second[2]);
                    drop = (v10Median(zs) > zEnv + 2.5);
                }
            }
            if (!drop) for (const auto &pt : sg) keep[Sz(pt.first)] = 1;
        }
        for (int y = 0; y < H; ++y) {
            if (!keep[Sz(y)]) { res.left[Sz(y)] = res.right[Sz(y)] = kV10Nan; }
            else { res.left[Sz(y)] = std::clamp(res.left[Sz(y)], 0.0, double(W - 1)); res.right[Sz(y)] = std::clamp(res.right[Sz(y)], 0.0, double(W - 1)); }
        }
        return res;
    }

private:
    struct CacheState {
        bool hasPrev = false;
        cv::Vec3d prevN{1, 0, 0};
        double prevD = 0, baselineMm = 0;
        V10PlanePencil pencil;
        int width = 0, height = 0;
        std::chrono::steady_clock::time_point stamp{};
    };
    mutable std::mutex cacheMutex_;
    mutable CacheState cache_;
};

} // namespace

std::unique_ptr<ICenterlineExtractor> makeFastNarrowRidgeV10Extractor() {
    return std::make_unique<FastNarrowRidgeV10Extractor>();
}

} // namespace luma
