#pragma once

#include "HeliosIntegral.h"
#include "ColorModels.h"
#include "Types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tt {
namespace detail {

// ==================== Helios-V12 防混叠 16x24 结构 + 无 atan2 C-HOG + 4x4 色彩 + 4 槽原型库 + Stage-1 O(1) 算子 ====================

struct EllipticWeights16x24 {
    static constexpr int kW = 16;
    static constexpr int kH = 24;
    static constexpr int kN = kW * kH;
    std::array<float, kN> w{};
    float sumW = 0.0f;
    float stripSumW[3]{};

    EllipticWeights16x24() {
        float acc = 0.0f;
        stripSumW[0] = stripSumW[1] = stripSumW[2] = 0.0f;
        for (int r = 0; r < kH; ++r) {
            const float ny = (static_cast<float>(r) + 0.5f) / (static_cast<float>(kH) * 0.5f) - 1.0f;
            for (int c = 0; c < kW; ++c) {
                const float nx = (static_cast<float>(c) + 0.5f) / (static_cast<float>(kW) * 0.5f) - 1.0f;
                const float r2 = nx * nx + ny * ny;
                const float val = std::max(0.25f, 1.0f - 0.35f * r2);
                w[static_cast<size_t>(r) * kW + static_cast<size_t>(c)] = val;
                acc += val;
                if (r < 12) stripSumW[0] += val;
                if (r >= 6 && r < 18) stripSumW[1] += val;
                if (r >= 12) stripSumW[2] += val;
            }
        }
        sumW = acc;
    }

    // 无监督模板前景权重掩码（仅在 T0 初始化时计算一次，左右对称以兼容 T0_flip）：
    // 保护核心椭圆区，对与模板最外圈背景高度一致且缺乏梯度的外缘格衰减权重，适用于人/车通用去背景
    static EllipticWeights16x24 buildFromTemplate(const HeliosIntegral& integral, float cx, float cy, float wBox, float hBox) {
        EllipticWeights16x24 out;
        if (!integral.valid() ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(wBox) || !std::isfinite(hBox) ||
            wBox < 36.0f || hBox < 36.0f) return out;

        const float xStart = cx - 0.5f * wBox;
        const float yStart = cy - 0.5f * hBox;
        int bx[kW + 1];
        int by[kH + 1];
        for (int c = 0; c <= kW; ++c) {
            bx[c] = static_cast<int>(std::lround(xStart + (static_cast<float>(c) * wBox) / static_cast<float>(kW)));
        }
        for (int r = 0; r <= kH; ++r) {
            by[r] = static_cast<int>(std::lround(yStart + (static_cast<float>(r) * hBox) / static_cast<float>(kH)));
        }

        float g[kN];
        float c1[kN]{};
        float c2[kN]{};
        float bgSumL = 0.0f, bgSumL2 = 0.0f, bgSumC1 = 0.0f, bgSumC2 = 0.0f;
        int bgCnt = 0;
        for (int r = 0; r < kH; ++r) {
            const size_t rowOff = static_cast<size_t>(r) * kW;
            for (int c = 0; c < kW; ++c) {
                const size_t idx = rowOff + static_cast<size_t>(c);
                if (integral.hasColor) {
                    float mL = 0.0f, mO1 = 0.0f, mO2 = 0.0f;
                    integral.rectMeanLO1O2(bx[c], by[r], bx[c + 1], by[r + 1], mL, mO1, mO2);
                    g[idx] = mL;
                    const float den = std::max(mL, 12.0f) + 8.0f;
                    c1[idx] = mO1 / den;
                    c2[idx] = mO2 / den;
                } else {
                    g[idx] = integral.rectMeanL(bx[c], by[r], bx[c + 1], by[r + 1]);
                }
                if (r == 0 || r == kH - 1 || c == 0 || c == kW - 1) {
                    bgSumL += g[idx];
                    bgSumL2 += g[idx] * g[idx];
                    if (integral.hasColor) {
                        bgSumC1 += c1[idx];
                        bgSumC2 += c2[idx];
                    }
                    ++bgCnt;
                }
            }
        }
        if (bgCnt <= 0) return out;
        const float invBg = 1.0f / static_cast<float>(bgCnt);
        const float bgL = bgSumL * invBg;
        const float bgStd = std::sqrt(std::max(0.0f, bgSumL2 * invBg - bgL * bgL));
        const float bgC1 = bgSumC1 * invBg;
        const float bgC2 = bgSumC2 * invBg;
        const float lNorm = std::max(bgStd, 14.0f) + 8.0f;

        std::array<float, kN> rawW{};
        for (int r = 0; r < kH; ++r) {
            const float ny = (static_cast<float>(r) + 0.5f) / (static_cast<float>(kH) * 0.5f) - 1.0f;
            const int ru = (r > 0) ? (r - 1) : 0;
            const int rd = (r + 1 < kH) ? (r + 1) : (kH - 1);
            const size_t rowOff = static_cast<size_t>(r) * kW;
            for (int c = 0; c < kW; ++c) {
                const float nx = (static_cast<float>(c) + 0.5f) / (static_cast<float>(kW) * 0.5f) - 1.0f;
                const float r2 = nx * nx + ny * ny;
                const size_t idx = rowOff + static_cast<size_t>(c);
                const float baseW = out.w[idx];
                if (r2 <= 0.80f) {
                    rawW[idx] = baseW;
                    continue;
                }
                const int cl = (c > 0) ? (c - 1) : 0;
                const int cr = (c + 1 < kW) ? (c + 1) : (kW - 1);
                const float gx = std::fabs(g[rowOff + static_cast<size_t>(cr)] - g[rowOff + static_cast<size_t>(cl)]);
                const float gy = std::fabs(g[static_cast<size_t>(rd) * kW + static_cast<size_t>(c)]
                                         - g[static_cast<size_t>(ru) * kW + static_cast<size_t>(c)]);
                const float dL = std::fabs(g[idx] - bgL) / lNorm;
                const float dC = integral.hasColor ? std::hypot(c1[idx] - bgC1, c2[idx] - bgC2) : 0.0f;
                const float fgConf = std::clamp(0.45f * dL + 0.015f * (gx + gy) + 2.2f * dC, 0.0f, 1.0f);
                const float outerBlend = std::clamp((r2 - 0.80f) / 0.65f, 0.0f, 1.0f);
                rawW[idx] = baseW * (1.0f - 0.22f * outerBlend * (1.0f - fgConf));
            }
        }

        // 左右对称化：确保 T0 与水平镜像 T0_flip 共享同一套前景权重掩码，零额外计算开销
        out.sumW = 0.0f;
        out.stripSumW[0] = out.stripSumW[1] = out.stripSumW[2] = 0.0f;
        for (int r = 0; r < kH; ++r) {
            const size_t rowOff = static_cast<size_t>(r) * kW;
            for (int c = 0; c < kW; ++c) {
                const float symW = 0.5f * (rawW[rowOff + static_cast<size_t>(c)]
                                         + rawW[rowOff + static_cast<size_t>(kW - 1 - c)]);
                out.w[rowOff + static_cast<size_t>(c)] = symW;
                out.sumW += symW;
                if (r < 12) out.stripSumW[0] += symW;
                if (r >= 6 && r < 18) out.stripSumW[1] += symW;
                if (r >= 12) out.stripSumW[2] += symW;
            }
        }
        return out;
    }
};

inline const EllipticWeights16x24& ellipticWeights16x24() {
    static const EllipticWeights16x24 kEW;
    return kEW;
}

struct PatchMatchDetail {
    float score = 0.0f;
    float zncc = 0.0f;
    float grad = 0.0f;
    float chog = 0.0f;
    float phi2d = 0.0f;
    float partScore = 0.0f;
};

// 16x24 防混叠结构模板（单遍预计算前景加权 ZNCC / 梯度 / 2D 残差 / 无 atan2 中心化 4x6x8 C-HOG / 上中下三段部件模型）
struct PatchTempl {
    static constexpr int kW = 16;
    static constexpr int kH = 24;
    static constexpr int kN = kW * kH;
    static constexpr int kHogDim = 4 * 6 * 8;
    static constexpr int kStrips = 3;

    std::array<float, kN> dw{};
    std::array<float, kN> gx{};
    std::array<float, kN> gy{};
    std::array<float, kN> p2d{};
    std::array<float, kHogDim> chog{};
    float znccSq = 0.0f;
    float gradSq = 0.0f;
    float p2dSq = 0.0f;
    float hogSq = 0.0f;
    float stripDelta[kStrips]{};
    float stripZnccSq[kStrips]{};
    float stripGradSq[kStrips]{};
    bool valid = false;

    static PatchTempl extract(const HeliosIntegral& integral, float cx, float cy, float w, float h,
                              const EllipticWeights16x24& ew = ellipticWeights16x24()) {
        PatchTempl pt;
        if (!integral.valid() ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 0.0f || h <= 0.0f) return pt;

        const float xStart = cx - 0.5f * w;
        const float yStart = cy - 0.5f * h;
        int bx[kW + 1];
        int by[kH + 1];
        for (int c = 0; c <= kW; ++c) {
            bx[c] = static_cast<int>(std::lround(xStart + (static_cast<float>(c) * w) / static_cast<float>(kW)));
        }
        for (int r = 0; r <= kH; ++r) {
            by[r] = static_cast<int>(std::lround(yStart + (static_cast<float>(r) * h) / static_cast<float>(kH)));
        }

        float g[kN];
        float rowMean[kH]{};
        float colMean[kW]{};
        float sumAll = 0.0f;
        float sumWVal = 0.0f;

        for (int r = 0; r < kH; ++r) {
            float rSum = 0.0f;
            const size_t rowOff = static_cast<size_t>(r) * kW;
            for (int c = 0; c < kW; ++c) {
                const float v = integral.rectMeanL(bx[c], by[r], bx[c + 1], by[r + 1]);
                const size_t idx = rowOff + static_cast<size_t>(c);
                g[idx] = v;
                rSum += v;
                colMean[c] += v;
                sumWVal += ew.w[idx] * v;
            }
            rowMean[r] = rSum * (1.0f / static_cast<float>(kW));
            sumAll += rSum;
        }
        for (int c = 0; c < kW; ++c) {
            colMean[c] *= (1.0f / static_cast<float>(kH));
        }
        const float globalMean = sumAll * (1.0f / static_cast<float>(kN));
        const float meanW = sumWVal / std::max(ew.sumW, 1e-5f);

        float znccSq = 0.0f;
        float gradSq = 0.0f;
        float p2dSq = 0.0f;
        float sVal[kStrips]{};
        float sRawSq[kStrips]{};
        float sGradSq[kStrips]{};
        pt.chog.fill(0.0f);

        constexpr float kTan225 = 0.41421356f;
        for (int r = 0; r < kH; ++r) {
            const int ru = (r > 0) ? (r - 1) : 0;
            const int rd = (r + 1 < kH) ? (r + 1) : (kH - 1);
            const size_t rowOff = static_cast<size_t>(r) * kW;
            const size_t rowU = static_cast<size_t>(ru) * kW;
            const size_t rowD = static_cast<size_t>(rd) * kW;
            const int cellY = r >> 2;
            const float rm = rowMean[r];

            for (int c = 0; c < kW; ++c) {
                const int cl = (c > 0) ? (c - 1) : 0;
                const int cr = (c + 1 < kW) ? (c + 1) : (kW - 1);
                const size_t idx = rowOff + static_cast<size_t>(c);
                const float wv = ew.w[idx];

                const float dVal = g[idx] - meanW;
                pt.dw[idx] = dVal;
                const float wd2 = wv * dVal * dVal;
                znccSq += wd2;

                const float gxv = g[rowOff + static_cast<size_t>(cr)] - g[rowOff + static_cast<size_t>(cl)];
                const float gyv = g[rowD + static_cast<size_t>(c)] - g[rowU + static_cast<size_t>(c)];
                pt.gx[idx] = gxv;
                pt.gy[idx] = gyv;
                const float wge = wv * (gxv * gxv + gyv * gyv);
                gradSq += wge;

                const float wd = wv * dVal;
                if (r < 12) { sVal[0] += wd; sRawSq[0] += wd2; sGradSq[0] += wge; }
                if (r >= 6 && r < 18) { sVal[1] += wd; sRawSq[1] += wd2; sGradSq[1] += wge; }
                if (r >= 12) { sVal[2] += wd; sRawSq[2] += wd2; sGradSq[2] += wge; }

                const float p2 = g[idx] - rm - colMean[c] + globalMean;
                pt.p2d[idx] = p2;
                p2dSq += p2 * p2;

                // 无 atan2 / 无 sqrt 8 象限有符号方向量化
                const float ax = std::fabs(gxv);
                const float ay = std::fabs(gyv);
                const float mag = (ax >= ay) ? (ax + kTan225 * ay) : (ay + kTan225 * ax);
                if (mag > 1e-4f) {
                    int bin = 0;
                    if (ay <= ax * kTan225) {
                        bin = (gxv >= 0.0f) ? 0 : 4;
                    } else if (ax <= ay * kTan225) {
                        bin = (gyv >= 0.0f) ? 2 : 6;
                    } else if (gxv >= 0.0f) {
                        bin = (gyv >= 0.0f) ? 1 : 7;
                    } else {
                        bin = (gyv >= 0.0f) ? 3 : 5;
                    }
                    const int cellIdx = cellY * 4 + (c >> 2);
                    pt.chog[static_cast<size_t>(cellIdx * 8 + bin)] += mag;
                }
            }
        }

        // 每个 4x4 cell 内减去 8-bin 均值中心化，消除正象限余弦偏置
        float hogSq = 0.0f;
        for (int cell = 0; cell < 24; ++cell) {
            const size_t base = static_cast<size_t>(cell * 8);
            float cSum = 0.0f;
            for (int b = 0; b < 8; ++b) cSum += pt.chog[base + static_cast<size_t>(b)];
            const float cMean = cSum * 0.125f;
            for (int b = 0; b < 8; ++b) {
                const float v = pt.chog[base + static_cast<size_t>(b)] - cMean;
                pt.chog[base + static_cast<size_t>(b)] = v;
                hogSq += v * v;
            }
        }

        for (int s = 0; s < kStrips; ++s) {
            const float sw = ew.stripSumW[s];
            pt.stripDelta[s] = (sw > 1e-5f) ? (sVal[s] / sw) : 0.0f;
            pt.stripZnccSq[s] = std::max(0.0f, sRawSq[s] - sw * pt.stripDelta[s] * pt.stripDelta[s]);
            pt.stripGradSq[s] = sGradSq[s];
        }

        pt.znccSq = znccSq;
        pt.gradSq = gradSq;
        pt.p2dSq = p2dSq;
        pt.hogSq = hogSq;
        pt.valid = (znccSq > 1e-3f || gradSq > 1e-3f);
        return pt;
    }

    // 生成水平镜像模板 T0_flip（同步翻转空间列、反号 gx 与镜像 8 方向 C-HOG bin）
    static PatchTempl makeFlipped(const PatchTempl& src) {
        PatchTempl dst;
        if (!src.valid) return dst;
        for (int r = 0; r < kH; ++r) {
            const size_t rowOff = static_cast<size_t>(r) * kW;
            for (int c = 0; c < kW; ++c) {
                const size_t dstIdx = rowOff + static_cast<size_t>(c);
                const size_t srcIdx = rowOff + static_cast<size_t>(kW - 1 - c);
                dst.dw[dstIdx] = src.dw[srcIdx];
                dst.gx[dstIdx] = -src.gx[srcIdx];
                dst.gy[dstIdx] = src.gy[srcIdx];
                dst.p2d[dstIdx] = src.p2d[srcIdx];
            }
        }
        static constexpr int kFlipBin[8] = { 4, 3, 2, 1, 0, 7, 6, 5 };
        for (int cy = 0; cy < 6; ++cy) {
            for (int cx = 0; cx < 4; ++cx) {
                const size_t dstBase = static_cast<size_t>((cy * 4 + cx) * 8);
                const size_t srcBase = static_cast<size_t>((cy * 4 + (3 - cx)) * 8);
                for (int b = 0; b < 8; ++b) {
                    dst.chog[dstBase + static_cast<size_t>(kFlipBin[b])] = src.chog[srcBase + static_cast<size_t>(b)];
                }
            }
        }
        dst.znccSq = src.znccSq;
        dst.gradSq = src.gradSq;
        dst.p2dSq = src.p2dSq;
        dst.hogSq = src.hogSq;
        for (int s = 0; s < kStrips; ++s) {
            dst.stripDelta[s] = src.stripDelta[s];
            dst.stripZnccSq[s] = src.stripZnccSq[s];
            dst.stripGradSq[s] = src.stripGradSq[s];
        }
        dst.valid = true;
        return dst;
    }

    static PatchMatchDetail matchDetail(const PatchTempl& tmpl, const PatchTempl& cand,
                                        const EllipticWeights16x24& ew = ellipticWeights16x24()) {
        PatchMatchDetail d;
        if (!tmpl.valid || !cand.valid) return d;
        float dotZ = 0.0f;
        float dotG = 0.0f;
        float dot2 = 0.0f;
        float dotZS[kStrips]{};
        float dotGS[kStrips]{};
        constexpr size_t kRow6 = 6u * static_cast<size_t>(kW);
        constexpr size_t kRow12 = 12u * static_cast<size_t>(kW);
        constexpr size_t kRow18 = 18u * static_cast<size_t>(kW);
        for (size_t i = 0; i < kN; ++i) {
            const float wv = ew.w[i];
            const float wz = wv * tmpl.dw[i] * cand.dw[i];
            const float wg = wv * (tmpl.gx[i] * cand.gx[i] + tmpl.gy[i] * cand.gy[i]);
            dotZ += wz;
            dotG += wg;
            dot2 += tmpl.p2d[i] * cand.p2d[i];
            if (i < kRow12) { dotZS[0] += wz; dotGS[0] += wg; }
            if (i >= kRow6 && i < kRow18) { dotZS[1] += wz; dotGS[1] += wg; }
            if (i >= kRow12) { dotZS[2] += wz; dotGS[2] += wg; }
        }
        float dotH = 0.0f;
        for (size_t i = 0; i < kHogDim; ++i) {
            dotH += tmpl.chog[i] * cand.chog[i];
        }

        const float regZ = ew.sumW * 36.0f;
        const float regG = ew.sumW * 64.0f;
        const float reg2 = static_cast<float>(kN) * 36.0f;
        const float regH = 400.0f;

        const float denZ = std::sqrt(std::max(tmpl.znccSq, regZ) * std::max(cand.znccSq, regZ));
        const float denG = std::sqrt(std::max(tmpl.gradSq, regG) * std::max(cand.gradSq, regG));
        const float den2 = std::sqrt(std::max(tmpl.p2dSq, reg2) * std::max(cand.p2dSq, reg2));
        const float denH = std::sqrt(std::max(tmpl.hogSq, regH) * std::max(cand.hogSq, regH));

        d.zncc = (tmpl.znccSq > 1e-4f && denZ > 1e-6f) ? std::clamp(dotZ / denZ, -1.0f, 1.0f) : 0.0f;
        d.grad = (tmpl.gradSq > 1e-4f && denG > 1e-6f) ? std::clamp(dotG / denG, -1.0f, 1.0f) : 0.0f;
        d.phi2d = (tmpl.p2dSq > 1e-4f && den2 > 1e-6f) ? std::clamp(dot2 / den2, -1.0f, 1.0f) : 0.0f;
        d.chog = (tmpl.hogSq > 1e-4f && denH > 1e-6f) ? std::clamp(dotH / denH, -1.0f, 1.0f) : 0.0f;

        float sStruct = 0.38f * std::max(0.0f, d.zncc)
                      + 0.26f * std::max(0.0f, d.grad)
                      + 0.36f * std::max(0.0f, d.chog);
        if (d.phi2d < 0.14f) {
            sStruct *= (0.40f + 4.28f * std::max(0.0f, d.phi2d));
        }
        d.score = std::clamp(sStruct, 0.0f, 1.0f);

        // 上/中/下三段抗遮挡部件评分：自动丢弃最差 1 段（遮挡/换色区），要求其余 2 段协同吻合
        float sPart[kStrips]{};
        for (int s = 0; s < kStrips; ++s) {
            const float sw = ew.stripSumW[s];
            const float rZ = sw * 36.0f;
            const float rG = sw * 64.0f;
            const float covZ = dotZS[s] - sw * tmpl.stripDelta[s] * cand.stripDelta[s];
            const float dZ = std::sqrt(std::max(tmpl.stripZnccSq[s], rZ) * std::max(cand.stripZnccSq[s], rZ));
            const float dG = std::sqrt(std::max(tmpl.stripGradSq[s], rG) * std::max(cand.stripGradSq[s], rG));
            const float zs = (tmpl.stripZnccSq[s] > 1e-4f && dZ > 1e-6f) ? std::clamp(covZ / dZ, 0.0f, 1.0f) : 0.0f;
            const float gs = (tmpl.stripGradSq[s] > 1e-4f && dG > 1e-6f) ? std::clamp(dotGS[s] / dG, 0.0f, 1.0f) : 0.0f;
            sPart[s] = 0.62f * zs + 0.38f * gs;
        }
        // 取 3 个半身滑窗区 (上 0..11 / 中 6..17 / 下 12..23) 的最优区，兼顾下/上/双端遮挡且保留充足对比度统计
        const float bestZone = std::max(sPart[0], std::max(sPart[1], sPart[2]));
        d.partScore = std::clamp(bestZone, 0.0f, 1.0f);
        return d;
    }

    static float matchStruct(const PatchTempl& tmpl, const PatchTempl& cand,
                             const EllipticWeights16x24& ew = ellipticWeights16x24()) {
        return matchDetail(tmpl, cand, ew).score;
    }

    // 深度局部遮挡部件匹配：高瘦目标(行人)锚定头肩顶部 0..8 行(37.5%)，宽扁目标(车辆/婴儿车)锚定左右半区
    static float matchDeepPart(const PatchTempl& tmpl, const PatchTempl& cand, bool tallTarget) {
        if (!tmpl.valid || !cand.valid) return 0.0f;
        auto evalBox = [&](int r0, int r1, int c0, int c1) -> float {
            const int cnt = (r1 - r0) * (c1 - c0);
            if (cnt <= 0) return 0.0f;
            float meanT = 0.0f;
            float meanC = 0.0f;
            for (int r = r0; r < r1; ++r) {
                const size_t off = static_cast<size_t>(r) * kW;
                for (int c = c0; c < c1; ++c) {
                    const size_t idx = off + static_cast<size_t>(c);
                    meanT += tmpl.dw[idx];
                    meanC += cand.dw[idx];
                }
            }
            const float invN = 1.0f / static_cast<float>(cnt);
            meanT *= invN;
            meanC *= invN;

            float dotZ = 0.0f, sqT = 0.0f, sqC = 0.0f;
            float dotG = 0.0f, gSqT = 0.0f, gSqC = 0.0f;
            for (int r = r0; r < r1; ++r) {
                const size_t off = static_cast<size_t>(r) * kW;
                for (int c = c0; c < c1; ++c) {
                    const size_t idx = off + static_cast<size_t>(c);
                    const float dt = tmpl.dw[idx] - meanT;
                    const float dc = cand.dw[idx] - meanC;
                    dotZ += dt * dc;
                    sqT += dt * dt;
                    sqC += dc * dc;
                    dotG += tmpl.gx[idx] * cand.gx[idx] + tmpl.gy[idx] * cand.gy[idx];
                    gSqT += tmpl.gx[idx] * tmpl.gx[idx] + tmpl.gy[idx] * tmpl.gy[idx];
                    gSqC += cand.gx[idx] * cand.gx[idx] + cand.gy[idx] * cand.gy[idx];
                }
            }
            const float rZ = static_cast<float>(cnt) * 36.0f;
            const float rG = static_cast<float>(cnt) * 64.0f;
            const float dZ = std::sqrt(std::max(sqT, rZ) * std::max(sqC, rZ));
            const float dG = std::sqrt(std::max(gSqT, rG) * std::max(gSqC, rG));
            const float zs = (sqT > 1e-4f && dZ > 1e-6f) ? std::clamp(dotZ / dZ, 0.0f, 1.0f) : 0.0f;
            const float gs = (gSqT > 1e-4f && dG > 1e-6f) ? std::clamp(dotG / dG, 0.0f, 1.0f) : 0.0f;
            return std::clamp(0.58f * zs + 0.42f * gs, 0.0f, 1.0f);
        };
        if (tallTarget) {
            return evalBox(0, 9, 0, kW);
        }
        return std::max(evalBox(0, kH, 0, kW / 2), evalBox(0, kH, kW / 2, kW));
    }
};

// Stage-1 O(1) 4x4 零均值单位化亮度向量（用于 Box-WZNCC 高速初筛）
struct Box4x4Templ {
    static constexpr int kCells = 16;
    std::array<float, kCells> unit{}; // 预乘 kCellW 后的零均值单位向量
    bool valid = false;

    static Box4x4Templ extract(const HeliosIntegral& integral, float cx, float cy, float w, float h) {
        Box4x4Templ bt;
        if (!integral.valid() ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 0.0f || h <= 0.0f) return bt;
        const float xStart = cx - 0.5f * w;
        const float yStart = cy - 0.5f * h;
        int bx[5];
        int by[5];
        for (int i = 0; i <= 4; ++i) {
            bx[i] = static_cast<int>(std::lround(xStart + (static_cast<float>(i) * w) * 0.25f));
            by[i] = static_cast<int>(std::lround(yStart + (static_cast<float>(i) * h) * 0.25f));
        }

        float g[kCells];
        float sumWG = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const int idx = r * 4 + c;
                g[idx] = integral.rectMeanL(bx[c], by[r], bx[c + 1], by[r + 1]);
                sumWG += ExactColor4x4::kCellW[idx] * g[idx];
            }
        }
        const float meanG = sumWG / ExactColor4x4::kSumW;
        float sq = 0.0f;
        for (int i = 0; i < kCells; ++i) {
            const float d = g[i] - meanG;
            sq += ExactColor4x4::kCellW[i] * d * d;
        }
        if (sq <= 1e-4f) return bt;
        const float invNorm = 1.0f / std::sqrt(sq);
        for (int i = 0; i < kCells; ++i) {
            bt.unit[static_cast<size_t>(i)] = ExactColor4x4::kCellW[i] * (g[i] - meanG) * invNorm;
        }
        bt.valid = true;
        return bt;
    }

    static Box4x4Templ makeFlipped(const Box4x4Templ& src) {
        Box4x4Templ dst;
        if (!src.valid) return dst;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                dst.unit[static_cast<size_t>(r * 4 + c)] = src.unit[static_cast<size_t>(r * 4 + (3 - c))];
            }
        }
        dst.valid = true;
        return dst;
    }
};

inline float weightedHarmonic(float s, float c, float wc = 0.38f) {
    const float ws = 1.0f - wc;
    const float sc = std::max(s, 1e-4f);
    const float cc = std::max(c, 1e-4f);
    return 1.0f / (ws / sc + wc / cc);
}

// 4 槽多视图原型库（T0 不可变 + T0_flip 镜像 + P1..P3 LRU + Stage-1 O(1) 初筛算子）
class HeliosVerifier {
public:
    struct EvalResult {
        float total = 0.0f;
        float structS = 0.0f;
        float s0 = 0.0f;
        float sFlip = 0.0f;
        float patchZncc = 0.0f;
        float patchGrad = 0.0f;
        float patchHog = 0.0f;
        float phi2d = 0.0f;
        float partScore = 0.0f;
        float cScore = 0.0f;
        float z0 = 1.0f;
        int bestProtoIdx = 0;
        bool useColor = false;
    };

    void clear() {
        for (auto& slot : protos_) {
            slot = ProtoSlot{};
        }
        t0Flip_ = ProtoSlot{};
        liveSlot_ = ProtoSlot{};
        fgW_ = EllipticWeights16x24{};
        partColor_.clear();
        sideSnap_ = {};
        lastSideSnapFrame_ = -1000;
        lastProtoWriteFrame_ = -1000;
        lastReacquireFrame_ = -1000;
    }

    void clearDynamicProtos() {
        for (size_t i = 1; i < protos_.size(); ++i) {
            protos_[i] = ProtoSlot{};
        }
        liveSlot_ = ProtoSlot{};
        lastProtoWriteFrame_ = -1000;
    }

    void resetDynamicSlots() {
        clearDynamicProtos();
        partColor_.clear();
        sideSnap_ = {};
        lastSideSnapFrame_ = -1000;
    }

    bool initialized() const { return protos_[0].valid; }
    bool hasColorTemplate() const { return protos_[0].valid && protos_[0].color.valid; }
    float templateChromaConf() const {
        if (!hasColorTemplate()) return 0.0f;
        return std::clamp((protos_[0].color.chromaEnergy - 0.06f) / 0.14f, 0.0f, 1.0f);
    }

    void markReacquire(int frameIdx) {
        lastReacquireFrame_ = frameIdx;
    }

    void clearPartColor() { partColor_.clear(); }
    bool hasPartColor() const { return partColor_.active(); }
    bool isPartColorArmed() const { return partColor_.armed(); }
    float partColorBgContrast() const { return partColor_.learnedContrast(); }

    // 仅与不可变锚点 T0 / T0_flip 比对深度遮挡可见部件（杜绝动态原型自漂移）
    float evalDeepPart(const HeliosIntegral& integral, float cx, float cy, float w, float h) const {
        if (!protos_[0].valid || !integral.valid() || w <= 0.0f || h <= 0.0f) return 0.0f;
        const PatchTempl cand = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!cand.valid) return 0.0f;
        const bool tallTarget = (h > 1.2f * w);
        float best = PatchTempl::matchDeepPart(protos_[0].patch, cand, tallTarget);
        if (t0Flip_.valid) {
            best = std::max(best, 0.97f * PatchTempl::matchDeepPart(t0Flip_.patch, cand, tallTarget));
        }
        return best;
    }

    // 车辆通道横向左/右半区部件匹配（仅对不可变锚点 T0 / T0_flip 评估，应对横向交会遮挡且防漂移）
    float evalHorizontalHalfPart(const HeliosIntegral& integral, float cx, float cy, float w, float h) const {
        if (!protos_[0].valid || !integral.valid() || w <= 0.0f || h <= 0.0f) return 0.0f;
        const PatchTempl cand = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!cand.valid) return 0.0f;
        float best = PatchTempl::matchDeepPart(protos_[0].patch, cand, false);
        if (t0Flip_.valid) {
            best = std::max(best, 0.97f * PatchTempl::matchDeepPart(t0Flip_.patch, cand, false));
        }
        return best;
    }
    void updatePartColor(const HeliosIntegral& integral, float cx, float cy, float w, float h) {
        partColor_.update(integral, cx, cy, w, h);
    }
    float evalPartColor(const HeliosIntegral& integral, float cx, float cy, float w, float h) const {
        return partColor_.eval(integral, cx, cy, w, h);
    }
    float evalPartColorContrast(const HeliosIntegral& integral, float cx, float cy, float w, float h) const {
        return partColor_.evalContrast(integral, cx, cy, w, h);
    }
    float evalPartColorStrict(const HeliosIntegral& integral, float cx, float cy, float w, float h, float* minBandOut = nullptr) const {
        return partColor_.evalStrict(integral, cx, cy, w, h, minBandOut);
    }
    // O(1) 纯 4x4 色彩打分（免 PatchTempl/C-HOG 提取，用于局部色彩抗拉偏快速搜寻）
    float evalColor4x4Only(const HeliosIntegral& integral, float cx, float cy, float w, float h, float* z0Out = nullptr) const {
        if (!protos_[0].valid || !integral.valid() || !integral.hasColor || !protos_[0].color.valid) {
            if (z0Out) *z0Out = 0.0f;
            return 0.0f;
        }
        const ExactColor4x4 candColor = ExactColor4x4::extract(integral, cx, cy, w, h);
        if (!candColor.valid) {
            if (z0Out) *z0Out = 0.0f;
            return 0.0f;
        }
        const float z0 = ExactColor4x4::match(protos_[0].color, candColor);
        if (z0Out) *z0Out = z0;
        float bestC = z0;
        if (t0Flip_.valid && t0Flip_.color.valid) {
            bestC = std::max(bestC, ExactColor4x4::match(t0Flip_.color, candColor));
        }
        for (size_t i = 1; i < protos_.size(); ++i) {
            if (!protos_[i].valid || !protos_[i].color.valid) continue;
            bestC = std::max(bestC, ExactColor4x4::match(protos_[i].color, candColor));
        }
        return bestC;
    }
    bool hasSideSnap() const { return sideSnap_.valid; }

    // 受控侧身结构快照：仅在稳态武装后的清晰过渡侧身帧抓拍（不进入主原型库，绝不抬升背景次优分）
    bool maybeUpdateSideSnap(const HeliosIntegral& integral, float cx, float cy, float w, float h,
                             const EvalResult& ev, bool apceHealthy, float maxResp,
                             float partColStrict, float partColMinBand, float partColContrast,
                             int frameIdx) {
        if (!protos_[0].valid || !integral.valid() || !ev.useColor) return false;
        if (!partColor_.armed() || templateChromaConf() < 0.35f) return false;
        if (!apceHealthy || maxResp < 0.38f) return false;
        if (frameIdx - lastSideSnapFrame_ < 12) return false;
        const float t0Struct = std::max(ev.s0, 0.97f * ev.sFlip);
        if (t0Struct < 0.14f || t0Struct > 0.42f) return false;
        if (ev.phi2d < 0.18f) return false;
        if (partColStrict < 0.84f || partColMinBand < 0.72f || partColContrast < 0.075f) return false;

        PatchTempl pt = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!pt.valid) return false;
        sideSnap_ = pt;
        lastSideSnapFrame_ = frameIdx;
        return true;
    }

    // 仅对已通过严格 3 段颜色闸门的候选评估侧身快照结构相似度
    float evalSideSnapStruct(const HeliosIntegral& integral, float cx, float cy, float w, float h) const {
        if (!sideSnap_.valid || !integral.valid() || w <= 0.0f || h <= 0.0f) return 0.0f;
        const PatchTempl cand = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!cand.valid) return 0.0f;
        return PatchTempl::matchStruct(sideSnap_, cand, fgW_);
    }

    // 由初始模板图（灰度 + 可选 3 通道 BGR）锁死 0 号不可变原型 T0 与水平镜像 T0_flip
    bool initFromTemplate(const tt::Image& templGray,
                          const unsigned char* templBgr = nullptr,
                          int bgrW = 0, int bgrH = 0, int bgrStride = 0) {
        clear();
        HeliosIntegral ii;
        if (!ii.build(templGray, templBgr, bgrW, bgrH, bgrStride, false)) {
            return false;
        }
        return initFromFrame(ii,
                             static_cast<float>(templGray.width) * 0.5f,
                             static_cast<float>(templGray.height) * 0.5f,
                             static_cast<float>(templGray.width),
                             static_cast<float>(templGray.height));
    }

    bool initFromFrame(const HeliosIntegral& integral, float cx, float cy, float w, float h) {
        clear();
        fgW_ = EllipticWeights16x24::buildFromTemplate(integral, cx, cy, w, h);
        PatchTempl pt = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!pt.valid) return false;
        protos_[0].patch = pt;
        protos_[0].box4x4 = Box4x4Templ::extract(integral, cx, cy, w, h);
        if (integral.hasColor) {
            protos_[0].color = ExactColor4x4::extract(integral, cx, cy, w, h);
            protos_[0].col1x3 = Color1x3Templ::extract(integral, cx, cy, w, h);
        }
        protos_[0].valid = true;
        protos_[0].lastUsedFrame = 0;

        t0Flip_.patch = PatchTempl::makeFlipped(protos_[0].patch);
        t0Flip_.box4x4 = Box4x4Templ::makeFlipped(protos_[0].box4x4);
        if (protos_[0].color.valid) {
            t0Flip_.color = ExactColor4x4::makeFlipped(protos_[0].color);
            t0Flip_.col1x3 = protos_[0].col1x3;
        }
        t0Flip_.valid = t0Flip_.patch.valid;
        return true;
    }

    // 同步在线模板更新（供 NccDetector::updateTemplate 使用，更新在线活跃模板 liveSlot_ 而不改不可变 T0）
    void setWorkingTemplate(const tt::Image& workGray) {
        if (!protos_[0].valid) return;
        HeliosIntegral ii;
        if (!ii.build(workGray, nullptr, 0, 0, 0, false)) return;
        const float w = static_cast<float>(workGray.width);
        const float h = static_cast<float>(workGray.height);
        PatchTempl pt = PatchTempl::extract(ii, w * 0.5f, h * 0.5f, w, h, fgW_);
        if (!pt.valid) return;
        liveSlot_.patch = pt;
        liveSlot_.box4x4 = Box4x4Templ::extract(ii, w * 0.5f, h * 0.5f, w, h);
        liveSlot_.color = ExactColor4x4{};
        liveSlot_.col1x3 = Color1x3Templ{};
        liveSlot_.valid = true;
        liveSlot_.lastUsedFrame = 0;
    }

    // Stage-1 O(1) 4x4 Box-WZNCC（跨 T0 / liveSlot_ / T0_flip / 活跃原型取最大响应，平坦窗早退）
    float evalStage1Box(const HeliosIntegral& integral, int x, int y, int bw, int bh) const {
        if (!protos_[0].valid || !protos_[0].box4x4.valid || !integral.valid()) return 0.0f;
        const int bx[5] = { x, x + (bw >> 2), x + (bw >> 1), x + ((bw * 3) >> 2), x + bw };
        const int by[5] = { y, y + (bh >> 2), y + (bh >> 1), y + ((bh * 3) >> 2), y + bh };

        float candG[16];
        float sumWG = 0.0f;
        float sumWG2 = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const int idx = r * 4 + c;
                const float g = integral.rectMeanL(bx[c], by[r], bx[c + 1], by[r + 1]);
                candG[idx] = g;
                const float wi = ExactColor4x4::kCellW[idx];
                sumWG += wi * g;
                sumWG2 += wi * g * g;
            }
        }
        const float candMean = sumWG * (1.0f / ExactColor4x4::kSumW);
        const float candSq = std::max(0.0f, sumWG2 - ExactColor4x4::kSumW * candMean * candMean);
        if (candSq < ExactColor4x4::kSumW * 4.0f) return -2.0f;
        const float invDen = 1.0f / std::sqrt(std::max(candSq, ExactColor4x4::kSumW * 36.0f));

        auto dotSlot = [&](const Box4x4Templ& bt) -> float {
            float dot = 0.0f;
            for (int i = 0; i < 16; ++i) dot += bt.unit[static_cast<size_t>(i)] * candG[i];
            return dot * invDen;
        };

        float best = dotSlot(protos_[0].box4x4);
        if (liveSlot_.valid && liveSlot_.box4x4.valid) {
            best = std::max(best, dotSlot(liveSlot_.box4x4));
        }
        if (t0Flip_.valid && t0Flip_.box4x4.valid) {
            best = std::max(best, 0.96f * dotSlot(t0Flip_.box4x4));
        }
        for (size_t i = 1; i < protos_.size(); ++i) {
            if (protos_[i].valid && protos_[i].box4x4.valid) {
                best = std::max(best, dotSlot(protos_[i].box4x4));
            }
        }
        return std::clamp(best, -1.0f, 1.0f);
    }

    // Stage-1 O(1) 1x3 上中下三段彩色初筛（仅在有彩色帧与彩色模板时调用）
    float evalStage1Color1x3(const HeliosIntegral& integral, int x, int y, int bw, int bh) const {
        if (!integral.hasColor || !protos_[0].col1x3.valid) return 0.0f;
        const Color1x3Templ cand = Color1x3Templ::extract(
            integral, static_cast<float>(x) + static_cast<float>(bw) * 0.5f,
            static_cast<float>(y) + static_cast<float>(bh) * 0.5f,
            static_cast<float>(bw), static_cast<float>(bh));
        if (!cand.valid) return 0.0f;
        float best = Color1x3Templ::match(protos_[0].col1x3, cand);
        for (size_t i = 1; i < protos_.size(); ++i) {
            if (protos_[i].valid && protos_[i].col1x3.valid) {
                best = std::max(best, Color1x3Templ::match(protos_[i].col1x3, cand));
            }
        }
        return best;
    }

    EvalResult eval(const HeliosIntegral& integral, float cx, float cy, float w, float h, int curFrame = 0) {
        EvalResult res;
        if (!protos_[0].valid || !integral.valid()) return res;

        const PatchTempl candPatch = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!candPatch.valid) return res;

        const PatchMatchDetail d0 = PatchTempl::matchDetail(protos_[0].patch, candPatch, fgW_);
        res.s0 = d0.score;
        PatchMatchDetail bestD = d0;
        size_t bestIdx = 0;

        if (liveSlot_.valid) {
            const PatchMatchDetail dl = PatchTempl::matchDetail(liveSlot_.patch, candPatch, fgW_);
            if (dl.score > bestD.score) {
                bestD = dl;
            }
        }

        if (t0Flip_.valid) {
            const PatchMatchDetail df = PatchTempl::matchDetail(t0Flip_.patch, candPatch, fgW_);
            res.sFlip = df.score;
            if (0.97f * df.score > bestD.score) {
                bestD = df;
                bestD.score = 0.97f * df.score;
            }
        }

        for (size_t i = 1; i < protos_.size(); ++i) {
            if (!protos_[i].valid) continue;
            const PatchMatchDetail di = PatchTempl::matchDetail(protos_[i].patch, candPatch, fgW_);
            if (di.score > bestD.score) {
                bestD = di;
                bestIdx = i;
            }
        }
        if (bestIdx > 0) {
            protos_[bestIdx].lastUsedFrame = curFrame;
        }
        res.bestProtoIdx = static_cast<int>(bestIdx);
        res.structS = bestD.score;
        res.patchZncc = bestD.zncc;
        res.patchGrad = bestD.grad;
        res.patchHog = bestD.chog;
        res.phi2d = bestD.phi2d;
        res.partScore = bestD.partScore;

        if (integral.hasColor && protos_[0].color.valid) {
            const ExactColor4x4 candColor = ExactColor4x4::extract(integral, cx, cy, w, h);
            if (candColor.valid) {
                res.useColor = true;
                res.z0 = ExactColor4x4::match(protos_[0].color, candColor);
                float bestC = res.z0;
                if (t0Flip_.valid && t0Flip_.color.valid) {
                    bestC = std::max(bestC, ExactColor4x4::match(t0Flip_.color, candColor));
                }
                for (size_t i = 1; i < protos_.size(); ++i) {
                    if (!protos_[i].valid || !protos_[i].color.valid) continue;
                    bestC = std::max(bestC, ExactColor4x4::match(protos_[i].color, candColor));
                }
                res.cScore = bestC;
                const float chromaConf = templateChromaConf();
                const float wc = 0.14f + 0.24f * chromaConf;
                float tot = weightedHarmonic(res.structS, bestC, wc);
                if (chromaConf < 0.50f) {
                    const float maxBoost = 0.02f + 0.06f * (chromaConf * 2.0f);
                    tot = std::min(tot, res.structS + maxBoost);
                }
                res.total = tot;
                return res;
            }
        }

        res.useColor = false;
        res.z0 = 1.0f;
        res.cScore = 0.0f;
        res.total = res.structS;
        return res;
    }

    // 动态槽 P1..P3 写入门限与 LRU 替换（同步更新 Box4x4 与 Color1x3 供 Stage-1 重捕使用）
    bool maybeAddPrototype(const HeliosIntegral& integral, float cx, float cy, float w, float h,
                           const EvalResult& ev, bool apceHealthy, float maxResp, int frameIdx,
                           bool strictVehicle = false) {
        if (!protos_[0].valid || !integral.valid()) return false;
        const float minResp = ev.useColor ? 0.24f : 0.22f;
        if (!apceHealthy || maxResp < minResp) return false;
        if (frameIdx - lastProtoWriteFrame_ < 8) return false;
        if (frameIdx - lastReacquireFrame_ < (strictVehicle ? 10 : 6)) return false;
        const float t0Struct = std::max(ev.s0, 0.97f * ev.sFlip);
        if (ev.phi2d < (strictVehicle ? 0.22f : 0.20f)) return false;
        if (ev.useColor) {
            const bool normalPass = strictVehicle
                ? (ev.z0 >= 0.56f && t0Struct >= 0.36f && ev.structS >= 0.38f && ev.structS <= 0.78f)
                : (ev.z0 >= 0.52f && t0Struct >= 0.28f && ev.structS >= 0.30f && ev.structS <= 0.78f);
            const bool turnPass = strictVehicle
                ? (maxResp >= 0.28f && partColor_.armed() && templateChromaConf() >= 0.35f &&
                   ev.z0 >= 0.52f && ev.cScore >= 0.58f && t0Struct >= 0.22f &&
                   ev.structS >= 0.24f && ev.structS <= 0.78f)
                : (maxResp >= 0.26f && templateChromaConf() >= 0.30f &&
                   ev.z0 >= 0.52f && ev.cScore >= 0.56f && t0Struct >= 0.22f &&
                   ev.structS >= 0.24f && ev.structS <= 0.78f);
            // 模板与视频存在衣物色差 (z0 < 0.45) 但与不可变 T0 结构极度吻合时，允许写入动态原型以学习视频真实颜色
            const bool colorShiftLearn = (ev.z0 < 0.45f && t0Struct >= 0.58f &&
                                          ev.structS >= 0.64f && ev.structS <= 0.85f &&
                                          ev.patchGrad >= 0.48f && ev.patchHog >= 0.52f &&
                                          ev.partScore >= 0.62f);
            if (!normalPass && !turnPass && !colorShiftLearn) return false;
        } else {
            if (t0Struct < 0.26f || ev.structS < 0.30f || ev.structS > 0.78f) return false;
        }

        PatchTempl pt = PatchTempl::extract(integral, cx, cy, w, h, fgW_);
        if (!pt.valid) return false;

        size_t targetSlot = 1;
        bool foundEmpty = false;
        for (size_t i = 1; i < protos_.size(); ++i) {
            if (!protos_[i].valid) {
                targetSlot = i;
                foundEmpty = true;
                break;
            }
        }
        if (!foundEmpty) {
            int oldestFrame = protos_[1].lastUsedFrame;
            targetSlot = 1;
            for (size_t i = 2; i < protos_.size(); ++i) {
                if (protos_[i].lastUsedFrame < oldestFrame) {
                    oldestFrame = protos_[i].lastUsedFrame;
                    targetSlot = i;
                }
            }
        }

        protos_[targetSlot].patch = pt;
        protos_[targetSlot].box4x4 = Box4x4Templ::extract(integral, cx, cy, w, h);
        if (integral.hasColor) {
            protos_[targetSlot].color = ExactColor4x4::extract(integral, cx, cy, w, h);
            protos_[targetSlot].col1x3 = Color1x3Templ::extract(integral, cx, cy, w, h);
        } else {
            protos_[targetSlot].color = ExactColor4x4{};
            protos_[targetSlot].col1x3 = Color1x3Templ{};
        }
        protos_[targetSlot].valid = true;
        protos_[targetSlot].lastUsedFrame = frameIdx;
        lastProtoWriteFrame_ = frameIdx;
        return true;
    }

private:
    struct ProtoSlot {
        PatchTempl patch;
        Box4x4Templ box4x4;
        ExactColor4x4 color;
        Color1x3Templ col1x3;
        bool valid = false;
        int lastUsedFrame = 0;
    };

    std::array<ProtoSlot, 4> protos_{};
    ProtoSlot t0Flip_{};
    ProtoSlot liveSlot_{};
    EllipticWeights16x24 fgW_{};
    PartColorModel partColor_{};
    PatchTempl sideSnap_{};
    int lastSideSnapFrame_ = -1000;
    int lastProtoWriteFrame_ = -1000;
    int lastReacquireFrame_ = -1000;
};

} // namespace detail
} // namespace tt
