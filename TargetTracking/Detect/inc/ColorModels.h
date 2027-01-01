#pragma once

#include "HeliosIntegral.h"
#include "Types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace tt {
namespace detail {

// ==================== Helios-V12 色彩特征模型（4x4 Cauchy 色彩 + 1x3 初筛色彩 + 在线分块颜色特训） ====================

// 逐格下降 Cauchy M 估计 4x4 灰世界色度与相对亮度模板（含上下半身切分抗半遮挡）
struct ExactColor4x4 {
    static constexpr int kSide = 4;
    static constexpr int kCells = 16;
    static constexpr float kCellW[kCells] = {
        0.25f, 0.65f, 0.65f, 0.25f,
        0.65f, 1.00f, 1.00f, 0.65f,
        0.65f, 1.00f, 1.00f, 0.65f,
        0.25f, 0.65f, 0.65f, 0.25f
    };
    static constexpr float kSumW = 10.20f;
    static constexpr float kHalfSumW = 5.10f;

    std::array<float, kCells> c1{};
    std::array<float, kCells> c2{};
    std::array<float, kCells> dc1{};
    std::array<float, kCells> dc2{};
    std::array<float, kCells> normL{};
    std::array<float, kCells> relL{};
    float chromaEnergy = 0.0f;
    bool valid = false;

    static ExactColor4x4 extract(const HeliosIntegral& integral, float cx, float cy, float w, float h) {
        ExactColor4x4 ec;
        if (!integral.valid() || !integral.hasColor ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 0.0f || h <= 0.0f) return ec;

        const float xStart = cx - 0.5f * w;
        const float yStart = cy - 0.5f * h;
        int bx[kSide + 1];
        int by[kSide + 1];
        for (int i = 0; i <= kSide; ++i) {
            bx[i] = static_cast<int>(std::lround(xStart + (static_cast<float>(i) * w) * 0.25f));
            by[i] = static_cast<int>(std::lround(yStart + (static_cast<float>(i) * h) * 0.25f));
        }

        const float lScale = 128.0f / std::max(integral.frameL, 24.0f);
        const float bgC1 = integral.hasAmbientContext ? (0.85f * integral.frameC1) : 0.0f;
        const float bgC2 = integral.hasAmbientContext ? (0.85f * integral.frameC2) : 0.0f;

        std::array<float, kCells> rawL{};
        float meanC1 = 0.0f;
        float meanC2 = 0.0f;
        float boxMeanL = 0.0f;
        for (int r = 0; r < kSide; ++r) {
            for (int c = 0; c < kSide; ++c) {
                const size_t idx = static_cast<size_t>(r * kSide + c);
                float mL = 0.0f, mO1 = 0.0f, mO2 = 0.0f;
                integral.rectMeanLO1O2(bx[c], by[r], bx[c + 1], by[r + 1], mL, mO1, mO2);
                const float denom = std::max(mL, 12.0f) + 8.0f;
                ec.c1[idx] = (mO1 / denom) - bgC1;
                ec.c2[idx] = (mO2 / denom) - bgC2;
                rawL[idx] = mL;
                ec.normL[idx] = mL * lScale;

                const float wi = kCellW[idx];
                meanC1 += wi * ec.c1[idx];
                meanC2 += wi * ec.c2[idx];
                boxMeanL += wi * mL;
            }
        }
        meanC1 /= kSumW;
        meanC2 /= kSumW;
        boxMeanL /= kSumW;
        const float selfLScale = 128.0f / std::max(boxMeanL, 24.0f);

        for (size_t i = 0; i < kCells; ++i) {
            ec.dc1[i] = ec.c1[i] - meanC1;
            ec.dc2[i] = ec.c2[i] - meanC2;
            ec.relL[i] = (rawL[i] - boxMeanL) * selfLScale;
        }
        float cSqAcc = 0.0f;
        for (size_t i = 0; i < kCells; ++i) {
            cSqAcc += kCellW[i] * (ec.c1[i] * ec.c1[i] + ec.c2[i] * ec.c2[i]);
        }
        ec.chromaEnergy = std::sqrt(cSqAcc / kSumW);
        ec.valid = true;
        return ec;
    }

    static ExactColor4x4 makeFlipped(const ExactColor4x4& src) {
        ExactColor4x4 dst;
        if (!src.valid) return dst;
        for (int r = 0; r < kSide; ++r) {
            for (int c = 0; c < kSide; ++c) {
                const size_t di = static_cast<size_t>(r * kSide + c);
                const size_t si = static_cast<size_t>(r * kSide + (kSide - 1 - c));
                dst.c1[di] = src.c1[si];
                dst.c2[di] = src.c2[si];
                dst.dc1[di] = src.dc1[si];
                dst.dc2[di] = src.dc2[si];
                dst.normL[di] = src.normL[si];
                dst.relL[di] = src.relL[si];
            }
        }
        dst.chromaEnergy = src.chromaEnergy;
        dst.valid = true;
        return dst;
    }

    static float match(const ExactColor4x4& a, const ExactColor4x4& b) {
        if (!a.valid || !b.valid) return 0.0f;
        constexpr float kInvSigC2 = 1.0f / (0.22f * 0.22f);
        constexpr float kInvSigDc2 = 1.0f / (0.19f * 0.19f);
        constexpr float kInvSigRL2 = 1.0f / (34.0f * 34.0f);
        constexpr float kInvSigBL2 = 1.0f / (48.0f * 48.0f);

        float upperAcc = 0.0f;
        float lowerAcc = 0.0f;
        // 拆分为上下各 8 格无分支循环，便于 MSVC AVX2 8-wide 向量化
        for (size_t i = 0; i < 8u; ++i) {
            const float d1 = a.c1[i] - b.c1[i];
            const float d2 = a.c2[i] - b.c2[i];
            const float sC = 1.0f / (1.0f + (d1 * d1 + d2 * d2) * kInvSigC2);

            const float dd1 = a.dc1[i] - b.dc1[i];
            const float dd2 = a.dc2[i] - b.dc2[i];
            const float sDc = 1.0f / (1.0f + (dd1 * dd1 + dd2 * dd2) * kInvSigDc2);

            const float drl = a.relL[i] - b.relL[i];
            const float sRL = 1.0f / (1.0f + (drl * drl) * kInvSigRL2);

            const float dbl = a.normL[i] - b.normL[i];
            const float sBL = 1.0f / (1.0f + (dbl * dbl) * kInvSigBL2);

            upperAcc += kCellW[i] * (0.55f * sC + 0.45f * sDc) * (0.45f + 0.55f * sRL) * (0.50f + 0.50f * sBL);
        }
        for (size_t i = 8u; i < kCells; ++i) {
            const float d1 = a.c1[i] - b.c1[i];
            const float d2 = a.c2[i] - b.c2[i];
            const float sC = 1.0f / (1.0f + (d1 * d1 + d2 * d2) * kInvSigC2);

            const float dd1 = a.dc1[i] - b.dc1[i];
            const float dd2 = a.dc2[i] - b.dc2[i];
            const float sDc = 1.0f / (1.0f + (dd1 * dd1 + dd2 * dd2) * kInvSigDc2);

            const float drl = a.relL[i] - b.relL[i];
            const float sRL = 1.0f / (1.0f + (drl * drl) * kInvSigRL2);

            const float dbl = a.normL[i] - b.normL[i];
            const float sBL = 1.0f / (1.0f + (dbl * dbl) * kInvSigBL2);

            lowerAcc += kCellW[i] * (0.55f * sC + 0.45f * sDc) * (0.45f + 0.55f * sRL) * (0.50f + 0.50f * sBL);
        }
        const float fullSim = (upperAcc + lowerAcc) / kSumW;
        const float halfBest = std::max(upperAcc, lowerAcc) / kHalfSumW;
        return std::clamp(std::max(fullSim, 0.65f * fullSim + 0.35f * halfBest), 0.0f, 1.0f);
    }
};


// Stage-1 O(1) 1x3 上中下三段 Opponent Chroma 模板（3 次积分图查询）
struct Color1x3Templ {
    static constexpr float kBandW[3] = { 0.30f, 0.40f, 0.30f };
    float c1[3]{};
    float c2[3]{};
    float normL[3]{};
    bool valid = false;

    static Color1x3Templ extract(const HeliosIntegral& integral, float cx, float cy, float w, float h) {
        Color1x3Templ ct;
        if (!integral.valid() || !integral.hasColor ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 0.0f || h <= 0.0f) return ct;
        const int x0 = static_cast<int>(std::lround(cx - 0.38f * w));
        const int x1 = static_cast<int>(std::lround(cx + 0.38f * w));
        const float yStart = cy - 0.5f * h;
        const int by[4] = {
            static_cast<int>(std::lround(yStart)),
            static_cast<int>(std::lround(yStart + h * (1.0f / 3.0f))),
            static_cast<int>(std::lround(yStart + h * (2.0f / 3.0f))),
            static_cast<int>(std::lround(yStart + h))
        };
        const float lScale = 128.0f / std::max(integral.frameL, 24.0f);
        const float bgC1 = integral.hasAmbientContext ? (0.85f * integral.frameC1) : 0.0f;
        const float bgC2 = integral.hasAmbientContext ? (0.85f * integral.frameC2) : 0.0f;
        for (int b = 0; b < 3; ++b) {
            float mL = 0.0f, mO1 = 0.0f, mO2 = 0.0f;
            integral.rectMeanLO1O2(x0, by[b], x1, by[b + 1], mL, mO1, mO2);
            const float denom = std::max(mL, 12.0f) + 8.0f;
            ct.c1[b] = (mO1 / denom) - bgC1;
            ct.c2[b] = (mO2 / denom) - bgC2;
            ct.normL[b] = mL * lScale;
        }
        ct.valid = true;
        return ct;
    }

    static float match(const Color1x3Templ& a, const Color1x3Templ& b) {
        if (!a.valid || !b.valid) return 0.0f;
        constexpr float kInvSigC2 = 1.0f / (0.24f * 0.24f);
        constexpr float kInvSigL2 = 1.0f / (52.0f * 52.0f);
        float sim = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const float d1 = a.c1[k] - b.c1[k];
            const float d2 = a.c2[k] - b.c2[k];
            const float sC = 1.0f / (1.0f + (d1 * d1 + d2 * d2) * kInvSigC2);
            const float dL = a.normL[k] - b.normL[k];
            const float sL = 1.0f / (1.0f + (dL * dL) * kInvSigL2);
            sim += kBandW[k] * sC * (0.55f + 0.45f * sL);
        }
        return std::clamp(sim, 0.0f, 1.0f);
    }
};


// 锁稳后的在线分块判别式颜色模型（3 段前景慢更新 + 实时外环背景对比度加权，全 O(1) 积分图）
struct PartColorModel {
    float fgC1[3]{};
    float fgC2[3]{};
    float fgL[3]{};
    float partW[3]{ 0.33f, 0.34f, 0.33f };
    float bgContrast = 0.0f;
    int updates = 0;

    void clear() {
        for (int k = 0; k < 3; ++k) {
            fgC1[k] = fgC2[k] = fgL[k] = 0.0f;
            partW[k] = (k == 1) ? 0.34f : 0.33f;
        }
        bgContrast = 0.0f;
        updates = 0;
    }

    bool active() const { return updates >= 3; }
    // 稳态特化武装：至少 20 次高置信更新（对应 >=25 帧稳态锁）且前景-外环反差达标（自动屏蔽黑灰低对比目标）
    bool armed() const { return updates >= 20 && bgContrast >= 0.055f; }
    float learnedContrast() const { return bgContrast; }

    static bool extractParts(const HeliosIntegral& ii, float cx, float cy, float w, float h,
                             float outC1[3], float outC2[3], float outL[3]) {
        if (!ii.valid() || !ii.hasColor ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 2.0f || h <= 2.0f) return false;
        const int x0 = static_cast<int>(std::lround(cx - 0.35f * w));
        const int x1 = static_cast<int>(std::lround(cx + 0.35f * w));
        const float yStart = cy - 0.5f * h;
        const int by[4] = {
            static_cast<int>(std::lround(yStart)),
            static_cast<int>(std::lround(yStart + h * (1.0f / 3.0f))),
            static_cast<int>(std::lround(yStart + h * (2.0f / 3.0f))),
            static_cast<int>(std::lround(yStart + h))
        };
        const float lScale = 128.0f / std::max(ii.frameL, 24.0f);
        const float bgC1 = ii.hasAmbientContext ? (0.85f * ii.frameC1) : 0.0f;
        const float bgC2 = ii.hasAmbientContext ? (0.85f * ii.frameC2) : 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mL = 0.0f, mO1 = 0.0f, mO2 = 0.0f;
            ii.rectMeanLO1O2(x0, by[k], x1, by[k + 1], mL, mO1, mO2);
            const float den = std::max(mL, 12.0f) + 8.0f;
            outC1[k] = (mO1 / den) - bgC1;
            outC2[k] = (mO2 / den) - bgC2;
            outL[k] = mL * lScale;
        }
        return true;
    }

    static bool extractSurroundBg(const HeliosIntegral& ii, float cx, float cy, float w, float h,
                                  float& bgC1Out, float& bgC2Out, float& bgLOut) {
        if (!ii.valid() || !ii.hasColor ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 2.0f || h <= 2.0f) return false;
        const int ix0 = static_cast<int>(std::lround(cx - 0.5f * w));
        const int ix1 = static_cast<int>(std::lround(cx + 0.5f * w));
        const int iy0 = static_cast<int>(std::lround(cy - 0.5f * h));
        const int iy1 = static_cast<int>(std::lround(cy + 0.5f * h));
        const int padX = std::max(4, static_cast<int>(std::lround(0.40f * w)));
        const int padY = std::max(4, static_cast<int>(std::lround(0.30f * h)));
        const int rects[4][4] = {
            { ix0 - padX, iy0, ix0, iy1 },       // Left ring
            { ix1, iy0, ix1 + padX, iy1 },       // Right ring
            { ix0, iy0 - padY, ix1, iy0 },       // Top ring
            { ix0, iy1, ix1, iy1 + padY }        // Bottom ring
        };
        const float lScale = 128.0f / std::max(ii.frameL, 24.0f);
        const float ambC1 = ii.hasAmbientContext ? (0.85f * ii.frameC1) : 0.0f;
        const float ambC2 = ii.hasAmbientContext ? (0.85f * ii.frameC2) : 0.0f;
        float sC1 = 0.0f, sC2 = 0.0f, sL = 0.0f;
        int cnt = 0;
        for (int r = 0; r < 4; ++r) {
            if (rects[r][2] <= rects[r][0] || rects[r][3] <= rects[r][1]) continue;
            float mL = 0.0f, mO1 = 0.0f, mO2 = 0.0f;
            ii.rectMeanLO1O2(rects[r][0], rects[r][1], rects[r][2], rects[r][3], mL, mO1, mO2);
            const float den = std::max(mL, 12.0f) + 8.0f;
            sC1 += (mO1 / den) - ambC1;
            sC2 += (mO2 / den) - ambC2;
            sL += mL * lScale;
            ++cnt;
        }
        if (cnt <= 0) return false;
        const float inv = 1.0f / static_cast<float>(cnt);
        bgC1Out = sC1 * inv;
        bgC2Out = sC2 * inv;
        bgLOut = sL * inv;
        return true;
    }

    // 仅在高置信稳态帧慢速更新前景分块颜色，并结合当前实时外环背景更新各分块区分度权重
    void update(const HeliosIntegral& ii, float cx, float cy, float w, float h) {
        float c1[3], c2[3], l[3];
        if (!extractParts(ii, cx, cy, w, h, c1, c2, l)) return;
        if (updates == 0) {
            for (int k = 0; k < 3; ++k) {
                fgC1[k] = c1[k];
                fgC2[k] = c2[k];
                fgL[k] = l[k];
            }
        } else {
            constexpr float kAlpha = 0.08f;
            for (int k = 0; k < 3; ++k) {
                fgC1[k] = (1.0f - kAlpha) * fgC1[k] + kAlpha * c1[k];
                fgC2[k] = (1.0f - kAlpha) * fgC2[k] + kAlpha * c2[k];
                fgL[k] = (1.0f - kAlpha) * fgL[k] + kAlpha * l[k];
            }
        }
        ++updates;

        float bgC1 = 0.0f, bgC2 = 0.0f, bgL = 128.0f;
        if (extractSurroundBg(ii, cx, cy, w, h, bgC1, bgC2, bgL)) {
            float dC[3]{};
            float rawW[3]{};
            float sumW = 0.0f;
            for (int k = 0; k < 3; ++k) {
                dC[k] = std::hypot(fgC1[k] - bgC1, fgC2[k] - bgC2);
                const float dL = std::fabs(fgL[k] - bgL) / 128.0f;
                // 某分块与当前外环背景色度/亮度反差越大，权重越高（保底 0.18 防过拟合单块）
                rawW[k] = 0.18f + 1.8f * dC[k] + 0.55f * dL;
                sumW += rawW[k];
            }
            if (sumW > 1e-4f) {
                float curContrast = 0.0f;
                for (int k = 0; k < 3; ++k) {
                    partW[k] = rawW[k] / sumW;
                    curContrast += partW[k] * dC[k];
                }
                bgContrast = (updates <= 1) ? curContrast : (0.90f * bgContrast + 0.10f * curContrast);
            }
        }
    }

    // 评估候选框内 3 段颜色与紧邻外环背景的实时反差（封杀大面积纯色墙面/路面/阴影误吸）
    float evalContrast(const HeliosIntegral& ii, float cx, float cy, float w, float h) const {
        if (!active()) return 0.0f;
        float c1[3], c2[3], l[3];
        if (!extractParts(ii, cx, cy, w, h, c1, c2, l)) return 0.0f;
        float bgC1 = 0.0f, bgC2 = 0.0f, bgL = 128.0f;
        if (!extractSurroundBg(ii, cx, cy, w, h, bgC1, bgC2, bgL)) return 0.0f;
        float contrast = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const float dC = std::hypot(c1[k] - bgC1, c2[k] - bgC2);
            contrast += partW[k] * dC;
        }
        return contrast;
    }

    // 评估候选框与已特训分块前景颜色的吻合度（兼容单块遮挡/换色，自动取最优 2/3 分块兜底）
    float eval(const HeliosIntegral& ii, float cx, float cy, float w, float h) const {
        if (!active()) return 0.5f;
        float c1[3], c2[3], l[3];
        if (!extractParts(ii, cx, cy, w, h, c1, c2, l)) return 0.5f;
        constexpr float kInvSigC2 = 1.0f / (0.22f * 0.22f);
        constexpr float kInvSigL2 = 1.0f / (48.0f * 48.0f);
        float s[3];
        float wAcc = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const float d1 = c1[k] - fgC1[k];
            const float d2 = c2[k] - fgC2[k];
            const float sC = 1.0f / (1.0f + (d1 * d1 + d2 * d2) * kInvSigC2);
            const float dL = l[k] - fgL[k];
            const float sL = 1.0f / (1.0f + (dL * dL) * kInvSigL2);
            s[k] = sC * (0.55f + 0.45f * sL);
            wAcc += partW[k] * s[k];
        }
        if (s[0] < s[1]) std::swap(s[0], s[1]);
        if (s[1] < s[2]) std::swap(s[1], s[2]);
        if (s[0] < s[1]) std::swap(s[0], s[1]);
        const float best2 = 0.55f * s[0] + 0.45f * s[1];
        return std::clamp(std::max(wAcc, 0.70f * wAcc + 0.30f * best2), 0.0f, 1.0f);
    }

    // 严格全 3 段色彩比对（用于全图颜色特化重捕：不跳过最差段，直接拒绝“上衣同色但裤子异色”的路人误锁）
    float evalStrict(const HeliosIntegral& ii, float cx, float cy, float w, float h, float* minBandOut = nullptr) const {
        if (minBandOut) *minBandOut = 0.0f;
        if (!active()) return 0.0f;
        float c1[3], c2[3], l[3];
        if (!extractParts(ii, cx, cy, w, h, c1, c2, l)) return 0.0f;
        constexpr float kInvSigC2 = 1.0f / (0.14f * 0.14f);
        constexpr float kInvSigL2 = 1.0f / (32.0f * 32.0f);
        float wAcc = 0.0f;
        float minS = 1.0f;
        for (int k = 0; k < 3; ++k) {
            const float d1 = c1[k] - fgC1[k];
            const float d2 = c2[k] - fgC2[k];
            const float sC = 1.0f / (1.0f + (d1 * d1 + d2 * d2) * kInvSigC2);
            const float dL = l[k] - fgL[k];
            const float sL = 1.0f / (1.0f + (dL * dL) * kInvSigL2);
            const float sk = sC * (0.45f + 0.55f * sL);
            wAcc += partW[k] * sk;
            if (sk < minS) minS = sk;
        }
        if (minBandOut) *minBandOut = minS;
        return std::clamp(wAcc, 0.0f, 1.0f);
    }
};

} // namespace detail
} // namespace tt
