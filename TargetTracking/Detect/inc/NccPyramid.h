#pragma once

#include "Types.h"
#include "ImageOps.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tt {
namespace detail {

// 两张同尺寸灰度图的零均值归一化互相关（用于 updateTemplate 中心锚点校验）
inline double znccPatch(const tt::Image& a, const tt::Image& b, bool* validFlag = nullptr) {
    if (a.width <= 0 || a.height <= 0 || a.width != b.width || a.height != b.height) {
        if (validFlag) *validFlag = false;
        return 0.0;
    }
    const size_t total = static_cast<size_t>(a.width) * static_cast<size_t>(a.height);
    if (a.data.size() < total || b.data.size() < total) {
        if (validFlag) *validFlag = false;
        return 0.0;
    }
    int64_t sumA = 0, sumB = 0, sqA = 0, sqB = 0, dot = 0;
    for (size_t i = 0; i < total; ++i) {
        const int64_t va = a.data[i];
        const int64_t vb = b.data[i];
        sumA += va;
        sumB += vb;
        sqA += va * va;
        sqB += vb * vb;
        dot += va * vb;
    }
    const double invN = 1.0 / static_cast<double>(total);
    const double devA = static_cast<double>(sqA) - static_cast<double>(sumA) * static_cast<double>(sumA) * invN;
    const double devB = static_cast<double>(sqB) - static_cast<double>(sumB) * static_cast<double>(sumB) * invN;
    if (devA <= 1e-6 || devB <= 1e-6) {
        if (validFlag) *validFlag = false;
        return 0.0;
    }
    if (validFlag) *validFlag = true;
    const double num = static_cast<double>(dot) - static_cast<double>(sumA) * static_cast<double>(sumB) * invN;
    return std::clamp(num / std::sqrt(devA * devB), -1.0, 1.0);
}

// 纵向/横向梯度比（用于 --diag 诊断输出）
inline float computeGyRatio(const tt::Image& img) {
    if (img.width < 3 || img.height < 3 ||
        img.data.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height)) {
        return 0.0f;
    }
    int64_t sumGx = 0;
    int64_t sumGy = 0;
    for (int y = 1; y < img.height - 1; ++y) {
        for (int x = 1; x < img.width - 1; ++x) {
            sumGx += std::abs(static_cast<int>(img.at(x + 1, y)) - static_cast<int>(img.at(x - 1, y)));
            sumGy += std::abs(static_cast<int>(img.at(x, y + 1)) - static_cast<int>(img.at(x, y - 1)));
        }
    }
    const double cnt = static_cast<double>(img.width - 2) * static_cast<double>(img.height - 2);
    const float meanGx = static_cast<float>(static_cast<double>(sumGx) / cnt);
    const float meanGy = static_cast<float>(static_cast<double>(sumGy) / cnt);
    return meanGy / (meanGx + 1e-3f);
}

// 全图非重叠主次峰 Margin 门控（防止中等分数双峰歧义误锁）
inline void applyMarginGate(std::vector<tt::BBox>& ranked) {
    if (ranked.size() < 2u || ranked[0].score >= 0.70 || ranked[0].score <= 0.55) return;
    for (size_t i = 1; i < ranked.size(); ++i) {
        if (tt::detect::computeIoU(ranked[0].rect, ranked[i].rect) < 0.20) {
            const double margin = ranked[0].score - ranked[i].score;
            if (margin < 0.08) {
                const double scale = 0.55 / ranked[0].score;
                for (auto& b : ranked) {
                    b.score = std::clamp(b.score * scale, -1.0, 0.55);
                }
            }
            return;
        }
    }
}

// 中心 60% 核心区灰度+梯度锚点相关性（用于 updateTemplate 防背景污染）
inline double computeCenterAnchorCorr(const tt::Image& a, const tt::Image& b) {
    const int dx = static_cast<int>(std::lround(a.width * 0.20));
    const int dy = static_cast<int>(std::lround(a.height * 0.20));
    const int cw = a.width - 2 * dx;
    const int ch = a.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);

    tt::Image coreA = useCore ? tt::detect::cropImage(a, { dx, dy, cw, ch }) : a;
    tt::Image coreB = useCore ? tt::detect::cropImage(b, { dx, dy, cw, ch }) : b;

    const double acGray = znccPatch(coreA, coreB, nullptr);
    bool gradValid = false;
    const double acGrad = znccPatch(tt::detect::computeGradMag(coreA),
                                    tt::detect::computeGradMag(coreB), &gradValid);
    return gradValid ? std::max(acGray, acGrad) : acGray;
}

} // namespace detail
} // namespace tt
