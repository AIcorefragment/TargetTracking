#pragma once

#include "NccDetector.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tt {
namespace detail {

inline double znccPatch(const tt::Image& a, const tt::Image& b, bool* valid);

// 计算图像内部垂直/水平梯度均值比 mean(|Gy|) / (mean(|Gx|) + 1e-3)，零颜色特征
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

// 全图主次峰显著性 margin 门控：若 top1 < 0.72 且与首个非重叠次峰（IoU < 0.20）差值 < 0.05，则封顶 0.55
inline void applyMarginGate(std::vector<tt::BBox>& ranked) {
    if (ranked.size() < 2u || ranked[0].score >= 0.72 || ranked[0].score <= 0.55) return;
    for (size_t i = 1; i < ranked.size(); ++i) {
        if (tt::detect::computeIoU(ranked[0].rect, ranked[i].rect) < 0.20) {
            const double margin = ranked[0].score - ranked[i].score;
            if (margin < 0.05) {
                const double scale = 0.55 / ranked[0].score;
                for (auto& b : ranked) {
                    b.score = std::clamp(b.score * scale, -1.0, 0.55);
                }
            }
            return;
        }
    }
}

// 计算候选 HOG 与多视角原型库（含工作模板 HOG）的最高去均值余弦相似度
inline double bestPrototypeHogSim(const std::vector<float>& hog,
                                  const std::vector<Prototype>& prototypes,
                                  const std::vector<float>& rawHog) {
    if (hog.empty()) return 0.0;
    double best = -1.0;
    bool hasRef = false;
    for (const auto& p : prototypes) {
        if (p.hog.empty()) continue;
        best = std::max(best, tt::detect::centeredCosineSimilarity(hog, p.hog));
        hasRef = true;
    }
    if (!rawHog.empty()) {
        best = std::max(best, tt::detect::centeredCosineSimilarity(hog, rawHog));
        hasRef = true;
    }
    return hasRef ? best : 0.0;
}

// 仅在中央 60% 核心前景区计算灰度/梯度双特征锚点相关系数，降低边缘背景变化干扰
inline double computeCenterAnchorCorr(const tt::Image& a, const tt::Image& b) {
    const int dx = static_cast<int>(std::lround(a.width * 0.20));
    const int dy = static_cast<int>(std::lround(a.height * 0.20));
    const int cw = a.width - 2 * dx;
    const int ch = a.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);

    tt::Image coreA = useCore ? tt::detect::cropImage(a, { dx, dy, cw, ch }) : a;
    tt::Image coreB = useCore ? tt::detect::cropImage(b, { dx, dy, cw, ch }) : b;

    double acGray = znccPatch(coreA, coreB, nullptr);
    bool gradValid = false;
    double acGrad = znccPatch(tt::detect::computeGradMag(coreA),
                              tt::detect::computeGradMag(coreB), &gradValid);
    return gradValid ? std::max(acGray, acGrad) : acGray;
}

// 仅锚定 0 号不可变原始模板做局部验身：整框去均值 HOG + 中央 70% 核心前景灰度/梯度相关
inline void verifyDcfAgainstInit(const tt::Image& frame,
                                 const tt::Rect& box,
                                 const tt::Image& initTempl,
                                 const std::vector<float>& initHog,
                                 int hogW, int hogH,
                                 double& verifyHogInit,
                                 double& verifyNccInit) {
    verifyHogInit = 0.0;
    verifyNccInit = 0.0;
    if (initTempl.width <= 0 || initTempl.height <= 0 || box.w <= 0 || box.h <= 0) return;

    tt::Image tight = tt::detect::cropImage(frame, box);
    if (tight.width <= 0 || tight.height <= 0) return;

    if (!initHog.empty()) {
        std::vector<float> hog = tt::detect::computeHogDescriptor(tight, hogW, hogH);
        if (!hog.empty()) {
            verifyHogInit = tt::detect::centeredCosineSimilarity(hog, initHog);
        }
    }

    tt::Image resized = (tight.width == initTempl.width && tight.height == initTempl.height)
        ? std::move(tight) : tt::resizeBilinear(tight, initTempl.width, initTempl.height);
    if (resized.data.size() < static_cast<size_t>(initTempl.width) * static_cast<size_t>(initTempl.height)) return;

    const int dx = static_cast<int>(std::lround(initTempl.width * 0.15));
    const int dy = static_cast<int>(std::lround(initTempl.height * 0.15));
    const int cw = initTempl.width - 2 * dx;
    const int ch = initTempl.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);
    tt::Image initGrad = tt::detect::computeGradMag(initTempl);
    tt::Image resGrad = tt::detect::computeGradMag(resized);
    tt::Image coreInit = useCore ? tt::detect::cropImage(initTempl, { dx, dy, cw, ch }) : initTempl;
    tt::Image coreInitGrad = useCore ? tt::detect::cropImage(initGrad, { dx, dy, cw, ch }) : initGrad;

    double bestNcc = -1.0;
    const int offsets[3] = { -2, 0, 2 };
    for (int oy : offsets) {
        for (int ox : offsets) {
            if (!useCore && (ox != 0 || oy != 0)) continue;
            int sx = useCore ? std::clamp(dx + ox, 0, initTempl.width - cw) : 0;
            int sy = useCore ? std::clamp(dy + oy, 0, initTempl.height - ch) : 0;
            tt::Image cCur = useCore ? tt::detect::cropImage(resized, { sx, sy, cw, ch }) : resized;
            tt::Image cCurGrad = useCore ? tt::detect::cropImage(resGrad, { sx, sy, cw, ch }) : resGrad;
            double acGray = znccPatch(cCur, coreInit, nullptr);
            bool gradValid = false;
            double acGrad = znccPatch(cCurGrad, coreInitGrad, &gradValid);
            double fused = gradValid ? std::max(acGray, acGrad) : acGray;
            if (fused > bestNcc) bestNcc = fused;
        }
    }
    verifyNccInit = (bestNcc > -0.5) ? bestNcc : 0.0;
}

// 多视角原型库增量维护：过滤边缘框，满足与初始原型相似且与已有原型互补时入库
inline void tryAppendPrototype(const tt::Image& frame,
                               const tt::Rect& box,
                               const tt::Image& initTempl,
                               int hogW, int hogH,
                               const std::vector<float>& rawHog,
                               std::vector<Prototype>& prototypes,
                               size_t& protoNextSlot,
                               size_t& latestProtoSlot) {
    if (box.x < 6 || box.y < 6 ||
        static_cast<int64_t>(box.x) + box.w > static_cast<int64_t>(frame.width) - 6 ||
        static_cast<int64_t>(box.y) + box.h > static_cast<int64_t>(frame.height) - 6) {
        return;
    }
    tt::Image patch = tt::detect::cropImage(frame, box);
    std::vector<float> hog = tt::detect::computeHogDescriptor(patch, hogW, hogH);
    if (hog.empty()) return;

    double simInit = tt::detect::centeredCosineSimilarity(hog, prototypes[0].hog);
    double maxSim = bestPrototypeHogSim(hog, prototypes, rawHog);
    if (simInit >= 0.20 && maxSim < 0.85) {
        tt::Image aligned = (patch.width == initTempl.width && patch.height == initTempl.height)
            ? std::move(patch)
            : tt::resizeBilinear(patch, initTempl.width, initTempl.height);
        if (aligned.data.size() < static_cast<size_t>(initTempl.width) * static_cast<size_t>(initTempl.height)) {
            return;
        }
        Prototype proto{ std::move(aligned), std::move(hog) };
        if (prototypes.size() < 5u) {
            latestProtoSlot = prototypes.size();
            prototypes.push_back(std::move(proto));
        } else {
            latestProtoSlot = protoNextSlot;
            prototypes[protoNextSlot] = std::move(proto);
            protoNextSlot = (protoNextSlot >= 4u) ? 1u : (protoNextSlot + 1u);
        }
    }
}

// LOST 全图重捕期间每 15 帧在 0 号初始模板与最新多视角原型间轮换粗扫模板
inline const tt::Image* selectLostCoarseTemplate(const std::vector<Prototype>& prototypes,
                                                 size_t latestProtoSlot,
                                                 const tt::Image& initTempl,
                                                 int& lostScanCount,
                                                 bool& usingInitCoarse) {
    if (prototypes.size() < 2u || latestProtoSlot == 0u || latestProtoSlot >= prototypes.size()) {
        return nullptr;
    }
    ++lostScanCount;
    if (lostScanCount % 15 != 0) return nullptr;

    usingInitCoarse = !usingInitCoarse;
    const tt::Image& target = usingInitCoarse ? prototypes[0].templ : prototypes[latestProtoSlot].templ;
    if (target.width == initTempl.width && target.height == initTempl.height &&
        target.data.size() >= static_cast<size_t>(target.width) * static_cast<size_t>(target.height)) {
        return &target;
    }
    return nullptr;
}

// 仅对底层细尺度少量候选框做去均值 HOG 压制与全图梯度底线门控（纯非抬分）
inline void rerankWithHog(const tt::Image& baseImg,
                          bool isFullScan,
                          const tt::Image& rawTempl,
                          const tt::Image& rawGrad,
                          bool rawGradValid,
                          int hogW, int hogH,
                          double scoreThreshold,
                          const std::vector<Prototype>& prototypes,
                          const std::vector<float>& rawHog,
                          std::vector<tt::BBox>& candidates,
                          std::vector<tt::BBox>* diagAllRanked = nullptr) {
    if (candidates.empty() || (rawHog.empty() && prototypes.empty())) return;

    std::sort(candidates.begin(), candidates.end(),
        [](const tt::BBox& a, const tt::BBox& b) { return a.score > b.score; });
    if (candidates.size() > 12u) {
        candidates.resize(12u);
    }

    struct RankedBox { tt::BBox box; double rankKey; };
    std::vector<RankedBox> kept;
    std::vector<RankedBox> diagAll;
    kept.reserve(candidates.size());
    if (diagAllRanked) diagAll.reserve(candidates.size());

    for (auto b : candidates) {
        double sHog = 0.0;
        double score = b.score;
        tt::Image patch = tt::detect::cropImage(baseImg, b.rect);
        std::vector<float> candHog = tt::detect::computeHogDescriptor(patch, hogW, hogH);
        if (!candHog.empty()) {
            sHog = bestPrototypeHogSim(candHog, prototypes, rawHog);
            if (sHog < 0.20) {
                double factor = (sHog <= 0.0) ? 0.45 : std::clamp(0.45 + 0.55 * (sHog / 0.20), 0.45, 1.0);
                score *= factor;
            }
            if (std::min(b.rect.w, b.rect.h) < 20 && sHog < 0.30) {
                score *= 0.88;
            }
        }
        if (isFullScan && patch.width > 0 && patch.height > 0 && rawGradValid) {
            // 梯度底线门控：gradNcc < 0.15 时折减至 [0.65, 1.00]
            tt::Image resized = (patch.width == rawTempl.width && patch.height == rawTempl.height)
                ? patch : tt::resizeBilinear(patch, rawTempl.width, rawTempl.height);
            double gradNcc = znccPatch(tt::detect::computeGradMag(resized), rawGrad, nullptr);
            if (gradNcc < 0.15) {
                score *= std::clamp(0.65 + 0.35 * (gradNcc / 0.15), 0.65, 1.0);
            }
        }
        b.score = std::clamp(score, -1.0, 1.0);
        RankedBox rb{ b, b.score + 0.01 * sHog };
        if (diagAllRanked) diagAll.push_back(rb);
        if (b.score >= scoreThreshold) {
            kept.push_back(rb);
        }
    }

    std::sort(kept.begin(), kept.end(),
        [](const RankedBox& a, const RankedBox& b) { return a.rankKey > b.rankKey; });
    candidates.clear();
    for (const auto& item : kept) candidates.push_back(item.box);

    if (diagAllRanked) {
        std::sort(diagAll.begin(), diagAll.end(),
            [](const RankedBox& a, const RankedBox& b) { return a.rankKey > b.rankKey; });
        diagAllRanked->clear();
        for (const auto& item : diagAll) diagAllRanked->push_back(item.box);
    }
}

} // namespace detail
} // namespace tt
