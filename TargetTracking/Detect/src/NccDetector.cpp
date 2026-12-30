#include "NccDetector.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

void NccDetector::setScoreThreshold(double threshold) {
    cfg_.scoreThreshold = std::clamp(threshold, -1.0, 1.0);
}

void NccDetector::setDiagEnabled(bool enabled) {
    diagEnabled_ = enabled;
    if (!enabled) {
        lastFullScanDiag_.clear();
    }
}

const std::vector<NccDetector::DiagCand>& NccDetector::lastFullScanDiag() const {
    return lastFullScanDiag_;
}

float NccDetector::initGyRatio() const {
    return initGyRatio_;
}

// 计算图像内部垂直/水平梯度均值比 mean(|Gy|) / (mean(|Gx|) + 1e-3)，零颜色特征
float NccDetector::computeGyRatio(const tt::Image& img) {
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
void NccDetector::applyMarginGate(std::vector<tt::BBox>& ranked) {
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

NccDetector::PreparedTemplate NccDetector::prepareTemplate(const tt::Image& img, double scale) {
    if (img.width <= 0 || img.height <= 0 ||
        img.data.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) ||
        scale <= 0.0) {
        return {};
    }

    PreparedTemplate pt;
    pt.width = img.width;
    pt.height = img.height;
    pt.templ = img;
    pt.scale = scale;

    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            int64_t v = img.at(x, y);
            pt.sum += v;
            pt.sqSum += v * v;
        }
    }

    double n = static_cast<double>(img.width) * static_cast<double>(img.height);
    double sumD = static_cast<double>(pt.sum);
    double devSq = static_cast<double>(pt.sqSum) - (sumD * sumD) / n;
    pt.devSq = (devSq > 1e-9) ? devSq : 0.0;
    return pt;
}

void NccDetector::setTemplate(const tt::Image& templ) {
    initTempl_ = {};
    rawTempl_ = {};
    rawGrad_ = {};
    rawGradValid_ = false;
    lastGoodTempl_ = {};
    initHog_.clear();
    rawHog_.clear();
    prototypes_.clear();
    protoNextSlot_ = 1;
    latestProtoSlot_ = 0;
    lostScanCount_ = 0;
    usingInitCoarse_ = true;
    dupSkipCount_ = 0;
    initGyRatio_ = 0.0f;
    lastFullScanDiag_.clear();
    coarseScales_.clear();
    pyramidLevels_ = 1;
    clearColorFrame();
    resetDcf();

    if (templ.width <= 0 || templ.height <= 0 ||
        templ.data.size() < static_cast<size_t>(templ.width) * static_cast<size_t>(templ.height)) {
        return;
    }

    initTempl_ = templ;
    rawTempl_ = templ;
    initGyRatio_ = computeGyRatio(initTempl_);
    hogW_ = (templ.height >= templ.width) ? 32 : 64;
    hogH_ = (templ.height >= templ.width) ? 64 : 32;
    initHog_ = tt::detect::computeHogDescriptor(initTempl_, hogW_, hogH_);
    if (!initHog_.empty()) {
        // 0 号原型永久锁定初始目标，防后续多视角入库发生漂移污染
        prototypes_.push_back(Prototype{ initTempl_, initHog_ });
    }
    rebuildScalesFromRaw();
}

// 重置 DCF 状态、冻结计数、验身失败计数与 64 点重复帧指纹缓存
void NccDetector::resetDcf() {
    dcf_.reset();
    dcfActive_ = false;
    dcfStep_ = 0;
    freezeStreak_ = 0;
    verifyFailStreak_ = 0;
    lastVerifyHog_ = 1.0;
    lastVerifyNcc_ = 1.0;
    lastDcfBox_ = {};
    lastDcfScore_ = 0.0;
    lastDcfUpdated_ = false;
    hasPrevSig_ = false;
    lastFrameDup_ = false;
}

// 64 点轻量帧指纹：跟踪态取当前跟踪框 ROI 内 32 点 + 全图 32 点，LOST 态取全图 64 点
std::array<unsigned char, 64> NccDetector::sampleFrameSig64(const tt::Image& frame, const tt::Rect& roi) {
    std::array<unsigned char, 64> sig{};
    const tt::Rect box = tt::detect::clampRect(roi, frame.width, frame.height);
    if (box.w > 0 && box.h > 0) {
        const int rw = (box.w >= box.h) ? 8 : 4;
        const int rh = 32 / rw;
        size_t idx = 0;
        for (int j = 0; j < rh; ++j) {
            int y = std::clamp(box.y + (j * box.h) / rh + box.h / (2 * rh), 0, frame.height - 1);
            for (int i = 0; i < rw; ++i) {
                int x = std::clamp(box.x + (i * box.w) / rw + box.w / (2 * rw), 0, frame.width - 1);
                sig[idx++] = frame.at(x, y);
            }
        }
        for (int j = 0; j < 4; ++j) {
            int y = std::clamp((j * frame.height) / 4 + frame.height / 8, 0, frame.height - 1);
            for (int i = 0; i < 8; ++i) {
                int x = std::clamp((i * frame.width) / 8 + frame.width / 16, 0, frame.width - 1);
                sig[idx++] = frame.at(x, y);
            }
        }
        return sig;
    }

    for (int j = 0; j < 8; ++j) {
        int y = std::clamp((j * frame.height) / 8 + frame.height / 16, 0, frame.height - 1);
        for (int i = 0; i < 8; ++i) {
            int x = std::clamp((i * frame.width) / 8 + frame.width / 16, 0, frame.width - 1);
            sig[static_cast<size_t>(j * 8 + i)] = frame.at(x, y);
        }
    }
    return sig;
}

// 严格重复帧判定（ROI+全局 64 点最大绝对差 <= 1），保住 2K 重复帧提速且杜绝固定机位移动小目标误跳
bool NccDetector::isDuplicateFrame(const tt::Image& frame, const tt::Rect& roi) {
    auto sig = sampleFrameSig64(frame, roi);
    if (hasPrevSig_) {
        int maxDiff = 0;
        for (size_t k = 0; k < 64u; ++k) {
            maxDiff = std::max(maxDiff, std::abs(static_cast<int>(sig[k]) - static_cast<int>(prevSig_[k])));
        }
        if (maxDiff <= 1) {
            return true;
        }
    }
    prevSig_ = sig;
    hasPrevSig_ = true;
    return false;
}

// 计算候选 HOG 与多视角原型库（含工作模板 HOG）的最高去均值余弦相似度
double NccDetector::bestPrototypeHogSim(const std::vector<float>& hog) const {
    if (hog.empty()) return 0.0;
    double best = -1.0;
    bool hasRef = false;
    for (const auto& p : prototypes_) {
        if (p.hog.empty()) continue;
        best = std::max(best, tt::detect::centeredCosineSimilarity(hog, p.hog));
        hasRef = true;
    }
    if (!rawHog_.empty()) {
        best = std::max(best, tt::detect::centeredCosineSimilarity(hog, rawHog_));
        hasRef = true;
    }
    return hasRef ? best : 0.0;
}

// 仅锚定 0 号不可变原始模板做局部验身：整框去均值 HOG + 中央 70% 核心前景灰度/梯度相关
void NccDetector::verifyDcfAgainstInit(const tt::Image& frame, const tt::Rect& box,
                                       double& verifyHogInit, double& verifyNccInit) const {
    verifyHogInit = 0.0;
    verifyNccInit = 0.0;
    if (initTempl_.width <= 0 || initTempl_.height <= 0 || box.w <= 0 || box.h <= 0) return;

    tt::Image tight = tt::detect::cropImage(frame, box);
    if (tight.width <= 0 || tight.height <= 0) return;

    if (!initHog_.empty()) {
        std::vector<float> hog = tt::detect::computeHogDescriptor(tight, hogW_, hogH_);
        if (!hog.empty()) {
            verifyHogInit = tt::detect::centeredCosineSimilarity(hog, initHog_);
        }
    }

    tt::Image resized = (tight.width == initTempl_.width && tight.height == initTempl_.height)
        ? std::move(tight) : tt::resizeBilinear(tight, initTempl_.width, initTempl_.height);
    if (resized.data.size() < static_cast<size_t>(initTempl_.width) * static_cast<size_t>(initTempl_.height)) return;

    const int dx = static_cast<int>(std::lround(initTempl_.width * 0.15));
    const int dy = static_cast<int>(std::lround(initTempl_.height * 0.15));
    const int cw = initTempl_.width - 2 * dx;
    const int ch = initTempl_.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);
    tt::Image initGrad = tt::detect::computeGradMag(initTempl_);
    tt::Image resGrad = tt::detect::computeGradMag(resized);
    tt::Image coreInit = useCore ? tt::detect::cropImage(initTempl_, { dx, dy, cw, ch }) : initTempl_;
    tt::Image coreInitGrad = useCore ? tt::detect::cropImage(initGrad, { dx, dy, cw, ch }) : initGrad;

    double bestNcc = -1.0;
    const int offsets[3] = { -2, 0, 2 };
    for (int oy : offsets) {
        for (int ox : offsets) {
            if (!useCore && (ox != 0 || oy != 0)) continue;
            int sx = useCore ? std::clamp(dx + ox, 0, initTempl_.width - cw) : 0;
            int sy = useCore ? std::clamp(dy + oy, 0, initTempl_.height - ch) : 0;
            tt::Image cCur = useCore ? tt::detect::cropImage(resized, { sx, sy, cw, ch }) : resized;
            tt::Image cCurGrad = useCore ? tt::detect::cropImage(resGrad, { sx, sy, cw, ch }) : resGrad;
            double acGray = znccPatch(cCur, coreInit);
            bool gradValid = false;
            double acGrad = znccPatch(cCurGrad, coreInitGrad, &gradValid);
            double fused = gradValid ? std::max(acGray, acGrad) : acGray;
            if (fused > bestNcc) bestNcc = fused;
        }
    }
    verifyNccInit = (bestNcc > -0.5) ? bestNcc : 0.0;
}

// 由外部跟踪状态同步驱动 DCF 启停与多视角原型库增量维护
void NccDetector::syncTrackState(const tt::Image& frame, const tt::Rect& box, int state) {
    if (state == 0) {
        resetDcf();
        return;
    }
    if (state != 1) return;
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height) ||
        box.w <= 0 || box.h <= 0) {
        return;
    }

    if (!dcfActive_) {
        lostScanCount_ = 0;
        if (dcf_.init(frame, box)) {
            dcfActive_ = true;
            freezeStreak_ = 0;
            verifyFailStreak_ = 0;
            dcfStep_ = 0;
            lastVerifyHog_ = 1.0;
            lastVerifyNcc_ = 1.0;
            lastDcfBox_ = tt::detect::clampRect(box, frame.width, frame.height);
            lastDcfScore_ = 0.85;
            lastDcfUpdated_ = false;
            prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
            hasPrevSig_ = true;
            lastFrameDup_ = false;
        }
        return;
    }

    lostScanCount_ = 0;
    if (!lastDcfUpdated_ || verifyFailStreak_ > 0 || lastFrameDup_ || prototypes_.empty()) return;
    if (box.x < 6 || box.y < 6 ||
        static_cast<int64_t>(box.x) + box.w > static_cast<int64_t>(frame.width) - 6 ||
        static_cast<int64_t>(box.y) + box.h > static_cast<int64_t>(frame.height) - 6) {
        return;
    }
    tt::Image patch = tt::detect::cropImage(frame, box);
    std::vector<float> hog = tt::detect::computeHogDescriptor(patch, hogW_, hogH_);
    if (hog.empty()) return;

    double simInit = tt::detect::centeredCosineSimilarity(hog, prototypes_[0].hog);
    double maxSim = bestPrototypeHogSim(hog);
    if (simInit >= 0.20 && maxSim < 0.85) {
        tt::Image aligned = (patch.width == initTempl_.width && patch.height == initTempl_.height)
            ? std::move(patch)
            : tt::resizeBilinear(patch, initTempl_.width, initTempl_.height);
        if (aligned.data.size() < static_cast<size_t>(initTempl_.width) * static_cast<size_t>(initTempl_.height)) {
            return;
        }
        Prototype proto{ std::move(aligned), std::move(hog) };
        if (prototypes_.size() < 5u) {
            latestProtoSlot_ = prototypes_.size();
            prototypes_.push_back(std::move(proto));
        } else {
            latestProtoSlot_ = protoNextSlot_;
            prototypes_[protoNextSlot_] = std::move(proto);
            protoNextSlot_ = (protoNextSlot_ >= 4u) ? 1u : (protoNextSlot_ + 1u);
        }
    }
}

// LOST 全图重捕期间每 15 帧在 0 号初始模板与最新多视角原型间轮换粗扫模板
void NccDetector::maybeRotateLostCoarseTemplate() {
    if (prototypes_.size() < 2u || latestProtoSlot_ == 0u || latestProtoSlot_ >= prototypes_.size()) {
        return;
    }
    ++lostScanCount_;
    if (lostScanCount_ % 15 != 0) return;

    usingInitCoarse_ = !usingInitCoarse_;
    const tt::Image& target = usingInitCoarse_ ? prototypes_[0].templ : prototypes_[latestProtoSlot_].templ;
    if (target.width == initTempl_.width && target.height == initTempl_.height &&
        target.data.size() >= static_cast<size_t>(target.width) * static_cast<size_t>(target.height)) {
        rawTempl_ = target;
        rebuildScalesFromRaw();
    }
}

// 局部双引擎高速分支：先 dcf_.detect()，再 0 号模板验身，仅验身通过才调用 dcf_.learn()
std::vector<tt::BBox> NccDetector::detectWithDcf(const tt::Image& frame) {
    if (isDuplicateFrame(frame, lastDcfBox_)) {
        lastFrameDup_ = true;
        ++dupSkipCount_;
        if (lastDcfBox_.w > 0 && lastDcfBox_.h > 0) {
            return { tt::BBox{ lastDcfBox_, lastDcfScore_ } };
        }
        return {};
    }
    lastFrameDup_ = false;

    tt::DcfOutput dcfRes = dcf_.detect(frame);
    if (!dcfRes.valid || dcfRes.box.w <= 0 || dcfRes.box.h <= 0) {
        lastDcfUpdated_ = false;
        return {};
    }
    ++dcfStep_;

    tt::Rect clipped = tt::detect::clampRect(dcfRes.box, frame.width, frame.height);
    bool centerOob = (dcfRes.cx < 0.0f || dcfRes.cx >= static_cast<float>(frame.width) ||
                      dcfRes.cy < 0.0f || dcfRes.cy >= static_cast<float>(frame.height));
    bool clippedSmall = (static_cast<double>(clipped.w) < dcfRes.box.w * 0.60 ||
                         static_cast<double>(clipped.h) < dcfRes.box.h * 0.60);
    if (centerOob || clippedSmall || clipped.w <= 0 || clipped.h <= 0) {
        lastDcfUpdated_ = false;
        lastDcfBox_ = clipped;
        lastDcfScore_ = 0.15;
        prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
        hasPrevSig_ = true;
        return (clipped.w > 0 && clipped.h > 0) ? std::vector<tt::BBox>{ tt::BBox{ clipped, 0.15 } } : std::vector<tt::BBox>{};
    }

    // 仅锚定 0 号不可变原始模板每 3 帧或 LMCF 未达标时验身，先验身再决定是否调用 dcf_.learn()
    if (dcfStep_ % 3 == 0 || !dcfRes.updated) {
        verifyDcfAgainstInit(frame, clipped, lastVerifyHog_, lastVerifyNcc_);
        bool verifyFailed = (lastVerifyHog_ < 0.06) || (lastVerifyHog_ < 0.10 && lastVerifyNcc_ < 0.08);
        verifyFailStreak_ = verifyFailed ? (verifyFailStreak_ + 1) : 0;
    }

    const bool allowLearn = dcfRes.updated && (verifyFailStreak_ == 0);
    if (allowLearn) {
        dcf_.learn();
    }

    freezeStreak_ = allowLearn ? 0 : (freezeStreak_ + 1);
    if (verifyFailStreak_ >= 2 || freezeStreak_ >= 4 || (!dcfRes.updated && lastVerifyHog_ < 0.12)) {
        lastDcfUpdated_ = false;
        lastDcfBox_ = clipped;
        lastDcfScore_ = (verifyFailStreak_ >= 2) ? 0.20 : 0.18;
        prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
        hasPrevSig_ = true;
        return { tt::BBox{ clipped, lastDcfScore_ } };
    }

    double qPeak = std::clamp((static_cast<double>(dcfRes.peakVal) - 0.15) / 0.65, 0.0, 1.0);
    double qApce = std::clamp((static_cast<double>(dcfRes.apce) - 6.0) / 34.0, 0.0, 1.0);
    double q = 0.55 * qPeak + 0.45 * qApce;
    double score = 0.42 + 0.13 * q;
    if (verifyFailStreak_ >= 1) {
        score = std::min(0.50, 0.42 + 0.08 * q);
        lastDcfUpdated_ = false;
    } else if (allowLearn) {
        score = 0.70 + 0.25 * q;
        lastDcfUpdated_ = true;
    } else {
        lastDcfUpdated_ = false;
    }

    lastDcfBox_ = clipped;
    lastDcfScore_ = score;
    prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
    hasPrevSig_ = true;
    return { tt::BBox{ clipped, score } };
}

// 回滚当前工作模板至初始注册模板，清空非初始原型槽并重置轮换状态
void NccDetector::resetToInitTemplate() {
    if (initTempl_.width <= 0 || initTempl_.height <= 0 ||
        initTempl_.data.size() < static_cast<size_t>(initTempl_.width) * static_cast<size_t>(initTempl_.height)) {
        return;
    }
    rawTempl_ = initTempl_;
    if (prototypes_.size() > 1u) {
        prototypes_.resize(1u);
    }
    protoNextSlot_ = 1;
    latestProtoSlot_ = 0;
    lostScanCount_ = 0;
    usingInitCoarse_ = true;
    rebuildScalesFromRaw();
}

// 切换到最近一次高分快照模板，供跟丢后与初始模板交替重检
bool NccDetector::useLastGoodTemplate() {
    if (lastGoodTempl_.width <= 0 || lastGoodTempl_.height <= 0 ||
        lastGoodTempl_.data.size() < static_cast<size_t>(lastGoodTempl_.width) * static_cast<size_t>(lastGoodTempl_.height)) {
        return false;
    }
    rawTempl_ = lastGoodTempl_;
    rebuildScalesFromRaw();
    return !coarseScales_.empty();
}

// 仅在中央 60% 核心前景区计算灰度/梯度双特征锚点相关系数，降低边缘背景变化干扰
double NccDetector::computeCenterAnchorCorr(const tt::Image& a, const tt::Image& b) {
    const int dx = static_cast<int>(std::lround(a.width * 0.20));
    const int dy = static_cast<int>(std::lround(a.height * 0.20));
    const int cw = a.width - 2 * dx;
    const int ch = a.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);

    tt::Image coreA = useCore ? tt::detect::cropImage(a, { dx, dy, cw, ch }) : a;
    tt::Image coreB = useCore ? tt::detect::cropImage(b, { dx, dy, cw, ch }) : b;

    double acGray = znccPatch(coreA, coreB);
    bool gradValid = false;
    double acGrad = znccPatch(tt::detect::computeGradMag(coreA),
                              tt::detect::computeGradMag(coreB), &gradValid);
    return gradValid ? std::max(acGray, acGrad) : acGray;
}

bool NccDetector::updateTemplate(const tt::Image& frame, const tt::Rect& box, double alpha, double beta, bool saveSnapshot) {
    if (rawTempl_.width <= 0 || rawTempl_.height <= 0 || rawTempl_.data.size() < static_cast<size_t>(rawTempl_.width) * rawTempl_.height ||
        initTempl_.width <= 0 || initTempl_.height <= 0 || initTempl_.data.size() < static_cast<size_t>(initTempl_.width) * initTempl_.height ||
        frame.width <= 0 || frame.height <= 0 || frame.data.size() < static_cast<size_t>(frame.width) * frame.height ||
        rawTempl_.width != initTempl_.width || rawTempl_.height != initTempl_.height) {
        return false;
    }
    if (box.w <= 0 || box.h <= 0) return false;
    if (alpha <= 0.0 || beta < 0.0 || alpha + beta >= 1.0) return false;

    if (box.x <= 4 || box.y <= 4 ||
        static_cast<int64_t>(box.x) + box.w >= static_cast<int64_t>(frame.width) - 4 ||
        static_cast<int64_t>(box.y) + box.h >= static_cast<int64_t>(frame.height) - 4) {
        return false;
    }
    if (static_cast<double>(box.w) < rawTempl_.width * 0.70 ||
        static_cast<double>(box.h) < rawTempl_.height * 0.70) {
        return false;
    }

    const size_t total = static_cast<size_t>(rawTempl_.width) * static_cast<size_t>(rawTempl_.height);
    double wCurr = 1.0 - alpha - beta;
    tt::Image patch = tt::detect::cropImage(frame, box);
    if (patch.width < cfg_.minTemplateDim || patch.height < cfg_.minTemplateDim) return false;

    tt::Image resized = (patch.width != rawTempl_.width || patch.height != rawTempl_.height)
        ? tt::resizeBilinear(patch, rawTempl_.width, rawTempl_.height)
        : std::move(patch);
    if (resized.data.size() < total) return false;

    double centerAnchor = computeCenterAnchorCorr(resized, initTempl_);
    if (centerAnchor < 0.30) {
        return false;
    }
    if (!initHog_.empty()) {
        std::vector<float> curHog = tt::detect::computeHogDescriptor(resized, hogW_, hogH_);
        double hogAnchor = tt::detect::centeredCosineSimilarity(curHog, initHog_);
        double hogRaw = rawHog_.empty() ? hogAnchor : tt::detect::centeredCosineSimilarity(curHog, rawHog_);
        if (hogAnchor < 0.10 || (hogAnchor < 0.18 && (centerAnchor < 0.38 || hogRaw < 0.55))) {
            return false;
        }
    }

    for (size_t i = 0; i < total; ++i) {
        int blended = static_cast<int>(std::lround(wCurr * rawTempl_.data[i] + alpha * resized.data[i] + beta * initTempl_.data[i]));
        rawTempl_.data[i] = static_cast<unsigned char>(std::clamp(blended, 0, 255));
    }
    rebuildScalesFromRaw();
    const bool ok = !coarseScales_.empty();
    if (ok && saveSnapshot) {
        lastGoodTempl_ = rawTempl_;
    }
    return ok;
}

// 计算两张同尺寸图像的 ZNCC，并通过 valid 标志反馈双方方差是否有效
double NccDetector::znccPatch(const tt::Image& a, const tt::Image& b, bool* valid) {
    if (valid) *valid = false;
    if (a.width <= 0 || a.height <= 0 || a.width != b.width || a.height != b.height) {
        return 0.0;
    }
    const size_t total = static_cast<size_t>(a.width) * static_cast<size_t>(a.height);
    if (a.data.size() < total || b.data.size() < total) {
        return 0.0;
    }

    int64_t sumA = 0, sqA = 0, sumB = 0, sqB = 0;
    for (size_t i = 0; i < total; ++i) {
        int64_t va = a.data[i];
        int64_t vb = b.data[i];
        sumA += va;
        sqA += va * va;
        sumB += vb;
        sqB += vb * vb;
    }

    double n = static_cast<double>(total);
    double devA = static_cast<double>(sqA) - (static_cast<double>(sumA) * static_cast<double>(sumA)) / n;
    double devB = static_cast<double>(sqB) - (static_cast<double>(sumB) * static_cast<double>(sumB)) / n;
    if (devA <= 1e-9 || devB <= 1e-9) {
        return 0.0;
    }

    int64_t dot = dotProductPatch(a.data.data(), a.width, b.data.data(), a.width, a.height);
    double num = static_cast<double>(dot) - (static_cast<double>(sumA) * static_cast<double>(sumB)) / n;
    double denom = std::sqrt(devA * devB);
    if (denom <= 1e-9) {
        return 0.0;
    }
    if (valid) *valid = true;
    return std::clamp(num / denom, -1.0, 1.0);
}

// 灰度与梯度双特征融合，兼顾常规纹理与变色/阴影场景
double NccDetector::fuseGrayGrad(double sGray, double sGrad, bool gradValid) {
    if (!gradValid) {
        return sGray;
    }
    double blendNormal = 0.65 * sGray + 0.35 * sGrad;
    double blendEdge = 0.25 * std::max(0.0, sGray) + 0.75 * sGrad;
    return std::max(blendNormal, blendEdge);
}

// 2x2 分块截断 NCC：大目标扔掉最低分 1 块抗局部遮挡，小目标自动退回 1x1 整体 NCC
double NccDetector::nccPartTrimmed(const tt::Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    int x, int y) const {
    if (pt.width < 32 || pt.height < 32) {
        return nccAt(frame, integral, pt, x, y);
    }
    if (x < 0 || y < 0 || x + pt.width > frame.width || y + pt.height > frame.height) {
        return 0.0;
    }

    const int hw = pt.width / 2;
    const int hh = pt.height / 2;
    const tt::Rect parts[4] = {
        { 0,  0,  hw,            hh },
        { hw, 0,  pt.width - hw, hh },
        { 0,  hh, hw,            pt.height - hh },
        { hw, hh, pt.width - hw, pt.height - hh }
    };

    double sumScore = 0.0;
    double minScore = 2.0;
    for (int p = 0; p < 4; ++p) {
        const tt::Rect& q = parts[p];
        double qn = static_cast<double>(q.w) * static_cast<double>(q.h);
        double sumI = static_cast<double>(integral.rectSum(x + q.x, y + q.y, q.w, q.h));
        double sqSumI = static_cast<double>(integral.rectSqSum(x + q.x, y + q.y, q.w, q.h));
        double wDevSq = sqSumI - (sumI * sumI) / qn;
        double score = 0.0;

        if (wDevSq > 1e-9) {
            int64_t sumT = 0, sqSumT = 0, dot = 0;
            for (int r = 0; r < q.h; ++r) {
                const unsigned char* tRow = &pt.templ.data[static_cast<size_t>(q.y + r) * pt.width + q.x];
                const unsigned char* fRow = &frame.data[static_cast<size_t>(y + q.y + r) * frame.width + (x + q.x)];
                dot += dotProductRow(fRow, tRow, q.w);
                for (int c = 0; c < q.w; ++c) {
                    int64_t tv = tRow[c];
                    sumT += tv;
                    sqSumT += tv * tv;
                }
            }
            double tDevSq = static_cast<double>(sqSumT) - (static_cast<double>(sumT) * static_cast<double>(sumT)) / qn;
            if (tDevSq > 1e-9) {
                double num = static_cast<double>(dot) - (static_cast<double>(sumT) * sumI) / qn;
                score = std::clamp(num / std::sqrt(tDevSq * wDevSq), -1.0, 1.0);
            }
        }
        sumScore += score;
        if (score < minScore) minScore = score;
    }
    return (sumScore - minScore) / 3.0;
}

// 对底层候选框做灰度+梯度融合及 2x2 分块截断重打分
double NccDetector::rescoreCandidate(const tt::Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    const tt::Image& templGrad,
    int x, int y, double sGray) const {
    tt::Image winPatch = tt::detect::cropImage(frame, { x, y, pt.width, pt.height });
    tt::Image winGrad = tt::detect::computeGradMag(winPatch);
    bool gradValid = false;
    double sGrad = znccPatch(templGrad, winGrad, &gradValid);

    double fused = fuseGrayGrad(sGray, sGrad, gradValid);

    if (pt.width >= 32 && pt.height >= 32 && fused >= 0.15 && fused < 0.90) {
        double partScore = nccPartTrimmed(frame, integral, pt, x, y);
        if (fused >= 0.25 || partScore >= 0.60) {
            fused = std::max(fused, 0.25 * fused + 0.75 * partScore);
        }
    }
    return fused;
}

// 保留彩色侧信道兼容接口（当前纯灰度/结构主干不启用颜色混合）
void NccDetector::setColorTemplate(const unsigned char* bgr, int width, int height, int stride) {
    (void)bgr; (void)width; (void)height; (void)stride;
}

void NccDetector::setColorFrame(const unsigned char* bgr, int width, int height, int stride) {
    (void)bgr; (void)width; (void)height; (void)stride;
}

void NccDetector::clearColorFrame() {}

// 仅对底层细尺度少量候选框做去均值 HOG 压制与全图梯度底线门控（纯非抬分）
void NccDetector::rerankWithHog(const tt::Image& baseImg, const tt::Rect& region,
                                int frameW, int frameH, bool isFullScan,
                                std::vector<tt::BBox>& candidates,
                                std::vector<tt::BBox>* diagAllRanked) const {
    (void)region; (void)frameW; (void)frameH;
    if (candidates.empty() || (rawHog_.empty() && prototypes_.empty())) return;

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
        std::vector<float> candHog = tt::detect::computeHogDescriptor(patch, hogW_, hogH_);
        if (!candHog.empty()) {
            sHog = bestPrototypeHogSim(candHog);
            if (sHog < 0.20) {
                double factor = (sHog <= 0.0) ? 0.45 : std::clamp(0.45 + 0.55 * (sHog / 0.20), 0.45, 1.0);
                score *= factor;
            }
            if (std::min(b.rect.w, b.rect.h) < 20 && sHog < 0.30) {
                score *= 0.88;
            }
        }
        if (isFullScan && patch.width > 0 && patch.height > 0 && rawGradValid_) {
            // 梯度底线门控：gradNcc < 0.15 时折减至 [0.65, 1.00]
            tt::Image resized = (patch.width == rawTempl_.width && patch.height == rawTempl_.height)
                ? patch : tt::resizeBilinear(patch, rawTempl_.width, rawTempl_.height);
            double gradNcc = znccPatch(tt::detect::computeGradMag(resized), rawGrad_);
            if (gradNcc < 0.15) {
                score *= std::clamp(0.65 + 0.35 * (gradNcc / 0.15), 0.65, 1.0);
            }
        }
        b.score = std::clamp(score, -1.0, 1.0);
        RankedBox rb{ b, b.score + 0.01 * sHog };
        if (diagAllRanked) diagAll.push_back(rb);
        if (b.score >= cfg_.scoreThreshold) {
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

// 仅在 diagEnabled_==true 的全图 LOST 路径记录 Top-5 候选真实分项，不影响实际检测返回值
void NccDetector::recordFullScanDiag(const tt::Image& baseImg, const tt::Rect& region,
                                     int frameW, int frameH,
                                     const std::vector<tt::BBox>& diagRanked,
                                     const std::vector<Candidate>& coarseCands) const {
    std::vector<tt::BBox> pool = diagRanked;
    std::vector<tt::BBox> extraPool;
    for (const auto& c : coarseCands) {
        bool dup = false;
        for (const auto& existing : pool) {
            if (tt::detect::computeIoU(c.box.rect, existing.rect) > cfg_.nmsIoU) { dup = true; break; }
        }
        if (!dup) extraPool.push_back(c.box);
    }
    if (!extraPool.empty()) {
        std::vector<tt::BBox> extraRanked;
        rerankWithHog(baseImg, region, frameW, frameH, true, extraPool, &extraRanked);
        pool.insert(pool.end(), extraRanked.begin(), extraRanked.end());
    }

    std::vector<tt::BBox> dedup = tt::detect::nms(std::move(pool), cfg_.nmsIoU);
    applyMarginGate(dedup);
    if (dedup.size() > 5u) dedup.resize(5u);

    lastFullScanDiag_.clear();
    lastFullScanDiag_.reserve(dedup.size());
    for (const auto& b : dedup) {
        tt::Image tight = tt::detect::cropImage(baseImg, b.rect);
        if (tight.width <= 0 || tight.height <= 0) continue;
        tt::Image resized = (tight.width == rawTempl_.width && tight.height == rawTempl_.height)
            ? tight : tt::resizeBilinear(tight, rawTempl_.width, rawTempl_.height);
        std::vector<float> candHog = tt::detect::computeHogDescriptor(tight, hogW_, hogH_);

        DiagCand dc;
        dc.box = tt::BBox{ { b.rect.x + region.x, b.rect.y + region.y, b.rect.w, b.rect.h }, b.score };
        dc.grayNcc = static_cast<float>(znccPatch(resized, rawTempl_));
        dc.gradNcc = static_cast<float>(znccPatch(tt::detect::computeGradMag(resized), rawGrad_));
        dc.hogSim = static_cast<float>(bestPrototypeHogSim(candHog));
        dc.gyRatio = computeGyRatio(tight);
        dc.chromaSim = -1.0f;
        dc.finalScore = static_cast<float>(b.score);
        lastFullScanDiag_.push_back(dc);
    }
}

// 顶层粗扫跨尺度空间去重并截取 Top-K 候选
std::vector<NccDetector::Candidate> NccDetector::filterCoarseCandidates(
    std::vector<Candidate> cands, double iouThr) const {
    std::sort(cands.begin(), cands.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });

    std::vector<Candidate> filtered;
    filtered.reserve(cands.size());
    for (const auto& c : cands) {
        bool overlap = false;
        for (const auto& kept : filtered) {
            if (tt::detect::computeIoU(c.box.rect, kept.box.rect) > iouThr) {
                overlap = true;
                break;
            }
        }
        if (!overlap) {
            filtered.push_back(c);
            if (cfg_.topKCoarse > 0 && filtered.size() >= static_cast<size_t>(cfg_.topKCoarse)) {
                break;
            }
        }
    }
    return filtered;
}

// 顶层纯灰度粗扫：大搜索区启用步长 2 提速，保证全图重检耗时 < 50ms
std::vector<NccDetector::Candidate> NccDetector::coarseScanTop(
    const tt::Image& topImg, double coarseThr, bool largeRoi, bool isFullFrame) const {
    integral_.build(topImg);
    if (integral_.empty()) return {};

    const int top = pyramidLevels_ - 1;
    const tt::Rect topRegion{ 0, 0, topImg.width, topImg.height };
    std::vector<Candidate> cands;
    for (size_t i = 0; i < coarseScales_.size(); ++i) {
        const double sc = coarseScales_[i].scale;
        const bool isExtraLow = (sc < cfg_.minScale - 1e-9);
        if (!isFullFrame && isExtraLow) continue;
        if (static_cast<size_t>(top) >= coarseScales_[i].levels.size()) continue;
        const PreparedTemplate& pt = coarseScales_[i].levels[top];
        if (pt.width > topImg.width || pt.height > topImg.height) continue;
        int stride = 1;
        if (largeRoi && isExtraLow && static_cast<int64_t>(topImg.width) * topImg.height >= 30000) {
            stride = 3;
        } else if (largeRoi && pt.width >= 12 && pt.height >= 12) {
            stride = 2;
        }
        std::vector<tt::BBox> hits = matchSingleScale(topImg, integral_, pt, topRegion, coarseThr, stride);
        for (const auto& h : hits) {
            cands.push_back(Candidate{ h, i, false, false });
        }
    }
    return filterCoarseCandidates(std::move(cands), 0.75);
}

// 顶层梯度幅值兜底粗扫：仅在灰度粗扫失利或局部低分时触发，应对反色/强变色目标
std::vector<NccDetector::Candidate> NccDetector::coarseScanTopGrad(
    const tt::Image& topImg, bool largeRoi, bool isFullFrame) const {
    tt::Image topGradImg = tt::detect::computeGradMag(topImg);
    gradIntegral_.build(topGradImg);
    if (gradIntegral_.empty()) return {};

    const int top = pyramidLevels_ - 1;
    const tt::Rect topRegion{ 0, 0, topImg.width, topImg.height };
    const double gradThr = std::max(0.55, cfg_.scoreThreshold);
    std::vector<Candidate> cands;

    for (size_t i = 0; i < coarseScales_.size(); ++i) {
        const double sc = coarseScales_[i].scale;
        const bool isExtraLow = (sc < cfg_.minScale - 1e-9);
        if (!isFullFrame && isExtraLow) continue;
        const PreparedTemplate& gpt = coarseScales_[i].topGrad;
        if (gpt.devSq <= 1e-9 || static_cast<size_t>(top) >= coarseScales_[i].levels.size()) continue;
        const PreparedTemplate& origPt = coarseScales_[i].levels[top];
        if (origPt.width > topImg.width || origPt.height > topImg.height) continue;
        int inset = (origPt.width - gpt.width) / 2;
        const bool stride2 = largeRoi &&
            ((gpt.width >= 12 && gpt.height >= 12) ||
             (isExtraLow && static_cast<int64_t>(topImg.width) * topImg.height >= 30000));
        int stride = stride2 ? 2 : 1;
        std::vector<tt::BBox> hits = matchSingleScale(topGradImg, gradIntegral_, gpt, topRegion, gradThr, stride);
        for (auto& h : hits) {
            h.rect.x = std::clamp(h.rect.x - inset, 0, std::max(0, topImg.width - origPt.width));
            h.rect.y = std::clamp(h.rect.y - inset, 0, std::max(0, topImg.height - origPt.height));
            h.rect.w = origPt.width;
            h.rect.h = origPt.height;
            cands.push_back(Candidate{ h, i, true, false });
        }
    }
    std::sort(cands.begin(), cands.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    if (cfg_.topKCoarse > 0 && cands.size() > static_cast<size_t>(cfg_.topKCoarse)) {
        cands.resize(static_cast<size_t>(cfg_.topKCoarse));
    }
    return cands;
}

// 局部 2x2 分块截断兜底搜索：应对严重局部遮挡导致全局 1x1 灰度分跌破粗扫门限的场景
std::vector<NccDetector::Candidate> NccDetector::searchPartFallback(
    const std::vector<tt::Image>& framePyr) const {
    if (framePyr.empty() || rawTempl_.width < 32 || rawTempl_.height < 32) return {};
    size_t baseIdx = 0;
    double bestDiff = 1e9;
    for (size_t i = 0; i < coarseScales_.size(); ++i) {
        double d = std::abs(coarseScales_[i].scale - 1.0);
        if (d < bestDiff) { bestDiff = d; baseIdx = i; }
    }
    const int lvl = (framePyr.size() >= 2 && coarseScales_[baseIdx].levels.size() >= 2 &&
                     coarseScales_[baseIdx].levels[1].width >= 32 &&
                     coarseScales_[baseIdx].levels[1].height >= 32) ? 1 : 0;
    const PreparedTemplate& ptLvl = coarseScales_[baseIdx].levels[static_cast<size_t>(lvl)];
    const tt::Image& imgLvl = framePyr[static_cast<size_t>(lvl)];
    if (imgLvl.width < ptLvl.width || imgLvl.height < ptLvl.height) return {};

    tt::detect::IntegralImage lvlInt;
    lvlInt.build(imgLvl);
    if (lvlInt.empty()) return {};
    double bestPart = 0.60;
    int bx = -1, by = -1;
    for (int y = 0; y <= imgLvl.height - ptLvl.height; y += 2) {
        for (int x = 0; x <= imgLvl.width - ptLvl.width; x += 2) {
            double ps = nccPartTrimmed(imgLvl, lvlInt, ptLvl, x, y);
            if (ps > bestPart) { bestPart = ps; bx = x; by = y; }
        }
    }
    if (bx < 0) return {};

    const PreparedTemplate& pt0 = coarseScales_[baseIdx].levels[0];
    integral_.build(framePyr[0]);
    if (integral_.empty()) return {};
    int cx0 = (lvl == 1) ? bx * 2 : bx;
    int cy0 = (lvl == 1) ? by * 2 : by;
    int rx0 = std::max(0, cx0 - 3), ry0 = std::max(0, cy0 - 3);
    int rx1 = std::min(framePyr[0].width - pt0.width, cx0 + 3);
    int ry1 = std::min(framePyr[0].height - pt0.height, cy0 + 3);
    double bestP0 = -2.0;
    int fx = cx0, fy = cy0;
    for (int y = ry0; y <= ry1; ++y) {
        for (int x = rx0; x <= rx1; ++x) {
            double ps = nccPartTrimmed(framePyr[0], integral_, pt0, x, y);
            if (ps > bestP0) { bestP0 = ps; fx = x; fy = y; }
        }
    }
    double sGray = nccAt(framePyr[0], integral_, pt0, fx, fy);
    double score = rescoreCandidate(framePyr[0], integral_, pt0, tt::detect::computeGradMag(pt0.templ), fx, fy, sGray);
    if (score < cfg_.scoreThreshold) return {};
    return { Candidate{ tt::BBox{ { fx, fy, pt0.width, pt0.height }, score }, baseIdx, false, true } };
}

// 在局部窗口上用内缩 2px 梯度模板做匹配（避免目标外边界反色阶跃干扰）
std::vector<tt::BBox> NccDetector::matchGradLocal(const tt::Image& frame,
    const tt::Image& templGrad, const tt::Rect& region, double scale, double threshold) const {
    const int tw = templGrad.width;
    const int th = templGrad.height;
    tt::Image localGrad = tt::detect::computeGradMag(tt::detect::cropImage(frame, region));
    int inset = (tw >= 12 && th >= 12) ? 2 : 0;
    tt::Image innerTGrad = (inset > 0)
        ? tt::detect::cropImage(templGrad, { inset, inset, tw - 2 * inset, th - 2 * inset })
        : templGrad;
    PreparedTemplate gradPt = prepareTemplate(innerTGrad, scale);
    gradIntegral_.build(localGrad);
    if (gradIntegral_.empty() || gradPt.devSq <= 1e-9) return {};

    std::vector<tt::BBox> hits = matchSingleScale(localGrad, gradIntegral_, gradPt,
        { 0, 0, localGrad.width, localGrad.height }, threshold, 1);
    for (auto& h : hits) {
        h.rect.x = std::clamp(h.rect.x + region.x - inset, 0, std::max(0, frame.width - tw));
        h.rect.y = std::clamp(h.rect.y + region.y - inset, 0, std::max(0, frame.height - th));
        h.rect.w = tw;
        h.rect.h = th;
    }
    return hits;
}

// 逐层向下 7x7 邻域精修，并在第 0 层对候选做双特征+分块重打分选出最优粗尺度
std::vector<NccDetector::Candidate> NccDetector::refinePyramid(
    const std::vector<tt::Image>& framePyr,
    std::vector<Candidate> curCandidates,
    double coarseThr, bool largeRoi) const {
    const int top = static_cast<int>(framePyr.size()) - 1;
    for (int lvl = top - 1; lvl >= 0; --lvl) {
        integral_.build(framePyr[lvl]);
        if (integral_.empty()) return {};

        const int r = (lvl == top - 1 && largeRoi) ? std::max(cfg_.refineRadius, 4) : cfg_.refineRadius;
        std::vector<Candidate> nextCandidates;
        for (const auto& c : curCandidates) {
            if (static_cast<size_t>(lvl) >= coarseScales_[c.scaleIdx].levels.size()) continue;
            const PreparedTemplate& pt = coarseScales_[c.scaleIdx].levels[lvl];
            tt::Rect localRegion = tt::detect::clampRect(
                { c.box.rect.x * 2 - r, c.box.rect.y * 2 - r, pt.width + 2 * r, pt.height + 2 * r },
                framePyr[lvl].width, framePyr[lvl].height);

            std::vector<tt::BBox> hits = !c.fromGrad
                ? matchSingleScale(framePyr[lvl], integral_, pt, localRegion, coarseThr, 1)
                : matchGradLocal(framePyr[lvl], tt::detect::computeGradMag(pt.templ),
                    localRegion, pt.scale, std::max(0.45, cfg_.scoreThreshold));
            if (hits.empty()) continue;
            tt::BBox bestHit = *std::max_element(hits.begin(), hits.end(),
                [](const tt::BBox& a, const tt::BBox& b) { return a.score < b.score; });
            nextCandidates.push_back(Candidate{ bestHit, c.scaleIdx, c.fromGrad, c.fromPart });
        }
        if (nextCandidates.empty()) return {};
        curCandidates = std::move(nextCandidates);
    }

    double bestRawGray = -2.0;
    size_t bestRawIdx = 0;
    for (size_t i = 0; i < curCandidates.size(); ++i) {
        if (!curCandidates[i].fromGrad && curCandidates[i].box.score > bestRawGray) {
            bestRawGray = curCandidates[i].box.score;
            bestRawIdx = i;
        }
    }
    for (size_t i = 0; i < curCandidates.size(); ++i) {
        if (bestRawGray >= 0.95 && i != bestRawIdx) continue;
        auto& c = curCandidates[i];
        const PreparedTemplate& pt = coarseScales_[c.scaleIdx].levels[0];
        double sGray = nccAt(framePyr[0], integral_, pt, c.box.rect.x, c.box.rect.y);
        tt::Image templGrad = tt::detect::computeGradMag(pt.templ);
        c.box.score = rescoreCandidate(framePyr[0], integral_, pt, templGrad, c.box.rect.x, c.box.rect.y, sGray);
    }
    return curCandidates;
}

// 底层细尺度精修（步长 0.01），对最终候选做灰度+梯度融合及 2x2 分块截断重打分
std::vector<tt::BBox> NccDetector::refineFineScales(const tt::Image& baseImg, const Candidate& bestCand, bool largeRoi) const {
    const int cx = bestCand.box.rect.x + bestCand.box.rect.w / 2;
    const int cy = bestCand.box.rect.y + bestCand.box.rect.h / 2;
    const double bestScale = coarseScales_[bestCand.scaleIdx].scale;
    const double halfSpan = largeRoi
        ? std::max(0.0, cfg_.coarseScaleStep)
        : std::max(0.0, cfg_.coarseScaleStep - cfg_.fineScaleStep);
    const double minAllowedScale = (bestScale < cfg_.minScale)
        ? std::max(0.30, bestScale - halfSpan)
        : cfg_.minScale;
    const double sMin = std::max(minAllowedScale, bestScale - halfSpan);
    const double sMax = std::min(cfg_.maxScale, bestScale + halfSpan);
    const double preThr = std::min(cfg_.scoreThreshold, 0.30);
    const int pad = 6;

    std::vector<tt::BBox> finalCandidates;
    for (double s = sMin; s <= sMax + 1e-9; s += cfg_.fineScaleStep) {
        int nw = static_cast<int>(std::round(rawTempl_.width * s));
        int nh = static_cast<int>(std::round(rawTempl_.height * s));
        if (nw < cfg_.minTemplateDim || nh < cfg_.minTemplateDim) continue;

        tt::Image scaled = (nw == rawTempl_.width && nh == rawTempl_.height)
            ? rawTempl_ : tt::resizeBilinear(rawTempl_, nw, nh);
        PreparedTemplate finePt = prepareTemplate(scaled, s);
        if (finePt.devSq <= 1e-9) continue;

        tt::Rect fineRegion = tt::detect::clampRect(
            { cx - nw / 2 - pad, cy - nh / 2 - pad, nw + 2 * pad, nh + 2 * pad },
            baseImg.width, baseImg.height);

        tt::Image templGrad;
        std::vector<tt::BBox> mss;
        if (bestCand.fromGrad) {
            templGrad = tt::detect::computeGradMag(scaled);
            mss = matchGradLocal(baseImg, templGrad, fineRegion, s, std::max(0.45, cfg_.scoreThreshold));
        } else if (bestCand.fromPart) {
            int fx0 = std::clamp(cx - nw / 2, 0, std::max(0, baseImg.width - nw));
            int fy0 = std::clamp(cy - nh / 2, 0, std::max(0, baseImg.height - nh));
            if (fx0 + nw <= baseImg.width && fy0 + nh <= baseImg.height) {
                mss.push_back(tt::BBox{ { fx0, fy0, nw, nh }, nccAt(baseImg, integral_, finePt, fx0, fy0) });
            }
        } else {
            mss = matchSingleScale(baseImg, integral_, finePt, fineRegion, preThr, 1);
        }
        if (mss.empty()) continue;

        for (auto& b : mss) {
            double sGray = bestCand.fromGrad
                ? nccAt(baseImg, integral_, finePt, b.rect.x, b.rect.y) : b.score;
            if (!bestCand.fromGrad && !bestCand.fromPart && sGray >= 0.96) {
                b.score = sGray;
            } else {
                if (templGrad.data.empty()) templGrad = tt::detect::computeGradMag(scaled);
                b.score = rescoreCandidate(baseImg, integral_, finePt, templGrad, b.rect.x, b.rect.y, sGray);
            }
            if (b.score >= cfg_.scoreThreshold) {
                finalCandidates.push_back(b);
            }
        }
    }
    return finalCandidates;
}

std::vector<tt::BBox> NccDetector::detect(const tt::Image& frame, const tt::Rect& searchRegion) {
    if (diagEnabled_) lastFullScanDiag_.clear();
    if (coarseScales_.empty()) return {};
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return {};
    }

    tt::Rect region = tt::detect::clampRect(searchRegion, frame.width, frame.height);
    if (region.w <= 0 || region.h <= 0) return {};

    const bool isFullFrame = (region.x == 0 && region.y == 0 &&
        region.w == frame.width && region.h == frame.height);
    if (dcfActive_ && !isFullFrame) {
        return detectWithDcf(frame);
    }
    if (!dcfActive_ && isFullFrame) {
        maybeRotateLostCoarseTemplate();
    }
    tt::Image cropped;
    const tt::Image& roi = isFullFrame ? frame : (cropped = tt::detect::cropImage(frame, region));

    std::vector<tt::Image> framePyr = tt::detect::buildPyramid(roi, pyramidLevels_, 1);
    if (framePyr.empty()) return {};

    const bool largeRoi = (static_cast<int64_t>(roi.width) * roi.height >= 200000);
    const double coarseThr = largeRoi
        ? std::max(0.45, std::min(cfg_.scoreThreshold, 0.50))
        : std::min(cfg_.scoreThreshold, 0.35);
    std::vector<Candidate> curCandidates = coarseScanTop(framePyr.back(), coarseThr, largeRoi, isFullFrame);
    if (!curCandidates.empty()) {
        curCandidates = refinePyramid(framePyr, std::move(curCandidates), coarseThr, largeRoi);
    }

    auto bestScoreOf = [](const std::vector<Candidate>& cs) {
        double m = -2.0;
        for (const auto& c : cs) if (c.box.score > m) m = c.box.score;
        return m;
    };

    const bool gradGateOpen = !largeRoi || (fullGradGate_++ % 3 == 0);
    if (gradGateOpen && (curCandidates.empty() || (!largeRoi && bestScoreOf(curCandidates) < 0.65))) {
        std::vector<Candidate> gradCands = coarseScanTopGrad(framePyr.back(), largeRoi, isFullFrame);
        if (!gradCands.empty()) {
            gradCands = refinePyramid(framePyr, std::move(gradCands), coarseThr, largeRoi);
            curCandidates.insert(curCandidates.end(), gradCands.begin(), gradCands.end());
        }
    }
    if (!largeRoi && bestScoreOf(curCandidates) < 0.65) {
        std::vector<Candidate> partCands = searchPartFallback(framePyr);
        curCandidates.insert(curCandidates.end(), partCands.begin(), partCands.end());
    }
    if (curCandidates.empty()) return {};

    if (integral_.width() != framePyr[0].width || integral_.height() != framePyr[0].height) {
        integral_.build(framePyr[0]);
    }
    const Candidate& bestCand = *std::max_element(curCandidates.begin(), curCandidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score < b.box.score; });
    std::vector<tt::BBox> finalCandidates = refineFineScales(framePyr[0], bestCand, largeRoi);

    // 补充最多 4 个空间不重叠次优粗候选，供全图重排与主次峰 margin 显著性门控使用
    std::sort(curCandidates.begin(), curCandidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    int extraAdded = 0;
    for (const auto& c : curCandidates) {
        if (!largeRoi || extraAdded >= 4 || c.box.score < cfg_.scoreThreshold) break;
        if (tt::detect::computeIoU(c.box.rect, bestCand.box.rect) <= cfg_.nmsIoU) {
            finalCandidates.push_back(c.box);
            ++extraAdded;
        }
    }

    finalCandidates = tt::detect::nms(std::move(finalCandidates), 0.70);
    std::vector<tt::BBox> diagRanked;
    rerankWithHog(framePyr[0], region, frame.width, frame.height, isFullFrame,
                  finalCandidates, diagEnabled_ ? &diagRanked : nullptr);

    for (auto& b : finalCandidates) {
        b.rect.x += region.x;
        b.rect.y += region.y;
    }
    std::vector<tt::BBox> out = tt::detect::nms(std::move(finalCandidates), cfg_.nmsIoU);
    if (isFullFrame) {
        applyMarginGate(out);
    }
    if (diagEnabled_ && !dcfActive_) {
        recordFullScanDiag(framePyr[0], region, frame.width, frame.height, diagRanked, curCandidates);
        if (!out.empty() && !lastFullScanDiag_.empty() &&
            tt::detect::computeIoU(out[0].rect, lastFullScanDiag_[0].box.rect) > 0.90) {
            lastFullScanDiag_[0].finalScore = static_cast<float>(out[0].score);
            lastFullScanDiag_[0].box.score = out[0].score;
        }
    }
    if (out.size() > 3u) out.resize(3u);
    return out;
}

int64_t NccDetector::dotProductRow(const unsigned char* a, const unsigned char* b, int len) {
    if (len <= 0 || !a || !b) return 0;
    int k = 0;
    int64_t product = 0;

#ifdef __AVX2__
    if (len >= 16) {
        int32_t lanes[8];
        __m256i acc = _mm256_setzero_si256();
        for (; k + 16 <= len; k += 16) {
            __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
            __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
        for (int i = 0; i < 8; ++i) product += lanes[i];
    }
#endif

    for (; k < len; ++k) product += static_cast<int64_t>(a[k]) * static_cast<int64_t>(b[k]);
    return product;
}

// 整块二维点积：跨行累加 AVX2/SSE 寄存器，显著减少每行水平归约开销
int64_t NccDetector::dotProductPatch(const unsigned char* framePtr, int frameStride,
                                     const unsigned char* templPtr, int w, int h) {
    int64_t total = 0;
#ifdef __AVX2__
    int32_t lanes256[8];
    int32_t lanes128[4];
    __m256i acc256 = _mm256_setzero_si256();
    __m128i acc128 = _mm_setzero_si128();
    const int flushEvery = std::max(1, 8192 / std::max(1, (w + 15) / 16));
    int rowsInAcc = 0;

    for (int r = 0; r < h; ++r) {
        const unsigned char* a = framePtr + static_cast<size_t>(r) * static_cast<size_t>(frameStride);
        const unsigned char* b = templPtr + static_cast<size_t>(r) * static_cast<size_t>(w);
        int k = 0;
        for (; k + 16 <= w; k += 16) {
            __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
            __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k)));
            acc256 = _mm256_add_epi32(acc256, _mm256_madd_epi16(va, vb));
        }
        if (k + 8 <= w) {
            __m128i va8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + k)));
            __m128i vb8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + k)));
            acc128 = _mm_add_epi32(acc128, _mm_madd_epi16(va8, vb8));
            k += 8;
        }
        for (; k < w; ++k) {
            total += static_cast<int64_t>(a[k]) * static_cast<int64_t>(b[k]);
        }
        if (++rowsInAcc >= flushEvery) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes256), acc256);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(lanes128), acc128);
            for (int i = 0; i < 8; ++i) total += lanes256[i];
            for (int i = 0; i < 4; ++i) total += lanes128[i];
            acc256 = _mm256_setzero_si256();
            acc128 = _mm_setzero_si128();
            rowsInAcc = 0;
        }
    }
    if (rowsInAcc > 0) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes256), acc256);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(lanes128), acc128);
        for (int i = 0; i < 8; ++i) total += lanes256[i];
        for (int i = 0; i < 4; ++i) total += lanes128[i];
    }
#else
    for (int r = 0; r < h; ++r) {
        const unsigned char* a = framePtr + static_cast<size_t>(r) * static_cast<size_t>(frameStride);
        const unsigned char* b = templPtr + static_cast<size_t>(r) * static_cast<size_t>(w);
        for (int k = 0; k < w; ++k) {
            total += static_cast<int64_t>(a[k]) * static_cast<int64_t>(b[k]);
        }
    }
#endif
    return total;
}

double NccDetector::nccAt(const tt::Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    int x, int y) const {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return 0.0;
    }
    if (pt.width <= 0 || pt.height <= 0 || pt.devSq <= 1e-9 ||
        pt.templ.data.size() < static_cast<size_t>(pt.width) * static_cast<size_t>(pt.height)) {
        return 0.0;
    }
    if (x < 0 || y < 0 || x + pt.width > frame.width || y + pt.height > frame.height) {
        return 0.0;
    }

    double n = static_cast<double>(pt.width) * static_cast<double>(pt.height);
    double sumI = static_cast<double>(integral.rectSum(x, y, pt.width, pt.height));
    double sqSumI = static_cast<double>(integral.rectSqSum(x, y, pt.width, pt.height));
    double wDevSq = sqSumI - (sumI * sumI) / n;
    if (wDevSq <= 1e-9) {
        return 0.0;
    }

    const unsigned char* framePtr =
        &frame.data[static_cast<size_t>(y) * static_cast<size_t>(frame.width) + static_cast<size_t>(x)];
    int64_t dot = dotProductPatch(framePtr, frame.width, pt.templ.data.data(), pt.width, pt.height);

    double num = static_cast<double>(dot) - (static_cast<double>(pt.sum) * sumI) / n;
    double denom = std::sqrt(pt.devSq * wDevSq);
    if (denom <= 1e-9) {
        return 0.0;
    }
    return std::clamp(num / denom, -1.0, 1.0);
}

bool NccDetector::isLocalMax(const std::vector<double>& scores,
    int sw, int sh, int i, int j, double s) const {
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = j + dy;
        if (ny < 0 || ny >= sh) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = i + dx;
            if (nx < 0 || nx >= sw) continue;
            if (dx == 0 && dy == 0) continue;
            if (scores[static_cast<size_t>(ny) * static_cast<size_t>(sw) + static_cast<size_t>(nx)] > s) {
                return false;
            }
        }
    }
    return true;
}

std::vector<tt::BBox> NccDetector::matchSingleScale(const tt::Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    const tt::Rect& region,
    double threshold,
    int stride) const {
    std::vector<tt::BBox> result;
    if (pt.width <= 0 || pt.height <= 0 || pt.devSq <= 1e-9) {
        return result;
    }
    int step = std::max(1, stride);
    int sw = region.w - pt.width + 1;
    int sh = region.h - pt.height + 1;
    if (sw <= 0 || sh <= 0) {
        return result;
    }

    int gw = (sw + step - 1) / step;
    int gh = (sh + step - 1) / step;
    scoresBuf_.assign(static_cast<size_t>(gw) * static_cast<size_t>(gh), -2.0);
    for (int gj = 0; gj < gh; ++gj) {
        int y = region.y + gj * step;
        for (int gi = 0; gi < gw; ++gi) {
            int x = region.x + gi * step;
            scoresBuf_[static_cast<size_t>(gj) * static_cast<size_t>(gw) + static_cast<size_t>(gi)] =
                nccAt(frame, integral, pt, x, y);
        }
    }

    for (int gj = 0; gj < gh; ++gj) {
        for (int gi = 0; gi < gw; ++gi) {
            double s = scoresBuf_[static_cast<size_t>(gj) * static_cast<size_t>(gw) + static_cast<size_t>(gi)];
            if (s >= threshold && isLocalMax(scoresBuf_, gw, gh, gi, gj, s)) {
                tt::BBox box;
                box.rect = { region.x + gi * step, region.y + gj * step, pt.width, pt.height };
                box.score = s;
                result.push_back(box);
            }
        }
    }
    return tt::detect::nms(std::move(result), cfg_.nmsIoU);
}

void NccDetector::rebuildScalesFromRaw() {
    coarseScales_.clear();
    rawHog_.clear();
    rawGrad_ = {};
    rawGradValid_ = false;
    pyramidLevels_ = 1;
    if (rawTempl_.width <= 0 || rawTempl_.height <= 0 ||
        rawTempl_.data.size() < static_cast<size_t>(rawTempl_.width) * static_cast<size_t>(rawTempl_.height)) {
        return;
    }
    rawHog_ = tt::detect::computeHogDescriptor(rawTempl_, hogW_, hogH_);
    rawGrad_ = tt::detect::computeGradMag(rawTempl_);
    rawGradValid_ = (prepareTemplate(rawGrad_, 1.0).devSq > 1e-9);

    int minNw = std::max(cfg_.minTemplateDim, static_cast<int>(std::round(rawTempl_.width * cfg_.minScale)));
    int minNh = std::max(cfg_.minTemplateDim, static_cast<int>(std::round(rawTempl_.height * cfg_.minScale)));
    int levels = 1;
    int cw = minNw, ch = minNh;
    while (levels < cfg_.maxPyramidLevels && (cw / 2) >= 8 && (ch / 2) >= 8) {
        cw /= 2;
        ch /= 2;
        ++levels;
    }
    pyramidLevels_ = levels;

    std::vector<double> scales;
    if (std::min(rawTempl_.width, rawTempl_.height) >= 36) {
        if (0.35 < cfg_.minScale - 1e-9) scales.push_back(0.35);
        if (0.42 < cfg_.minScale - 1e-9) scales.push_back(0.42);
    }
    for (double s = cfg_.minScale; s <= cfg_.maxScale + 1e-9; s += cfg_.coarseScaleStep) {
        scales.push_back(s);
    }

    for (double s : scales) {
        int nw = static_cast<int>(std::round(rawTempl_.width * s));
        int nh = static_cast<int>(std::round(rawTempl_.height * s));
        if (nw < cfg_.minTemplateDim || nh < cfg_.minTemplateDim) continue;

        const bool isExtraLow = (s < cfg_.minScale - 1e-9);
        const int minPyrDim = isExtraLow ? 4 : 8;
        tt::Image scaled = (nw == rawTempl_.width && nh == rawTempl_.height)
            ? rawTempl_ : tt::resizeBilinear(rawTempl_, nw, nh);
        std::vector<tt::Image> sPyr = tt::detect::buildPyramid(scaled, pyramidLevels_, minPyrDim);
        if (static_cast<int>(sPyr.size()) < pyramidLevels_) continue;
        CoarseScaleEntry entry;
        entry.scale = s;
        for (int l = 0; l < pyramidLevels_; ++l) {
            entry.levels.push_back(prepareTemplate(sPyr[static_cast<size_t>(l)], s));
        }
        tt::Image topG = tt::detect::computeGradMag(sPyr.back());
        int inset = (topG.width >= 12 && topG.height >= 12) ? 2 : 0;
        tt::Image innerTopG = (inset > 0)
            ? tt::detect::cropImage(topG, { inset, inset, topG.width - 2 * inset, topG.height - 2 * inset })
            : std::move(topG);
        entry.topGrad = prepareTemplate(innerTopG, s);
        if (!entry.levels.empty() && entry.levels[0].devSq > 1e-9) {
            coarseScales_.push_back(std::move(entry));
        }
    }
}
