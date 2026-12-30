#include "NccDetector.h"
#include "NccPyramid.h"
#include "TargetVerifier.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>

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
    initGyRatio_ = tt::detail::computeGyRatio(initTempl_);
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
    tt::detail::tryAppendPrototype(frame, box, initTempl_, hogW_, hogH_, rawHog_,
                                   prototypes_, protoNextSlot_, latestProtoSlot_);
}

// LOST 全图重捕期间每 15 帧在 0 号初始模板与最新多视角原型间轮换粗扫模板
void NccDetector::maybeRotateLostCoarseTemplate() {
    const tt::Image* target = tt::detail::selectLostCoarseTemplate(
        prototypes_, latestProtoSlot_, initTempl_, lostScanCount_, usingInitCoarse_);
    if (target) {
        rawTempl_ = *target;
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
        tt::detail::verifyDcfAgainstInit(frame, clipped, initTempl_, initHog_, hogW_, hogH_,
                                         lastVerifyHog_, lastVerifyNcc_);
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

    double centerAnchor = tt::detail::computeCenterAnchorCorr(resized, initTempl_);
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

// 保留彩色侧信道兼容接口（当前纯灰度/结构主干不启用颜色混合）
void NccDetector::setColorTemplate(const unsigned char* bgr, int width, int height, int stride) {
    (void)bgr; (void)width; (void)height; (void)stride;
}

void NccDetector::setColorFrame(const unsigned char* bgr, int width, int height, int stride) {
    (void)bgr; (void)width; (void)height; (void)stride;
}

void NccDetector::clearColorFrame() {}

// 仅在 diagEnabled_==true 的全图 LOST 路径记录 Top-5 候选真实分项，不影响实际检测返回值
void NccDetector::recordFullScanDiag(const tt::Image& baseImg, const tt::Rect& region,
                                     int frameW, int frameH,
                                     const std::vector<tt::BBox>& diagRanked,
                                     const std::vector<Candidate>& coarseCands) const {
    (void)frameW; (void)frameH;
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
        tt::detail::rerankWithHog(baseImg, true, rawTempl_, rawGrad_, rawGradValid_,
                                  hogW_, hogH_, cfg_.scoreThreshold, prototypes_, rawHog_,
                                  extraPool, &extraRanked);
        pool.insert(pool.end(), extraRanked.begin(), extraRanked.end());
    }

    std::vector<tt::BBox> dedup = tt::detect::nms(std::move(pool), cfg_.nmsIoU);
    tt::detail::applyMarginGate(dedup);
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
        dc.grayNcc = static_cast<float>(tt::detail::znccPatch(resized, rawTempl_));
        dc.gradNcc = static_cast<float>(tt::detail::znccPatch(tt::detect::computeGradMag(resized), rawGrad_));
        dc.hogSim = static_cast<float>(tt::detail::bestPrototypeHogSim(candHog, prototypes_, rawHog_));
        dc.gyRatio = tt::detail::computeGyRatio(tight);
        dc.chromaSim = -1.0f;
        dc.finalScore = static_cast<float>(b.score);
        lastFullScanDiag_.push_back(dc);
    }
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
    std::vector<Candidate> curCandidates = tt::detail::coarseScanTop(
        framePyr.back(), coarseScales_, pyramidLevels_, cfg_, coarseThr, largeRoi, isFullFrame, integral_, scoresBuf_);
    if (!curCandidates.empty()) {
        curCandidates = tt::detail::refinePyramid(
            framePyr, std::move(curCandidates), coarseScales_, cfg_, coarseThr, largeRoi,
            integral_, gradIntegral_, scoresBuf_);
    }

    auto bestScoreOf = [](const std::vector<Candidate>& cs) {
        double m = -2.0;
        for (const auto& c : cs) if (c.box.score > m) m = c.box.score;
        return m;
    };

    const bool gradGateOpen = !largeRoi || (fullGradGate_++ % 3 == 0);
    if (gradGateOpen && (curCandidates.empty() || (!largeRoi && bestScoreOf(curCandidates) < 0.65))) {
        std::vector<Candidate> gradCands = tt::detail::coarseScanTopGrad(
            framePyr.back(), coarseScales_, pyramidLevels_, cfg_, largeRoi, isFullFrame, gradIntegral_, scoresBuf_);
        if (!gradCands.empty()) {
            gradCands = tt::detail::refinePyramid(
                framePyr, std::move(gradCands), coarseScales_, cfg_, coarseThr, largeRoi,
                integral_, gradIntegral_, scoresBuf_);
            curCandidates.insert(curCandidates.end(), gradCands.begin(), gradCands.end());
        }
    }
    if (!largeRoi && bestScoreOf(curCandidates) < 0.65) {
        std::vector<Candidate> partCands = tt::detail::searchPartFallback(
            framePyr, rawTempl_, coarseScales_, cfg_, integral_);
        curCandidates.insert(curCandidates.end(), partCands.begin(), partCands.end());
    }
    if (curCandidates.empty()) return {};

    if (integral_.width() != framePyr[0].width || integral_.height() != framePyr[0].height) {
        integral_.build(framePyr[0]);
    }
    const Candidate& bestCand = *std::max_element(curCandidates.begin(), curCandidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score < b.box.score; });
    std::vector<tt::BBox> finalCandidates = tt::detail::refineFineScales(
        framePyr[0], bestCand, rawTempl_, coarseScales_, cfg_, largeRoi, integral_, gradIntegral_, scoresBuf_);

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
    tt::detail::rerankWithHog(framePyr[0], isFullFrame, rawTempl_, rawGrad_, rawGradValid_,
                              hogW_, hogH_, cfg_.scoreThreshold, prototypes_, rawHog_,
                              finalCandidates, diagEnabled_ ? &diagRanked : nullptr);

    for (auto& b : finalCandidates) {
        b.rect.x += region.x;
        b.rect.y += region.y;
    }
    std::vector<tt::BBox> out = tt::detect::nms(std::move(finalCandidates), cfg_.nmsIoU);
    if (isFullFrame) {
        tt::detail::applyMarginGate(out);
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
    rawGradValid_ = (tt::detail::prepareTemplate(rawGrad_, 1.0).devSq > 1e-9);

    tt::detail::buildCoarseScales(rawTempl_, cfg_, pyramidLevels_, coarseScales_);
}
