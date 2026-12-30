#include "NccDetector.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

using namespace tt;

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
float NccDetector::computeGyRatio(const Image& img) {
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

NccDetector::PreparedTemplate NccDetector::prepareTemplate(const Image& img, double scale) {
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

void NccDetector::setTemplate(const Image& templ) {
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
    hasColorTempl_ = false;
    colorTemplSplit_ = false;
    colorTemplTopValid_ = false;
    colorTemplBotValid_ = false;
    colorTemplHistTop_.fill(0.0f);
    colorTemplHistBot_.fill(0.0f);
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

// 8x8 均匀采样 64 点轻量帧指纹（零整图拷贝，用于重复帧检测）
std::array<unsigned char, 64> NccDetector::sampleFrameSig64(const Image& frame) {
    std::array<unsigned char, 64> sig{};
    for (int j = 0; j < 8; ++j) {
        int y = std::clamp((j * frame.height) / 8 + frame.height / 16, 0, frame.height - 1);
        for (int i = 0; i < 8; ++i) {
            int x = std::clamp((i * frame.width) / 8 + frame.width / 16, 0, frame.width - 1);
            sig[static_cast<size_t>(j * 8 + i)] = frame.at(x, y);
        }
    }
    return sig;
}

// 判断当前帧是否与上一帧几乎完全重复（64 点平均绝对差 < 0.5）
bool NccDetector::isDuplicateFrame(const Image& frame) {
    auto sig = sampleFrameSig64(frame);
    if (hasPrevSig_) {
        int sumDiff = 0;
        for (size_t k = 0; k < 64u; ++k) {
            sumDiff += std::abs(static_cast<int>(sig[k]) - static_cast<int>(prevSig_[k]));
        }
        if (static_cast<float>(sumDiff) / 64.0f < 0.5f) {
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
void NccDetector::verifyDcfAgainstInit(const Image& frame, const Rect& box,
                                       double& verifyHogInit, double& verifyNccInit) const {
    verifyHogInit = 0.0;
    verifyNccInit = 0.0;
    if (initTempl_.width <= 0 || initTempl_.height <= 0 || box.w <= 0 || box.h <= 0) return;

    Image tight = tt::detect::cropImage(frame, box);
    if (tight.width <= 0 || tight.height <= 0) return;

    // 1. 整框 HOG 仅与 0 号不可变 initHog_ 比对，严禁用 1..4 号动态槽位放行验身
    if (!initHog_.empty()) {
        std::vector<float> hog = tt::detect::computeHogDescriptor(tight, hogW_, hogH_);
        if (!hog.empty()) {
            verifyHogInit = tt::detect::centeredCosineSimilarity(hog, initHog_);
        }
    }

    // 2. 缩放到初始模板尺寸后取中央 70% 核心前景（各缩 15%），并允许 ±2px 步态抖动对齐
    Image resized = (tight.width == initTempl_.width && tight.height == initTempl_.height)
        ? std::move(tight) : tt::resizeBilinear(tight, initTempl_.width, initTempl_.height);
    if (resized.data.size() < static_cast<size_t>(initTempl_.width) * static_cast<size_t>(initTempl_.height)) return;

    const int dx = static_cast<int>(std::lround(initTempl_.width * 0.15));
    const int dy = static_cast<int>(std::lround(initTempl_.height * 0.15));
    const int cw = initTempl_.width - 2 * dx;
    const int ch = initTempl_.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);
    Image initGrad = tt::detect::computeGradMag(initTempl_);
    Image resGrad = tt::detect::computeGradMag(resized);
    Image coreInit = useCore ? tt::detect::cropImage(initTempl_, { dx, dy, cw, ch }) : initTempl_;
    Image coreInitGrad = useCore ? tt::detect::cropImage(initGrad, { dx, dy, cw, ch }) : initGrad;

    double bestNcc = -1.0;
    const int offsets[3] = { -2, 0, 2 };
    for (int oy : offsets) {
        for (int ox : offsets) {
            if (!useCore && (ox != 0 || oy != 0)) continue;
            int sx = useCore ? std::clamp(dx + ox, 0, initTempl_.width - cw) : 0;
            int sy = useCore ? std::clamp(dy + oy, 0, initTempl_.height - ch) : 0;
            Image cCur = useCore ? tt::detect::cropImage(resized, { sx, sy, cw, ch }) : resized;
            Image cCurGrad = useCore ? tt::detect::cropImage(resGrad, { sx, sy, cw, ch }) : resGrad;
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
void NccDetector::syncTrackState(const Image& frame, const Rect& box, int state) {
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

    // 首次锁定或重捕确认后，用确认框初始化高速 DCF 局部引擎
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
            prevSig_ = sampleFrameSig64(frame);
            hasPrevSig_ = true;
            lastFrameDup_ = false;
        }
        return;
    }

    // 非重复帧、验身通过、DCF 正常更新且远离四边 >= 6px 时，按新视角条件对齐存入 1..4 号槽位
    lostScanCount_ = 0;
    if (!lastDcfUpdated_ || verifyFailStreak_ > 0 || lastFrameDup_ || prototypes_.empty()) return;
    if (box.x < 6 || box.y < 6 ||
        static_cast<int64_t>(box.x) + box.w > static_cast<int64_t>(frame.width) - 6 ||
        static_cast<int64_t>(box.y) + box.h > static_cast<int64_t>(frame.height) - 6) {
        return;
    }
    Image patch = tt::detect::cropImage(frame, box);
    std::vector<float> hog = tt::detect::computeHogDescriptor(patch, hogW_, hogH_);
    if (hog.empty()) return;

    double simInit = tt::detect::centeredCosineSimilarity(hog, prototypes_[0].hog);
    double maxSim = bestPrototypeHogSim(hog);
    if (simInit >= 0.20 && maxSim < 0.85) {
        // 对齐缩放到初始模板尺寸，确保后续金字塔尺度范围严格一致
        Image aligned = (patch.width == initTempl_.width && patch.height == initTempl_.height)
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
    const Image& target = usingInitCoarse_ ? prototypes_[0].templ : prototypes_[latestProtoSlot_].templ;
    if (target.width == initTempl_.width && target.height == initTempl_.height &&
        target.data.size() >= static_cast<size_t>(target.width) * static_cast<size_t>(target.height)) {
        rawTempl_ = target;
        rebuildScalesFromRaw();
    }
}

// 局部双引擎高速分支：DCF/DSST 帧间追踪 + 重复帧跳过 + 出画退出 + LCT 周期 HOG 验身
std::vector<BBox> NccDetector::detectWithDcf(const Image& frame) {
    if (isDuplicateFrame(frame)) {
        lastFrameDup_ = true;
        ++dupSkipCount_;
        if (lastDcfBox_.w > 0 && lastDcfBox_.h > 0) {
            return { BBox{ lastDcfBox_, lastDcfScore_ } };
        }
        return {};
    }
    lastFrameDup_ = false;

    DcfOutput dcfRes = dcf_.update(frame);
    if (!dcfRes.valid || dcfRes.box.w <= 0 || dcfRes.box.h <= 0) {
        lastDcfUpdated_ = false;
        return {};
    }
    ++dcfStep_;

    // 出画硬退出：中心越界或裁切后宽高不足原框 60% 时直接给低分退回 LOST
    Rect clipped = tt::detect::clampRect(dcfRes.box, frame.width, frame.height);
    bool centerOob = (dcfRes.cx < 0.0f || dcfRes.cx >= static_cast<float>(frame.width) ||
                      dcfRes.cy < 0.0f || dcfRes.cy >= static_cast<float>(frame.height));
    bool clippedSmall = (static_cast<double>(clipped.w) < dcfRes.box.w * 0.60 ||
                         static_cast<double>(clipped.h) < dcfRes.box.h * 0.60);
    if (centerOob || clippedSmall || clipped.w <= 0 || clipped.h <= 0) {
        lastDcfUpdated_ = false;
        lastDcfBox_ = clipped;
        lastDcfScore_ = 0.15;
        return (clipped.w > 0 && clipped.h > 0) ? std::vector<BBox>{ BBox{ clipped, 0.15 } } : std::vector<BBox>{};
    }

    // 仅锚定 0 号原始模板每 3 帧或冻结时验身，维护独立连续失败计数
    if (dcfStep_ % 3 == 0 || !dcfRes.updated) {
        verifyDcfAgainstInit(frame, clipped, lastVerifyHog_, lastVerifyNcc_);
        // 实测随机背景中央 70% 灰度相关中位数≈0.13（无区分力），故以 HOG 为主判据、NCC 仅辅助极低分兜底
        bool verifyFailed = (lastVerifyHog_ < 0.06) || (lastVerifyHog_ < 0.10 && lastVerifyNcc_ < 0.08);
        // 垂直自相似柱状物验身兜底：命中时计为一次验身失败，防止漂移吸附到门框/柱体
        if (isVerticalPillarLike(frame, clipped)) {
            verifyFailed = true;
        }
        verifyFailStreak_ = verifyFailed ? (verifyFailStreak_ + 1) : 0;
    }

    // 独立一票否决：连续 2 次验身失败时无视高 APCE 直接返回 0.20 强制切回 LOST
    freezeStreak_ = dcfRes.updated ? 0 : (freezeStreak_ + 1);
    if (verifyFailStreak_ >= 2 || freezeStreak_ >= 4 || (!dcfRes.updated && lastVerifyHog_ < 0.12)) {
        lastDcfUpdated_ = false;
        lastDcfBox_ = clipped;
        lastDcfScore_ = (verifyFailStreak_ >= 2) ? 0.20 : 0.18;
        return { BBox{ clipped, lastDcfScore_ } };
    }

    // 按 peak/APCE 质量映射分数；verifyFailStreak_==1 期间全帧压顶 <=0.50 且禁写原型，杜绝 0.50->0.92 回弹
    double qPeak = std::clamp((static_cast<double>(dcfRes.peakVal) - 0.15) / 0.65, 0.0, 1.0);
    double qApce = std::clamp((static_cast<double>(dcfRes.apce) - 6.0) / 34.0, 0.0, 1.0);
    double q = 0.55 * qPeak + 0.45 * qApce;
    double score = 0.42 + 0.13 * q;
    if (verifyFailStreak_ >= 1) {
        score = std::min(0.50, 0.42 + 0.08 * q);
        lastDcfUpdated_ = false;
    } else if (dcfRes.updated) {
        score = 0.70 + 0.25 * q;
        lastDcfUpdated_ = true;
    } else {
        lastDcfUpdated_ = false;
    }

    lastDcfBox_ = clipped;
    lastDcfScore_ = score;
    return { BBox{ clipped, score } };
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
double NccDetector::computeCenterAnchorCorr(const Image& a, const Image& b) {
    const int dx = static_cast<int>(std::lround(a.width * 0.20));
    const int dy = static_cast<int>(std::lround(a.height * 0.20));
    const int cw = a.width - 2 * dx;
    const int ch = a.height - 2 * dy;
    const bool useCore = (cw >= 4 && ch >= 4);

    Image coreA = useCore ? tt::detect::cropImage(a, { dx, dy, cw, ch }) : a;
    Image coreB = useCore ? tt::detect::cropImage(b, { dx, dy, cw, ch }) : b;

    double acGray = znccPatch(coreA, coreB);
    bool gradValid = false;
    double acGrad = znccPatch(tt::detect::computeGradMag(coreA),
                              tt::detect::computeGradMag(coreB), &gradValid);
    return gradValid ? std::max(acGray, acGrad) : acGray;
}

bool NccDetector::updateTemplate(const Image& frame, const Rect& box, double alpha, double beta, bool saveSnapshot) {
    if (rawTempl_.width <= 0 || rawTempl_.height <= 0 || rawTempl_.data.size() < static_cast<size_t>(rawTempl_.width) * rawTempl_.height ||
        initTempl_.width <= 0 || initTempl_.height <= 0 || initTempl_.data.size() < static_cast<size_t>(initTempl_.width) * initTempl_.height ||
        frame.width <= 0 || frame.height <= 0 || frame.data.size() < static_cast<size_t>(frame.width) * frame.height ||
        rawTempl_.width != initTempl_.width || rawTempl_.height != initTempl_.height) {
        return false;
    }
    if (box.w <= 0 || box.h <= 0) return false;
    if (alpha <= 0.0 || beta < 0.0 || alpha + beta >= 1.0) return false;

    // 护栏 1：贴边禁更，避免半截出画目标污染模板
    if (box.x <= 4 || box.y <= 4 ||
        static_cast<int64_t>(box.x) + box.w >= static_cast<int64_t>(frame.width) - 4 ||
        static_cast<int64_t>(box.y) + box.h >= static_cast<int64_t>(frame.height) - 4) {
        return false;
    }
    // 护栏 2：缩框禁更，防止遮挡导致框异常缩小时学入残缺外观
    if (static_cast<double>(box.w) < rawTempl_.width * 0.70 ||
        static_cast<double>(box.h) < rawTempl_.height * 0.70) {
        return false;
    }

    const size_t total = static_cast<size_t>(rawTempl_.width) * static_cast<size_t>(rawTempl_.height);
    double wCurr = 1.0 - alpha - beta;
    Image patch = tt::detect::cropImage(frame, box);
    if (patch.width < cfg_.minTemplateDim || patch.height < cfg_.minTemplateDim) return false;

    Image resized = (patch.width != rawTempl_.width || patch.height != rawTempl_.height)
        ? tt::resizeBilinear(patch, rawTempl_.width, rawTempl_.height)
        : std::move(patch);
    if (resized.data.size() < total) return false;

    // 护栏 3：中央 60% 核心区双特征锚点校验，抗背景变化同时拒绝漂移与纯噪声
    double centerAnchor = computeCenterAnchorCorr(resized, initTempl_);
    if (centerAnchor < 0.30) {
        return false;
    }
    // 护栏 4：去均值 HOG 锚点校验（主门槛 0.18；中心锚定与当前模板 HOG 均高连续时容忍至 0.10 以兼容大幅渐变）
    if (!initHog_.empty()) {
        std::vector<float> curHog = tt::detect::computeHogDescriptor(resized, hogW_, hogH_);
        double hogAnchor = tt::detect::centeredCosineSimilarity(curHog, initHog_);
        double hogRaw = rawHog_.empty() ? hogAnchor : tt::detect::centeredCosineSimilarity(curHog, rawHog_);
        if (hogAnchor < 0.10 || (hogAnchor < 0.18 && (centerAnchor < 0.38 || hogRaw < 0.55))) {
            return false;
        }
    }

    // 逐像素做三元 EMA 融合，保持初始模板稳态保底权重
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
double NccDetector::znccPatch(const Image& a, const Image& b, bool* valid) {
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
double NccDetector::nccPartTrimmed(const Image& frame,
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
    const Rect parts[4] = {
        { 0,  0,  hw,            hh },
        { hw, 0,  pt.width - hw, hh },
        { 0,  hh, hw,            pt.height - hh },
        { hw, hh, pt.width - hw, pt.height - hh }
    };

    double sumScore = 0.0;
    double minScore = 2.0;
    for (int p = 0; p < 4; ++p) {
        const Rect& q = parts[p];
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
double NccDetector::rescoreCandidate(const Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    const Image& templGrad,
    int x, int y, double sGray) const {
    // 1. 在候选小窗上计算梯度幅值并求梯度 ZNCC
    Image winPatch = tt::detect::cropImage(frame, { x, y, pt.width, pt.height });
    Image winGrad = tt::detect::computeGradMag(winPatch);
    bool gradValid = false;
    double sGrad = znccPatch(templGrad, winGrad, &gradValid);

    // 2. 融合灰度分与梯度分
    double fused = fuseGrayGrad(sGray, sGrad, gradValid);

    // 3. 全局融合分处于中低置信区间时结合 2x2 截断分抗遮挡，高置信（>=0.90）无遮挡直接跳过提速
    if (pt.width >= 32 && pt.height >= 32 && fused >= 0.15 && fused < 0.90) {
        double partScore = nccPartTrimmed(frame, integral, pt, x, y);
        if (fused >= 0.25 || partScore >= 0.60) {
            fused = std::max(fused, 0.25 * fused + 0.75 * partScore);
        }
    }
    return fused;
}

// 计算 BGR 区域内 8x8 归一化 RG 色度直方图（过滤暗区像素防黑色衣物/阴影色度噪声）
bool NccDetector::computeRgHist(const unsigned char* bgr, int imgW, int imgH, int stride,
                                const Rect& rect, std::array<float, 64>& hist) {
    hist.fill(0.0f);
    if (!bgr || imgW <= 0 || imgH <= 0 || stride < imgW * 3) return false;
    Rect box = tt::detect::clampRect(rect, imgW, imgH);
    if (box.w <= 0 || box.h <= 0) return false;

    int validCount = 0;
    const int total = box.w * box.h;
    for (int y = box.y; y < box.y + box.h; ++y) {
        const unsigned char* row = bgr + static_cast<size_t>(y) * static_cast<size_t>(stride);
        for (int x = box.x; x < box.x + box.w; ++x) {
            const unsigned char* px = row + static_cast<size_t>(x) * 3u;
            const int sum = static_cast<int>(px[0]) + static_cast<int>(px[1]) + static_cast<int>(px[2]);
            if (sum < 36) continue;
            const float invDenom = 1.0f / static_cast<float>(sum + 1);
            const int br = std::clamp(static_cast<int>(static_cast<float>(px[2]) * invDenom * 8.0f), 0, 7);
            const int bg = std::clamp(static_cast<int>(static_cast<float>(px[1]) * invDenom * 8.0f), 0, 7);
            hist[static_cast<size_t>(br * 8 + bg)] += 1.0f;
            ++validCount;
        }
    }
    if (static_cast<float>(validCount) < 0.15f * static_cast<float>(total)) {
        hist.fill(0.0f);
        return false;
    }
    const float invValid = 1.0f / static_cast<float>(validCount);
    for (float& v : hist) v *= invValid;
    return true;
}

// 计算两个归一化 64-bin 直方图的 Bhattacharyya 系数（[0, 1]）
float NccDetector::bhattacharyyaCoeff(const std::array<float, 64>& a, const std::array<float, 64>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < 64u; ++i) {
        sum += std::sqrt(static_cast<double>(a[i]) * static_cast<double>(b[i]));
    }
    return static_cast<float>(std::clamp(sum, 0.0, 1.0));
}

// 登记目标 3 通道 BGR 色度模板（高瘦目标自动上下二分块统计）
void NccDetector::setColorTemplate(const unsigned char* bgr, int width, int height, int stride) {
    hasColorTempl_ = false;
    colorTemplSplit_ = false;
    colorTemplTopValid_ = false;
    colorTemplBotValid_ = false;
    colorTemplHistTop_.fill(0.0f);
    colorTemplHistBot_.fill(0.0f);
    if (!bgr || width <= 0 || height <= 0) return;

    const int rowStride = (stride > 0) ? stride : (width * 3);
    if (rowStride < width * 3) return;

    colorTemplSplit_ = (static_cast<float>(height) >= 1.5f * static_cast<float>(width) && height >= 2);
    if (colorTemplSplit_) {
        const int mid = height / 2;
        colorTemplTopValid_ = computeRgHist(bgr, width, height, rowStride, { 0, 0, width, mid }, colorTemplHistTop_);
        colorTemplBotValid_ = computeRgHist(bgr, width, height, rowStride, { 0, mid, width, height - mid }, colorTemplHistBot_);
    } else {
        colorTemplTopValid_ = computeRgHist(bgr, width, height, rowStride, { 0, 0, width, height }, colorTemplHistTop_);
    }
    hasColorTempl_ = true;
}

// 设置当前帧 3 通道 BGR 缓冲指针（零拷贝视图，仅当尺寸与 detect() 输入匹配时生效）
void NccDetector::setColorFrame(const unsigned char* bgr, int width, int height, int stride) {
    if (!bgr || width <= 0 || height <= 0) {
        clearColorFrame();
        return;
    }
    const int rowStride = (stride > 0) ? stride : (width * 3);
    if (rowStride < width * 3) {
        clearColorFrame();
        return;
    }
    colorFramePtr_ = bgr;
    colorFrameW_ = width;
    colorFrameH_ = height;
    colorFrameStride_ = rowStride;
}

void NccDetector::clearColorFrame() {
    colorFramePtr_ = nullptr;
    colorFrameW_ = 0;
    colorFrameH_ = 0;
    colorFrameStride_ = 0;
}

// 计算候选框与目标色度模板的相似度；未启用色度侧信道时返回 -1.0f
float NccDetector::computeColorSimilarity(const Rect& frameBox, int frameW, int frameH) const {
    if (!hasColorTempl_ || !colorFramePtr_ ||
        colorFrameW_ != frameW || colorFrameH_ != frameH || colorFrameStride_ < frameW * 3) {
        return -1.0f;
    }
    Rect box = tt::detect::clampRect(frameBox, frameW, frameH);
    if (box.w <= 0 || box.h <= 0) return 0.5f;

    if (colorTemplSplit_ && box.h >= 2) {
        const int mid = box.h / 2;
        std::array<float, 64> hTop{}, hBot{};
        bool topOk = computeRgHist(colorFramePtr_, colorFrameW_, colorFrameH_, colorFrameStride_,
                                   { box.x, box.y, box.w, mid }, hTop);
        bool botOk = computeRgHist(colorFramePtr_, colorFrameW_, colorFrameH_, colorFrameStride_,
                                   { box.x, box.y + mid, box.w, box.h - mid }, hBot);
        float sTop = (colorTemplTopValid_ && topOk) ? bhattacharyyaCoeff(colorTemplHistTop_, hTop) : 0.5f;
        float sBot = (colorTemplBotValid_ && botOk) ? bhattacharyyaCoeff(colorTemplHistBot_, hBot) : 0.5f;
        return 0.5f * (sTop + sBot);
    }

    std::array<float, 64> hAll{};
    bool ok = computeRgHist(colorFramePtr_, colorFrameW_, colorFrameH_, colorFrameStride_, box, hAll);
    return (colorTemplTopValid_ && ok) ? bhattacharyyaCoeff(colorTemplHistTop_, hAll) : 0.5f;
}

// 垂直自相似性检测：识别上下无限延展的柱子/门框，并带纯色背景防误杀护栏
bool NccDetector::isVerticalPillarLike(const Image& frame, const Rect& rect) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return false;
    }
    if (rect.w < 8 || rect.h < 16 || static_cast<float>(rect.h) < 1.5f * static_cast<float>(rect.w)) {
        return false;
    }
    if (rect.x < 0 || rect.y < 0 || rect.x + rect.w > frame.width || rect.y + rect.h > frame.height) {
        return false;
    }

    const int stripH = std::max(4, rect.h / 4);
    auto stripCorr = [&](int yIn, int yExt) -> float {
        std::vector<float> pIn(static_cast<size_t>(rect.w), 0.0f);
        std::vector<float> pExt(static_cast<size_t>(rect.w), 0.0f);
        const float invH = 1.0f / static_cast<float>(stripH);
        for (int dy = 0; dy < stripH; ++dy) {
            const unsigned char* rIn = &frame.data[static_cast<size_t>(yIn + dy) * static_cast<size_t>(frame.width) + rect.x];
            const unsigned char* rExt = &frame.data[static_cast<size_t>(yExt + dy) * static_cast<size_t>(frame.width) + rect.x];
            for (int dx = 0; dx < rect.w; ++dx) {
                pIn[static_cast<size_t>(dx)] += static_cast<float>(rIn[dx]);
                pExt[static_cast<size_t>(dx)] += static_cast<float>(rExt[dx]);
            }
        }
        float mIn = 0.0f, mExt = 0.0f;
        for (int dx = 0; dx < rect.w; ++dx) {
            pIn[static_cast<size_t>(dx)] *= invH;
            pExt[static_cast<size_t>(dx)] *= invH;
            mIn += pIn[static_cast<size_t>(dx)];
            mExt += pExt[static_cast<size_t>(dx)];
        }
        mIn /= static_cast<float>(rect.w);
        mExt /= static_cast<float>(rect.w);

        double vIn = 0.0, vExt = 0.0, cov = 0.0;
        for (int dx = 0; dx < rect.w; ++dx) {
            double di = static_cast<double>(pIn[static_cast<size_t>(dx)] - mIn);
            double de = static_cast<double>(pExt[static_cast<size_t>(dx)] - mExt);
            vIn += di * di;
            vExt += de * de;
            cov += di * de;
        }
        const float stdIn = static_cast<float>(std::sqrt(vIn / static_cast<double>(rect.w)));
        const float stdExt = static_cast<float>(std::sqrt(vExt / static_cast<double>(rect.w)));
        // 纯色/低纹理背景护栏：避免把纯色背景或头顶空白误判成柱子
        if (stdIn < 6.0f || stdExt < std::max(8.0f, 0.45f * stdIn)) {
            return 0.0f;
        }
        const double denom = std::sqrt(vIn * vExt);
        return (denom > 1e-9) ? static_cast<float>(std::clamp(cov / denom, -1.0, 1.0)) : 0.0f;
    };

    const bool topInBounds = (rect.y - stripH >= 0);
    const bool botInBounds = (rect.y + rect.h + stripH <= frame.height);
    const float corrTop = topInBounds ? stripCorr(rect.y, rect.y - stripH) : 0.0f;
    const float corrBot = botInBounds ? stripCorr(rect.y + rect.h - stripH, rect.y + rect.h) : 0.0f;
    if (topInBounds && botInBounds) return std::min(corrTop, corrBot) > 0.85f;
    if (topInBounds) return corrTop > 0.90f;
    if (botInBounds) return corrBot > 0.90f;
    return false;
}

// 仅对底层细尺度少量候选框做去均值 HOG 压制、全图梯度底线、柱体惩罚与有界色度软重排
void NccDetector::rerankWithHog(const Image& baseImg, const Rect& region,
                                int frameW, int frameH, bool isFullScan,
                                std::vector<BBox>& candidates,
                                std::vector<BBox>* diagAllRanked) const {
    if (candidates.empty() || (rawHog_.empty() && prototypes_.empty())) return;

    // 先按当前得分降序保留前 12 个候选，控制每帧精排耗时不影响 T5a/T5b 达标
    std::sort(candidates.begin(), candidates.end(),
        [](const BBox& a, const BBox& b) { return a.score > b.score; });
    if (candidates.size() > 12u) {
        candidates.resize(12u);
    }

    struct RankedBox { BBox box; double rankKey; };
    std::vector<RankedBox> kept;
    std::vector<RankedBox> diagAll;
    kept.reserve(candidates.size());
    if (diagAllRanked) diagAll.reserve(candidates.size());
    for (auto b : candidates) {
        double sHog = 0.0;
        double score = b.score;
        Image patch = tt::detect::cropImage(baseImg, b.rect);
        std::vector<float> candHog = tt::detect::computeHogDescriptor(patch, hogW_, hogH_);
        if (!candHog.empty()) {
            // 与多视角原型库（最多 5 个原型）及当前模板取最高去均值 HOG 相关
            sHog = bestPrototypeHogSim(candHog);
            // 低 HOG 相关性（< 0.20）按比例压分，>= 0.20 保持原分不抬高
            if (sHog < 0.20) {
                double factor = (sHog <= 0.0) ? 0.45 : std::clamp(0.45 + 0.55 * (sHog / 0.20), 0.45, 1.0);
                score *= factor;
            }
            // 极小尺度候选额外校验轮廓一致性（< 0.30），压制最小尺度虚空假高分
            if (std::min(b.rect.w, b.rect.h) < 20 && sHog < 0.30) {
                score *= 0.88;
            }
        }
        if (isFullScan && patch.width > 0 && patch.height > 0) {
            // 1. 梯度底线门控：无结构纯白/平滑块 gradNcc < 0.15 时压分至 [0.65, 1.0]
            if (rawGradValid_) {
                Image resized = (patch.width == rawTempl_.width && patch.height == rawTempl_.height)
                    ? patch : tt::resizeBilinear(patch, rawTempl_.width, rawTempl_.height);
                double gradNcc = znccPatch(tt::detect::computeGradMag(resized), rawGrad_);
                if (gradNcc < 0.15) {
                    score *= std::clamp(0.65 + 0.35 * (gradNcc / 0.15), 0.65, 1.0);
                }
            }
            // 2. 垂直自相似性惩罚：抑制上下延展的墙柱/门框假阳性
            if (isVerticalPillarLike(baseImg, b.rect)) {
                score *= 0.72;
            }
            // 3. Staple 严格有界色度软重排（仅 BGR 侧信道有效时生效，乘子锁死 [0.90, 1.08]）
            const Rect fullBox{ b.rect.x + region.x, b.rect.y + region.y, b.rect.w, b.rect.h };
            const float chromaSim = computeColorSimilarity(fullBox, frameW, frameH);
            if (chromaSim >= 0.0f) {
                score = std::min(0.99, score * (0.90 + 0.18 * static_cast<double>(chromaSim)));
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
void NccDetector::recordFullScanDiag(const Image& baseImg, const Rect& region,
                                     int frameW, int frameH,
                                     const std::vector<BBox>& diagRanked,
                                     const std::vector<Candidate>& coarseCands) const {
    std::vector<BBox> pool = diagRanked;
    // 补充未进入 fine 的其余粗候选做同样精排，便于诊断低分/次峰分布
    std::vector<BBox> extraPool;
    for (const auto& c : coarseCands) {
        bool dup = false;
        for (const auto& existing : pool) {
            if (tt::detect::computeIoU(c.box.rect, existing.rect) > cfg_.nmsIoU) { dup = true; break; }
        }
        if (!dup) extraPool.push_back(c.box);
    }
    if (!extraPool.empty()) {
        std::vector<BBox> extraRanked;
        rerankWithHog(baseImg, region, frameW, frameH, true, extraPool, &extraRanked);
        pool.insert(pool.end(), extraRanked.begin(), extraRanked.end());
    }

    std::vector<BBox> dedup = tt::detect::nms(std::move(pool), cfg_.nmsIoU);
    if (dedup.size() > 5u) dedup.resize(5u);

    lastFullScanDiag_.clear();
    lastFullScanDiag_.reserve(dedup.size());
    for (const auto& b : dedup) {
        Image tight = tt::detect::cropImage(baseImg, b.rect);
        if (tight.width <= 0 || tight.height <= 0) continue;
        Image resized = (tight.width == rawTempl_.width && tight.height == rawTempl_.height)
            ? tight : tt::resizeBilinear(tight, rawTempl_.width, rawTempl_.height);
        std::vector<float> candHog = tt::detect::computeHogDescriptor(tight, hogW_, hogH_);

        DiagCand dc;
        dc.box = BBox{ { b.rect.x + region.x, b.rect.y + region.y, b.rect.w, b.rect.h }, b.score };
        dc.grayNcc = static_cast<float>(znccPatch(resized, rawTempl_));
        dc.gradNcc = static_cast<float>(znccPatch(tt::detect::computeGradMag(resized), rawGrad_));
        dc.hogSim = static_cast<float>(bestPrototypeHogSim(candHog));
        dc.gyRatio = computeGyRatio(tight);
        dc.chromaSim = computeColorSimilarity(dc.box.rect, frameW, frameH);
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
    const Image& topImg, double coarseThr, bool largeRoi, bool isFullFrame) const {
    integral_.build(topImg);
    if (integral_.empty()) return {};

    const int top = pyramidLevels_ - 1;
    const Rect topRegion{ 0, 0, topImg.width, topImg.height };
    std::vector<Candidate> cands;
    for (size_t i = 0; i < coarseScales_.size(); ++i) {
        // 大模板低尺度（0.35/0.42）仅在全图搜索启用，避免局部搜索增加开销
        if (!isFullFrame && coarseScales_[i].scale < cfg_.minScale - 1e-9) continue;
        if (static_cast<size_t>(top) >= coarseScales_[i].levels.size()) continue;
        const PreparedTemplate& pt = coarseScales_[i].levels[top];
        const bool isExtraLow = (coarseScales_[i].scale < cfg_.minScale - 1e-9);
        int stride = 1;
        if (largeRoi && isExtraLow && static_cast<int64_t>(topImg.width) * topImg.height >= 30000) {
            stride = 3;
        } else if (largeRoi && pt.width >= 12 && pt.height >= 12) {
            stride = 2;
        }
        std::vector<BBox> hits = matchSingleScale(topImg, integral_, pt, topRegion, coarseThr, stride);
        for (const auto& h : hits) {
            cands.push_back(Candidate{ h, i, false, false });
        }
    }
    return filterCoarseCandidates(std::move(cands), 0.75);
}

// 顶层梯度幅值兜底粗扫：仅在灰度粗扫失利或局部低分时触发，应对反色/强变色目标
std::vector<NccDetector::Candidate> NccDetector::coarseScanTopGrad(
    const Image& topImg, bool largeRoi, bool isFullFrame) const {
    Image topGradImg = tt::detect::computeGradMag(topImg);
    gradIntegral_.build(topGradImg);
    if (gradIntegral_.empty()) return {};

    const int top = pyramidLevels_ - 1;
    const Rect topRegion{ 0, 0, topImg.width, topImg.height };
    const double gradThr = std::max(0.55, cfg_.scoreThreshold);
    std::vector<Candidate> cands;

    for (size_t i = 0; i < coarseScales_.size(); ++i) {
        if (!isFullFrame && coarseScales_[i].scale < cfg_.minScale - 1e-9) continue;
        const PreparedTemplate& gpt = coarseScales_[i].topGrad;
        if (gpt.devSq <= 1e-9 || static_cast<size_t>(top) >= coarseScales_[i].levels.size()) continue;
        const PreparedTemplate& origPt = coarseScales_[i].levels[top];
        int inset = (origPt.width - gpt.width) / 2;
        const bool isExtraLow = (coarseScales_[i].scale < cfg_.minScale - 1e-9);
        const bool stride2 = largeRoi &&
            ((gpt.width >= 12 && gpt.height >= 12) ||
             (isExtraLow && static_cast<int64_t>(topImg.width) * topImg.height >= 30000));
        int stride = stride2 ? 2 : 1;
        std::vector<BBox> hits = matchSingleScale(topGradImg, gradIntegral_, gpt, topRegion, gradThr, stride);
        for (auto& h : hits) {
            h.rect.x = std::clamp(h.rect.x - inset, 0, std::max(0, topImg.width - origPt.width));
            h.rect.y = std::clamp(h.rect.y - inset, 0, std::max(0, topImg.height - origPt.height));
            h.rect.w = origPt.width;
            h.rect.h = origPt.height;
            cands.push_back(Candidate{ h, i, true, false });
        }
    }
    // 梯度边缘对尺度敏感，不做跨尺度紧 NMS，直接按分排序保留 Top-K 尺度候选
    std::sort(cands.begin(), cands.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    if (cfg_.topKCoarse > 0 && cands.size() > static_cast<size_t>(cfg_.topKCoarse)) {
        cands.resize(static_cast<size_t>(cfg_.topKCoarse));
    }
    return cands;
}

// 局部 2x2 分块截断兜底搜索：应对严重局部遮挡导致全局 1x1 灰度分跌破粗扫门限的场景
std::vector<NccDetector::Candidate> NccDetector::searchPartFallback(
    const std::vector<Image>& framePyr) const {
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
    const Image& imgLvl = framePyr[static_cast<size_t>(lvl)];
    if (imgLvl.width < ptLvl.width || imgLvl.height < ptLvl.height) return {};

    // 在中层（或底层）按步长 2 扫描 2x2 分块截断分，找最优遮挡恢复位置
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

    // 映射回第 0 层并在 ±3 邻域内精修分块截断分，再用统一融合公式重打分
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
    return { Candidate{ BBox{ { fx, fy, pt0.width, pt0.height }, score }, baseIdx, false, true } };
}

// 在局部窗口上用内缩 2px 梯度模板做匹配（避免目标外边界反色阶跃干扰）
std::vector<BBox> NccDetector::matchGradLocal(const Image& frame,
    const Image& templGrad, const Rect& region, double scale, double threshold) const {
    const int tw = templGrad.width;
    const int th = templGrad.height;
    Image localGrad = tt::detect::computeGradMag(tt::detect::cropImage(frame, region));
    int inset = (tw >= 12 && th >= 12) ? 2 : 0;
    Image innerTGrad = (inset > 0)
        ? tt::detect::cropImage(templGrad, { inset, inset, tw - 2 * inset, th - 2 * inset })
        : templGrad;
    PreparedTemplate gradPt = prepareTemplate(innerTGrad, scale);
    gradIntegral_.build(localGrad);
    if (gradIntegral_.empty() || gradPt.devSq <= 1e-9) return {};

    std::vector<BBox> hits = matchSingleScale(localGrad, gradIntegral_, gradPt,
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
    const std::vector<Image>& framePyr,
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
            Rect localRegion = tt::detect::clampRect(
                { c.box.rect.x * 2 - r, c.box.rect.y * 2 - r, pt.width + 2 * r, pt.height + 2 * r },
                framePyr[lvl].width, framePyr[lvl].height);

            std::vector<BBox> hits = !c.fromGrad
                ? matchSingleScale(framePyr[lvl], integral_, pt, localRegion, coarseThr, 1)
                : matchGradLocal(framePyr[lvl], tt::detect::computeGradMag(pt.templ),
                    localRegion, pt.scale, std::max(0.45, cfg_.scoreThreshold));
            if (hits.empty()) continue;
            BBox bestHit = *std::max_element(hits.begin(), hits.end(),
                [](const BBox& a, const BBox& b) { return a.score < b.score; });
            nextCandidates.push_back(Candidate{ bestHit, c.scaleIdx, c.fromGrad, c.fromPart });
        }
        if (nextCandidates.empty()) return {};
        curCandidates = std::move(nextCandidates);
    }

    // 到达第 0 层后重打分：高置信灰度匹配仅重打第 1 名提速，低置信时全量融合+分块重打分抗遮挡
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
        Image templGrad = tt::detect::computeGradMag(pt.templ);
        c.box.score = rescoreCandidate(framePyr[0], integral_, pt, templGrad, c.box.rect.x, c.box.rect.y, sGray);
    }
    return curCandidates;
}

// 底层细尺度精修（步长 0.01），对最终候选做灰度+梯度融合及 2x2 分块截断重打分
std::vector<BBox> NccDetector::refineFineScales(const Image& baseImg, const Candidate& bestCand, bool largeRoi) const {
    const int cx = bestCand.box.rect.x + bestCand.box.rect.w / 2;
    const int cy = bestCand.box.rect.y + bestCand.box.rect.h / 2;
    const double bestScale = coarseScales_[bestCand.scaleIdx].scale;
    const double halfSpan = largeRoi
        ? std::max(0.0, cfg_.coarseScaleStep)
        : std::max(0.0, cfg_.coarseScaleStep - cfg_.fineScaleStep);
    // 若粗扫命中 0.35/0.42 扩展低尺度，允许细尺度围绕 bestScale 向下精修（仍受 minTemplateDim 保护）
    const double minAllowedScale = (bestScale < cfg_.minScale)
        ? std::max(0.30, bestScale - halfSpan)
        : cfg_.minScale;
    const double sMin = std::max(minAllowedScale, bestScale - halfSpan);
    const double sMax = std::min(cfg_.maxScale, bestScale + halfSpan);
    const double preThr = std::min(cfg_.scoreThreshold, 0.30);
    const int pad = 6;

    std::vector<BBox> finalCandidates;
    for (double s = sMin; s <= sMax + 1e-9; s += cfg_.fineScaleStep) {
        int nw = static_cast<int>(std::round(rawTempl_.width * s));
        int nh = static_cast<int>(std::round(rawTempl_.height * s));
        if (nw < cfg_.minTemplateDim || nh < cfg_.minTemplateDim) continue;

        Image scaled = (nw == rawTempl_.width && nh == rawTempl_.height)
            ? rawTempl_ : tt::resizeBilinear(rawTempl_, nw, nh);
        PreparedTemplate finePt = prepareTemplate(scaled, s);
        if (finePt.devSq <= 1e-9) continue;

        Rect fineRegion = tt::detect::clampRect(
            { cx - nw / 2 - pad, cy - nh / 2 - pad, nw + 2 * pad, nh + 2 * pad },
            baseImg.width, baseImg.height);

        Image templGrad;
        std::vector<BBox> mss;
        if (bestCand.fromGrad) {
            templGrad = tt::detect::computeGradMag(scaled);
            mss = matchGradLocal(baseImg, templGrad, fineRegion, s, std::max(0.45, cfg_.scoreThreshold));
        } else if (bestCand.fromPart) {
            // 遮挡恢复候选直接按对齐中心评估，避免被全局灰度初筛漏掉
            int fx0 = std::clamp(cx - nw / 2, 0, std::max(0, baseImg.width - nw));
            int fy0 = std::clamp(cy - nh / 2, 0, std::max(0, baseImg.height - nh));
            if (fx0 + nw <= baseImg.width && fy0 + nh <= baseImg.height) {
                mss.push_back(BBox{ { fx0, fy0, nw, nh }, nccAt(baseImg, integral_, finePt, fx0, fy0) });
            }
        } else {
            mss = matchSingleScale(baseImg, integral_, finePt, fineRegion, preThr, 1);
        }
        if (mss.empty()) continue;

        // 极高灰度相关（>=0.96）无需重复计算模板/窗口梯度，其余候选惰性计算模板梯度并做双特征重打分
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

std::vector<BBox> NccDetector::detect(const Image& frame, const Rect& searchRegion) {
    if (diagEnabled_) lastFullScanDiag_.clear();
    if (coarseScales_.empty()) return {};
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return {};
    }

    Rect region = tt::detect::clampRect(searchRegion, frame.width, frame.height);
    if (region.w <= 0 || region.h <= 0) return {};

    // 全图搜索时零拷贝复用 frame，局部搜索时裁出小图 roi
    const bool isFullFrame = (region.x == 0 && region.y == 0 &&
        region.w == frame.width && region.h == frame.height);
    // 已激活 DCF 且为局部搜索区时，直接走 1ms 高速双引擎局部路径
    if (dcfActive_ && !isFullFrame) {
        return detectWithDcf(frame);
    }
    // LOST 全图重捕时按 15 帧周期在 0 号初始模板与最新多视角原型间轮换粗扫
    if (!dcfActive_ && isFullFrame) {
        maybeRotateLostCoarseTemplate();
    }
    Image cropped;
    const Image& roi = isFullFrame ? frame : (cropped = tt::detect::cropImage(frame, region));

    std::vector<Image> framePyr = tt::detect::buildPyramid(roi, pyramidLevels_, 1);
    if (framePyr.empty()) return {};

    // 1. 顶层纯灰度粗扫 + 逐层精修（常规场景全速路径）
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

    // 2. 灰度未命中或局部低分时，先尝试梯度幅值兜底（抗反色/变色），再尝试 2x2 分块兜底（抗重度遮挡）
    // 全图大搜索区的梯度兜底较重，目标持续缺席时仅每 3 次全图扫描执行 1 次以守住全图 <= 50ms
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

    // 3. 确保第 0 层积分图有效，选出最优粗候选并执行底层细尺度精修
    if (integral_.width() != framePyr[0].width || integral_.height() != framePyr[0].height) {
        integral_.build(framePyr[0]);
    }
    const Candidate& bestCand = *std::max_element(curCandidates.begin(), curCandidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score < b.box.score; });
    std::vector<BBox> finalCandidates = refineFineScales(framePyr[0], bestCand, largeRoi);

    // 补充最多 2 个空间不重叠的次优粗候选，供 HOG 细排后向 StubTracker 输出 Top-3
    std::sort(curCandidates.begin(), curCandidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    int extraAdded = 0;
    for (const auto& c : curCandidates) {
        if (!largeRoi || extraAdded >= 2 || c.box.score < cfg_.scoreThreshold) break;
        if (tt::detect::computeIoU(c.box.rect, bestCand.box.rect) <= cfg_.nmsIoU) {
            finalCandidates.push_back(c.box);
            ++extraAdded;
        }
    }
    // 对细尺度高度重叠候选先做 0.70 紧 NMS，避免对同一目标重复执行 HOG/梯度/色度精排
    finalCandidates = tt::detect::nms(std::move(finalCandidates), 0.70);
    std::vector<BBox> diagRanked;
    rerankWithHog(framePyr[0], region, frame.width, frame.height, isFullFrame,
                  finalCandidates, diagEnabled_ ? &diagRanked : nullptr);
    if (diagEnabled_ && !dcfActive_) {
        recordFullScanDiag(framePyr[0], region, frame.width, frame.height, diagRanked, curCandidates);
    }

    // 4. 从 roi 局部坐标还原到整帧坐标，NMS 后按分降序返回最多 Top-3 候选
    for (auto& b : finalCandidates) {
        b.rect.x += region.x;
        b.rect.y += region.y;
    }
    std::vector<BBox> out = tt::detect::nms(std::move(finalCandidates), cfg_.nmsIoU);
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

double NccDetector::nccAt(const Image& frame,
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

std::vector<BBox> NccDetector::matchSingleScale(const Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    const Rect& region,
    double threshold,
    int stride) const {
    std::vector<BBox> result;
    if (pt.width <= 0 || pt.height <= 0 || pt.devSq <= 1e-9) {
        return result;
    }
    int step = std::max(1, stride);
    int sw = region.w - pt.width + 1;
    int sh = region.h - pt.height + 1;
    if (sw <= 0 || sh <= 0) {
        return result;
    }

    // 复用 scoresBuf_ 缓冲，按步长网格计算响应并做 3x3 局部极大值筛选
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
                BBox box;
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
    // 同步重建当前工作模板的 HOG 与梯度幅值图，保证回滚/切换快照后特征一致
    rawHog_ = tt::detect::computeHogDescriptor(rawTempl_, hogW_, hogH_);
    rawGrad_ = tt::detect::computeGradMag(rawTempl_);
    rawGradValid_ = (prepareTemplate(rawGrad_, 1.0).devSq > 1e-9);
    // 按最小有效缩放尺寸确定金字塔层数，确保所有标准尺度都能建满 pyramidLevels_ 层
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
    // 大模板（短边 >= 36）在全图金字塔追加 0.35 / 0.42 两个低尺度以覆盖目标远行缩小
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
        Image scaled = (nw == rawTempl_.width && nh == rawTempl_.height) ? rawTempl_ : tt::resizeBilinear(rawTempl_, nw, nh);
        std::vector<Image> sPyr = tt::detect::buildPyramid(scaled, pyramidLevels_, minPyrDim);
        if (static_cast<int>(sPyr.size()) < pyramidLevels_) continue;
        CoarseScaleEntry entry;
        entry.scale = s;
        for (int l = 0; l < pyramidLevels_; ++l) {
            entry.levels.push_back(prepareTemplate(sPyr[static_cast<size_t>(l)], s));
        }
        // 预计算顶层内缩梯度幅值模板（裁掉 2px 边界避免反色目标外框阶跃干扰）
        Image topG = tt::detect::computeGradMag(sPyr.back());
        int inset = (topG.width >= 12 && topG.height >= 12) ? 2 : 0;
        Image innerTopG = (inset > 0)
            ? tt::detect::cropImage(topG, { inset, inset, topG.width - 2 * inset, topG.height - 2 * inset })
            : std::move(topG);
        entry.topGrad = prepareTemplate(innerTopG, s);
        if (!entry.levels.empty() && entry.levels[0].devSq > 1e-9) {
            coarseScales_.push_back(std::move(entry));
        }
    }
}
