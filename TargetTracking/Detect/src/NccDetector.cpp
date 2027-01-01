#include "NccDetector.h"
#include "LocalTrackGate.h"
#include "NccPyramid.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>

namespace {

// ==================== Helios-V12 V10 模板级人车双通道与全图重捕具名配置 ====================

struct TemplateClassifyCfg {
    int minDim = 8;
    float wideHwRatioMax = 1.20f;
    float compactHwRatioMax = 1.55f;
    double compactHvGradRatioMin = 0.98;
};

struct ScalePriorCfg {
    int shortLostMaxFrames = 20;
    int vehicleProtoClearFrame = 60;
    int fullFallbackPeriod = 3;
    float narrowScaleMinMul = 0.72f;
    float narrowScaleMaxMul = 1.38f;
    float softScaleMinMul = 0.65f;
    float softScaleMaxMul = 1.50f;
    float softOutOfRangePenalty = 0.93f;
};

struct ColorSpecReacqCfg {
    float minChromaConf = 0.35f;
    float sideGatePartCol = 0.78f;
    float sideGateMinBand = 0.65f;
    float sideGateContrast = 0.075f;
    float sideGateCScore = 0.72f;
    float sideGateZ0 = 0.48f;
    float sideGatePhi2d = 0.22f;
    float sideGateT0Anchor = 0.12f;
    float minPartCol = 0.80f;
    float minBand = 0.70f;
    float minContrast = 0.075f;
    float minCScore = 0.74f;
    float minZ0 = 0.50f;
    float minEffStruct = 0.28f;
    float minPhi2d = 0.24f;
    float minT0Anchor = 0.14f;

    // 90° 侧身重入强结构联合门（仅非车辆行人通道 + 干净 sideSnap_ + TBD >= 3 帧）
    float sideStrongMinStruct = 0.45f;
    float sideStrongMinPartCol = 0.80f;
    float sideStrongMinBand = 0.70f;
    float sideStrongMinContrast = 0.10f;
    float sideStrongMinCScore = 0.72f;
    float sideStrongMinZ0 = 0.46f;
    float sideStrongMinT0Anchor = 0.16f;
    float sideStrongMinPhi2d = 0.24f;
    int sideStrongMinTbdHits = 3;
};

struct ChannelProfile {
    // 粗轮廓高 ZNCC 但细粒度梯度脱节判定（车辆通道）
    bool enableCoarseSilhouetteGate;
    float coarseSilZnccMin;
    float coarseSilGradMax;
    float coarseSilDiffMin;
    double coarseSilPenalty;

    // 色彩冲突压制
    bool enableHardLowZ0Penalty;
    float hardLowZ0Thresh;
    double hardLowZ0Penalty;
    float chromaticZ0Thresh;
    double chromaticZ0Penalty;

    // 极小尺度噪声压制与豁免
    float smallScaleThresh;
    double smallScalePenalty;
    float smallScaleZnccRelief;
    float smallScaleT0Relief;
    bool smallScaleRequireGradAndColor;
    float smallScaleGradRelief;
    float smallScaleZ0Relief;

    // 全图高区分度 Margin 标定增益
    float boostStructMin;
    float boostZnccMin;
    float boostGradMin;
    float boostHogMin;
    float boostT0Min;
    double boostMarginMin;
    float boostCScoreMin;
    bool boostRequireZ0;
    float boostZ0Min;
    bool boostAllowStructEscape;
    double boostGainCap;
    double boostGainSlope;
    double boostGainBase;

    // TBD 半遮挡冷启动确认门槛
    int tbdOccMinHits;
    float tbdOccMinDisp;
    double tbdOccMinMargin;
    float tbdOccMinPart;
    float tbdOccMinS0;
    float tbdOccMinGrad;
    bool tbdOccCheckExtra;
    float tbdOccMinHog;
    float tbdOccMinPhi2d;
    float tbdOccMinZ0;
    float tbdOccMinCScore;
};

struct HeadShoulderFallbackCfg {
    float minAspectRatio = 1.80f;
    float cropRatio = 0.40f;
    int minTemplW = 20;
    int minTemplH = 40;
    int minScanDim = 24;
    int lostThrottlePeriod = 5;
    float minScore = 0.70f;
    double minMargin = 0.25;
    float minGrad = 0.50f;
    float minS0 = 0.50f;
    float minPhi2d = 0.30f;
    float minZ0 = 0.45f;
};

struct LocalAntiDragCfg {
    float minChromaConf = 0.35f;
    int ambientGrid = 16;
    int coarseDxMax = 12;
    int coarseDyMax = 4;
    int coarseStep = 4;
    int fineStep = 2;
    float maxDx = 14.0f;
    float maxDy = 4.0f;
    float minBand = 0.70f;
    float minPartCol = 0.88f;
    float minContrast = 0.10f;
    float minCScore = 0.76f;
    float minZ0 = 0.44f;
    float domDeltaC = 0.10f;
    float domDeltaMinB = 0.15f;
    float collapseMinPartCol = 0.90f;
    float collapseMinCScore = 0.70f;
    float collapseDomDeltaMinB = 0.25f;
};

struct ProtoWriteGuardCfg {
    float pedRelApceMinRatio = 0.65f;
};

constexpr TemplateClassifyCfg kTemplateClassifyCfg{};
constexpr ScalePriorCfg kScalePriorCfg{};
constexpr ColorSpecReacqCfg kColorSpecReacqCfg{};
constexpr HeadShoulderFallbackCfg kHsFallbackCfg{};
constexpr LocalAntiDragCfg kLocalAntiDragCfg{};
constexpr ProtoWriteGuardCfg kProtoWriteGuardCfg{};

constexpr ChannelProfile kPedestrianProfile{
    false, 0.72f, 0.58f, 0.29f, 0.80,
    false, 0.34f, 0.72, 0.44f, 0.78,
    0.50f, 0.82, 0.55f, 0.50f, false, 0.45f, 0.50f,
    0.54f, 0.54f, 0.44f, 0.56f, 0.45f, 0.14, 0.46f, false, 0.0f, false, 0.10, 0.55, 0.11,
    2, 3.0f, 0.14, 0.65f, 0.42f, 0.35f, false, 0.0f, 0.0f, 0.0f, 0.0f
};

constexpr ChannelProfile kVehicleProfile{
    true, 0.72f, 0.58f, 0.29f, 0.80,
    true, 0.34f, 0.72, 0.46f, 0.78,
    0.50f, 0.82, 0.55f, 0.50f, true, 0.45f, 0.50f,
    0.62f, 0.56f, 0.52f, 0.58f, 0.52f, 0.14, 0.56f, true, 0.56f, true, 0.06, 0.40, 0.12,
    3, 3.0f, 0.14, 0.72f, 0.46f, 0.42f, true, 0.46f, 0.34f, 0.58f, 0.60f
};

} // namespace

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

static tt::Rect computeFlatMarginTrim(const tt::Image& templ) {
    const int w = templ.width;
    const int h = templ.height;
    const tt::Rect full{ 0, 0, w, h };
    if (w < 48 || h < 48 || templ.data.size() < static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return full;
    }
    const int cw = std::max(3, std::min(w, h) / 12);
    const int ch = cw;
    std::vector<int> corners;
    corners.reserve(static_cast<size_t>(cw * ch * 4));
    auto pushPatch = [&](int x0, int y0) {
        for (int y = y0; y < y0 + ch; ++y) {
            const unsigned char* row = templ.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = x0; x < x0 + cw; ++x) {
                corners.push_back(static_cast<int>(row[x]));
            }
        }
    };
    pushPatch(0, 0);
    pushPatch(w - cw, 0);
    pushPatch(0, h - ch);
    pushPatch(w - cw, h - ch);
    if (corners.empty()) return full;
    std::nth_element(corners.begin(), corners.begin() + corners.size() / 2, corners.end());
    const double bgL = static_cast<double>(corners[corners.size() / 2]);
    double varSum = 0.0;
    for (int v : corners) {
        const double d = static_cast<double>(v) - bgL;
        varSum += d * d;
    }
    const double bgStd = std::sqrt(varSum / static_cast<double>(corners.size()));
    if (bgStd > 16.0) return full;

    const int maxTx = (w * 12) / 100;
    const int maxTy = (h * 12) / 100;
    auto isFlatRow = [&](int y) {
        const unsigned char* row = templ.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        int nearCnt = 0;
        double gradSum = 0.0;
        for (int x = 0; x < w; ++x) {
            if (std::abs(static_cast<double>(row[x]) - bgL) < 18.0) ++nearCnt;
            if (x > 0) gradSum += std::abs(static_cast<double>(row[x]) - static_cast<double>(row[x - 1]));
        }
        return (static_cast<double>(nearCnt) >= 0.88 * static_cast<double>(w)) &&
               (gradSum < 6.0 * static_cast<double>(std::max(1, w - 1)));
    };
    auto isFlatCol = [&](int x) {
        int nearCnt = 0;
        double gradSum = 0.0;
        for (int y = 0; y < h; ++y) {
            const double cur = static_cast<double>(templ.data[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)]);
            if (std::abs(cur - bgL) < 18.0) ++nearCnt;
            if (y > 0) {
                const double prev = static_cast<double>(templ.data[static_cast<size_t>(y - 1) * static_cast<size_t>(w) + static_cast<size_t>(x)]);
                gradSum += std::abs(cur - prev);
            }
        }
        return (static_cast<double>(nearCnt) >= 0.88 * static_cast<double>(h)) &&
               (gradSum < 6.0 * static_cast<double>(std::max(1, h - 1)));
    };

    int top = 0, bot = 0, left = 0, right = 0;
    while (top < maxTy && isFlatRow(top)) ++top;
    while (bot < maxTy && isFlatRow(h - 1 - bot)) ++bot;
    while (left < maxTx && isFlatCol(left)) ++left;
    while (right < maxTx && isFlatCol(w - 1 - right)) ++right;

    const int nw = w - left - right;
    const int nh = h - top - bot;
    if (nw < 32 || nh < 32) return full;
    const double keptRatio = static_cast<double>(nw * nh) / static_cast<double>(w * h);
    if (keptRatio > 0.95) return full;
    return tt::Rect{ left, top, nw, nh };
}

void NccDetector::setTemplate(const tt::Image& templ) {
    initTempl_ = {};
    rawTempl_ = {};
    lastGoodTempl_ = {};
    initHog_.clear();
    rawHog_.clear();
    dupSkipCount_ = 0;
    frameIdx_ = 0;
    initGyRatio_ = 0.0f;
    lastFullScanDiag_.clear();
    heliosVerifier_.clear();
    clearColorFrame();
    resetDcf();
    tbdValid_ = false;
    tbdRect_ = {};
    tbdHits_ = 0;
    tbdMisses_ = 0;
    hasTbdSig_ = false;
    lastGoodScale_ = 1.0f;
    lastLockH_ = 0.0f;
    stableTrackFrames_ = 0;
    lostFullFrames_ = 0;
    hasScalePrior_ = false;
    vehicleLikeTempl_ = false;
    hsVerifier_.clear();
    hsInitTempl_ = {};
    hsEnabled_ = false;
    hsLostTick_ = 0;
    hsTbdValid_ = false;
    hsTbdRect_ = {};
    hsTbdHits_ = 0;
    hsPendingLock_ = false;
    hsLockedMode_ = false;

    if (templ.width <= 0 || templ.height <= 0 ||
        templ.data.size() < static_cast<size_t>(templ.width) * static_cast<size_t>(templ.height)) {
        return;
    }

    rawInputTemplW_ = templ.width;
    rawInputTemplH_ = templ.height;
    templCropRect_ = computeFlatMarginTrim(templ);
    tt::Image effTempl = templ;
    if (templCropRect_.x != 0 || templCropRect_.y != 0 ||
        templCropRect_.w != templ.width || templCropRect_.h != templ.height) {
        effTempl = tt::Image{};
        effTempl.width = templCropRect_.w;
        effTempl.height = templCropRect_.h;
        effTempl.data.resize(static_cast<size_t>(effTempl.width) * static_cast<size_t>(effTempl.height));
        for (int y = 0; y < effTempl.height; ++y) {
            const unsigned char* srcRow = templ.data.data() +
                static_cast<size_t>(templCropRect_.y + y) * static_cast<size_t>(templ.width) +
                static_cast<size_t>(templCropRect_.x);
            unsigned char* dstRow = effTempl.data.data() +
                static_cast<size_t>(y) * static_cast<size_t>(effTempl.width);
            std::copy(srcRow, srcRow + effTempl.width, dstRow);
        }
    }
    initTempl_ = effTempl;
    rawTempl_ = effTempl;
    // 模板级人车双通道分流：宽幅/近似方框 (H/W <= 1.20) 或 紧凑刚体且水平结构梯度占优 (H/W <= 1.55 && mean|dy|/mean|dx| >= 0.98) 归类为车辆/刚体分支
    vehicleLikeTempl_ = false;
    if (rawTempl_.width >= kTemplateClassifyCfg.minDim && rawTempl_.height >= kTemplateClassifyCfg.minDim &&
        rawTempl_.data.size() >= static_cast<size_t>(rawTempl_.width) * static_cast<size_t>(rawTempl_.height)) {
        const float hwRatio = static_cast<float>(rawTempl_.height) / static_cast<float>(rawTempl_.width);
        if (hwRatio <= kTemplateClassifyCfg.wideHwRatioMax) {
            vehicleLikeTempl_ = true;
        } else if (hwRatio <= kTemplateClassifyCfg.compactHwRatioMax) {
            double sumGx = 0.0;
            double sumGy = 0.0;
            for (int y = 0; y < rawTempl_.height - 1; ++y) {
                const size_t row0 = static_cast<size_t>(y) * static_cast<size_t>(rawTempl_.width);
                const size_t row1 = static_cast<size_t>(y + 1) * static_cast<size_t>(rawTempl_.width);
                for (int x = 0; x < rawTempl_.width - 1; ++x) {
                    const int v00 = static_cast<int>(rawTempl_.data[row0 + static_cast<size_t>(x)]);
                    const int v10 = static_cast<int>(rawTempl_.data[row0 + static_cast<size_t>(x + 1)]);
                    const int v01 = static_cast<int>(rawTempl_.data[row1 + static_cast<size_t>(x)]);
                    sumGx += std::abs(v10 - v00);
                    sumGy += std::abs(v01 - v00);
                }
            }
            const double hvRatio = sumGy / (sumGx + 1e-5);
            if (hvRatio >= kTemplateClassifyCfg.compactHvGradRatioMin) {
                vehicleLikeTempl_ = true;
            }
        }
    }
    initGyRatio_ = tt::detail::computeGyRatio(initTempl_);
    hogW_ = (initTempl_.height >= initTempl_.width) ? 32 : 64;
    hogH_ = (initTempl_.height >= initTempl_.width) ? 64 : 32;
    initHog_ = tt::detect::computeHogDescriptor(initTempl_, hogW_, hogH_);
    rawHog_ = initHog_;
    heliosVerifier_.initFromTemplate(initTempl_);

    // 仅对非车辆通道的高瘦行人模板 (H/W >= 1.8) 预建顶部 40% 头肩子模板
    if (!vehicleLikeTempl_ &&
        initTempl_.width >= kHsFallbackCfg.minTemplW &&
        initTempl_.height >= kHsFallbackCfg.minTemplH &&
        static_cast<float>(initTempl_.height) >= kHsFallbackCfg.minAspectRatio * static_cast<float>(initTempl_.width)) {
        const int hsH = std::max(16, static_cast<int>(std::lround(static_cast<float>(initTempl_.height) * kHsFallbackCfg.cropRatio)));
        if (hsH < initTempl_.height) {
            hsInitTempl_.width = initTempl_.width;
            hsInitTempl_.height = hsH;
            hsInitTempl_.data.assign(
                initTempl_.data.begin(),
                initTempl_.data.begin() + static_cast<size_t>(initTempl_.width) * static_cast<size_t>(hsH));
            hsEnabled_ = hsVerifier_.initFromTemplate(hsInitTempl_);
        }
    }
}

// 绑定 3 通道 BGR 彩色初始模板至 HeliosVerifier 0 号不可变原型 T0 与镜像 T0_flip（含 4x4 亮度与 1x3 色彩预计算）
void NccDetector::setColorTemplate(const unsigned char* bgr, int width, int height, int stride) {
    if (!bgr || width <= 0 || height <= 0) return;
    const int effStride = (stride > 0) ? stride : (width * 3);
    if (effStride < width * 3) return;
    if (initTempl_.width == width && initTempl_.height == height) {
        heliosVerifier_.initFromTemplate(initTempl_, bgr, width, height, effStride);
        if (hsEnabled_ && hsInitTempl_.width == width && hsInitTempl_.height <= height) {
            hsEnabled_ = hsVerifier_.initFromTemplate(hsInitTempl_, bgr, hsInitTempl_.width, hsInitTempl_.height, effStride);
        }
        return;
    }
    if (width == rawInputTemplW_ && height == rawInputTemplH_ &&
        templCropRect_.w == initTempl_.width && templCropRect_.h == initTempl_.height) {
        const unsigned char* cropPtr = bgr +
            static_cast<size_t>(templCropRect_.y) * static_cast<size_t>(effStride) +
            static_cast<size_t>(templCropRect_.x) * 3u;
        heliosVerifier_.initFromTemplate(initTempl_, cropPtr, templCropRect_.w, templCropRect_.h, effStride);
        if (hsEnabled_ && hsInitTempl_.width == templCropRect_.w && hsInitTempl_.height <= templCropRect_.h) {
            hsEnabled_ = hsVerifier_.initFromTemplate(hsInitTempl_, cropPtr, hsInitTempl_.width, hsInitTempl_.height, effStride);
        }
    }
}

void NccDetector::setColorFrame(const unsigned char* bgr, int width, int height, int stride) {
    if (!bgr || width <= 0 || height <= 0) {
        clearColorFrame();
        return;
    }
    colorFramePtr_ = bgr;
    colorFrameW_ = width;
    colorFrameH_ = height;
    colorFrameStride_ = (stride > 0) ? stride : (width * 3);
}

void NccDetector::clearColorFrame() {
    colorFramePtr_ = nullptr;
    colorFrameW_ = 0;
    colorFrameH_ = 0;
    colorFrameStride_ = 0;
}

void NccDetector::resetDcf() {
    dcf_.reset();
    dcfActive_ = false;
    apceMean_ = 0.0f;
    lastDcfBox_ = {};
    lastDcfScore_ = 0.0;
    hasPrevSig_ = false;
    partialOccStreak_ = 0;
    hsLockedMode_ = false;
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

// 跟踪态同步：LOST 清空 DCF；重捕成功后直接信任并热重置 DcfCore，记录 lastReacquireFrame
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
        lostFullFrames_ = 0;
        stableTrackFrames_ = 0;
        const tt::Rect clamped = tt::detect::clampRect(box, frame.width, frame.height);
        if (clamped.w <= 0 || clamped.h <= 0) return;

        if (dcf_.init(frame, clamped)) {
            dcfActive_ = true;
            apceMean_ = 0.0f;
            tbdValid_ = false;
            tbdHits_ = 0;
            tbdMisses_ = 0;
            hasTbdSig_ = false;
            hsLostTick_ = 0;
            hsTbdValid_ = false;
            hsTbdHits_ = 0;
            hsLockedMode_ = hsPendingLock_;
            hsPendingLock_ = false;
            if (!heliosVerifier_.initialized()) {
                const int padX = std::max(16, static_cast<int>(std::lround(clamped.w * 0.75)));
                const int padY = std::max(16, static_cast<int>(std::lround(clamped.h * 0.75)));
                const tt::Rect localRoi{ clamped.x - padX, clamped.y - padY,
                                         clamped.w + 2 * padX, clamped.h + 2 * padY };
                heliosInt_.buildRoi(frame, localRoi, colorFramePtr_, colorFrameW_, colorFrameH_, colorFrameStride_,
                                    true, &clamped);
                heliosVerifier_.initFromFrame(heliosInt_,
                    clamped.x + clamped.w * 0.5f, clamped.y + clamped.h * 0.5f,
                    static_cast<float>(clamped.w), static_cast<float>(clamped.h));
            }
            heliosVerifier_.markReacquire(frameIdx_);
            lastDcfBox_ = clamped;
            lastDcfScore_ = 0.85;
            prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
            hasPrevSig_ = true;
        }
    }
}

// 局部中途下半身遮挡头肩惰性评估（仅非车辆高瘦行人且整框门控未通过时调用）
tt::detail::HeliosVerifier::EvalResult NccDetector::evalLocalHsOcclusion(
    const tt::Image& frame, const tt::DcfOutput& dcfOut,
    float useW, float useH, float& hsBestCx, float& hsBestCy) {
    const float hsH = useH * kHsFallbackCfg.cropRatio;
    const float hsOffY = 0.5f * (useH - hsH);
    auto hsEv = hsVerifier_.eval(heliosInt_, hsBestCx, hsBestCy - hsOffY, useW, hsH, frameIdx_);
    if (!hsLockedMode_) {
        // 中途下半身遮挡时整框十字精修易被遮挡物拉偏，同时检验未偏移的 DCF 峰并在小步长内对可见头肩微对齐
        const auto hsDcfEv = hsVerifier_.eval(heliosInt_, dcfOut.cx, dcfOut.cy - hsOffY, useW, hsH, frameIdx_);
        if (hsDcfEv.s0 > hsEv.s0) {
            hsEv = hsDcfEv;
            hsBestCx = dcfOut.cx;
            hsBestCy = dcfOut.cy;
        }
        static constexpr int kDx[4] = { -1, 1, 0, 0 };
        static constexpr int kDy[4] = { 0, 0, -1, 1 };
        static constexpr int kHsSteps[2] = { 2, 1 };
        for (int st : kHsSteps) {
            const float baseX = hsBestCx;
            const float baseY = hsBestCy;
            for (int d = 0; d < 4; ++d) {
                const float cx = std::clamp(baseX + static_cast<float>(kDx[d] * st), 0.0f, static_cast<float>(frame.width - 1));
                const float cy = std::clamp(baseY + static_cast<float>(kDy[d] * st), 0.0f, static_cast<float>(frame.height - 1));
                const auto ev = hsVerifier_.eval(heliosInt_, cx, cy - hsOffY, useW, hsH, frameIdx_);
                if (ev.s0 > hsEv.s0) {
                    hsEv = ev;
                    hsBestCx = cx;
                    hsBestCy = cy;
                }
            }
        }
    }
    return hsEv;
}

// 高饱和行人局部色彩抗拉偏护栏（仅在常规门控被拒或仅靠 occOnlyHold 维持时惰性触发，绝不抢占正常健康帧）：
// 临时以 16x16 全图稀疏采样还原全局灰世界基准，在工作图横向 ±14px、纵向 ±4px 内用 O(1) 色彩寻找真目标锚点，
// 仅当候选同时满足绝对高色度反差与相对压倒性优势时回拉（调用方强制 occOnlyHold，禁学习/禁原型/禁 sideSnap_）。
bool NccDetector::tryLocalColorAntiDrag(
    const tt::Image& frame, const tt::DcfOutput& prevDcf,
    float& bestCx, float& bestCy, float& useW, float& useH,
    tt::detail::HeliosVerifier::EvalResult& bestEv) {
    if (!prevDcf.valid || colorFramePtr_ == nullptr ||
        colorFrameW_ != frame.width || colorFrameH_ != frame.height) {
        return false;
    }

    const float savedFrameL = heliosInt_.frameL;
    const float savedFrameC1 = heliosInt_.frameC1;
    const float savedFrameC2 = heliosInt_.frameC2;
    double sumL = 0.0, sumO1 = 0.0, sumO2 = 0.0;
    int cnt = 0;
    const int stepY = std::max(1, frame.height / kLocalAntiDragCfg.ambientGrid);
    const int stepX = std::max(1, frame.width / kLocalAntiDragCfg.ambientGrid);
    for (int y = stepY / 2; y < frame.height; y += stepY) {
        const unsigned char* row = colorFramePtr_ + static_cast<size_t>(y) * static_cast<size_t>(colorFrameStride_);
        for (int x = stepX / 2; x < frame.width; x += stepX) {
            const int b = row[x * 3 + 0];
            const int g = row[x * 3 + 1];
            const int r = row[x * 3 + 2];
            sumL += static_cast<double>((r * 77 + g * 150 + b * 29) >> 8);
            sumO1 += static_cast<double>(r - g);
            sumO2 += static_cast<double>(((r + g) >> 1) - b);
            ++cnt;
        }
    }
    if (cnt > 0) {
        const float invN = 1.0f / static_cast<float>(cnt);
        const float gL = static_cast<float>(sumL) * invN;
        const float denom = std::max(gL, 12.0f) + 8.0f;
        heliosInt_.frameL = gL;
        heliosInt_.frameC1 = (static_cast<float>(sumO1) * invN) / denom;
        heliosInt_.frameC2 = (static_cast<float>(sumO2) * invN) / denom;
    }

    float curMinB = 1.0f;
    heliosVerifier_.evalPartColorStrict(heliosInt_, bestCx, bestCy, useW, useH, &curMinB);
    const float curC = heliosVerifier_.evalColor4x4Only(heliosInt_, bestCx, bestCy, useW, useH);
    const float anchorCx = prevDcf.cx;
    const float anchorCy = prevDcf.cy;
    const float maxX = static_cast<float>(frame.width - 1);
    const float maxY = static_cast<float>(frame.height - 1);
    float bestDragScore = -1.0f;
    float dragCx = anchorCx;
    float dragCy = anchorCy;
    float dragPc = 0.0f;
    float dragMinB = 0.0f;
    float dragC = 0.0f;
    float dragZ0 = 0.0f;
    float dragCtr = 0.0f;

    const float candW = prevDcf.w;
    const float candH = prevDcf.h;
    auto evalDragCand = [&](float cx, float cy) {
        if (cx < 0.0f || cx > maxX || cy < 0.0f || cy > maxY) return;
        const float x0 = std::max(0.0f, cx - candW * 0.5f);
        const float x1 = std::min(static_cast<float>(frame.width), cx + candW * 0.5f);
        const float y0 = std::max(0.0f, cy - candH * 0.5f);
        const float y1 = std::min(static_cast<float>(frame.height), cy + candH * 0.5f);
        if ((x1 - x0) < candW * 0.65f || (y1 - y0) < candH * 0.65f) return;
        float minB = 0.0f;
        heliosVerifier_.evalPartColorStrict(heliosInt_, cx, cy, candW, candH, &minB);
        if (minB < kLocalAntiDragCfg.minBand) return;
        const float pc = heliosVerifier_.evalPartColor(heliosInt_, cx, cy, candW, candH);
        if (pc < kLocalAntiDragCfg.minPartCol) return;
        const float ctr = heliosVerifier_.evalPartColorContrast(heliosInt_, cx, cy, candW, candH);
        if (ctr < kLocalAntiDragCfg.minContrast) return;
        float z0 = 0.0f;
        const float c = heliosVerifier_.evalColor4x4Only(heliosInt_, cx, cy, candW, candH, &z0);
        const bool cOk = (c >= kLocalAntiDragCfg.minCScore) ||
                         (pc >= kLocalAntiDragCfg.collapseMinPartCol && c >= kLocalAntiDragCfg.collapseMinCScore);
        if (!cOk || z0 < kLocalAntiDragCfg.minZ0) return;
        const float sc = 0.50f * pc + 0.50f * c + 0.50f * std::max(0.0f, ctr);
        if (sc > bestDragScore) {
            bestDragScore = sc;
            dragCx = cx;
            dragCy = cy;
            dragPc = pc;
            dragMinB = minB;
            dragC = c;
            dragZ0 = z0;
            dragCtr = ctr;
        }
    };

    for (int dy = -kLocalAntiDragCfg.coarseDyMax; dy <= kLocalAntiDragCfg.coarseDyMax; dy += kLocalAntiDragCfg.coarseStep) {
        for (int dx = -kLocalAntiDragCfg.coarseDxMax; dx <= kLocalAntiDragCfg.coarseDxMax; dx += kLocalAntiDragCfg.coarseStep) {
            evalDragCand(anchorCx + static_cast<float>(dx), anchorCy + static_cast<float>(dy));
        }
    }

    bool anchored = false;
    if (bestDragScore > 0.0f) {
        const float baseX = dragCx;
        const float baseY = dragCy;
        for (int dy = -kLocalAntiDragCfg.fineStep; dy <= kLocalAntiDragCfg.fineStep; dy += kLocalAntiDragCfg.fineStep) {
            for (int dx = -kLocalAntiDragCfg.fineStep; dx <= kLocalAntiDragCfg.fineStep; dx += kLocalAntiDragCfg.fineStep) {
                if (dx == 0 && dy == 0) continue;
                const float cx = baseX + static_cast<float>(dx);
                const float cy = baseY + static_cast<float>(dy);
                if (std::abs(cx - anchorCx) <= kLocalAntiDragCfg.maxDx &&
                    std::abs(cy - anchorCy) <= kLocalAntiDragCfg.maxDy) {
                    evalDragCand(cx, cy);
                }
            }
        }
        const bool stdDominant =
            (dragC >= kLocalAntiDragCfg.minCScore) &&
            ((dragC >= curC + kLocalAntiDragCfg.domDeltaC) ||
             (dragMinB >= curMinB + kLocalAntiDragCfg.domDeltaMinB));
        const bool collapseDominant =
            (dragPc >= kLocalAntiDragCfg.collapseMinPartCol) &&
            (dragC >= kLocalAntiDragCfg.collapseMinCScore) &&
            (dragMinB >= curMinB + kLocalAntiDragCfg.collapseDomDeltaMinB);
        if ((stdDominant || collapseDominant) && dragPc >= kLocalAntiDragCfg.minPartCol &&
            dragMinB >= kLocalAntiDragCfg.minBand &&
            dragZ0 >= kLocalAntiDragCfg.minZ0 && dragCtr >= kLocalAntiDragCfg.minContrast) {
            bestCx = dragCx;
            bestCy = dragCy;
            useW = candW;
            useH = candH;
            bestEv = heliosVerifier_.eval(heliosInt_, bestCx, bestCy, useW, useH, frameIdx_);
            anchored = true;
        }
    }

    heliosInt_.frameL = savedFrameL;
    heliosInt_.frameC1 = savedFrameC1;
    heliosInt_.frameC2 = savedFrameC2;
    return anchored;
}

// 局部步进：已验证 DcfCore::detect -> 局部 1.5x ROI 积分图 -> TargetVerifier 验身与 4 槽原型维护
std::vector<tt::BBox> NccDetector::detectWithDcf(const tt::Image& frame) {
    if (isDuplicateFrame(frame, lastDcfBox_)) {
        ++dupSkipCount_;
        if (lastDcfBox_.w > 0 && lastDcfBox_.h > 0) {
            return { tt::BBox{ lastDcfBox_, lastDcfScore_ } };
        }
        return {};
    }

    const tt::DcfOutput prevDcf = dcf_.state();
    const tt::DcfOutput dcfOut = dcf_.detect(frame);
    if (!dcfOut.valid || dcfOut.box.w <= 0 || dcfOut.box.h <= 0) {
        return {};
    }

    const tt::Rect clipped = tt::detect::clampRect(dcfOut.box, frame.width, frame.height);
    const bool centerOob = (dcfOut.cx < 0.0f || dcfOut.cx >= static_cast<float>(frame.width) ||
                            dcfOut.cy < 0.0f || dcfOut.cy >= static_cast<float>(frame.height));
    const bool clippedSmall = (static_cast<double>(clipped.w) < dcfOut.box.w * 0.60 ||
                               static_cast<double>(clipped.h) < dcfOut.box.h * 0.60);
    if (centerOob || clippedSmall || clipped.w <= 0 || clipped.h <= 0) {
        lastDcfBox_ = clipped;
        lastDcfScore_ = 0.0;
        prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
        hasPrevSig_ = true;
        return {};
    }

    // 仅对当前目标框外扩 1.5x 的局部 ROI 建积分图，避免每帧对整张高清画面建图
    const int padX = std::max(16, static_cast<int>(std::lround(dcfOut.w * 0.75f)));
    const int padY = std::max(16, static_cast<int>(std::lround(dcfOut.h * 0.75f)));
    const tt::Rect localRoi{
        clipped.x - padX,
        clipped.y - padY,
        clipped.w + 2 * padX,
        clipped.h + 2 * padY
    };
    if (!heliosInt_.buildRoi(frame, localRoi, colorFramePtr_, colorFrameW_, colorFrameH_, colorFrameStride_,
                             true, &clipped)) {
        return {};
    }

    float bestCx = dcfOut.cx;
    float bestCy = dcfOut.cy;
    float useW = dcfOut.w;
    float useH = dcfOut.h;
    tt::detail::HeliosVerifier::EvalResult bestEv =
        heliosVerifier_.eval(heliosInt_, bestCx, bestCy, useW, useH, frameIdx_);

    // 外观闭环尺度校验：DSST 提议放大时，若放大后整体或不可变 T0 匹配变差，拒绝空背景膨胀；
    // 高饱和行人对称校验：转身变窄时各向同性 DSST 易连续过度缩框裁切头/腿色带，仅在分块色度稳态武装且原尺度外观明显更优时拒绝误缩
    if (prevDcf.valid && useH > prevDcf.h * 1.002f) {
        const auto evPrev = heliosVerifier_.eval(heliosInt_, bestCx, bestCy, prevDcf.w, prevDcf.h, frameIdx_);
        const float t0New = std::max(bestEv.s0, 0.97f * bestEv.sFlip);
        const float t0Prev = std::max(evPrev.s0, 0.97f * evPrev.sFlip);
        const bool t0PrefersPrev = (t0Prev >= 0.40f) && (t0Prev >= t0New + 0.015f);
        if (evPrev.total >= bestEv.total - 0.005f || t0PrefersPrev) {
            useW = prevDcf.w;
            useH = prevDcf.h;
            bestEv = evPrev;
        }
    } else if (!vehicleLikeTempl_ && prevDcf.valid && useH < prevDcf.h * 0.998f &&
               bestEv.useColor && heliosVerifier_.isPartColorArmed() &&
               heliosVerifier_.templateChromaConf() >= 0.35f) {
        const auto evPrev = heliosVerifier_.eval(heliosInt_, bestCx, bestCy, prevDcf.w, prevDcf.h, frameIdx_);
        const float t0New = std::max(bestEv.s0, 0.97f * bestEv.sFlip);
        const float t0Prev = std::max(evPrev.s0, 0.97f * evPrev.sFlip);
        const bool prevClearlyBetter =
            (evPrev.total >= bestEv.total + 0.005f) ||
            (evPrev.cScore >= bestEv.cScore + 0.012f && evPrev.total >= bestEv.total - 0.010f) ||
            (t0Prev >= 0.32f && t0Prev >= t0New + 0.015f && evPrev.total >= bestEv.total - 0.010f);
        if (prevClearlyBetter) {
            useW = prevDcf.w;
            useH = prevDcf.h;
            bestEv = evPrev;
        }
    }


    // 轻量十字精对齐：消除平移/网格相位偏移，防止误差累积导致漂移
    if (bestEv.total < 0.72f) {
        static constexpr int kDx[4] = { -1, 1, 0, 0 };
        static constexpr int kDy[4] = { 0, 0, -1, 1 };
        const int coarseStep = (bestEv.total < 0.62f)
            ? std::clamp(static_cast<int>(std::min(useW, useH) / 8.0f), 2, 5)
            : 2;
        const int steps[3] = { coarseStep, 2, 1 };
        const int maxIter = (bestEv.total < 0.62f) ? 2 : 1;
        for (int si = 0; si < 3; ++si) {
            const int st = steps[si];
            if (si > 0 && st >= steps[si - 1]) continue;
            for (int iter = 0; iter < maxIter; ++iter) {
                bool moved = false;
                const float baseX = bestCx;
                const float baseY = bestCy;
                for (int d = 0; d < 4; ++d) {
                    const float candCx = std::clamp(baseX + static_cast<float>(kDx[d] * st), 0.0f, static_cast<float>(frame.width - 1));
                    const float candCy = std::clamp(baseY + static_cast<float>(kDy[d] * st), 0.0f, static_cast<float>(frame.height - 1));
                    if (candCx == baseX && candCy == baseY) continue;
                    const auto ev = heliosVerifier_.eval(heliosInt_, candCx, candCy, useW, useH, frameIdx_);
                    if (ev.total > bestEv.total) {
                        bestEv = ev;
                        bestCx = candCx;
                        bestCy = candCy;
                        moved = true;
                    }
                }
                if (!moved) break;
            }
        }
    }

    const bool useColor = bestEv.useColor;
    const bool nearEdgeNow =
        (bestCx - useW * 0.5f <= 6.0f) || (bestCy - useH * 0.5f <= 6.0f) ||
        (bestCx + useW * 0.5f >= static_cast<float>(frame.width - 6)) ||
        (bestCy + useH * 0.5f >= static_cast<float>(frame.height - 6));
    const bool partColActive = useColor && heliosVerifier_.hasPartColor();
    const bool partColArmed = useColor && heliosVerifier_.isPartColorArmed() && (heliosVerifier_.templateChromaConf() >= 0.35f);
    const float partColScore = partColActive
        ? heliosVerifier_.evalPartColor(heliosInt_, bestCx, bestCy, useW, useH)
        : 0.5f;
    const float partColContrast = partColArmed
        ? heliosVerifier_.evalPartColorContrast(heliosInt_, bestCx, bestCy, useW, useH)
        : 0.0f;
    const float curT0Struct = std::max(bestEv.s0, 0.97f * bestEv.sFlip);
    // 截断空地板虚胖正反馈：不仅防相对原模板过大，更防相对最近一次锁定时实际尺度虚胖(>1.25x)且 T0 对齐偏低(<0.45)
    const bool lockBloatSuspect = (lastLockH_ > 0.0f) && (useH > 1.25f * lastLockH_) && (curT0Struct < 0.45f);
    const bool scaleSane = ((rawTempl_.height <= 0) ||
        (dcfOut.h <= 1.55f * static_cast<float>(rawTempl_.height))) && !lockBloatSuspect;

    tt::detail::LocalGateInput gateIn{};
    gateIn.ev = bestEv;
    gateIn.dcfPeakVal = dcfOut.peakVal;
    gateIn.dcfApce = dcfOut.apce;
    gateIn.apceMean = apceMean_;
    gateIn.dcfUpdated = dcfOut.updated;
    gateIn.scaleSane = scaleSane;
    gateIn.nearEdge = nearEdgeNow;
    gateIn.partialOccStreak = partialOccStreak_;
    gateIn.stableTrackFrames = stableTrackFrames_;
    gateIn.templateChromaConf = heliosVerifier_.templateChromaConf();
    gateIn.partColActive = partColActive;
    gateIn.partColArmed = partColArmed;
    gateIn.partColScore = partColScore;
    gateIn.partColContrast = partColContrast;
    gateIn.vehicleLikeTempl = vehicleLikeTempl_;
    gateIn.hsLockedMode = hsLockedMode_;
    gateIn.hsEnabled = hsEnabled_;
    gateIn.hasSideSnap = !vehicleLikeTempl_ && heliosVerifier_.hasSideSnap();
    gateIn.centerInFrame =
        (bestCx >= 0.0f && bestCx < static_cast<float>(frame.width) &&
         bestCy >= 0.0f && bestCy < static_cast<float>(frame.height));
    // 仅车辆通道且纵向部件分不足时惰性计算横向左/右半区部件分（行人通道零开销且零行为变更）
    if (vehicleLikeTempl_ && bestEv.partScore < 0.56f && bestEv.structS >= 0.34f) {
        gateIn.horizontalPartScore = heliosVerifier_.evalHorizontalHalfPart(heliosInt_, bestCx, bestCy, useW, useH);
    }

    tt::detail::LocalGateDecision gate = tt::detail::evaluateLocalTrackGate(gateIn);
    // 惰性触发深度部件校验：仅当常规与半遮挡门控均未通过且满足前置安全条件（或处于头肩重捕过渡态）时计算，正常帧零开销
    const bool needNormalDeepPart = !gate.accepted && !gate.partColGhostBrake &&
        stableTrackFrames_ >= 10 && !nearEdgeNow && partialOccStreak_ < 8 &&
        gate.apceHealthy && dcfOut.peakVal >= 0.22f && gate.t0Struct >= 0.14f &&
        bestEv.phi2d >= 0.14f && (!useColor || bestEv.cScore >= 0.42f);
    const bool needHsDeepPart = !gate.accepted && !gate.partColGhostBrake &&
        hsEnabled_ && !vehicleLikeTempl_ && !nearEdgeNow &&
        gate.apceHealthy && dcfOut.peakVal >= (hsLockedMode_ ? tt::detail::kLocalGateCfg.hsInitPeakMin : tt::detail::kLocalGateCfg.hsMidPeakMin);
    const bool sidePhi2dOk = nearEdgeNow
        ? (bestEv.phi2d >= tt::detail::kLocalGateCfg.sideEdgePhi2dMin &&
           partColScore >= tt::detail::kLocalGateCfg.sideEdgePartColMin &&
           partColContrast >= tt::detail::kLocalGateCfg.sideEdgeContrastMin)
        : (bestEv.phi2d >= tt::detail::kLocalGateCfg.sidePhi2dMin);
    const bool needSideSnap = !gate.accepted && !gate.partColGhostBrake &&
        gateIn.hasSideSnap && useColor && partColArmed &&
        (heliosVerifier_.templateChromaConf() >= tt::detail::kLocalGateCfg.sideChromaConfMin) && gateIn.centerInFrame &&
        gate.apceHealthy && (dcfOut.peakVal >= tt::detail::kLocalGateCfg.sidePeakMin) &&
        (dcfOut.apce >= tt::detail::kLocalGateCfg.sideApceMin) &&
        (partColScore >= tt::detail::kLocalGateCfg.sidePartColMin) &&
        (partColContrast >= tt::detail::kLocalGateCfg.sideContrastMin) &&
        (bestEv.cScore >= tt::detail::kLocalGateCfg.sideCScoreMin) &&
        (bestEv.z0 >= tt::detail::kLocalGateCfg.sideZ0Min) && sidePhi2dOk;
    if (needNormalDeepPart) {
        gateIn.deepPartScore = heliosVerifier_.evalDeepPart(heliosInt_, bestCx, bestCy, useW, useH);
    }
    if (needSideSnap) {
        gateIn.sideSnapStruct = heliosVerifier_.evalSideSnapStruct(heliosInt_, bestCx, bestCy, useW, useH);
    }
    float hsBestCx = bestCx;
    float hsBestCy = bestCy;
    if (needHsDeepPart) {
        const auto hsEv = evalLocalHsOcclusion(frame, dcfOut, useW, useH, hsBestCx, hsBestCy);
        gateIn.hsPartStruct = hsEv.s0;
        gateIn.hsPartGrad = hsEv.patchGrad;
        gateIn.hsPartPhi2d = hsEv.phi2d;
        gateIn.hsPartColor = hsEv.cScore;
    }
    if (needNormalDeepPart || needHsDeepPart || needSideSnap) {
        gate = tt::detail::evaluateLocalTrackGate(gateIn);
        if (!hsLockedMode_ && gate.hsOccHold && gate.occOnlyHold) {
            bestCx = hsBestCx;
            bestCy = hsBestCy;
        }
    }
    if (hsLockedMode_ && gate.normalPass && gate.t0Struct >= 0.45f) {
        // 下半身完整显露并高置信匹配整框 T0 时，自动退出头肩过渡态切回常规全图/局部跟踪
        hsLockedMode_ = false;
    }

    bool colorAntiDragHold = false;
    if ((!gate.accepted || gate.occOnlyHold) && !gate.partColGhostBrake &&
        !vehicleLikeTempl_ && useColor && partColArmed &&
        (heliosVerifier_.templateChromaConf() >= kLocalAntiDragCfg.minChromaConf)) {
        if (tryLocalColorAntiDrag(frame, prevDcf, bestCx, bestCy, useW, useH, bestEv)) {
            colorAntiDragHold = true;
            gate.accepted = true;
            gate.occOnlyHold = true;
            gate.canLearn = false;
        }
    }

    const bool apceHealthy = gate.apceHealthy;
    const float effTotal = colorAntiDragHold ? std::max(gate.effTotal, bestEv.total) : gate.effTotal;

    if (!gate.accepted) {
        // 不在被拒帧清零 partialOccStreak_，防止 6帧保活+1帧拒绝 无限循环
        lastDcfBox_ = clipped;
        lastDcfScore_ = 0.0;
        prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
        hasPrevSig_ = true;
        return {};
    }

    if (gate.normalPass || gate.strongAppearance || gate.colorTurnHold || gate.colorSpecHold) {
        partialOccStreak_ = 0;
    } else if (gate.partialOccHold || gate.partColOccHold || gate.deepPartOccHold) {
        ++partialOccStreak_;
    }

    const float preUpdateApceMean = apceMean_;
    if (!colorAntiDragHold && apceHealthy && dcfOut.peakVal >= 0.22f) {
        const float clampedApce = std::clamp(dcfOut.apce, 4.0f, 55.0f);
        apceMean_ = (apceMean_ <= 1e-3f) ? clampedApce : (0.90f * apceMean_ + 0.10f * clampedApce);
    }

    const bool canLearn = gate.canLearn;
    // 仅在无遮挡健康跟踪帧(normalPass && canLearn)执行不可变 T0 主动缩框校正（零幽灵风险，不干扰 DCF 内部状态）
    if (canLearn && gate.normalPass && !nearEdgeNow &&
        stableTrackFrames_ >= 6 && (frameIdx_ % 2 == 0) && useH >= 28.0f) {
        const float t0Cur = std::max(bestEv.s0, 0.97f * bestEv.sFlip);
        if (t0Cur >= 0.25f) {
            const float wS = useW * 0.94f;
            const float hS = useH * 0.94f;
            const float cyBot = std::clamp(bestCy + 0.03f * useH, 0.0f, static_cast<float>(frame.height - 1));
            const auto evC = heliosVerifier_.eval(heliosInt_, bestCx, bestCy, wS, hS, frameIdx_);
            const auto evB = heliosVerifier_.eval(heliosInt_, bestCx, cyBot, wS, hS, frameIdx_);
            const float t0C = std::max(evC.s0, 0.97f * evC.sFlip);
            const float t0B = std::max(evB.s0, 0.97f * evB.sFlip);
            const bool pickBot = (t0B > t0C);
            const auto& evBestS = pickBot ? evB : evC;
            const float t0BestS = pickBot ? t0B : t0C;
            if (t0BestS >= 0.45f &&
                t0BestS >= t0Cur + 0.022f &&
                evBestS.total >= bestEv.total - 0.045f &&
                (!bestEv.useColor || evBestS.cScore >= bestEv.cScore - 0.04f)) {
                bestCy = pickBot ? cyBot : bestCy;
                useW = wS;
                useH = hS;
                bestEv = evBestS;
            }
        }
    }
    if (canLearn) {
        dcf_.learn();
        ++stableTrackFrames_;
        if (rawTempl_.height > 0) {
            const float curScale = std::clamp(useH / static_cast<float>(rawTempl_.height), 0.35f, 1.85f);
            lastGoodScale_ = (stableTrackFrames_ == 1) ? curScale : (0.75f * lastGoodScale_ + 0.25f * curScale);
        }
        if (stableTrackFrames_ >= 6 && useColor && !gate.colorSpecHold &&
            bestEv.structS >= 0.45f && curT0Struct >= 0.35f) {
            heliosVerifier_.updatePartColor(heliosInt_, bestCx, bestCy, useW, useH);
        }
        if (stableTrackFrames_ >= 10) {
            hasScalePrior_ = true;
        }
    }

    // 闭环反馈：将外观精对齐的中心与校验后的尺度轻度拉回 DCF 状态，抑制漂移与尺度发散；
    // 命中色彩抗拉偏护栏时直接同步锚回真目标中心，拒绝前景高梯度物拖拽
    const float syncCx = colorAntiDragHold ? bestCx : (0.55f * dcfOut.cx + 0.45f * bestCx);
    const float syncCy = colorAntiDragHold ? bestCy : (0.55f * dcfOut.cy + 0.45f * bestCy);
    dcf_.correctBox(syncCx, syncCy, useW, useH);

    const bool nearEdge =
        (bestCx - useW * 0.5f <= 4.0f) || (bestCy - useH * 0.5f <= 4.0f) ||
        (bestCx + useW * 0.5f >= static_cast<float>(frame.width - 4)) ||
        (bestCy + useH * 0.5f >= static_cast<float>(frame.height - 4));
    if (canLearn && curT0Struct >= 0.52f && lastLockH_ > 0.0f) {
        // 仅在高置信锚点对齐时温和跟进真实走近/走远尺度基准
        lastLockH_ = 0.92f * lastLockH_ + 0.08f * useH;
    }
    if (!nearEdge && !lockBloatSuspect &&
        !(vehicleLikeTempl_ && gate.occOnlyHold) &&
        !gate.hsOccHold && !gate.sideSnapHold && !colorAntiDragHold &&
        !(hsLockedMode_ && !gate.normalPass)) {
        // 行人通道抗污染护栏：严禁在 occOnlyHold / APCE 相对骤降期写入动态原型 P1..P3（用相对比值而非硬下限，避免饿死远景低 APCE 小目标；车辆通道不变）
        const bool pedProtoSafe = vehicleLikeTempl_ ||
            (!gate.occOnlyHold &&
             (preUpdateApceMean <= 1e-3f || dcfOut.apce >= kProtoWriteGuardCfg.pedRelApceMinRatio * preUpdateApceMean));
        if (pedProtoSafe) {
            heliosVerifier_.maybeAddPrototype(
                heliosInt_, bestCx, bestCy, useW, useH, bestEv,
                apceHealthy, dcfOut.peakVal, frameIdx_, vehicleLikeTempl_);
        }
        // 防自污染铁律：sideSnap_ 仅允许在由 T0 锚点建立的连续稳态跟踪期 (stableTrackFrames_ >= 10) 写入，
        // 严禁在仅靠 colorSpecHold / 侧身重捕接管后覆写 sideSnap_（且不触碰车辆通道）
        if (!vehicleLikeTempl_ && stableTrackFrames_ >= 10 &&
            partColArmed && (gate.colorSpecHold || gate.colorTurnHold) &&
            apceHealthy && dcfOut.peakVal >= 0.38f && partColContrast >= 0.075f) {
            float strictMinB = 0.0f;
            const float strictPc = heliosVerifier_.evalPartColorStrict(heliosInt_, bestCx, bestCy, useW, useH, &strictMinB);
            heliosVerifier_.maybeUpdateSideSnap(
                heliosInt_, bestCx, bestCy, useW, useH, bestEv,
                apceHealthy, dcfOut.peakVal, strictPc, strictMinB, partColContrast, frameIdx_);
        }
    }

    const int bw = std::clamp(static_cast<int>(std::lround(useW)), 1, frame.width);
    const int bh = std::clamp(static_cast<int>(std::lround(useH)), 1, frame.height);
    const int bx = std::clamp(static_cast<int>(std::lround(bestCx - static_cast<float>(bw) * 0.5f)),
                              0, std::max(0, frame.width - bw));
    const int by = std::clamp(static_cast<int>(std::lround(bestCy - static_cast<float>(bh) * 0.5f)),
                              0, std::max(0, frame.height - bh));
    const tt::Rect finalBox{ bx, by, bw, bh };

    const double outScore = std::clamp(0.65 + 0.34 * static_cast<double>(effTotal), 0.65, 0.99);
    lastDcfBox_ = finalBox;
    lastDcfScore_ = outScore;
    prevSig_ = sampleFrameSig64(frame, lastDcfBox_);
    hasPrevSig_ = true;
    return { tt::BBox{ finalBox, outScore } };
}

void NccDetector::resetToInitTemplate() {
    if (initTempl_.width <= 0 || initTempl_.height <= 0 ||
        initTempl_.data.size() < static_cast<size_t>(initTempl_.width) * static_cast<size_t>(initTempl_.height)) {
        return;
    }
    rawTempl_ = initTempl_;
    rawHog_ = initHog_;
    heliosVerifier_.resetDynamicSlots();
    lastGoodScale_ = 1.0f;
    lastLockH_ = 0.0f;
    stableTrackFrames_ = 0;
    lostFullFrames_ = 0;
    hasScalePrior_ = false;
}

bool NccDetector::useLastGoodTemplate() {
    if (lastGoodTempl_.width <= 0 || lastGoodTempl_.height <= 0 ||
        lastGoodTempl_.data.size() < static_cast<size_t>(lastGoodTempl_.width) * static_cast<size_t>(lastGoodTempl_.height)) {
        return false;
    }
    rawTempl_ = lastGoodTempl_;
    rawHog_ = tt::detect::computeHogDescriptor(rawTempl_, hogW_, hogH_);
    heliosVerifier_.setWorkingTemplate(rawTempl_);
    return heliosVerifier_.initialized();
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
    rawHog_ = tt::detect::computeHogDescriptor(rawTempl_, hogW_, hogH_);
    heliosVerifier_.setWorkingTemplate(rawTempl_);
    const bool ok = heliosVerifier_.initialized();
    if (ok && saveSnapshot) {
        lastGoodTempl_ = rawTempl_;
    }
    return ok;
}

// 记录全图诊断 Top-5 真实分项（填入 HeliosVerifier 真实 chromaSim，仅无彩色时为 -1.0f）
void NccDetector::recordFullScanDiag(const tt::Image& frame,
                                     const std::vector<HeliosStage2Cand>& stage2,
                                     const std::vector<tt::BBox>& finalOut) const {
    lastFullScanDiag_.clear();
    const size_t limit = std::min<size_t>(5u, stage2.size());
    lastFullScanDiag_.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        const auto& c = stage2[i];
        tt::Image tight = tt::detect::cropImage(frame, c.rect);
        DiagCand dc;
        dc.box = tt::BBox{ c.rect, c.finalScore };
        dc.grayNcc = c.ev.patchZncc;
        dc.gradNcc = c.ev.patchGrad;
        dc.hogSim = c.ev.patchHog;
        dc.gyRatio = tt::detail::computeGyRatio(tight);
        dc.chromaSim = c.ev.useColor ? c.ev.cScore : -1.0f;
        dc.finalScore = static_cast<float>(c.finalScore);
        lastFullScanDiag_.push_back(dc);
    }
    if (!finalOut.empty() && !lastFullScanDiag_.empty() &&
        tt::detect::computeIoU(finalOut[0].rect, lastFullScanDiag_[0].box.rect) > 0.90) {
        lastFullScanDiag_[0].finalScore = static_cast<float>(finalOut[0].score);
        lastFullScanDiag_[0].box.score = finalOut[0].score;
    }
}

// Helios-V12 Core 4 全图 / 大 ROI 双轨两阶段搜索（O(1) 积分图双轨初筛 + 步长自适应精修 + HeliosVerifier 精排）
std::vector<tt::BBox> NccDetector::detectFullFrameHelios(const tt::Image& frame,
                                                         const tt::Rect& region,
                                                         bool isFullFrame) {
    // Step 1: 仅对 searchRegion 建一次积分图（无彩色时自动退化为纯亮度积分图）
    if (!heliosInt_.buildRoi(frame, region, colorFramePtr_, colorFrameW_, colorFrameH_, colorFrameStride_,
                             true, nullptr)) {
        return {};
    }

    const bool useColor = heliosInt_.hasColor && heliosVerifier_.hasColorTemplate();
    const int minDim = std::min(cfg_.minTemplateDim, std::min(rawTempl_.width, rawTempl_.height));

    // Step 2: O(1) 双轨 Stage-1 多尺度初筛（0.35..1.85，minDim >= 16）
    static constexpr float kScales[13] = {
        0.35f, 0.42f, 0.50f, 0.58f, 0.67f, 0.77f, 0.88f, 1.00f, 1.14f, 1.30f, 1.48f, 1.66f, 1.85f
    };

    const ChannelProfile& prof = vehicleLikeTempl_ ? kVehicleProfile : kPedestrianProfile;

    std::vector<tt::BBox>& fusedPool = fusedPoolBuf_;
    std::vector<tt::BBox>& structPool = structPoolBuf_;
    fusedPool.clear();
    structPool.clear();
    if (fusedPool.capacity() < 512u) fusedPool.reserve(512u);
    if (structPool.capacity() < 512u) structPool.reserve(512u);

    auto trimPool = [](std::vector<tt::BBox>& pool) {
        if (pool.size() > 2048u) {
            std::nth_element(pool.begin(), pool.begin() + 512, pool.end(),
                [](const tt::BBox& a, const tt::BBox& b) { return a.score > b.score; });
            pool.resize(512u);
        }
    };

    // 分阶段尺度先验：稳态跟踪后短期丢失 (<=20 帧) 中每 3 帧有 2 帧收窄至 [0.72, 1.38]*lastGoodScale_，
    // 每第 3 帧做带软先验的全尺度兜底，超过 20 帧自动退回全尺度
    bool useScalePrior = false;
    bool narrowScalePass = false;
    if (isFullFrame && !dcfActive_) {
        if (vehicleLikeTempl_) {
            ++lostFullFrames_;
            if (hasScalePrior_) {
                if (lostFullFrames_ > kScalePriorCfg.shortLostMaxFrames) {
                    hasScalePrior_ = false;
                } else {
                    useScalePrior = true;
                    narrowScalePass = (lostFullFrames_ % kScalePriorCfg.fullFallbackPeriod != 0);
                }
            }
            // 车辆分支长时丢失 (>60 帧) 自动清空动态原型 P1..P3 与在线工作槽，阻断跨车污染（行人分支保留原逻辑）
            if (lostFullFrames_ == kScalePriorCfg.vehicleProtoClearFrame) {
                heliosVerifier_.clearDynamicProtos();
            }
        } else if (hasScalePrior_) {
            ++lostFullFrames_;
            if (lostFullFrames_ > kScalePriorCfg.shortLostMaxFrames) {
                hasScalePrior_ = false;
                lostFullFrames_ = 0;
            } else {
                useScalePrior = true;
                narrowScalePass = (lostFullFrames_ % kScalePriorCfg.fullFallbackPeriod != 0);
            }
        }
    }

    int prevBw = -1, prevBh = -1;
    for (float sc : kScales) {
        if (narrowScalePass &&
            (sc < kScalePriorCfg.narrowScaleMinMul * lastGoodScale_ ||
             sc > kScalePriorCfg.narrowScaleMaxMul * lastGoodScale_)) {
            continue;
        }
        const int bw = static_cast<int>(std::lround(static_cast<float>(rawTempl_.width) * sc));
        const int bh = static_cast<int>(std::lround(static_cast<float>(rawTempl_.height) * sc));
        if (bw == prevBw && bh == prevBh) continue;
        const int effMinDim = (isFullFrame && rawTempl_.width >= 32 && rawTempl_.height >= 32) ? std::max(minDim, 20) : minDim;
        if (bw < effMinDim || bh < effMinDim || bw > region.w || bh > region.h) continue;
        prevBw = bw;
        prevBh = bh;

        const int stepX = isFullFrame ? std::max(3, bw / 6) : std::max(2, bw / 7);
        const int stepY = isFullFrame ? std::max(3, bh / 6) : std::max(2, bh / 7);
        const int maxX = region.x + region.w - bw;
        const int maxY = region.y + region.h - bh;
        // 极小尺度先验衰减（防小块背景噪声挤占 Stage-1 Top-K 槽位）
        float scalePrior = (isFullFrame && sc < 0.55f) ? 0.92f : ((isFullFrame && sc > 1.50f) ? 0.95f : 1.0f);
        if (useScalePrior && !narrowScalePass &&
            (sc < kScalePriorCfg.softScaleMinMul * lastGoodScale_ ||
             sc > kScalePriorCfg.softScaleMaxMul * lastGoodScale_)) {
            scalePrior *= kScalePriorCfg.softOutOfRangePenalty;
        }

        tt::detail::HeliosVerifier::Stage1ScaleCtx s1Ctx{};
        const bool fastReady = heliosVerifier_.prepareStage1Scale(heliosInt_, bw, bh, useColor, s1Ctx);
        tt::detail::HeliosVerifier::Stage1RowCtx r1Ctx{};
        const int origX = heliosInt_.originX;

        for (int y = region.y; ; y += stepY) {
            const bool lastY = (y >= maxY);
            const int cy = lastY ? maxY : y;
            if (fastReady) {
                tt::detail::HeliosVerifier::prepareStage1Row(heliosInt_, cy, s1Ctx, r1Ctx);
            }
            for (int x = region.x; ; x += stepX) {
                const bool lastX = (x >= maxX);
                const int cx = lastX ? maxX : x;

                const float sBox = fastReady
                    ? tt::detail::HeliosVerifier::evalStage1BoxFast(cx - origX, s1Ctx, r1Ctx)
                    : heliosVerifier_.evalStage1Box(heliosInt_, cx, cy, bw, bh);
                if (sBox < -1.5f) {
                    if (lastX) break;
                    continue;
                }
                if (useColor) {
                    const float sCol = (fastReady && s1Ctx.colReady)
                        ? tt::detail::HeliosVerifier::evalStage1Color1x3Fast(cx - origX, s1Ctx, r1Ctx)
                        : heliosVerifier_.evalStage1Color1x3(heliosInt_, cx, cy, bw, bh);
                    const float sFused = (0.55f * std::max(0.0f, sBox) + 0.45f * sCol) * scalePrior;
                    if (sFused >= 0.30f) {
                        fusedPool.push_back(tt::BBox{ { cx, cy, bw, bh }, static_cast<double>(sFused) });
                    }
                    if (sBox * scalePrior >= 0.22f) {
                        structPool.push_back(tt::BBox{ { cx, cy, bw, bh }, static_cast<double>(sBox * scalePrior) });
                    }
                } else {
                    if (sBox * scalePrior >= 0.20f) {
                        structPool.push_back(tt::BBox{ { cx, cy, bw, bh }, static_cast<double>(sBox * scalePrior) });
                    }
                }
                if (lastX) break;
            }
            if (lastY) break;
        }
        trimPool(fusedPool);
        trimPool(structPool);
    }

    // 空间 NMS (IoU > 0.35) + 双轨并集：有色 Top-14 fused U Top-6 struct；纯灰度 Top-20 struct
    std::vector<tt::BBox> stage1;
    if (useColor) {
        std::vector<tt::BBox> nmsFused = tt::detect::nms(fusedPool, 0.35);
        if (nmsFused.size() > 14u) nmsFused.resize(14u);
        std::vector<tt::BBox> nmsStruct = tt::detect::nms(structPool, 0.35);
        if (nmsStruct.size() > 6u) nmsStruct.resize(6u);

        stage1 = std::move(nmsFused);
        for (const auto& s : nmsStruct) {
            bool dup = false;
            for (const auto& f : stage1) {
                if (tt::detect::computeIoU(s.rect, f.rect) > 0.50) { dup = true; break; }
            }
            if (!dup) stage1.push_back(s);
        }
    } else {
        stage1 = tt::detect::nms(structPool, 0.35);
        if (stage1.size() > 20u) stage1.resize(20u);
    }
    if (stage1.empty()) return {};

    // Step 3: Stage-2 步长自适应十字精修 + Top-3 尺度微调 + Top-2 宽高比微调 + HeliosVerifier 精排
    auto makeRectClamped = [&](float cx, float cy, float w, float h) -> tt::Rect {
        const int rw = std::clamp(static_cast<int>(std::lround(w)), 1, region.w);
        const int rh = std::clamp(static_cast<int>(std::lround(h)), 1, region.h);
        const int rx = std::clamp(static_cast<int>(std::lround(cx - static_cast<float>(rw) * 0.5f)),
                                  region.x, region.x + region.w - rw);
        const int ry = std::clamp(static_cast<int>(std::lround(cy - static_cast<float>(rh) * 0.5f)),
                                  region.y, region.y + region.h - rh);
        return { rx, ry, rw, rh };
    };

    auto refineCross = [&](HeliosStage2Cand& c, int step, int maxIters) {
        if (step <= 0) return;
        const float minCx = static_cast<float>(region.x) + c.w * 0.5f;
        const float maxCx = static_cast<float>(region.x + region.w) - c.w * 0.5f;
        const float minCy = static_cast<float>(region.y) + c.h * 0.5f;
        const float maxCy = static_cast<float>(region.y + region.h) - c.h * 0.5f;
        static constexpr int kDx[4] = { -1, 1, 0, 0 };
        static constexpr int kDy[4] = { 0, 0, -1, 1 };
        for (int iter = 0; iter < maxIters; ++iter) {
            bool moved = false;
            const float baseCx = c.cx;
            const float baseCy = c.cy;
            for (int d = 0; d < 4; ++d) {
                const float nx = std::clamp(baseCx + static_cast<float>(kDx[d] * step), minCx, maxCx);
                const float ny = std::clamp(baseCy + static_cast<float>(kDy[d] * step), minCy, maxCy);
                if (nx == baseCx && ny == baseCy) continue;
                const auto ev = heliosVerifier_.eval(heliosInt_, nx, ny, c.w, c.h, frameIdx_);
                if (ev.total > c.ev.total) {
                    c.ev = ev;
                    c.cx = nx;
                    c.cy = ny;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    };

    std::vector<HeliosStage2Cand>& stage2 = stage2Buf_;
    stage2.clear();
    if (stage2.capacity() < stage1.size()) stage2.reserve(stage1.size());
    for (const auto& s1 : stage1) {
        HeliosStage2Cand c;
        c.w = static_cast<float>(s1.rect.w);
        c.h = static_cast<float>(s1.rect.h);
        c.cx = static_cast<float>(s1.rect.x) + c.w * 0.5f;
        c.cy = static_cast<float>(s1.rect.y) + c.h * 0.5f;
        c.ev = heliosVerifier_.eval(heliosInt_, c.cx, c.cy, c.w, c.h, frameIdx_);

        const int step1 = std::max(2, std::min(s1.rect.w, s1.rect.h) / 10);
        const int step2 = std::max(1, step1 / 2);
        refineCross(c, step1, 2);
        refineCross(c, step2, 2);
        c.rect = makeRectClamped(c.cx, c.cy, c.w, c.h);
        stage2.push_back(c);
    }

    std::sort(stage2.begin(), stage2.end(),
        [](const HeliosStage2Cand& a, const HeliosStage2Cand& b) { return a.ev.total > b.ev.total; });

    // Top-3 细步长十字收敛（±2px -> ±1px）+ 尺度/原模板尺度恢复 + 宽高比微调 + 最终 ±2px/±1px 复精修
    const size_t scaleCount = std::min<size_t>(3u, stage2.size());
    for (size_t i = 0; i < scaleCount; ++i) {
        auto& c = stage2[i];
        int fStep = std::max(2, std::min(static_cast<int>(c.w), static_cast<int>(c.h)) / 20);
        while (fStep > 2) {
            refineCross(c, fStep, 2);
            fStep /= 2;
        }
        refineCross(c, 2, 3);
        refineCross(c, 1, 6);

        static constexpr float kFineScales[6] = { 0.86f, 0.92f, 0.96f, 1.04f, 1.08f, 1.15f };
        const float origW = c.w;
        const float origH = c.h;
        for (float mul : kFineScales) {
            const float nw = std::clamp(origW * mul, static_cast<float>(minDim), static_cast<float>(region.w));
            const float nh = std::clamp(origH * mul, static_cast<float>(minDim), static_cast<float>(region.h));
            const auto ev = heliosVerifier_.eval(heliosInt_, c.cx, c.cy, nw, nh, frameIdx_);
            if (ev.total > c.ev.total + 0.002f) {
                c.ev = ev;
                c.w = nw;
                c.h = nh;
            }
        }
        // 防止 Stage-1 NMS 中相邻尺度 (0.88x/1.14x) 抑制 1.00x 原尺度，直接复核原模板尺寸并精修位置
        if (rawTempl_.width >= minDim && rawTempl_.height >= minDim &&
            rawTempl_.width <= region.w && rawTempl_.height <= region.h &&
            (std::fabs(c.w - static_cast<float>(rawTempl_.width)) > 1.0f ||
             std::fabs(c.h - static_cast<float>(rawTempl_.height)) > 1.0f)) {
            HeliosStage2Cand unitC = c;
            unitC.w = static_cast<float>(rawTempl_.width);
            unitC.h = static_cast<float>(rawTempl_.height);
            unitC.cx = std::clamp(unitC.cx, static_cast<float>(region.x) + unitC.w * 0.5f,
                                  static_cast<float>(region.x + region.w) - unitC.w * 0.5f);
            unitC.cy = std::clamp(unitC.cy, static_cast<float>(region.y) + unitC.h * 0.5f,
                                  static_cast<float>(region.y + region.h) - unitC.h * 0.5f);
            unitC.ev = heliosVerifier_.eval(heliosInt_, unitC.cx, unitC.cy, unitC.w, unitC.h, frameIdx_);
            refineCross(unitC, 2, 2);
            refineCross(unitC, 1, 4);
            if (unitC.ev.total > c.ev.total) {
                c = unitC;
            }
        }
        if (isFullFrame && i < 2u) {
            static constexpr float kAspectW[2] = { 0.88f, 1.14f };
            const float baseW = c.w;
            for (float wm : kAspectW) {
                const float nw = std::clamp(baseW * wm, static_cast<float>(minDim), static_cast<float>(region.w));
                const auto ev = heliosVerifier_.eval(heliosInt_, c.cx, c.cy, nw, c.h, frameIdx_);
                if (ev.total > c.ev.total + 0.002f) {
                    c.ev = ev;
                    c.w = nw;
                }
            }
        }
        refineCross(c, 2, 2);
        refineCross(c, 1, 4);
        c.rect = makeRectClamped(c.cx, c.cy, c.w, c.h);
    }

    // 按重叠去重后执行：先惩罚（T0 锚点 + 极小尺度压制）-> 再算非重叠 totalMargin -> 再标定（对齐 high=0.60）
    std::sort(stage2.begin(), stage2.end(),
        [](const HeliosStage2Cand& a, const HeliosStage2Cand& b) { return a.ev.total > b.ev.total; });

    // 非全图局部搜索中，16x24 网格在大尺寸块上存在 ±1~2px 平顶；同尺度 Top-1 追加轻量像素级 ZNCC 对齐防在线更新累积漂移
    if (!isFullFrame && !stage2.empty() &&
        stage2[0].rect.w == rawTempl_.width && stage2[0].rect.h == rawTempl_.height &&
        stage2[0].ev.structS >= 0.35f &&
        rawTempl_.width > 0 && rawTempl_.height > 0 &&
        rawTempl_.data.size() >= static_cast<size_t>(rawTempl_.width) * static_cast<size_t>(rawTempl_.height) &&
        rawTempl_.width <= region.w && rawTempl_.height <= region.h) {
        auto& topC = stage2[0];
        const int rw = rawTempl_.width;
        const int rh = rawTempl_.height;
        const int sx = std::max(1, rw / 50);
        const int sy = std::max(1, rh / 50);
        auto evalPixZncc = [&](int rx, int ry) -> float {
            double sumT = 0.0, sumI = 0.0, sumTT = 0.0, sumII = 0.0, sumTI = 0.0;
            int cnt = 0;
            for (int y = 0; y < rh; y += sy) {
                const unsigned char* tRow = rawTempl_.data.data() + static_cast<size_t>(y) * static_cast<size_t>(rw);
                const unsigned char* fRow = frame.data.data()
                    + static_cast<size_t>(ry + y) * static_cast<size_t>(frame.width) + static_cast<size_t>(rx);
                for (int x = 0; x < rw; x += sx) {
                    const double tv = static_cast<double>(tRow[x]);
                    const double iv = static_cast<double>(fRow[x]);
                    sumT += tv;
                    sumI += iv;
                    sumTT += tv * tv;
                    sumII += iv * iv;
                    sumTI += tv * iv;
                    ++cnt;
                }
            }
            if (cnt <= 4) return -1.0f;
            const double invN = 1.0 / static_cast<double>(cnt);
            const double varT = sumTT - sumT * sumT * invN;
            const double varI = sumII - sumI * sumI * invN;
            if (varT <= 1e-6 || varI <= 1e-6) return 0.0f;
            const double cov = sumTI - sumT * sumI * invN;
            return static_cast<float>(cov / std::sqrt(varT * varI));
        };

        const int minRx = region.x;
        const int maxRx = region.x + region.w - rw;
        const int minRy = region.y;
        const int maxRy = region.y + region.h - rh;
        int bestX = std::clamp(topC.rect.x, minRx, maxRx);
        int bestY = std::clamp(topC.rect.y, minRy, maxRy);
        const float origZ = evalPixZncc(bestX, bestY);
        float bestZ = origZ;

        auto climbPix = [&](int step, int maxIters) {
            for (int it = 0; it < maxIters; ++it) {
                bool moved = false;
                const int bx = bestX;
                const int by = bestY;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = std::clamp(bx + dx * step, minRx, maxRx);
                        const int ny = std::clamp(by + dy * step, minRy, maxRy);
                        if (nx == bx && ny == by) continue;
                        const float z = evalPixZncc(nx, ny);
                        if (z > bestZ) {
                            bestZ = z;
                            bestX = nx;
                            bestY = ny;
                            moved = true;
                        }
                    }
                }
                if (!moved) break;
            }
        };
        climbPix(2, 3);
        climbPix(1, 4);

        if ((bestX != topC.rect.x || bestY != topC.rect.y) && bestZ > origZ + 0.002f) {
            const float nCx = static_cast<float>(bestX) + static_cast<float>(rw) * 0.5f;
            const float nCy = static_cast<float>(bestY) + static_cast<float>(rh) * 0.5f;
            const auto newEv = heliosVerifier_.eval(heliosInt_, nCx, nCy, topC.w, topC.h, frameIdx_);
            if (newEv.total >= topC.ev.total - 0.03f) {
                topC.cx = nCx;
                topC.cy = nCy;
                topC.ev = newEv;
                topC.rect = tt::Rect{ bestX, bestY, rw, rh };
            }
        }
    }

    std::vector<HeliosStage2Cand>& dedup = dedupBuf_;
    dedup.clear();
    if (dedup.capacity() < stage2.size()) dedup.reserve(stage2.size());
    for (const auto& c : stage2) {
        bool overlap = false;
        for (const auto& kept : dedup) {
            if (tt::detect::computeIoU(c.rect, kept.rect) > cfg_.nmsIoU) { overlap = true; break; }
        }
        if (!overlap) dedup.push_back(c);
    }

    auto isCoarseSilhouette = [&](const tt::detail::HeliosVerifier::EvalResult& ev) -> bool {
        return prof.enableCoarseSilhouetteGate &&
               (ev.patchZncc >= prof.coarseSilZnccMin) &&
               (ev.patchGrad < prof.coarseSilGradMax) &&
               ((ev.patchZncc - ev.patchGrad) >= prof.coarseSilDiffMin);
    };

    baseScoresBuf_.assign(dedup.size(), 0.0);
    t0AnchorsBuf_.assign(dedup.size(), 0.0f);
    structEscapesBuf_.assign(dedup.size(), 0u);
    for (size_t i = 0; i < dedup.size(); ++i) {
        float secondStruct = 0.0f;
        for (size_t j = 0; j < dedup.size(); ++j) {
            if (i == j) continue;
            if (tt::detect::computeIoU(dedup[i].rect, dedup[j].rect) < 0.20) {
                secondStruct = std::max(secondStruct, dedup[j].ev.structS);
            }
        }
        const float structMargin = dedup[i].ev.structS - secondStruct;
        double baseSc = static_cast<double>(dedup[i].ev.total);

        // 车辆分支粗轮廓高 ZNCC 但细粒度梯度严重脱节判定（同类异车/暗影靠明暗块分布拉高 ZNCC，但内部边缘梯度明显对不上）
        const bool coarseSilhouetteOnly = isFullFrame && isCoarseSilhouette(dedup[i].ev);
        // 非否决结构逃生舱：多线索结构（含梯度/HOG/3段部件）显著突出时绕过色彩冲突衰减（容忍模板与视频衣物色差）
        const bool structEscape = dedup[i].ev.useColor && !coarseSilhouetteOnly && (structMargin >= 0.10f) && (
            (dedup[i].ev.structS >= 0.64f && dedup[i].ev.patchZncc >= 0.34f && dedup[i].ev.phi2d >= 0.26f) ||
            (dedup[i].ev.structS >= 0.58f && dedup[i].ev.patchGrad >= 0.44f && dedup[i].ev.patchHog >= 0.50f &&
             dedup[i].ev.phi2d >= 0.25f && dedup[i].ev.partScore >= 0.58f));
        structEscapesBuf_[i] = structEscape ? 1u : 0u;
        if (structEscape) {
            baseSc = std::max(baseSc, static_cast<double>(dedup[i].ev.structS));
        }

        const float t0Anchor = isFullFrame ? std::max(dedup[i].ev.s0, 0.85f * dedup[i].ev.sFlip) : std::max(dedup[i].ev.s0, 0.97f * dedup[i].ev.sFlip);
        t0AnchorsBuf_[i] = t0Anchor;
        float candPartCol = 0.0f;
        float candMinBand = 0.0f;
        float candPartContrast = 0.0f;
        float candSideSnap = 0.0f;
        bool colorSpecCand = false;
        bool sideReentryCand = false;
        if (isFullFrame && dedup[i].ev.useColor && heliosVerifier_.isPartColorArmed() &&
            heliosVerifier_.templateChromaConf() >= kColorSpecReacqCfg.minChromaConf) {
            candPartCol = heliosVerifier_.evalPartColorStrict(heliosInt_, dedup[i].cx, dedup[i].cy, dedup[i].w, dedup[i].h, &candMinBand);
            candPartContrast = heliosVerifier_.evalPartColorContrast(heliosInt_, dedup[i].cx, dedup[i].cy, dedup[i].w, dedup[i].h);
            const float effSideGateZ0 = vehicleLikeTempl_ ? kColorSpecReacqCfg.sideGateZ0 : kColorSpecReacqCfg.sideStrongMinZ0;
            const bool colorGatePass = (candPartCol >= kColorSpecReacqCfg.sideGatePartCol) &&
                                       (candMinBand >= kColorSpecReacqCfg.sideGateMinBand) &&
                                       (candPartContrast >= kColorSpecReacqCfg.sideGateContrast) &&
                                       (dedup[i].ev.cScore >= kColorSpecReacqCfg.sideGateCScore) &&
                                       (dedup[i].ev.z0 >= effSideGateZ0) &&
                                       (dedup[i].ev.phi2d >= kColorSpecReacqCfg.sideGatePhi2d) &&
                                       (t0Anchor >= kColorSpecReacqCfg.sideGateT0Anchor);
            if (colorGatePass && heliosVerifier_.hasSideSnap()) {
                candSideSnap = heliosVerifier_.evalSideSnapStruct(heliosInt_, dedup[i].cx, dedup[i].cy, dedup[i].w, dedup[i].h);
            }
            const float effStruct = std::max(dedup[i].ev.structS, candSideSnap);
            colorSpecCand = (candPartCol >= kColorSpecReacqCfg.minPartCol) &&
                            (candMinBand >= kColorSpecReacqCfg.minBand) &&
                            (candPartContrast >= kColorSpecReacqCfg.minContrast) &&
                            (dedup[i].ev.cScore >= kColorSpecReacqCfg.minCScore) &&
                            (dedup[i].ev.z0 >= kColorSpecReacqCfg.minZ0) &&
                            (effStruct >= kColorSpecReacqCfg.minEffStruct) &&
                            (dedup[i].ev.phi2d >= kColorSpecReacqCfg.minPhi2d) &&
                            (t0Anchor >= kColorSpecReacqCfg.minT0Anchor);
            sideReentryCand = !vehicleLikeTempl_ && heliosVerifier_.hasSideSnap() &&
                              (candSideSnap >= kColorSpecReacqCfg.sideStrongMinStruct) &&
                              (candPartCol >= kColorSpecReacqCfg.sideStrongMinPartCol) &&
                              (candMinBand >= kColorSpecReacqCfg.sideStrongMinBand) &&
                              (candPartContrast >= kColorSpecReacqCfg.sideStrongMinContrast) &&
                              (dedup[i].ev.cScore >= kColorSpecReacqCfg.sideStrongMinCScore) &&
                              (dedup[i].ev.z0 >= kColorSpecReacqCfg.sideStrongMinZ0) &&
                              (t0Anchor >= kColorSpecReacqCfg.sideStrongMinT0Anchor) &&
                              (dedup[i].ev.phi2d >= kColorSpecReacqCfg.sideStrongMinPhi2d);
        }
        dedup[i].colorSpecCand = colorSpecCand;
        dedup[i].sideReentryCand = sideReentryCand;
        const bool anyColorSpecCand = colorSpecCand || sideReentryCand;
        if (isFullFrame) {
            if ((!anyColorSpecCand && t0Anchor < 0.26f) || dedup[i].ev.phi2d < 0.18f) {
                baseSc *= 0.65;
            }
            // 结构未达高置信逃生舱且颜色明显冲突时压制误锁；高置信多线索结构不被颜色一票否决
            if (!structEscape && dedup[i].ev.useColor) {
                if (prof.enableHardLowZ0Penalty && dedup[i].ev.z0 < prof.hardLowZ0Thresh) {
                    baseSc *= prof.hardLowZ0Penalty;
                } else if (heliosVerifier_.templateChromaConf() >= kColorSpecReacqCfg.minChromaConf &&
                           dedup[i].ev.z0 < prof.chromaticZ0Thresh) {
                    baseSc *= prof.chromaticZ0Penalty;
                }
            }
            if (!anyColorSpecCand && coarseSilhouetteOnly) {
                baseSc *= prof.coarseSilPenalty;
            }
            const float relScale = std::min(
                dedup[i].w / static_cast<float>(std::max(1, rawTempl_.width)),
                dedup[i].h / static_cast<float>(std::max(1, rawTempl_.height)));
            const bool smallScaleRelief =
                (dedup[i].ev.patchZncc >= prof.smallScaleZnccRelief) &&
                (t0Anchor >= prof.smallScaleT0Relief) &&
                (!prof.smallScaleRequireGradAndColor ||
                 (dedup[i].ev.patchGrad >= prof.smallScaleGradRelief &&
                  (!dedup[i].ev.useColor || dedup[i].ev.z0 >= prof.smallScaleZ0Relief || structEscape)));
            if (relScale < prof.smallScaleThresh && !smallScaleRelief) {
                baseSc *= prof.smallScalePenalty;
            }
        }
        if (anyColorSpecCand) {
            const float sideGain = (candSideSnap > dedup[i].ev.structS)
                ? std::clamp(0.45f * (candSideSnap - dedup[i].ev.structS), 0.0f, 0.10f)
                : 0.0f;
            baseSc += static_cast<double>(std::clamp(0.32f * (candPartCol - 0.50f), 0.0f, 0.13f) + sideGain);
        } else if (useScalePrior && dedup[i].ev.useColor && heliosVerifier_.hasPartColor() &&
            heliosVerifier_.templateChromaConf() >= 0.25f) {
            const float pc = heliosVerifier_.evalPartColor(heliosInt_, dedup[i].cx, dedup[i].cy, dedup[i].w, dedup[i].h);
            baseSc += static_cast<double>(std::clamp(0.06f * (pc - 0.50f), -0.03f, 0.04f));
        }
        baseScoresBuf_[i] = baseSc;
    }

    marginsBuf_.assign(dedup.size(), 0.0);
    for (size_t i = 0; i < dedup.size(); ++i) {
        double secondBaseSc = 0.0;
        for (size_t j = 0; j < dedup.size(); ++j) {
            if (i == j) continue;
            if (tt::detect::computeIoU(dedup[i].rect, dedup[j].rect) < 0.20) {
                secondBaseSc = std::max(secondBaseSc, baseScoresBuf_[j]);
            }
        }
        marginsBuf_[i] = baseScoresBuf_[i] - secondBaseSc;
        double sc = baseScoresBuf_[i];
        const bool boostColorOk = !dedup[i].ev.useColor ||
            (prof.boostAllowStructEscape && structEscapesBuf_[i] != 0u) ||
            (dedup[i].ev.cScore >= prof.boostCScoreMin &&
             (!prof.boostRequireZ0 || dedup[i].ev.z0 >= prof.boostZ0Min));
        if (isFullFrame &&
            dedup[i].ev.structS >= prof.boostStructMin &&
            dedup[i].ev.patchZncc >= prof.boostZnccMin &&
            dedup[i].ev.patchGrad >= prof.boostGradMin &&
            dedup[i].ev.patchHog >= prof.boostHogMin &&
            t0AnchorsBuf_[i] >= prof.boostT0Min &&
            marginsBuf_[i] >= prof.boostMarginMin &&
            boostColorOk) {
            sc += std::min(prof.boostGainCap, prof.boostGainSlope * (marginsBuf_[i] - prof.boostGainBase));
        }
        dedup[i].finalScore = std::clamp(sc, -1.0, 1.0);
    }

    orderBuf_.resize(dedup.size());
    for (size_t i = 0; i < dedup.size(); ++i) orderBuf_[i] = i;
    std::sort(orderBuf_.begin(), orderBuf_.end(),
        [&](size_t a, size_t b) { return dedup[a].finalScore > dedup[b].finalScore; });
    sortedDedupBuf_.clear();
    sortedMarginsBuf_.clear();
    if (sortedDedupBuf_.capacity() < dedup.size()) sortedDedupBuf_.reserve(dedup.size());
    if (sortedMarginsBuf_.capacity() < dedup.size()) sortedMarginsBuf_.reserve(dedup.size());
    for (size_t idx : orderBuf_) {
        sortedDedupBuf_.push_back(dedup[idx]);
        sortedMarginsBuf_.push_back(marginsBuf_[idx]);
    }
    dedup.swap(sortedDedupBuf_);

    // 全图 Track-Before-Detect (TBD) 时序确认：
    // 1) 强置信目标 (>=0.72) 单帧秒锁；
    // 2) 中等边界候选 (0.60..0.72) 需跨 >=2 个唯一帧时空连续且具区分度，过滤单帧误锁/灰背景抖动；
    // 3) 显著突出但被半遮挡的目标 (0.44..0.60, margin>=0.14) 经 >=3 个唯一帧连续确认后提权锁定。
    bool isUniqueFrame = true;
    if (isFullFrame && !dcfActive_ && !dedup.empty()) {
        auto& top = dedup[0];
        const double topMargin = sortedMarginsBuf_[0];
        const auto curSig = sampleFrameSig64(frame, tt::Rect{ 0, 0, 0, 0 });
        if (hasTbdSig_) {
            int maxD = 0;
            for (size_t k = 0; k < 64u; ++k) {
                maxD = std::max(maxD, std::abs(static_cast<int>(curSig[k]) - static_cast<int>(tbdFrameSig_[k])));
            }
            if (maxD <= 1) isUniqueFrame = false;
        }
        if (isUniqueFrame) {
            tbdFrameSig_ = curSig;
            hasTbdSig_ = true;
            const bool candWorthTracking = (top.finalScore >= 0.42 && topMargin >= 0.11);
            if (candWorthTracking) {
                bool matched = false;
                if (tbdValid_) {
                    const float prevCx = tbdRect_.x + tbdRect_.w * 0.5f;
                    const float prevCy = tbdRect_.y + tbdRect_.h * 0.5f;
                    const float dist = std::hypot(top.cx - prevCx, top.cy - prevCy);
                    const float maxDist = std::max(24.0f, 0.70f * std::max(top.w, top.h));
                    const float scaleRatio = (tbdRect_.h > 0) ? (top.h / static_cast<float>(tbdRect_.h)) : 1.0f;
                    if (dist <= maxDist && scaleRatio >= 0.65f && scaleRatio <= 1.55f) {
                        matched = true;
                    }
                }
                if (matched) {
                    tbdHits_ = std::min(tbdHits_ + 1, 10);
                    tbdMisses_ = 0;
                    tbdRect_ = top.rect;
                } else if (tbdValid_ && tbdMisses_ == 0 && tbdHits_ >= 2) {
                    ++tbdMisses_;
                } else {
                    tbdValid_ = true;
                    tbdRect_ = top.rect;
                    tbdStartCx_ = top.cx;
                    tbdStartCy_ = top.cy;
                    tbdHits_ = 1;
                    tbdMisses_ = 0;
                }
            } else if (tbdValid_) {
                if (++tbdMisses_ >= 2) {
                    tbdValid_ = false;
                    tbdHits_ = 0;
                    tbdMisses_ = 0;
                }
            }
        }

        const float netDisp = tbdValid_
            ? std::hypot(top.cx - tbdStartCx_, top.cy - tbdStartCy_)
            : 0.0f;
        // 直接复用 Stage-2 已缓存的 colorSpecCand / sideReentryCand，消除重复提特征开销
        const bool colorSpecReacqOk = top.colorSpecCand &&
            (top.finalScore >= 0.48 && top.finalScore < 0.72) &&
            (tbdHits_ >= 2) && (netDisp >= 3.0f) && (topMargin >= 0.12);
        const bool sideReentryReacqOk = top.sideReentryCand &&
            (top.finalScore >= 0.48 && top.finalScore < 0.72) &&
            (tbdHits_ >= kColorSpecReacqCfg.sideStrongMinTbdHits) && (netDisp >= 3.0f) && (topMargin >= 0.12);
        if (top.finalScore >= 0.60 && top.finalScore < 0.72) {
            // 边界候选需跨帧连续 + 显著区分度 + 非纯镜像伪匹配 (s0 >= 0.35，或稳态颜色/侧身强结构重捕确认)
            const bool confirmed = (tbdHits_ >= 2 && topMargin >= 0.12 &&
                                    (top.ev.s0 >= 0.35f || colorSpecReacqOk || sideReentryReacqOk));
            if (!confirmed) {
                top.finalScore = std::min(top.finalScore, 0.55);
            }
        } else if (top.finalScore >= 0.42 && top.finalScore < 0.60) {
            // 半遮挡目标冷启动：可见半身高保真 + 正向原型吻合 + 真实运动 + 跨帧显著突出
            const bool topCoarseSilhouette = isCoarseSilhouette(top.ev);
            const bool occludedConfirmed =
                !topCoarseSilhouette &&
                (tbdHits_ >= prof.tbdOccMinHits) &&
                (netDisp >= prof.tbdOccMinDisp) &&
                (topMargin >= prof.tbdOccMinMargin) &&
                (top.ev.partScore >= prof.tbdOccMinPart) &&
                (top.ev.s0 >= prof.tbdOccMinS0) &&
                (top.ev.patchGrad >= prof.tbdOccMinGrad) &&
                (!prof.tbdOccCheckExtra ||
                 ((top.ev.patchHog >= prof.tbdOccMinHog) &&
                  (top.ev.phi2d >= prof.tbdOccMinPhi2d) &&
                  (!top.ev.useColor || (top.ev.z0 >= prof.tbdOccMinZ0 && top.ev.cScore >= prof.tbdOccMinCScore))));
            if (occludedConfirmed || colorSpecReacqOk || sideReentryReacqOk) {
                top.finalScore = std::max(top.finalScore, 0.62);
            }
        }
    }

    std::vector<tt::BBox> out;
    out.reserve(dedup.size());
    for (const auto& c : dedup) {
        if (c.finalScore >= cfg_.scoreThreshold) {
            out.push_back(tt::BBox{ c.rect, c.finalScore });
        }
    }
    out = tt::detect::nms(std::move(out), cfg_.nmsIoU);
    if (isFullFrame) {
        tt::detail::applyMarginGate(out);
    }
    if (isFullFrame && !dcfActive_) {
        const bool fullLocked = (!out.empty() && out[0].score >= 0.60);
        if (!fullLocked && hsEnabled_ && !vehicleLikeTempl_) {
            tt::BBox hsOut{};
            if (runHeadShoulderFallback(frame, region, isUniqueFrame, hsOut)) {
                hsPendingLock_ = true;
                out.clear();
                out.push_back(hsOut);
            } else {
                hsPendingLock_ = false;
            }
        } else {
            hsPendingLock_ = false;
            hsTbdValid_ = false;
            hsTbdHits_ = 0;
        }
    }
    if (diagEnabled_ && !dcfActive_) {
        recordFullScanDiag(frame, dedup, out);
    }
    if (out.size() > 3u) out.resize(3u);
    return out;
}

// 高瘦行人上 40% 头肩子模板降频兜底：直接复用当前帧已建好的 heliosInt_，每 5 帧 LOST 触发一次，严格门控 + 2 帧 TBD 确认
bool NccDetector::runHeadShoulderFallback(const tt::Image& frame,
                                          const tt::Rect& region,
                                          bool isUniqueFrame,
                                          tt::BBox& outBox) {
    if (!hsEnabled_ || vehicleLikeTempl_ || !heliosInt_.valid() ||
        hsInitTempl_.width <= 0 || hsInitTempl_.height <= 0) {
        return false;
    }

    // 仅在唯一帧递增节流计数；前 4 帧让位给常规整框冷启动，之后每 5 帧执行一次全图头肩扫描（命中首帧后次帧立即验证）
    if (!isUniqueFrame) {
        return false;
    }
    ++hsLostTick_;
    if (!hsTbdValid_ && (hsLostTick_ < kHsFallbackCfg.lostThrottlePeriod ||
                         (hsLostTick_ % kHsFallbackCfg.lostThrottlePeriod != 0))) {
        return false;
    }

    const bool useColor = heliosInt_.hasColor && hsVerifier_.hasColorTemplate();
    static constexpr float kHsScales[11] = {
        0.42f, 0.50f, 0.58f, 0.67f, 0.77f, 0.88f, 1.00f, 1.14f, 1.30f, 1.48f, 1.66f
    };

    fusedPoolBuf_.clear();
    structPoolBuf_.clear();
    auto trimPool = [](std::vector<tt::BBox>& pool) {
        if (pool.size() > 2048u) {
            std::nth_element(pool.begin(), pool.begin() + 512, pool.end(),
                [](const tt::BBox& a, const tt::BBox& b) { return a.score > b.score; });
            pool.resize(512u);
        }
    };

    int prevBw = -1, prevBh = -1;
    for (float sc : kHsScales) {
        const int bw = static_cast<int>(std::lround(static_cast<float>(hsInitTempl_.width) * sc));
        const int bh = static_cast<int>(std::lround(static_cast<float>(hsInitTempl_.height) * sc));
        if (bw == prevBw && bh == prevBh) continue;
        if (bw < kHsFallbackCfg.minScanDim || bh < kHsFallbackCfg.minScanDim ||
            bw > region.w || bh > region.h) {
            continue;
        }
        prevBw = bw;
        prevBh = bh;

        const int stepX = std::max(4, bw / 5);
        const int stepY = std::max(4, bh / 5);
        const int maxX = region.x + region.w - bw;
        const int maxY = region.y + region.h - bh;
        tt::detail::HeliosVerifier::Stage1ScaleCtx s1Ctx{};
        const bool fastReady = hsVerifier_.prepareStage1Scale(heliosInt_, bw, bh, useColor, s1Ctx);
        tt::detail::HeliosVerifier::Stage1RowCtx r1Ctx{};
        const int origX = heliosInt_.originX;
        for (int y = region.y; ; y += stepY) {
            const bool lastY = (y >= maxY);
            const int cy = lastY ? maxY : y;
            if (fastReady) {
                tt::detail::HeliosVerifier::prepareStage1Row(heliosInt_, cy, s1Ctx, r1Ctx);
            }
            for (int x = region.x; ; x += stepX) {
                const bool lastX = (x >= maxX);
                const int cx = lastX ? maxX : x;
                const float sBox = fastReady
                    ? tt::detail::HeliosVerifier::evalStage1BoxFast(cx - origX, s1Ctx, r1Ctx)
                    : hsVerifier_.evalStage1Box(heliosInt_, cx, cy, bw, bh);
                if (sBox < -1.5f) {
                    if (lastX) break;
                    continue;
                }
                if (useColor) {
                    const float sCol = (fastReady && s1Ctx.colReady)
                        ? tt::detail::HeliosVerifier::evalStage1Color1x3Fast(cx - origX, s1Ctx, r1Ctx)
                        : hsVerifier_.evalStage1Color1x3(heliosInt_, cx, cy, bw, bh);
                    const float sFused = 0.55f * std::max(0.0f, sBox) + 0.45f * sCol;
                    if (sFused >= 0.36f) {
                        fusedPoolBuf_.push_back(tt::BBox{ { cx, cy, bw, bh }, static_cast<double>(sFused) });
                    }
                    if (sBox >= 0.30f) {
                        structPoolBuf_.push_back(tt::BBox{ { cx, cy, bw, bh }, static_cast<double>(sBox) });
                    }
                } else if (sBox >= 0.28f) {
                    structPoolBuf_.push_back(tt::BBox{ { cx, cy, bw, bh }, static_cast<double>(sBox) });
                }
                if (lastX) break;
            }
            if (lastY) break;
        }
        trimPool(fusedPoolBuf_);
        trimPool(structPoolBuf_);
    }

    std::vector<tt::BBox> stage1;
    if (useColor) {
        std::vector<tt::BBox> nmsF = tt::detect::nms(fusedPoolBuf_, 0.35);
        if (nmsF.size() > 10u) nmsF.resize(10u);
        std::vector<tt::BBox> nmsS = tt::detect::nms(structPoolBuf_, 0.35);
        if (nmsS.size() > 4u) nmsS.resize(4u);
        stage1 = std::move(nmsF);
        for (const auto& s : nmsS) {
            bool dup = false;
            for (const auto& f : stage1) {
                if (tt::detect::computeIoU(s.rect, f.rect) > 0.50) { dup = true; break; }
            }
            if (!dup) stage1.push_back(s);
        }
    } else {
        stage1 = tt::detect::nms(structPoolBuf_, 0.35);
        if (stage1.size() > 14u) stage1.resize(14u);
    }
    if (stage1.empty()) {
        hsTbdValid_ = false;
        hsTbdHits_ = 0;
        return false;
    }

    auto makeRectClamped = [&](float cx, float cy, float w, float h) -> tt::Rect {
        const int rw = std::clamp(static_cast<int>(std::lround(w)), 1, region.w);
        const int rh = std::clamp(static_cast<int>(std::lround(h)), 1, region.h);
        const int rx = std::clamp(static_cast<int>(std::lround(cx - static_cast<float>(rw) * 0.5f)),
                                  region.x, region.x + region.w - rw);
        const int ry = std::clamp(static_cast<int>(std::lround(cy - static_cast<float>(rh) * 0.5f)),
                                  region.y, region.y + region.h - rh);
        return { rx, ry, rw, rh };
    };
    auto refineHsCross = [&](HeliosStage2Cand& c, int step, int maxIters) {
        if (step <= 0) return;
        const float minCx = static_cast<float>(region.x) + c.w * 0.5f;
        const float maxCx = static_cast<float>(region.x + region.w) - c.w * 0.5f;
        const float minCy = static_cast<float>(region.y) + c.h * 0.5f;
        const float maxCy = static_cast<float>(region.y + region.h) - c.h * 0.5f;
        static constexpr int kDx[4] = { -1, 1, 0, 0 };
        static constexpr int kDy[4] = { 0, 0, -1, 1 };
        for (int it = 0; it < maxIters; ++it) {
            bool moved = false;
            const float bx = c.cx, by = c.cy;
            for (int d = 0; d < 4; ++d) {
                const float nx = std::clamp(bx + static_cast<float>(kDx[d] * step), minCx, maxCx);
                const float ny = std::clamp(by + static_cast<float>(kDy[d] * step), minCy, maxCy);
                if (nx == bx && ny == by) continue;
                const auto ev = hsVerifier_.eval(heliosInt_, nx, ny, c.w, c.h, frameIdx_);
                if (ev.total > c.ev.total) {
                    c.ev = ev;
                    c.cx = nx;
                    c.cy = ny;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    };

    stage2Buf_.clear();
    for (const auto& s1 : stage1) {
        HeliosStage2Cand c{};
        c.w = static_cast<float>(s1.rect.w);
        c.h = static_cast<float>(s1.rect.h);
        c.cx = static_cast<float>(s1.rect.x) + c.w * 0.5f;
        c.cy = static_cast<float>(s1.rect.y) + c.h * 0.5f;
        c.ev = hsVerifier_.eval(heliosInt_, c.cx, c.cy, c.w, c.h, frameIdx_);
        const int step1 = std::max(2, std::min(s1.rect.w, s1.rect.h) / 8);
        refineHsCross(c, step1, 2);
        refineHsCross(c, std::max(1, step1 / 2), 2);
        c.rect = makeRectClamped(c.cx, c.cy, c.w, c.h);
        stage2Buf_.push_back(c);
    }
    std::sort(stage2Buf_.begin(), stage2Buf_.end(),
        [](const HeliosStage2Cand& a, const HeliosStage2Cand& b) { return a.ev.total > b.ev.total; });

    // Top-2 细化尺度与位置
    const size_t refineTop = std::min<size_t>(2u, stage2Buf_.size());
    for (size_t i = 0; i < refineTop; ++i) {
        auto& c = stage2Buf_[i];
        static constexpr float kFineMul[4] = { 0.92f, 0.96f, 1.04f, 1.08f };
        const float ow = c.w, oh = c.h;
        for (float mul : kFineMul) {
            const float nw = std::clamp(ow * mul, static_cast<float>(kHsFallbackCfg.minScanDim), static_cast<float>(region.w));
            const float nh = std::clamp(oh * mul, static_cast<float>(kHsFallbackCfg.minScanDim), static_cast<float>(region.h));
            const auto ev = hsVerifier_.eval(heliosInt_, c.cx, c.cy, nw, nh, frameIdx_);
            if (ev.total > c.ev.total + 0.002f) {
                c.ev = ev;
                c.w = nw;
                c.h = nh;
            }
        }
        refineHsCross(c, 2, 2);
        refineHsCross(c, 1, 3);
        c.rect = makeRectClamped(c.cx, c.cy, c.w, c.h);
    }
    std::sort(stage2Buf_.begin(), stage2Buf_.end(),
        [](const HeliosStage2Cand& a, const HeliosStage2Cand& b) { return a.ev.total > b.ev.total; });

    // 计算头肩非重叠主次峰 Margin（同时支持常规综合分与高置信多线索结构逃生舱，容忍模板色差且零 boost 零误锁）
    const auto& best = stage2Buf_[0];
    double secondTotal = 0.0;
    double secondStruct = 0.0;
    for (size_t j = 1; j < stage2Buf_.size(); ++j) {
        if (tt::detect::computeIoU(best.rect, stage2Buf_[j].rect) < 0.20) {
            secondTotal = std::max(secondTotal, static_cast<double>(stage2Buf_[j].ev.total));
            secondStruct = std::max(secondStruct, static_cast<double>(stage2Buf_[j].ev.structS));
        }
    }
    const double totalMargin = static_cast<double>(best.ev.total) - secondTotal;
    const double structMargin = static_cast<double>(best.ev.structS) - secondStruct;

    const bool hsStructEscape =
        best.ev.useColor &&
        (best.ev.structS >= 0.65f) &&
        (best.ev.patchZncc >= 0.65f) &&
        (best.ev.patchGrad >= 0.52f) &&
        (best.ev.s0 >= kHsFallbackCfg.minS0) &&
        (best.ev.phi2d >= kHsFallbackCfg.minPhi2d) &&
        (structMargin >= kHsFallbackCfg.minMargin);
    const bool hsTotalPass =
        (best.ev.total >= kHsFallbackCfg.minScore) &&
        (totalMargin >= kHsFallbackCfg.minMargin) &&
        (best.ev.patchGrad >= kHsFallbackCfg.minGrad) &&
        (best.ev.s0 >= kHsFallbackCfg.minS0) &&
        (best.ev.phi2d >= kHsFallbackCfg.minPhi2d) &&
        (!best.ev.useColor || best.ev.z0 >= kHsFallbackCfg.minZ0);
    const bool strongHsHit = hsTotalPass || hsStructEscape;
    const float hsEffScore = hsStructEscape
        ? std::max(best.ev.total, best.ev.structS)
        : best.ev.total;

    if (!strongHsHit) {
        hsTbdValid_ = false;
        hsTbdHits_ = 0;
        return false;
    }

    if (hsTbdValid_) {
        const float prevCx = hsTbdRect_.x + hsTbdRect_.w * 0.5f;
        const float prevCy = hsTbdRect_.y + hsTbdRect_.h * 0.5f;
        const float dist = std::hypot(best.cx - prevCx, best.cy - prevCy);
        const float maxDist = std::max(24.0f, 0.80f * std::max(best.w, best.h));
        const float sr = (hsTbdRect_.h > 0) ? (best.h / static_cast<float>(hsTbdRect_.h)) : 1.0f;
        if (dist <= maxDist && sr >= 0.70f && sr <= 1.45f) {
            ++hsTbdHits_;
            hsTbdRect_ = best.rect;
        } else {
            hsTbdRect_ = best.rect;
            hsTbdHits_ = 1;
        }
    } else {
        hsTbdValid_ = true;
        hsTbdRect_ = best.rect;
        hsTbdHits_ = 1;
    }

    if (hsTbdHits_ < 2) {
        return false;
    }

    // 经连续 2 帧头肩确认后，按模板原纵横比反推整框并输出 >= 0.68 置信分供局部接管
    const int fullW = std::clamp(best.rect.w, 1, frame.width);
    const int targetH = static_cast<int>(std::lround(static_cast<float>(best.rect.h) / kHsFallbackCfg.cropRatio));
    const int fullH = std::clamp(targetH, best.rect.h, std::max(best.rect.h, frame.height - best.rect.y));
    const int fullX = std::clamp(best.rect.x, 0, std::max(0, frame.width - fullW));
    const int fullY = std::clamp(best.rect.y, 0, std::max(0, frame.height - fullH));
    outBox = tt::BBox{ tt::Rect{ fullX, fullY, fullW, fullH }, std::clamp(static_cast<double>(hsEffScore), 0.68, 0.85) };
    return true;
}

std::vector<tt::BBox> NccDetector::detect(const tt::Image& frame, const tt::Rect& searchRegion) {
    ++frameIdx_;
    if (diagEnabled_) lastFullScanDiag_.clear();
    if (!heliosVerifier_.initialized()) return {};
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return {};
    }

    const tt::Rect region = tt::detect::clampRect(searchRegion, frame.width, frame.height);
    if (region.w <= 0 || region.h <= 0) return {};

    const bool isFullFrame = (region.x == 0 && region.y == 0 &&
        region.w == frame.width && region.h == frame.height);
    if (dcfActive_ && !isFullFrame) {
        return detectWithDcf(frame);
    }
    return detectFullFrameHelios(frame, region, isFullFrame);
}
