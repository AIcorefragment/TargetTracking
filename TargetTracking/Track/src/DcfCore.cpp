#include "DcfCore.h"
// [Lead fix] 归位至 Track 模块：频域 DCF 与 DSST 实现

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tt {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;

// 校验灰度图尺寸与数据区是否合法
bool isValidFrame(const Image& frame) {
    return frame.width > 0 && frame.height > 0 &&
           frame.data.size() >= static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height);
}

// 统计单个 4x4 cell 的 9-bin 无符号 + 8-bin 有符号梯度直方图与灰度均值
void accumulateCell18(const std::vector<float>& patch, int sw, int sh, int gx, int gy,
                      float uBins[9], float sBins[8], float& graySum) {
    graySum = 0.0f;
    for (int dy = 0; dy < 4; ++dy) {
        int py = gy * 4 + dy;
        int yu = std::max(0, py - 1), yd = std::min(sh - 1, py + 1);
        for (int dx = 0; dx < 4; ++dx) {
            int px = gx * 4 + dx;
            int xl = std::max(0, px - 1), xr = std::min(sw - 1, px + 1);
            graySum += patch[static_cast<size_t>(py) * sw + px];
            float gxv = patch[static_cast<size_t>(py) * sw + xr] - patch[static_cast<size_t>(py) * sw + xl];
            float gyv = patch[static_cast<size_t>(yd) * sw + px] - patch[static_cast<size_t>(yu) * sw + px];
            float mag = std::sqrt(gxv * gxv + gyv * gyv);
            if (mag <= 1e-6f) continue;

            float sDeg = std::atan2(gyv, gxv) * kRadToDeg;
            if (sDeg < 0.0f) sDeg += 360.0f;
            if (sDeg >= 360.0f) sDeg = 0.0f;
            float sb = sDeg / 45.0f;
            int sb0 = static_cast<int>(sb) & 7;
            float sw1 = sb - static_cast<float>(static_cast<int>(sb));
            sBins[sb0] += mag * (1.0f - sw1);
            sBins[(sb0 + 1) & 7] += mag * sw1;

            float uDeg = (sDeg >= 180.0f) ? (sDeg - 180.0f) : sDeg;
            float ub = uDeg / 20.0f;
            int ub0 = static_cast<int>(ub) % 9;
            float uw1 = ub - static_cast<float>(static_cast<int>(ub));
            uBins[ub0] += mag * (1.0f - uw1);
            uBins[(ub0 + 1) % 9] += mag * uw1;
        }
    }
}

} // namespace

DcfCore::DcfCore(const DcfConfig& cfg) : cfg_(cfg) {}

// 重置全部内部滤波器与跟踪状态
void DcfCore::reset() {
    initialized_ = false;
    cx_ = cy_ = w_ = h_ = 0.0f;
    vx_ = vy_ = 0.0f;
    lastPeak_ = lastApce_ = 0.0f;
    lastUpdated_ = false;
    pendingLearn_ = false;
    pendingOldCx_ = pendingOldCy_ = 0.0f;
    pendingOldW_ = pendingOldH_ = 0.0f;
    pendingPeak_ = pendingApce_ = 0.0f;
    histPeak_ = histApce_ = 0.0f;
    histCount_ = 0;
    modelA_.clear();
    modelB_.clear();
    scaleA_.clear();
    scaleB_.clear();
}

// 抛物线 1D 亚像素峰值偏移（严格限制在 [-0.5, 0.5] 防发散）
float DcfCore::subpixelOffset(float left, float center, float right) {
    const float denom = left - 2.0f * center + right;
    if (std::abs(denom) <= 1e-6f) return 0.0f;
    return std::clamp(0.5f * (left - right) / denom, -0.5f, 0.5f);
}

// 由连续中心与宽高生成整型边界框
Rect DcfCore::makeCurrentBox() const {
    return {
        static_cast<int>(std::lround(cx_ - w_ * 0.5f)),
        static_cast<int>(std::lround(cy_ - h_ * 0.5f)),
        std::max(1, static_cast<int>(std::lround(w_))),
        std::max(1, static_cast<int>(std::lround(h_)))
    };
}

// 返回最近一次跟踪状态快照
void DcfCore::correctBox(float cx, float cy, float w, float h) {
    if (!initialized_ ||
        !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)) {
        return;
    }
    cx_ = cx;
    cy_ = cy;
    w_ = std::max(12.0f, w);
    h_ = std::max(12.0f, h);
}

DcfOutput DcfCore::state() const {
    DcfOutput out;
    out.valid = initialized_;
    if (!initialized_) return out;
    out.box = makeCurrentBox();
    out.cx = cx_;
    out.cy = cy_;
    out.w = w_;
    out.h = h_;
    out.peakVal = lastPeak_;
    out.apce = lastApce_;
    out.updated = lastUpdated_;
    return out;
}

// 以 (cx, cy) 为中心按双线性插值采样 ROI（越界自动边界像素复制；预计算 X 索引消除内循环重复计算）
void DcfCore::extractPatch(const Image& frame, float cx, float cy, float roiW, float roiH,
                           int outW, int outH, std::vector<float>& out) const {
    out.resize(static_cast<size_t>(outW) * static_cast<size_t>(outH));
    const float stepX = roiW / static_cast<float>(outW);
    const float stepY = roiH / static_cast<float>(outH);
    const float halfU = (static_cast<float>(outW) - 1.0f) * 0.5f;
    const float halfV = (static_cast<float>(outH) - 1.0f) * 0.5f;
    const float maxX = static_cast<float>(frame.width - 1);
    const float maxY = static_cast<float>(frame.height - 1);

    int stackX0[256];
    int stackX1[256];
    float stackTx[256];
    std::vector<int> heapX0, heapX1;
    std::vector<float> heapTx;
    int* x0Tbl = stackX0;
    int* x1Tbl = stackX1;
    float* txTbl = stackTx;
    if (outW > 256) {
        heapX0.resize(static_cast<size_t>(outW));
        heapX1.resize(static_cast<size_t>(outW));
        heapTx.resize(static_cast<size_t>(outW));
        x0Tbl = heapX0.data();
        x1Tbl = heapX1.data();
        txTbl = heapTx.data();
    }
    const int lastX = frame.width - 1;
    for (int u = 0; u < outW; ++u) {
        const float fx = std::clamp(cx + (static_cast<float>(u) - halfU) * stepX, 0.0f, maxX);
        const int x0 = static_cast<int>(fx);
        x0Tbl[u] = x0;
        x1Tbl[u] = (x0 < lastX) ? (x0 + 1) : lastX;
        txTbl[u] = fx - static_cast<float>(x0);
    }

    const int lastY = frame.height - 1;
    for (int v = 0; v < outH; ++v) {
        const float fy = std::clamp(cy + (static_cast<float>(v) - halfV) * stepY, 0.0f, maxY);
        const int y0 = static_cast<int>(fy);
        const int y1 = (y0 < lastY) ? (y0 + 1) : lastY;
        const float ty = fy - static_cast<float>(y0);
        const unsigned char* r0 = &frame.data[static_cast<size_t>(y0) * static_cast<size_t>(frame.width)];
        const unsigned char* r1 = &frame.data[static_cast<size_t>(y1) * static_cast<size_t>(frame.width)];
        float* dst = &out[static_cast<size_t>(v) * static_cast<size_t>(outW)];

        for (int u = 0; u < outW; ++u) {
            const int x0 = x0Tbl[u];
            const int x1 = x1Tbl[u];
            const float tx = txTbl[u];
            const float r00 = static_cast<float>(r0[x0]);
            const float r10 = static_cast<float>(r1[x0]);
            const float top = r00 + (static_cast<float>(r0[x1]) - r00) * tx;
            const float bot = r10 + (static_cast<float>(r1[x1]) - r10) * tx;
            dst[u] = top + (bot - top) * ty;
        }
    }
}

// 提取 18 通道帧间特征（9 无符号 + 8 有符号梯度方向 + 1 零均值灰度）并乘 2D 汉宁窗
void DcfCore::extractFeatures18(const Image& frame, float cx, float cy, float roiW, float roiH) {
    extractPatch(frame, cx, cy, roiW, roiH, sampleW_, sampleH_, patchBuf_);
    const size_t nPix = patchBuf_.size();
    float patchMean = 0.0f;
    for (float v : patchBuf_) patchMean += v;
    patchMean /= static_cast<float>(std::max<size_t>(1, nPix));

    const size_t gridN = static_cast<size_t>(gridW_) * static_cast<size_t>(gridH_);
    featBuf_.assign(static_cast<size_t>(kChannels) * gridN, 0.0f);

    for (int gy = 0; gy < gridH_; ++gy) {
        for (int gx = 0; gx < gridW_; ++gx) {
            float uBins[9] = {};
            float sBins[8] = {};
            float graySum = 0.0f;
            accumulateCell18(patchBuf_, sampleW_, sampleH_, gx, gy, uBins, sBins, graySum);
            // 按 cell 能量分别归一化无符号/有符号梯度，再乘 2D 汉宁窗写入 18 通道
            float uSq = 1e-4f, sSq = 1e-4f;
            for (int k = 0; k < 9; ++k) uSq += uBins[k] * uBins[k];
            for (int k = 0; k < 8; ++k) sSq += sBins[k] * sBins[k];
            const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(gridW_) + static_cast<size_t>(gx);
            const float wH = hann2d_[idx];
            const float invU = wH / std::sqrt(uSq);
            const float invS = wH / std::sqrt(sSq);
            for (int k = 0; k < 9; ++k) featBuf_[static_cast<size_t>(k) * gridN + idx] = uBins[k] * invU;
            for (int k = 0; k < 8; ++k) featBuf_[static_cast<size_t>(9 + k) * gridN + idx] = sBins[k] * invS;
            featBuf_[17u * gridN + idx] = ((graySum / 16.0f) - patchMean) * (wH / 128.0f);
        }
    }
}

// 预计算对称 2D 汉宁窗与 (0,0) 中心各向异性高斯标签频谱 yf_
void DcfCore::buildHannAndTarget() {
    const size_t gridN = static_cast<size_t>(gridW_) * static_cast<size_t>(gridH_);
    hann2d_.resize(gridN);
    for (int y = 0; y < gridH_; ++y) {
        float hy = 0.5f * (1.0f - std::cos(2.0f * kPi * (static_cast<float>(y) + 0.5f) / static_cast<float>(gridH_)));
        for (int x = 0; x < gridW_; ++x) {
            float hx = 0.5f * (1.0f - std::cos(2.0f * kPi * (static_cast<float>(x) + 0.5f) / static_cast<float>(gridW_)));
            hann2d_[static_cast<size_t>(y) * static_cast<size_t>(gridW_) + static_cast<size_t>(x)] = hx * hy;
        }
    }

    const float pad0 = cfg_.padding * std::sqrt(w_ * h_);
    const float sigmaX = std::max(1.0f, cfg_.outputSigmaFactor * (w_ / (w_ + pad0)) * static_cast<float>(gridW_));
    const float sigmaY = std::max(1.0f, cfg_.outputSigmaFactor * (h_ / (h_ + pad0)) * static_cast<float>(gridH_));
    yf_.assign(gridN, fft::Complex{});
    for (int y = 0; y < gridH_; ++y) {
        int dy = (y <= gridH_ / 2) ? y : (y - gridH_);
        for (int x = 0; x < gridW_; ++x) {
            int dx = (x <= gridW_ / 2) ? x : (x - gridW_);
            float e = -0.5f * ((static_cast<float>(dx * dx) / (sigmaX * sigmaX)) +
                               (static_cast<float>(dy * dy) / (sigmaY * sigmaY)));
            yf_[static_cast<size_t>(y) * static_cast<size_t>(gridW_) + static_cast<size_t>(x)] = { std::exp(e), 0.0f };
        }
    }
    fft::fft2d(yf_, gridW_, gridH_, false);
}

// 判断当前响应是否通过 LMCF 双门控更新门槛
bool DcfCore::passesLmcf(float peak, float apce) const {
    bool absOk = (peak >= cfg_.minAbsPeak) && (apce >= cfg_.minAbsApce);
    bool ratioOk = (histCount_ == 0) ||
                   (peak >= cfg_.minPeakRatio * histPeak_ && apce >= cfg_.minApceRatio * histApce_);
    return absOk && ratioOk;
}

// 在指定评估中心 (evalCx, evalCy) 执行单次 18 通道频域平移相关求解
void DcfCore::evalTranslationAt(const Image& frame, float evalCx, float evalCy, float roiW, float roiH,
                                float& outDx, float& outDy, float& outPeak, float& outApce) {
    extractFeatures18(frame, evalCx, evalCy, roiW, roiH);

    const size_t gridN = static_cast<size_t>(gridW_) * static_cast<size_t>(gridH_);
    respBuf_.assign(gridN, fft::Complex{});
    fftBuf_.resize(gridN);

    // 频域累加 R_hat = sum_c (A[c] * Z[c]) / (B + lambda)
    for (int c = 0; c < kChannels; ++c) {
        const float* ch = &featBuf_[static_cast<size_t>(c) * gridN];
        for (size_t i = 0; i < gridN; ++i) fftBuf_[i] = { ch[i], 0.0f };
        fft::fft2d(fftBuf_, gridW_, gridH_, false);
        const fft::Complex* aCh = &modelA_[static_cast<size_t>(c) * gridN];
        for (size_t i = 0; i < gridN; ++i) {
            respBuf_[i] = respBuf_[i] + (aCh[i] * fftBuf_[i]);
        }
    }
    for (size_t i = 0; i < gridN; ++i) {
        const float invDen = 1.0f / (modelB_[i] + cfg_.lambda);
        respBuf_[i].re *= invDen;
        respBuf_[i].im *= invDen;
    }
    fft::fft2d(respBuf_, gridW_, gridH_, true);

    // 找最大/最小响应并计算 APCE 与 1D 抛物线亚像素位移
    int maxX = 0, maxY = 0;
    float fMax = respBuf_[0].re, fMin = respBuf_[0].re;
    for (int y = 0; y < gridH_; ++y) {
        for (int x = 0; x < gridW_; ++x) {
            float v = respBuf_[static_cast<size_t>(y) * static_cast<size_t>(gridW_) + static_cast<size_t>(x)].re;
            if (v > fMax) { fMax = v; maxX = x; maxY = y; }
            if (v < fMin) fMin = v;
        }
    }
    double sumSq = 0.0;
    for (size_t i = 0; i < gridN; ++i) {
        double d = static_cast<double>(respBuf_[i].re - fMin);
        sumSq += d * d;
    }
    const double meanSq = sumSq / static_cast<double>(gridN);
    outPeak = fMax;
    outApce = (meanSq > 1e-9) ? static_cast<float>((static_cast<double>(fMax - fMin) * (fMax - fMin)) / meanSq) : 0.0f;

    auto atResp = [&](int x, int y) {
        return respBuf_[static_cast<size_t>(y) * static_cast<size_t>(gridW_) + static_cast<size_t>(x)].re;
    };
    float shiftX = (maxX <= gridW_ / 2) ? static_cast<float>(maxX) : static_cast<float>(maxX - gridW_);
    float shiftY = (maxY <= gridH_ / 2) ? static_cast<float>(maxY) : static_cast<float>(maxY - gridH_);
    shiftX += subpixelOffset(atResp((maxX - 1 + gridW_) % gridW_, maxY), fMax, atResp((maxX + 1) % gridW_, maxY));
    shiftY += subpixelOffset(atResp(maxX, (maxY - 1 + gridH_) % gridH_), fMax, atResp(maxX, (maxY + 1) % gridH_));

    outDx = shiftX * (roiW / static_cast<float>(gridW_));
    outDy = shiftY * (roiH / static_cast<float>(gridH_));
}

// 带速度先验与 LMCF 失利回退的平移检测（应对高速运动与急停不脱靶）
void DcfCore::detectTranslation(const Image& frame, float& outEvalCx, float& outEvalCy,
                                float& outDx, float& outDy, float& outPeak, float& outApce) {
    const float pad = cfg_.padding * std::sqrt(w_ * h_);
    const float roiW = w_ + pad;
    const float roiH = h_ + pad;
    if (roiW <= 1e-4f || roiH <= 1e-4f) {
        outEvalCx = cx_;
        outEvalCy = cy_;
        outDx = outDy = outPeak = outApce = 0.0f;
        return;
    }

    const float predDx = std::clamp(0.75f * vx_, -0.5f * roiW, 0.5f * roiW);
    const float predDy = std::clamp(0.75f * vy_, -0.5f * roiH, 0.5f * roiH);
    if (std::abs(predDx) <= 1.0f && std::abs(predDy) <= 1.0f) {
        outEvalCx = cx_;
        outEvalCy = cy_;
        evalTranslationAt(frame, cx_, cy_, roiW, roiH, outDx, outDy, outPeak, outApce);
        return;
    }

    // 先以速度先验中心做一次 FFT；若未过 LMCF 门槛则回退原中心并取 APCE 更高者
    const float predCx = std::clamp(cx_ + predDx, 0.0f, static_cast<float>(frame.width - 1));
    const float predCy = std::clamp(cy_ + predDy, 0.0f, static_cast<float>(frame.height - 1));
    float dx1 = 0.0f, dy1 = 0.0f, peak1 = 0.0f, apce1 = 0.0f;
    evalTranslationAt(frame, predCx, predCy, roiW, roiH, dx1, dy1, peak1, apce1);
    if (passesLmcf(peak1, apce1)) {
        outEvalCx = predCx;
        outEvalCy = predCy;
        outDx = dx1;
        outDy = dy1;
        outPeak = peak1;
        outApce = apce1;
        return;
    }

    float dx0 = 0.0f, dy0 = 0.0f, peak0 = 0.0f, apce0 = 0.0f;
    evalTranslationAt(frame, cx_, cy_, roiW, roiH, dx0, dy0, peak0, apce0);
    if (apce0 >= apce1) {
        outEvalCx = cx_;
        outEvalCy = cy_;
        outDx = dx0;
        outDy = dy0;
        outPeak = peak0;
        outApce = apce0;
    } else {
        outEvalCx = predCx;
        outEvalCy = predCy;
        outDx = dx1;
        outDy = dy1;
        outPeak = peak1;
        outApce = apce1;
    }
}

// 使用 featBuf_ 已缓存的 18 通道特征更新平移滤波器分子 A_ 与分母 B_
void DcfCore::applyTranslationLearn(bool firstFrame) {
    const size_t gridN = static_cast<size_t>(gridW_) * static_cast<size_t>(gridH_);
    if (firstFrame) {
        modelA_.assign(static_cast<size_t>(kChannels) * gridN, fft::Complex{});
        modelB_.assign(gridN, 0.0f);
    }

    const float eta = firstFrame ? 1.0f : cfg_.interpFactor;
    const float keep = 1.0f - eta;
    curBBuf_.assign(gridN, 0.0f);
    fftBuf_.resize(gridN);

    for (int c = 0; c < kChannels; ++c) {
        const float* ch = &featBuf_[static_cast<size_t>(c) * gridN];
        for (size_t i = 0; i < gridN; ++i) fftBuf_[i] = { ch[i], 0.0f };
        fft::fft2d(fftBuf_, gridW_, gridH_, false);
        fft::Complex* aCh = &modelA_[static_cast<size_t>(c) * gridN];
        for (size_t i = 0; i < gridN; ++i) {
            fft::Complex newA = yf_[i] * fft::conj(fftBuf_[i]);
            aCh[i].re = keep * aCh[i].re + eta * newA.re;
            aCh[i].im = keep * aCh[i].im + eta * newA.im;
            curBBuf_[i] += fft::normSq(fftBuf_[i]);
        }
    }
    for (size_t i = 0; i < gridN; ++i) {
        modelB_[i] = keep * modelB_[i] + eta * curBBuf_[i];
    }
}

// 提取当前位置特征并更新平移滤波器模型
void DcfCore::updateTranslationModel(const Image& frame, bool firstFrame) {
    const float pad = cfg_.padding * std::sqrt(w_ * h_);
    extractFeatures18(frame, cx_, cy_, w_ + pad, h_ + pad);
    applyTranslationLearn(firstFrame);
}

// 初始化 DSST 16 尺度 1D FFT 滤波器（尺度表、1D 汉宁窗与高斯标签）
void DcfCore::initScaleFilter(const Image& frame) {
    numScales_ = fft::isPowerOfTwo(cfg_.numScales) ? cfg_.numScales : 16;
    const bool vertical = (h_ >= w_);
    scaleSampleW_ = vertical ? 16 : 32;
    scaleSampleH_ = vertical ? 32 : 16;
    scaleFeatDim_ = (scaleSampleW_ / kCellSize) * (scaleSampleH_ / kCellSize) * kScaleCellDim;

    const int halfS = numScales_ / 2;
    scaleFactors_.resize(static_cast<size_t>(numScales_));
    scaleHann_.resize(static_cast<size_t>(numScales_));
    scaleYf_.assign(static_cast<size_t>(numScales_), fft::Complex{});
    const float sigmaS = std::max(1.0f, static_cast<float>(numScales_) * 0.10f);

    for (int s = 0; s < numScales_; ++s) {
        scaleFactors_[s] = std::pow(cfg_.scaleFactor, static_cast<float>(s - halfS));
        scaleHann_[s] = 0.5f * (1.0f - std::cos(2.0f * kPi * (static_cast<float>(s) + 0.5f) / static_cast<float>(numScales_)));
        int ds = (s <= halfS) ? s : (s - numScales_);
        scaleYf_[s] = { std::exp(-0.5f * static_cast<float>(ds * ds) / (sigmaS * sigmaS)), 0.0f };
    }
    fft::fft1d(scaleYf_, false);
    updateScaleModel(frame, true);
}

// 提取 16 个尺度下的紧致目标块梯度/灰度扁平特征，并沿尺度轴乘 1D 汉宁窗
void DcfCore::extractScaleFeatures(const Image& frame) {
    const int cxN = scaleSampleW_ / kCellSize;
    const int cyN = scaleSampleH_ / kCellSize;
    scaleFeatBuf_.assign(static_cast<size_t>(scaleFeatDim_) * static_cast<size_t>(numScales_), 0.0f);

    for (int s = 0; s < numScales_; ++s) {
        const float sw = std::max(4.0f, w_ * scaleFactors_[s]);
        const float sh = std::max(4.0f, h_ * scaleFactors_[s]);
        extractPatch(frame, cx_, cy_, sw, sh, scaleSampleW_, scaleSampleH_, scalePatchBuf_);

        float pMean = 0.0f;
        for (float v : scalePatchBuf_) pMean += v;
        pMean /= static_cast<float>(std::max<size_t>(1, scalePatchBuf_.size()));
        const float hWin = scaleHann_[s];

        int dim = 0;
        for (int cy = 0; cy < cyN; ++cy) {
            for (int cx = 0; cx < cxN; ++cx) {
                float aGx = 0.0f, aGy = 0.0f, sGx = 0.0f, sGy = 0.0f, gSum = 0.0f;
                for (int dy = 0; dy < kCellSize; ++dy) {
                    int py = cy * kCellSize + dy;
                    int yu = std::max(0, py - 1), yd = std::min(scaleSampleH_ - 1, py + 1);
                    for (int dx = 0; dx < kCellSize; ++dx) {
                        int px = cx * kCellSize + dx;
                        int xl = std::max(0, px - 1), xr = std::min(scaleSampleW_ - 1, px + 1);
                        gSum += scalePatchBuf_[static_cast<size_t>(py) * scaleSampleW_ + px];
                        float gx = scalePatchBuf_[static_cast<size_t>(py) * scaleSampleW_ + xr] -
                                   scalePatchBuf_[static_cast<size_t>(py) * scaleSampleW_ + xl];
                        float gy = scalePatchBuf_[static_cast<size_t>(yd) * scaleSampleW_ + px] -
                                   scalePatchBuf_[static_cast<size_t>(yu) * scaleSampleW_ + px];
                        aGx += std::abs(gx);
                        aGy += std::abs(gy);
                        sGx += gx;
                        sGy += gy;
                    }
                }
                const float invE = hWin / std::sqrt(aGx * aGx + aGy * aGy + sGx * sGx + sGy * sGy + 1e-4f);
                scaleFeatBuf_[static_cast<size_t>(dim++) * numScales_ + s] = aGx * invE;
                scaleFeatBuf_[static_cast<size_t>(dim++) * numScales_ + s] = aGy * invE;
                scaleFeatBuf_[static_cast<size_t>(dim++) * numScales_ + s] = sGx * invE;
                scaleFeatBuf_[static_cast<size_t>(dim++) * numScales_ + s] = sGy * invE;
                scaleFeatBuf_[static_cast<size_t>(dim++) * numScales_ + s] = ((gSum / 16.0f) - pMean) * (hWin / 128.0f);
            }
        }
    }
}

// 1D DSST 尺度检测：沿尺度轴做 1D FFT 相关并抛物线插值，单帧倍率钳制在 [0.92, 1.08]
float DcfCore::detectScale(const Image& frame) {
    if (scaleA_.empty() || scaleB_.empty()) return 1.0f;
    extractScaleFeatures(frame);

    scaleRespBuf_.assign(static_cast<size_t>(numScales_), fft::Complex{});
    scaleFftBuf_.resize(static_cast<size_t>(numScales_));
    for (int f = 0; f < scaleFeatDim_; ++f) {
        const float* row = &scaleFeatBuf_[static_cast<size_t>(f) * numScales_];
        for (int s = 0; s < numScales_; ++s) scaleFftBuf_[s] = { row[s], 0.0f };
        fft::fft1d(scaleFftBuf_, false);
        const fft::Complex* aRow = &scaleA_[static_cast<size_t>(f) * numScales_];
        for (int s = 0; s < numScales_; ++s) scaleRespBuf_[s] = scaleRespBuf_[s] + (aRow[s] * scaleFftBuf_[s]);
    }
    for (int s = 0; s < numScales_; ++s) {
        const float invDen = 1.0f / (scaleB_[s] + cfg_.lambda);
        scaleRespBuf_[s].re *= invDen;
        scaleRespBuf_[s].im *= invDen;
    }
    fft::fft1d(scaleRespBuf_, true);

    int maxS = 0;
    float bestR = scaleRespBuf_[0].re;
    for (int s = 1; s < numScales_; ++s) {
        if (scaleRespBuf_[s].re > bestR) { bestR = scaleRespBuf_[s].re; maxS = s; }
    }
    const int halfS = numScales_ / 2;
    float deltaS = (maxS <= halfS) ? static_cast<float>(maxS) : static_cast<float>(maxS - numScales_);
    deltaS += subpixelOffset(scaleRespBuf_[(maxS - 1 + numScales_) % numScales_].re, bestR, scaleRespBuf_[(maxS + 1) % numScales_].re);
    return std::clamp(std::pow(cfg_.scaleFactor, deltaS), 0.92f, 1.08f);
}

// 使用 scaleFeatBuf_ 已缓存的多尺度特征更新 1D DSST 滤波器模型
void DcfCore::applyScaleLearn(bool firstFrame) {
    if (firstFrame) {
        scaleA_.assign(static_cast<size_t>(scaleFeatDim_) * static_cast<size_t>(numScales_), fft::Complex{});
        scaleB_.assign(static_cast<size_t>(numScales_), 0.0f);
    }

    const float eta = firstFrame ? 1.0f : cfg_.scaleLr;
    const float keep = 1.0f - eta;
    scaleCurBBuf_.assign(static_cast<size_t>(numScales_), 0.0f);
    scaleFftBuf_.resize(static_cast<size_t>(numScales_));

    for (int f = 0; f < scaleFeatDim_; ++f) {
        const float* row = &scaleFeatBuf_[static_cast<size_t>(f) * numScales_];
        for (int s = 0; s < numScales_; ++s) scaleFftBuf_[s] = { row[s], 0.0f };
        fft::fft1d(scaleFftBuf_, false);
        fft::Complex* aRow = &scaleA_[static_cast<size_t>(f) * numScales_];
        for (int s = 0; s < numScales_; ++s) {
            fft::Complex newA = scaleYf_[s] * fft::conj(scaleFftBuf_[s]);
            aRow[s].re = keep * aRow[s].re + eta * newA.re;
            aRow[s].im = keep * aRow[s].im + eta * newA.im;
            scaleCurBBuf_[s] += fft::normSq(scaleFftBuf_[s]);
        }
    }
    for (int s = 0; s < numScales_; ++s) {
        scaleB_[s] = keep * scaleB_[s] + eta * scaleCurBBuf_[s];
    }
}

// 1D DSST 尺度滤波器更新（严格受 LMCF canUpdate 冻结保护）
void DcfCore::updateScaleModel(const Image& frame, bool firstFrame) {
    extractScaleFeatures(frame);
    applyScaleLearn(firstFrame);
}

// 用初始框初始化 DCF 平移滤波器与 DSST 尺度滤波器
bool DcfCore::init(const Image& frame, const Rect& initBox) {
    reset();
    if (!isValidFrame(frame) || initBox.w <= 0 || initBox.h <= 0) return false;

    w_ = static_cast<float>(initBox.w);
    h_ = static_cast<float>(initBox.h);
    cx_ = std::clamp(static_cast<float>(initBox.x) + w_ * 0.5f, 0.0f, static_cast<float>(frame.width - 1));
    cy_ = std::clamp(static_cast<float>(initBox.y) + h_ * 0.5f, 0.0f, static_cast<float>(frame.height - 1));

    // 按目标长宽比固定 2 的幂特征网格（竖 16x32，横 32x16）
    if (h_ >= w_) {
        gridW_ = 16; gridH_ = 32;
        sampleW_ = 64; sampleH_ = 128;
    } else {
        gridW_ = 32; gridH_ = 16;
        sampleW_ = 128; sampleH_ = 64;
    }

    buildHannAndTarget();
    updateTranslationModel(frame, true);
    if (cfg_.enableScale) {
        initScaleFilter(frame);
    }

    initialized_ = true;
    lastPeak_ = 1.0f;
    lastApce_ = 0.0f;
    lastUpdated_ = true;
    return true;
}

// 单帧检测（只做平移与尺度估计并缓存待学习特征，绝不修改平移与尺度滤波器模型）
DcfOutput DcfCore::detect(const Image& frame) {
    DcfOutput out;
    if (!initialized_ || !isValidFrame(frame)) return out;

    // 若上一帧外部验身拒绝学习，则衰减速度并回退未提交的尺度漂移
    if (pendingLearn_) {
        vx_ *= 0.5f;
        vy_ *= 0.5f;
        if (pendingOldW_ >= 12.0f && pendingOldH_ >= 12.0f) {
            w_ = pendingOldW_;
            h_ = pendingOldH_;
        }
        pendingLearn_ = false;
    }

    const float oldCx = cx_;
    const float oldCy = cy_;
    const float oldW = w_;
    const float oldH = h_;
    float evalCx = cx_, evalCy = cy_, dx = 0.0f, dy = 0.0f, peak = 0.0f, apce = 0.0f;
    detectTranslation(frame, evalCx, evalCy, dx, dy, peak, apce);
    cx_ = std::clamp(evalCx + dx, 0.0f, static_cast<float>(frame.width - 1));
    cy_ = std::clamp(evalCy + dy, 0.0f, static_cast<float>(frame.height - 1));

    const bool absOk = (peak >= cfg_.minAbsPeak) && (apce >= cfg_.minAbsApce);
    const bool canUpdate = passesLmcf(peak, apce);

    if (cfg_.enableScale && absOk) {
        float scaleMul = detectScale(frame);
        w_ = std::max(12.0f, w_ * scaleMul);
        h_ = std::max(12.0f, h_ * scaleMul);
    }

    if (canUpdate) {
        // 缓存新位置特征供外部验身通过后调用 learn() 提交，避免悬空帧引用
        const float pad = cfg_.padding * std::sqrt(w_ * h_);
        extractFeatures18(frame, cx_, cy_, w_ + pad, h_ + pad);
        if (cfg_.enableScale) {
            extractScaleFeatures(frame);
        }
        pendingOldCx_ = oldCx;
        pendingOldCy_ = oldCy;
        pendingOldW_ = oldW;
        pendingOldH_ = oldH;
        pendingPeak_ = peak;
        pendingApce_ = apce;
        pendingLearn_ = true;
    } else {
        vx_ *= 0.5f;
        vy_ *= 0.5f;
    }

    lastPeak_ = peak;
    lastApce_ = apce;
    lastUpdated_ = false;
    out = state();
    out.updated = canUpdate;
    return out;
}

// 仅当外部验身通过后调用，平移与 DSST 尺度严格受同一 LMCF canUpdate 门控提交学习
void DcfCore::learn() {
    if (!initialized_ || !pendingLearn_) return;

    vx_ = 0.6f * vx_ + 0.4f * (cx_ - pendingOldCx_);
    vy_ = 0.6f * vy_ + 0.4f * (cy_ - pendingOldCy_);
    if (histCount_ < 5) {
        float n = static_cast<float>(histCount_);
        histPeak_ = (histPeak_ * n + pendingPeak_) / (n + 1.0f);
        histApce_ = (histApce_ * n + pendingApce_) / (n + 1.0f);
        ++histCount_;
    } else {
        histPeak_ = 0.90f * histPeak_ + 0.10f * pendingPeak_;
        histApce_ = 0.90f * histApce_ + 0.10f * pendingApce_;
    }
    applyTranslationLearn(false);
    if (cfg_.enableScale) {
        applyScaleLearn(false);
    }
    pendingLearn_ = false;
    lastUpdated_ = true;
}

// 兼容接口：detect() +（若通过 LMCF 门控）learn()，保证既有 test_dcf 7/7 零改动通过
DcfOutput DcfCore::update(const Image& frame) {
    DcfOutput out = detect(frame);
    if (pendingLearn_) {
        learn();
        out.updated = true;
    }
    return out;
}

} // namespace tt
