#pragma once
// [Lead fix] 归位至 Track 模块：频域 DCF 平移滤波与 1D DSST 尺度跟踪内核

#include "Fft2d.h"
#include "Types.h"

#include <vector>

namespace tt {

struct DcfConfig {
    float padding = 1.5f;
    float lambda = 1e-4f;
    float interpFactor = 0.075f;
    float outputSigmaFactor = 0.125f;
    float scaleFactor = 1.035f;
    float scaleLr = 0.025f;
    int numScales = 16;
    float minPeakRatio = 0.60f;
    float minApceRatio = 0.50f;
    float minAbsPeak = 0.12f;
    float minAbsApce = 4.0f;
    bool enableScale = true;
};

struct DcfOutput {
    Rect box{};
    float cx = 0.0f, cy = 0.0f, w = 0.0f, h = 0.0f;
    float peakVal = 0.0f, apce = 0.0f;
    bool updated = false;
    bool valid = false;
};

class DcfCore {
public:
    explicit DcfCore(const DcfConfig& cfg = {});
    bool init(const Image& frame, const Rect& initBox);
    DcfOutput detect(const Image& frame);
    void learn();
    DcfOutput update(const Image& frame);
    void reset();
    bool initialized() const { return initialized_; }
    DcfOutput state() const;
    void correctBox(float cx, float cy, float w, float h);

private:
    static constexpr int kChannels = 18;
    static constexpr int kCellSize = 4;
    static constexpr int kScaleCellDim = 5;

    DcfConfig cfg_;
    bool initialized_ = false;
    float cx_ = 0.0f, cy_ = 0.0f, w_ = 0.0f, h_ = 0.0f;
    float vx_ = 0.0f, vy_ = 0.0f;
    float lastPeak_ = 0.0f, lastApce_ = 0.0f;
    bool lastUpdated_ = false;
    bool pendingLearn_ = false;
    float pendingOldCx_ = 0.0f, pendingOldCy_ = 0.0f;
    float pendingOldW_ = 0.0f, pendingOldH_ = 0.0f;
    float pendingPeak_ = 0.0f, pendingApce_ = 0.0f;

    int gridW_ = 16, gridH_ = 32;
    int sampleW_ = 64, sampleH_ = 128;
    float histPeak_ = 0.0f, histApce_ = 0.0f;
    int histCount_ = 0;

    std::vector<float> hann2d_;
    std::vector<fft::Complex> yf_;
    std::vector<fft::Complex> modelA_;
    std::vector<float> modelB_;

    // DSST 1D 尺度滤波器成员与缓冲
    int numScales_ = 16;
    int scaleSampleW_ = 16, scaleSampleH_ = 32;
    int scaleFeatDim_ = 160;
    std::vector<float> scaleFactors_;
    std::vector<float> scaleHann_;
    std::vector<fft::Complex> scaleYf_;
    std::vector<fft::Complex> scaleA_;
    std::vector<float> scaleB_;

    // 可复用工作缓冲，减少每帧堆分配
    std::vector<float> patchBuf_;
    std::vector<float> featBuf_;
    std::vector<fft::Complex> fftBuf_;
    std::vector<fft::Complex> respBuf_;
    std::vector<float> curBBuf_;
    std::vector<float> scalePatchBuf_;
    std::vector<float> scaleFeatBuf_;
    std::vector<fft::Complex> scaleFftBuf_;
    std::vector<fft::Complex> scaleRespBuf_;
    std::vector<float> scaleCurBBuf_;

    void extractPatch(const Image& frame, float cx, float cy, float roiW, float roiH,
                      int outW, int outH, std::vector<float>& out) const;
    void extractFeatures18(const Image& frame, float cx, float cy, float roiW, float roiH);
    void buildHannAndTarget();
    bool passesLmcf(float peak, float apce) const;
    void evalTranslationAt(const Image& frame, float evalCx, float evalCy, float roiW, float roiH,
                           float& outDx, float& outDy, float& outPeak, float& outApce);
    void detectTranslation(const Image& frame, float& outEvalCx, float& outEvalCy,
                           float& outDx, float& outDy, float& outPeak, float& outApce);
    void applyTranslationLearn(bool firstFrame);
    void updateTranslationModel(const Image& frame, bool firstFrame);

    void initScaleFilter(const Image& frame);
    void extractScaleFeatures(const Image& frame);
    float detectScale(const Image& frame);
    void applyScaleLearn(bool firstFrame);
    void updateScaleModel(const Image& frame, bool firstFrame);

    Rect makeCurrentBox() const;
    static float subpixelOffset(float left, float center, float right);
};

} // namespace tt
