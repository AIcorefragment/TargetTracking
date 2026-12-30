#pragma once

#include "Types.h"
#include "Detector.h"
#include "DcfCore.h"
#include "IntegralImage.h"

#include <array>
#include <cstdint>
#include <vector>

class NccDetector : public IDetector {
public:
    struct Config {
        double scoreThreshold = 0.45;
        double nmsIoU = 0.4;
        double minScale = 0.50;
        double maxScale = 1.50;
        double coarseScaleStep = 0.05;
        double fineScaleStep = 0.01;
        int minTemplateDim = 16;
        int maxPyramidLevels = 3;
        int topKCoarse = 10;
        int refineRadius = 3;
    };

    struct DiagCand {
        tt::BBox box{};
        float grayNcc = 0.0f;
        float gradNcc = 0.0f;
        float hogSim = 0.0f;
        float gyRatio = 0.0f;
        float chromaSim = -1.0f;
        float finalScore = 0.0f;
    };

    NccDetector() = default;
    explicit NccDetector(const Config& cfg) : cfg_(cfg) {}

    void setScoreThreshold(double threshold);

    void setTemplate(const tt::Image& templ) override;
    void setColorTemplate(const unsigned char* bgr, int width, int height, int stride = 0);
    void setColorFrame(const unsigned char* bgr, int width, int height, int stride = 0);
    void clearColorFrame();
    std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override;
    bool updateTemplate(const tt::Image& frame, const tt::Rect& box, double alpha = 0.15, double beta = 0.05, bool saveSnapshot = false);
    void resetToInitTemplate();
    bool useLastGoodTemplate();
    void syncTrackState(const tt::Image& frame, const tt::Rect& box, int state);
    void resetDcf();
    int duplicateSkipCount() const { return dupSkipCount_; }
    void setDiagEnabled(bool enabled);
    const std::vector<DiagCand>& lastFullScanDiag() const;
    float initGyRatio() const;

private:
    struct PreparedTemplate {
        tt::Image templ;
        int width = 0;
        int height = 0;
        int64_t sum = 0;
        int64_t sqSum = 0;
        double devSq = 0.0;
        double scale = 1.0;
    };

    struct CoarseScaleEntry {
        double scale = 1.0;
        std::vector<PreparedTemplate> levels;
        PreparedTemplate topGrad;
    };

    struct Candidate {
        tt::BBox box;
        size_t scaleIdx = 0;
        bool fromGrad = false;
        bool fromPart = false;
    };

    struct Prototype {
        tt::Image templ;
        std::vector<float> hog;
    };

    Config cfg_;
    tt::Image rawTempl_;    /* 原始参考图 */
    tt::Image rawGrad_;
    bool rawGradValid_ = false;
    int pyramidLevels_ = 1;
    std::vector<CoarseScaleEntry> coarseScales_;
    tt::Image initTempl_;
    tt::Image lastGoodTempl_;
    int hogW_ = 32;
    int hogH_ = 64;
    std::vector<float> initHog_;
    std::vector<float> rawHog_;

    // 轻量 BGR 色度侧信道（仅调用方显式传入有效 3 通道 BGR 缓冲时启用）
    bool hasColorTempl_ = false;
    bool colorTemplSplit_ = false;
    bool colorTemplTopValid_ = false;
    bool colorTemplBotValid_ = false;
    std::array<float, 64> colorTemplHistTop_{};
    std::array<float, 64> colorTemplHistBot_{};
    const unsigned char* colorFramePtr_ = nullptr;
    int colorFrameW_ = 0;
    int colorFrameH_ = 0;
    int colorFrameStride_ = 0;

    // Phase 2 双引擎（DCF/DSST 局部高速跟踪 + LCT 验身 + 多视角原型库）
    tt::DcfCore dcf_;
    bool dcfActive_ = false;
    int dcfStep_ = 0;
    int freezeStreak_ = 0;
    int verifyFailStreak_ = 0;
    double lastVerifyHog_ = 1.0;
    double lastVerifyNcc_ = 1.0;
    tt::Rect lastDcfBox_{};
    double lastDcfScore_ = 0.0;
    bool lastDcfUpdated_ = false;
    std::array<unsigned char, 64> prevSig_{};
    bool hasPrevSig_ = false;
    bool lastFrameDup_ = false;
    std::vector<Prototype> prototypes_;
    size_t protoNextSlot_ = 1;
    size_t latestProtoSlot_ = 0;
    int lostScanCount_ = 0;
    bool usingInitCoarse_ = true;
    int dupSkipCount_ = 0;
    int fullGradGate_ = 0;
    bool diagEnabled_ = false;
    float initGyRatio_ = 0.0f;
    mutable std::vector<DiagCand> lastFullScanDiag_;

    mutable tt::detect::IntegralImage integral_;
    mutable tt::detect::IntegralImage gradIntegral_;
    mutable std::vector<double> scoresBuf_;

    static PreparedTemplate prepareTemplate(const tt::Image& img, double scale);
    static int64_t dotProductRow(const unsigned char* a, const unsigned char* b, int len);
    static int64_t dotProductPatch(const unsigned char* framePtr, int frameStride,
                                   const unsigned char* templPtr, int w, int h);
    static double znccPatch(const tt::Image& a, const tt::Image& b, bool* valid = nullptr);
    static double computeCenterAnchorCorr(const tt::Image& a, const tt::Image& b);
    static double fuseGrayGrad(double sGray, double sGrad, bool gradValid);

    std::vector<tt::BBox> matchSingleScale(const tt::Image& frame,
                                           const tt::detect::IntegralImage& integral,
                                           const PreparedTemplate& pt,
                                           const tt::Rect& region,
                                           double threshold,
                                           int stride = 1) const;
    double nccAt(const tt::Image& frame,
                 const tt::detect::IntegralImage& integral,
                 const PreparedTemplate& pt,
                 int x, int y) const;
    double nccPartTrimmed(const tt::Image& frame,
                          const tt::detect::IntegralImage& integral,
                          const PreparedTemplate& pt,
                          int x, int y) const;
    double rescoreCandidate(const tt::Image& frame,
                            const tt::detect::IntegralImage& integral,
                            const PreparedTemplate& pt,
                            const tt::Image& templGrad,
                            int x, int y, double sGray) const;
    void rerankWithHog(const tt::Image& baseImg, const tt::Rect& region,
                       int frameW, int frameH, bool isFullScan,
                       std::vector<tt::BBox>& candidates,
                       std::vector<tt::BBox>* diagAllRanked = nullptr) const;
    static float computeGyRatio(const tt::Image& img);
    static bool computeRgHist(const unsigned char* bgr, int imgW, int imgH, int stride,
                              const tt::Rect& rect, std::array<float, 64>& hist);
    static float bhattacharyyaCoeff(const std::array<float, 64>& a, const std::array<float, 64>& b);
    float computeColorSimilarity(const tt::Rect& frameBox, int frameW, int frameH) const;
    static bool isVerticalPillarLike(const tt::Image& frame, const tt::Rect& rect);
    void recordFullScanDiag(const tt::Image& baseImg, const tt::Rect& region,
                            int frameW, int frameH,
                            const std::vector<tt::BBox>& diagRanked,
                            const std::vector<Candidate>& coarseCands) const;
    static std::array<unsigned char, 64> sampleFrameSig64(const tt::Image& frame);
    bool isDuplicateFrame(const tt::Image& frame);
    double bestPrototypeHogSim(const std::vector<float>& hog) const;
    void verifyDcfAgainstInit(const tt::Image& frame, const tt::Rect& box,
                              double& verifyHogInit, double& verifyNccInit) const;
    void maybeRotateLostCoarseTemplate();
    std::vector<tt::BBox> detectWithDcf(const tt::Image& frame);
    std::vector<tt::BBox> matchGradLocal(const tt::Image& frame,
                                         const tt::Image& templGrad,
                                         const tt::Rect& region,
                                         double scale, double threshold) const;
    std::vector<Candidate> filterCoarseCandidates(std::vector<Candidate> cands, double iouThr) const;
    std::vector<Candidate> coarseScanTop(const tt::Image& topImg, double coarseThr,
                                         bool largeRoi, bool isFullFrame) const;
    std::vector<Candidate> coarseScanTopGrad(const tt::Image& topImg,
                                             bool largeRoi, bool isFullFrame) const;
    std::vector<Candidate> searchPartFallback(const std::vector<tt::Image>& framePyr) const;
    std::vector<Candidate> refinePyramid(const std::vector<tt::Image>& framePyr,
                                         std::vector<Candidate> curCandidates,
                                         double coarseThr, bool largeRoi) const;
    std::vector<tt::BBox> refineFineScales(const tt::Image& baseImg, const Candidate& bestCand, bool largeRoi) const;
    bool isLocalMax(const std::vector<double>& scores, int sw, int sh, int i, int j, double s) const;
    void rebuildScalesFromRaw();
};
