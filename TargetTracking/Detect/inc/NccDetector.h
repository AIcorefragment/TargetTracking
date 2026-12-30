#pragma once

#include "Types.h"
#include "Detector.h"
#include "DcfCore.h"
#include "IntegralImage.h"

#include <array>
#include <cstdint>
#include <vector>

namespace tt {
namespace detail {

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

} // namespace detail
} // namespace tt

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
    using PreparedTemplate = tt::detail::PreparedTemplate;
    using CoarseScaleEntry = tt::detail::CoarseScaleEntry;
    using Candidate = tt::detail::Candidate;
    using Prototype = tt::detail::Prototype;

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

    void recordFullScanDiag(const tt::Image& baseImg, const tt::Rect& region,
                            int frameW, int frameH,
                            const std::vector<tt::BBox>& diagRanked,
                            const std::vector<Candidate>& coarseCands) const;
    static std::array<unsigned char, 64> sampleFrameSig64(const tt::Image& frame, const tt::Rect& roi);
    bool isDuplicateFrame(const tt::Image& frame, const tt::Rect& roi);
    void maybeRotateLostCoarseTemplate();
    std::vector<tt::BBox> detectWithDcf(const tt::Image& frame);
    void rebuildScalesFromRaw();
};
