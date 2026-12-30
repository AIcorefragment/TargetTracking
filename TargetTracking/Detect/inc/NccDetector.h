#pragma once

#include "Types.h"
#include "Detector.h"
#include "IntegralImage.h"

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

    NccDetector() = default;
    explicit NccDetector(const Config& cfg) : cfg_(cfg) {}

    void setScoreThreshold(double threshold);

    void setTemplate(const tt::Image& templ) override;
    std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override;
    bool updateTemplate(const tt::Image& frame, const tt::Rect& box, double alpha = 0.15, double beta = 0.05, bool saveSnapshot = false);
    void resetToInitTemplate();
    bool useLastGoodTemplate();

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

    Config cfg_;
    tt::Image rawTempl_;    /* 原始参考图 */
    int pyramidLevels_ = 1;
    std::vector<CoarseScaleEntry> coarseScales_;
    tt::Image initTempl_;
    tt::Image lastGoodTempl_;
    int hogW_ = 32;
    int hogH_ = 64;
    std::vector<float> initHog_;
    std::vector<float> rawHog_;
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
    void rerankWithHog(const tt::Image& baseImg, std::vector<tt::BBox>& candidates) const;
    std::vector<tt::BBox> matchGradLocal(const tt::Image& frame,
                                         const tt::Image& templGrad,
                                         const tt::Rect& region,
                                         double scale, double threshold) const;
    std::vector<Candidate> filterCoarseCandidates(std::vector<Candidate> cands, double iouThr) const;
    std::vector<Candidate> coarseScanTop(const tt::Image& topImg, double coarseThr, bool largeRoi) const;
    std::vector<Candidate> coarseScanTopGrad(const tt::Image& topImg, bool largeRoi) const;
    std::vector<Candidate> searchPartFallback(const std::vector<tt::Image>& framePyr) const;
    std::vector<Candidate> refinePyramid(const std::vector<tt::Image>& framePyr,
                                         std::vector<Candidate> curCandidates,
                                         double coarseThr, bool largeRoi) const;
    std::vector<tt::BBox> refineFineScales(const tt::Image& baseImg, const Candidate& bestCand, bool largeRoi) const;
    bool isLocalMax(const std::vector<double>& scores, int sw, int sh, int i, int j, double s) const;
    void rebuildScalesFromRaw();
};
