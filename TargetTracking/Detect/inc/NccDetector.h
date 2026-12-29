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
    bool updateTemplate(const tt::Image& frame, const tt::Rect& box, double alpha = 0.10, double beta = 0.05);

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
    };

    Config cfg_;
    tt::Image rawTempl_;    /* 原始参考图 */
    int pyramidLevels_ = 1;
    std::vector<CoarseScaleEntry> coarseScales_;
    tt::Image initTempl_;

    static PreparedTemplate prepareTemplate(const tt::Image& img, double scale);
    std::vector<tt::BBox> matchSingleScale(const tt::Image& frame,
                                           const tt::detect::IntegralImage& integral,
                                           const PreparedTemplate& pt,
                                           const tt::Rect& region,
                                           double threshold) const;

    static int64_t dotProductRow(const unsigned char* a, const unsigned char* b, int len);
    double nccAt(const tt::Image& frame,
                 const tt::detect::IntegralImage& integral,
                 const PreparedTemplate& pt,
                 int x, int y) const;
    bool isLocalMax(const std::vector<double>& scores, int sw, int sh, int i, int j, double s) const;
    void rebuildScalesFromRaw();
};
