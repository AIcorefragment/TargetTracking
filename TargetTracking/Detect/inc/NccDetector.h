#pragma once

#include "Types.h"
#include "Detector.h"
#include "IntegralImage.h"

#include <cstdint>
#include <vector>

class NccDetector : public IDetector {
public:
    struct Config {
        double scoreThreshold = 0.8;
        double nmsIoU = 0.4;
        double minScale = 0.50;
        double maxScale = 1.50;
        double coarseScaleStep = 0.05;
        double fineScaleStep = 0.01;
        int minTemplateDim = 16;
        int maxPyramidLevels = 3;
        int topKCoarse = 5;
        int refineRadius = 3;
    };

    NccDetector() = default;
    explicit NccDetector(const Config& cfg) : cfg_(cfg) {}

    void setScoreThreshold(double threshold);

    void setTemplate(const tt::Image& templ) override;
    std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override;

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
    PreparedTemplate prepared_;
    tt::Image rawTempl_;    /* 原始参考图 */
    std::vector<PreparedTemplate> coarseTemplates_; /* 提前算好的粗尺度模板 */
    int pyramidLevels_ = 1;
    std::vector<CoarseScaleEntry> coarseScales_;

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
};
