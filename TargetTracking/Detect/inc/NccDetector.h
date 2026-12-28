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
    };

    Config cfg_;
    PreparedTemplate prepared_;

    static int64_t dotProductRow(const unsigned char* a, const unsigned char* b, int len);
    double nccAt(const tt::Image& frame,
                 const tt::detect::IntegralImage& integral,
                 const PreparedTemplate& pt,
                 int x, int y) const;
    bool isLocalMax(const std::vector<double>& scores, int sw, int sh, int i, int j, double s) const;
};
