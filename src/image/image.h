// ============================================================
//  src/image/image.h  ——  图像基础模块
//  【负责人：周雨欣】
//  范围：灰度化、缩放（双线性/高斯/金字塔）、积分图、伽玛矫正、
//        颜色特征、坐标换算
//
//  规则：这个目录只有周雨欣改。别人要用，只调这里声明的函数。
// ============================================================
#pragma once
#include "types.h"

namespace core {

Gray toGray(const unsigned char* bgr, int w, int h, int stride);
Gray downsample(const Gray& s, int f);
Gray resizeBilinear(const Gray& s, int nw, int nh);
Gray crop(const Gray& s, int x, int y, int w, int h);
Gray gammaCorrect(const Gray& s, double gamma);
Gray gaussianBlur(const Gray& s, double sigma);
Gray downsampleGauss(const Gray& s, int f, double sigma);
double colorSimilarity(const Gray& a, const Gray& b);

struct Integral {
    int w = 0, h = 0;
    std::vector<long long> S, S2;

    void build(const Gray& g);
    long long sum(int x, int y, int tw, int th) const;
    long long sum2(int x, int y, int tw, int th) const;
};

struct Pyramid {
    Gray lv[3];
    void build(const Gray& src);
};

struct ViewMap {
    double scale = 1.0;
    int offsetX = 0, offsetY = 0;
    int imgW = 0, imgH = 0;

    static ViewMap fit(int imgW, int imgH, int viewW, int viewH);
    int toImageX(int mx) const;
    int toImageY(int my) const;
};

} // namespace core
