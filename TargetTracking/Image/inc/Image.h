#pragma once // [Lead fix] 移除重复的 #pragma once
#include <vector>
#include <cstdint>
#include "Types.h"  

namespace tt {

    // 彩色图（BGR，3 字节/像素，行优先）
    struct ColorImage {
        int width = 0, height = 0;
        std::vector<unsigned char> data;
    };

    // 色度图：只留颜色比例 r、g（0~255）
    struct Chroma {
        int width = 0, height = 0;
        std::vector<unsigned char> r, g;
    };

    // 分块颜色直方图：上下各 16x16 格
    struct Hist {
        static constexpr int GRID = 16;
        std::vector<float> upper, lower, combined;  // 各 256 个
    };

    // 第一批
    ColorImage toColorImage(const unsigned char* bgr, int w, int h, int step);
    Image      toGray(const ColorImage& src);
    Chroma     toChroma(const ColorImage& src);
    Hist       makeHist(const Chroma& c);
    Image      crop(const Image& src, const Rect& r);
    ColorImage crop(const ColorImage& src, const Rect& r);
    Rect       scaleRect(const Rect& r, double s);

    //第二批 
    Image gaussianBlur(const Image& src, int ksize);
    Image downsample(const Image& src, int factor);
    Image resizeBilinear(const Image& src, int newW, int newH);
    Image resizeToHeight(const Image& src, int targetH);

    //第三批
    Rect unscaleRect(const Rect& r, double s);
    bool loadBMP(const char* path, ColorImage& out);
    bool saveBMP(const char* path, const Image& src);

    // 结构件
    struct Pyramid {
        Image L[3];                  // L0 原图, L1 = 1/2, L2 = 1/4
    };
    Pyramid buildPyramid(const Image& src);

    struct IntegralImage {
        int width = 0, height = 0;        // 原图尺寸
        std::vector<int64_t> sum;         // (width+1)*(height+1)
    };
    IntegralImage makeIntegral(const Image& src);
    int64_t rectSum(const IntegralImage& ii, const Rect& r);

    //可选
    Image gammaLUT(const Image& src, double gamma);
}  // namespace tt