#pragma once
// [Lead fix] 归位至 Image 模块：轻量 O(1) 三通道对手色与灰世界积分图

#include "Types.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tt {

// 轻量 O(1) 灰世界积分图工具：支持全图与局部 ROI 构建可复用 int32_t 亮度与对手色积分图
struct HeliosIntegral {
    int originX = 0;
    int originY = 0;
    int width = 0;
    int height = 0;
    int stride = 0;
    bool hasColor = false;
    bool hasAmbientContext = false;

    float frameL = 0.0f;
    float frameC1 = 0.0f;
    float frameC2 = 0.0f;

    std::vector<int32_t> iL;
    std::vector<int32_t> iO1;
    std::vector<int32_t> iO2;

    bool valid() const {
        return width > 0 && height > 0 && stride == width + 1 &&
               iL.size() >= static_cast<size_t>(stride) * static_cast<size_t>(height + 1);
    }

    void clear() {
        originX = 0;
        originY = 0;
        width = 0;
        height = 0;
        stride = 0;
        hasColor = false;
        hasAmbientContext = false;
        frameL = 0.0f;
        frameC1 = 0.0f;
        frameC2 = 0.0f;
    }

    // 仅针对目标周围局部 ROI 构建积分图，避免每帧对整张高清帧做全图累加
    bool buildRoi(const tt::Image& gray,
                  const tt::Rect& roi,
                  const unsigned char* bgr = nullptr,
                  int bgrWidth = 0,
                  int bgrHeight = 0,
                  int bgrStride = 0,
                  bool subtractColorBg = true,
                  const tt::Rect* excludeInnerBox = nullptr) {
        if (gray.width <= 0 || gray.height <= 0) {
            clear();
            return false;
        }
        const size_t fullPix = static_cast<size_t>(gray.width) * static_cast<size_t>(gray.height);
        const bool packedBgr = (!bgr && gray.data.size() >= fullPix * 3u);
        if (!packedBgr && gray.data.size() < fullPix) {
            clear();
            return false;
        }

        const int rx0 = std::clamp(roi.x, 0, gray.width - 1);
        const int ry0 = std::clamp(roi.y, 0, gray.height - 1);
        const int rx1 = std::clamp(roi.x + roi.w, rx0 + 1, gray.width);
        const int ry1 = std::clamp(roi.y + roi.h, ry0 + 1, gray.height);

        const unsigned char* colorPtr = nullptr;
        int colorRowStride = 0;
        if (bgr && bgrWidth == gray.width && bgrHeight == gray.height &&
            (bgrStride <= 0 || bgrStride >= gray.width * 3)) {
            colorPtr = bgr;
            colorRowStride = (bgrStride > 0) ? bgrStride : (gray.width * 3);
        } else if (packedBgr) {
            colorPtr = gray.data.data();
            colorRowStride = gray.width * 3;
        }

        originX = rx0;
        originY = ry0;
        width = rx1 - rx0;
        height = ry1 - ry0;
        stride = width + 1;
        hasColor = (colorPtr != nullptr);
        hasAmbientContext = subtractColorBg;

        const size_t total = static_cast<size_t>(stride) * static_cast<size_t>(height + 1);
        iL.resize(total);
        std::fill(iL.begin(), iL.begin() + stride, 0);

        const size_t roiPix = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (hasColor) {
            iO1.resize(total);
            iO2.resize(total);
            std::fill(iO1.begin(), iO1.begin() + stride, 0);
            std::fill(iO2.begin(), iO2.begin() + stride, 0);

            for (int y = 0; y < height; ++y) {
                const int srcY = ry0 + y;
                const unsigned char* gRow = packedBgr
                    ? nullptr
                    : (gray.data.data() + static_cast<size_t>(srcY) * static_cast<size_t>(gray.width) + static_cast<size_t>(rx0));
                const unsigned char* cRow = colorPtr
                    + static_cast<size_t>(srcY) * static_cast<size_t>(colorRowStride)
                    + static_cast<size_t>(rx0) * 3u;
                const int32_t* prevL = &iL[static_cast<size_t>(y) * static_cast<size_t>(stride)];
                const int32_t* prevO1 = &iO1[static_cast<size_t>(y) * static_cast<size_t>(stride)];
                const int32_t* prevO2 = &iO2[static_cast<size_t>(y) * static_cast<size_t>(stride)];
                int32_t* curL = &iL[static_cast<size_t>(y + 1) * static_cast<size_t>(stride)];
                int32_t* curO1 = &iO1[static_cast<size_t>(y + 1) * static_cast<size_t>(stride)];
                int32_t* curO2 = &iO2[static_cast<size_t>(y + 1) * static_cast<size_t>(stride)];

                curL[0] = 0;
                curO1[0] = 0;
                curO2[0] = 0;
                int32_t rowL = 0;
                int32_t rowO1 = 0;
                int32_t rowO2 = 0;

                for (int x = 0; x < width; ++x) {
                    const int b = static_cast<int>(cRow[x * 3 + 0]);
                    const int g = static_cast<int>(cRow[x * 3 + 1]);
                    const int r = static_cast<int>(cRow[x * 3 + 2]);
                    const int lVal = gRow ? static_cast<int>(gRow[x]) : ((r * 77 + g * 150 + b * 29) >> 8);
                    const int o1Val = r - g;
                    const int o2Val = ((r + g) >> 1) - b;

                    rowL += lVal;
                    rowO1 += o1Val;
                    rowO2 += o2Val;
                    curL[x + 1] = prevL[x + 1] + rowL;
                    curO1[x + 1] = prevO1[x + 1] + rowO1;
                    curO2[x + 1] = prevO2[x + 1] + rowO2;
                }
            }

            const size_t br = static_cast<size_t>(height) * static_cast<size_t>(stride) + static_cast<size_t>(width);
            int32_t bgSumL = iL[br];
            int32_t bgSumO1 = iO1[br];
            int32_t bgSumO2 = iO2[br];
            size_t bgPix = roiPix;

            // 局部 ROI 灰世界基准扣除目标自身内核，防止目标主色污染环境白平衡估计
            if (subtractColorBg && excludeInnerBox != nullptr && excludeInnerBox->w > 0 && excludeInnerBox->h > 0) {
                const int ix0 = std::clamp(excludeInnerBox->x - originX, 0, width);
                const int iy0 = std::clamp(excludeInnerBox->y - originY, 0, height);
                const int ix1 = std::clamp(excludeInnerBox->x + excludeInnerBox->w - originX, ix0, width);
                const int iy1 = std::clamp(excludeInnerBox->y + excludeInnerBox->h - originY, iy0, height);
                const size_t innerPix = static_cast<size_t>(ix1 - ix0) * static_cast<size_t>(iy1 - iy0);
                if (innerPix > 0 && roiPix > innerPix + 32u) {
                    const size_t r0 = static_cast<size_t>(iy0) * static_cast<size_t>(stride);
                    const size_t r1 = static_cast<size_t>(iy1) * static_cast<size_t>(stride);
                    bgSumL -= (iL[r1 + static_cast<size_t>(ix1)] - iL[r0 + static_cast<size_t>(ix1)]
                             - iL[r1 + static_cast<size_t>(ix0)] + iL[r0 + static_cast<size_t>(ix0)]);
                    bgSumO1 -= (iO1[r1 + static_cast<size_t>(ix1)] - iO1[r0 + static_cast<size_t>(ix1)]
                              - iO1[r1 + static_cast<size_t>(ix0)] + iO1[r0 + static_cast<size_t>(ix0)]);
                    bgSumO2 -= (iO2[r1 + static_cast<size_t>(ix1)] - iO2[r0 + static_cast<size_t>(ix1)]
                              - iO2[r1 + static_cast<size_t>(ix0)] + iO2[r0 + static_cast<size_t>(ix0)]);
                    bgPix = roiPix - innerPix;
                }
            }

            const float invN = 1.0f / static_cast<float>(bgPix);
            frameL = static_cast<float>(bgSumL) * invN;
            if (subtractColorBg) {
                const float denom = std::max(frameL, 12.0f) + 8.0f;
                frameC1 = (static_cast<float>(bgSumO1) * invN) / denom;
                frameC2 = (static_cast<float>(bgSumO2) * invN) / denom;
            } else {
                frameC1 = 0.0f;
                frameC2 = 0.0f;
            }
        } else {
            for (int y = 0; y < height; ++y) {
                const int srcY = ry0 + y;
                const unsigned char* gRow = gray.data.data()
                    + static_cast<size_t>(srcY) * static_cast<size_t>(gray.width)
                    + static_cast<size_t>(rx0);
                const int32_t* prevL = &iL[static_cast<size_t>(y) * static_cast<size_t>(stride)];
                int32_t* curL = &iL[static_cast<size_t>(y + 1) * static_cast<size_t>(stride)];
                curL[0] = 0;
                int32_t rowL = 0;
                for (int x = 0; x < width; ++x) {
                    rowL += static_cast<int32_t>(gRow[x]);
                    curL[x + 1] = prevL[x + 1] + rowL;
                }
            }

            const float invN = 1.0f / static_cast<float>(roiPix);
            const size_t br = static_cast<size_t>(height) * static_cast<size_t>(stride) + static_cast<size_t>(width);
            frameL = static_cast<float>(iL[br]) * invN;
            frameC1 = 0.0f;
            frameC2 = 0.0f;
        }
        return true;
    }

    bool build(const tt::Image& gray,
               const unsigned char* bgr = nullptr,
               int bgrWidth = 0,
               int bgrHeight = 0,
               int bgrStride = 0,
               bool subtractColorBg = true) {
        return buildRoi(gray, { 0, 0, gray.width, gray.height },
                        bgr, bgrWidth, bgrHeight, bgrStride, subtractColorBg, nullptr);
    }

    // O(1) 精确区域均值（输入为全图坐标系，内部自动减去 ROI 原点偏移，4 次整数加减）
    float rectMeanL(int x0, int y0, int x1, int y1) const {
        x0 = std::clamp(x0 - originX, 0, width - 1);
        y0 = std::clamp(y0 - originY, 0, height - 1);
        x1 = std::clamp(x1 - originX, x0 + 1, width);
        y1 = std::clamp(y1 - originY, y0 + 1, height);
        const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(stride);
        const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(stride);
        const int32_t s = iL[r1 + static_cast<size_t>(x1)]
                        - iL[r0 + static_cast<size_t>(x1)]
                        - iL[r1 + static_cast<size_t>(x0)]
                        + iL[r0 + static_cast<size_t>(x0)];
        return static_cast<float>(s) / static_cast<float>((x1 - x0) * (y1 - y0));
    }

    // O(1) 同时提取亮度与对手色区域均值
    void rectMeanLO1O2(int x0, int y0, int x1, int y1, float& mL, float& mO1, float& mO2) const {
        x0 = std::clamp(x0 - originX, 0, width - 1);
        y0 = std::clamp(y0 - originY, 0, height - 1);
        x1 = std::clamp(x1 - originX, x0 + 1, width);
        y1 = std::clamp(y1 - originY, y0 + 1, height);
        const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(stride);
        const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(stride);
        const float invArea = 1.0f / static_cast<float>((x1 - x0) * (y1 - y0));
        const int32_t sL = iL[r1 + static_cast<size_t>(x1)]
                         - iL[r0 + static_cast<size_t>(x1)]
                         - iL[r1 + static_cast<size_t>(x0)]
                         + iL[r0 + static_cast<size_t>(x0)];
        mL = static_cast<float>(sL) * invArea;
        if (hasColor) {
            const int32_t s1 = iO1[r1 + static_cast<size_t>(x1)]
                             - iO1[r0 + static_cast<size_t>(x1)]
                             - iO1[r1 + static_cast<size_t>(x0)]
                             + iO1[r0 + static_cast<size_t>(x0)];
            const int32_t s2 = iO2[r1 + static_cast<size_t>(x1)]
                             - iO2[r0 + static_cast<size_t>(x1)]
                             - iO2[r1 + static_cast<size_t>(x0)]
                             + iO2[r0 + static_cast<size_t>(x0)];
            mO1 = static_cast<float>(s1) * invArea;
            mO2 = static_cast<float>(s2) * invArea;
        } else {
            mO1 = 0.0f;
            mO2 = 0.0f;
        }
    }
};

} // namespace tt
