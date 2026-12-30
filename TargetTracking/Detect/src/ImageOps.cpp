#include "ImageOps.h"
#include "Image.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace tt::detect {

    tt::Rect clampRect(const tt::Rect& r, int imgW, int imgH) {
        if (imgW <= 0 || imgH <= 0 || r.w <= 0 || r.h <= 0) return { 0, 0, 0, 0 };
        int64_t x2 = static_cast<int64_t>(r.x) + r.w;
        int64_t y2 = static_cast<int64_t>(r.y) + r.h;
        int64_t nx1 = std::max<int64_t>(0, r.x);
        int64_t ny1 = std::max<int64_t>(0, r.y);
        int64_t nx2 = std::min<int64_t>(imgW, x2);
        int64_t ny2 = std::min<int64_t>(imgH, y2);
        if (nx2 <= nx1 || ny2 <= ny1) return { 0, 0, 0, 0 };
        return { static_cast<int>(nx1), static_cast<int>(ny1),
                 static_cast<int>(nx2 - nx1), static_cast<int>(ny2 - ny1) };
    }

    tt::Image downsample2x(const tt::Image& src) {
        if (src.width <= 0 || src.height <= 0 ||
            src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height)) {
            return {};
        }
        tt::Image downSrc;
        downSrc.width = src.width / 2;
        downSrc.height = src.height / 2;
        if (downSrc.width <= 0 || downSrc.height <= 0) return {};

        downSrc.data.resize(static_cast<size_t>(downSrc.width) * static_cast<size_t>(downSrc.height));
        for (int y = 0; y < downSrc.height; ++y) {
            for (int x = 0; x < downSrc.width; ++x) {
                int sum = src.at(2 * x, 2 * y)
                    + src.at(2 * x + 1, 2 * y)
                    + src.at(2 * x, 2 * y + 1)
                    + src.at(2 * x + 1, 2 * y + 1);
                downSrc.data[static_cast<size_t>(y) * static_cast<size_t>(downSrc.width) + static_cast<size_t>(x)] =
                    static_cast<unsigned char>((sum + 2) / 4);
            }
        }
        return downSrc;
    }

    std::vector<tt::Image> buildPyramid(const tt::Image& src, int maxLevels, int minDim) {
        if (maxLevels <= 0 || src.width <= 0 || src.height <= 0 ||
            src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height)) {
            return {};
        }
        std::vector<tt::Image> pyr;
        pyr.push_back(src);
        while (static_cast<int>(pyr.size()) < maxLevels) {
            const tt::Image& prev = pyr.back();
            if (prev.width / 2 <= 0 || prev.height / 2 <= 0) break;
            if (prev.width / 2 < minDim || prev.height / 2 < minDim) break;
            pyr.push_back(downsample2x(prev));
        }
        return pyr;
    }

    /* 小图裁切 */
    tt::Image cropImage(const tt::Image& src, const tt::Rect& r) {
        if (src.width <= 0 || src.height <= 0 || src.data.size() < (size_t)src.width * src.height)return {};
        tt::Rect cr = clampRect(r, src.width, src.height);
        if (cr.w <= 0 || cr.h <= 0)return {};
        tt::Image ImageOut;
        ImageOut.width = cr.w;
        ImageOut.height = cr.h;
        ImageOut.data.resize((size_t)cr.w * cr.h);
        for (int y = 0;y < cr.h;y++) {
            unsigned char* dstRow = &ImageOut.data[static_cast<size_t>(y) * static_cast<size_t>(cr.w)];
            const unsigned char* srcRow = &src.data[static_cast<size_t>(cr.y + y) * static_cast<size_t>(src.width) + static_cast<size_t>(cr.x)];
            std::memcpy(dstRow, srcRow, static_cast<size_t>(cr.w));
        }
        return ImageOut;
    }

    // 计算 3x3 轻量平滑后的 Sobel 梯度幅值图（边界填 0）
    tt::Image computeGradMag(const tt::Image& src) {
        if (src.width <= 0 || src.height <= 0 ||
            src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height)) {
            return {};
        }
        const int w = src.width;
        const int h = src.height;
        tt::Image out;
        out.width = w;
        out.height = h;
        out.data.assign(static_cast<size_t>(w) * static_cast<size_t>(h), 0);
        if (w < 3 || h < 3) {
            return out;
        }

        // 1. 先做 3x3 高斯权重平滑 [1,2,1;2,4,2;1,2,1]/16，边界复制原像素避免伪边缘
        std::vector<unsigned char> smooth(src.data.begin(),
            src.data.begin() + static_cast<size_t>(w) * static_cast<size_t>(h));
        for (int y = 1; y < h - 1; ++y) {
            const unsigned char* r0 = &src.data[static_cast<size_t>(y - 1) * static_cast<size_t>(w)];
            const unsigned char* r1 = &src.data[static_cast<size_t>(y) * static_cast<size_t>(w)];
            const unsigned char* r2 = &src.data[static_cast<size_t>(y + 1) * static_cast<size_t>(w)];
            unsigned char* dst = &smooth[static_cast<size_t>(y) * static_cast<size_t>(w)];
            for (int x = 1; x < w - 1; ++x) {
                int s = r0[x - 1] + 2 * r0[x] + r0[x + 1]
                      + 2 * r1[x - 1] + 4 * r1[x] + 2 * r1[x + 1]
                      + r2[x - 1] + 2 * r2[x] + r2[x + 1];
                dst[x] = static_cast<unsigned char>((s + 8) >> 4);
            }
        }

        // 2. 在平滑图内部计算 3x3 Sobel 梯度幅值 (|gx| + |gy|) / 4，边界保持为 0
        for (int y = 1; y < h - 1; ++y) {
            const unsigned char* r0 = &smooth[static_cast<size_t>(y - 1) * static_cast<size_t>(w)];
            const unsigned char* r1 = &smooth[static_cast<size_t>(y) * static_cast<size_t>(w)];
            const unsigned char* r2 = &smooth[static_cast<size_t>(y + 1) * static_cast<size_t>(w)];
            unsigned char* dst = &out.data[static_cast<size_t>(y) * static_cast<size_t>(w)];
            for (int x = 1; x < w - 1; ++x) {
                int gx = -r0[x - 1] + r0[x + 1] - 2 * r1[x - 1] + 2 * r1[x + 1] - r2[x - 1] + r2[x + 1];
                int gy = -r0[x - 1] - 2 * r0[x] - r0[x + 1] + r2[x - 1] + 2 * r2[x] + r2[x + 1];
                dst[x] = static_cast<unsigned char>(std::min(255, (std::abs(gx) + std::abs(gy)) / 4));
            }
        }
        return out;
    }

    namespace {
        // 对单个 2x2 cell block 做 L2-Hys 归一化（L2 -> 0.2 截断 -> 再 L2）
        void normalizeBlockL2Hys(float* block, int len) {
            constexpr float kEps = 1e-6f;
            float sumSq = 0.0f;
            for (int i = 0; i < len; ++i) sumSq += block[i] * block[i];
            float inv1 = 1.0f / std::sqrt(sumSq + kEps * kEps);
            sumSq = 0.0f;
            for (int i = 0; i < len; ++i) {
                float v = std::min(block[i] * inv1, 0.2f);
                block[i] = v;
                sumSq += v * v;
            }
            float inv2 = 1.0f / std::sqrt(sumSq + kEps * kEps);
            for (int i = 0; i < len; ++i) block[i] *= inv2;
        }
        // 逐像素算无符号梯度（0~180°）并双线性投票到 8x8 cell 的 9 个方向 bin
        std::vector<float> accumulateHogCells(const tt::Image& norm, int cellsX, int cellsY) {
            std::vector<float> cells(static_cast<size_t>(cellsX) * static_cast<size_t>(cellsY) * 9u, 0.0f);
            constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;
            for (int y = 0; y < norm.height; ++y) {
                int yu = std::max(0, y - 1);
                int yd = std::min(norm.height - 1, y + 1);
                for (int x = 0; x < norm.width; ++x) {
                    int xl = std::max(0, x - 1);
                    int xr = std::min(norm.width - 1, x + 1);
                    float gx = static_cast<float>(norm.at(xr, y)) - static_cast<float>(norm.at(xl, y));
                    float gy = static_cast<float>(norm.at(x, yd)) - static_cast<float>(norm.at(x, yu));
                    float mag = std::sqrt(gx * gx + gy * gy);
                    if (mag <= 1e-6f) continue;

                    float deg = std::atan2(gy, gx) * kRadToDeg;
                    if (deg < 0.0f) deg += 180.0f;
                    if (deg >= 180.0f) deg -= 180.0f;
                    float binF = deg / 20.0f;
                    int b0 = static_cast<int>(binF) % 9;
                    int b1 = (b0 + 1) % 9;
                    float w1 = binF - static_cast<float>(static_cast<int>(binF));
                    size_t base = (static_cast<size_t>(y / 8) * static_cast<size_t>(cellsX) + static_cast<size_t>(x / 8)) * 9u;
                    cells[base + static_cast<size_t>(b0)] += mag * (1.0f - w1);
                    cells[base + static_cast<size_t>(b1)] += mag * w1;
                }
            }
            return cells;
        }
    } // namespace

    // 提取纯手写 8x8 cell / 9-bin 无符号梯度 HOG 描述子（2x2 block L2-Hys + 整体 L2 归一化）
    std::vector<float> computeHogDescriptor(const tt::Image& src, int gridW, int gridH) {
        if (src.width <= 0 || src.height <= 0 ||
            src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height)) {
            return {};
        }
        if (gridW < 16 || gridH < 16 || (gridW % 8) != 0 || (gridH % 8) != 0) {
            return {};
        }

        // 1. 统一缩放到固定 HOG 网格尺寸并统计 8x8 cell 方向直方图
        tt::Image norm = (src.width == gridW && src.height == gridH)
            ? src : tt::resizeBilinear(src, gridW, gridH);
        if (norm.data.size() < static_cast<size_t>(gridW) * static_cast<size_t>(gridH)) return {};
        const int cellsX = gridW / 8;
        const int cellsY = gridH / 8;
        std::vector<float> cells = accumulateHogCells(norm, cellsX, cellsY);

        // 2. 2x2 cell 滑动 block 拼接并逐块做 L2-Hys 归一化
        const int blocksX = cellsX - 1;
        const int blocksY = cellsY - 1;
        std::vector<float> desc(static_cast<size_t>(blocksX) * static_cast<size_t>(blocksY) * 36u, 0.0f);
        size_t outOff = 0;
        for (int by = 0; by < blocksY; ++by) {
            for (int bx = 0; bx < blocksX; ++bx) {
                float* blk = &desc[outOff];
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        size_t cBase = (static_cast<size_t>(by + dy) * static_cast<size_t>(cellsX) + static_cast<size_t>(bx + dx)) * 9u;
                        std::memcpy(blk + (dy * 2 + dx) * 9, &cells[cBase], 9u * sizeof(float));
                    }
                }
                normalizeBlockL2Hys(blk, 36);
                outOff += 36u;
            }
        }

        // 3. 整体做单位 L2 归一化，使余弦相似度退化为纯点积
        double gSumSq = 0.0;
        for (float v : desc) gSumSq += static_cast<double>(v) * static_cast<double>(v);
        if (gSumSq <= 1e-12) return {};
        float invG = static_cast<float>(1.0 / std::sqrt(gSumSq));
        for (float& v : desc) v *= invG;
        return desc;
    }

    // 自适应长宽比重载：竖长目标用 32x64，横宽目标用 64x32
    std::vector<float> computeHogDescriptor(const tt::Image& src) {
        if (src.width <= 0 || src.height <= 0) return {};
        return (src.height >= src.width)
            ? computeHogDescriptor(src, 32, 64)
            : computeHogDescriptor(src, 64, 32);
    }

    // 计算两个特征向量的余弦相似度（范围 [-1, 1]）
    double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.empty() || a.size() != b.size()) return 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double va = static_cast<double>(a[i]);
            double vb = static_cast<double>(b[i]);
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        double denom = std::sqrt(na * nb);
        if (denom <= 1e-12) return 0.0;
        return std::clamp(dot / denom, -1.0, 1.0);
    }

    // 计算两个特征向量的去均值余弦相似度（Pearson 相关），消除非负 HOG 基线虚高
    double centeredCosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.empty() || a.size() != b.size()) return 0.0;
        const double invN = 1.0 / static_cast<double>(a.size());
        double meanA = 0.0, meanB = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            meanA += static_cast<double>(a[i]);
            meanB += static_cast<double>(b[i]);
        }
        meanA *= invN;
        meanB *= invN;

        double dot = 0.0, varA = 0.0, varB = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double da = static_cast<double>(a[i]) - meanA;
            double db = static_cast<double>(b[i]) - meanB;
            dot += da * db;
            varA += da * da;
            varB += db * db;
        }
        if (varA <= 1e-12 || varB <= 1e-12) return 0.0;
        return std::clamp(dot / std::sqrt(varA * varB), -1.0, 1.0);
    }

} // namespace tt::detect
