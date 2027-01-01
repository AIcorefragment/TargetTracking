#include "HogFeature.h"
#include "Image.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tt::detect {

namespace {

// 对单个 2x2 cell block 做 L2-Hys 归一化（L2 -> 0.2 截断 -> 再 L2）
void normalizeBlockL2Hys(float* block, int len) {
    constexpr float kEps = 1e-6f;
    float sumSq = 0.0f;
    for (int i = 0; i < len; ++i) sumSq += block[i] * block[i];
    const float inv1 = 1.0f / std::sqrt(sumSq + kEps * kEps);
    sumSq = 0.0f;
    for (int i = 0; i < len; ++i) {
        const float v = std::min(block[i] * inv1, 0.2f);
        block[i] = v;
        sumSq += v * v;
    }
    const float inv2 = 1.0f / std::sqrt(sumSq + kEps * kEps);
    for (int i = 0; i < len; ++i) block[i] *= inv2;
}

// 逐像素算无符号梯度（0~180°）并双线性投票到 8x8 cell 的 9 个方向 bin
std::vector<float> accumulateHogCells(const tt::Image& norm, int cellsX, int cellsY) {
    std::vector<float> cells(static_cast<size_t>(cellsX) * static_cast<size_t>(cellsY) * 9u, 0.0f);
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;
    for (int y = 0; y < norm.height; ++y) {
        const int yu = std::max(0, y - 1);
        const int yd = std::min(norm.height - 1, y + 1);
        for (int x = 0; x < norm.width; ++x) {
            const int xl = std::max(0, x - 1);
            const int xr = std::min(norm.width - 1, x + 1);
            const float gx = static_cast<float>(norm.at(xr, y)) - static_cast<float>(norm.at(xl, y));
            const float gy = static_cast<float>(norm.at(x, yd)) - static_cast<float>(norm.at(x, yu));
            const float mag = std::sqrt(gx * gx + gy * gy);
            if (mag <= 1e-6f) continue;

            float deg = std::atan2(gy, gx) * kRadToDeg;
            if (deg < 0.0f) deg += 180.0f;
            if (deg >= 180.0f) deg -= 180.0f;
            const float binF = deg / 20.0f;
            const int b0 = static_cast<int>(binF) % 9;
            const int b1 = (b0 + 1) % 9;
            const float w1 = binF - static_cast<float>(static_cast<int>(binF));
            const size_t base = (static_cast<size_t>(y / 8) * static_cast<size_t>(cellsX) + static_cast<size_t>(x / 8)) * 9u;
            cells[base + static_cast<size_t>(b0)] += mag * (1.0f - w1);
            cells[base + static_cast<size_t>(b1)] += mag * w1;
        }
    }
    return cells;
}

} // namespace

std::vector<float> computeHogDescriptor(const tt::Image& src, int gridW, int gridH) {
    if (src.width <= 0 || src.height <= 0 ||
        src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height)) {
        return {};
    }
    if (gridW < 16 || gridH < 16 || (gridW % 8) != 0 || (gridH % 8) != 0) {
        return {};
    }

    tt::Image norm = (src.width == gridW && src.height == gridH)
        ? src : tt::resizeBilinear(src, gridW, gridH);
    if (norm.data.size() < static_cast<size_t>(gridW) * static_cast<size_t>(gridH)) return {};
    const int cellsX = gridW / 8;
    const int cellsY = gridH / 8;
    std::vector<float> cells = accumulateHogCells(norm, cellsX, cellsY);

    const int blocksX = cellsX - 1;
    const int blocksY = cellsY - 1;
    std::vector<float> desc(static_cast<size_t>(blocksX) * static_cast<size_t>(blocksY) * 36u, 0.0f);
    size_t outOff = 0;
    for (int by = 0; by < blocksY; ++by) {
        for (int bx = 0; bx < blocksX; ++bx) {
            float* blk = &desc[outOff];
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const size_t cBase = (static_cast<size_t>(by + dy) * static_cast<size_t>(cellsX) + static_cast<size_t>(bx + dx)) * 9u;
                    std::memcpy(blk + (dy * 2 + dx) * 9, &cells[cBase], 9u * sizeof(float));
                }
            }
            normalizeBlockL2Hys(blk, 36);
            outOff += 36u;
        }
    }

    double gSumSq = 0.0;
    for (float v : desc) gSumSq += static_cast<double>(v) * static_cast<double>(v);
    if (gSumSq <= 1e-12) return {};
    const float invG = static_cast<float>(1.0 / std::sqrt(gSumSq));
    for (float& v : desc) v *= invG;
    return desc;
}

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
        const double da = static_cast<double>(a[i]) - meanA;
        const double db = static_cast<double>(b[i]) - meanB;
        dot += da * db;
        varA += da * da;
        varB += db * db;
    }
    if (varA <= 1e-12 || varB <= 1e-12) return 0.0;
    return std::clamp(dot / std::sqrt(varA * varB), -1.0, 1.0);
}

} // namespace tt::detect
