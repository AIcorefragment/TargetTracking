#include "Fft2d.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tt::fft {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

// 迭代位反转 Radix-2 Cooley-Tukey 1D FFT（原地变换，inverse=true 时除以 n）
void fft1dInPlace(Complex* data, int n, bool inverse) {
    if (!data || n <= 1 || !isPowerOfTwo(n)) return;

    // 1. 位反转重排输入序列
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(data[i], data[j]);
    }

    // 2. 按蝶形长度 2, 4, ..., n 逐级合并（前向负相位，逆向正相位）
    const double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const double ang = sign * kTwoPi / static_cast<double>(len);
        const double wStepRe = std::cos(ang);
        const double wStepIm = std::sin(ang);

        for (int i = 0; i < n; i += len) {
            double wRe = 1.0;
            double wIm = 0.0;
            for (int j = 0; j < half; ++j) {
                const Complex u = data[i + j];
                const Complex& b = data[i + j + half];
                const float wr = static_cast<float>(wRe);
                const float wi = static_cast<float>(wIm);
                const Complex v{ b.re * wr - b.im * wi, b.re * wi + b.im * wr };
                data[i + j] = u + v;
                data[i + j + half] = u - v;

                const double nextRe = wRe * wStepRe - wIm * wStepIm;
                wIm = wRe * wStepIm + wIm * wStepRe;
                wRe = nextRe;
            }
        }
    }

    // 3. 逆变换归一化除以点数 N
    if (inverse) {
        const float invN = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            data[i].re *= invN;
            data[i].im *= invN;
        }
    }
}

} // namespace

// 判断整数是否为 2 的正整数次幂
bool isPowerOfTwo(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// 1D 快速傅里叶变换接口（仅处理 2 的幂长度）
void fft1d(std::vector<Complex>& data, bool inverse) {
    const int n = static_cast<int>(data.size());
    if (!isPowerOfTwo(n)) return;
    fft1dInPlace(data.data(), n, inverse);
}

// 2D 快速傅里叶变换：先行后列原地变换（逆变换总计除以 width * height）
void fft2d(std::vector<Complex>& data, int width, int height, bool inverse) {
    if (!isPowerOfTwo(width) || !isPowerOfTwo(height)) return;
    if (data.size() < static_cast<size_t>(width) * static_cast<size_t>(height)) return;

    // 1. 逐行做 1D FFT
    for (int y = 0; y < height; ++y) {
        fft1dInPlace(&data[static_cast<size_t>(y) * static_cast<size_t>(width)], width, inverse);
    }

    // 2. 逐列提取、做 1D FFT 后写回（小尺寸用栈缓冲避免堆分配）
    Complex stackCol[64];
    std::vector<Complex> heapCol;
    Complex* col = (height <= 64) ? stackCol : (heapCol.resize(static_cast<size_t>(height)), heapCol.data());

    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) {
            col[y] = data[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
        }
        fft1dInPlace(col, height, inverse);
        for (int y = 0; y < height; ++y) {
            data[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] = col[y];
        }
    }
}

} // namespace tt::fft
