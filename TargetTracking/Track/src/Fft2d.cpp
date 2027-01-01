#include "Fft2d.h"
// [Lead fix] 归位至 Track 模块：纯手写 Radix-2 FFT 与小尺寸旋转因子 LUT 实现

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tt::fft {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

// 预计算 N <= 64（2^1..2^6）的位反转表与单精度旋转因子表，消除热路径逐次 cos/sin 与 double 递推
struct SmallFftLut {
    static constexpr int kMaxLog2 = 6;
    static constexpr int kMaxN = 1 << kMaxLog2;
    int bitRev[kMaxLog2 + 1][kMaxN]{};
    // 每级蝶形 half = 1, 2, 4, 8, 16, 32 共需 1+2+4+8+16+32 = 63 个旋转因子
    float twFwdRe[kMaxN]{};
    float twFwdIm[kMaxN]{};
    float twInvRe[kMaxN]{};
    float twInvIm[kMaxN]{};

    SmallFftLut() {
        for (int lg = 1; lg <= kMaxLog2; ++lg) {
            const int n = 1 << lg;
            for (int i = 0; i < n; ++i) {
                int rev = 0;
                for (int b = 0; b < lg; ++b) {
                    if (i & (1 << b)) rev |= (1 << (lg - 1 - b));
                }
                bitRev[lg][i] = rev;
            }
        }
        for (int half = 1; half < kMaxN; half <<= 1) {
            const double step = kTwoPi / static_cast<double>(half << 1);
            for (int j = 0; j < half; ++j) {
                const double ang = step * static_cast<double>(j);
                const float c = static_cast<float>(std::cos(ang));
                const float s = static_cast<float>(std::sin(ang));
                twFwdRe[half + j] = c;
                twFwdIm[half + j] = -s;
                twInvRe[half + j] = c;
                twInvIm[half + j] = s;
            }
        }
    }
};

const SmallFftLut& smallFftLut() {
    static const SmallFftLut kLut;
    return kLut;
}

// 迭代位反转 Radix-2 Cooley-Tukey 1D FFT（原地变换，inverse=true 时除以 n）
void fft1dInPlace(Complex* data, int n, bool inverse) {
    if (!data || n <= 1 || !isPowerOfTwo(n)) return;

    if (n <= SmallFftLut::kMaxN) {
        const SmallFftLut& lut = smallFftLut();
        int lg = 0;
        for (int t = n; t > 1; t >>= 1) ++lg;
        const int* rev = lut.bitRev[lg];
        for (int i = 0; i < n; ++i) {
            const int j = rev[i];
            if (i < j) std::swap(data[i], data[j]);
        }

        const float* twRe = inverse ? lut.twInvRe : lut.twFwdRe;
        const float* twIm = inverse ? lut.twInvIm : lut.twFwdIm;
        for (int half = 1; half < n; half <<= 1) {
            const int len = half << 1;
            const float* wRe = twRe + half;
            const float* wIm = twIm + half;
            for (int i = 0; i < n; i += len) {
                Complex* lo = data + i;
                Complex* hi = data + i + half;
                for (int j = 0; j < half; ++j) {
                    const float wr = wRe[j];
                    const float wi = wIm[j];
                    const float br = hi[j].re;
                    const float bi = hi[j].im;
                    const float vr = br * wr - bi * wi;
                    const float vi = br * wi + bi * wr;
                    const float ur = lo[j].re;
                    const float ui = lo[j].im;
                    lo[j].re = ur + vr;
                    lo[j].im = ui + vi;
                    hi[j].re = ur - vr;
                    hi[j].im = ui - vi;
                }
            }
        }
        if (inverse) {
            const float invN = 1.0f / static_cast<float>(n);
            for (int i = 0; i < n; ++i) {
                data[i].re *= invN;
                data[i].im *= invN;
            }
        }
        return;
    }

    // 1. 位反转重排输入序列（大尺寸回退路径）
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
