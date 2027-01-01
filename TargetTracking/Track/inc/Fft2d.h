#pragma once
// [Lead fix] 归位至 Track 模块：纯手写 Radix-2 1D/2D FFT（供 DcfCore 频域跟踪使用）

#include <vector>

namespace tt::fft {

struct Complex {
    float re = 0.0f;
    float im = 0.0f;
};

inline Complex operator+(const Complex& a, const Complex& b) { return { a.re + b.re, a.im + b.im }; }
inline Complex operator-(const Complex& a, const Complex& b) { return { a.re - b.re, a.im - b.im }; }
inline Complex operator*(const Complex& a, const Complex& b) {
    return { a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re };
}
inline Complex conj(const Complex& a) { return { a.re, -a.im }; }
inline float normSq(const Complex& a) { return a.re * a.re + a.im * a.im; }

bool isPowerOfTwo(int n);
void fft1d(std::vector<Complex>& data, bool inverse = false);
void fft2d(std::vector<Complex>& data, int width, int height, bool inverse = false);

} // namespace tt::fft
