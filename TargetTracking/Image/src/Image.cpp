#include "Image.h"
#include <cstring>
#include <algorithm>
#include <cmath>

namespace tt {

    // 把 cv::Mat 的 data 拷贝成一块带 step 的连续 BGR 缓冲
    ColorImage toColorImage(const unsigned char* bgr, int w, int h, int step)
    {
        ColorImage out;
        // [Lead fix] 入参空指针、非正尺寸及 step 合法性校验
        if (!bgr || w <= 0 || h <= 0 || step < w * 3) return out;
        out.width = w; out.height = h;
        out.data.resize((size_t)w * h * 3);
        for (int y = 0; y < h; ++y)
            memcpy(&out.data[(size_t)y * w * 3], bgr + (size_t)y * step, (size_t)w * 3);
        return out;
    }

    // 加权灰度：0.299R + 0.587G + 0.114B（乘 1000 取整）
    Image toGray(const ColorImage& src)
    {
        Image g;
        g.width = src.width; g.height = src.height;
        g.data.resize((size_t)src.width * src.height);

        for (int y = 0; y < src.height; ++y) {
            const unsigned char* p = &src.data[(size_t)y * src.width * 3];
            for (int x = 0; x < src.width; ++x) {
                int b = p[x * 3], gg = p[x * 3 + 1], r = p[x * 3 + 2];
                g.data[(size_t)y * g.width + x] =
                    (unsigned char)((299 * r + 587 * gg + 114 * b) / 1000);
            }
        }
        return g;
    }

    // 色度：r = R/(R+G+B+1), g = G/(R+G+B+1)，乘 255 存 byte
    Chroma toChroma(const ColorImage& src)
    {
        Chroma c;
        c.width = src.width; c.height = src.height;
        size_t n = (size_t)src.width * src.height;
        c.r.resize(n); c.g.resize(n);

        for (size_t i = 0; i < n; ++i) {
            int b = src.data[i * 3], g = src.data[i * 3 + 1], r = src.data[i * 3 + 2];
            int sum = r + g + b + 1;          // +1 防止全黑除零
            c.r[i] = (unsigned char)(r * 255 / sum);
            c.g[i] = (unsigned char)(g * 255 / sum);
        }
        return c;
    }

    // 上下分块直方图：各 16x16，块内归一化，combined = 0.7*上 + 0.3*下
    Hist makeHist(const Chroma& c)
    {
        Hist h;
        int bins = Hist::GRID * Hist::GRID;
        h.upper.assign(bins, 0.0f);
        h.lower.assign(bins, 0.0f);

        int mid = c.height / 2;
        int topCount = 0, botCount = 0;

        for (int y = 0; y < c.height; ++y) {
            for (int x = 0; x < c.width; ++x) {
                size_t i = (size_t)y * c.width + x;
                int bin = (c.r[i] >> 4) * Hist::GRID + (c.g[i] >> 4);
                if (y < mid) { h.upper[bin] += 1.0f; ++topCount; }
                else { h.lower[bin] += 1.0f; ++botCount; }
            }
        }
        if (topCount > 0) for (float& v : h.upper) v /= (float)topCount;
        if (botCount > 0) for (float& v : h.lower) v /= (float)botCount;

        h.combined.resize(bins);
        for (int i = 0; i < bins; ++i)
            h.combined[i] = 0.7f * h.upper[i] + 0.3f * h.lower[i];
        return h;
    }

    // 灰度裁剪：先夹回图内，越界直接返回空图
    Image crop(const Image& src, const Rect& r)
    {
        Image out;
        int x0 = std::max(0, r.x), y0 = std::max(0, r.y);
        int x1 = std::min(src.width, r.x + r.w);
        int y1 = std::min(src.height, r.y + r.h);
        if (x1 <= x0 || y1 <= y0) return out;

        out.width = x1 - x0; out.height = y1 - y0;
        out.data.resize((size_t)out.width * out.height);
        for (int y = 0; y < out.height; ++y)
            memcpy(&out.data[(size_t)y * out.width],
                &src.data[(size_t)(y0 + y) * src.width + x0], out.width);
        return out;
    }

    // 彩色裁剪（同上，3 字节/像素）
    ColorImage crop(const ColorImage& src, const Rect& r)
    {
        ColorImage out;
        int x0 = std::max(0, r.x), y0 = std::max(0, r.y);
        int x1 = std::min(src.width, r.x + r.w);
        int y1 = std::min(src.height, r.y + r.h);
        if (x1 <= x0 || y1 <= y0) return out;

        out.width = x1 - x0; out.height = y1 - y0;
        out.data.resize((size_t)out.width * out.height * 3);
        for (int y = 0; y < out.height; ++y)
            memcpy(&out.data[(size_t)y * out.width * 3],
                &src.data[((size_t)(y0 + y) * src.width + x0) * 3],
                (size_t)out.width * 3);
        return out;
    }

    // 坐标换算：小图 -> 原图，四舍五入
    Rect scaleRect(const Rect& r, double s)
    {
        // [Lead fix] 使用 std::lround 修复负坐标四舍五入向零偏移问题
        Rect o;
        o.x = static_cast<int>(std::lround(r.x * s));
        o.y = static_cast<int>(std::lround(r.y * s));
        o.w = static_cast<int>(std::lround(r.w * s));
        o.h = static_cast<int>(std::lround(r.h * s));
        return o;
    }

    // 一维高斯核（归一化），ksize 必须是奇数
    static std::vector<float> makeGaussKernel(int ksize)
    {
        int r = ksize / 2;
        double sigma = ksize / 3.0;
        std::vector<float> k(ksize);
        double sum = 0.0;
        for (int i = 0; i < ksize; ++i) {
            double d = i - r;
            k[i] = (float)std::exp(-(d * d) / (2.0 * sigma * sigma));
            sum += k[i];
        }
        for (float& v : k) v = (float)(v / sum);
        return k;
    }

    // 可分离高斯：先横向一维，再纵向一维（复杂度 O(2k) 而不是 O(k*k)）
    Image gaussianBlur(const Image& src, int ksize)
    {
        // [Lead fix] 增加 data.size() 校验，并对输出像素做 [0, 255] clamp
        if (src.width <= 0 || src.height <= 0 ||
            src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height))
            return Image();
        if (ksize < 1) ksize = 1;
        if (ksize % 2 == 0) ++ksize;          // 强制奇数
        int r = ksize / 2;

        std::vector<float> k = makeGaussKernel(ksize);

        // 横向
        Image tmp;
        tmp.width = src.width; tmp.height = src.height;
        tmp.data.resize((size_t)src.width * src.height);
        for (int y = 0; y < src.height; ++y) {
            for (int x = 0; x < src.width; ++x) {
                float acc = 0.0f;
                for (int i = -r; i <= r; ++i) {
                    int xx = x + i;
                    if (xx < 0) xx = 0;
                    if (xx >= src.width) xx = src.width - 1;
                    acc += src.data[(size_t)y * src.width + xx] * k[i + r];
                }
                tmp.data[(size_t)y * src.width + x] =
                    static_cast<unsigned char>(std::clamp(static_cast<int>(acc + 0.5f), 0, 255));
            }
        }

        // 纵向
        Image out;
        out.width = src.width; out.height = src.height;
        out.data.resize(tmp.data.size());
        for (int y = 0; y < src.height; ++y) {
            for (int x = 0; x < src.width; ++x) {
                float acc = 0.0f;
                for (int i = -r; i <= r; ++i) {
                    int yy = y + i;
                    if (yy < 0) yy = 0;
                    if (yy >= src.height) yy = src.height - 1;
                    acc += tmp.data[(size_t)yy * src.width + x] * k[i + r];
                }
                out.data[(size_t)y * src.width + x] =
                    static_cast<unsigned char>(std::clamp(static_cast<int>(acc + 0.5f), 0, 255));
            }
        }
        return out;
    }

    // 先高斯、再隔行抽样（顺序不能反）
    Image downsample(const Image& src, int factor)
    {
        if (factor <= 1) return src;
        if (src.width <= 0 || src.height <= 0) return Image();

        Image blurred = gaussianBlur(src, 2 * factor + 1);   // 先模糊

        Image out;
        out.width = src.width / factor;
        out.height = src.height / factor;
        if (out.width <= 0 || out.height <= 0) return Image();

        out.data.resize((size_t)out.width * out.height);
        for (int y = 0; y < out.height; ++y)
            for (int x = 0; x < out.width; ++x)
                out.data[(size_t)y * out.width + x] =
                blurred.data[(size_t)(y * factor) * blurred.width + x * factor];
        return out;
    }

    // 双线性插值
    Image resizeBilinear(const Image& src, int newW, int newH)
    {
        Image out;
        // [Lead fix] 增加 data.size() 校验、sx/sy [0, dim-1] 上下界 clamp 与输出 [0, 255] clamp
        if (newW <= 0 || newH <= 0 || src.width <= 0 || src.height <= 0 ||
            src.data.size() < static_cast<size_t>(src.width) * static_cast<size_t>(src.height))
            return out;
        out.width = newW; out.height = newH;
        out.data.resize((size_t)newW * newH);

        const float maxSy = static_cast<float>(src.height - 1);
        const float maxSx = static_cast<float>(src.width - 1);

        for (int y = 0; y < newH; ++y) {
            float sy = std::clamp((y + 0.5f) * src.height / newH - 0.5f, 0.0f, maxSy);
            int y0 = (int)sy;
            int y1 = std::min(y0 + 1, src.height - 1);
            float fy = sy - y0;

            for (int x = 0; x < newW; ++x) {
                float sx = std::clamp((x + 0.5f) * src.width / newW - 0.5f, 0.0f, maxSx);
                int x0 = (int)sx;
                int x1 = std::min(x0 + 1, src.width - 1);
                float fx = sx - x0;

                float v00 = src.data[(size_t)y0 * src.width + x0];
                float v01 = src.data[(size_t)y0 * src.width + x1];
                float v10 = src.data[(size_t)y1 * src.width + x0];
                float v11 = src.data[(size_t)y1 * src.width + x1];

                float v = (v00 * (1 - fx) + v01 * fx) * (1 - fy)
                    + (v10 * (1 - fx) + v11 * fx) * fy;
                out.data[(size_t)y * newW + x] =
                    static_cast<unsigned char>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
            }
        }
        return out;
    }

    // 按目标高度等比缩放
    Image resizeToHeight(const Image& src, int targetH)
    {
        if (targetH <= 0 || src.height <= 0 || src.width <= 0) return Image();
        int newW = (int)((double)src.width * targetH / src.height + 0.5);
        if (newW < 1) newW = 1;
        return resizeBilinear(src, newW, targetH);
    }

}  // namespace tt