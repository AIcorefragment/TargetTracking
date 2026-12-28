#include "Image.h"
#include <cstring>
#include <algorithm>

namespace tt {

    // 把 cv::Mat 的 data 拷贝成一块带 step 的连续 BGR 缓冲
    ColorImage toColorImage(const unsigned char* bgr, int w, int h, int step)
    {
        ColorImage out;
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
        Rect o;
        o.x = (int)(r.x * s + 0.5);
        o.y = (int)(r.y * s + 0.5);
        o.w = (int)(r.w * s + 0.5);
        o.h = (int)(r.h * s + 0.5);
        return o;
    }

} 