#include "Image.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <fstream>

namespace tt {
        //校验
    // [Lead fix] 兼容 >= w*h 缓冲长度，统一替代原 Detect/ImageOps::cropImage
    static bool validGray(const Image& im)
    {
        return im.width > 0 && im.height > 0 &&
            im.data.size() >= (size_t)im.width * im.height;
    }

    static bool validColor(const ColorImage& im)
    {
        return im.width > 0 && im.height > 0 &&
            im.data.size() == (size_t)im.width * im.height * 3;
    }

        //第一批
    // 把 cv::Mat 的 data 拷贝成一块带 step 的连续 BGR 缓冲
    ColorImage toColorImage(const unsigned char* bgr, int w, int h, int step)
    {
        ColorImage out;
        // [Lead fix] 入参空指针、非正尺寸及 step 合法性校验
        if (!bgr || w <= 0 || h <= 0 || step <= 0 || step < w * 3) return out;
        out.width = w; out.height = h;
        out.data.resize((size_t)w * h * 3);
        for (int y = 0; y < h; ++y)
            memcpy(&out.data[(size_t)y * w * 3], bgr + (size_t)y * step, (size_t)w * 3);
        return out;
    }

    // 加权灰度：0.299R + 0.587G + 0.114B（乘 1000 取整）
    Image toGray(const ColorImage& src)
    {
        if (!validColor(src)) return Image();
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
        if (!validColor(src)) return Chroma();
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
        if (c.width <= 0 || c.height <= 0 ||
            c.r.size() != (size_t)c.width * c.height ||
            c.g.size() != c.r.size()) return Hist();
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
        if (!validGray(src)) return Image();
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
        if (!validColor(src)) return ColorImage();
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

        //第二批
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
        if (!validGray(src)) return Image();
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
        if (!validGray(src)) return Image();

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
        if (!validGray(src) || newW <= 0 || newH <= 0) return out;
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
        if (!validGray(src)) return Image();
        if (targetH <= 0) return Image();
        int newW = (int)((double)src.width * targetH / src.height + 0.5);
        if (newW < 1) newW = 1;
        return resizeBilinear(src, newW, targetH);
    }

       //第三批
// scaleRect 的逆运算
    Rect unscaleRect(const Rect& r, double s)
    {
        Rect o;
        if (s == 0.0) return o;
        o.x = (int)(r.x / s + 0.5);
        o.y = (int)(r.y / s + 0.5);
        o.w = (int)(r.w / s + 0.5);
        o.h = (int)(r.h / s + 0.5);
        return o;
    }

    // 读 24/32 位 BMP：注意每行 4 字节对齐、自底向上、逐字节拼
    bool loadBMP(const char* path, ColorImage& out)
    {
        if (!path) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;

        unsigned char fh[14], ih[40];
        f.read((char*)fh, 14);
        f.read((char*)ih, 40);
        if (!f) return false;
        if (fh[0] != 'B' || fh[1] != 'M') return false;

        auto rd32 = [](const unsigned char* p) -> unsigned int {
            return (unsigned int)p[0] | ((unsigned int)p[1] << 8)
                | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
            };

        int dataOff = (int)rd32(fh + 10);
        int w = (int)rd32(ih + 4);
        int h = (int)rd32(ih + 8);
        int bpp = (int)ih[14] | ((int)ih[15] << 8);
        int compression = (int)rd32(ih + 16);

        if (w <= 0 || h == 0) return false;
        if (bpp != 24 && bpp != 32) return false;
        if (compression != 0) return false;

        bool topDown = (h < 0);
        if (h < 0) h = -h;

        int bytesPerPixel = bpp / 8;
        int rowSize = ((w * bytesPerPixel) + 3) & ~3;

        out.width = w; out.height = h;
        out.data.resize((size_t)w * h * 3);

        f.seekg(dataOff, std::ios::beg);
        if (!f) return false;

        std::vector<unsigned char> row(rowSize);
        for (int y = 0; y < h; ++y) {
            f.read((char*)row.data(), rowSize);
            if (!f) return false;
            int ty = topDown ? y : (h - 1 - y);
            unsigned char* dst = &out.data[(size_t)ty * w * 3];
            for (int x = 0; x < w; ++x) {
                dst[x * 3] = row[x * bytesPerPixel];
                dst[x * 3 + 1] = row[x * bytesPerPixel + 1];
                dst[x * 3 + 2] = row[x * bytesPerPixel + 2];
            }
        }
        return true;
    }

    // 存 24 位 BMP（灰度图写成三个通道相同的值）
    bool saveBMP(const char* path, const Image& src)
    {
        if (!path || !validGray(src)) return false;

        int rowSize = ((src.width * 3) + 3) & ~3;
        int dataSize = rowSize * src.height;
        int fileSize = 54 + dataSize;

        std::ofstream f(path, std::ios::binary);
        if (!f) return false;

        auto wr16 = [&f](unsigned int v) {
            unsigned char b[2] = { (unsigned char)(v & 255), (unsigned char)((v >> 8) & 255) };
            f.write((const char*)b, 2);
            };
        auto wr32 = [&f](unsigned int v) {
            unsigned char b[4] = { (unsigned char)(v & 255), (unsigned char)((v >> 8) & 255),
                                   (unsigned char)((v >> 16) & 255), (unsigned char)((v >> 24) & 255) };
            f.write((const char*)b, 4);
            };

        f.write("BM", 2);
        wr32((unsigned int)fileSize);
        wr16(0); wr16(0);
        wr32(54);

        wr32(40);
        wr32((unsigned int)src.width);
        wr32((unsigned int)src.height);   // 正数 = 自底向上
        wr16(1);
        wr16(24);
        wr32(0);
        wr32((unsigned int)dataSize);
        wr32(0); wr32(0); wr32(0); wr32(0);

        for (int y = src.height - 1; y >= 0; --y) {
            for (int x = 0; x < src.width; ++x) {
                unsigned char v = src.data[(size_t)y * src.width + x];
                f.write((const char*)&v, 1);
                f.write((const char*)&v, 1);
                f.write((const char*)&v, 1);
            }
            char z = 0;
            for (int i = 0; i < rowSize - src.width * 3; ++i) f.write(&z, 1);
        }
        return true;
    }

    // 可选

    Image gammaLUT(const Image& src, double gamma)
    {
        Image out;
        if (!validGray(src)) return out;
        if (gamma <= 0.0) gamma = 1.0;

        unsigned char lut[256];
        for (int i = 0; i < 256; ++i)
            lut[i] = (unsigned char)(255.0 * std::pow(i / 255.0, 1.0 / gamma) + 0.5);

        out.width = src.width; out.height = src.height;
        out.data.resize(src.data.size());
        for (size_t i = 0; i < src.data.size(); ++i)
            out.data[i] = lut[src.data[i]];
        return out;
    }

    // [Lead fix] 以下通用几何与图像基础算子统一归位至 Image 模块（择优替代原重复实现）

    Rect clampRect(const Rect& r, int imgW, int imgH)
    {
        if (imgW <= 0 || imgH <= 0 || r.w <= 0 || r.h <= 0) return { 0, 0, 0, 0 };
        const int64_t x2 = static_cast<int64_t>(r.x) + r.w;
        const int64_t y2 = static_cast<int64_t>(r.y) + r.h;
        const int64_t nx1 = std::max<int64_t>(0, r.x);
        const int64_t ny1 = std::max<int64_t>(0, r.y);
        const int64_t nx2 = std::min<int64_t>(imgW, x2);
        const int64_t ny2 = std::min<int64_t>(imgH, y2);
        if (nx2 <= nx1 || ny2 <= ny1) return { 0, 0, 0, 0 };
        return { static_cast<int>(nx1), static_cast<int>(ny1),
                 static_cast<int>(nx2 - nx1), static_cast<int>(ny2 - ny1) };
    }

    // [Lead fix] 快速盒式均值降采样（供 main.cpp 与 bench_video.cpp 统一复用）
    Image downsampleBox(const Image& src, int factor)
    {
        if (factor <= 1) return src;
        if (!validGray(src)) return Image();
        Image dst;
        dst.width = src.width / factor;
        dst.height = src.height / factor;
        if (dst.width <= 0 || dst.height <= 0) return Image();
        dst.data.resize(static_cast<size_t>(dst.width) * static_cast<size_t>(dst.height));
        const int area = factor * factor;
        for (int y = 0; y < dst.height; ++y) {
            for (int x = 0; x < dst.width; ++x) {
                int sum = 0;
                for (int j = 0; j < factor; ++j) {
                    for (int i = 0; i < factor; ++i) {
                        sum += src.at(x * factor + i, y * factor + j);
                    }
                }
                dst.data[static_cast<size_t>(y) * static_cast<size_t>(dst.width) + static_cast<size_t>(x)] =
                    static_cast<unsigned char>(sum / area);
            }
        }
        return dst;
    }

    // [Lead fix] 按视频宽度自适应计算降采样倍率（1280->2, 1920->3, 2560->4），并保护小目标模板短边 >= 16
    int computeAdaptiveDs(int frameW, int templW, int templH)
    {
        const int safeW = (frameW > 0) ? frameW : 1280;
        int ds = std::clamp(static_cast<int>(std::lround(safeW / 640.0)), 1, 6);
        if (std::min(templW, templH) >= 16) {
            while (ds > 1 && std::min(templW / ds, templH / ds) < 16) {
                --ds;
            }
        }
        return ds;
    }

    // [Lead fix] 纯整数 2x2 盒式下采样（零灰度漂移，供金字塔与单测复用）
    Image downsample2x(const Image& src)
    {
        if (!validGray(src)) return {};
        Image downSrc;
        downSrc.width = src.width / 2;
        downSrc.height = src.height / 2;
        if (downSrc.width <= 0 || downSrc.height <= 0) return {};

        downSrc.data.resize(static_cast<size_t>(downSrc.width) * static_cast<size_t>(downSrc.height));
        for (int y = 0; y < downSrc.height; ++y) {
            for (int x = 0; x < downSrc.width; ++x) {
                const int sum = src.at(2 * x, 2 * y)
                    + src.at(2 * x + 1, 2 * y)
                    + src.at(2 * x, 2 * y + 1)
                    + src.at(2 * x + 1, 2 * y + 1);
                downSrc.data[static_cast<size_t>(y) * static_cast<size_t>(downSrc.width) + static_cast<size_t>(x)] =
                    static_cast<unsigned char>((sum + 2) / 4);
            }
        }
        return downSrc;
    }

    // [Lead fix] 动态层数图像金字塔（替代原固定 3 层高斯金字塔，支持最大层数与最小边长约束）
    std::vector<Image> buildPyramid(const Image& src, int maxLevels, int minDim)
    {
        if (maxLevels <= 0 || !validGray(src)) return {};
        std::vector<Image> pyr;
        pyr.push_back(src);
        while (static_cast<int>(pyr.size()) < maxLevels) {
            const Image& prev = pyr.back();
            if (prev.width / 2 <= 0 || prev.height / 2 <= 0) break;
            if (prev.width / 2 < minDim || prev.height / 2 < minDim) break;
            pyr.push_back(downsample2x(prev));
        }
        return pyr;
    }

    // [Lead fix] 3x3 高斯平滑后的 Sobel 梯度幅值图（边界填 0）
    Image computeGradMag(const Image& src)
    {
        if (!validGray(src)) return {};
        const int w = src.width;
        const int h = src.height;
        Image out;
        out.width = w;
        out.height = h;
        out.data.assign(static_cast<size_t>(w) * static_cast<size_t>(h), 0);
        if (w < 3 || h < 3) return out;

        std::vector<unsigned char> smooth(src.data.begin(),
            src.data.begin() + static_cast<size_t>(w) * static_cast<size_t>(h));
        for (int y = 1; y < h - 1; ++y) {
            const unsigned char* r0 = &src.data[static_cast<size_t>(y - 1) * static_cast<size_t>(w)];
            const unsigned char* r1 = &src.data[static_cast<size_t>(y) * static_cast<size_t>(w)];
            const unsigned char* r2 = &src.data[static_cast<size_t>(y + 1) * static_cast<size_t>(w)];
            unsigned char* dst = &smooth[static_cast<size_t>(y) * static_cast<size_t>(w)];
            for (int x = 1; x < w - 1; ++x) {
                const int s = r0[x - 1] + 2 * r0[x] + r0[x + 1]
                            + 2 * r1[x - 1] + 4 * r1[x] + 2 * r1[x + 1]
                            + r2[x - 1] + 2 * r2[x] + r2[x + 1];
                dst[x] = static_cast<unsigned char>((s + 8) >> 4);
            }
        }
        for (int y = 1; y < h - 1; ++y) {
            const unsigned char* r0 = &smooth[static_cast<size_t>(y - 1) * static_cast<size_t>(w)];
            const unsigned char* r1 = &smooth[static_cast<size_t>(y) * static_cast<size_t>(w)];
            const unsigned char* r2 = &smooth[static_cast<size_t>(y + 1) * static_cast<size_t>(w)];
            unsigned char* dst = &out.data[static_cast<size_t>(y) * static_cast<size_t>(w)];
            for (int x = 1; x < w - 1; ++x) {
                const int gx = -r0[x - 1] + r0[x + 1] - 2 * r1[x - 1] + 2 * r1[x + 1] - r2[x - 1] + r2[x + 1];
                const int gy = -r0[x - 1] - 2 * r0[x] - r0[x + 1] + r2[x - 1] + 2 * r2[x] + r2[x + 1];
                dst[x] = static_cast<unsigned char>(std::min(255, (std::abs(gx) + std::abs(gy)) / 4));
            }
        }
        return out;
    }

    // [Lead fix] 暗光自适应 Gamma 提亮（64 点稀疏亮度均值 < darkMeanThresh 时才触发 gammaLUT，正常光照零开销零改动）
    Image enhanceLowLight(const Image& src, unsigned char darkMeanThresh, double gamma)
    {
        if (!validGray(src)) return src;
        int sum = 0;
        for (int j = 0; j < 8; ++j) {
            const int y = std::clamp((j * src.height) / 8 + src.height / 16, 0, src.height - 1);
            for (int i = 0; i < 8; ++i) {
                const int x = std::clamp((i * src.width) / 8 + src.width / 16, 0, src.width - 1);
                sum += static_cast<int>(src.at(x, y));
            }
        }
        if ((sum / 64) >= static_cast<int>(darkMeanThresh)) {
            return src;
        }
        return gammaLUT(src, gamma);
    }
}  // namespace tt