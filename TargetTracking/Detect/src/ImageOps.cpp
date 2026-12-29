#include "ImageOps.h"
#include <algorithm>
#include<string.h>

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

} // namespace tt::detect
