#include "ImageOps.h"
#include<algorithm>

namespace tt::detect {

/* 防止搜索越界 */
tt::Rect clampRect(const tt::Rect& r, int imgW, int imgH) {
    if (imgW <= 0 || imgH <= 0 || r.w <= 0 || r.h <= 0)return { 0,0,0,0 };
    int x2 = r.x + r.w, y2 = r.y + r.h, 
        nx1 = std::max(0, r.x), ny1 = std::max(0, r.y), 
        nx2 = std::min(imgW, x2), ny2 = std::min(imgH, y2);

    if (nx2 <= nx1 || ny2 <= ny1)return{ 0,0,0,0 };
    return{ nx1,ny1,nx2 - nx1,ny2 - ny1 };
}

} // namespace tt::detect
