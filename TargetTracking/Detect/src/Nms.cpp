#include "Nms.h"
#include <algorithm>

namespace tt::detect {
/* 计算候选框重叠度 */
double computeIoU(const tt::Rect& a, const tt::Rect& b) {
    if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0)return 0.0;
    int ix1 = std::max(a.x, b.x), iy1 = std::max(a.y, b.y),
        ix2 = std::min(a.w + a.x, b.w + b.x), iy2 = std::min(a.h + a.y, b.h + b.y),
        iw = ix2 - ix1, ih = iy2 - iy1;
    if (iw <= 0 || ih <= 0)return 0.0;
    int64_t us = a.h * a.w + b.h * b.w - iw * ih;
    if (us <= 0)return 0.0;
    return (double)iw * ih / us;
}

/* 筛选候选框  */
std::vector<tt::BBox> nms(std::vector<tt::BBox> candidates, double iouThreshold) {
    std::sort(candidates.begin(), candidates.end(), [](const tt::BBox& a, const tt::BBox& b) {return a.score > b.score;});
    std::vector<bool>suppressed(candidates.size(), false);
    std::vector<tt::BBox> kept;
    for (size_t i = 0;i < candidates.size();i++) {
        if (suppressed[i])continue;
        kept.push_back(candidates[i]);
        for (size_t j = i + 1;j < candidates.size();j++) {
            if (suppressed[j])continue;
            if (computeIoU(candidates[i].rect, candidates[j].rect) > iouThreshold)suppressed[j] = true;
        }
    }
    return kept;
}

} // namespace tt::detect
