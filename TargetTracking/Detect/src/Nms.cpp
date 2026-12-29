#include "Nms.h"
#include <algorithm>

namespace tt::detect {
/* 计算候选框重叠度 */
double computeIoU(const tt::Rect& a, const tt::Rect& b) {
    if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0)return 0.0;
    int64_t ix1 = std::max<int64_t>(a.x, b.x);
    int64_t iy1 = std::max<int64_t>(a.y, b.y);
    int64_t ix2 = std::min<int64_t>(static_cast<int64_t>(a.x) + a.w, static_cast<int64_t>(b.x) + b.w);
    int64_t iy2 = std::min<int64_t>(static_cast<int64_t>(a.y) + a.h, static_cast<int64_t>(b.y) + b.h);
    int64_t iw = ix2 - ix1;
    int64_t ih = iy2 - iy1;
    if (iw <= 0 || ih <= 0)return 0.0;
    int64_t inter = iw * ih;
    int64_t us = static_cast<int64_t>(a.w) * a.h + static_cast<int64_t>(b.w) * b.h - inter;
    if (us <= 0)return 0.0;
    return static_cast<double>(inter) / static_cast<double>(us);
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
