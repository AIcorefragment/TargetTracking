#include "IntegralImage.h"
// [Lead fix] 归位至 Image 模块，统一到 tt:: 命名空间

namespace tt {
/* 积分图 */
void IntegralImage::build(const tt::Image& img) {
    if (img.width <= 0 || img.height <= 0 ||
        img.data.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height)) {
        width_ = 0;
        height_ = 0;
        stride_ = 0;
        sum_.clear();
        sqSum_.clear();
        return;
    }
    width_ = img.width;
    height_ = img.height;
    stride_ = width_ + 1;
    
    sum_.assign((size_t)(width_ + 1) * (height_ + 1), 0);
    sqSum_.assign((size_t)(width_ + 1) * (height_ + 1), 0);
    for (int y = 1;y <= height_;y++) {
        for (int x = 1;x <= width_;x++) {
            int64_t v = img.at(x - 1, y - 1);
            sum_[index(x, y)] = v + sumAt(x - 1, y) + sumAt(x, y - 1) - sumAt(x - 1, y - 1);
            sqSum_[index(x, y)] = v * v + sqSumAt(x - 1, y) + sqSumAt(x, y - 1) - sqSumAt(x - 1, y - 1);
        }
    }
}

int64_t IntegralImage::rectSum(int x, int y, int w, int h) const {
    if (empty() || w <= 0 || h <= 0 || x < 0 || y < 0 || x + w > width_ || y + h > height_) {
        return 0;
    }
    return sumAt(x + w, y + h) - sumAt(x, y + h) - sumAt(x + w, y) + sumAt(x, y);
}
 

int64_t IntegralImage::rectSqSum(int x, int y, int w, int h) const {
    if (empty() || w <= 0 || h <= 0 || x < 0 || y < 0 || x + w > width_ || y + h > height_) {
        return 0;
    }
    return sqSumAt(x + w, y + h) - sqSumAt(x, y + h) - sqSumAt(x + w, y) + sqSumAt(x, y);
}

} // namespace tt
