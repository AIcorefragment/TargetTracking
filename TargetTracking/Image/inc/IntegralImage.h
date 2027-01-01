#pragma once

#include "Types.h"
#include <cstdint>
#include <vector>

// [Lead fix] 归位至 Image 模块，统一到 tt:: 命名空间并保留一次和与平方和查询
namespace tt {

    class IntegralImage {
    public:
        void build(const tt::Image& img);

        bool empty() const { return width_ <= 0 || height_ <= 0 || sum_.empty(); }
        int width() const { return width_; }
        int height() const { return height_; }

        // 0-based 原图坐标：[x, x+w) x [y, y+h)
        int64_t rectSum(int x, int y, int w, int h) const;
        int64_t rectSqSum(int x, int y, int w, int h) const;

    private:
        // 1-based 补零表内部坐标：[0, width_] x [0, height_]
        size_t index(int x, int y) const {
            return static_cast<size_t>(y) * static_cast<size_t>(stride_) + static_cast<size_t>(x);
        }
        int64_t sumAt(int x, int y) const { return sum_[index(x, y)]; }
        int64_t sqSumAt(int x, int y) const { return sqSum_[index(x, y)]; }

        int width_ = 0;
        int height_ = 0;
        int stride_ = 0;
        std::vector<int64_t> sum_;
        std::vector<int64_t> sqSum_;
    };

} // namespace tt
