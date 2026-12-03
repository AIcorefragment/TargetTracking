// ============================================================
//  src/common/types.h  ——  全组共用的基础类型
//
//  谁都可以用，谁都不许私自改。
//  要加字段，先在群里说一声。
// ============================================================
#pragma once
#include <vector>
#include <cstddef>

namespace core {

// ------------------------------------------------------------
//  灰度图：一个字节数组 + 宽高
//  访问第 y 行第 x 列：p[y * w + x]
// ------------------------------------------------------------
struct Gray {
    int w = 0, h = 0;
    std::vector<unsigned char> p;

    Gray() {}
    Gray(int W, int H) : w(W), h(H), p((size_t)W * H, 0) {}

    bool empty() const { return w <= 0 || h <= 0; }

    unsigned char& at(int x, int y)       { return p[(size_t)y * w + x]; }
    unsigned char  at(int x, int y) const { return p[(size_t)y * w + x]; }
};

// ------------------------------------------------------------
//  一次匹配的结果
// ------------------------------------------------------------
struct Match {
    double score = -2.0;   // NCC 分数，-1~1
    double sharp = 0.0;    // 峰值锐度，越大越可信
    int x = 0, y = 0;      // 左上角（原图坐标）
    int w = 0, h = 0;      // 尺寸
};

} // namespace core
