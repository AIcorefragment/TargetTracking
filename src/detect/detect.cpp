// ============================================================
//  src/detect/detect.cpp  ——  目标识别模块实现
//  【负责人：程嘉禾】
//
//  待实现。函数签名见 detect.h，逐个填 TODO。
//  未实现时返回 score = -2（无效），保证上层不会拿到假的高分。
// ============================================================
#include "detect.h"

namespace core {

void Templ::set(const Gray& patch)
{
    (void)patch;
    // TODO(程嘉禾): 存模板 + 预计算统计量
    g = Gray();
    n = 0;
    sum = 0.0;
    var = 0.0;
}

void TemplSet::build(const Gray& patch)
{
    (void)patch;
    // TODO(程嘉禾): 建原图 / 1/2 / 1/4 三级模板
    lv[0].set(Gray());
    lv[1].set(Gray());
    lv[2].set(Gray());
}

Match searchRegion(const Gray& img, const Templ& tpl,
                   int x0, int y0, int x1, int y1)
{
    (void)img; (void)tpl;
    (void)x0; (void)y0; (void)x1; (void)y1;
    // TODO(程嘉禾): 在指定范围内找最像的位置
    return Match();
}

std::vector<Match> nms(std::vector<Match> in, double ovThr)
{
    (void)ovThr;
    // TODO(程嘉禾): 去掉互相重叠的框
    return in;
}

Match searchByColor(const Gray& img, const Gray& tplColor,
                    int x0, int y0, int x1, int y1)
{
    (void)img; (void)tplColor;
    (void)x0; (void)y0; (void)x1; (void)y1;
    // TODO(程嘉禾): 按颜色相似度找位置
    return Match();
}

} // namespace core
