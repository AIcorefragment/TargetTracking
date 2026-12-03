// ============================================================
//  src/detect/detect.h  ——  目标识别模块
//  【负责人：程嘉禾】
//  范围：主方案 NCC 归一化互相关；补充方案 颜色直方图区域搜索 / HOG+SVM；
//        NMS 非极大抑制
//
//  规则：这个目录只有程嘉禾改。
// ============================================================
#pragma once
#include "types.h"
#include "image.h"

namespace core {

struct Templ {
    Gray g;
    int n = 0;
    double sum = 0;
    double var = 0;

    void set(const Gray& patch);
};

struct TemplSet {
    Templ lv[3];
    void build(const Gray& patch);
};

Match searchRegion(const Gray& img, const Templ& tpl,
                   int x0, int y0, int x1, int y1);

std::vector<Match> nms(std::vector<Match> in, double ovThr = 0.4);

Match searchByColor(const Gray& img, const Gray& tplColor,
                    int x0, int y0, int x1, int y1);

} // namespace core
