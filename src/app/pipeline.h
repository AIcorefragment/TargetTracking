// ============================================================
//  src/app/pipeline.h  ——  主流程对外暴露的搜索入口
//
//  【负责人：马誉铭】
//  这两个函数把「金字塔 + 多级搜索」串起来，内部调用 detect 模块的 searchRegion。
// ============================================================
#pragma once
#include "detect.h"
#include "image.h"

namespace core {

// 三级由粗到精搜索（单帧约 3 ms）
// predX,predY = 预测的目标左上角；roiK = 搜索范围倍数（2.0 = 2 倍目标尺寸）
Match trackSearch(const Pyramid& pyr, const TemplSet& ts,
                  int predX, int predY, double roiK);

// 全图搜索（1/4 分辨率，约 30 ms，只在跟丢时用）
Match fullSearch(const Pyramid& pyr, const TemplSet& ts);

} // namespace core
