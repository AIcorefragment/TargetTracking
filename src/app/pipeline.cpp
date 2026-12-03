// ============================================================
//  src/app/pipeline.cpp  ——  主流程实现
//  【负责人：马誉铭】
//
//  待实现。这里负责把 image / detect / track 三个模块串起来：
//    · 三级由粗到精搜索（调 detect 的 searchRegion）
//    · 全图重捕
//    · 首帧两级尺度定位
//    · 每帧的状态推进（调 track 的 AlphaBeta / Judge）
//    · 模板微调（调 image 的 crop）
//
//  未实现时：搜索一律返回无效，Tracker::init 直接返回 false。
// ============================================================
#include "tracker_api.h"
#include "pipeline.h"

namespace core {

// 三级由粗到精搜索：预测位置附近先粗后细
Match trackSearch(const Pyramid& pyr, const TemplSet& ts,
                  int predX, int predY, double roiK)
{
    (void)pyr; (void)ts;
    (void)predX; (void)predY; (void)roiK;
    // TODO(马誉铭)
    return Match();
}

// 全图搜索（跟丢后重捕用，比较慢）
Match fullSearch(const Pyramid& pyr, const TemplSet& ts)
{
    (void)pyr; (void)ts;
    // TODO(马誉铭)
    return Match();
}

} // namespace core

namespace api {

// 模板的指数滑动更新
void Tracker::blendGray(core::Gray& dst, const core::Gray& src, double a)
{
    (void)dst; (void)src; (void)a;
    // TODO(马誉铭)
}

void Tracker::reset()
{
    // TODO(马誉铭): 清空所有状态
    inited_   = false;
    tracking_ = false;
    coasting_ = false;
    reqFull_  = false;
    lost_     = 0;
    updCount_ = 0;
    frameIdx_ = 0;
    score_    = 0.0;
    sharp_    = 0.0;
}

// 首帧定位：参考图尺寸和视频里的目标通常不一致，要搜尺度
bool Tracker::init(const core::Gray& ref, const core::Gray& first, Result& out)
{
    (void)ref;
    (void)first;
    out = Result();
    // TODO(马誉铭): 定位 + 裁工作模板 + 初始化滤波器
    return false;
}

// 处理一帧
Result Tracker::step(const core::Gray& frame)
{
    (void)frame;
    // TODO(马誉铭): 预测 -> 搜索 -> 判决 -> 状态推进 -> 模板更新
    return Result();
}

} // namespace api
