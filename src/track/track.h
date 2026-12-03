// ============================================================
//  src/track/track.h  ——  跟踪决策模块
//  【负责人：王荷颖】
//  范围：滤波预测（平滑 / Kalman）、双阈值判定、可选门限
//        （欧式 / Mahalanobis）、三态判决
//
//  规则：这个目录只有王荷颖改。
// ============================================================
#pragma once
#include "types.h"

namespace core {

// 逐轴独立的位置/速度滤波，x、y 各用一个
struct AlphaBeta {
    double p = 0, v = 0;
    double alpha = 0.65;
    double beta  = 0.25;
    double pred  = 0;

    void   reset(double pos) { p = pos; v = 0; pred = pos; }
    double predict();
    double update(double meas);
    void   coast();
};

// 双阈值判定 + 三态判决
struct Judge {
    double high    = 0.55;
    double low     = 0.55;
    int    lostMax = 15;

    enum State { LOST = 0, COAST = 1, TRACK = 2 };

    // score = 本帧匹配分数；lostCount = 连续丢失帧数（调用方维护）
    State decide(double score, int lostCount) const;
};

} // namespace core
