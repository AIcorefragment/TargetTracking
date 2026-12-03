// ============================================================
//  src/track/track.cpp  ——  跟踪决策模块实现
//  【负责人：王荷颖】
//
//  待实现。函数签名见 track.h，逐个填 TODO。
//  未实现时不做任何预测修正，判决一律返回"丢失"。
// ============================================================
#include "track.h"

namespace core {

double AlphaBeta::predict()
{
    // TODO(王荷颖): 按速度预测下一步位置
    pred = p;
    return pred;
}

double AlphaBeta::update(double meas)
{
    (void)meas;
    // TODO(王荷颖): 用观测修正位置与速度
    return p;
}

void AlphaBeta::coast()
{
    // TODO(王荷颖): 没有观测时只按速度前进
}

Judge::State Judge::decide(double score, int lostCount) const
{
    (void)score;
    (void)lostCount;
    // TODO(王荷颖): 三态判决
    return LOST;
}

} // namespace core
