// ============================================================
//  src/app/tracker_api.h  ——  界面层 ⇄ 算法层 的唯一接口（全组合同）
//
//  【负责人：马誉铭】主流程
//  界面（马誉铭）只依赖这个文件；主流程负责把三个算法模块串起来。
//  这个文件不 include 任何 OpenCV 头文件。
//
//  修改规则：提前一天在群里说，改完双方各自编译确认。
// ============================================================
#pragma once
#include "core.h"

namespace api {

// ------------------------------------------------------------
//  界面能调的参数
// ------------------------------------------------------------
struct Params {
    double thresh      = 0.55;
    double roiK        = 2.0;
    int    lostMax     = 15;
    bool   useFilter   = true;
    int    updateEvery = 5;
    double sharpThresh = 0.0;
};

// ------------------------------------------------------------
//  算法返回给界面的信息
// ------------------------------------------------------------
struct Result {
    bool   ok       = false;
    bool   coasting = false;
    int    x = 0, y = 0, w = 0, h = 0;
    double scale    = 1.0;
    double score    = 0.0;
    double sharp    = 0.0;
    int    lostCount = 0;
    double msSearch  = 0.0;
};

// ------------------------------------------------------------
//  Tracker：界面只需要这四个方法
// ------------------------------------------------------------
class Tracker {
public:
    bool   init(const core::Gray& ref, const core::Gray& first, Result& out);
    Result step(const core::Gray& frame);
    void   setParams(const Params& p) { p_ = p; }
    void   reset();

    const Params& params() const { return p_; }
    bool inited() const { return inited_; }

private:
    Params          p_;
    bool            inited_   = false;
    bool            tracking_ = false;
    bool            coasting_ = false;
    bool            reqFull_  = false;
    int             lost_     = 0;
    int             updCount_ = 0;
    int             frameIdx_ = 0;
    double          score_    = 0.0;
    double          sharp_    = 0.0;

    core::Gray      tplImg_;
    core::TemplSet  tpl_;
    core::Match     box_;
    core::AlphaBeta fx_, fy_;

    static void blendGray(core::Gray& dst, const core::Gray& src, double a);
};

} // namespace api
