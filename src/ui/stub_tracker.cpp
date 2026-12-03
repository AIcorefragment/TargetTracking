// ============================================================
//  ui/stub_tracker.cpp  ——  假数据版 Tracker（界面还没对接真算法时用）
//
//  作用：不依赖甲，界面第二周就能做完。
//  切换：cmake -B build -DUSE_STUB_TRACKER=ON   （用假的）
//        cmake -B build -DUSE_STUB_TRACKER=OFF  （用真的 code/tracker.cpp）
// ============================================================
#include "tracker_api.h"
#include <cmath>

namespace api {

static double g_t = 0.0;      // 时间参数，让框动起来
static double g_thresh = 0.55;

void Tracker::reset()
{
    g_t = 0.0;
    inited_ = false;
    box_ = core::Match();
}

void Tracker::blendGray(core::Gray&, const core::Gray&, double) {}

bool Tracker::init(const core::Gray&, const core::Gray& first, Result& out)
{
    out = Result();
    if (first.empty()) return false;

    g_t = 0.0;
    inited_ = true;
    box_.x = first.w / 6;
    box_.y = first.h / 4;
    box_.w = 80;
    box_.h = 160;

    out.ok    = true;
    out.x = box_.x; out.y = box_.y; out.w = box_.w; out.h = box_.h;
    out.scale = 1.0;
    out.score = 1.0;
    out.sharp = 4.0;
    return true;
}

Result Tracker::step(const core::Gray& frame)
{
    Result r;
    if (!inited_ || frame.empty()) return r;

    g_t += 0.05;
    g_thresh = p_.thresh;

    // 让框按正弦轨迹在画面里晃，分数跟着上下波动
    double cx = frame.w * (0.30 + 0.25 * std::sin(g_t));
    double cy = frame.h * (0.45 + 0.15 * std::cos(g_t * 1.7));
    box_.x = (int)(cx - box_.w * 0.5);
    box_.y = (int)(cy - box_.h * 0.5);

    double s = 0.86 + 0.10 * std::sin(g_t * 2.3);

    // 故意做两次"短暂丢失"，让界面能演示 COASTING / LOST 状态
    int phase = (int)(g_t * 10) % 100;
    bool lost = (phase > 70 && phase < 76);

    r.ok        = !lost;
    r.coasting  = lost;
    r.x = box_.x; r.y = box_.y; r.w = box_.w; r.h = box_.h;
    r.score     = lost ? 0.31 : s;
    r.sharp     = lost ? 0.8 : 3.8;
    r.lostCount = lost ? (phase - 70) : 0;
    r.msSearch  = 3.2 + 0.8 * std::sin(g_t);
    (void)g_thresh;
    return r;
}

} // namespace api
