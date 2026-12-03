// ============================================================
//  tests/test_tracker.cpp  ——  验证 api::Tracker 真的能跟踪
//
//  不依赖 OpenCV。编译：
//    cl /O2 /EHsc /std:c++17 /utf-8 code\core.cpp code\tracker.cpp tests\test_tracker.cpp /Fe:build\test_tracker.exe
// ============================================================
#include "tracker_api.h"
#include <cstdio>
#include <cmath>
#include <algorithm>

using namespace core;

static unsigned int g_seed = 777;
static unsigned int rndU() { g_seed = g_seed * 1103515245u + 12345u; return (g_seed >> 16) & 0x7fff; }
static double rndRange(double lo, double hi) { return lo + (hi - lo) * ((rndU() % 10000) / 10000.0); }

// 造一帧：背景渐变+噪声，目标是有条纹和亮块的人形
static void makeFrame(Gray& img, int tx, int ty, int tw, int th)
{
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) {
            double base = 85.0 + 35.0 * x / img.w + 25.0 * y / img.h;
            int v = (int)(base + rndRange(-10, 10));
            img.at(x, y) = (unsigned char)std::max(0, std::min(255, v));
        }
    for (int y = 0; y < th && ty + y < img.h; ++y)
        for (int x = 0; x < tw && tx + x < img.w; ++x) {
            int v = ((x / 6 + y / 6) % 2) ? 205 : 45;
            if (x > tw / 3 && x < tw * 2 / 3 && y < th / 4) v = 240;
            if (y > th * 2 / 3 && x < tw / 4) v = 30;
            img.at(tx + x, ty + y) = (unsigned char)v;
        }
}

int main()
{
    const int W = 640, H = 360;
    const int TW = 60, TH = 120;
    const int X0 = 200, Y0 = 110;

    api::Tracker tracker;
    api::Params p;
    p.thresh = 0.50;
    tracker.setParams(p);

    // ---- 造第一帧，并从里面裁出"目标" ----
    Gray f0(W, H);
    makeFrame(f0, X0, Y0, TW, TH);
    Gray target = crop(f0, X0, Y0, TW, TH);

    // ---- 模拟"外部给的参考图"：放大 1.4 倍，尺寸和视频里的目标不一致 ----
    Gray ref = resizeBilinear(target, (int)(TW * 1.4), (int)(TH * 1.4));
    printf("参考图 %dx%d，视频中目标 %dx%d，理论缩放 %.3f\n",
           ref.w, ref.h, TW, TH, (double)TW / ref.w);

    // ---- 首帧定位 ----
    api::Result r0;
    if (!tracker.init(ref, f0, r0)) {
        printf("[FAIL] init 返回 false\n");
        return 1;
    }
    bool okPos = (std::abs(r0.x - X0) <= 4 && std::abs(r0.y - Y0) <= 4);
    printf("init: 框(%d,%d,%d,%d) score=%.3f scale=%.3f  %s\n",
           r0.x, r0.y, r0.w, r0.h, r0.score, r0.scale, okPos ? "[PASS]" : "[FAIL]");

    // ---- 连续跟踪 40 帧，目标每帧移动 (+3, +1) ----
    int failCount = 0;
    double maxErr = 0.0, sumErr = 0.0;
    double msSum = 0.0;

    for (int i = 1; i <= 40; ++i) {
        int tx = X0 + 3 * i;
        int ty = Y0 + 1 * i;
        Gray f(W, H);
        makeFrame(f, tx, ty, TW, TH);

        api::Result r = tracker.step(f);
        double ex = std::abs(r.x - tx);
        double ey = std::abs(r.y - ty);
        double e = std::max(ex, ey);
        maxErr = std::max(maxErr, e);
        sumErr += e;
        msSum += r.msSearch;
        if (!r.ok) ++failCount;
        if (i <= 5 || i % 10 == 0)
            printf("  帧%2d 框(%3d,%3d) 真值(%3d,%3d) 误差%.1f score=%.3f ok=%d %.2fms\n",
                   i, r.x, r.y, tx, ty, e, r.score, (int)r.ok, r.msSearch);
    }

    printf("\n跟踪 40 帧：失败 %d 帧，平均误差 %.2f 像素，最大误差 %.1f 像素，平均耗时 %.2f ms\n",
           failCount, sumErr / 40.0, maxErr, msSum / 40.0);

    bool pass = okPos && (failCount == 0) && (maxErr <= 6.0);
    printf("总计: %s\n", pass ? "[PASS] Tracker 可用" : "[FAIL] 需要检查");
    return pass ? 0 : 1;
}
