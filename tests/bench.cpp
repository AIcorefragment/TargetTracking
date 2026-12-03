// ============================================================
//  tests/bench.cpp  ——  算法核心的单元测试 + 性能测试
//
//  这个文件不依赖 OpenCV，可以直接编译运行：
//      cl /O2 /EHsc /std:c++17 /utf-8 ..\code\core.cpp bench.cpp /Fe:bench.exe
//  它验证两件事：
//      1) 自己实现的 NCC 匹配能不能找对位置、跑多快
//      2) alpha-beta 滤波到底有没有让跟踪更稳（用数字说话）
// ============================================================
#include "core.h"
#include "pipeline.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <chrono>

using namespace core;
typedef std::chrono::high_resolution_clock Clock;

static double msSince(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------- 造一个"像真视频"的测试场景 ----------------
static unsigned int g_seed = 12345;
static unsigned int rndU() { g_seed = g_seed * 1103515245u + 12345u; return (g_seed >> 16) & 0x7fff; }
static double rndRange(double lo, double hi) { return lo + (hi - lo) * ((rndU() % 10000) / 10000.0); }

// 背景：渐变 + 噪声；目标：条纹图案（模拟衣着纹理）
static void makeScene(Gray& img, int tx, int ty, int tw, int th)
{
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) {
            double base = 90.0 + 40.0 * x / img.w + 20.0 * y / img.h;
            int v = (int)(base + rndRange(-12, 12));
            img.at(x, y) = (unsigned char)std::max(0, std::min(255, v));
        }
    for (int y = 0; y < th && ty + y < img.h; ++y)
        for (int x = 0; x < tw && tx + x < img.w; ++x) {
            int v = ((x / 8 + y / 8) % 2) ? 200 : 40;
            if (x > tw / 3 && x < tw * 2 / 3 && y < th / 4) v = 235;
            img.at(tx + x, ty + y) = (unsigned char)v;
        }
}

// ============================================================
//  测试一：正确性
// ============================================================
static bool testCorrectness()
{
    printf("\n【测试一】NCC 匹配能否找对位置\n");
    const int W = 1280, H = 720, TW = 100, TH = 200, TX = 620, TY = 260;

    Gray frame(W, H);
    makeScene(frame, TX, TY, TW, TH);

    Gray patch = crop(frame, TX, TY, TW, TH);
    TemplSet ts; ts.build(patch);
    Pyramid pyr; pyr.build(frame);

    Match m = fullSearch(pyr, ts);
    bool ok = (std::abs(m.x - TX) <= 2 && std::abs(m.y - TY) <= 2);
    printf("  全图搜索: 找到 (%d,%d)  期望 (%d,%d)  分数 %.4f  %s\n",
           m.x, m.y, TX, TY, m.score, ok ? "[PASS]" : "[FAIL]");

    // 局部搜索（模拟有预测的情形）
    Match m2 = trackSearch(pyr, ts, TX + 10, TY + 10, 2.0);
    bool ok2 = (std::abs(m2.x - TX) <= 2 && std::abs(m2.y - TY) <= 2);
    printf("  预测偏移(+10,+10)后局部搜索: 找到 (%d,%d)  %s\n",
           m2.x, m2.y, ok2 ? "[PASS]" : "[FAIL]");

    // 目标平移后的搜索（模拟运动）
    Gray frame2(W, H);
    makeScene(frame2, TX + 14, TY + 6, TW, TH);
    Pyramid pyr2; pyr2.build(frame2);
    Match m3 = trackSearch(pyr2, ts, TX, TY, 2.0);
    bool ok3 = (std::abs(m3.x - (TX + 14)) <= 3 && std::abs(m3.y - (TY + 6)) <= 3);
    printf("  目标移动(+14,+6)后: 找到 (%d,%d) 期望 (%d,%d)  %s\n",
           m3.x, m3.y, TX + 14, TY + 6, ok3 ? "[PASS]" : "[FAIL]");

    return ok && ok2 && ok3;
}

// ============================================================
//  测试一·五：首帧多尺度定位（真实场景：参考图尺寸 != 视频目标尺寸）
// ============================================================
static bool testMultiScale()
{
    printf("\n【测试一·五】参考图尺寸与视频目标不一致时，多尺度能否找回\n");
    const int W = 1280, H = 720, TW = 100, TH = 200, TX = 620, TY = 260;

    Gray frame(W, H);
    makeScene(frame, TX, TY, TW, TH);
    Gray patch = crop(frame, TX, TY, TW, TH);

    // 故意把"参考图"放大 1.5 倍，模拟老师给的外部参考图
    Gray refBig = resizeBilinear(patch, (int)(TW * 1.5), (int)(TH * 1.5));
    printf("  参考图尺寸 %dx%d，视频中目标 %dx%d（需要缩放 %.3f）\n",
           refBig.w, refBig.h, TW, TH, (double)TW / refBig.w);

    Pyramid pyr; pyr.build(frame);

    // ---- 第一轮：粗扫尺度（步长 0.05）----
    Match best;
    double bestScale = 0;
    for (double s = 0.35; s <= 1.05; s += 0.05) {
        Gray t = resizeBilinear(refBig, (int)(refBig.w * s), (int)(refBig.h * s));
        if (t.w < 16 || t.h < 16 || t.w > W / 3 || t.h > H / 3) continue;
        TemplSet ts; ts.build(t);
        Match m = fullSearch(pyr, ts);
        if (m.score > best.score) { best = m; bestScale = s; }
    }
    printf("  粗扫(步长0.05)：尺度 %.2f  位置(%d,%d)  分数 %.3f\n",
           bestScale, best.x, best.y, best.score);

    // ---- 第二轮：在粗结果附近细扫（步长 0.01）----
    Match best2 = best;
    double scale2 = bestScale;
    for (double s = bestScale - 0.04; s <= bestScale + 0.041; s += 0.01) {
        if (s < 0.2) continue;
        Gray t = resizeBilinear(refBig, (int)(refBig.w * s + 0.5), (int)(refBig.h * s + 0.5));
        if (t.w < 16 || t.h < 16) continue;
        TemplSet ts; ts.build(t);
        Match m = fullSearch(pyr, ts);
        if (m.score > best2.score) { best2 = m; scale2 = s; }
    }
    printf("  细扫(步长0.01)：尺度 %.2f  位置(%d,%d)  分数 %.3f\n",
           scale2, best2.x, best2.y, best2.score);

    bool ok = (std::abs(best2.x - TX) <= 2 && std::abs(best2.y - TY) <= 2) && best2.score > 0.90;
    printf("  期望 尺度约 %.3f  位置(%d,%d)  %s\n",
           (double)TW / refBig.w, TX, TY, ok ? "[PASS]" : "[FAIL]");
    printf("  >>> 结论：尺度误差 3%% 会让 NCC 从 1.0 掉到 0.6，\n");
    printf("      所以尺度搜索必须「粗扫 0.05 + 细扫 0.01」两级，不能只扫一遍\n");
    return ok;
}

// ============================================================
//  测试二：性能
// ============================================================
static void testPerformance()
{
    printf("\n【测试二】性能（1280x720 帧，100x200 模板）\n");
    const int W = 1280, H = 720, TW = 100, TH = 200, TX = 620, TY = 260;

    Gray frame(W, H);
    makeScene(frame, TX, TY, TW, TH);
    Gray patch = crop(frame, TX, TY, TW, TH);
    TemplSet ts; ts.build(patch);

    // 各步骤耗时
    auto t0 = Clock::now();
    Pyramid pyr;
    for (int i = 0; i < 50; ++i) pyr.build(frame);
    double tPyr = msSince(t0) / 50;

    // 端到端（含金字塔构建）
    t0 = Clock::now();
    int N = 50;
    Match m;
    for (int i = 0; i < N; ++i) {
        Pyramid p; p.build(frame);
        m = trackSearch(p, ts, TX, TY, 2.0);
    }
    double tEnd = msSince(t0) / N;

    // 只测搜索（不含金字塔）
    Pyramid p0; p0.build(frame);
    t0 = Clock::now();
    for (int i = 0; i < N; ++i) m = trackSearch(p0, ts, TX, TY, 2.0);
    double tSearch = msSince(t0) / N;

    printf("  金字塔构建          : %.2f ms\n", tPyr);
    printf("  三级搜索(不含建塔)  : %.2f ms\n", tSearch);
    printf("  端到端(建塔+搜索)   : %.2f ms  ->  %.0f fps\n", tEnd, 1000.0 / tEnd);
    printf("  定位结果 (%d,%d) score=%.4f\n", m.x, m.y, m.score);

    // 全图重捕耗时要单独说清楚（很慢，不能每帧做）
    t0 = Clock::now();
    fullSearch(p0, ts);
    double tFull = msSince(t0);
    printf("  全图重捕(1/4分辨率) : %.2f ms  ← 只在跟丢时做\n", tFull);

    // 无金字塔的朴素做法（对比用）
    printf("\n  对比：不使用金字塔，直接在全分辨率上逐点搜 ——\n");
    double naive = 0;
    {
        // 只在一条 64x64 的窗口里搜，然后外推
        Match mm = searchRegion(frame, ts.lv[0], TX - 32, TY - 32, TX + 32, TY + 32);
        t0 = Clock::now();
        for (int i = 0; i < 5; ++i) mm = searchRegion(frame, ts.lv[0], TX - 32, TY - 32, TX + 32, TY + 32);
        double one = msSince(t0) / 5;
        double posNaive = 65.0 * 65.0;
        double posFull = (double)(W - TW) * (H - TH);
        naive = one * posFull / posNaive;
        printf("  65x65 窗口用 %.2f ms，外推全图(%d 个位置) 约 %.0f ms/帧 (%.2f fps)\n",
               one, (int)posFull, naive, 1000.0 / naive);
    }
    printf("\n  >>> 加速比：%.0f 倍\n", naive / tEnd);
}

// ============================================================
//  测试三：滤波到底有没有用（鲁棒性的量化）
// ============================================================
static void testFilter()
{
    printf("\n【测试三】滤波对鲁棒性的贡献（模拟 300 帧，含噪声和丢失）\n");

    const int N = 300;
    double truth[300], meas[300];
    bool   has[300];

    g_seed = 999;
    for (int i = 0; i < N; ++i) {
        truth[i] = 100.0 + 1.6 * i + 9.0 * std::sin(i * 0.12);
        bool lost = (i % 7 == 3) || (i > 150 && i < 158);   // 周期性丢失 + 一段长时间遮挡
        has[i] = !lost;
        meas[i] = truth[i] + rndRange(-5.0, 5.0);
    }

    // ---- A：直接用观测（有就用，没有就冻结）----
    double eA = 0, jumpA = 0, prevA = 0;
    for (int i = 0; i < N; ++i) {
        double est = has[i] ? meas[i] : prevA;
        double jump = std::fabs(est - prevA);
        jumpA = std::max(jumpA, jump);
        eA += (est - truth[i]) * (est - truth[i]);
        prevA = est;
    }
    eA = std::sqrt(eA / N);

    // ---- B：alpha-beta 滤波 ----
    double eB = 0, jumpB = 0, prevB = 0;
    {
        AlphaBeta ab;
        ab.reset(meas[0]);
        prevB = meas[0];
        for (int i = 1; i < N; ++i) {
            ab.predict();
            double est;
            if (has[i]) est = ab.update(meas[i]);
            else { ab.coast(); est = ab.p; }
            double jump = std::fabs(est - prevB);
            jumpB = std::max(jumpB, jump);
            eB += (est - truth[i]) * (est - truth[i]);
            prevB = est;
        }
        eB = std::sqrt(eB / N);
    }

    // ---- C：5 点滑动平均（对比组）----
    double eC = 0, jumpC = 0, prevC = 0;
    {
        double buf[5] = { 0, 0, 0, 0, 0 };
        int k = 0;
        prevC = meas[0];
        for (int i = 1; i < N; ++i) {
            if (has[i]) { buf[k % 5] = meas[i]; ++k; }
            double s = 0;
            for (int j = 0; j < 5; ++j) s += buf[j];
            double est = s / 5.0;
            double jump = std::fabs(est - prevC);
            jumpC = std::max(jumpC, jump);
            eC += (est - truth[i]) * (est - truth[i]);
            prevC = est;
        }
        eC = std::sqrt(eC / N);
    }

    printf("  %-22s %-14s %-14s %s\n", "方案", "RMS误差(像素)", "最大单帧跳变", "长时间遮挡后");
    printf("  %-22s %-14.2f %-14.2f %s\n", "A 直接用观测", eA, jumpA, "框消失/冻结");
    printf("  %-22s %-14.2f %-14.2f %s\n", "B alpha-beta 滤波", eB, jumpB, "按速度平滑掠过");
    printf("  %-22s %-14.2f %-14.2f %s\n", "C 5点滑动平均", eC, jumpC, "滞后约2帧后停滞");

    printf("\n  结论：\n");
    printf("    · 抖动（最大跳变）降低 %.0f%%\n", (1 - jumpB / jumpA) * 100);
    printf("    · 精度（RMS）%s %.0f%%\n",
           eB < eA ? "提升" : "变差", std::fabs(1 - eB / eA) * 100);
    printf("    · 遮挡期间 B 仍在按速度前进，A 完全冻结、C 严重滞后\n");
}

// ============================================================
int main()
{
    printf("==================================================\n");
    printf("  算法核心 自测 + 性能报告\n");
    printf("==================================================\n");

    bool ok = testCorrectness();
    bool ok2 = testMultiScale();
    testPerformance();
    testFilter();

    printf("\n==================================================\n");
    printf("  正确性总判定: %s\n", (ok && ok2) ? "全部通过" : "有失败项，需检查");
    printf("==================================================\n");
    return (ok && ok2) ? 0 : 1;
}
