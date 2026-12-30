#include "Core/inc/Types.h"
#include "Detect/inc/DcfCore.h"
#include "Detect/inc/Fft2d.h"
#include "Detect/inc/ImageOps.h"
#include "Image/inc/Image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct ProbeResult {
    std::string id;
    bool pass = false;
    double ms = 0.0;
    std::string detail;
};

// 计算耗时（毫秒）
double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// 像素夹紧为 uint8
unsigned char clampU8(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<unsigned char>(std::lround(v));
}

// 生成非周期丰富纹理图（含多频波纹与清晰局部边缘特征）
tt::Image makeRichTexture(int w, int h, uint32_t seed) {
    tt::Image img;
    img.width = w;
    img.height = h;
    img.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    uint32_t s = seed;
    auto nextRand = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>((s >> 8) & 0xFFFFu) / 65535.0f;
    };
    const int gw = (w + 7) / 8 + 2;
    const int gh = (h + 7) / 8 + 2;
    std::vector<float> coarse(static_cast<size_t>(gw) * static_cast<size_t>(gh));
    for (float& v : coarse) v = nextRand();
    for (int y = 0; y < h; ++y) {
        float gy = static_cast<float>(y) / 8.0f;
        int iy = static_cast<int>(gy);
        float fy = gy - static_cast<float>(iy);
        for (int x = 0; x < w; ++x) {
            float gx = static_cast<float>(x) / 8.0f;
            int ix = static_cast<int>(gx);
            float fx = gx - static_cast<float>(ix);
            float c00 = coarse[static_cast<size_t>(iy) * gw + ix];
            float c10 = coarse[static_cast<size_t>(iy) * gw + ix + 1];
            float c01 = coarse[static_cast<size_t>(iy + 1) * gw + ix];
            float c11 = coarse[static_cast<size_t>(iy + 1) * gw + ix + 1];
            float n = (c00 * (1.0f - fx) + c10 * fx) * (1.0f - fy) +
                      (c01 * (1.0f - fx) + c11 * fx) * fy;
            float xf = static_cast<float>(x);
            float yf = static_cast<float>(y);
            float wave = 0.25f * std::sin(0.11f * xf + 0.07f * yf) +
                         0.20f * std::cos(0.19f * xf - 0.13f * yf) +
                         0.15f * std::sin(0.037f * xf * 1.3f + 0.051f * yf);
            img.data[static_cast<size_t>(y) * w + x] = clampU8(128.0f + 75.0f * (n - 0.5f) + 60.0f * wave);
        }
    }
    return img;
}

// 在目标框内叠加非对称高对比结构（强化梯度方向与尺度辨识度）
void stampTargetPattern(tt::Image& img, const tt::Rect& box) {
    for (int y = box.y; y < box.y + box.h; ++y) {
        if (y < 0 || y >= img.height) continue;
        float ny = static_cast<float>(y - box.y) / std::max(1, box.h - 1);
        for (int x = box.x; x < box.x + box.w; ++x) {
            if (x < 0 || x >= img.width) continue;
            float nx = static_cast<float>(x - box.x) / std::max(1, box.w - 1);
            bool border = (nx < 0.08f || nx > 0.92f || ny < 0.06f || ny > 0.94f);
            bool diag = std::fabs((nx - 0.5f) * 1.4f - (ny - 0.45f)) < 0.10f;
            bool bar = (ny > 0.22f && ny < 0.34f && nx > 0.18f && nx < 0.78f);
            bool dot = std::hypot(nx - 0.32f, ny - 0.72f) < 0.14f;
            float base = static_cast<float>(img.at(x, y)) * 0.35f + 85.0f;
            if (border) base = 235.0f;
            else if (bar) base = 25.0f;
            else if (diag) base = 220.0f;
            else if (dot) base = 30.0f;
            img.data[static_cast<size_t>(y) * img.width + x] = clampU8(base);
        }
    }
}

// 双线性采样单个像素（边界 clamp）
unsigned char sampleBilinear(const tt::Image& src, float sx, float sy) {
    float cx = std::clamp(sx, 0.0f, static_cast<float>(src.width - 1));
    float cy = std::clamp(sy, 0.0f, static_cast<float>(src.height - 1));
    int x0 = static_cast<int>(std::floor(cx));
    int y0 = static_cast<int>(std::floor(cy));
    int x1 = std::min(x0 + 1, src.width - 1);
    int y1 = std::min(y0 + 1, src.height - 1);
    float fx = cx - static_cast<float>(x0);
    float fy = cy - static_cast<float>(y0);
    float v00 = static_cast<float>(src.at(x0, y0));
    float v10 = static_cast<float>(src.at(x1, y0));
    float v01 = static_cast<float>(src.at(x0, y1));
    float v11 = static_cast<float>(src.at(x1, y1));
    float v = (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
              (v01 * (1.0f - fx) + v11 * fx) * fy;
    return clampU8(v);
}

// 生成相对原图平移 (+dx, +dy) 的场景图
tt::Image warpTranslate(const tt::Image& src, float dx, float dy) {
    tt::Image dst;
    dst.width = src.width;
    dst.height = src.height;
    dst.data.resize(src.data.size());
    for (int y = 0; y < dst.height; ++y) {
        for (int x = 0; x < dst.width; ++x) {
            dst.data[static_cast<size_t>(y) * dst.width + x] =
                sampleBilinear(src, static_cast<float>(x) - dx, static_cast<float>(y) - dy);
        }
    }
    return dst;
}

// 以 (cx, cy) 为中心按 scale 缩放场景图
tt::Image warpScaleAround(const tt::Image& src, float cx, float cy, float scale) {
    tt::Image dst;
    dst.width = src.width;
    dst.height = src.height;
    dst.data.resize(src.data.size());
    float invS = 1.0f / scale;
    for (int y = 0; y < dst.height; ++y) {
        float sy = cy + (static_cast<float>(y) - cy) * invS;
        for (int x = 0; x < dst.width; ++x) {
            float sx = cx + (static_cast<float>(x) - cx) * invS;
            dst.data[static_cast<size_t>(y) * dst.width + x] = sampleBilinear(src, sx, sy);
        }
    }
    return dst;
}

// 生成纯白噪声图像（用于重度遮挡冻结测试）
tt::Image makeNoiseImage(int w, int h, uint32_t seed) {
    tt::Image img;
    img.width = w;
    img.height = h;
    img.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    uint32_t s = seed;
    for (unsigned char& px : img.data) {
        s = s * 1664525u + 1013904223u;
        px = static_cast<unsigned char>((s >> 16) & 0xFFu);
    }
    return img;
}

// 校验输出结构体是否全部有限值
bool isOutputFinite(const tt::DcfOutput& o) {
    return std::isfinite(o.cx) && std::isfinite(o.cy) && std::isfinite(o.w) &&
           std::isfinite(o.h) && std::isfinite(o.peakVal) && std::isfinite(o.apce);
}

// P1: 非对称 2D FFT 往返精度与 Parseval 能量守恒
ProbeResult runP1FftRoundtrip() {
    auto t0 = Clock::now();
    ProbeResult r{"P1_FFT_ROUNDTRIP", true, 0.0, ""};
    if (!tt::fft::isPowerOfTwo(16) || !tt::fft::isPowerOfTwo(32) ||
        tt::fft::isPowerOfTwo(0) || tt::fft::isPowerOfTwo(12)) {
        r.pass = false;
        r.ms = elapsedMs(t0, Clock::now());
        r.detail = "isPowerOfTwo_failed root_cause=power_of_two_check_bug";
        return r;
    }
    const int shapes[2][2] = {{32, 16}, {16, 32}};
    float worstErr = 0.0f;
    double worstParseval = 0.0;
    for (const auto& sh : shapes) {
        int w = sh[0], h = sh[1], n = w * h;
        std::vector<tt::fft::Complex> orig(static_cast<size_t>(n));
        double eIn = 0.0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float re = std::sin(0.31f * x + 0.17f * y) + 0.4f * (x % 5) - 0.7f;
                float im = std::cos(0.23f * x - 0.41f * y) - 0.3f * (y % 3) + 0.2f;
                orig[static_cast<size_t>(y) * w + x] = {re, im};
                eIn += static_cast<double>(tt::fft::normSq(orig[static_cast<size_t>(y) * w + x]));
            }
        }
        auto buf = orig;
        tt::fft::fft2d(buf, w, h, false);
        double eFreq = 0.0;
        for (const auto& c : buf) eFreq += static_cast<double>(tt::fft::normSq(c));
        double pErr = std::fabs(eFreq / static_cast<double>(n) - eIn) / std::max(1e-12, eIn);
        worstParseval = std::max(worstParseval, pErr);

        tt::fft::fft2d(buf, w, h, true);
        for (int i = 0; i < n; ++i) {
            float err = std::hypot(buf[i].re - orig[i].re, buf[i].im - orig[i].im);
            worstErr = std::max(worstErr, err);
        }
    }
    r.ms = elapsedMs(t0, Clock::now());
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ms=" << r.ms
        << std::scientific << " max_err=" << worstErr << " parseval_err=" << worstParseval;
    if (!(worstErr < 1e-5f) || !(worstParseval < 1e-4)) {
        r.pass = false;
        oss << " root_cause=" << (worstParseval >= 1e-4 ? "fft_butterfly_or_bitrev_bug"
                                                        : "ifft_missing_1_over_N_scale");
    }
    r.detail = oss.str();
    return r;
}

// P2: +6, +4 像素平移符号与位移精度验证
ProbeResult runP2ShiftSign() {
    auto t0 = Clock::now();
    ProbeResult r{"P2_SHIFT_SIGN", true, 0.0, ""};
    tt::Rect box{120, 80, 48, 80};
    tt::Image img0 = makeRichTexture(320, 240, 101u);
    stampTargetPattern(img0, box);
    tt::Image img1 = warpTranslate(img0, 6.0f, 4.0f);

    tt::DcfConfig cfg;
    cfg.enableScale = false;
    tt::DcfCore dcf(cfg);
    bool inited = dcf.init(img0, box);
    tt::DcfOutput s0 = dcf.state();
    tt::DcfOutput s1 = dcf.update(img1);

    float dx = s1.cx - s0.cx;
    float dy = s1.cy - s0.cy;
    r.ms = elapsedMs(t0, Clock::now());
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ms=" << r.ms
        << " dx=" << dx << " dy=" << dy << " peak=" << s1.peakVal;
    if (!inited || !s1.valid || !isOutputFinite(s1) ||
        std::fabs(dx - 6.0f) >= 1.5f || std::fabs(dy - 4.0f) >= 1.5f) {
        r.pass = false;
        const char* cause = (dx < -1.0f || dy < -1.0f) ? "freq_conj_sign_inverted"
                                                       : "shift_mapping_or_peak_mismatch";
        oss << " root_cause=" << cause;
    }
    r.detail = oss.str();
    return r;
}

// P3: 静止帧重复输入 3 次零偏移检测
ProbeResult runP3ZeroBias() {
    auto t0 = Clock::now();
    ProbeResult r{"P3_ZERO_BIAS", true, 0.0, ""};
    tt::Rect box{120, 80, 48, 80};
    tt::Image img = makeRichTexture(320, 240, 202u);
    stampTargetPattern(img, box);

    tt::DcfCore dcf{};
    bool inited = dcf.init(img, box);
    tt::DcfOutput s0 = dcf.state();
    float maxDx = 0.0f, maxDy = 0.0f;
    bool allValid = inited;
    for (int i = 0; i < 3; ++i) {
        tt::DcfOutput out = dcf.update(img);
        allValid = allValid && out.valid && isOutputFinite(out);
        maxDx = std::max(maxDx, std::fabs(out.cx - s0.cx));
        maxDy = std::max(maxDy, std::fabs(out.cy - s0.cy));
    }
    r.ms = elapsedMs(t0, Clock::now());
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << "ms=" << std::setprecision(2) << r.ms
        << std::setprecision(4) << " max_dx=" << maxDx << " max_dy=" << maxDy;
    if (!allValid || maxDx >= 0.05f || maxDy >= 0.05f) {
        r.pass = false;
        oss << " root_cause=gaussian_label_center_half_cell_offset";
    }
    r.detail = oss.str();
    return r;
}

// P4: 左上角与右下角边界连续 5 帧稳定性与防越界检测
ProbeResult runP4BorderClamp() {
    auto t0 = Clock::now();
    ProbeResult r{"P4_BORDER_CLAMP", true, 0.0, ""};
    tt::Image img = makeRichTexture(320, 240, 303u);
    const tt::Rect corners[2] = {{0, 0, 40, 64}, {280, 176, 40, 64}};
    int okFrames = 0;
    for (const auto& box : corners) {
        tt::Image scene = img;
        stampTargetPattern(scene, box);
        tt::DcfCore dcf{};
        if (!dcf.init(scene, box)) {
            r.pass = false;
            break;
        }
        for (int f = 0; f < 5; ++f) {
            tt::DcfOutput out = dcf.update(scene);
            if (!out.valid || !isOutputFinite(out)) {
                r.pass = false;
                break;
            }
            ++okFrames;
        }
    }
    r.ms = elapsedMs(t0, Clock::now());
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ms=" << r.ms << " ok_frames=" << okFrames << "/10";
    if (!r.pass) oss << " root_cause=border_clamp_oob_or_nan";
    r.detail = oss.str();
    return r;
}

// P5: 重度遮挡/噪声触发 APCE 冻结保护 + 30% 局部遮挡稳健跟踪
ProbeResult runP5ApceOcclusion() {
    auto t0 = Clock::now();
    ProbeResult r{"P5_APCE_OCCLUSION", true, 0.0, ""};
    tt::Rect box{120, 80, 48, 80};
    tt::Image img = makeRichTexture(320, 240, 404u);
    stampTargetPattern(img, box);

    tt::DcfCore dcf{};
    bool ok = dcf.init(img, box);
    float sumApce = 0.0f;
    int warmUpdated = 0;
    for (int i = 0; i < 5; ++i) {
        tt::DcfOutput out = dcf.update(img);
        ok = ok && out.valid && isOutputFinite(out);
        if (out.updated) ++warmUpdated;
        sumApce += out.apce;
    }
    float meanApce = sumApce / 5.0f;
    tt::DcfOutput occOut = dcf.update(makeNoiseImage(320, 240, 999u));

    // 30% 局部遮挡测试（目标平移 +3,+2 且底部 30% 被遮挡）
    tt::DcfCore dcfPart{};
    dcfPart.init(img, box);
    tt::DcfOutput base = dcfPart.state();
    tt::Image partImg = warpTranslate(img, 3.0f, 2.0f);
    int occH = static_cast<int>(std::round(box.h * 0.30f));
    for (int y = box.y + 2 + box.h - occH; y < box.y + 2 + box.h; ++y) {
        for (int x = box.x + 3; x < box.x + 3 + box.w; ++x) {
            if (x >= 0 && x < partImg.width && y >= 0 && y < partImg.height) {
                partImg.data[static_cast<size_t>(y) * partImg.width + x] = 15;
            }
        }
    }
    tt::DcfOutput partOut = dcfPart.update(partImg);
    float partErr = std::hypot(partOut.cx - (base.cx + 3.0f), partOut.cy - (base.cy + 2.0f));

    r.ms = elapsedMs(t0, Clock::now());
    bool freezeOk = (warmUpdated == 5) && !occOut.updated && (occOut.apce < meanApce * 0.6f);
    bool partOk = partOut.valid && isOutputFinite(partOut) && (partErr < 3.0f);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ms=" << r.ms
        << " warm_upd=" << warmUpdated << "/5 base_apce=" << meanApce
        << " occ_apce=" << occOut.apce << " occ_upd=" << (occOut.updated ? 1 : 0)
        << " part30_err=" << partErr;
    if (!ok || !freezeOk || !partOk) {
        r.pass = false;
        oss << " root_cause=" << (!freezeOk ? "apce_gate_freeze_not_triggered"
                                            : "partial_30pct_occlusion_drift");
    }
    r.detail = oss.str();
    return r;
}

// 辅助函数：测试单一目标尺度收敛（0.85x 或 1.20x）
bool testSingleScale(const tt::Image& baseImg, const tt::Rect& box,
                     const std::vector<float>& seq, float& relErrW, float& relErrH) {
    tt::DcfConfig cfg;
    cfg.enableScale = true;
    tt::DcfCore dcf(cfg);
    if (!dcf.init(baseImg, box)) return false;
    dcf.update(baseImg);
    float cx = box.x + (box.w - 1) * 0.5f;
    float cy = box.y + (box.h - 1) * 0.5f;
    tt::DcfOutput last{};
    for (float s : seq) {
        last = dcf.update(warpScaleAround(baseImg, cx, cy, s));
        if (!last.valid || !isOutputFinite(last)) return false;
    }
    float targetS = seq.back();
    relErrW = std::fabs(last.w - box.w * targetS) / (box.w * targetS);
    relErrH = std::fabs(last.h - box.h * targetS) / (box.h * targetS);
    return relErrW < 0.06f && relErrH < 0.06f;
}

// P6: DSST 多尺度收缩 (0.85x) 与扩张 (1.20x) 收敛精度
ProbeResult runP6DsstScale() {
    auto t0 = Clock::now();
    ProbeResult r{"P6_DSST_SCALE", true, 0.0, ""};
    tt::Rect box{156, 100, 48, 80};
    tt::Image base = makeRichTexture(360, 280, 505u);
    stampTargetPattern(base, box);

    float ew1 = 1.0f, eh1 = 1.0f, ew2 = 1.0f, eh2 = 1.0f;
    bool okDown = testSingleScale(base, box, {0.96f, 0.92f, 0.88f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f}, ew1, eh1);
    bool okUp = testSingleScale(base, box, {1.05f, 1.10f, 1.15f, 1.20f, 1.20f, 1.20f, 1.20f, 1.20f}, ew2, eh2);
    r.ms = elapsedMs(t0, Clock::now());

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ms=" << r.ms
        << " err085=(" << ew1 * 100.0f << "%," << eh1 * 100.0f << "%)"
        << " err120=(" << ew2 * 100.0f << "%," << eh2 * 100.0f << "%)";
    if (!okDown || !okUp) {
        r.pass = false;
        oss << " root_cause=dsst_scale_fft_or_step_mismatch";
    }
    r.detail = oss.str();
    return r;
}

// 快速整图水平整数平移（边界像素 clamp 复制）
tt::Image shiftImageRightInt(const tt::Image& src, int dx) {
    tt::Image dst;
    dst.width = src.width;
    dst.height = src.height;
    dst.data.resize(src.data.size());
    for (int y = 0; y < src.height; ++y) {
        const unsigned char* sRow = src.data.data() + static_cast<size_t>(y) * src.width;
        unsigned char* dRow = dst.data.data() + static_cast<size_t>(y) * src.width;
        for (int x = 0; x < src.width; ++x) {
            int sx = std::clamp(x - dx, 0, src.width - 1);
            dRow[x] = sRow[sx];
        }
    }
    return dst;
}

// P7: 0.45*roiW 高速连续平移 25 帧 + 突然急停 10 帧（验证速度先验与回退）
ProbeResult runP7FastMotionStop() {
    auto t0 = Clock::now();
    ProbeResult r{"P7_FAST_MOTION_STOP", true, 0.0, ""};
    const tt::Rect initBox{120, 80, 48, 80};
    tt::DcfConfig cfg;
    cfg.enableScale = false;
    const float roiW = static_cast<float>(initBox.w) +
                       cfg.padding * std::sqrt(static_cast<float>(initBox.w * initBox.h));
    const float fastStep = 0.45f * roiW;
    const int kW = 2240, kH = 240;

    tt::Image base = makeRichTexture(kW, kH, 707u);
    stampTargetPattern(base, initBox);
    tt::DcfCore dcf(cfg);
    bool ok = dcf.init(base, initBox);
    const tt::DcfOutput s0 = dcf.state();

    // 3 帧平滑加速建立速度先验 + 25 帧 0.45*roiW 高速平移 + 10 帧突然急停
    std::vector<float> steps = {0.22f * roiW, 0.32f * roiW, 0.40f * roiW};
    steps.insert(steps.end(), 25, fastStep);
    steps.insert(steps.end(), 10, 0.0f);

    float totalDx = 0.0f, maxFastErr = 0.0f, maxStopErr = 0.0f;
    for (size_t i = 0; i < steps.size(); ++i) {
        totalDx += steps[i];
        int shiftPx = static_cast<int>(std::lround(totalDx));
        tt::DcfOutput out = dcf.update(shiftImageRightInt(base, shiftPx));
        if (!out.valid || !isOutputFinite(out)) { ok = false; break; }
        float err = std::hypot(out.cx - (s0.cx + static_cast<float>(shiftPx)), out.cy - s0.cy);
        if (i >= 3 && i < 28) maxFastErr = std::max(maxFastErr, err);
        else if (i >= 28) maxStopErr = std::max(maxStopErr, err);
    }

    r.ms = elapsedMs(t0, Clock::now());
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ms=" << r.ms
        << " step=" << fastStep << "px fast_max_err=" << maxFastErr
        << " stop_max_err=" << maxStopErr;
    if (!ok || !(maxFastErr <= 3.0f) || !(maxStopErr <= 3.0f)) {
        r.pass = false;
        oss << " root_cause=" << (!ok ? "velocity_prior_nan_or_invalid"
                                      : (maxFastErr > 3.0f ? "velocity_prior_lost_fast_motion"
                                                           : "sudden_stop_fallback_diverged"));
    }
    r.detail = oss.str();
    return r;
}

// 将 cv::Mat 灰度图转为 tt::Image 并降采样 2x
tt::Image matToDs2Gray(const cv::Mat& bgr) {
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    tt::Image full;
    full.width = gray.cols;
    full.height = gray.rows;
    full.data.resize(static_cast<size_t>(gray.cols) * static_cast<size_t>(gray.rows));
    for (int y = 0; y < gray.rows; ++y) {
        const unsigned char* row = gray.ptr<unsigned char>(y);
        std::copy(row, row + gray.cols, full.data.begin() + static_cast<size_t>(y) * gray.cols);
    }
    return tt::detect::downsample2x(full);
}

// 查找 720p 测试视频（优先 testuse/test2.mp4，回退 testuse/test.mp4）
std::string resolveVideoPath() {
    const char* cands[] = {"testuse/test2.mp4", "testuse/test.mp4",
                           "../testuse/test2.mp4", "../testuse/test.mp4"};
    for (const char* p : cands) {
        if (std::filesystem::exists(p)) return p;
    }
    return {};
}

// D5: 720p 实测视频前 200 帧纯 DCF 基准与连续跟踪诊断
ProbeResult runD5RealVideo() {
    ProbeResult r{"D5_REAL_VIDEO_720P", true, 0.0, ""};
    std::string path = resolveVideoPath();
    cv::VideoCapture cap(path);
    if (path.empty() || !cap.isOpened()) {
        r.pass = false;
        r.detail = "video_open_failed root_cause=missing_testuse_video";
        return r;
    }
    cv::Mat frame;
    if (!cap.read(frame) || frame.cols != 1280 || frame.rows != 720) {
        r.pass = false;
        r.detail = "resolution_not_1280x720 root_cause=unexpected_video_size";
        return r;
    }
    tt::DcfCore dcf{};
    tt::Rect initDs{153, 118, 28, 90};
    dcf.init(matToDs2Gray(frame), initDs);
    double sumMs = 0.0;
    int runFrames = 0, valid190 = 1, upd190 = 1, curStreak = 1, maxStreak190 = 1;
    std::cout << "[D5_SAMPLE] f=0 box=(306,236,56x180) peak=1.00 apce=0.00 upd=1 ms=0.00\n";
    for (int f = 1; f < 200 && cap.read(frame); ++f) {
        tt::Image ds = matToDs2Gray(frame);
        auto t0 = Clock::now();
        tt::DcfOutput out = dcf.update(ds);
        double ms = elapsedMs(t0, Clock::now());
        sumMs += ms;
        ++runFrames;
        if (f <= 190) {
            if (out.valid && isOutputFinite(out)) {
                ++valid190;
                ++curStreak;
                maxStreak190 = std::max(maxStreak190, curStreak);
            } else {
                curStreak = 0;
            }
            if (out.updated) ++upd190;
        }
        if (f % 20 == 0 || f == 190) {
            std::cout << std::fixed << std::setprecision(2)
                      << "[D5_SAMPLE] f=" << f << " box=(" << out.box.x * 2 << "," << out.box.y * 2
                      << "," << out.box.w * 2 << "x" << out.box.h * 2 << ") peak=" << out.peakVal
                      << " apce=" << out.apce << " upd=" << (out.updated ? 1 : 0)
                      << " ms=" << ms << "\n";
        }
    }
    double avgMs = (runFrames > 0) ? (sumMs / static_cast<double>(runFrames)) : 0.0;
    r.ms = sumMs;
    r.pass = (runFrames > 0 && avgMs <= 4.5);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "video=" << path
        << " frames=" << (runFrames + 1) << " avg_ms=" << avgMs
        << " f0_190_valid=" << valid190 << "/191 streak=" << maxStreak190 << " upd=" << upd190;
    if (!r.pass) oss << " root_cause=avg_frame_time_exceeds_4_5ms";
    r.detail = oss.str();
    return r;
}

} // namespace

int main() {
    std::vector<ProbeResult> probes = {
        runP1FftRoundtrip(),
        runP2ShiftSign(),
        runP3ZeroBias(),
        runP4BorderClamp(),
        runP5ApceOcclusion(),
        runP6DsstScale(),
        runP7FastMotionStop(),
    };
    bool allCorePass = true;
    for (const auto& p : probes) {
        std::cout << (p.pass ? "[PASS] [" : "[FAIL] [") << p.id << "] " << p.detail << "\n";
        allCorePass = allCorePass && p.pass;
    }
    ProbeResult d5 = runD5RealVideo();
    std::cout << (d5.pass ? "[PASS] [" : "[WARN] [") << d5.id << "] " << d5.detail << "\n";
    return allCorePass ? 0 : 1;
}
