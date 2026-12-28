#include "Core/inc/Types.h"
#include "Detect/inc/IntegralImage.h"
#include "Detect/inc/NccDetector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <excpt.h>
#endif

using tt::BBox;
using tt::Image;
using tt::Rect;

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

unsigned char clampU8(double v) {
    if (v < 0.0) return 0;
    if (v > 255.0) return 255;
    return static_cast<unsigned char>(std::lround(v));
}

Image makeSolidImage(int w, int h, unsigned char val) {
    Image img;
    img.width = w;
    img.height = h;
    img.data.assign(static_cast<size_t>(w) * static_cast<size_t>(h), val);
    return img;
}

Image cropImage(const Image& src, const Rect& r) {
    Image out;
    out.width = r.w;
    out.height = r.h;
    out.data.resize(static_cast<size_t>(r.w) * static_cast<size_t>(r.h));
    for (int y = 0; y < r.h; ++y) {
        for (int x = 0; x < r.w; ++x) {
            out.data[static_cast<size_t>(y) * r.w + x] = src.at(r.x + x, r.y + y);
        }
    }
    return out;
}

void pasteImage(Image& dst, const Image& patch, int ox, int oy) {
    for (int y = 0; y < patch.height; ++y) {
        int dy = oy + y;
        if (dy < 0 || dy >= dst.height) continue;
        for (int x = 0; x < patch.width; ++x) {
            int dx = ox + x;
            if (dx < 0 || dx >= dst.width) continue;
            dst.data[static_cast<size_t>(dy) * dst.width + dx] = patch.at(x, y);
        }
    }
}

// Multi-octave bilinear value noise + aperiodic landmarks for rich non-periodic texture
Image generateRichTextureImage(int w, int h, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    std::vector<double> acc(static_cast<size_t>(w) * h, 0.0);

    auto addOctave = [&](int cellSize, double weight) {
        int gw = (w + cellSize - 1) / cellSize + 2;
        int gh = (h + cellSize - 1) / cellSize + 2;
        std::vector<double> grid(static_cast<size_t>(gw) * gh);
        for (double& v : grid) v = dist(rng);

        for (int y = 0; y < h; ++y) {
            double fy = static_cast<double>(y) / cellSize;
            int gy = static_cast<int>(fy);
            double ty = fy - gy;
            for (int x = 0; x < w; ++x) {
                double fx = static_cast<double>(x) / cellSize;
                int gx = static_cast<int>(fx);
                double tx = fx - gx;

                double v00 = grid[static_cast<size_t>(gy) * gw + gx];
                double v10 = grid[static_cast<size_t>(gy) * gw + (gx + 1)];
                double v01 = grid[static_cast<size_t>(gy + 1) * gw + gx];
                double v11 = grid[static_cast<size_t>(gy + 1) * gw + (gx + 1)];

                double top = v00 + (v10 - v00) * tx;
                double bot = v01 + (v11 - v01) * tx;
                double val = top + (bot - top) * ty;
                acc[static_cast<size_t>(y) * w + x] += val * weight;
            }
        }
    };

    addOctave(64, 0.35);
    addOctave(32, 0.25);
    addOctave(16, 0.20);
    addOctave(8, 0.12);
    addOctave(4, 0.08);

    // Add aperiodic discs/blobs for distinct local structure
    std::uniform_int_distribution<int> rxDist(0, w - 1);
    std::uniform_int_distribution<int> ryDist(0, h - 1);
    std::uniform_int_distribution<int> radDist(8, 36);
    std::uniform_real_distribution<double> ampDist(-0.35, 0.35);
    for (int k = 0; k < 240; ++k) {
        int cx = rxDist(rng);
        int cy = ryDist(rng);
        int r = radDist(rng);
        double amp = ampDist(rng);
        int y0 = std::max(0, cy - r);
        int y1 = std::min(h - 1, cy + r);
        int x0 = std::max(0, cx - r);
        int x1 = std::min(w - 1, cx + r);
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                double d2 = static_cast<double>((x - cx) * (x - cx) + (y - cy) * (y - cy));
                if (d2 <= static_cast<double>(r * r)) {
                    double falloff = 1.0 - std::sqrt(d2) / r;
                    acc[static_cast<size_t>(y) * w + x] += amp * falloff;
                }
            }
        }
    }

    // Add mild fine grain and subtle global gradient so patches are globally unique
    std::uniform_real_distribution<double> fineDist(-0.04, 0.04);
    Image img;
    img.width = w;
    img.height = h;
    img.data.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double grad = 0.08 * (static_cast<double>(x) / w) + 0.08 * (static_cast<double>(y) / h);
            double v = (acc[static_cast<size_t>(y) * w + x] + grad + fineDist(rng)) * 220.0 + 18.0;
            img.data[static_cast<size_t>(y) * w + x] = clampU8(v);
        }
    }
    return img;
}

Image resizeBilinear(const Image& src, int dstW, int dstH) {
    Image dst;
    dst.width = dstW;
    dst.height = dstH;
    dst.data.resize(static_cast<size_t>(dstW) * dstH);

    for (int y = 0; y < dstH; ++y) {
        double sy = (y + 0.5) * src.height / dstH - 0.5;
        sy = std::clamp(sy, 0.0, static_cast<double>(src.height - 1));
        int y0 = static_cast<int>(std::floor(sy));
        int y1 = std::min(y0 + 1, src.height - 1);
        double ty = sy - y0;

        for (int x = 0; x < dstW; ++x) {
            double sx = (x + 0.5) * src.width / dstW - 0.5;
            sx = std::clamp(sx, 0.0, static_cast<double>(src.width - 1));
            int x0 = static_cast<int>(std::floor(sx));
            int x1 = std::min(x0 + 1, src.width - 1);
            double tx = sx - x0;

            double v00 = src.at(x0, y0);
            double v10 = src.at(x1, y0);
            double v01 = src.at(x0, y1);
            double v11 = src.at(x1, y1);

            double top = v00 + (v10 - v00) * tx;
            double bot = v01 + (v11 - v01) * tx;
            dst.data[static_cast<size_t>(y) * dstW + x] = clampU8(top + (bot - top) * ty);
        }
    }
    return dst;
}

bool pickBestCandidate(const std::vector<BBox>& boxes, BBox& best) {
    bool found = false;
    for (const auto& b : boxes) {
        if (!std::isfinite(b.score)) continue;
        if (!found || b.score > best.score) {
            best = b;
            found = true;
        }
    }
    return found;
}

double centerErrorPx(const Rect& a, const Rect& b) {
    double ax = a.x + a.w * 0.5;
    double ay = a.y + a.h * 0.5;
    double bx = b.x + b.w * 0.5;
    double by = b.y + b.h * 0.5;
    return std::hypot(ax - bx, ay - by);
}

struct SafeRunResult {
    bool crashed = false;
    unsigned long exceptionCode = 0;
    bool hasNonFinite = false;
    size_t count = 0;
};

#ifdef _MSC_VER
static void invokeSetTemplate(NccDetector* det, const Image* templ) {
    det->setTemplate(*templ);
}

static void invokeDetect(NccDetector* det, const Image* frame, const Rect* region,
                         std::vector<BBox>* out) {
    *out = det->detect(*frame, *region);
}

static unsigned long callSetTemplateSEH(NccDetector* det, const Image* templ, bool* crashed) {
    *crashed = false;
    unsigned long code = 0;
    __try {
        invokeSetTemplate(det, templ);
    } __except (code = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
        *crashed = true;
    }
    return code;
}

static unsigned long callDetectSEH(NccDetector* det, const Image* frame, const Rect* region,
                                   std::vector<BBox>* out, bool* crashed) {
    *crashed = false;
    unsigned long code = 0;
    __try {
        invokeDetect(det, frame, region, out);
    } __except (code = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
        *crashed = true;
    }
    return code;
}
#endif

SafeRunResult runBoundaryCase(const Image& templ, const Image& frame, const Rect& region) {
    SafeRunResult r;
    NccDetector det;
    std::vector<BBox> boxes;

#ifdef _MSC_VER
    bool crashed = false;
    unsigned long code = callSetTemplateSEH(&det, &templ, &crashed);
    if (crashed) {
        r.crashed = true;
        r.exceptionCode = code;
        return r;
    }
    code = callDetectSEH(&det, &frame, &region, &boxes, &crashed);
    if (crashed) {
        r.crashed = true;
        r.exceptionCode = code;
        return r;
    }
#else
    det.setTemplate(templ);
    boxes = det.detect(frame, region);
#endif

    r.count = boxes.size();
    for (const auto& b : boxes) {
        if (!std::isfinite(b.score)) {
            r.hasNonFinite = true;
        }
    }
    return r;
}

void printResultLine(const std::string& name, const std::string& status,
                     double errPx, bool hasCandidate, double score, double ms,
                     const std::string& extra = "") {
    std::cout << std::left << std::setw(22) << name
              << " [" << status << "] ";
    if (hasCandidate) {
        std::cout << "err=" << std::fixed << std::setprecision(2) << errPx << " px, "
                  << "score=" << std::setprecision(4) << score << ", ";
    } else {
        std::cout << "err=N/A, score=N/A, ";
    }
    std::cout << "time=" << std::setprecision(2) << ms << " ms";
    if (!extra.empty()) {
        std::cout << " | " << extra;
    }
    std::cout << "\n";
}

bool testIntegralImage() {
    constexpr int kW = 37;
    constexpr int kH = 29;
    const Image img = generateRichTextureImage(kW, kH, 1337u);

    auto t0 = Clock::now();
    tt::detect::IntegralImage ii;
    ii.build(img);

    // Sub-rectangles covering interior, single-pixel, full image, and all four edges
    const std::vector<Rect> rects = {
        {0, 0, 1, 1},                 // top-left corner
        {kW - 1, 0, 1, 1},            // top-right corner
        {0, kH - 1, 1, 1},            // bottom-left corner
        {kW - 1, kH - 1, 1, 1},       // bottom-right corner
        {0, 0, kW, 1},                // full top edge
        {0, kH - 1, kW, 1},           // full bottom edge
        {0, 0, 1, kH},                // full left edge
        {kW - 1, 0, 1, kH},           // full right edge
        {0, 0, kW, kH},               // entire image
        {0, 5, 12, 10},               // touches left edge
        {25, 4, kW - 25, 11},         // touches right edge
        {7, 0, 15, 9},                // touches top edge
        {6, 17, 14, kH - 17},         // touches bottom edge
        {5, 6, 13, 11},               // interior
        {12, 9, 17, 13},              // interior
        {1, 1, kW - 2, kH - 2},       // interior inset by 1 px
    };

    int totalChecked = 0;
    int mismatches = 0;
    for (const auto& r : rects) {
        int64_t expectedSum = 0;
        int64_t expectedSqSum = 0;
        for (int y = r.y; y < r.y + r.h; ++y) {
            for (int x = r.x; x < r.x + r.w; ++x) {
                int64_t v = img.at(x, y);
                expectedSum += v;
                expectedSqSum += v * v;
            }
        }
        int64_t gotSum = ii.rectSum(r.x, r.y, r.w, r.h);
        int64_t gotSqSum = ii.rectSqSum(r.x, r.y, r.w, r.h);
        ++totalChecked;
        if (gotSum != expectedSum || gotSqSum != expectedSqSum) {
            ++mismatches;
        }
    }
    auto t1 = Clock::now();
    double ms = elapsedMs(t0, t1);

    bool pass = !ii.empty() && ii.width() == kW && ii.height() == kH && mismatches == 0;
    std::cout << std::left << std::setw(22) << "U1 (IntegralImage)"
              << " [" << (pass ? "PASS" : "FAIL") << "] "
              << "checked=" << totalChecked << ", mismatches=" << mismatches
              << ", empty=" << (ii.empty() ? "true" : "false")
              << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";
    return pass;
}

} // namespace

int main() {
    constexpr int W = 1280;
    constexpr int H = 720;
    constexpr int TW = 100;
    constexpr int TH = 200;

    std::cout << "=== TargetTracking Detect Baseline Test Suite (C++20 / NccDetector) ===\n";
    std::cout << "Image: " << W << "x" << H << ", Template: " << TW << "x" << TH << "\n\n";

    const Image baseFrame = generateRichTextureImage(W, H, 20261228u);
    const Rect gtRect{540, 260, TW, TH};
    const Image templ = cropImage(baseFrame, gtRect);

    int passCount = 0;
    int failCount = 0;

    // -------------------------------------------------------------------------
    // U1 (IntegralImage): unit test on 37x29 image against brute-force sums
    // -------------------------------------------------------------------------
    testIntegralImage() ? ++passCount : ++failCount;

    // -------------------------------------------------------------------------
    // T1 (Correctness): 1280x720 rich texture, 100x200 template, large-region search
    // -------------------------------------------------------------------------
    {
        NccDetector det;
        det.setTemplate(templ);
        Rect searchRegion{340, 110, 500, 500}; // Large region containing gtRect (540,260,100,200)
        auto t0 = Clock::now();
        auto boxes = det.detect(baseFrame, searchRegion);
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        BBox best{};
        bool ok = pickBestCandidate(boxes, best);
        double err = ok ? centerErrorPx(best.rect, gtRect) : -1.0;
        bool pass = ok && err <= 2.0;
        pass ? ++passCount : ++failCount;
        printResultLine("T1 (Correctness)", pass ? "PASS" : "FAIL", err, ok, best.score, ms,
                        "search=500x500, candidates=" + std::to_string(boxes.size()));
    }

    // -------------------------------------------------------------------------
    // T2 (OffsetSearch): search region center offset by (+10, +10) from GT
    // -------------------------------------------------------------------------
    {
        NccDetector det;
        det.setTemplate(templ);
        // GT center = (590, 360); offset (+10, +10) -> search center (600, 370), size 160x260
        Rect searchRegion{gtRect.x + 10 - 30, gtRect.y + 10 - 30, 160, 260};
        auto t0 = Clock::now();
        auto boxes = det.detect(baseFrame, searchRegion);
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        BBox best{};
        bool ok = pickBestCandidate(boxes, best);
        double err = ok ? centerErrorPx(best.rect, gtRect) : -1.0;
        bool pass = ok && err <= 2.0;
        pass ? ++passCount : ++failCount;
        printResultLine("T2 (OffsetSearch)", pass ? "PASS" : "FAIL", err, ok, best.score, ms,
                        "offset=(+10,+10), search=160x260, candidates=" + std::to_string(boxes.size()));
    }

    // -------------------------------------------------------------------------
    // T3 (MotionSearch): target moves (+14, +6) relative to previous frame
    // -------------------------------------------------------------------------
    {
        Image bg = generateRichTextureImage(W, H, 998877u);
        Image movedFrame = bg;
        Rect movedGt{gtRect.x + 14, gtRect.y + 6, TW, TH};
        pasteImage(movedFrame, templ, movedGt.x, movedGt.y);

        NccDetector det;
        det.setTemplate(templ);
        // Local search centered on previous frame GT (540, 260), size 160x260
        Rect searchRegion{gtRect.x - 30, gtRect.y - 30, 160, 260};
        auto t0 = Clock::now();
        auto boxes = det.detect(movedFrame, searchRegion);
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        BBox best{};
        bool ok = pickBestCandidate(boxes, best);
        double err = ok ? centerErrorPx(best.rect, movedGt) : -1.0;
        bool pass = ok && err <= 3.0;
        pass ? ++passCount : ++failCount;
        printResultLine("T3 (MotionSearch)", pass ? "PASS" : "FAIL", err, ok, best.score, ms,
                        "motion=(+14,+6), search=160x260, candidates=" + std::to_string(boxes.size()));
    }

    // -------------------------------------------------------------------------
    // T4 (MultiScale): template upscaled 1.5x (150x300), search 100x200 target in 1280x720
    // -------------------------------------------------------------------------
    {
        Image scaledTempl = resizeBilinear(templ, 150, 300);
        NccDetector det;
        det.setTemplate(scaledTempl);
        Rect searchRegion{gtRect.x - 100, gtRect.y - 100, 300, 400};
        auto t0 = Clock::now();
        auto boxes = det.detect(baseFrame, searchRegion);
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        BBox best{};
        bool ok = pickBestCandidate(boxes, best);
        double err = ok ? centerErrorPx(best.rect, gtRect) : -1.0;
        bool pass = ok && err <= 2.0 && best.score > 0.90;
        pass ? ++passCount : ++failCount;
        printResultLine("T4 (MultiScale)", pass ? "PASS" : "FAIL", err, ok, best.score, ms,
                        "templ=150x300(1.5x), target=100x200, candidates=" + std::to_string(boxes.size()));
    }

    // -------------------------------------------------------------------------
    // T5 (Performance): local search (160x260) and full-image search (1280x720)
    // -------------------------------------------------------------------------
    {
        NccDetector det;
        det.setTemplate(templ);

        Rect localRegion{gtRect.x - 30, gtRect.y - 30, 160, 260};
        auto t0 = Clock::now();
        auto localBoxes = det.detect(baseFrame, localRegion);
        auto t1 = Clock::now();
        double localMs = elapsedMs(t0, t1);

        BBox localBest{};
        bool localOk = pickBestCandidate(localBoxes, localBest);
        double localErr = localOk ? centerErrorPx(localBest.rect, gtRect) : -1.0;
        printResultLine("T5a (Perf Local)", localOk ? "PASS" : "FAIL", localErr, localOk, localBest.score, localMs,
                        "search=160x260, candidates=" + std::to_string(localBoxes.size()));

        Rect fullRegion{0, 0, W, H};
        auto t2 = Clock::now();
        auto fullBoxes = det.detect(baseFrame, fullRegion);
        auto t3 = Clock::now();
        double fullMs = elapsedMs(t2, t3);

        BBox fullBest{};
        bool fullOk = pickBestCandidate(fullBoxes, fullBest);
        double fullErr = fullOk ? centerErrorPx(fullBest.rect, gtRect) : -1.0;
        bool pass = localOk && fullOk;
        pass ? ++passCount : ++failCount;
        printResultLine("T5b (Perf Full)", fullOk ? "PASS" : "FAIL", fullErr, fullOk, fullBest.score, fullMs,
                        "search=1280x720, candidates=" + std::to_string(fullBoxes.size()));
    }

    // -------------------------------------------------------------------------
    // T6 (Stability): 40 consecutive translating frames
    // -------------------------------------------------------------------------
    {
        constexpr int kFrames = 40;
        Image bg = generateRichTextureImage(W, H, 314159u);
        NccDetector det;
        det.setTemplate(templ);

        int curX = 200;
        int curY = 120;
        int predX = curX;
        int predY = curY;

        int failedFrames = 0;
        double maxErr = 0.0;
        double minScore = 1.0;
        double totalMs = 0.0;

        for (int f = 0; f < kFrames; ++f) {
            int gtX = curX + f * 10;
            int gtY = curY + f * 5;
            Rect frameGt{gtX, gtY, TW, TH};

            Image frame = bg;
            pasteImage(frame, templ, gtX, gtY);

            int sx = std::clamp(predX - 30, 0, W - 160);
            int sy = std::clamp(predY - 30, 0, H - 260);
            Rect searchRegion{sx, sy, 160, 260};

            auto t0 = Clock::now();
            auto boxes = det.detect(frame, searchRegion);
            auto t1 = Clock::now();
            totalMs += elapsedMs(t0, t1);

            BBox best{};
            if (pickBestCandidate(boxes, best)) {
                double err = centerErrorPx(best.rect, frameGt);
                if (err > maxErr) maxErr = err;
                if (best.score < minScore) minScore = best.score;
                if (err > 6.0) {
                    ++failedFrames;
                }
                predX = best.rect.x;
                predY = best.rect.y;
            } else {
                ++failedFrames;
            }
        }

        bool pass = (failedFrames == 0) && (maxErr <= 6.0);
        pass ? ++passCount : ++failCount;
        std::cout << std::left << std::setw(22) << "T6 (Stability)"
                  << " [" << (pass ? "PASS" : "FAIL") << "] "
                  << "maxErr=" << std::fixed << std::setprecision(2) << maxErr << " px, "
                  << "minScore=" << std::setprecision(4) << minScore << ", "
                  << "time=" << std::setprecision(2) << totalMs << " ms"
                  << " | frames=" << kFrames
                  << ", failedFrames=" << failedFrames
                  << ", avgFrame=" << std::setprecision(2) << (totalMs / kFrames) << " ms\n";
    }

    // -------------------------------------------------------------------------
    // T7 (BoundarySafety): empty/solid template, solid window, empty/OOB search
    // -------------------------------------------------------------------------
    {
        Image emptyImg;
        Image solidTempl = makeSolidImage(TW, TH, 128);
        Image solidFrame = makeSolidImage(W, H, 128);
        Rect normalRegion{gtRect.x - 30, gtRect.y - 30, 160, 260};

        struct CaseSpec {
            std::string label;
            const Image* templ;
            const Image* frame;
            Rect region;
        };

        std::vector<CaseSpec> cases = {
            {"empty_template", &emptyImg, &baseFrame, normalRegion},
            {"solid_template", &solidTempl, &baseFrame, normalRegion},
            {"solid_window", &templ, &solidFrame, normalRegion},
            {"empty_region_0x0", &templ, &baseFrame, Rect{100, 100, 0, 0}},
            {"small_region_50x50", &templ, &baseFrame, Rect{100, 100, 50, 50}},
            {"negative_region", &templ, &baseFrame, Rect{100, 100, -10, -10}},
            {"oob_top", &templ, &baseFrame, Rect{100, -20, 160, 260}},
            {"oob_bottom", &templ, &baseFrame, Rect{100, 600, 160, 260}},
            {"oob_left", &templ, &baseFrame, Rect{-20, 100, 160, 260}},
            {"oob_right", &templ, &baseFrame, Rect{1200, 100, 160, 260}},
            {"oob_all", &templ, &baseFrame, Rect{-50, -50, 1400, 850}},
        };

        int crashCount = 0;
        int nonFiniteCount = 0;
        auto t0 = Clock::now();
        std::vector<std::string> subLogs;
        for (const auto& c : cases) {
            SafeRunResult res = runBoundaryCase(*c.templ, *c.frame, c.region);
            if (res.crashed) {
                ++crashCount;
                std::ostringstream oss;
                oss << c.label << ":CRASH(0x" << std::hex << res.exceptionCode << ")";
                subLogs.push_back(oss.str());
            } else if (res.hasNonFinite) {
                ++nonFiniteCount;
                subLogs.push_back(c.label + ":NaN/Inf");
            } else {
                subLogs.push_back(c.label + ":OK(" + std::to_string(res.count) + ")");
            }
        }
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        bool pass = (crashCount == 0 && nonFiniteCount == 0);
        pass ? ++passCount : ++failCount;
        std::cout << std::left << std::setw(22) << "T7 (BoundarySafety)"
                  << " [" << (pass ? "PASS" : "FAIL") << "] "
                  << "crashes=" << crashCount << ", nan/inf=" << nonFiniteCount
                  << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";
        for (const auto& s : subLogs) {
            std::cout << "    - " << s << "\n";
        }
    }

    // -------------------------------------------------------------------------
    // S1 (Stress - 30% local occlusion): info only
    // -------------------------------------------------------------------------
    {
        Image occFrame = baseFrame;
        // Occlude top 30% of the 100x200 target (100x60)
        int occH = static_cast<int>(std::lround(TH * 0.30));
        for (int y = gtRect.y; y < gtRect.y + occH; ++y) {
            for (int x = gtRect.x; x < gtRect.x + TW; ++x) {
                occFrame.data[static_cast<size_t>(y) * W + x] = 20;
            }
        }

        NccDetector det;
        det.setTemplate(templ);
        Rect searchRegion{gtRect.x - 30, gtRect.y - 30, 160, 260};
        auto t0 = Clock::now();
        auto boxes = det.detect(occFrame, searchRegion);
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        BBox best{};
        bool ok = pickBestCandidate(boxes, best);
        double err = ok ? centerErrorPx(best.rect, gtRect) : -1.0;
        printResultLine("S1 (Stress Occl 30%)", "INFO", err, ok, best.score, ms,
                        "search=160x260, candidates=" + std::to_string(boxes.size()));
    }

    // -------------------------------------------------------------------------
    // S2 (Stress - half shadow, brightness * 0.6): info only
    // -------------------------------------------------------------------------
    {
        Image shadowFrame = baseFrame;
        // Darken right half of the target region (x >= gtRect.x + TW/2) by 0.6
        int splitX = gtRect.x + TW / 2;
        for (int y = 0; y < H; ++y) {
            for (int x = splitX; x < W; ++x) {
                unsigned char px = shadowFrame.at(x, y);
                shadowFrame.data[static_cast<size_t>(y) * W + x] = clampU8(px * 0.6);
            }
        }

        NccDetector det;
        det.setTemplate(templ);
        Rect searchRegion{gtRect.x - 30, gtRect.y - 30, 160, 260};
        auto t0 = Clock::now();
        auto boxes = det.detect(shadowFrame, searchRegion);
        auto t1 = Clock::now();
        double ms = elapsedMs(t0, t1);

        BBox best{};
        bool ok = pickBestCandidate(boxes, best);
        double err = ok ? centerErrorPx(best.rect, gtRect) : -1.0;
        printResultLine("S2 (Stress Shadow)", "INFO", err, ok, best.score, ms,
                        "half_brightness=0.6, search=160x260, candidates=" + std::to_string(boxes.size()));
    }

    std::cout << "\n=== Summary: " << passCount << " PASS, " << failCount << " FAIL (S1/S2 informational only) ===\n";
    return (failCount == 0) ? 0 : 1;
}
