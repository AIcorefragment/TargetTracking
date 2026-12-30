#include "Core/inc/Types.h"
#include "Detect/inc/ImageOps.h"
#include "Detect/inc/IntegralImage.h"
#include "Detect/inc/NccDetector.h"
#include "Detect/inc/Nms.h"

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

bool testNms() {
    auto t0 = Clock::now();
    int checked = 0;
    int failed = 0;
    auto check = [&](bool cond) {
        ++checked;
        if (!cond) ++failed;
    };

    // 1. Complete overlap (IoU == 1.0)
    {
        Rect a{10, 20, 100, 200};
        double iou = tt::detect::computeIoU(a, a);
        check(std::isfinite(iou) && std::abs(iou - 1.0) < 1e-9);
    }

    // 2. No overlap (separated and edge-touching -> IoU == 0.0)
    {
        Rect a{0, 0, 50, 50};
        Rect b{100, 100, 50, 50};
        Rect c{50, 0, 50, 50};
        double iouSep = tt::detect::computeIoU(a, b);
        double iouTouch = tt::detect::computeIoU(a, c);
        check(std::isfinite(iouSep) && std::abs(iouSep) < 1e-9);
        check(std::isfinite(iouTouch) && std::abs(iouTouch) < 1e-9);
    }

    // 3. Partial overlap (IoU = 0.6 > 0.4 suppressed; IoU = 1/3 < 0.4 kept)
    {
        Rect a{0, 0, 100, 100};
        Rect b{25, 0, 100, 100}; // inter=7500, union=12500 -> IoU=0.6
        Rect c{50, 0, 100, 100}; // inter=5000, union=15000 -> IoU=1/3
        double iouAB = tt::detect::computeIoU(a, b);
        double iouAC = tt::detect::computeIoU(a, c);
        check(std::isfinite(iouAB) && std::abs(iouAB - 0.6) < 1e-9);
        check(std::isfinite(iouAC) && std::abs(iouAC - (1.0 / 3.0)) < 1e-9);

        std::vector<BBox> input = {
            {b, 0.70},
            {a, 0.95},
            {c, 0.80},
        };
        auto out = tt::detect::nms(input, 0.4);
        check(out.size() == 2);
        if (out.size() == 2) {
            check(out[0].rect.x == a.x && std::abs(out[0].score - 0.95) < 1e-9);
            check(out[1].rect.x == c.x && std::abs(out[1].score - 0.80) < 1e-9);
        }
    }

    // 4. Multi-box unsorted clusters -> keep highest score in each cluster, sorted descending
    {
        std::vector<BBox> input = {
            {{100, 100, 100, 100}, 0.81},
            {{400, 300, 100, 100}, 0.84},
            {{105, 102, 100, 100}, 0.97},
            {{110, 105, 100, 100}, 0.88},
            {{405, 304, 100, 100}, 0.91},
            {{98,  99,  100, 100}, 0.92},
            {{102, 101, 100, 100}, 0.85},
        };
        auto out = tt::detect::nms(input, 0.4);
        check(out.size() == 2);
        if (out.size() == 2) {
            check(out[0].rect.x == 105 && out[0].rect.y == 102 && std::abs(out[0].score - 0.97) < 1e-9);
            check(out[1].rect.x == 405 && out[1].rect.y == 304 && std::abs(out[1].score - 0.91) < 1e-9);
        }
    }

    // 5. Empty input & zero/negative area rectangles (no division by zero, no NaN/Inf)
    {
        double iouZeroBoth = tt::detect::computeIoU(Rect{0, 0, 0, 0}, Rect{0, 0, 0, 0});
        double iouZeroOne  = tt::detect::computeIoU(Rect{0, 0, 0, 100}, Rect{0, 0, 100, 100});
        double iouZeroH    = tt::detect::computeIoU(Rect{0, 0, 100, 0}, Rect{0, 0, 100, 0});
        double iouNeg      = tt::detect::computeIoU(Rect{0, 0, -10, 50}, Rect{0, 0, 100, 100});
        check(std::isfinite(iouZeroBoth) && std::abs(iouZeroBoth) < 1e-9);
        check(std::isfinite(iouZeroOne) && std::abs(iouZeroOne) < 1e-9);
        check(std::isfinite(iouZeroH) && std::abs(iouZeroH) < 1e-9);
        check(std::isfinite(iouNeg) && std::abs(iouNeg) < 1e-9);

        auto emptyOut = tt::detect::nms({}, 0.4);
        check(emptyOut.empty());

        std::vector<BBox> zeroBoxes = {
            {{0, 0, 0, 0}, 0.90},
            {{0, 0, 0, 0}, 0.80},
        };
        auto zeroOut = tt::detect::nms(zeroBoxes, 0.4);
        bool allFinite = true;
        for (const auto& b : zeroOut) {
            if (!std::isfinite(b.score)) allFinite = false;
        }
        check(allFinite && zeroOut.size() <= zeroBoxes.size());
    }

    auto t1 = Clock::now();
    double ms = elapsedMs(t0, t1);

    bool pass = (failed == 0);
    std::cout << std::left << std::setw(22) << "U2 (NMS)"
              << " [" << (pass ? "PASS" : "FAIL") << "] "
              << "checked=" << checked << ", failed=" << failed
              << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";
    return pass;
}

bool testPyramid() {
    auto t0 = Clock::now();
    int checked = 0;
    int failed = 0;
    auto check = [&](bool cond) {
        ++checked;
        if (!cond) ++failed;
    };

    // 1. Solid images: downsample2x must preserve exact grayscale value without drift
    for (unsigned char val : {static_cast<unsigned char>(0),
                              static_cast<unsigned char>(173),
                              static_cast<unsigned char>(255)}) {
        Image solid = makeSolidImage(64, 48, val);
        Image ds = tt::detect::downsample2x(solid);
        bool ok = (ds.width == 32 && ds.height == 24 && ds.data.size() == 32u * 24u);
        if (ok) {
            for (unsigned char px : ds.data) {
                if (px != val) {
                    ok = false;
                    break;
                }
            }
        }
        check(ok);
    }

    // 2. Odd dimensions (101x73) -> 50x36 without out-of-bounds access or drift
    {
        Image oddSolid = makeSolidImage(101, 73, 91);
        Image dsSolid = tt::detect::downsample2x(oddSolid);
        bool okSolid = (dsSolid.width == 50 && dsSolid.height == 36 &&
                        dsSolid.data.size() == 50u * 36u);
        if (okSolid) {
            for (unsigned char px : dsSolid.data) {
                if (px != 91) {
                    okSolid = false;
                    break;
                }
            }
        }
        check(okSolid);

        Image oddTex = generateRichTextureImage(101, 73, 4242u);
        Image dsTex = tt::detect::downsample2x(oddTex);
        check(dsTex.width == 50 && dsTex.height == 36 && dsTex.data.size() == 50u * 36u);
    }

    // 3. buildPyramid with maxLevels=3 and minDim constraints
    {
        // 3a. Full 3 levels: 200x120 -> 100x60 -> 50x30 (minDim=16)
        Image imgA = generateRichTextureImage(200, 120, 777u);
        auto pyrA = tt::detect::buildPyramid(imgA, 3, 16);
        check(pyrA.size() == 3);
        if (pyrA.size() == 3) {
            check(pyrA[0].width == 200 && pyrA[0].height == 120);
            check(pyrA[1].width == 100 && pyrA[1].height == 60);
            check(pyrA[2].width == 50  && pyrA[2].height == 30);
        }

        // 3b. minDim stops at 2 levels: 120x80 -> 60x40 (next 30x20 has min=20 < 30)
        Image imgB = generateRichTextureImage(120, 80, 778u);
        auto pyrB = tt::detect::buildPyramid(imgB, 3, 30);
        check(pyrB.size() == 2);
        if (pyrB.size() == 2) {
            check(pyrB[0].width == 120 && pyrB[0].height == 80);
            check(pyrB[1].width == 60  && pyrB[1].height == 40);
        }

        // 3c. minDim stops at 1 level: 100x64 (next 50x32 has min=32 < 40)
        Image imgC = generateRichTextureImage(100, 64, 779u);
        auto pyrC = tt::detect::buildPyramid(imgC, 3, 40);
        check(pyrC.size() == 1);
        if (pyrC.size() == 1) {
            check(pyrC[0].width == 100 && pyrC[0].height == 64);
        }
    }

    // 4. Invalid / empty inputs must return empty without crashing
    {
        Image emptyImg;
        Image dsEmpty = tt::detect::downsample2x(emptyImg);
        check(dsEmpty.width == 0 && dsEmpty.height == 0 && dsEmpty.data.empty());
        auto pyrEmpty = tt::detect::buildPyramid(emptyImg, 3, 16);
        check(pyrEmpty.empty());

        Image tinyImg = makeSolidImage(1, 1, 100);
        Image dsTiny = tt::detect::downsample2x(tinyImg);
        check(dsTiny.width == 0 && dsTiny.height == 0 && dsTiny.data.empty());

        Image badData;
        badData.width = 20;
        badData.height = 20;
        Image dsBad = tt::detect::downsample2x(badData);
        check(dsBad.width == 0 && dsBad.height == 0 && dsBad.data.empty());
        auto pyrBad = tt::detect::buildPyramid(badData, 3, 16);
        check(pyrBad.empty());

        Image validImg = makeSolidImage(64, 64, 128);
        auto pyrZeroLevels = tt::detect::buildPyramid(validImg, 0, 16);
        check(pyrZeroLevels.empty());
    }

    auto t1 = Clock::now();
    double ms = elapsedMs(t0, t1);

    bool pass = (failed == 0);
    std::cout << std::left << std::setw(22) << "U3 (Pyramid)"
              << " [" << (pass ? "PASS" : "FAIL") << "] "
              << "checked=" << checked << ", failed=" << failed
              << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";
    return pass;
}

// C++20 概念：检测 NccDetector 是否已提供 resetToInitTemplate() 回滚接口
template <typename T>
concept HasResetToInitTemplate = requires(T& det) {
    det.resetToInitTemplate();
};

template <typename Detector>
bool tryResetToInitTemplate(Detector& det) {
    // 若并行分支已实现回滚接口则立即调用，否则保持安全编译
    if constexpr (HasResetToInitTemplate<Detector>) {
        det.resetToInitTemplate();
        return true;
    } else {
        return false;
    }
}

// 构造 28x18 横向小车模板（含车窗、轮毂与非周期车身纹理）
Image makeSmallVehicleTemplate() {
    constexpr int kW = 28;
    constexpr int kH = 18;
    Image car = makeSolidImage(kW, kH, 130);

    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            double v = 135.0;
            // 上方背景留边与车顶轮廓
            if (y <= 1) v = 90.0 + (x * 3) % 25;
            else if (y <= 7 && x >= 6 && x <= 20) v = 185.0 + ((x * 7 + y * 5) % 20);
            // 下方车身与非对称前引擎盖/后备箱纹理
            else if (y >= 8 && y <= 14 && x >= 2 && x <= 25) v = 195.0 + ((x * 11 + y * 13) % 30);
            // 底部路面阴影
            else if (y >= 15) v = 55.0 + ((x * 5) % 18);

            // 后窗与前挡风玻璃（深色非对称区域）
            if (y >= 3 && y <= 7 && x >= 8 && x <= 12) v = 42.0 + y * 4.0;
            if (y >= 3 && y <= 7 && x >= 14 && x <= 19) v = 58.0 + (x - 14) * 5.0;
            // 车门缝、车尾灯与车头大灯
            if (x == 13 && y >= 8 && y <= 13) v = 70.0;
            if (x >= 2 && x <= 3 && y >= 9 && y <= 11) v = 85.0;
            if (x >= 24 && x <= 25 && y >= 9 && y <= 11) v = 248.0;

            // 前后车轮（深色轮胎 + 亮色轮毂中心）
            int d1 = (x - 7) * (x - 7) + (y - 14) * (y - 14);
            int d2 = (x - 21) * (x - 21) + (y - 14) * (y - 14);
            if (d1 <= 9 || d2 <= 9) v = 26.0;
            if (d1 <= 1 || d2 <= 1) v = 220.0;

            car.data[static_cast<size_t>(y) * kW + x] = clampU8(v);
        }
    }
    return car;
}

// 按权重混合两张同尺寸图像块，模拟目标外观平滑渐变
Image blendPatches(const Image& a, const Image& b, double alphaB) {
    Image out;
    out.width = a.width;
    out.height = a.height;
    const size_t n = static_cast<size_t>(a.width) * static_cast<size_t>(a.height);
    out.data.resize(n);
    for (size_t i = 0; i < n; ++i) {
        double v = (1.0 - alphaB) * a.data[i] + alphaB * b.data[i];
        out.data[i] = clampU8(v);
    }
    return out;
}

// 生成指定尺寸的纯随机噪声块，用于触发模板更新锚点护栏
Image makeNoisePatch(int w, int h, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    Image out;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (unsigned char& px : out.data) {
        px = static_cast<unsigned char>(dist(rng));
    }
    return out;
}

// S3：目标区域灰度反色（255 - v），输出信息级检测结果
void testColorInversion(const Image& baseFrame, const Image& templ, const Rect& gtRect) {
    // 拷贝底图并对目标内部做灰度反色，保留边缘轮廓但反转亮度极性
    Image invFrame = baseFrame;
    for (int y = gtRect.y; y < gtRect.y + gtRect.h; ++y) {
        for (int x = gtRect.x; x < gtRect.x + gtRect.w; ++x) {
            size_t idx = static_cast<size_t>(y) * static_cast<size_t>(invFrame.width) + static_cast<size_t>(x);
            invFrame.data[idx] = static_cast<unsigned char>(255 - invFrame.data[idx]);
        }
    }

    NccDetector det;
    det.setTemplate(templ);
    Rect searchRegion{gtRect.x - 30, gtRect.y - 30, gtRect.w + 60, gtRect.h + 60};
    auto t0 = Clock::now();
    auto boxes = det.detect(invFrame, searchRegion);
    auto t1 = Clock::now();

    BBox best{};
    bool ok = pickBestCandidate(boxes, best);
    double err = ok ? centerErrorPx(best.rect, gtRect) : -1.0;
    printResultLine("S3 (Color Inversion)", "INFO", err, ok, best.score, elapsedMs(t0, t1),
                    "invert=255-v, search=160x260, candidates=" + std::to_string(boxes.size()));
}

// 单尺度小车检测辅助函数：返回是否命中且误差 <= 2 px，同时累加热门指标
bool runSmallVehicleCase(const Image& scene, const Image& templ, const Rect& gt,
                         const Rect& searchRegion, double& maxErr, double& minScore, double& totalMs) {
    NccDetector det;
    det.setTemplate(templ);
    auto t0 = Clock::now();
    auto boxes = det.detect(scene, searchRegion);
    totalMs += elapsedMs(t0, Clock::now());

    BBox best{};
    if (!pickBestCandidate(boxes, best)) return false;
    double err = centerErrorPx(best.rect, gt);
    maxErr = std::max(maxErr, err);
    minScore = std::min(minScore, best.score);
    return err <= 2.0;
}

// S4：28x18 远处小车多尺度（0.8x~1.3x）与边界安全验收
bool testSmallVehicle(const Image& baseFrame) {
    const Image car = makeSmallVehicleTemplate();
    const Rect baseGt{620, 350, car.width, car.height};
    const Rect localSearch{baseGt.x - 80, baseGt.y - 60, car.width + 160, car.height + 120};
    double maxErr = 0.0, minScore = 1.0, totalMs = 0.0;
    bool allOk = true;

    for (double s : {0.8, 1.0, 1.3}) {
        // 0.8x 缩放模板（测放大匹配），1.0x/1.3x 缩放场景目标（测多尺度小车定位）
        Image scene = baseFrame;
        Image usedTempl = car;
        Rect gt = baseGt;
        int sw = static_cast<int>(std::lround(car.width * s));
        int sh = static_cast<int>(std::lround(car.height * s));
        if (s < 1.0) {
            usedTempl = resizeBilinear(car, sw, sh);
            pasteImage(scene, car, gt.x, gt.y);
        } else {
            Image target = (s == 1.0) ? car : resizeBilinear(car, sw, sh);
            gt = Rect{baseGt.x, baseGt.y, target.width, target.height};
            pasteImage(scene, target, gt.x, gt.y);
        }
        if (!runSmallVehicleCase(scene, usedTempl, gt, localSearch, maxErr, minScore, totalMs)) {
            allOk = false;
        }
    }

    // 贴近左上角嵌入小车并传入越界搜索框，验证无越界崩溃且定位误差 <= 2 px
    Image edgeScene = baseFrame;
    const Rect edgeGt{4, 4, car.width, car.height};
    pasteImage(edgeScene, car, edgeGt.x, edgeGt.y);
    const Rect oobSearch{-16, -16, 120, 90};
    SafeRunResult safeRes = runBoundaryCase(car, edgeScene, oobSearch);
    if (safeRes.crashed || safeRes.hasNonFinite ||
        !runSmallVehicleCase(edgeScene, car, edgeGt, oobSearch, maxErr, minScore, totalMs)) {
        allOk = false;
    }

    printResultLine("S4 (Small Vehicle)", allOk ? "PASS" : "FAIL", maxErr, allOk, minScore, totalMs,
                    "28x18, scales=0.8/1.0/1.3+edgeOOB");
    return allOk;
}

// S5：在线模板更新平滑适应、三道防漂移护栏拦截与初始模板回滚验证
bool testOnlineUpdateAndDriftGuard(const Image& baseFrame, const Image& templ, const Rect& gtRect) {
    const Rect searchRegion{gtRect.x - 30, gtRect.y - 30, gtRect.w + 60, gtRect.h + 60};
    const Image altPatch = generateRichTextureImage(gtRect.w, gtRect.h, 556677u);
    NccDetector det;
    det.setTemplate(templ);
    auto t0 = Clock::now();

    // 1. 连续 10 步外观平滑渐变（0.05 -> 0.50），验证在线更新维持高分
    int smoothUpdated = 0;
    double lastScore = 0.0, lastErr = 999.0;
    for (int step = 1; step <= 10; ++step) {
        Image frame = baseFrame;
        pasteImage(frame, blendPatches(templ, altPatch, step * 0.05), gtRect.x, gtRect.y);
        BBox best{};
        if (!pickBestCandidate(det.detect(frame, searchRegion), best)) break;
        lastScore = best.score;
        lastErr = centerErrorPx(best.rect, gtRect);
        if (det.updateTemplate(frame, best.rect, 0.15, 0.05)) ++smoothUpdated;
    }
    bool smoothOk = (smoothUpdated == 10 && lastErr <= 2.0 && lastScore >= 0.75);

    // 2. 三道防漂移护栏：贴边框、缩框（50%）、纯随机噪声块均必须返回 false
    bool edgeRej = !det.updateTemplate(baseFrame, Rect{2, gtRect.y, gtRect.w, gtRect.h}, 0.15, 0.05);
    bool shrinkRej = !det.updateTemplate(baseFrame, Rect{gtRect.x + 25, gtRect.y + 50, gtRect.w / 2, gtRect.h / 2}, 0.15, 0.05);
    Image noiseFrame = baseFrame;
    pasteImage(noiseFrame, makeNoisePatch(gtRect.w, gtRect.h, 20260505u), gtRect.x, gtRect.y);
    bool noiseRej = !det.updateTemplate(noiseFrame, gtRect, 0.15, 0.05);

    // 3. 验证 resetToInitTemplate() 可恢复对初始目标的高分匹配
    BBox beforeBest{}, afterBest{};
    pickBestCandidate(det.detect(baseFrame, searchRegion), beforeBest);
    bool hasReset = tryResetToInitTemplate(det);
    bool resetOk = true;
    if (hasReset) {
        bool ok = pickBestCandidate(det.detect(baseFrame, searchRegion), afterBest);
        resetOk = ok && centerErrorPx(afterBest.rect, gtRect) <= 2.0 &&
                  afterBest.score >= 0.98 && afterBest.score >= beforeBest.score - 1e-6;
    }

    bool pass = smoothOk && edgeRej && shrinkRej && noiseRej && resetOk;
    std::ostringstream extra;
    extra << "smooth=" << smoothUpdated << "/10(" << std::fixed << std::setprecision(3) << lastScore
          << "), guard=" << (edgeRej ? "E" : "x") << (shrinkRej ? "S" : "x") << (noiseRej ? "N" : "x")
          << ", reset=";
    if (hasReset) extra << afterBest.score;
    else extra << "SKIP";
    printResultLine("S5 (Update&Drift)", pass ? "PASS" : "FAIL", lastErr, smoothUpdated > 0,
                    hasReset ? afterBest.score : lastScore, elapsedMs(t0, Clock::now()), extra.str());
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
    // U2 (NMS): unit test on IoU & non-maximum suppression
    // -------------------------------------------------------------------------
    testNms() ? ++passCount : ++failCount;

    // -------------------------------------------------------------------------
    // U3 (Pyramid): unit test on downsample2x & buildPyramid
    // -------------------------------------------------------------------------
    testPyramid() ? ++passCount : ++failCount;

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

    // -------------------------------------------------------------------------
    // S3 (Color/Contrast Inversion): info only
    // -------------------------------------------------------------------------
    testColorInversion(baseFrame, templ, gtRect);

    // -------------------------------------------------------------------------
    // S4 (Small Vehicle Target): 28x18 multi-scale (0.8x~1.3x) + edge OOB
    // -------------------------------------------------------------------------
    testSmallVehicle(baseFrame) ? ++passCount : ++failCount;

    // -------------------------------------------------------------------------
    // S5 (Online Update & Drift Guard): smooth update, 3 guards, init reset
    // -------------------------------------------------------------------------
    testOnlineUpdateAndDriftGuard(baseFrame, templ, gtRect) ? ++passCount : ++failCount;

    std::cout << "\n=== Summary: " << passCount << " PASS, " << failCount << " FAIL (S1/S2/S3 informational only) ===\n";
    return (failCount == 0) ? 0 : 1;
}
