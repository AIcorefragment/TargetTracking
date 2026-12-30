#pragma once

#include "NccDetector.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace tt {
namespace detail {

inline PreparedTemplate prepareTemplate(const tt::Image& img, double scale) {
    if (img.width <= 0 || img.height <= 0 ||
        img.data.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) ||
        scale <= 0.0) {
        return {};
    }

    PreparedTemplate pt;
    pt.width = img.width;
    pt.height = img.height;
    pt.templ = img;
    pt.scale = scale;

    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            int64_t v = img.at(x, y);
            pt.sum += v;
            pt.sqSum += v * v;
        }
    }

    double n = static_cast<double>(img.width) * static_cast<double>(img.height);
    double sumD = static_cast<double>(pt.sum);
    double devSq = static_cast<double>(pt.sqSum) - (sumD * sumD) / n;
    pt.devSq = (devSq > 1e-9) ? devSq : 0.0;
    return pt;
}

inline int64_t dotProductRow(const unsigned char* a, const unsigned char* b, int len) {
    if (len <= 0 || !a || !b) return 0;
    int k = 0;
    int64_t product = 0;

#ifdef __AVX2__
    if (len >= 16) {
        int32_t lanes[8];
        __m256i acc = _mm256_setzero_si256();
        for (; k + 16 <= len; k += 16) {
            __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
            __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
        for (int i = 0; i < 8; ++i) product += lanes[i];
    }
#endif

    for (; k < len; ++k) product += static_cast<int64_t>(a[k]) * static_cast<int64_t>(b[k]);
    return product;
}

// 整块二维点积：跨行累加 AVX2/SSE 寄存器，显著减少每行水平归约开销
inline int64_t dotProductPatch(const unsigned char* framePtr, int frameStride,
                               const unsigned char* templPtr, int w, int h) {
    int64_t total = 0;
#ifdef __AVX2__
    int32_t lanes256[8];
    int32_t lanes128[4];
    __m256i acc256 = _mm256_setzero_si256();
    __m128i acc128 = _mm_setzero_si128();
    const int flushEvery = std::max(1, 8192 / std::max(1, (w + 15) / 16));
    int rowsInAcc = 0;

    for (int r = 0; r < h; ++r) {
        const unsigned char* a = framePtr + static_cast<size_t>(r) * static_cast<size_t>(frameStride);
        const unsigned char* b = templPtr + static_cast<size_t>(r) * static_cast<size_t>(w);
        int k = 0;
        for (; k + 16 <= w; k += 16) {
            __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
            __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k)));
            acc256 = _mm256_add_epi32(acc256, _mm256_madd_epi16(va, vb));
        }
        if (k + 8 <= w) {
            __m128i va8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + k)));
            __m128i vb8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + k)));
            acc128 = _mm_add_epi32(acc128, _mm_madd_epi16(va8, vb8));
            k += 8;
        }
        for (; k < w; ++k) {
            total += static_cast<int64_t>(a[k]) * static_cast<int64_t>(b[k]);
        }
        if (++rowsInAcc >= flushEvery) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes256), acc256);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(lanes128), acc128);
            for (int i = 0; i < 8; ++i) total += lanes256[i];
            for (int i = 0; i < 4; ++i) total += lanes128[i];
            acc256 = _mm256_setzero_si256();
            acc128 = _mm_setzero_si128();
            rowsInAcc = 0;
        }
    }
    if (rowsInAcc > 0) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes256), acc256);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(lanes128), acc128);
        for (int i = 0; i < 8; ++i) total += lanes256[i];
        for (int i = 0; i < 4; ++i) total += lanes128[i];
    }
#else
    for (int r = 0; r < h; ++r) {
        const unsigned char* a = framePtr + static_cast<size_t>(r) * static_cast<size_t>(frameStride);
        const unsigned char* b = templPtr + static_cast<size_t>(r) * static_cast<size_t>(w);
        for (int k = 0; k < w; ++k) {
            total += static_cast<int64_t>(a[k]) * static_cast<int64_t>(b[k]);
        }
    }
#endif
    return total;
}

// 计算两张同尺寸图像的 ZNCC，并通过 valid 标志反馈双方方差是否有效
inline double znccPatch(const tt::Image& a, const tt::Image& b, bool* valid = nullptr) {
    if (valid) *valid = false;
    if (a.width <= 0 || a.height <= 0 || a.width != b.width || a.height != b.height) {
        return 0.0;
    }
    const size_t total = static_cast<size_t>(a.width) * static_cast<size_t>(a.height);
    if (a.data.size() < total || b.data.size() < total) {
        return 0.0;
    }

    int64_t sumA = 0, sqA = 0, sumB = 0, sqB = 0;
    for (size_t i = 0; i < total; ++i) {
        int64_t va = a.data[i];
        int64_t vb = b.data[i];
        sumA += va;
        sqA += va * va;
        sumB += vb;
        sqB += vb * vb;
    }

    double n = static_cast<double>(total);
    double devA = static_cast<double>(sqA) - (static_cast<double>(sumA) * static_cast<double>(sumA)) / n;
    double devB = static_cast<double>(sqB) - (static_cast<double>(sumB) * static_cast<double>(sumB)) / n;
    if (devA <= 1e-9 || devB <= 1e-9) {
        return 0.0;
    }

    int64_t dot = dotProductPatch(a.data.data(), a.width, b.data.data(), a.width, a.height);
    double num = static_cast<double>(dot) - (static_cast<double>(sumA) * static_cast<double>(sumB)) / n;
    double denom = std::sqrt(devA * devB);
    if (denom <= 1e-9) {
        return 0.0;
    }
    if (valid) *valid = true;
    return std::clamp(num / denom, -1.0, 1.0);
}

// 灰度与梯度双特征融合，兼顾常规纹理与变色/阴影场景
inline double fuseGrayGrad(double sGray, double sGrad, bool gradValid) {
    if (!gradValid) {
        return sGray;
    }
    double blendNormal = 0.65 * sGray + 0.35 * sGrad;
    double blendEdge = 0.25 * std::max(0.0, sGray) + 0.75 * sGrad;
    return std::max(blendNormal, blendEdge);
}

inline double nccAt(const tt::Image& frame,
                    const tt::detect::IntegralImage& integral,
                    const PreparedTemplate& pt,
                    int x, int y) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return 0.0;
    }
    if (pt.width <= 0 || pt.height <= 0 || pt.devSq <= 1e-9 ||
        pt.templ.data.size() < static_cast<size_t>(pt.width) * static_cast<size_t>(pt.height)) {
        return 0.0;
    }
    if (x < 0 || y < 0 || x + pt.width > frame.width || y + pt.height > frame.height) {
        return 0.0;
    }

    double n = static_cast<double>(pt.width) * static_cast<double>(pt.height);
    double sumI = static_cast<double>(integral.rectSum(x, y, pt.width, pt.height));
    double sqSumI = static_cast<double>(integral.rectSqSum(x, y, pt.width, pt.height));
    double wDevSq = sqSumI - (sumI * sumI) / n;
    if (wDevSq <= 1e-9) {
        return 0.0;
    }

    const unsigned char* framePtr =
        &frame.data[static_cast<size_t>(y) * static_cast<size_t>(frame.width) + static_cast<size_t>(x)];
    int64_t dot = dotProductPatch(framePtr, frame.width, pt.templ.data.data(), pt.width, pt.height);

    double num = static_cast<double>(dot) - (static_cast<double>(pt.sum) * sumI) / n;
    double denom = std::sqrt(pt.devSq * wDevSq);
    if (denom <= 1e-9) {
        return 0.0;
    }
    return std::clamp(num / denom, -1.0, 1.0);
}

// 2x2 分块截断 NCC：大目标扔掉最低分 1 块抗局部遮挡，小目标自动退回 1x1 整体 NCC
inline double nccPartTrimmed(const tt::Image& frame,
                             const tt::detect::IntegralImage& integral,
                             const PreparedTemplate& pt,
                             int x, int y) {
    if (pt.width < 32 || pt.height < 32) {
        return nccAt(frame, integral, pt, x, y);
    }
    if (x < 0 || y < 0 || x + pt.width > frame.width || y + pt.height > frame.height) {
        return 0.0;
    }

    const int hw = pt.width / 2;
    const int hh = pt.height / 2;
    const tt::Rect parts[4] = {
        { 0,  0,  hw,            hh },
        { hw, 0,  pt.width - hw, hh },
        { 0,  hh, hw,            pt.height - hh },
        { hw, hh, pt.width - hw, pt.height - hh }
    };

    double sumScore = 0.0;
    double minScore = 2.0;
    for (int p = 0; p < 4; ++p) {
        const tt::Rect& q = parts[p];
        double qn = static_cast<double>(q.w) * static_cast<double>(q.h);
        double sumI = static_cast<double>(integral.rectSum(x + q.x, y + q.y, q.w, q.h));
        double sqSumI = static_cast<double>(integral.rectSqSum(x + q.x, y + q.y, q.w, q.h));
        double wDevSq = sqSumI - (sumI * sumI) / qn;
        double score = 0.0;

        if (wDevSq > 1e-9) {
            int64_t sumT = 0, sqSumT = 0, dot = 0;
            for (int r = 0; r < q.h; ++r) {
                const unsigned char* tRow = &pt.templ.data[static_cast<size_t>(q.y + r) * pt.width + q.x];
                const unsigned char* fRow = &frame.data[static_cast<size_t>(y + q.y + r) * frame.width + (x + q.x)];
                dot += dotProductRow(fRow, tRow, q.w);
                for (int c = 0; c < q.w; ++c) {
                    int64_t tv = tRow[c];
                    sumT += tv;
                    sqSumT += tv * tv;
                }
            }
            double tDevSq = static_cast<double>(sqSumT) - (static_cast<double>(sumT) * static_cast<double>(sumT)) / qn;
            if (tDevSq > 1e-9) {
                double num = static_cast<double>(dot) - (static_cast<double>(sumT) * sumI) / qn;
                score = std::clamp(num / std::sqrt(tDevSq * wDevSq), -1.0, 1.0);
            }
        }
        sumScore += score;
        if (score < minScore) minScore = score;
    }
    return (sumScore - minScore) / 3.0;
}

// 对底层候选框做灰度+梯度融合及 2x2 分块截断重打分
inline double rescoreCandidate(const tt::Image& frame,
                               const tt::detect::IntegralImage& integral,
                               const PreparedTemplate& pt,
                               const tt::Image& templGrad,
                               int x, int y, double sGray) {
    tt::Image winPatch = tt::detect::cropImage(frame, { x, y, pt.width, pt.height });
    tt::Image winGrad = tt::detect::computeGradMag(winPatch);
    bool gradValid = false;
    double sGrad = znccPatch(templGrad, winGrad, &gradValid);

    double fused = fuseGrayGrad(sGray, sGrad, gradValid);

    if (pt.width >= 32 && pt.height >= 32 && fused >= 0.15 && fused < 0.90) {
        double partScore = nccPartTrimmed(frame, integral, pt, x, y);
        if (fused >= 0.25 || partScore >= 0.60) {
            fused = std::max(fused, 0.25 * fused + 0.75 * partScore);
        }
    }
    return fused;
}

inline bool isLocalMax(const std::vector<double>& scores,
                       int sw, int sh, int i, int j, double s) {
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = j + dy;
        if (ny < 0 || ny >= sh) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = i + dx;
            if (nx < 0 || nx >= sw) continue;
            if (dx == 0 && dy == 0) continue;
            if (scores[static_cast<size_t>(ny) * static_cast<size_t>(sw) + static_cast<size_t>(nx)] > s) {
                return false;
            }
        }
    }
    return true;
}

inline std::vector<tt::BBox> matchSingleScale(const tt::Image& frame,
                                              const tt::detect::IntegralImage& integral,
                                              const PreparedTemplate& pt,
                                              const tt::Rect& region,
                                              double threshold,
                                              int stride,
                                              double nmsIoU,
                                              std::vector<double>& scoresBuf) {
    std::vector<tt::BBox> result;
    if (pt.width <= 0 || pt.height <= 0 || pt.devSq <= 1e-9) {
        return result;
    }
    int step = std::max(1, stride);
    int sw = region.w - pt.width + 1;
    int sh = region.h - pt.height + 1;
    if (sw <= 0 || sh <= 0) {
        return result;
    }

    int gw = (sw + step - 1) / step;
    int gh = (sh + step - 1) / step;
    scoresBuf.assign(static_cast<size_t>(gw) * static_cast<size_t>(gh), -2.0);
    for (int gj = 0; gj < gh; ++gj) {
        int y = region.y + gj * step;
        for (int gi = 0; gi < gw; ++gi) {
            int x = region.x + gi * step;
            scoresBuf[static_cast<size_t>(gj) * static_cast<size_t>(gw) + static_cast<size_t>(gi)] =
                nccAt(frame, integral, pt, x, y);
        }
    }

    for (int gj = 0; gj < gh; ++gj) {
        for (int gi = 0; gi < gw; ++gi) {
            double s = scoresBuf[static_cast<size_t>(gj) * static_cast<size_t>(gw) + static_cast<size_t>(gi)];
            if (s >= threshold && isLocalMax(scoresBuf, gw, gh, gi, gj, s)) {
                tt::BBox box;
                box.rect = { region.x + gi * step, region.y + gj * step, pt.width, pt.height };
                box.score = s;
                result.push_back(box);
            }
        }
    }
    return tt::detect::nms(std::move(result), nmsIoU);
}

// 在局部窗口上用内缩 2px 梯度模板做匹配（避免目标外边界反色阶跃干扰）
inline std::vector<tt::BBox> matchGradLocal(const tt::Image& frame,
                                            const tt::Image& templGrad,
                                            const tt::Rect& region,
                                            double scale,
                                            double threshold,
                                            double nmsIoU,
                                            tt::detect::IntegralImage& gradIntegral,
                                            std::vector<double>& scoresBuf) {
    const int tw = templGrad.width;
    const int th = templGrad.height;
    tt::Image localGrad = tt::detect::computeGradMag(tt::detect::cropImage(frame, region));
    int inset = (tw >= 12 && th >= 12) ? 2 : 0;
    tt::Image innerTGrad = (inset > 0)
        ? tt::detect::cropImage(templGrad, { inset, inset, tw - 2 * inset, th - 2 * inset })
        : templGrad;
    PreparedTemplate gradPt = prepareTemplate(innerTGrad, scale);
    gradIntegral.build(localGrad);
    if (gradIntegral.empty() || gradPt.devSq <= 1e-9) return {};

    std::vector<tt::BBox> hits = matchSingleScale(localGrad, gradIntegral, gradPt,
        { 0, 0, localGrad.width, localGrad.height }, threshold, 1, nmsIoU, scoresBuf);
    for (auto& h : hits) {
        h.rect.x = std::clamp(h.rect.x + region.x - inset, 0, std::max(0, frame.width - tw));
        h.rect.y = std::clamp(h.rect.y + region.y - inset, 0, std::max(0, frame.height - th));
        h.rect.w = tw;
        h.rect.h = th;
    }
    return hits;
}

// 顶层粗扫跨尺度空间去重并截取 Top-K 候选
inline std::vector<Candidate> filterCoarseCandidates(std::vector<Candidate> cands,
                                                     double iouThr,
                                                     int topKCoarse) {
    std::sort(cands.begin(), cands.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });

    std::vector<Candidate> filtered;
    filtered.reserve(cands.size());
    for (const auto& c : cands) {
        bool overlap = false;
        for (const auto& kept : filtered) {
            if (tt::detect::computeIoU(c.box.rect, kept.box.rect) > iouThr) {
                overlap = true;
                break;
            }
        }
        if (!overlap) {
            filtered.push_back(c);
            if (topKCoarse > 0 && filtered.size() >= static_cast<size_t>(topKCoarse)) {
                break;
            }
        }
    }
    return filtered;
}

inline void buildCoarseScales(const tt::Image& rawTempl,
                              const NccDetector::Config& cfg,
                              int& pyramidLevels,
                              std::vector<CoarseScaleEntry>& coarseScales) {
    int minNw = std::max(cfg.minTemplateDim, static_cast<int>(std::round(rawTempl.width * cfg.minScale)));
    int minNh = std::max(cfg.minTemplateDim, static_cast<int>(std::round(rawTempl.height * cfg.minScale)));
    int levels = 1;
    int cw = minNw, ch = minNh;
    while (levels < cfg.maxPyramidLevels && (cw / 2) >= 8 && (ch / 2) >= 8) {
        cw /= 2;
        ch /= 2;
        ++levels;
    }
    pyramidLevels = levels;

    std::vector<double> scales;
    if (std::min(rawTempl.width, rawTempl.height) >= 36) {
        if (0.35 < cfg.minScale - 1e-9) scales.push_back(0.35);
        if (0.42 < cfg.minScale - 1e-9) scales.push_back(0.42);
    }
    for (double s = cfg.minScale; s <= cfg.maxScale + 1e-9; s += cfg.coarseScaleStep) {
        scales.push_back(s);
    }

    for (double s : scales) {
        int nw = static_cast<int>(std::round(rawTempl.width * s));
        int nh = static_cast<int>(std::round(rawTempl.height * s));
        if (nw < cfg.minTemplateDim || nh < cfg.minTemplateDim) continue;

        const bool isExtraLow = (s < cfg.minScale - 1e-9);
        const int minPyrDim = isExtraLow ? 4 : 8;
        tt::Image scaled = (nw == rawTempl.width && nh == rawTempl.height)
            ? rawTempl : tt::resizeBilinear(rawTempl, nw, nh);
        std::vector<tt::Image> sPyr = tt::detect::buildPyramid(scaled, pyramidLevels, minPyrDim);
        if (static_cast<int>(sPyr.size()) < pyramidLevels) continue;
        CoarseScaleEntry entry;
        entry.scale = s;
        for (int l = 0; l < pyramidLevels; ++l) {
            entry.levels.push_back(prepareTemplate(sPyr[static_cast<size_t>(l)], s));
        }
        tt::Image topG = tt::detect::computeGradMag(sPyr.back());
        int inset = (topG.width >= 12 && topG.height >= 12) ? 2 : 0;
        tt::Image innerTopG = (inset > 0)
            ? tt::detect::cropImage(topG, { inset, inset, topG.width - 2 * inset, topG.height - 2 * inset })
            : std::move(topG);
        entry.topGrad = prepareTemplate(innerTopG, s);
        if (!entry.levels.empty() && entry.levels[0].devSq > 1e-9) {
            coarseScales.push_back(std::move(entry));
        }
    }
}

// 顶层纯灰度粗扫：大搜索区启用步长 2 提速，保证全图重检耗时 < 50ms
inline std::vector<Candidate> coarseScanTop(const tt::Image& topImg,
                                            const std::vector<CoarseScaleEntry>& coarseScales,
                                            int pyramidLevels,
                                            const NccDetector::Config& cfg,
                                            double coarseThr,
                                            bool largeRoi,
                                            bool isFullFrame,
                                            tt::detect::IntegralImage& integral,
                                            std::vector<double>& scoresBuf) {
    integral.build(topImg);
    if (integral.empty()) return {};

    const int top = pyramidLevels - 1;
    const tt::Rect topRegion{ 0, 0, topImg.width, topImg.height };
    std::vector<Candidate> cands;
    for (size_t i = 0; i < coarseScales.size(); ++i) {
        const double sc = coarseScales[i].scale;
        const bool isExtraLow = (sc < cfg.minScale - 1e-9);
        if (!isFullFrame && isExtraLow) continue;
        if (static_cast<size_t>(top) >= coarseScales[i].levels.size()) continue;
        const PreparedTemplate& pt = coarseScales[i].levels[top];
        if (pt.width > topImg.width || pt.height > topImg.height) continue;
        int stride = 1;
        if (largeRoi && isExtraLow && static_cast<int64_t>(topImg.width) * topImg.height >= 30000) {
            stride = 3;
        } else if (largeRoi && pt.width >= 12 && pt.height >= 12) {
            stride = 2;
        }
        std::vector<tt::BBox> hits = matchSingleScale(
            topImg, integral, pt, topRegion, coarseThr, stride, cfg.nmsIoU, scoresBuf);
        for (const auto& h : hits) {
            cands.push_back(Candidate{ h, i, false, false });
        }
    }
    return filterCoarseCandidates(std::move(cands), 0.75, cfg.topKCoarse);
}

// 顶层梯度幅值兜底粗扫：仅在灰度粗扫失利或局部低分时触发，应对反色/强变色目标
inline std::vector<Candidate> coarseScanTopGrad(const tt::Image& topImg,
                                                const std::vector<CoarseScaleEntry>& coarseScales,
                                                int pyramidLevels,
                                                const NccDetector::Config& cfg,
                                                bool largeRoi,
                                                bool isFullFrame,
                                                tt::detect::IntegralImage& gradIntegral,
                                                std::vector<double>& scoresBuf) {
    tt::Image topGradImg = tt::detect::computeGradMag(topImg);
    gradIntegral.build(topGradImg);
    if (gradIntegral.empty()) return {};

    const int top = pyramidLevels - 1;
    const tt::Rect topRegion{ 0, 0, topImg.width, topImg.height };
    const double gradThr = std::max(0.55, cfg.scoreThreshold);
    std::vector<Candidate> cands;

    for (size_t i = 0; i < coarseScales.size(); ++i) {
        const double sc = coarseScales[i].scale;
        const bool isExtraLow = (sc < cfg.minScale - 1e-9);
        if (!isFullFrame && isExtraLow) continue;
        const PreparedTemplate& gpt = coarseScales[i].topGrad;
        if (gpt.devSq <= 1e-9 || static_cast<size_t>(top) >= coarseScales[i].levels.size()) continue;
        const PreparedTemplate& origPt = coarseScales[i].levels[top];
        if (origPt.width > topImg.width || origPt.height > topImg.height) continue;
        int inset = (origPt.width - gpt.width) / 2;
        const bool stride2 = largeRoi &&
            ((gpt.width >= 12 && gpt.height >= 12) ||
             (isExtraLow && static_cast<int64_t>(topImg.width) * topImg.height >= 30000));
        int stride = stride2 ? 2 : 1;
        std::vector<tt::BBox> hits = matchSingleScale(
            topGradImg, gradIntegral, gpt, topRegion, gradThr, stride, cfg.nmsIoU, scoresBuf);
        for (auto& h : hits) {
            h.rect.x = std::clamp(h.rect.x - inset, 0, std::max(0, topImg.width - origPt.width));
            h.rect.y = std::clamp(h.rect.y - inset, 0, std::max(0, topImg.height - origPt.height));
            h.rect.w = origPt.width;
            h.rect.h = origPt.height;
            cands.push_back(Candidate{ h, i, true, false });
        }
    }
    std::sort(cands.begin(), cands.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    if (cfg.topKCoarse > 0 && cands.size() > static_cast<size_t>(cfg.topKCoarse)) {
        cands.resize(static_cast<size_t>(cfg.topKCoarse));
    }
    return cands;
}

// 局部 2x2 分块截断兜底搜索：应对严重局部遮挡导致全局 1x1 灰度分跌破粗扫门限的场景
inline std::vector<Candidate> searchPartFallback(const std::vector<tt::Image>& framePyr,
                                                 const tt::Image& rawTempl,
                                                 const std::vector<CoarseScaleEntry>& coarseScales,
                                                 const NccDetector::Config& cfg,
                                                 tt::detect::IntegralImage& integral) {
    if (framePyr.empty() || rawTempl.width < 32 || rawTempl.height < 32) return {};
    size_t baseIdx = 0;
    double bestDiff = 1e9;
    for (size_t i = 0; i < coarseScales.size(); ++i) {
        double d = std::abs(coarseScales[i].scale - 1.0);
        if (d < bestDiff) { bestDiff = d; baseIdx = i; }
    }
    const int lvl = (framePyr.size() >= 2 && coarseScales[baseIdx].levels.size() >= 2 &&
                     coarseScales[baseIdx].levels[1].width >= 32 &&
                     coarseScales[baseIdx].levels[1].height >= 32) ? 1 : 0;
    const PreparedTemplate& ptLvl = coarseScales[baseIdx].levels[static_cast<size_t>(lvl)];
    const tt::Image& imgLvl = framePyr[static_cast<size_t>(lvl)];
    if (imgLvl.width < ptLvl.width || imgLvl.height < ptLvl.height) return {};

    tt::detect::IntegralImage lvlInt;
    lvlInt.build(imgLvl);
    if (lvlInt.empty()) return {};
    double bestPart = 0.60;
    int bx = -1, by = -1;
    for (int y = 0; y <= imgLvl.height - ptLvl.height; y += 2) {
        for (int x = 0; x <= imgLvl.width - ptLvl.width; x += 2) {
            double ps = nccPartTrimmed(imgLvl, lvlInt, ptLvl, x, y);
            if (ps > bestPart) { bestPart = ps; bx = x; by = y; }
        }
    }
    if (bx < 0) return {};

    const PreparedTemplate& pt0 = coarseScales[baseIdx].levels[0];
    integral.build(framePyr[0]);
    if (integral.empty()) return {};
    int cx0 = (lvl == 1) ? bx * 2 : bx;
    int cy0 = (lvl == 1) ? by * 2 : by;
    int rx0 = std::max(0, cx0 - 3), ry0 = std::max(0, cy0 - 3);
    int rx1 = std::min(framePyr[0].width - pt0.width, cx0 + 3);
    int ry1 = std::min(framePyr[0].height - pt0.height, cy0 + 3);
    double bestP0 = -2.0;
    int fx = cx0, fy = cy0;
    for (int y = ry0; y <= ry1; ++y) {
        for (int x = rx0; x <= rx1; ++x) {
            double ps = nccPartTrimmed(framePyr[0], integral, pt0, x, y);
            if (ps > bestP0) { bestP0 = ps; fx = x; fy = y; }
        }
    }
    double sGray = nccAt(framePyr[0], integral, pt0, fx, fy);
    double score = rescoreCandidate(framePyr[0], integral, pt0, tt::detect::computeGradMag(pt0.templ), fx, fy, sGray);
    if (score < cfg.scoreThreshold) return {};
    return { Candidate{ tt::BBox{ { fx, fy, pt0.width, pt0.height }, score }, baseIdx, false, true } };
}

// 逐层向下 7x7 邻域精修，并在第 0 层对候选做双特征+分块重打分选出最优粗尺度
inline std::vector<Candidate> refinePyramid(const std::vector<tt::Image>& framePyr,
                                            std::vector<Candidate> curCandidates,
                                            const std::vector<CoarseScaleEntry>& coarseScales,
                                            const NccDetector::Config& cfg,
                                            double coarseThr,
                                            bool largeRoi,
                                            tt::detect::IntegralImage& integral,
                                            tt::detect::IntegralImage& gradIntegral,
                                            std::vector<double>& scoresBuf) {
    const int top = static_cast<int>(framePyr.size()) - 1;
    for (int lvl = top - 1; lvl >= 0; --lvl) {
        integral.build(framePyr[lvl]);
        if (integral.empty()) return {};

        const int r = (lvl == top - 1 && largeRoi) ? std::max(cfg.refineRadius, 4) : cfg.refineRadius;
        std::vector<Candidate> nextCandidates;
        for (const auto& c : curCandidates) {
            if (static_cast<size_t>(lvl) >= coarseScales[c.scaleIdx].levels.size()) continue;
            const PreparedTemplate& pt = coarseScales[c.scaleIdx].levels[lvl];
            tt::Rect localRegion = tt::detect::clampRect(
                { c.box.rect.x * 2 - r, c.box.rect.y * 2 - r, pt.width + 2 * r, pt.height + 2 * r },
                framePyr[lvl].width, framePyr[lvl].height);

            std::vector<tt::BBox> hits = !c.fromGrad
                ? matchSingleScale(framePyr[lvl], integral, pt, localRegion, coarseThr, 1, cfg.nmsIoU, scoresBuf)
                : matchGradLocal(framePyr[lvl], tt::detect::computeGradMag(pt.templ),
                    localRegion, pt.scale, std::max(0.45, cfg.scoreThreshold), cfg.nmsIoU, gradIntegral, scoresBuf);
            if (hits.empty()) continue;
            tt::BBox bestHit = *std::max_element(hits.begin(), hits.end(),
                [](const tt::BBox& a, const tt::BBox& b) { return a.score < b.score; });
            nextCandidates.push_back(Candidate{ bestHit, c.scaleIdx, c.fromGrad, c.fromPart });
        }
        if (nextCandidates.empty()) return {};
        curCandidates = std::move(nextCandidates);
    }

    double bestRawGray = -2.0;
    size_t bestRawIdx = 0;
    for (size_t i = 0; i < curCandidates.size(); ++i) {
        if (!curCandidates[i].fromGrad && curCandidates[i].box.score > bestRawGray) {
            bestRawGray = curCandidates[i].box.score;
            bestRawIdx = i;
        }
    }
    for (size_t i = 0; i < curCandidates.size(); ++i) {
        if (bestRawGray >= 0.95 && i != bestRawIdx) continue;
        auto& c = curCandidates[i];
        const PreparedTemplate& pt = coarseScales[c.scaleIdx].levels[0];
        double sGray = nccAt(framePyr[0], integral, pt, c.box.rect.x, c.box.rect.y);
        tt::Image templGrad = tt::detect::computeGradMag(pt.templ);
        c.box.score = rescoreCandidate(framePyr[0], integral, pt, templGrad, c.box.rect.x, c.box.rect.y, sGray);
    }
    return curCandidates;
}

// 底层细尺度精修（步长 0.01），对最终候选做灰度+梯度融合及 2x2 分块截断重打分
inline std::vector<tt::BBox> refineFineScales(const tt::Image& baseImg,
                                              const Candidate& bestCand,
                                              const tt::Image& rawTempl,
                                              const std::vector<CoarseScaleEntry>& coarseScales,
                                              const NccDetector::Config& cfg,
                                              bool largeRoi,
                                              const tt::detect::IntegralImage& integral,
                                              tt::detect::IntegralImage& gradIntegral,
                                              std::vector<double>& scoresBuf) {
    const int cx = bestCand.box.rect.x + bestCand.box.rect.w / 2;
    const int cy = bestCand.box.rect.y + bestCand.box.rect.h / 2;
    const double bestScale = coarseScales[bestCand.scaleIdx].scale;
    const double halfSpan = largeRoi
        ? std::max(0.0, cfg.coarseScaleStep)
        : std::max(0.0, cfg.coarseScaleStep - cfg.fineScaleStep);
    const double minAllowedScale = (bestScale < cfg.minScale)
        ? std::max(0.30, bestScale - halfSpan)
        : cfg.minScale;
    const double sMin = std::max(minAllowedScale, bestScale - halfSpan);
    const double sMax = std::min(cfg.maxScale, bestScale + halfSpan);
    const double preThr = std::min(cfg.scoreThreshold, 0.30);
    const int pad = 6;

    std::vector<tt::BBox> finalCandidates;
    for (double s = sMin; s <= sMax + 1e-9; s += cfg.fineScaleStep) {
        int nw = static_cast<int>(std::round(rawTempl.width * s));
        int nh = static_cast<int>(std::round(rawTempl.height * s));
        if (nw < cfg.minTemplateDim || nh < cfg.minTemplateDim) continue;

        tt::Image scaled = (nw == rawTempl.width && nh == rawTempl.height)
            ? rawTempl : tt::resizeBilinear(rawTempl, nw, nh);
        PreparedTemplate finePt = prepareTemplate(scaled, s);
        if (finePt.devSq <= 1e-9) continue;

        tt::Rect fineRegion = tt::detect::clampRect(
            { cx - nw / 2 - pad, cy - nh / 2 - pad, nw + 2 * pad, nh + 2 * pad },
            baseImg.width, baseImg.height);

        tt::Image templGrad;
        std::vector<tt::BBox> mss;
        if (bestCand.fromGrad) {
            templGrad = tt::detect::computeGradMag(scaled);
            mss = matchGradLocal(baseImg, templGrad, fineRegion, s,
                std::max(0.45, cfg.scoreThreshold), cfg.nmsIoU, gradIntegral, scoresBuf);
        } else if (bestCand.fromPart) {
            int fx0 = std::clamp(cx - nw / 2, 0, std::max(0, baseImg.width - nw));
            int fy0 = std::clamp(cy - nh / 2, 0, std::max(0, baseImg.height - nh));
            if (fx0 + nw <= baseImg.width && fy0 + nh <= baseImg.height) {
                mss.push_back(tt::BBox{ { fx0, fy0, nw, nh }, nccAt(baseImg, integral, finePt, fx0, fy0) });
            }
        } else {
            mss = matchSingleScale(baseImg, integral, finePt, fineRegion, preThr, 1, cfg.nmsIoU, scoresBuf);
        }
        if (mss.empty()) continue;

        for (auto& b : mss) {
            double sGray = bestCand.fromGrad
                ? nccAt(baseImg, integral, finePt, b.rect.x, b.rect.y) : b.score;
            if (!bestCand.fromGrad && !bestCand.fromPart && sGray >= 0.96) {
                b.score = sGray;
            } else {
                if (templGrad.data.empty()) templGrad = tt::detect::computeGradMag(scaled);
                b.score = rescoreCandidate(baseImg, integral, finePt, templGrad, b.rect.x, b.rect.y, sGray);
            }
            if (b.score >= cfg.scoreThreshold) {
                finalCandidates.push_back(b);
            }
        }
    }
    return finalCandidates;
}

} // namespace detail
} // namespace tt
