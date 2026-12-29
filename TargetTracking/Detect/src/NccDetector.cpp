#include "NccDetector.h"
#include "ImageOps.h"
#include "Image.h"
#include "Nms.h"

#include <algorithm>
#include <cmath>
#include<immintrin.h>

using namespace tt;

void NccDetector::setScoreThreshold(double threshold) {
    cfg_.scoreThreshold = std::clamp(threshold, -1.0, 1.0);
}

NccDetector::PreparedTemplate NccDetector::prepareTemplate(const Image& img, double scale) {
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

void NccDetector::setTemplate(const Image& templ) {
    rawTempl_ = {};
    prepared_ = {};
    coarseTemplates_.clear();
    coarseScales_.clear();
    pyramidLevels_ = 1;

    if (templ.width <= 0 || templ.height <= 0 ||
        templ.data.size() < static_cast<size_t>(templ.width) * static_cast<size_t>(templ.height)) {
        return;
    }

    rawTempl_ = templ;
    prepared_ = prepareTemplate(templ, 1.0);

    pyramidLevels_ = std::max(1,static_cast<int>(tt::detect::buildPyramid(templ, cfg_.maxPyramidLevels, cfg_.minTemplateDim).size()));

    for (double s = cfg_.minScale; s <= cfg_.maxScale + 1e-9; s += cfg_.coarseScaleStep) {
        int nw = static_cast<int>(std::round(templ.width * s));
        int nh = static_cast<int>(std::round(templ.height * s));
        if (nw < cfg_.minTemplateDim || nh < cfg_.minTemplateDim) continue;

        Image scaled = (nw == templ.width && nh == templ.height)? templ: tt::resizeBilinear(templ, nw, nh);
        std::vector<tt::Image> sPyr = tt::detect::buildPyramid(scaled, pyramidLevels_, 8);
        CoarseScaleEntry entry;
        entry.scale = s;
        for (size_t l = 0;l < sPyr.size();l++) {
            PreparedTemplate pt = prepareTemplate(sPyr[l], s);
            entry.levels.push_back(std::move(pt));
        }
        if (!entry.levels.empty() && entry.levels[0].devSq > 1e-9) {
            coarseScales_.push_back(std::move(entry));
        }
    }
}

std::vector<BBox> NccDetector::detect(const Image& frame, const Rect& searchRegion) {
    struct Candidate {
        BBox box;
        size_t scaleIdx;
    };

    if (coarseScales_.empty()) {
        return {};
    }
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return {};
    }

    Rect region = tt::detect::clampRect(searchRegion, frame.width, frame.height);
    if (region.w <= 0 || region.h <= 0) {
        return {};
    }

    // 全图搜索时零拷贝复用 frame，局部搜索时裁出小图 roi
    const bool isFullFrame = (region.x == 0 && region.y == 0 &&
        region.w == frame.width && region.h == frame.height);
    tt::Image cropped;
    const tt::Image& roi = isFullFrame ? frame : (cropped = tt::detect::cropImage(frame, region));

    std::vector<tt::Image> framePyr = tt::detect::buildPyramid(roi, pyramidLevels_, 1);
    if (framePyr.empty()) {
        return {};
    }
    int top = static_cast<int>(framePyr.size()) - 1;

    // 1. 顶层粗扫 + 选 Top-K
    tt::detect::IntegralImage integral;
    integral.build(framePyr[top]);
    if (integral.empty()) {
        return {};
    }

    double coarseThr = std::min(cfg_.scoreThreshold, 0.50);
    std::vector<Candidate> curCandidates;
    const Rect topRegion{ 0, 0, framePyr[top].width, framePyr[top].height };

    for (size_t i = 0; i < coarseScales_.size(); ++i) {
        if (static_cast<size_t>(top) >= coarseScales_[i].levels.size()) continue;
        std::vector<BBox> hits =
            matchSingleScale(framePyr[top], integral, coarseScales_[i].levels[top], topRegion, coarseThr);
        for (size_t j = 0; j < hits.size(); ++j) {
            curCandidates.push_back(Candidate{ hits[j], i });
        }
    }
    if (curCandidates.empty()) {
        return {};
    }

    std::sort(curCandidates.begin(), curCandidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    if (cfg_.topKCoarse > 0 && curCandidates.size() > static_cast<size_t>(cfg_.topKCoarse)) {
        curCandidates.resize(static_cast<size_t>(cfg_.topKCoarse));
    }

    // 2. 逐层向下 7x7 邻域精修（此时 top-1 -> 0 结束后，integral 正好是第 0 层积分图）
    const int r = cfg_.refineRadius;
    for (int lvl = top - 1; lvl >= 0; --lvl) {
        integral.build(framePyr[lvl]);
        if (integral.empty()) {
            return {};
        }

        std::vector<Candidate> nextCandidates;
        for (size_t cidx = 0; cidx < curCandidates.size(); ++cidx) {
            const Candidate& c = curCandidates[cidx];
            if (static_cast<size_t>(lvl) >= coarseScales_[c.scaleIdx].levels.size()) continue;

            const PreparedTemplate& pt = coarseScales_[c.scaleIdx].levels[lvl];
            int px = c.box.rect.x * 2;
            int py = c.box.rect.y * 2;
            Rect localRegion = tt::detect::clampRect(
                { px - r, py - r, pt.width + 2 * r, pt.height + 2 * r },
                framePyr[lvl].width, framePyr[lvl].height);

            std::vector<BBox> hits =
                matchSingleScale(framePyr[lvl], integral, pt, localRegion, coarseThr);
            if (hits.empty()) continue;

            BBox bestHit = hits[0];
            for (size_t k = 1; k < hits.size(); ++k) {
                if (hits[k].score > bestHit.score) bestHit = hits[k];
            }
            nextCandidates.push_back(Candidate{ bestHit, c.scaleIdx });
        }
        if (nextCandidates.empty()) {
            return {};
        }
        curCandidates = std::move(nextCandidates);
    }

    // 3. 底层细尺度精修（按中心对齐，步长 0.01）
    BBox bestBox = curCandidates[0].box;
    double bestScale = coarseScales_[curCandidates[0].scaleIdx].scale;
    for (size_t i = 1; i < curCandidates.size(); ++i) {
        if (curCandidates[i].box.score > bestBox.score) {
            bestBox = curCandidates[i].box;
            bestScale = coarseScales_[curCandidates[i].scaleIdx].scale;
        }
    }

    int cx = bestBox.rect.x + bestBox.rect.w / 2;
    int cy = bestBox.rect.y + bestBox.rect.h / 2;
    double halfSpan = std::max(0.0, cfg_.coarseScaleStep - cfg_.fineScaleStep);
    double sMin = std::max(cfg_.minScale, bestScale - halfSpan);
    double sMax = std::min(cfg_.maxScale, bestScale + halfSpan);

    const int pad = 6;
    std::vector<BBox> finalCandidates;
    for (double s = sMin; s <= sMax + 1e-9; s += cfg_.fineScaleStep) {
        int nw = static_cast<int>(std::round(rawTempl_.width * s));
        int nh = static_cast<int>(std::round(rawTempl_.height * s));
        if (nw < cfg_.minTemplateDim || nh < cfg_.minTemplateDim) continue;

        Image scaled = (nw == rawTempl_.width && nh == rawTempl_.height)
            ? rawTempl_
            : tt::resizeBilinear(rawTempl_, nw, nh);
        PreparedTemplate finePt = prepareTemplate(scaled, s);
        if (finePt.devSq <= 1e-9) continue;

        int fx = cx - nw / 2;
        int fy = cy - nh / 2;
        Rect fineRegion = tt::detect::clampRect(
            { fx - pad, fy - pad, nw + 2 * pad, nh + 2 * pad },
            framePyr[0].width, framePyr[0].height);

        std::vector<BBox> mss =
            matchSingleScale(framePyr[0], integral, finePt, fineRegion, cfg_.scoreThreshold);
        finalCandidates.insert(finalCandidates.end(), mss.begin(), mss.end());
    }

    // 4. 从 roi 局部坐标还原到整帧坐标，做最终 NMS
    for (size_t i = 0; i < finalCandidates.size(); ++i) {
        finalCandidates[i].rect.x += region.x;
        finalCandidates[i].rect.y += region.y;
    }

    return tt::detect::nms(std::move(finalCandidates), cfg_.nmsIoU);
}

int64_t NccDetector::dotProductRow(const unsigned char* a, const unsigned char* b, int len) {
    if (len <= 0 || !a || !b) return 0;
    int k = 0;
    int64_t product = 0;

#ifdef __AVX2__
    int32_t lanes[8];
    __m256i acc = _mm256_setzero_si256();
    for (;k + 16 <= len;k += 16) {
        __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
        __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k)));
        __m256i prod = _mm256_madd_epi16(va, vb);
        acc = _mm256_add_epi32(acc, prod);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
    for (int i = 0;i < 8;i++)product += lanes[i];
#endif

    for (;k < len;k++)product += a[k] * b[k];
    return product;
}

double NccDetector::nccAt(const Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    int x, int y) const {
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

    int64_t dot = 0;
    for (int k = 0; k < pt.height; ++k) {
        const unsigned char* fRow =
            &frame.data[static_cast<size_t>(y + k) * static_cast<size_t>(frame.width) + static_cast<size_t>(x)];
        const unsigned char* tRow =
            &pt.templ.data[static_cast<size_t>(k) * static_cast<size_t>(pt.width)];
        dot += dotProductRow(fRow, tRow, pt.width);
    }

    double num = static_cast<double>(dot) - (static_cast<double>(pt.sum) * sumI) / n;
    double denom = std::sqrt(pt.devSq * wDevSq);
    if (denom <= 1e-9) {
        return 0.0;
    }
    return std::clamp(num / denom, -1.0, 1.0);
}

bool NccDetector::isLocalMax(const std::vector<double>& scores,
    int sw, int sh, int i, int j, double s) const {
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

std::vector<BBox> NccDetector::matchSingleScale(const Image& frame,
    const tt::detect::IntegralImage& integral,
    const PreparedTemplate& pt,
    const Rect& region,
    double threshold) const {
    std::vector<BBox> result;
    if (pt.width <= 0 || pt.height <= 0 || pt.devSq <= 1e-9) {
        return result;
    }
    int sw = region.w - pt.width + 1;
    int sh = region.h - pt.height + 1;
    if (sw <= 0 || sh <= 0) {
        return result;
    }

    std::vector<double> scores(static_cast<size_t>(sw) * static_cast<size_t>(sh), -2.0);
    for (int j = 0; j < sh; ++j) {
        for (int i = 0; i < sw; ++i) {
            scores[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] =
                nccAt(frame, integral, pt, region.x + i, region.y + j);
        }
    }

    for (int j = 0; j < sh; ++j) {
        for (int i = 0; i < sw; ++i) {
            double s = scores[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)];
            if (s >= threshold && isLocalMax(scores, sw, sh, i, j, s)) {
                BBox box;
                box.rect = { region.x + i, region.y + j, pt.width, pt.height };
                box.score = s;
                result.push_back(box);
            }
        }
    }
    return tt::detect::nms(std::move(result), cfg_.nmsIoU);
}
