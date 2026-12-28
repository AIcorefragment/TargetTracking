#include "NccDetector.h"
#include "ImageOps.h"
#include<algorithm>
#include <cmath>

using namespace tt;

void NccDetector::setScoreThreshold(double threshold) {
    cfg_.scoreThreshold = std::clamp(threshold,-1.0,1.0);
}

/* 接收处理参考图 */
void NccDetector::setTemplate(const Image& templ) {
    if (templ.data.size() < (size_t)templ.width * templ.height || templ.width<=0 || templ.height<=0) {
        prepared_ = PreparedTemplate{};
        return;
    }
    prepared_.width = templ.width;
    prepared_.height = templ.height;
    prepared_.templ = templ;
    prepared_.sum = prepared_.sqSum = 0;
    for (int y = 0;y < templ.height;y++) {
        for (int x = 0;x < templ.width;x++) {
            int64_t v = templ.at(x, y);
            prepared_.sum += v;
            prepared_.sqSum += v * v;
        }
    }
    double N = static_cast<double>(templ.width) * templ.height;
    double devSq = static_cast<double>(prepared_.sqSum) - (static_cast<double>(prepared_.sum) * static_cast<double>(prepared_.sum)) / N;
    prepared_.devSq = (devSq > 1e-9) ? devSq : 0.0;
}

/* 检测 */
std::vector<BBox> NccDetector::detect(const Image& frame, const Rect& searchRegion) {
    std::vector<BBox> result;
    if (prepared_.width <= 0 || prepared_.height <= 0 || prepared_.devSq <= 1e-9) {
        return result;
    }
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() < static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height)) {
        return result;
    }

    Rect region = tt::detect::clampRect(searchRegion, frame.width, frame.height);
    int sw = region.w - prepared_.width + 1;
    int sh = region.h - prepared_.height + 1;
    if (sw <= 0 || sh <= 0) {
        return result;
    }

    tt::detect::IntegralImage integral;
    integral.build(frame);
    if (integral.empty()) {
        return result;
    }

    // 第一遍：按行主序填满整张得分表
    std::vector<double> scores(static_cast<size_t>(sw) * static_cast<size_t>(sh), -2.0);
    for (int j = 0; j < sh; ++j) {
        for (int i = 0; i < sw; ++i) {
            scores[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] =
                nccAt(frame, integral, prepared_, region.x + i, region.y + j);
        }
    }

    // 第二遍：再做 3x3 局部极大值与阈值筛选
    for (int j = 0; j < sh; ++j) {
        for (int i = 0; i < sw; ++i) {
            double s = scores[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)];
            if (s >= cfg_.scoreThreshold && isLocalMax(scores, sw, sh, i, j, s)) {
                BBox box;
                box.rect = { region.x + i, region.y + j, prepared_.width, prepared_.height };
                box.score = s;
                result.push_back(box);
            }
        }
    }
    return result;
}

/* 点乘 */
int64_t NccDetector::dotProductRow(const unsigned char* a, const unsigned char* b, int len) {
    if (len <= 0)return 0;
    int64_t product = 0;
    for (int k = 0;k < len;k++)product += a[k] * b[k];
    return product;
}

/* 计算NCC */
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

/* 取临近区域内的峰值 */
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
