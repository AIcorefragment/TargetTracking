#pragma once

#include "Types.h"
#include <vector>

namespace tt::detect {

tt::Rect clampRect(const tt::Rect& r, int imgW, int imgH);
tt::Image cropImage(const tt::Image& src, const tt::Rect& r);
tt::Image downsample2x(const tt::Image& src);
std::vector<tt::Image> buildPyramid(const tt::Image& src, int maxLevels, int minDim);
tt::Image computeGradMag(const tt::Image& src);
std::vector<float> computeHogDescriptor(const tt::Image& src, int gridW, int gridH);
std::vector<float> computeHogDescriptor(const tt::Image& src);
double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);
double centeredCosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);

} // namespace tt::detect
