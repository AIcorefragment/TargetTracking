#pragma once

#include "Types.h"
#include <vector>

namespace tt::detect {

tt::Rect clampRect(const tt::Rect& r, int imgW, int imgH);
tt::Image cropImage(const tt::Image& src, const tt::Rect& r);
tt::Image downsample2x(const tt::Image& src);
std::vector<tt::Image> buildPyramid(const tt::Image& src, int maxLevels, int minDim);

} // namespace tt::detect
