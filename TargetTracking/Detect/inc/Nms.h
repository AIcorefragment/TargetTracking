#pragma once

#include "Types.h"
#include <vector>

namespace tt::detect {

double computeIoU(const tt::Rect& a, const tt::Rect& b);
std::vector<tt::BBox> nms(std::vector<tt::BBox> candidates, double iouThreshold = 0.4);

} // namespace tt::detect
