#pragma once

#include "Types.h"

#include <vector>

namespace tt::detect {

// 提取纯手写 8x8 cell / 9-bin 无符号梯度 HOG 描述子（2x2 block L2-Hys + 整体 L2 归一化）
std::vector<float> computeHogDescriptor(const tt::Image& src, int gridW, int gridH);

// 计算两个特征向量的去均值余弦相似度（Pearson 相关），消除非负 HOG 基线虚高
double centeredCosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);

} // namespace tt::detect
