#pragma once
#include "Types.h"
#include <vector>

class IDetector {
public:
	// 这是一些纯虚函数接口
	virtual ~IDetector() = default;
	virtual void setTemplate(const tt::Image& templ) = 0;
	/* 在当前帧寻找目标，返回候选框列表 */
	virtual std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) = 0;
};