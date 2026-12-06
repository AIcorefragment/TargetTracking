#pragma once
#include "Detector.h"

/* 这只是一个临时插头，后续替换成实际算法 */
class StubDetector : public IDetector {
public:
	void setTemplate(const tt::Image& templ) override;
	std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override;
};