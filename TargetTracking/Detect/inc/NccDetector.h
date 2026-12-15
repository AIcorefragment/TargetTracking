#pragma once
#include "Types.h"
#include "Detector.h"

class NccDetector :public IDetector {
public:
	void setTemplate(const tt::Image& templ) override;
	std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override;
private:
	tt::Image templ_;
	int width_ = 0, height_ = 0;
	double tMean_ = 0, tDevSq_=0;
	double nccAt(const tt::Image& frame,int x,int y)const;
	bool isLocalMax(const std::vector<double>& scores, int sw, int sh, int i, int j, double s)const;
};