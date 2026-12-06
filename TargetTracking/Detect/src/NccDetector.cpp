#include "NccDetector.h"
#include<cmath>
using namespace std;
using namespace tt;

void NccDetector::setTemplate(const Image& templ) {
	templ_ = templ;
	width_ = templ_.width;
	height_ = templ_.height;

	tMean_ = 0;tDevSq_ = 0;
	for (int y = 0;y < height_;y++) {
		for (int x = 0;x < width_;x++) {
			tMean_ += templ_.at(x, y);
		}
	}
	tMean_ /= width_ * height_;
	double d = 0;
	for (int y = 0;y < height_;y++) {
		for (int x = 0;x < width_;x++) {
			d = templ_.at(x, y) - tMean_;
			tDevSq_ += d*d;
		}
	}
}

std::vector<BBox> NccDetector::detect(const Image& frame, const Rect& searchRegion) {
	return {};
}