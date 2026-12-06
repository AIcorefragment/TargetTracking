#include "NccDetector.h"
#include<cmath>
using namespace std;
using namespace tt;

void NccDetector::setTemplate(const Image& templ) {
	templ_ = templ;
	tMean_ = 0;tDevSq_ = 0;
	for (int i = 0;i < width_;i++) {
		for (int j = 0;j < height_;j++) {
			tMean_ += templ_.at(i, j);
		}
	}
	tMean_ /= width_ * height_;
	for (int i = 0;i < width_;i++) {
		for (int j = 0;j < height_;j++) {
			tDevSq_ += pow((templ_.at(i,j)), 2);
		}
	}
}

std::vector<BBox> NccDetector::detect(const Image& frame, const Rect& searchRegion) {
	return {};
}