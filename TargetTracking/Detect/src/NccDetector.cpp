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

vector<BBox> NccDetector::detect(const Image& frame, const Rect& searchRegion) {
	BBox bbest;
	double s = -2;
	bbest.rect.w = width_;
	bbest.rect.h = height_;
	bbest.score = -2;
	for (int i = 0;i <= searchRegion.w - width_;i++) {
		for (int j = 0;j <= searchRegion.h - height_;j++) {
			s = nccAt(frame, searchRegion.x + i, searchRegion.y + j);
			if (bbest.score < s) {
				bbest.score = s;
				bbest.rect.x = searchRegion.x + i;
				bbest.rect.y = searchRegion.y + j;
			}
		}
	}
	vector<BBox> result;
	result.push_back(bbest);
	return result;
}

double NccDetector::nccAt(const Image& frame, int x, int y)const {
	double num=0,wDev=0,wMean=0;
	for (int j = 0;j < height_;j++) {
		for (int i = 0;i < width_;i++) {
			wMean += frame.at(x + i, y + j);
		}
	}
	wMean /= width_*height_;
	double d1 = 0, d2 = 0;
	for (int j = 0;j < height_;j++) {
		for (int i = 0;i < width_;i++) {
			d1 = templ_.at(i, j) - tMean_;
			d2 = frame.at(x + i, y + j) - wMean;
			num += d1*d2;
			wDev += d2 * d2;
		}
	}
	if (!(wDev * tDevSq_))return 0;	// 防止纯色模板/窗口出现除0情况
	return num / sqrt(wDev * tDevSq_);
}