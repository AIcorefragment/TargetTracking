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
	BBox b;
	b.rect = searchRegion;
	b.score = nccAt(frame, searchRegion.x, searchRegion.y);
	vector<BBox> result;
	result.push_back(b);
	return result;
}

double NccDetector::nccAt(const Image& frame, int x, int y)const {
	double wSum = 0,num=0,wDev=0,wMean=0;
	for (int j = 0;j < height_;j++) {
		for (int i = 0;i < width_;i++) {
			wMean += frame.at(x + i, y + j);
		}
	}
	wMean /= frame.width * frame.height;
	double d1 = 0, d2 = 0;
	for (int j = 0;j < height_;j++) {
		for (int i = 0;i < width_;i++) {
			d1 = templ_.at(i, j) - tMean_;
			d2 = frame.at(x + i, y + i) - wMean;
			num += d1*d2;
			wDev += d2 * d2;
		}
	}
	if (!wDev * tDevSq_)return 0;	// 防止纯色模板/窗口出现除0情况
	return num / sqrt(wDev * tDevSq_);
}