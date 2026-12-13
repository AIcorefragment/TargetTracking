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
	BBox cbox;
	vector<BBox> result;
	int sw = searchRegion.w - width_ + 1, sh = searchRegion.h - height_ + 1;
	if (sw <= 0 || sh <= 0)return result;
	vector<double> scores((size_t)sw * sh, -2.0);
	double s;
	cbox.rect.w = width_;
	cbox.rect.h = height_;
	for (int i = 0;i < sw;i++) {
		for (int j = 0;j < sh;j++) {
			s = nccAt(frame, searchRegion.x + i, searchRegion.y + j);
			scores[(size_t)j*sw+i] = s;
			if (s>=0.8 && isLocalMax(scores,sw,sh,i,j,s)){	// 后续接入调参调整数值
				cbox.score = s;
				cbox.rect.x = searchRegion.x + i;
				cbox.rect.y = searchRegion.y + j;
				result.push_back(cbox);
			}
		}
	}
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

bool NccDetector::isLocalMax(const vector<double>& scores, int sw, int sh, int i, int j,double s) const{
	for (int dy = -1;dy <= 1 && dy+j<=sh && dy+j>=0;dy++) {
		for (int dx = -1;dx <= 1 && dx+i<=sw && dx+i>=0;dx++) {
			if (dx == 0 && dy == 0)continue;
			if (scores[(size_t)(j + dy) * sw + i + dx] > s)return false;
		}
	}
	return true;
}