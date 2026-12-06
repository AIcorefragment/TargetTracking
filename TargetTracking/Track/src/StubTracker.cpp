#include "StubTracker.h"
using namespace tt;
using namespace std;

/* 这只是一个临时插头，后续替换成实际算法 */

void StubTracker::setFrameSize(int width, int height) {
	width_ = width;
	height_ = height;
}

Rect StubTracker::predictSearchRegion() const {
	return {0,0,width_,height_};
}

void StubTracker::update(const vector<BBox>& candidates){}

TrackResult StubTracker::result()const {
	return {};
}
