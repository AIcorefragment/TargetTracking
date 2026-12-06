#pragma once
#include"Tracker.h"

/* 这只是一个临时插头，后续替换成实际算法 */

class StubTracker:public ITracker {
public:
	void setFrameSize(int width, int height)override;
	tt::Rect predictSearchRegion()const override;
	void update(const std::vector<tt::BBox>& candidates)override;
	tt::TrackResult result()const override;
private:
	int width_=0, height_=0;
};