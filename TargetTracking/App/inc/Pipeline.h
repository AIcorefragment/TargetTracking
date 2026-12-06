#pragma once
#include "Types.h"
#include "Detector.h"
#include "Tracker.h"

class Pipeline {
public:
	void setDetector(IDetector* detector);
	void setTracker(ITracker* tracker);
	tt::TrackResult process(const tt::Image& frame);

private:
	IDetector* detector_ = nullptr;
	ITracker* tracker_ = nullptr;
};