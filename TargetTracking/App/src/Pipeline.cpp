#include "Pipeline.h"
using namespace tt;
using namespace std;

void Pipeline::setDetector(IDetector* detector) { detector_ = detector; }
void Pipeline::setTracker(ITracker* tracker) { tracker_ = tracker; }

TrackResult Pipeline::process(const Image& frame) {
	// [Lead fix] 空指针防护，避免未注入 detector/tracker 时崩溃
	if (!detector_ || !tracker_) return {};
	tracker_->setFrameSize(frame.width, frame.height);
	Rect region = tracker_->predictSearchRegion();
	vector<BBox> candidates = detector_->detect(frame, region);
	tracker_->update(candidates);
	return tracker_->result();
}