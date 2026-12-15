#include "Pipeline.h"
using namespace tt;
using namespace std;

void Pipeline::setDetector(IDetector* detector) { detector_ = detector; }
void Pipeline::setTracker(ITracker* tracker) { tracker_ = tracker; }

TrackResult Pipeline::process(const Image& frame) {
	tracker_->setFrameSize(frame.width, frame.height);
	Rect region = tracker_->predictSearchRegion();
	vector<BBox> candidates = detector_->detect(frame, region);
	tracker_->update(candidates);
	return tracker_->result();
}