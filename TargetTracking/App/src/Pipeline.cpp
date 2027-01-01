#include "Pipeline.h"
// [Lead fix] 移除 using namespace，统一显式限定 tt:: 与 std:: 命名空间

void Pipeline::setDetector(IDetector* detector) { detector_ = detector; }
void Pipeline::setTracker(ITracker* tracker) { tracker_ = tracker; }

tt::TrackResult Pipeline::process(const tt::Image& frame) {
	// [Lead fix] 空指针防护，避免未注入 detector/tracker 时崩溃
	if (!detector_ || !tracker_) return {};
	tracker_->setFrameSize(frame.width, frame.height);
	tt::Rect region = tracker_->predictSearchRegion();
	std::vector<tt::BBox> candidates = detector_->detect(frame, region);
	tracker_->update(candidates);
	return tracker_->result();
}