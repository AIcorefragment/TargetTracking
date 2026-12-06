#pragma once
#include "Types.h"
#include <vector>

class ITracker {
public:
	virtual ~ITracker() = default;
	virtual void setFrameSize(int width, int height) = 0;
	virtual tt::Rect predictSearchRegion() const = 0;
	virtual void update(const std::vector<tt::BBox>& candidates) = 0;
	virtual tt::TrackResult result() const = 0;
};
