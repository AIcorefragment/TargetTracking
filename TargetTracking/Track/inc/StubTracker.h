#pragma once
#include "Tracker.h"

class StubTracker : public ITracker {
public:
	void setFrameSize(int width, int height) override;
	tt::Rect predictSearchRegion() const override;
	void update(const std::vector<tt::BBox>& candidates) override;
	tt::TrackResult result() const override;
	void setTrackHigh(double value);
	void setTrackLow(double value);
	void setLostFrames(int frames);

private:
	int width_ = 0, height_ = 0;
	tt::TrackResult last_{};

	// [Lead fix] Helios-V12 Phase A：以轻量速度外推与 COAST 尺寸冻结替代冗余 8x8 卡尔曼，默认连续失败 5 帧转 LOST
	double highThreshold_ = 0.60;
	double lowThreshold_ = 0.30;
	int lostFrames_ = 5;

	int failRun_ = 0;
	int reacqGap_ = 0;

	double cx_ = 0.0;
	double cy_ = 0.0;
	double vx_ = 0.0;
	double vy_ = 0.0;
	int lastTrackW_ = 0;
	int lastTrackH_ = 0;
	double lastTrackCx_ = 0.0;
	double lastTrackCy_ = 0.0;
	int lostStreak_ = 0;
	bool hasTrackedOnce_ = false;
	bool hasPendingReacq_ = false;
	tt::Rect pendingCand_{};

	tt::Rect clampBoxToFrame(double cx, double cy, int w, int h) const;
	void recordTrackedBox();
	void resetToLost();
	void enterCoast();
	bool passesShortLostGate(const tt::Rect& r, bool checkCorridor) const;
	const tt::BBox* selectBestCandidate(const std::vector<tt::BBox>& candidates, bool isLost) const;
	static bool isSpatiallyConsistent(const tt::Rect& a, const tt::Rect& b);
	void lockTarget(const tt::Rect& candRect);
	void handleReacquire(const std::vector<tt::BBox>& candidates);
};
