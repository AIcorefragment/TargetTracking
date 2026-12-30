#pragma once
#include"Tracker.h"



class StubTracker:public ITracker {
public:
	void setFrameSize(int width, int height)override;
	tt::Rect predictSearchRegion()const override;
	void update(const std::vector<tt::BBox>& candidates)override;
	tt::TrackResult result()const override;
	void setTrackHigh(double value);
	void setTrackLow(double value);
	void setLostFrames(int frames);
private:
	int width_=0, height_=0;
	tt::TrackResult last_{};

	double smoothed_score_ = 0.0;
	bool has_smoothed_ = false;

	int high_run_ = 0;
	int mid_run_ = 0;
	int low_run_ = 0;

	tt::Rect box_history_[3]{};
	int box_count_ = 0;
	int box_next_ = 0;
	
	double kf_x_[8]{};
	double kf_p_[8][8]{};
	bool kf_initialized_ = false;

	void addBox(const tt::Rect& rect);

	void resetKalman(const tt::Rect& rect);
	void predictKalman();
	void updateKalman(const tt::Rect& rect);
	void applyKalmanToLastRect();

	// [Lead fix] 状态重置、COAST 尺寸冻结、重捕空间一致性与已跟踪态转移辅助函数
	void resetToLost();
	void freezeCoastSize();
	void enterCoast();
	static bool isSpatiallyConsistent(const tt::Rect& a, const tt::Rect& b);
	void handleReacquire(const tt::Rect& candRect, double rawScore);
	void updateTrackedState(const tt::Rect& bestRect);

	bool invert4x4(const double input[4][4], double output[4][4]);

	double highThreshold_ = 0.60;
	double lowThreshold_ = 0.30;
	int lostFrames_ = 8;

	// [Lead fix] 最近有效跟踪框宽高与 LOST 后连续 2 帧重捕确认状态
	int lastTrackW_ = 0;
	int lastTrackH_ = 0;
	bool hasTrackedOnce_ = false;
	bool hasPendingReacq_ = false;
	tt::Rect pendingCand_{};

};