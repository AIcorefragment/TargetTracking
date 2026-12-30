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
	// [Lead fix] 按当前候选观测分自适应调整卡尔曼观测噪声 rVal
	void updateKalman(const tt::Rect& rect, double score = 0.5);
	void applyKalmanToLastRect();

	// [Lead fix] 状态重置、COAST 尺寸冻结、联合代价关联、重捕空间一致性与已跟踪态转移辅助函数
	void recordTrackedBox();
	void resetToLost();
	void freezeCoastSize();
	void enterCoast();
	bool passesShortLostGate(const tt::Rect& r, bool checkCorridor) const;
	const tt::BBox* selectBestCandidate(const std::vector<tt::BBox>& candidates, bool isLost) const;
	static bool isSpatiallyConsistent(const tt::Rect& a, const tt::Rect& b);
	void lockTarget(const tt::Rect& candRect, double rawScore);
	void handleReacquire(const std::vector<tt::BBox>& candidates);
	// [Lead fix] 传入当前候选 rawScore 供自适应卡尔曼观测噪声使用
	void updateTrackedState(const tt::Rect& bestRect, double rawScore);

	bool invert4x4(const double input[4][4], double output[4][4]);

	double highThreshold_ = 0.60;
	double lowThreshold_ = 0.30;
	int lostFrames_ = 8;

	// [Lead fix] 最近有效跟踪框中心/宽高、连续 LOST 帧计数与 2 帧重捕确认状态
	int lastTrackW_ = 0;
	int lastTrackH_ = 0;
	double lastTrackCx_ = 0.0;
	double lastTrackCy_ = 0.0;
	int lostStreak_ = 0;
	bool hasTrackedOnce_ = false;
	bool hasPendingReacq_ = false;
	tt::Rect pendingCand_{};

};