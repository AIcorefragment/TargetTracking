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

	bool invert4x4(const double input[4][4], double output[4][4]);



};