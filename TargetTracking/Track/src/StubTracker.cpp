#include "StubTracker.h"
using namespace tt;
using namespace std;

/* 这只是一个临时插头，后续替换成实际算法 */

void StubTracker::setFrameSize(int width, int height) {
	width_ = width;
	height_ = height;
}

Rect StubTracker::predictSearchRegion() const {
	if (last_.state == 0 || last_.rect.w <= 0 || last_.rect.h <= 0)   //还没有目标，或者上一帧丢了：全图搜索
	{
		return{ 0,0,width_,height_ };
	}
	//以上一帧框为中心，左右各扩半个框宽，上下各扩半个框高,形成搜索范围
	const int marginX = last_.rect.w / 2;
	const int marginY = last_.rect.h / 2;

	int x1 = last_.rect.x - marginX;
	int y1 = last_.rect.y - marginY;
	int x2 = last_.rect.x + last_.rect.w+ marginX;
	int y2 = last_.rect.y + last_.rect.h+ marginY;

	//不能超出画面
	if (x1 < 0)
		x1 = 0;
	if (y1 < 0)
		y1 = 0;
	if (x2 > width_)
		x2 = width_;
	if (y2 > height_)
		y2 = height_;

	return {x1,y1,x2-x1,y2-y1};
}

void StubTracker::update(const vector<BBox>& candidates){
	const int lostFrames = 8;
	//没有候选:先coast，连续8帧才lost
	if (candidates.empty())
	{
		low_run_++;
		high_run_ = 0;
		mid_run_ = 0;

		if (low_run_ >= lostFrames || last_.rect.w <= 0 || last_.rect.h <= 0)
		{
			last_.state = 0;//lost
			has_smoothed_ = false;
		}
		else
		{
			last_.state = 2;//coast
		}
		return;
	}
	//选分数最高的候选
	const BBox* best = &candidates[0];

	for (const BBox& candidate : candidates)
	{
		if (candidate.score > best->score)
		{
			best = &candidate;
		}
	}
	//对分数做EMA平滑
	const double rawScore = best->score;

	if (!has_smoothed_)
	{
		smoothed_score_ = rawScore;
		has_smoothed_ = true;
	}
	else
	{
		smoothed_score_ = 0.5 * rawScore + 0.5 * smoothed_score_;//这里0.5还要根据现实情况调整
	}
	//第一次找到目标：中分以上先接受
	if (last_.rect.w <= 0 || last_.rect.h <= 0)
	{
		if (smoothed_score_ > 0.30)
		{
			last_.rect = best->rect;
			last_.state = 1;//accept
			mid_run_ = 0;
			low_run_ = 0;
			high_run_ = 0;

		}
		else
		{
			last_.state = 0;//lost
		}
		return;
	}
	//已经有目标，双阈值判断
	if (smoothed_score_ >= 0.60)
	{
		high_run_++;
		mid_run_ = 0;
		low_run_ = 0;

		last_.rect = best->rect;
		last_.state = 1;//accept

	}
	else if (smoothed_score_ > 0.30)
	{
		mid_run_++;
		high_run_ = 0;
		low_run_ = 0;

		last_.state = 2;//coast
	}
	else
	{
		low_run_++;
		high_run_ = 0;
		mid_run_ = 0;
		if (low_run_ >= lostFrames)
		{
			last_.state = 0;//lost
			has_smoothed_ = false;
		}
		else
		{
			last_.state = 2;//coast
		}
	}
}

TrackResult StubTracker::result()const {
	return last_;
}
