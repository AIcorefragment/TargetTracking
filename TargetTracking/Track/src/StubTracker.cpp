#include "StubTracker.h"
using namespace tt;
using namespace std;

/* 这只是一个临时插头，后续替换成实际算法 */

void StubTracker::setFrameSize(int width, int height) {
	width_ = width;
	height_ = height;
}

void StubTracker::addBox(const tt::Rect& rect)
{
	box_history_[box_next_] = rect;   //box_next_是指下一个放置框的索引
	box_next_ = (box_next_ + 1) % 3;  //环形缓冲：使得始终在0、1、2位置依次放框，然后覆盖掉最旧的一个框

	if (box_count_ < 3) //这里是为了防止一开始两帧只有1或2个有效框时，后面求平均不能直接除以三
	{
		box_count_++;
	}

	int sumX = 0;
	int sumY = 0;
	int sumW = 0;
	int sumH = 0;

	for (int i = 0;i < box_count_;i++) //求和
	{
		sumX += box_history_[i].x;
		sumY += box_history_[i].y;
		sumW += box_history_[i].w;
		sumH += box_history_[i].h;
	}
	last_.rect.x = sumX / box_count_;  //求平均，作为更新
	last_.rect.y = sumY / box_count_;
	last_.rect.w = sumW / box_count_;
	last_.rect.h = sumH / box_count_;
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
	if (last_.state==0||last_.rect.w <= 0 || last_.rect.h <= 0)
	{
		if (smoothed_score_ > 0.30)
		{
			addBox(best->rect);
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

		if (last_.state == 2 && high_run_ < 2) //滑行状态下必须连续帧数高分才可以切换为接受状态，这里的2帧可以根据后面实际情况进行调整
		{
			last_.state = 2;
		}
		else
		{
			addBox(best->rect);
			last_.state = 1;
		}

	}
	else if (smoothed_score_ > 0.30)
	{
		mid_run_++;
		high_run_ = 0;
		low_run_ = 0;

		if (last_.state == 1 && mid_run_ < 3)//接受状态必须连续帧数中分，才可以切换为滑行状态，这里的3帧可以根据后面实际情况进行调整
		{
			last_.state = 1;
		}
		else
		{
			last_.state = 2;
		}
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
