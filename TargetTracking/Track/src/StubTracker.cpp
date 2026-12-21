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

void StubTracker::resetKalman(const tt::Rect& rect)
{
	for (int i = 0;i < 8;i++)//状态清零
	{
		kf_x_[i] = 0.0;
	}
	for (int r = 0;r < 8;r++)//协方差清零
	{
		for (int c = 0;c < 8;c++)
		{
			kf_p_[r][c] = 0.0;
		}
	}
	kf_x_[0] = rect.x + rect.w / 2.0; //中心点的x坐标
	kf_x_[1] = rect.y + rect.h / 2.0;//中心点的y坐标
	kf_x_[2] = rect.w;//框宽
	kf_x_[3] = rect.h;//框高
	kf_x_[4] = 0.0;//中心点x坐标移动的速度
	kf_x_[5] = 0.0;//中心点y坐标移动的速度
	kf_x_[6] = 0.0;//框宽变化的速度
	kf_x_[7] = 0.0;//框高变化的速度

	const double posVar = 100.0;//位置初始方差，先按初始标准差10像素，后续可以根据实际情况调整
	const double velVar = 100.0;//速度初始方差，先按初始标准差10像素，后续可以根据实际情况调整

	for (int i = 0;i < 4;i++)
	{
		kf_p_[i][i] = posVar;
	}
	for (int i = 4;i < 8;i++)
	{
		kf_p_[i][i] = velVar;
	}

	kf_initialized_ = true;
}

void StubTracker::predictKalman()
{
	kf_x_[0] += kf_x_[4];//预测=上一帧cx+vx
	kf_x_[1] += kf_x_[5];//预测=上一帧cy+vy
	kf_x_[2] += kf_x_[6];//预测=上一帧w+vw
	kf_x_[3] += kf_x_[7];//预测 = 上一帧h+vh

	double fp[8][8]{};
	//P=F*P*F^T（表示F的转置）+Q(对角阵）
	//先做行变换即实现F*P
	for (int i = 0;i < 8;i++)
	{
		for (int j = 0;j < 8;j++)
		{
			fp[i][j] = kf_p_[i][j];

			if (i < 4)
			{
				fp[i][j] += kf_p_[i + 4][j];//根据矩阵变化的规律可以发现新位置行=原位置行+对应速度行
			}
		}
	}
	//再做列变换即实现（F*P）*F^T
	for (int i = 0;i < 8;i++)
	{
		for (int j = 0;j < 8;j++)
		{
			double value = fp[i][j];

			if (j < 4)
			{
				value += fp[i][j + 4];
			}

			kf_p_[i][j] = value;
		}
	}
	//加过程噪声Q
	const double qPos = 0.1;//后期根据实际情况调，qpos越大，更相信检测结果，响应更快但更抖；越小，更相信模型，更平滑但可能跟不上目标
	const double qVel = 0.5;//后期根据实际情况调，qvel越大，允许速度变化更大，能跟上加速转向，但更容易受噪声影响；越小，速度更稳定，更平滑，但目标突然加速时会滞后

	for (int i = 0;i < 8;i++)
	{
		if (i < 4)
		{
			kf_p_[i][i] += qPos;
		}
		else
		{
			kf_p_[i][i] += qVel;
		}
	}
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
	if (kf_initialized_)
	{
		predictKalman();
	}
	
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

			box_count_ = 0;
			box_next_ = 0;

			kf_initialized_ = false;
			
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
			resetKalman(best->rect);
			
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

			box_count_ = 0;
			box_next_ = 0;

			kf_initialized_ = false;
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
