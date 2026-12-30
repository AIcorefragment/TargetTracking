#include "StubTracker.h"
#include <algorithm>	// [Lead fix] 用于 std::max / std::clamp
#include <cmath>
using namespace tt;
using namespace std;



void StubTracker::setFrameSize(int width, int height) {
	width_ = width;
	height_ = height;
}
void StubTracker::setTrackHigh(double value)
{
	if (value < 0.0)
		value = 0.0;
	if (value > 1.0)
		value = 1.0;

	highThreshold_ = value;

	if (lowThreshold_ > highThreshold_)
	{
		lowThreshold_ = highThreshold_;
	}
}

void StubTracker::setTrackLow(double value)
{
	if (value < 0.0)value = 0.0;
	if (value > 1.0)value = 1.0;

	lowThreshold_ = value;

	if (highThreshold_ < lowThreshold_)
	{
		highThreshold_ = lowThreshold_;
	}
}

void StubTracker::setLostFrames(int frames)
{
	if (frames < 1)
		frames = 1;
	if (frames > 100)
		frames = 100;

	lostFrames_ = frames;
}

void StubTracker::addBox(const tt::Rect& rect)
{
	box_history_[box_next_] = rect;   //box_next_是指下一个放置框的索引
	box_next_ = (box_next_ + 1) % 3;  //环形缓冲：使得始终在0、1、2位置依次放框，然后覆盖掉最旧的一个框

	if (box_count_ < 3) //这里是为了防止一开始两帧只有1或2个有效框时，后面求平均不能直接除以三
	{
		box_count_++;
	}

	if (box_count_ <= 0)
	{
		return;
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
	// [Lead fix] 提高过程噪声 Q（qPos=1.0, qVel=4.0），增强快速运动与转向响应
	const double qPos = 1.0;
	const double qVel = 4.0;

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
	// [Lead fix] 设置最小搜索边距并在 COAST 阶段扩大 1.5 倍，同时双向 clamp 防负宽高
	int marginX = std::max(last_.rect.w / 2, 32);
	int marginY = std::max(last_.rect.h / 2, 32);
	if (last_.state == 2)
	{
		marginX = static_cast<int>(marginX * 1.5);
		marginY = static_cast<int>(marginY * 1.5);
	}

	int x1 = std::clamp(last_.rect.x - marginX, 0, width_);
	int y1 = std::clamp(last_.rect.y - marginY, 0, height_);
	int x2 = std::clamp(last_.rect.x + last_.rect.w + marginX, 0, width_);
	int y2 = std::clamp(last_.rect.y + last_.rect.h + marginY, 0, height_);

	if (x2 <= x1 || y2 <= y1)
	{
		return { 0, 0, width_, height_ };
	}

	return { x1, y1, x2 - x1, y2 - y1 };
}

bool StubTracker::invert4x4(const double input[4][4], double output[4][4])
{
	double a[4][8]{};//增广矩阵

	for (int i = 0;i < 4;i++)
	{
		for (int j = 0;j < 4;j++)
		{
			a[i][j] = input[i][j];
			a[i][j + 4] = (i == j) ? 1.0 : 0.0;
		}
	}
	//找到这一列绝对值最大的那一行作为主元
	for (int col = 0;col < 4;col++)
	{
		int pivot = col;
		double best = std::fabs(a[col][col]);

		for (int row = col + 1;row < 4;row++)
		{
			double value = std::fabs(a[row][col]);
			if (value > best)
			{
				best = value;
				pivot = row;
			}
		}
		if (best < 1e-12||!std::isfinite(best))  //防止除以太小的数
		{
			return false;
		}

		//如果主元不在对角线位置，那就行变换交换两行位置
		if (pivot != col)
		{
			for (int j = 0;j < 8;j++)
			{
				double temp = a[col][j];
				a[col][j] = a[pivot][j];
				a[pivot][j] = temp;
			}
		}
		//把主元化为一
		double div = a[col][col];

		if (std::fabs(div) < 1e-12||!std::isfinite(div))
		{
			return false;
		}

		for (int j = 0;j < 8;j++)
		{
			a[col][j] /= div;
		}
        //把这一列的其它行都化为0
		for (int row = 0;row < 4;row++)
		{
			double factor;
			if (row != col)
			{
				factor = a[row][col];

				for (int j = 0;j < 8;j++)
				{
					a[row][j] -= factor * a[col][j];
				}
			}
		}
		
	}
	//取增广矩阵的右边四列即逆矩阵
	for (int i = 0;i < 4;i++)
	{
		for (int j = 0;j < 4;j++)
		{
			output[i][j] = a[i][j + 4];
		}
	}
	return true;
}

// [Lead fix] 按观测置信分自适应调整观测噪声 rVal：>=0.75 取 2.0，>=0.55 取 8.0，否则 25.0
void StubTracker::updateKalman(const tt::Rect& rect, double score)
{
	if (!kf_initialized_)
	{
		return;
	}
	double z[4];//作为观测数据存储的数组，存储cx，cy，w，h

	z[0] = rect.x + rect.w / 2.0;
	z[1] = rect.y + rect.h / 2.0;
	z[2] = rect.w;
	z[3] = rect.h;

	double y[4];//存储innovation=观测和预测值之差

	for (int i = 0;i < 4;i++)
	{
		y[i] = z[i] - kf_x_[i];
	}

	const double rVal = (score >= 0.75) ? 2.0 : ((score >= 0.55) ? 8.0 : 25.0);

	double S[4][4]{};//新息协方差矩阵，衡量观测和预测之间的偏移的不确定性，取的是kf_p_的左上角4*4

	for (int i = 0;i < 4;i++)
	{
		for (int j = 0;j < 4;j++)
		{
			S[i][j] = kf_p_[i][j];
		}
	}
	//给s矩阵对角线加上测量噪声
	for (int i = 0;i < 4;i++)
	{
		S[i][i]+=rVal;
	}

	double Sinv[4][4]{};//记S的逆矩阵
	bool ok = invert4x4(S, Sinv);
	if (!ok)
	{
		return;
	}

	//计算Kalman增益  K=P*H^T(即取p的前四列）*S^-1
	double K[8][4]{};

	for (int i = 0;i < 8;i++)//做矩阵的乘法
	{
		for (int j = 0;j < 4;j++)
		{
			double sum = 0.0;

			for (int k = 0;k < 4;k++)
			{
				sum += kf_p_[i][k] * Sinv[k][j];
			}

			K[i][j] = sum;
		}
	}

	//更新状态：x=x+K*y（即修正预测）就是K矩阵乘上y矩阵
	for (int i = 0;i < 8;i++)
	{
		double sum = 0.0;

		for (int j = 0;j < 4;j++)
		{
			sum += K[i][j] * y[j];
		}

		kf_x_[i] += sum;
	}

	//更新协方差：P=P-KHP（即K矩阵乘上P矩阵的前四行）
	double newP[8][8]{};

	for (int i = 0;i < 8;i++)
	{
		for (int j = 0;j < 8;j++)
		{
			double sum = 0.0;

			for (int k = 0;k < 4;k++)
			{
				sum += K[i][k] * kf_p_[k][j];
			}
			newP[i][j] = kf_p_[i][j] - sum;
		}
	}

	for (int i = 0;i < 8;i++)
	{
		for (int j = 0;j < 8;j++)
		{
			kf_p_[i][j] = newP[i][j];
		}
	}

}

void StubTracker::applyKalmanToLastRect()
{
	if (!kf_initialized_)
	{
		return;
	}

	for (int i = 0;i < 8;i++)  //NaN/Inf检查
	{
		if (!std::isfinite(kf_x_[i]))
		{
			kf_initialized_ = false;
			return;
		}
	}

	int w = (int)kf_x_[2];
	int h = (int)kf_x_[3];

	// [Lead fix] 已跟踪/COAST 态存在历史有效尺寸时钳制下限，杜绝缩成极小框且不误钳制新重捕框
	if (last_.state != 0 && lastTrackW_ > 0 && lastTrackH_ > 0)
	{
		const int minW = std::max(16, lastTrackW_ / 2);
		const int minH = std::max(16, lastTrackH_ / 2);
		if (w < minW) w = minW;
		if (h < minH) h = minH;
	}
	else if (last_.state == 2)
	{
		if (w < 16) w = 16;
		if (h < 16) h = 16;
	}

	// [Lead fix] 贴边时先确保宽高不超画面且不低于下限，再通过平移夹紧 (x, y) 避免裁缩宽高
	if (width_ > 0 && w > width_) w = width_;
	if (height_ > 0 && h > height_) h = height_;

	//w，h可能因为Kalman噪声变成0或负数，所以设置其为1
	if (w < 1) w = 1;
	if (h < 1) h = 1;

	int rx = static_cast<int>(std::lround(kf_x_[0] - w * 0.5));
	int ry = static_cast<int>(std::lround(kf_x_[1] - h * 0.5));
	if (width_ > 0) rx = std::clamp(rx, 0, std::max(0, width_ - w));
	if (height_ > 0) ry = std::clamp(ry, 0, std::max(0, height_ - h));

	last_.rect.x = rx;
	last_.rect.y = ry;
	last_.rect.w = w;
	last_.rect.h = h;
}

// [Lead fix] 记录最近一次有效跟踪框的中心与宽高，供 COAST 冻结与短时 LOST 门控使用
void StubTracker::recordTrackedBox()
{
	lastTrackW_ = last_.rect.w;
	lastTrackH_ = last_.rect.h;
	lastTrackCx_ = last_.rect.x + last_.rect.w * 0.5;
	lastTrackCy_ = last_.rect.y + last_.rect.h * 0.5;
}

// [Lead fix] 进入/维持 LOST 时重置滤波与重捕暂存，保留上次跟踪中心/尺寸与 hasTrackedOnce_ 供短时门控
void StubTracker::resetToLost()
{
	last_.state = 0;
	has_smoothed_ = false;
	box_count_ = 0;
	box_next_ = 0;
	kf_initialized_ = false;
	mid_run_ = 0;
	low_run_ = 0;
	high_run_ = 0;
	hasPendingReacq_ = false;
	++lostStreak_;
}

// [Lead fix] 冻结卡尔曼宽高速度并锁定为最近有效跟踪宽高，只允许外推中心
void StubTracker::freezeCoastSize()
{
	kf_x_[6] = 0.0;
	kf_x_[7] = 0.0;
	if (lastTrackW_ > 0 && lastTrackH_ > 0)
	{
		kf_x_[2] = static_cast<double>(lastTrackW_);
		kf_x_[3] = static_cast<double>(lastTrackH_);
	}
}

// [Lead fix] 切入或维持 COAST 时立即冻结宽高并刷新输出框，避免首帧 COAST 残留负速度缩框
void StubTracker::enterCoast()
{
	last_.state = 2;
	lostStreak_ = 0;
	if (kf_initialized_)
	{
		freezeCoastSize();
		applyKalmanToLastRect();
	}
}

// [Lead fix] 短时 LOST(<=30帧) 尺度比 [0.55, 1.80] 与空间走廊门控，阻止跨屏跳锁路人
bool StubTracker::passesShortLostGate(const tt::Rect& r, bool checkCorridor) const
{
	if (!hasTrackedOnce_ || lostStreak_ > 30 || lastTrackW_ <= 0 || lastTrackH_ <= 0)
	{
		return true;
	}
	if (r.w <= 0 || r.h <= 0) return false;
	const double rw = static_cast<double>(r.w) / static_cast<double>(lastTrackW_);
	const double rh = static_cast<double>(r.h) / static_cast<double>(lastTrackH_);
	if (rw < 0.55 || rw > 1.80 || rh < 0.55 || rh > 1.80) return false;
	if (!checkCorridor) return true;

	const double cx = r.x + r.w * 0.5;
	const double cy = r.y + r.h * 0.5;
	const double dist = std::hypot(cx - lastTrackCx_, cy - lastTrackCy_);
	const double maxDist = std::max(2.5 * static_cast<double>(std::max(lastTrackW_, lastTrackH_)), 120.0);
	return dist <= maxDist;
}

// [Lead fix] Top-K 联合代价关联：跟踪态综合外观+位置+尺度惩罚，LOST 态先过短时门控择优
const tt::BBox* StubTracker::selectBestCandidate(const std::vector<tt::BBox>& candidates, bool isLost) const
{
	if (candidates.empty()) return nullptr;
	if (isLost)
	{
		// 短时 LOST(<=30帧) 仅在走廊与尺度门控内择优，超过 30 帧放开全图重捕
		const BBox* best = nullptr;
		for (const BBox& c : candidates)
		{
			if (!passesShortLostGate(c.rect, true)) continue;
			if (!best || c.score > best->score) best = &c;
		}
		return best;
	}

	const double refW = (lastTrackW_ > 0) ? static_cast<double>(lastTrackW_) : std::max(1.0, static_cast<double>(last_.rect.w));
	const double refH = (lastTrackH_ > 0) ? static_cast<double>(lastTrackH_) : std::max(1.0, static_cast<double>(last_.rect.h));
	const double refDiag = std::max(16.0, std::hypot(refW, refH));
	const double predCx = kf_initialized_ ? kf_x_[0] : lastTrackCx_;
	const double predCy = kf_initialized_ ? kf_x_[1] : lastTrackCy_;

	const BBox* best = &candidates[0];
	double bestCost = -1e9;
	for (const BBox& c : candidates)
	{
		double cost = c.score;
		const double cx = c.rect.x + c.rect.w * 0.5;
		const double cy = c.rect.y + c.rect.h * 0.5;
		const double dist = std::hypot(cx - predCx, cy - predCy);
		cost -= 0.15 * std::min(1.5, dist / refDiag);
		if (lastTrackW_ > 0 && lastTrackH_ > 0 && c.rect.w > 0 && c.rect.h > 0)
		{
			const double areaRatio = (static_cast<double>(c.rect.w) * c.rect.h) /
				(static_cast<double>(lastTrackW_) * lastTrackH_);
			const double scaleRatio = std::sqrt(std::max(1e-6, areaRatio));
			cost -= 0.20 * std::fabs(std::log(scaleRatio));
		}
		if (cost > bestCost)
		{
			bestCost = cost;
			best = &c;
		}
	}
	return best;
}

// [Lead fix] 判断两帧候选框是否空间与尺度连贯：面积比在 [0.65, 1.55]，且中心距 <= max(1.5*maxSide, 48) 或 IoU >= 0.20
bool StubTracker::isSpatiallyConsistent(const tt::Rect& a, const tt::Rect& b)
{
	if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0)
	{
		return false;
	}
	const double areaA = static_cast<double>(a.w) * static_cast<double>(a.h);
	const double areaB = static_cast<double>(b.w) * static_cast<double>(b.h);
	if (areaA <= 0.0 || areaB <= 0.0)
	{
		return false;
	}
	const double areaRatio = areaB / areaA;
	if (areaRatio < 0.65 || areaRatio > 1.55)
	{
		return false;
	}

	const double acx = a.x + a.w * 0.5;
	const double acy = a.y + a.h * 0.5;
	const double bcx = b.x + b.w * 0.5;
	const double bcy = b.y + b.h * 0.5;
	const double dist = std::hypot(acx - bcx, acy - bcy);
	const double maxSide = static_cast<double>(std::max(std::max(a.w, a.h), std::max(b.w, b.h)));
	const double maxDist = std::max(1.5 * maxSide, 48.0);
	if (dist <= maxDist)
	{
		return true;
	}

	const int ix1 = std::max(a.x, b.x);
	const int iy1 = std::max(a.y, b.y);
	const int ix2 = std::min(a.x + a.w, b.x + b.w);
	const int iy2 = std::min(a.y + a.h, b.y + b.h);
	const int iw = std::max(0, ix2 - ix1);
	const int ih = std::max(0, iy2 - iy1);
	const double inter = static_cast<double>(iw) * static_cast<double>(ih);
	const double uni = areaA + areaB - inter;
	return (uni > 0.0) && (inter / uni >= 0.20);
}

// [Lead fix] 正式锁定目标：重置卡尔曼、记录中心/尺寸并清零 LOST 连续计数
void StubTracker::lockTarget(const tt::Rect& candRect, double rawScore)
{
	resetKalman(candRect);
	applyKalmanToLastRect();
	recordTrackedBox();
	last_.state = 1;
	hasTrackedOnce_ = true;
	hasPendingReacq_ = false;
	lostStreak_ = 0;
	smoothed_score_ = rawScore;
	has_smoothed_ = true;
	mid_run_ = 0;
	low_run_ = 0;
	high_run_ = 0;
}

// [Lead fix] LOST 重捕逻辑：首次单帧锁定；丢失后遍历全部 Top-K 做连续 2 帧空间一致+短时门控确认
void StubTracker::handleReacquire(const std::vector<tt::BBox>& candidates)
{
	if (!hasTrackedOnce_)
	{
		// 首次初始化（如第 0 帧）保持单帧立即锁定
		const BBox* best = selectBestCandidate(candidates, true);
		if (best && best->score >= highThreshold_)
		{
			lockTarget(best->rect, best->score);
			return;
		}
		has_smoothed_ = false;
		last_.state = 0;
		++lostStreak_;
		return;
	}

	if (hasPendingReacq_)
	{
		// 遍历当前帧全部 Top-K 候选，寻找与 pendingCand_ 连贯且满足尺度门控的最高分候选
		const BBox* confirmed = nullptr;
		for (const BBox& c : candidates)
		{
			if (c.score < highThreshold_) continue;
			if (!isSpatiallyConsistent(pendingCand_, c.rect)) continue;
			if (!passesShortLostGate(c.rect, false)) continue;
			if (!confirmed || c.score > confirmed->score) confirmed = &c;
		}
		if (confirmed)
		{
			lockTarget(confirmed->rect, confirmed->score);
			return;
		}
	}

	// 未确认则从符合门控且达高分的最佳候选更新暂存框，无合格候选则清空暂存
	const BBox* bestGated = selectBestCandidate(candidates, true);
	if (bestGated && bestGated->score >= highThreshold_)
	{
		pendingCand_ = bestGated->rect;
		hasPendingReacq_ = true;
	}
	else
	{
		hasPendingReacq_ = false;
	}
	has_smoothed_ = false;
	last_.state = 0;
	++lostStreak_;
}

// [Lead fix] 已跟踪/滑行态双阈值转移，向 updateKalman 传入 rawScore 并在切入 COAST 时冻结宽高
void StubTracker::updateTrackedState(const tt::Rect& bestRect, double rawScore)
{
	if (smoothed_score_ >= highThreshold_)
	{
		high_run_++;
		mid_run_ = 0;
		low_run_ = 0;
		if (last_.state == 2 && high_run_ < 2)
		{
			enterCoast();
			return;
		}
		updateKalman(bestRect, rawScore);
		applyKalmanToLastRect();
		recordTrackedBox();
		last_.state = 1;
		lostStreak_ = 0;
		return;
	}
	if (smoothed_score_ > lowThreshold_)
	{
		// [Lead fix] 中分累加 low_run_ 防滑行死锁；state==1 维持期同步更新卡尔曼与尺寸
		mid_run_++;
		low_run_++;
		high_run_ = 0;
		if (last_.state == 1 && mid_run_ < 3)
		{
			updateKalman(bestRect, rawScore);
			applyKalmanToLastRect();
			recordTrackedBox();
			last_.state = 1;
			lostStreak_ = 0;
		}
		else if (low_run_ >= lostFrames_) resetToLost();
		else enterCoast();
		return;
	}
	low_run_++;
	high_run_ = 0;
	mid_run_ = 0;
	if (low_run_ >= lostFrames_) resetToLost();
	else enterCoast();
}

void StubTracker::update(const vector<BBox>& candidates){
	if (kf_initialized_)
	{
		// [Lead fix] COAST 态每帧衰减平移速度 0.85 并冻结宽高速度与尺寸，防止飘框与缩框
		if (last_.state == 2)
		{
			kf_x_[4] *= 0.85;
			kf_x_[5] *= 0.85;
			freezeCoastSize();
		}
		predictKalman();
		applyKalmanToLastRect();
	}

	//没有候选:先coast，连续 lostFrames_ 帧才 lost
	if (candidates.empty())
	{
		// [Lead fix] 已处于 LOST 状态时收到空候选必须保持 LOST 并清零暂存重捕框
		if (last_.state == 0)
		{
			resetToLost();
			return;
		}
		// [Lead fix] 空候选时衰减平滑分数，防止丢失前高分污染后续重检
		if (has_smoothed_) smoothed_score_ *= 0.5;
		low_run_++;
		high_run_ = 0;
		mid_run_ = 0;
		if (low_run_ >= lostFrames_ || last_.rect.w <= 0 || last_.rect.h <= 0) resetToLost();
		else enterCoast();
		return;
	}

	// [Lead fix] LOST->TRACKING 重捕分支：遍历全部 Top-K 候选做门控与连续 2 帧确认
	if (last_.state == 0 || last_.rect.w <= 0 || last_.rect.h <= 0)
	{
		handleReacquire(candidates);
		return;
	}

	// [Lead fix] 已跟踪/滑行态按联合代价关联选出最优候选
	const BBox* best = selectBestCandidate(candidates, false);
	if (!best)
	{
		resetToLost();
		return;
	}
	const double rawScore = best->score;

	//对分数做EMA平滑
	smoothed_score_ = has_smoothed_ ? (0.5 * rawScore + 0.5 * smoothed_score_) : rawScore;
	has_smoothed_ = true;
	// [Lead fix] 传入当前候选 rawScore 驱动置信度自适应卡尔曼观测噪声
	updateTrackedState(best->rect, rawScore);
}

TrackResult StubTracker::result()const {
	return last_;
}
