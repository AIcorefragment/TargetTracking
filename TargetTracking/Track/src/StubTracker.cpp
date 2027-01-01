#include "StubTracker.h"
#include <algorithm> // [Lead fix] 用于 std::max / std::clamp
#include <cmath>
// [Lead fix] Helios-V12 Phase A：移除过时 8x8 卡尔曼滞后与冗余启发式，直连局部步进结果并实施 5 帧 COAST->LOST

void StubTracker::setFrameSize(int width, int height) {
	width_ = width;
	height_ = height;
}

void StubTracker::setTrackHigh(double value) {
	highThreshold_ = std::clamp(value, 0.0, 1.0);
	if (lowThreshold_ > highThreshold_) {
		lowThreshold_ = highThreshold_;
	}
}

void StubTracker::setTrackLow(double value) {
	lowThreshold_ = std::clamp(value, 0.0, 1.0);
	if (highThreshold_ < lowThreshold_) {
		highThreshold_ = lowThreshold_;
	}
}

void StubTracker::setLostFrames(int frames) {
	lostFrames_ = std::clamp(frames, 1, 100);
}

// [Lead fix] 贴边时优先保留宽高并在画面内平移夹紧，避免缩成极小框
tt::Rect StubTracker::clampBoxToFrame(double cx, double cy, int w, int h) const {
	if (width_ > 0 && w > width_) w = width_;
	if (height_ > 0 && h > height_) h = height_;
	if (w < 1) w = 1;
	if (h < 1) h = 1;

	int rx = static_cast<int>(std::lround(cx - static_cast<double>(w) * 0.5));
	int ry = static_cast<int>(std::lround(cy - static_cast<double>(h) * 0.5));
	if (width_ > 0) rx = std::clamp(rx, 0, std::max(0, width_ - w));
	if (height_ > 0) ry = std::clamp(ry, 0, std::max(0, height_ - h));
	return { rx, ry, w, h };
}

tt::Rect StubTracker::predictSearchRegion() const {
	if (last_.state == 0 || last_.rect.w <= 0 || last_.rect.h <= 0) {
		return { 0, 0, width_, height_ };
	}
	// [Lead fix] 已跟踪/COAST 态返回局部窗口以路由至 Helios-V12 DCF 局部步进
	int marginX = std::max(last_.rect.w / 2, 32);
	int marginY = std::max(last_.rect.h / 2, 32);
	if (last_.state == 2) {
		marginX = static_cast<int>(marginX * 1.5);
		marginY = static_cast<int>(marginY * 1.5);
	}

	const int x1 = std::clamp(last_.rect.x - marginX, 0, width_);
	const int y1 = std::clamp(last_.rect.y - marginY, 0, height_);
	const int x2 = std::clamp(last_.rect.x + last_.rect.w + marginX, 0, width_);
	const int y2 = std::clamp(last_.rect.y + last_.rect.h + marginY, 0, height_);
	if (x2 <= x1 || y2 <= y1) {
		return { 0, 0, width_, height_ };
	}
	return { x1, y1, x2 - x1, y2 - y1 };
}

// [Lead fix] 记录最近一次有效跟踪框中心与宽高，供 COAST 冻结与短时 LOST 门控使用
void StubTracker::recordTrackedBox() {
	lastTrackW_ = last_.rect.w;
	lastTrackH_ = last_.rect.h;
	lastTrackCx_ = last_.rect.x + last_.rect.w * 0.5;
	lastTrackCy_ = last_.rect.y + last_.rect.h * 0.5;
}

// [Lead fix] 进入/维持 LOST 状态并递增连续丢失帧数，保留上次跟踪几何供短时门控
void StubTracker::resetToLost() {
	last_.state = 0;
	failRun_ = 0;
	reacqGap_ = 0;
	vx_ = 0.0;
	vy_ = 0.0;
	hasPendingReacq_ = false;
	++lostStreak_;
}

// [Lead fix] COAST 态：速度衰减 0.85 并冻结宽高为最近有效尺寸，仅外推中心
void StubTracker::enterCoast() {
	last_.state = 2;
	lostStreak_ = 0;
	vx_ *= 0.85;
	vy_ *= 0.85;
	cx_ += vx_;
	cy_ += vy_;
	const int w = (lastTrackW_ > 0) ? lastTrackW_ : std::max(16, last_.rect.w);
	const int h = (lastTrackH_ > 0) ? lastTrackH_ : std::max(16, last_.rect.h);
	last_.rect = clampBoxToFrame(cx_, cy_, w, h);
	cx_ = last_.rect.x + last_.rect.w * 0.5;
	cy_ = last_.rect.y + last_.rect.h * 0.5;
}

// [Lead fix] 短时 LOST(<=30 帧) 尺度比 [0.55, 1.80] 与空间走廊门控，阻止跨屏跳锁路人
bool StubTracker::passesShortLostGate(const tt::Rect& r, bool checkCorridor) const {
	if (!hasTrackedOnce_ || lostStreak_ > 30 || lastTrackW_ <= 0 || lastTrackH_ <= 0) {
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

// [Lead fix] Top-K 候选关联：LOST 态先过短时门控择优，跟踪态综合外观与位置/尺度代价
const tt::BBox* StubTracker::selectBestCandidate(const std::vector<tt::BBox>& candidates, bool isLost) const {
	if (candidates.empty()) return nullptr;
	if (isLost) {
		const tt::BBox* best = nullptr;
		for (const tt::BBox& c : candidates) {
			if (!std::isfinite(c.score)) continue; // [Lead fix] 过滤 NaN/Inf 异常分数
			if (!passesShortLostGate(c.rect, true)) continue;
			if (!best || c.score > best->score) best = &c;
		}
		return best;
	}

	const double refW = (lastTrackW_ > 0) ? static_cast<double>(lastTrackW_) : std::max(1.0, static_cast<double>(last_.rect.w));
	const double refH = (lastTrackH_ > 0) ? static_cast<double>(lastTrackH_) : std::max(1.0, static_cast<double>(last_.rect.h));
	const double refDiag = std::max(16.0, std::hypot(refW, refH));
	const double predCx = cx_ + vx_;
	const double predCy = cy_ + vy_;

	const tt::BBox* best = nullptr; // [Lead fix] 跳过非有限分数候选
	double bestCost = -1e9;
	for (const tt::BBox& c : candidates) {
		if (!std::isfinite(c.score)) continue; // [Lead fix] 过滤 NaN/Inf 异常分数
		double cost = c.score;
		const double ccx = c.rect.x + c.rect.w * 0.5;
		const double ccy = c.rect.y + c.rect.h * 0.5;
		const double dist = std::hypot(ccx - predCx, ccy - predCy);
		cost -= 0.15 * std::min(1.5, dist / refDiag);
		if (lastTrackW_ > 0 && lastTrackH_ > 0 && c.rect.w > 0 && c.rect.h > 0) {
			const double areaRatio = (static_cast<double>(c.rect.w) * c.rect.h) /
				(static_cast<double>(lastTrackW_) * lastTrackH_);
			const double scaleRatio = std::sqrt(std::max(1e-6, areaRatio));
			cost -= 0.20 * std::fabs(std::log(scaleRatio));
		}
		if (cost > bestCost) {
			bestCost = cost;
			best = &c;
		}
	}
	return best;
}

// [Lead fix] 两帧重捕候选空间与尺度一致性判据
bool StubTracker::isSpatiallyConsistent(const tt::Rect& a, const tt::Rect& b) {
	if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0) return false;
	const double areaA = static_cast<double>(a.w) * static_cast<double>(a.h);
	const double areaB = static_cast<double>(b.w) * static_cast<double>(b.h);
	if (areaA <= 0.0 || areaB <= 0.0) return false;
	const double areaRatio = areaB / areaA;
	if (areaRatio < 0.65 || areaRatio > 1.55) return false;

	const double acx = a.x + a.w * 0.5;
	const double acy = a.y + a.h * 0.5;
	const double bcx = b.x + b.w * 0.5;
	const double bcy = b.y + b.h * 0.5;
	const double dist = std::hypot(acx - bcx, acy - bcy);
	const double maxSide = static_cast<double>(std::max(std::max(a.w, a.h), std::max(b.w, b.h)));
	if (dist <= std::max(1.5 * maxSide, 48.0)) return true;

	const int ix1 = std::max(a.x, b.x);
	const int iy1 = std::max(a.y, b.y);
	const int ix2 = std::min(a.x + a.w, b.x + b.w);
	const int iy2 = std::min(a.y + a.h, b.y + b.h);
	const double inter = static_cast<double>(std::max(0, ix2 - ix1)) * static_cast<double>(std::max(0, iy2 - iy1));
	const double uni = areaA + areaB - inter;
	return (uni > 0.0) && (inter / uni >= 0.20);
}

// [Lead fix] 正式锁定或重捕成功：同步目标框与速度并重置失败计数，后续由 syncTrackState 热重置 DCF
void StubTracker::lockTarget(const tt::Rect& candRect) {
	const double initCx = candRect.x + candRect.w * 0.5;
	const double initCy = candRect.y + candRect.h * 0.5;
	last_.rect = clampBoxToFrame(initCx, initCy, candRect.w, candRect.h);
	cx_ = last_.rect.x + last_.rect.w * 0.5;
	cy_ = last_.rect.y + last_.rect.h * 0.5;
	vx_ = 0.0;
	vy_ = 0.0;
	recordTrackedBox();
	last_.state = 1;
	hasTrackedOnce_ = true;
	hasPendingReacq_ = false;
	lostStreak_ = 0;
	failRun_ = 0;
	reacqGap_ = 0;
}

// [Lead fix] LOST 重捕逻辑：高置信单帧直锁（final >= 0.68 或 final >= 0.58 且主次峰 margin >= 0.14），避免二次误杀；边缘分走 2 帧一致确认
void StubTracker::handleReacquire(const std::vector<tt::BBox>& candidates) {
	const tt::BBox* bestGated = selectBestCandidate(candidates, true);
	if (bestGated) {
		double margin = bestGated->score;
		for (const tt::BBox& c : candidates) {
			if (&c == bestGated || !std::isfinite(c.score)) continue; // [Lead fix] 忽略非有限分数干扰项
			const int ix1 = std::max(bestGated->rect.x, c.rect.x);
			const int iy1 = std::max(bestGated->rect.y, c.rect.y);
			const int ix2 = std::min(bestGated->rect.x + bestGated->rect.w, c.rect.x + c.rect.w);
			const int iy2 = std::min(bestGated->rect.y + bestGated->rect.h, c.rect.y + c.rect.h);
			const double inter = static_cast<double>(std::max(0, ix2 - ix1)) * static_cast<double>(std::max(0, iy2 - iy1));
			const double areaA = static_cast<double>(std::max(0, bestGated->rect.w)) * static_cast<double>(std::max(0, bestGated->rect.h));
			const double areaB = static_cast<double>(std::max(0, c.rect.w)) * static_cast<double>(std::max(0, c.rect.h));
			const double uni = areaA + areaB - inter;
			const double iou = (uni > 0.0) ? (inter / uni) : 0.0;
			if (iou < 0.20) {
				margin = std::min(margin, bestGated->score - c.score);
			}
		}
		const bool highConf = (bestGated->score >= 0.68) || (bestGated->score >= highThreshold_ && margin >= 0.14);
		if (highConf) {
			lockTarget(bestGated->rect);
			return;
		}
	}

	if (!hasTrackedOnce_) {
		if (bestGated && bestGated->score >= highThreshold_) {
			lockTarget(bestGated->rect);
			return;
		}
		last_.state = 0;
		++lostStreak_;
		return;
	}

	if (hasPendingReacq_) {
		const tt::BBox* confirmed = nullptr;
		for (const tt::BBox& c : candidates) {
			if (!std::isfinite(c.score) || c.score < highThreshold_) continue; // [Lead fix] 过滤非有限分数
			if (!isSpatiallyConsistent(pendingCand_, c.rect)) continue;
			if (!passesShortLostGate(c.rect, false)) continue;
			if (!confirmed || c.score > confirmed->score) confirmed = &c;
		}
		if (confirmed) {
			lockTarget(confirmed->rect);
			return;
		}
	}

	if (bestGated && bestGated->score >= highThreshold_) {
		pendingCand_ = bestGated->rect;
		hasPendingReacq_ = true;
		reacqGap_ = 0;
	} else if (hasPendingReacq_ && reacqGap_ == 0) {
		reacqGap_ = 1;
	} else {
		hasPendingReacq_ = false;
		reacqGap_ = 0;
	}
	last_.state = 0;
	++lostStreak_;
}

// [Lead fix] Helios-V12 Phase A 状态步进：接受态直连局部精修框；连续失败 lostFrames_(默认 5) 帧由 COAST 转 LOST
void StubTracker::update(const std::vector<tt::BBox>& candidates) {
	if (candidates.empty()) {
		if (last_.state == 0) {
			if (hasPendingReacq_ && reacqGap_ == 0) {
				reacqGap_ = 1;
				++lostStreak_;
				return;
			}
			resetToLost();
			return;
		}
		++failRun_;
		if (failRun_ >= lostFrames_ || last_.rect.w <= 0 || last_.rect.h <= 0) {
			resetToLost();
		} else {
			enterCoast();
		}
		return;
	}

	if (last_.state == 0 || last_.rect.w <= 0 || last_.rect.h <= 0) {
		handleReacquire(candidates);
		return;
	}

	const tt::BBox* best = selectBestCandidate(candidates, false);
	if (!best) {
		resetToLost();
		return;
	}

	if (best->score >= highThreshold_) {
		const double newCx = best->rect.x + best->rect.w * 0.5;
		const double newCy = best->rect.y + best->rect.h * 0.5;
		vx_ = 0.65 * vx_ + 0.35 * (newCx - cx_);
		vy_ = 0.65 * vy_ + 0.35 * (newCy - cy_);
		last_.rect = clampBoxToFrame(newCx, newCy, best->rect.w, best->rect.h);
		cx_ = last_.rect.x + last_.rect.w * 0.5;
		cy_ = last_.rect.y + last_.rect.h * 0.5;
		recordTrackedBox();
		last_.state = 1;
		failRun_ = 0;
		lostStreak_ = 0;
		return;
	}

	++failRun_;
	if (failRun_ >= lostFrames_) {
		resetToLost();
	} else {
		enterCoast();
	}
}

tt::TrackResult StubTracker::result() const {
	return last_;
}
