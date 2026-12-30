#include<QApplication>
#include<QCoreApplication>	// [Lead fix] 用于读取可执行文件目录与命令行参数
#include<QMainWindow>
#include<QDebug>
#include<QDir>				// [Lead fix] 用于向上多级查找资源文件
#include<QFileInfo>			// [Lead fix] 用于判断候选资源路径是否存在
#include<QMetaObject>		// [Lead fix] 用于跨线程 QueuedConnection 推送帧到 UI
#include<QStringList>		// [Lead fix] 用于解析命令行参数
#include<QThread>			// [Lead fix] 独立视频解码与算法工作线程
#include<QTimer>
#include<algorithm>			// [Lead fix] 用于 std::clamp / std::min / std::max
#include<atomic>			// [Lead fix] 原子共享 UI 滑块参数与渲染背压计数
#include<chrono>
#include<cmath>				// [Lead fix] 用于 std::lround
#include<opencv2/opencv.hpp>
#include"Pipeline.h"
#include"StubTracker.h"
#include"NccDetector.h"
#include"ScreenView.h"
using namespace std;
using namespace tt;

static Image matToImage(const cv::Mat& bgr) {
	Image img;
	img.width = bgr.cols;
	img.height = bgr.rows;
	img.data.resize((size_t)img.width * img.height);

	// [Lead fix] 兼容单通道灰度图，避免非 3 通道输入越界
	if (bgr.channels() == 1) {
		for (int y = 0; y < bgr.rows; ++y) {
			const unsigned char* p = bgr.ptr<unsigned char>(y);
			for (int x = 0; x < bgr.cols; ++x) {
				img.data[(size_t)y * img.width + x] = p[x];
			}
		}
		return img;
	}

	for (int y = 0; y < bgr.rows; ++y) {
		const cv::Vec3b* p = bgr.ptr<cv::Vec3b>(y);
		for (int x = 0; x < bgr.cols; ++x) {
			int b = p[x][0], g = p[x][1], r = p[x][2];
			img.data[(size_t)y * img.width + x] = (unsigned char)((r * 77 + g * 150 + b * 29) >> 8);
		}
	}
	return img;
}

static Image downsample(const Image& s, int f) {
	if (f <= 1) return s;
	Image d;
	d.width = s.width / f;
	d.height = s.height / f;
	d.data.resize((size_t)d.width * d.height);
	for (int y = 0; y < d.height; ++y)
		for (int x = 0; x < d.width; ++x) {
			int sum = 0;
			for (int j = 0; j < f; ++j)
				for (int i = 0; i < f; ++i)
					sum += s.at(x * f + i, y * f + j);
			d.data[(size_t)y * d.width + x] = (unsigned char)(sum / (f * f));
		}
	return d;
}

// [Lead fix] 按视频宽度自适应计算降采样倍率（1280->2, 1920->3, 2560->4），并保护小模板最短边 >= 16
static int computeAdaptiveDs(int frameW, int templW, int templH) {
	const int safeW = (frameW > 0) ? frameW : 1280;
	int ds = std::clamp(static_cast<int>(std::lround(safeW / 640.0)), 1, 6);
	if (std::min(templW, templH) >= 16) {
		while (ds > 1 && std::min(templW / ds, templH / ds) < 16) {
			--ds;
		}
	}
	return ds;
}

constexpr bool kEnableTracker = true;	// 临时开关：false=纯检测，true=检测+跟踪

class LoggingDetector : public IDetector {
public:
	explicit LoggingDetector(IDetector* inner) : inner_(inner) {}
	void setTemplate(const Image& templ) override { inner_->setTemplate(templ); }
	vector<BBox> detect(const Image& frame, const Rect& searchRegion) override {
		lastRegion = searchRegion;
		vector<BBox> boxes = inner_->detect(frame, searchRegion);
		lastCandCount = boxes.size();
		lastTopScore = 0.0;
		for (const auto& b : boxes) {
			if (b.score > lastTopScore) lastTopScore = b.score;
		}
		return boxes;
	}
	Rect lastRegion{};
	size_t lastCandCount = 0;
	double lastTopScore = 0.0;
private:
	IDetector* inner_;
};

// [Lead fix] UI 线程与工作线程共享的原子参数，防止与 pipeline.process() 产生数据竞争
struct SharedParams {
	std::atomic<double> nccThreshold{ 0.40 };
	std::atomic<double> trackHigh{ 0.60 };
	std::atomic<double> trackLow{ 0.40 };
	std::atomic<int> lostFrames{ 8 };
	std::atomic<bool> dirty{ true };
};

// [Lead fix] 工作线程独占的解码与算法上下文
struct WorkerState {
	NccDetector detector;
	LoggingDetector loggedDetector{ &detector };
	StubTracker tracker;
	Pipeline pipeline;
	cv::VideoCapture cap;
	SharedParams params;
	std::atomic<int> pendingUiFrames{ 0 };
	int ds = 2;	// [Lead fix] 自适应降采样倍率
	int frameIdx = 0;
	int lostStreak = 0;
};

// [Lead fix] 从当前工作目录和程序所在目录向上最多 4 级查找资源文件
static QString findAssetPath(const QString& relPath) {
	const QStringList roots = { QDir::currentPath(), QCoreApplication::applicationDirPath() };
	for (const QString& root : roots) {
		QDir dir(root);
		for (int level = 0; level <= 4; ++level) {
			const QString candidate = dir.filePath(relPath);
			const QFileInfo info(candidate);
			// 找到存在的常规文件即返回规范路径
			if (info.exists() && info.isFile()) {
				return QDir::cleanPath(info.absoluteFilePath());
			}
			if (!dir.cdUp()) break;
		}
	}
	return {};
}

// [Lead fix] 将 QString 路径转为 Windows 本地窄字符路径，兼容含中文目录的 OpenCV 读取
static std::string toOpenCvPath(const QString& path) {
	return QDir::toNativeSeparators(path).toLocal8Bit().toStdString();
}

// [Lead fix] 在每帧算法执行前，将 UI 原子参数同步到检测器与跟踪器
static void syncParams(SharedParams& params, NccDetector& detector, StubTracker& tracker) {
	if (!params.dirty.exchange(false, std::memory_order_acq_rel)) return;
	detector.setScoreThreshold(params.nccThreshold.load(std::memory_order_relaxed));
	tracker.setTrackLow(params.trackLow.load(std::memory_order_relaxed));
	tracker.setTrackHigh(params.trackHigh.load(std::memory_order_relaxed));
	tracker.setLostFrames(params.lostFrames.load(std::memory_order_relaxed));
}

// [Lead fix] 绑定 4 个 UI 滑块到原子共享参数，避免在 UI 线程直接修改后端对象
static void connectSliderParams(ScreenView* view, SharedParams& params) {
	QObject::connect(view, &ScreenView::nccThresholdChanged, [&params](double v) {
		params.nccThreshold.store(v, std::memory_order_relaxed);
		params.dirty.store(true, std::memory_order_release);
	});
	QObject::connect(view, &ScreenView::trackHighChanged, [&params](double v) {
		params.trackHigh.store(v, std::memory_order_relaxed);
		params.dirty.store(true, std::memory_order_release);
	});
	QObject::connect(view, &ScreenView::trackLowChanged, [&params](double v) {
		params.trackLow.store(v, std::memory_order_relaxed);
		params.dirty.store(true, std::memory_order_release);
	});
	QObject::connect(view, &ScreenView::lostFramesChanged, [&params](int v) {
		params.lostFrames.store(v, std::memory_order_relaxed);
		params.dirty.store(true, std::memory_order_release);
	});
}

// [Lead fix] 跟踪高置信帧执行在线更新（>=0.70 保存高分快照），连续丢失每 15 帧交替切换快照与初始模板
static void maintainTemplate(WorkerState& state, const Image& small, const TrackResult& r) {
	const double topScore = state.loggedDetector.lastTopScore;
	if (r.state == 1 && topScore >= 0.55) {
		// 按 alpha=0.15, beta=0.05 更新模板；高分帧(>=0.70)保存最新高分快照
		const bool saveSnapshot = (topScore >= 0.70);
		state.detector.updateTemplate(small, r.rect, 0.15, 0.05, saveSnapshot);
	}
	if (r.state == 0) {
		++state.lostStreak;
		if (state.lostStreak > 0 && state.lostStreak % 15 == 0) {
			// 每满 15 帧交替切换模板：奇数次(15/45/75...)用高分快照（无快照回退初始模板），偶数次(30/60/90...)用初始模板
			if ((state.lostStreak / 15) % 2 == 1) {
				if (state.detector.useLastGoodTemplate()) {
					qDebug().noquote() << QString("[Template] lostStreak=%1, useLastGoodTemplate()").arg(state.lostStreak);
				} else {
					state.detector.resetToInitTemplate();
					qDebug().noquote() << QString("[Template] lostStreak=%1, no snapshot -> resetToInitTemplate()").arg(state.lostStreak);
				}
			} else {
				state.detector.resetToInitTemplate();
				qDebug().noquote() << QString("[Template] lostStreak=%1, resetToInitTemplate()").arg(state.lostStreak);
			}
		}
	} else {
		state.lostStreak = 0;
	}
}

// [Lead fix] 2K/4K 显示帧等比缩放到宽 1280 再转 QImage，并通过 QueuedConnection 推送到主线程
static void pushFrameToView(WorkerState& state, ScreenView* view, const cv::Mat& frame,
	const TrackResult& r, double ms) {
	// 控制 UI 队列待渲染帧数不超过 2，避免拖动窗口时内存堆积
	if (QThread::currentThread()->isInterruptionRequested()) return;
	if (state.pendingUiFrames.load(std::memory_order_relaxed) >= 2) return;

	// 仅在送显前缩小超宽视频帧防卡顿，跟踪内核与日志坐标保持原图坐标系不变
	cv::Mat scaledMat;
	const cv::Mat* dispPtr = &frame;
	double dispScale = 1.0;
	if (frame.cols > 1280) {
		const int dispH = std::max(1, static_cast<int>(std::lround(frame.rows * (1280.0 / frame.cols))));
		cv::resize(frame, scaledMat, cv::Size(1280, dispH), 0.0, 0.0, cv::INTER_LINEAR);
		dispPtr = &scaledMat;
		dispScale = static_cast<double>(scaledMat.cols) / static_cast<double>(frame.cols);
	}

	const QImage::Format fmt = (dispPtr->channels() == 1) ? QImage::Format_Grayscale8 : QImage::Format_BGR888;
	QImage qimg = QImage(dispPtr->data, dispPtr->cols, dispPtr->rows, (int)dispPtr->step, fmt).copy();
	const double boxScale = static_cast<double>(state.ds) * dispScale;
	const QRect box(
		static_cast<int>(std::lround(r.rect.x * boxScale)),
		static_cast<int>(std::lround(r.rect.y * boxScale)),
		static_cast<int>(std::lround(r.rect.w * boxScale)),
		static_cast<int>(std::lround(r.rect.h * boxScale)));
	const int st = static_cast<int>(r.state);
	const double score = state.loggedDetector.lastTopScore;

	state.pendingUiFrames.fetch_add(1, std::memory_order_relaxed);
	// 通过 QueuedConnection 将帧图与 HUD 指标交给主线程单次刷新
	QMetaObject::invokeMethod(
		view,
		[view, qimg, box, st, score, ms, &pending = state.pendingUiFrames]() {
			pending.fetch_sub(1, std::memory_order_relaxed);
			view->setFrame(qimg, box, st, score, ms);
		},
		Qt::QueuedConnection);
}

// [Lead fix] 工作线程单帧处理：解码、降采样、检测/跟踪、模板维护与跨线程推送渲染
static void processOneFrame(WorkerState& state, ScreenView* view, QTimer* workerTimer) {
	if (QThread::currentThread()->isInterruptionRequested()) return;

	// 每帧开始前同步最新滑块参数
	syncParams(state.params, state.detector, state.tracker);

	cv::Mat frame;
	if (!state.cap.read(frame) || frame.empty()) {
		workerTimer->stop();
		return;
	}

	// [Lead fix] 使用自适应 ds 对当前帧降采样
	Image small = downsample(matToImage(frame), state.ds);
	const auto t0 = std::chrono::steady_clock::now();
	TrackResult r{};
	if (kEnableTracker) {
		r = state.pipeline.process(small);
		maintainTemplate(state, small, r);
	} else {
		vector<BBox> boxes = state.loggedDetector.detect(small, { 0, 0, small.width, small.height });
		if (!boxes.empty()) {
			const BBox* best = &boxes[0];
			for (const auto& b : boxes) {
				if (b.score > best->score) best = &b;
			}
			r.rect = best->rect;
			r.state = 1;
		}
	}

	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	// 日志中的 box 严格保持原图坐标系（r.rect * state.ds）
	qDebug().noquote() << QString("frame=%1 mode=%2 state=%3 score=%4 cand=%5 search=%6x%7 box=(%8,%9,%10x%11) time=%12ms")
		.arg(state.frameIdx)
		.arg(kEnableTracker ? "track" : "detect")
		.arg(r.state)
		.arg(state.loggedDetector.lastTopScore, 0, 'f', 3)
		.arg(state.loggedDetector.lastCandCount)
		.arg(state.loggedDetector.lastRegion.w).arg(state.loggedDetector.lastRegion.h)
		.arg(r.rect.x * state.ds).arg(r.rect.y * state.ds).arg(r.rect.w * state.ds).arg(r.rect.h * state.ds)
		.arg(ms, 0, 'f', 1);
	++state.frameIdx;

	pushFrameToView(state, view, frame, r, ms);
}

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

	// [Lead fix] 解析命令行参数，未传参时自动向上查找 testuse/test.png 与 testuse/test.mp4
	const QStringList args = QCoreApplication::arguments();
	const QString templatePath = (args.size() >= 2 && !args[1].isEmpty()) ? args[1] : findAssetPath("testuse/test.png");
	const QString videoPath = (args.size() >= 3 && !args[2].isEmpty()) ? args[2] : findAssetPath("testuse/test.mp4");

	cv::Mat ref = templatePath.isEmpty() ? cv::Mat() : cv::imread(toOpenCvPath(templatePath));
	if (ref.empty()) {
		qDebug() << "无法读取参考图:" << templatePath;
		return -1;
	}

	WorkerState state;
	if (videoPath.isEmpty() || !state.cap.open(toOpenCvPath(videoPath))) {
		qDebug() << "无法打开视频:" << videoPath;
		return -1;
	}

	// [Lead fix] 按视频分辨率与模板尺寸计算自适应 ds，再初始化降采样参考模板
	const int videoW = static_cast<int>(state.cap.get(cv::CAP_PROP_FRAME_WIDTH));
	const int videoH = static_cast<int>(state.cap.get(cv::CAP_PROP_FRAME_HEIGHT));
	state.ds = computeAdaptiveDs(videoW, ref.cols, ref.rows);
	qDebug().noquote() << QString("[Init] video=%1x%2 template=%3x%4 ds=%5")
		.arg(videoW).arg(videoH).arg(ref.cols).arg(ref.rows).arg(state.ds);

	state.detector.setTemplate(downsample(matToImage(ref), state.ds));
	// [Lead fix] 显式同步后端与 UI 滑块初值（满足 ncc <= trackLow <= trackHigh）
	syncParams(state.params, state.detector, state.tracker);
	state.pipeline.setDetector(&state.loggedDetector);
	state.pipeline.setTracker(&state.tracker);

	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(1000, 660);
	ScreenView* view = new ScreenView(&window);
	window.setCentralWidget(view);
	connectSliderParams(view, state.params);

	// [Lead fix] 将解码与算法迁入独立 QThread（33ms 节拍），避免重检阻塞 UI 交互
	QThread workerThread;
	QObject* workerCtx = new QObject();
	QTimer* workerTimer = new QTimer(workerCtx);
	workerTimer->setInterval(33);
	workerCtx->moveToThread(&workerThread);

	QObject::connect(&workerThread, &QThread::started, workerCtx, [workerTimer, &workerThread]() {
		if (QThread::currentThread()->isInterruptionRequested()) {
			workerThread.quit();
			return;
		}
		workerTimer->start();
	});
	QObject::connect(workerTimer, &QTimer::timeout, workerCtx, [&state, view, workerTimer]() {
		processOneFrame(state, view, workerTimer);
	});

	// [Lead fix] 窗口关闭时优雅停表、退出并等待工作线程结束，避免析构崩溃
	auto stopWorker = [&workerThread, workerCtx, workerTimer]() {
		if (!workerThread.isRunning()) return;
		workerThread.requestInterruption();
		QMetaObject::invokeMethod(workerCtx, [workerTimer, &workerThread]() {
			workerTimer->stop();
			workerThread.quit();
		}, Qt::QueuedConnection);
		workerThread.wait();
	};
	QObject::connect(&app, &QCoreApplication::aboutToQuit, stopWorker);

	workerThread.start();
	window.show();

	const int exitCode = app.exec();	// 进入Qt事件循环
	stopWorker();
	delete workerCtx;
	return exitCode;
}