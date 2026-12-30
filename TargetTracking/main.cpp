#include<QApplication>
#include<QByteArray>		// [Lead fix] 用于 QFile 读入模板字节流供 cv::imdecode 解码
#include<QCoreApplication>	// [Lead fix] 用于读取可执行文件目录与命令行参数
#include<QDebug>
#include<QDir>				// [Lead fix] 用于向上多级查找资源文件与计算相对路径
#include<QFile>				// [Lead fix] 用于按字节读取含中文/空格路径的模板图片
#include<QFileDialog>		// [Lead fix] 用于导入视频与模板图文件对话框
#include<QFileInfo>			// [Lead fix] 用于判断候选资源路径是否存在及提取文件名
#include<QLabel>			// [Lead fix] 用于工具栏模板缩略图与当前素材信息显示
#include<QMainWindow>
#include<QMessageBox>		// [Lead fix] 用于解码失败时的友好警告弹窗
#include<QMetaObject>		// [Lead fix] 用于跨线程 QueuedConnection 推送帧与状态
#include<QPixmap>			// [Lead fix] 用于渲染模板缩略图预览
#include<QPushButton>		// [Lead fix] 用于导入视频/导入模板/暂停/重播按钮
#include<QStatusBar>		// [Lead fix] 用于底部状态栏提示分辨率、DS 与运行状态
#include<QStringList>		// [Lead fix] 用于解析命令行参数
#include<QThread>			// [Lead fix] 独立视频解码与算法工作线程
#include<QTimer>
#include<QToolBar>			// [Lead fix] 用于顶部交互工具栏布局
#include<algorithm>			// [Lead fix] 用于 std::clamp / std::min / std::max
#include<atomic>			// [Lead fix] 原子共享 UI 滑块参数、暂停状态与会话代次
#include<chrono>
#include<cmath>				// [Lead fix] 用于 std::lround
#include<cstdint>			// [Lead fix] 用于会话代次计数 uint64_t
#include<string>			// [Lead fix] 用于 OpenCV 路径字符串构造
#include<vector>			// [Lead fix] 显式包含 std::vector，移除 using namespace
#include<opencv2/opencv.hpp>
#include"Pipeline.h"
#include"StubTracker.h"
#include"NccDetector.h"
#include"ScreenView.h"

// [Lead fix] 移除 using namespace，统一显式使用 std:: 与 tt:: 限定名
static tt::Image matToImage(const cv::Mat& bgr) {
	tt::Image img;
	img.width = bgr.cols;
	img.height = bgr.rows;
	img.data.resize(static_cast<size_t>(img.width) * static_cast<size_t>(img.height));

	// [Lead fix] 兼容单通道灰度图，避免非 3 通道输入越界
	if (bgr.channels() == 1) {
		for (int y = 0; y < bgr.rows; ++y) {
			const unsigned char* p = bgr.ptr<unsigned char>(y);
			for (int x = 0; x < bgr.cols; ++x) {
				img.data[static_cast<size_t>(y) * img.width + x] = p[x];
			}
		}
		return img;
	}

	for (int y = 0; y < bgr.rows; ++y) {
		const cv::Vec3b* p = bgr.ptr<cv::Vec3b>(y);
		for (int x = 0; x < bgr.cols; ++x) {
			const int b = p[x][0], g = p[x][1], r = p[x][2];
			img.data[static_cast<size_t>(y) * img.width + x] = static_cast<unsigned char>((r * 77 + g * 150 + b * 29) >> 8);
		}
	}
	return img;
}

// [Lead fix] 盒式均值降采样（显式使用 tt::Image）
static tt::Image downsample(const tt::Image& s, int f) {
	if (f <= 1) return s;
	tt::Image d;
	d.width = s.width / f;
	d.height = s.height / f;
	d.data.resize(static_cast<size_t>(d.width) * static_cast<size_t>(d.height));
	for (int y = 0; y < d.height; ++y) {
		for (int x = 0; x < d.width; ++x) {
			int sum = 0;
			for (int j = 0; j < f; ++j) {
				for (int i = 0; i < f; ++i) {
					sum += s.at(x * f + i, y * f + j);
				}
			}
			d.data[static_cast<size_t>(y) * d.width + x] = static_cast<unsigned char>(sum / (f * f));
		}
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
	void setTemplate(const tt::Image& templ) override { inner_->setTemplate(templ); }
	std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override {
		lastRegion = searchRegion;
		std::vector<tt::BBox> boxes = inner_->detect(frame, searchRegion);
		lastCandCount = boxes.size();
		lastTopScore = 0.0;
		for (const auto& b : boxes) {
			if (b.score > lastTopScore) lastTopScore = b.score;
		}
		return boxes;
	}
	tt::Rect lastRegion{};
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

// [Lead fix] 工作线程独占的解码与算法上下文（支持安全热切换、暂停与代次防串帧）
struct WorkerState {
	NccDetector detector;
	LoggingDetector loggedDetector{ &detector };
	StubTracker tracker;
	Pipeline pipeline;
	cv::VideoCapture cap;
	SharedParams params;
	std::atomic<int> pendingUiFrames{ 0 };
	std::atomic<bool> paused{ false };
	std::atomic<std::uint64_t> sessionGen{ 0 };
	int ds = 2;	// [Lead fix] 自适应降采样倍率
	int frameIdx = 0;
	int videoW = 0;
	int videoH = 0;
	QString videoPath;
	QString templatePath;
	cv::Mat templateMat;
	bool hasVideo = false;
	bool hasTemplate = false;
};

// [Lead fix] 从当前工作目录和程序所在目录向上最多 4 级查找资源文件
static QString findAssetPath(const QString& relPath) {
	const QStringList roots = { QDir::currentPath(), QCoreApplication::applicationDirPath() };
	for (const QString& root : roots) {
		QDir dir(root);
		for (int level = 0; level <= 4; ++level) {
			const QString candidate = dir.filePath(relPath);
			const QFileInfo info(candidate);
			if (info.exists() && info.isFile()) {
				return QDir::cleanPath(info.absoluteFilePath());
			}
			if (!dir.cdUp()) break;
		}
	}
	return {};
}

// [Lead fix] 查找默认导入目录 testuse/（向上最多 4 级），找不到时回退当前目录
static QString findDefaultAssetDir() {
	const QStringList roots = { QDir::currentPath(), QCoreApplication::applicationDirPath() };
	for (const QString& root : roots) {
		QDir dir(root);
		for (int level = 0; level <= 4; ++level) {
			const QString candidate = dir.filePath("testuse");
			const QFileInfo info(candidate);
			if (info.exists() && info.isDir()) {
				return QDir::cleanPath(info.absoluteFilePath());
			}
			if (!dir.cdUp()) break;
		}
	}
	return QDir::currentPath();
}

// [Lead fix] 判断路径是否仅含 ASCII 字符，优先供 OpenCV FFMPEG 使用纯 ASCII 相对路径
static bool isPureAscii(const QString& text) {
	for (const QChar ch : text) {
		if (ch.unicode() >= 128) return false;
	}
	return true;
}

// [Lead fix] 通过 QFile + cv::imdecode 解码模板图，彻底兼容中文路径与空格文件名
static cv::Mat loadTemplateMat(const QString& path) {
	if (path.isEmpty()) return {};
	QFile file(path);
	if (!file.open(QIODevice::ReadOnly)) return {};
	const QByteArray bytes = file.readAll();
	if (bytes.isEmpty()) return {};

	std::vector<unsigned char> buf(
		reinterpret_cast<const unsigned char*>(bytes.constData()),
		reinterpret_cast<const unsigned char*>(bytes.constData()) + bytes.size());
	cv::Mat mat = cv::imdecode(buf, cv::IMREAD_COLOR);
	if (mat.empty()) {
		mat = cv::imdecode(buf, cv::IMREAD_UNCHANGED);
	}
	if (!mat.empty() && mat.channels() == 4) {
		cv::Mat bgr;
		cv::cvtColor(mat, bgr, cv::COLOR_BGRA2BGR);
		return bgr;
	}
	return mat;
}

// [Lead fix] 优先使用相对当前目录的纯 ASCII 路径或本地窄字符路径，以 FFMPEG 优先、CAP_ANY 兜底打开视频
static bool openVideoCapture(cv::VideoCapture& cap, const QString& path) {
	cap.release();
	if (path.isEmpty()) return false;

	std::vector<std::string> candidates;
	auto addUnique = [&candidates](const std::string& s) {
		if (s.empty()) return;
		if (std::find(candidates.begin(), candidates.end(), s) == candidates.end()) {
			candidates.push_back(s);
		}
	};

	const QString relPath = QDir::current().relativeFilePath(path);
	if (!relPath.isEmpty() && isPureAscii(relPath) && QFileInfo::exists(relPath)) {
		addUnique(relPath.toStdString());
	}
	const QString nativePath = QDir::toNativeSeparators(path);
	addUnique(nativePath.toLocal8Bit().toStdString());
	addUnique(nativePath.toUtf8().toStdString());

	for (const std::string& cand : candidates) {
		if (cap.open(cand, cv::CAP_FFMPEG) && cap.isOpened()) return true;
		cap.release();
	}
	for (const std::string& cand : candidates) {
		if (cap.open(cand, cv::CAP_ANY) && cap.isOpened()) return true;
		cap.release();
	}
	return false;
}

// [Lead fix] 预探测视频是否可正常打开并解码首帧，避免切换失败破坏当前播放会话
static bool probeVideoFile(const QString& path, cv::Mat* firstFrameOut) {
	cv::VideoCapture probe;
	if (!openVideoCapture(probe, path)) return false;
	cv::Mat frame;
	if (!probe.read(frame) || frame.empty()) return false;
	if (firstFrameOut) *firstFrameOut = frame;
	return true;
}

// [Lead fix] 将 cv::Mat 安全转为独立拥有的 QImage（支持单通道灰度与 3 通道 BGR）
static QImage matToQImage(const cv::Mat& mat) {
	if (mat.empty()) return {};
	if (mat.channels() == 1) {
		return QImage(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8).copy();
	}
	if (mat.channels() == 3) {
		return QImage(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_BGR888).copy();
	}
	cv::Mat bgr;
	cv::cvtColor(mat, bgr, cv::COLOR_BGRA2BGR);
	return QImage(bgr.data, bgr.cols, bgr.rows, static_cast<int>(bgr.step), QImage::Format_BGR888).copy();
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

// [Lead fix] 2K/4K 显示帧等比缩放到宽 1280 再转 QImage，并通过 QueuedConnection 推送到主线程
static void pushFrameToView(WorkerState& state, ScreenView* view, const cv::Mat& frame,
	const tt::TrackResult& r, double ms, std::uint64_t gen) {
	if (QThread::currentThread()->isInterruptionRequested()) return;
	if (gen != state.sessionGen.load(std::memory_order_acquire)) return;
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

	const QImage qimg = matToQImage(*dispPtr);
	const double boxScale = static_cast<double>(state.ds) * dispScale;
	const QRect box(
		static_cast<int>(std::lround(r.rect.x * boxScale)),
		static_cast<int>(std::lround(r.rect.y * boxScale)),
		static_cast<int>(std::lround(r.rect.w * boxScale)),
		static_cast<int>(std::lround(r.rect.h * boxScale)));
	const int st = static_cast<int>(r.state);
	const double score = state.loggedDetector.lastTopScore;

	state.pendingUiFrames.fetch_add(1, std::memory_order_relaxed);
	// [Lead fix] 通过 sessionGen 过滤热切换前残留的队列帧，防止旧视频闪烁覆盖新画面
	QMetaObject::invokeMethod(
		view,
		[view, qimg, box, st, score, ms, gen, &state]() {
			state.pendingUiFrames.fetch_sub(1, std::memory_order_relaxed);
			if (gen != state.sessionGen.load(std::memory_order_acquire)) return;
			view->setFrame(qimg, box, st, score, ms);
		},
		Qt::QueuedConnection);
}

// [Lead fix] 工作线程单帧处理：解码、降采样、彩色软色度同步、检测/跟踪与跨线程推送渲染
static void processOneFrame(WorkerState& state, ScreenView* view, QTimer* workerTimer,
	QPushButton* btnPause, QStatusBar* statusBar) {
	if (QThread::currentThread()->isInterruptionRequested()) return;
	if (state.paused.load(std::memory_order_relaxed)) return;

	const std::uint64_t gen = state.sessionGen.load(std::memory_order_acquire);
	syncParams(state.params, state.detector, state.tracker);

	cv::Mat frame;
	if (!state.cap.read(frame) || frame.empty()) {
		workerTimer->stop();
		// [Lead fix] 视频播放到达末尾时通知主线程更新状态提示
		QMetaObject::invokeMethod(
			view,
			[gen, &state, btnPause, statusBar]() {
				if (gen != state.sessionGen.load(std::memory_order_acquire)) return;
				btnPause->setText("暂停");
				btnPause->setEnabled(false);
				statusBar->showMessage("播放完成，可点击“重播”或导入新素材");
			},
			Qt::QueuedConnection);
		return;
	}

	tt::Image small = downsample(matToImage(frame), state.ds);
	// [Lead fix] 若输入为 3 通道彩色帧，同步提供降采样 BGR 给 Staple 有界软色度重排
	cv::Mat smallBgr;
	if (frame.channels() == 3 && small.width > 0 && small.height > 0) {
		cv::resize(frame, smallBgr, cv::Size(small.width, small.height), 0.0, 0.0, cv::INTER_AREA);
		state.detector.setColorFrame(smallBgr.data, smallBgr.cols, smallBgr.rows, static_cast<int>(smallBgr.step));
	} else {
		state.detector.clearColorFrame();
	}

	const auto t0 = std::chrono::steady_clock::now();
	tt::TrackResult r{};
	if (kEnableTracker) {
		r = state.pipeline.process(small);
		state.detector.syncTrackState(small, r.rect, static_cast<int>(r.state));
	} else {
		std::vector<tt::BBox> boxes = state.loggedDetector.detect(small, { 0, 0, small.width, small.height });
		if (!boxes.empty()) {
			const tt::BBox* best = &boxes[0];
			for (const auto& b : boxes) {
				if (b.score > best->score) best = &b;
			}
			r.rect = best->rect;
			r.state = 1;
		}
	}
	state.detector.clearColorFrame();

	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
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

	pushFrameToView(state, view, frame, r, ms, gen);
}

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

	WorkerState state;
	state.pipeline.setDetector(&state.loggedDetector);
	state.pipeline.setTracker(&state.tracker);

	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(1040, 720);
	ScreenView* view = new ScreenView(&window);
	window.setCentralWidget(view);
	connectSliderParams(view, state.params);

	// [Lead fix] 构建顶部素材导入与播放控制工具栏
	QToolBar* toolbar = new QToolBar("控制栏", &window);
	toolbar->setMovable(false);
	toolbar->setFloatable(false);
	QPushButton* btnImportVideo = new QPushButton("导入视频", toolbar);
	QPushButton* btnImportTempl = new QPushButton("导入模板", toolbar);
	QPushButton* btnPause = new QPushButton("暂停", toolbar);
	QPushButton* btnReplay = new QPushButton("重播", toolbar);
	btnPause->setEnabled(false);
	btnReplay->setEnabled(false);

	QLabel* thumbLabel = new QLabel("无模板", toolbar);
	thumbLabel->setFixedSize(44, 44);
	thumbLabel->setAlignment(Qt::AlignCenter);
	thumbLabel->setStyleSheet("QLabel { border: 1px solid #666; background: #222; color: #aaa; font-size: 10px; }");

	QLabel* infoLabel = new QLabel("待导入素材", toolbar);
	infoLabel->setContentsMargins(8, 0, 8, 0);

	toolbar->addWidget(btnImportVideo);
	toolbar->addWidget(btnImportTempl);
	toolbar->addSeparator();
	toolbar->addWidget(btnPause);
	toolbar->addWidget(btnReplay);
	toolbar->addSeparator();
	toolbar->addWidget(thumbLabel);
	toolbar->addWidget(infoLabel);
	window.addToolBar(Qt::TopToolBarArea, toolbar);

	QStatusBar* statusBar = window.statusBar();
	statusBar->showMessage("待导入素材：请点击上方按钮导入视频与模板图");

	// [Lead fix] 独立后台解码与跟踪线程（33ms 节拍）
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
	QObject::connect(workerTimer, &QTimer::timeout, workerCtx, [&state, view, workerTimer, btnPause, statusBar]() {
		processOneFrame(state, view, workerTimer, btnPause, statusBar);
	});

	// [Lead fix] 线程安全停机：递增代次、请求中断、停止计时器并 wait() 等待后台线程彻底退出
	auto stopWorker = [&workerThread, workerCtx, workerTimer, &state]() {
		state.sessionGen.fetch_add(1, std::memory_order_acq_rel);
		if (!workerThread.isRunning()) return;
		workerThread.requestInterruption();
		QMetaObject::invokeMethod(workerCtx, [workerTimer, &workerThread]() {
			workerTimer->stop();
			workerThread.quit();
		}, Qt::QueuedConnection);
		workerThread.wait();
	};
	QObject::connect(&app, &QCoreApplication::aboutToQuit, stopWorker);

	// [Lead fix] 刷新工具栏文件名提示与模板缩略图预览
	auto updateAssetUi = [&state, thumbLabel, infoLabel, btnPause, btnReplay]() {
		const QString vName = state.hasVideo ? QFileInfo(state.videoPath).fileName() : "未导入";
		const QString tName = state.hasTemplate ? QFileInfo(state.templatePath).fileName() : "未导入";
		if (state.hasTemplate && !state.templateMat.empty()) {
			const QPixmap pix = QPixmap::fromImage(matToQImage(state.templateMat))
				.scaled(42, 42, Qt::KeepAspectRatio, Qt::SmoothTransformation);
			thumbLabel->setPixmap(pix);
			thumbLabel->setToolTip(QString("%1 (%2x%3)")
				.arg(state.templatePath).arg(state.templateMat.cols).arg(state.templateMat.rows));
		} else {
			thumbLabel->setPixmap(QPixmap());
			thumbLabel->setText("无模板");
			thumbLabel->setToolTip("");
		}
		const QString dsText = (state.hasVideo && state.hasTemplate) ? QString(" | DS=%1").arg(state.ds) : "";
		infoLabel->setText(QString("视频: %1  |  模板: %2%3").arg(vName, tName, dsText));
		infoLabel->setToolTip(QString("视频: %1\n模板: %2").arg(state.videoPath, state.templatePath));
		const bool ready = state.hasVideo && state.hasTemplate;
		btnReplay->setEnabled(ready);
		if (!ready) {
			btnPause->setText("暂停");
			btnPause->setEnabled(false);
		}
	};

	// [Lead fix] 热切换或重播时完整重置 VideoCapture、Detector、DCF、StubTracker 与自适应 DS，并从第 0 帧重启
	auto restartSession = [&](bool showErrorDialog) -> bool {
		stopWorker();
		state.pendingUiFrames.store(0, std::memory_order_relaxed);
		state.paused.store(false, std::memory_order_relaxed);

		if (!state.hasVideo || !state.hasTemplate) {
			updateAssetUi();
			return false;
		}
		if (!openVideoCapture(state.cap, state.videoPath)) {
			state.hasVideo = false;
			updateAssetUi();
			statusBar->showMessage("视频打开失败，请重新导入");
			if (showErrorDialog) {
				QMessageBox::warning(&window, "导入视频失败", QString("无法重新打开视频文件：\n%1").arg(state.videoPath));
			}
			return false;
		}

		state.videoW = static_cast<int>(state.cap.get(cv::CAP_PROP_FRAME_WIDTH));
		state.videoH = static_cast<int>(state.cap.get(cv::CAP_PROP_FRAME_HEIGHT));
		state.ds = computeAdaptiveDs(state.videoW, state.templateMat.cols, state.templateMat.rows);
		qDebug().noquote() << QString("[Init] video=%1x%2 template=%3x%4 ds=%5")
			.arg(state.videoW).arg(state.videoH).arg(state.templateMat.cols).arg(state.templateMat.rows).arg(state.ds);

		// 重置检测器、DCF 内核、模板与彩色软色度参考
		state.detector.resetDcf();
		const tt::Image templSmall = downsample(matToImage(state.templateMat), state.ds);
		state.detector.setTemplate(templSmall);
		if (state.templateMat.channels() == 3 && templSmall.width > 0 && templSmall.height > 0) {
			cv::Mat templSmallBgr;
			cv::resize(state.templateMat, templSmallBgr, cv::Size(templSmall.width, templSmall.height), 0.0, 0.0, cv::INTER_AREA);
			state.detector.setColorTemplate(templSmallBgr.data, templSmallBgr.cols, templSmallBgr.rows, static_cast<int>(templSmallBgr.step));
		}
		state.detector.clearColorFrame();

		// 重置跟踪器与统计状态，并同步当前 UI 滑块参数
		state.tracker = StubTracker{};
		state.pipeline.setTracker(&state.tracker);
		state.loggedDetector.lastTopScore = 0.0;
		state.loggedDetector.lastCandCount = 0;
		state.loggedDetector.lastRegion = {};
		state.params.dirty.store(true, std::memory_order_release);
		syncParams(state.params, state.detector, state.tracker);
		state.frameIdx = 0;

		updateAssetUi();
		btnPause->setText("暂停");
		btnPause->setEnabled(true);
		statusBar->showMessage(QString("跟踪运行中 | 视频 %1x%2 | 模板 %3x%4 | DS=%5")
			.arg(state.videoW).arg(state.videoH).arg(state.templateMat.cols).arg(state.templateMat.rows).arg(state.ds));
		workerThread.start();
		return true;
	};

	QString lastDialogDir = findDefaultAssetDir();

	// [Lead fix] 导入视频：预校验解码成功后再热切换，取消或失败均保持原状态不变
	QObject::connect(btnImportVideo, &QPushButton::clicked, &window, [&]() {
		const QString chosen = QFileDialog::getOpenFileName(
			&window,
			"导入视频",
			lastDialogDir,
			"视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*.*)");
		if (chosen.isEmpty()) return;

		cv::Mat previewFrame;
		if (!probeVideoFile(chosen, &previewFrame)) {
			QMessageBox::warning(&window, "导入视频失败",
				QString("无法解码所选视频文件，请检查格式或路径：\n%1").arg(chosen));
			return;
		}
		lastDialogDir = QFileInfo(chosen).absolutePath();
		state.videoPath = QDir::cleanPath(chosen);
		state.hasVideo = true;

		if (state.hasTemplate) {
			restartSession(true);
		} else {
			stopWorker();
			view->setFrame(matToQImage(previewFrame), QRect(), 0, 0.0, 0.0);
			updateAssetUi();
			statusBar->showMessage("已加载视频，请继续导入模板图以开始跟踪");
		}
	});

	// [Lead fix] 导入模板图：QFile + cv::imdecode 解码，保留现有视频并从第 0 帧重启
	QObject::connect(btnImportTempl, &QPushButton::clicked, &window, [&]() {
		const QString chosen = QFileDialog::getOpenFileName(
			&window,
			"导入模板图",
			lastDialogDir,
			"模板图片 (*.png *.jpg *.jpeg *.bmp);;所有文件 (*.*)");
		if (chosen.isEmpty()) return;

		const cv::Mat decoded = loadTemplateMat(chosen);
		if (decoded.empty()) {
			QMessageBox::warning(&window, "导入模板图失败",
				QString("无法解码所选模板图片，请检查文件是否损坏：\n%1").arg(chosen));
			return;
		}
		lastDialogDir = QFileInfo(chosen).absolutePath();
		state.templatePath = QDir::cleanPath(chosen);
		state.templateMat = decoded;
		state.hasTemplate = true;

		if (state.hasVideo) {
			restartSession(true);
		} else {
			updateAssetUi();
			statusBar->showMessage("已加载模板图，请继续导入视频以开始跟踪");
		}
	});

	// [Lead fix] 暂停/继续与重播控制
	QObject::connect(btnPause, &QPushButton::clicked, &window, [&]() {
		if (!workerThread.isRunning()) return;
		const bool nextPaused = !state.paused.load(std::memory_order_relaxed);
		state.paused.store(nextPaused, std::memory_order_relaxed);
		btnPause->setText(nextPaused ? "继续" : "暂停");
		statusBar->showMessage(nextPaused ? "已暂停（点击“继续”恢复）" : "跟踪运行中");
	});
	QObject::connect(btnReplay, &QPushButton::clicked, &window, [&]() {
		if (state.hasVideo && state.hasTemplate) {
			restartSession(true);
		}
	});

	// [Lead fix] 启动时尝试自动加载命令行或默认 testuse/test.png + testuse/test.mp4，缺失则平稳进入待导入空闲态
	const QStringList args = QCoreApplication::arguments();
	const QString initTemplPath = (args.size() >= 2 && !args[1].isEmpty()) ? args[1] : findAssetPath("testuse/test.png");
	const QString initVideoPath = (args.size() >= 3 && !args[2].isEmpty()) ? args[2] : findAssetPath("testuse/test.mp4");

	if (!initTemplPath.isEmpty()) {
		const cv::Mat decoded = loadTemplateMat(initTemplPath);
		if (!decoded.empty()) {
			state.templatePath = QDir::cleanPath(initTemplPath);
			state.templateMat = decoded;
			state.hasTemplate = true;
		} else {
			qDebug() << "无法读取默认参考图，进入待导入状态:" << initTemplPath;
		}
	}

	cv::Mat initPreviewFrame;
	if (!initVideoPath.isEmpty() && probeVideoFile(initVideoPath, &initPreviewFrame)) {
		state.videoPath = QDir::cleanPath(initVideoPath);
		state.hasVideo = true;
	} else if (!initVideoPath.isEmpty()) {
		qDebug() << "无法打开默认视频，进入待导入状态:" << initVideoPath;
	}

	if (state.hasVideo && state.hasTemplate) {
		restartSession(false);
	} else {
		if (state.hasVideo && !initPreviewFrame.empty()) {
			view->setFrame(matToQImage(initPreviewFrame), QRect(), 0, 0.0, 0.0);
		}
		updateAssetUi();
		if (state.hasVideo) {
			statusBar->showMessage("已加载默认视频，请点击“导入模板”选择模板图");
		} else if (state.hasTemplate) {
			statusBar->showMessage("已加载默认模板，请点击“导入视频”选择视频文件");
		} else {
			statusBar->showMessage("未找到默认素材，请点击上方按钮导入视频与模板图");
		}
	}

	window.show();
	const int exitCode = app.exec();
	stopWorker();
	delete workerCtx;
	return exitCode;
}
