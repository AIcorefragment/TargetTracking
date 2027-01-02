#include<QApplication>
#include<QByteArray>		// [Lead fix] 用于 QFile 读入模板字节流供 cv::imdecode 解码
#include<QCoreApplication>	// [Lead fix] 用于读取可执行文件目录与命令行参数
#include<QDebug>
#include<QDir>				// [Lead fix] 用于向上多级查找资源文件与计算相对路径
#include<QFile>				// [Lead fix] 用于按字节读取含中文/空格路径的模板图片
#include<QFileDialog>		// [Lead fix] 用于导入视频与模板图文件对话框
#include<QFileInfo>			// [Lead fix] 用于判断候选资源路径是否存在及提取文件名
#include<QHBoxLayout>
#include<QLabel>			// [Lead fix] 用于工具栏模板缩略图与当前素材信息显示
#include<QMainWindow>
#include<QMessageBox>		// [Lead fix] 用于解码失败时的友好警告弹窗
#include<QMetaObject>		// [Lead fix] 用于跨线程 QueuedConnection 推送帧与状态
#include<QPixmap>			// [Lead fix] 用于渲染模板缩略图预览
#include<QProgressBar>
#include<QPushButton>		// [Lead fix] 用于导入视频/导入模板/暂停/重播按钮
#include<QShortcut>
#include<QSlider>
#include<QStatusBar>		// [Lead fix] 用于底部状态栏提示分辨率、DS 与运行状态
#include<QStringList>		// [Lead fix] 用于解析命令行参数
#include<QThread>			// [Lead fix] 独立视频解码与算法工作线程
#include<QTimer>
#include<QToolBar>			// [Lead fix] 用于顶部交互工具栏布局
#include<QVBoxLayout>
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
#include"Image.h"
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
	int totalFrames = 0;
	double videoFps = 25.0;
	cv::VideoWriter writer;
	QString exportPath;
	QString tempExportPath;
	bool recording = false;
	bool recordRequested = false;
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
	// [Lead fix] 复用 Image 模块 tt::scaleRect 完成工作图坐标到显示坐标换算
	const tt::Rect dispRect = tt::scaleRect(r.rect, boxScale);
	const QRect box(dispRect.x, dispRect.y, dispRect.w, dispRect.h);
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
	QPushButton* btnPause, QStatusBar* statusBar,
	QLabel* curPreview, QProgressBar* progress, QLabel* timeLabel) {
	if (QThread::currentThread()->isInterruptionRequested()) return;
	if (state.paused.load(std::memory_order_relaxed)) return;

	const std::uint64_t gen = state.sessionGen.load(std::memory_order_acquire);
	syncParams(state.params, state.detector, state.tracker);

	cv::Mat frame;
	if (!state.cap.read(frame) || frame.empty()) {
		workerTimer->stop();

		bool exportDone = false, exportFailed = false;
		if (state.recording) {
			state.writer.release();
			state.recording = false;
			QFile::remove(state.exportPath);
			exportDone = QFile::copy(state.tempExportPath, state.exportPath);
			QFile::remove(state.tempExportPath);
			exportFailed = !exportDone;
		}
		const QString donePath = state.exportPath;

		QMetaObject::invokeMethod(
			view,
			[gen, &state, btnPause, statusBar, exportDone, exportFailed, donePath]() {
				if (gen != state.sessionGen.load(std::memory_order_acquire)) return;
				btnPause->setText("暂停");
				btnPause->setEnabled(false);
				if (exportDone)        statusBar->showMessage("导出完成：" + donePath);
				else if (exportFailed) statusBar->showMessage("导出失败");
				else                   statusBar->showMessage("播放完成，可点击“重播”或导入新素材");
			},
			Qt::QueuedConnection);
		return;
	}

	// [Lead fix] 复用 Image 模块盒式降采样与整帧暗光自适应 Gamma 预处理（仅整帧极暗夜景 meanL<42 触发，正常光照零改动）
	tt::Image small = tt::enhanceLowLight(tt::downsampleBox(matToImage(frame), state.ds), 42, 1.5);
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
	const tt::Rect origRect = tt::scaleRect(r.rect, static_cast<double>(state.ds));
	qDebug().noquote() << QString("frame=%1 mode=%2 state=%3 score=%4 cand=%5 search=%6x%7 box=(%8,%9,%10x%11) time=%12ms")
		.arg(state.frameIdx)
		.arg(kEnableTracker ? "track" : "detect")
		.arg(r.state)
		.arg(state.loggedDetector.lastTopScore, 0, 'f', 3)
		.arg(state.loggedDetector.lastCandCount)
		.arg(state.loggedDetector.lastRegion.w).arg(state.loggedDetector.lastRegion.h)
		.arg(origRect.x).arg(origRect.y).arg(origRect.w).arg(origRect.h)
		.arg(ms, 0, 'f', 1);
	++state.frameIdx;

	if (state.totalFrames > 0) {
		const int idx = state.frameIdx, tot = state.totalFrames;
		const int curSec = static_cast<int>(idx / state.videoFps);
		const int totSec = static_cast<int>(tot / state.videoFps);
		const QString timeText = QString("%1:%2 / %3:%4")
			.arg(curSec / 60, 2, 10, QLatin1Char('0')).arg(curSec % 60, 2, 10, QLatin1Char('0'))
			.arg(totSec / 60, 2, 10, QLatin1Char('0')).arg(totSec % 60, 2, 10, QLatin1Char('0'));
		QMetaObject::invokeMethod(progress, [progress, idx, tot, timeLabel, timeText]() {
			progress->setValue(static_cast<int>(1000.0 * idx / tot));
			timeLabel->setText(timeText);
			}, Qt::QueuedConnection);
	}

	//目标预览
	if (r.state != 0 && r.rect.w > 0 && r.rect.h > 0) {
		const int x = std::clamp(r.rect.x * state.ds, 0, frame.cols - 1);
		const int y = std::clamp(r.rect.y * state.ds, 0, frame.rows - 1);
		const int w = std::min(r.rect.w * state.ds, frame.cols - x);
		const int h = std::min(r.rect.h * state.ds, frame.rows - y);
		if (w > 0 && h > 0) {
			const QImage crop = matToQImage(frame(cv::Rect(x, y, w, h)));
			QMetaObject::invokeMethod(curPreview, [curPreview, crop]() {
				curPreview->setPixmap(QPixmap::fromImage(crop)
					.scaled(120, 100, Qt::KeepAspectRatio, Qt::SmoothTransformation));
				}, Qt::QueuedConnection);
		}
	}

	//导出视频画框
	if (state.recording && state.writer.isOpened()) {
		cv::Mat out = frame.clone();
		if (r.state != 0) {
			const cv::Rect box(origRect.x, origRect.y, origRect.w, origRect.h);
			const cv::Scalar color = (r.state == 1) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
			cv::rectangle(out, box, color, 2);
		}
		state.writer.write(out);
	}


	pushFrameToView(state, view, frame, r, ms, gen);
}

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

//主题配色
	app.setStyleSheet(R"(
QMainWindow,QWidget{background:#0b111c;color:#e8eef7;}
QLabel{background:transparent;}
QPushButton{background:#28374e;color:#e8eef7;border:none;border-radius:8px;padding:8px 16px;font-weight:600;}
QPushButton:hover{background:#365070;}
QPushButton#primary{background:#55e0be;color:#092823;}
QPushButton#primary:hover{background:#81f4d7;}
QPushButton:disabled{background:#232d3c;color:#8290a3;}
QLabel#appTitle{font-size:22px;font-weight:700; color:#e8eef7;}
QWidget#card{background:#121a28;border-radius:10px;}
QSlider::groove:horizontal{height:5px;border-radius:2px;background:#384967;}
QSlider::sub-page:horizontal{background:#55e0be;border-radius:2px;}
QSlider::handle:horizontal{background:#ebfffc;width:13px;margin:-4px 0;border-radius:6px;}
QProgressBar{border:none;background:#384967;border-radius:2px;}
QProgressBar::chunk{background:#55e0be;border-radius:2px;}
QStatusBar{background:#0b111c;color:#8fa3bf;}
)");

	WorkerState state;
	state.pipeline.setDetector(&state.loggedDetector);
	state.pipeline.setTracker(&state.tracker);

	QMainWindow window;
	window.setWindowTitle("程序设计团队项目：目标跟踪");
	window.resize(1360, 820);
	window.setMinimumSize(1100, 680);

	QWidget* central = new QWidget(&window);
	QVBoxLayout* root = new QVBoxLayout(central);
	root->setContentsMargins(14, 10, 14, 10);
	root->setSpacing(8);

	//标题栏
	QHBoxLayout* head = new QHBoxLayout();
	QLabel* titleLabel = new QLabel("程序设计团队项目：目标跟踪");
	titleLabel->setObjectName("appTitle");
	head->addWidget(titleLabel);
	head->addStretch(1);
	QPushButton* btnImportVideo = new QPushButton("导入视频");
	QPushButton* btnImportTempl = new QPushButton("导入模板图");
	head->addWidget(btnImportVideo);
	head->addWidget(btnImportTempl);
	root->addLayout(head);

	//导入素材
	QLabel* infoLabel = new QLabel("请导入视频和目标模板图");
	infoLabel->setStyleSheet("color:#8fa3bf; font-size:12px;");
	root->addWidget(infoLabel);

	//中心画面
	QHBoxLayout* body = new QHBoxLayout();
	body->setSpacing(10);

	ScreenView* view = new ScreenView(central);
	body->addWidget(view, 1);
	connectSliderParams(view, state.params);

	QWidget* side = new QWidget(central);
	side->setFixedWidth(300);
	QVBoxLayout* sideLay = new QVBoxLayout(side);
	sideLay->setContentsMargins(0, 0, 0, 0);
	sideLay->setSpacing(8);

	//模板及当前目标
	QLabel* refPreview = nullptr;
	QLabel* curPreview = nullptr;
	auto makePreview = [&](const QString& caption, QLabel*& imgOut) -> QWidget* {
		QWidget* card = new QWidget(side);
		card->setObjectName("card");
		card->setFixedSize(140, 140);
		QVBoxLayout* lay = new QVBoxLayout(card);
		lay->setContentsMargins(6, 6, 6, 6);
		lay->setSpacing(4);
		QLabel* img = new QLabel("—", card);
		img->setAlignment(Qt::AlignCenter);
		img->setStyleSheet("background:#0b111c; border-radius:4px; color:#5a6b82;");
		QLabel* cap = new QLabel(caption, card);
		cap->setAlignment(Qt::AlignCenter);
		cap->setStyleSheet("color:#9fb2cc; font-size:12px;");
		lay->addWidget(img, 1);
		lay->addWidget(cap);
		imgOut = img;
		return card;
		};
	QHBoxLayout* previewRow = new QHBoxLayout();
	previewRow->setSpacing(8);
	previewRow->addWidget(makePreview("参考模板", refPreview));
	previewRow->addWidget(makePreview("当前目标", curPreview));
	sideLay->addLayout(previewRow);

	//跟踪参数
	QLabel* paramTitle = new QLabel("跟踪参数");
	paramTitle->setStyleSheet("color:#c7d4e6; font-weight:600;");
	sideLay->addWidget(paramTitle);

	auto makeParamRow = [&](const QString& name, int lo, int hi, int init, bool isFloat) -> QSlider* {
		QHBoxLayout* top = new QHBoxLayout();
		QLabel* nm = new QLabel(name);
		nm->setStyleSheet("color:#9fb2cc;");
		QLabel* val = new QLabel();
		val->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
		val->setStyleSheet("color:#e8eef7;");
		top->addWidget(nm);
		top->addStretch(1);
		top->addWidget(val);

		QSlider* sl = new QSlider(Qt::Horizontal);
		sl->setRange(lo, hi);
		sl->setValue(init);
		auto setText = [val, isFloat](int v) {
			val->setText(isFloat ? QString::number(v / 100.0, 'f', 2) : QString::number(v));
			};
		setText(init);
		QObject::connect(sl, &QSlider::valueChanged, val, [setText](int v) { setText(v); });

		QVBoxLayout* box = new QVBoxLayout();
		box->setSpacing(2);
		box->addLayout(top);
		box->addWidget(sl);
		sideLay->addLayout(box);
		return sl;
		};

	QSlider* sNcc = makeParamRow("搜索阈值", 30, 90, 40, true);
	QSlider* sLow = makeParamRow("跟踪低分", 30, 90, 40, true);
	QSlider* sHigh = makeParamRow("跟踪高分", 30, 90, 60, true);
	QSlider* sLost = makeParamRow("预测时长", 1, 30, 8, false);

	QObject::connect(sNcc, &QSlider::valueChanged, view, [view](int v) { emit view->nccThresholdChanged(v / 100.0); });
	QObject::connect(sLow, &QSlider::valueChanged, view, [view](int v) { emit view->trackLowChanged(v / 100.0); });
	QObject::connect(sHigh, &QSlider::valueChanged, view, [view](int v) { emit view->trackHighChanged(v / 100.0); });
	QObject::connect(sLost, &QSlider::valueChanged, view, [view](int v) { emit view->lostFramesChanged(v); });

	QPushButton* btnDefaults = new QPushButton("恢复默认参数");
	sideLay->addWidget(btnDefaults);
	QObject::connect(btnDefaults, &QPushButton::clicked, &window, [=]() {
		sNcc->setValue(40); sLow->setValue(40); sHigh->setValue(60); sLost->setValue(8);
		});
	sideLay->addStretch(1);

	body->addWidget(side);
	root->addLayout(body, 1);

	//底部栏
	QHBoxLayout* foot = new QHBoxLayout();
	QPushButton* btnPause = new QPushButton("暂停");
	btnPause->setObjectName("primary");
	btnPause->setEnabled(false);
	QPushButton* btnReplay = new QPushButton("重播");
	btnReplay->setEnabled(false);
	QPushButton* btnExport = new QPushButton("导出视频");
	btnExport->setEnabled(false);
	QProgressBar* progress = new QProgressBar();
	progress->setRange(0, 1000);
	progress->setTextVisible(false);
	progress->setFixedHeight(6);
	QLabel* timeLabel = new QLabel("00:00 / 00:00");
	timeLabel->setStyleSheet("color:#9fb2cc;");

	foot->addWidget(btnPause);
	foot->addWidget(btnReplay);
	foot->addWidget(btnExport);
	foot->addWidget(progress, 1);
	foot->addWidget(timeLabel);
	root->addLayout(foot);

	window.setCentralWidget(central);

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
	QObject::connect(workerTimer, &QTimer::timeout, workerCtx, [&state, view, workerTimer, btnPause, statusBar, curPreview, progress, timeLabel]() {
		processOneFrame(state, view, workerTimer, btnPause, statusBar, curPreview, progress, timeLabel);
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
		if (state.writer.isOpened())
			state.writer.release();
		state.recording = false;
		if (state.writer.isOpened())
			state.writer.release();
		state.recording = false;
	};
	QObject::connect(&app, &QCoreApplication::aboutToQuit, stopWorker);

	//界面状态
	auto updateAssetUi = [&state, infoLabel, btnPause, btnExport, btnReplay, refPreview, curPreview]() {
		const QString vName = state.hasVideo ? QFileInfo(state.videoPath).fileName() : "未导入视频";
		const QString tName = state.hasTemplate ? QFileInfo(state.templatePath).fileName() : "未导入模板";

		if (state.hasTemplate && !state.templateMat.empty()) {
			refPreview->setPixmap(QPixmap::fromImage(matToQImage(state.templateMat))
				.scaled(120, 100, Qt::KeepAspectRatio, Qt::SmoothTransformation));
			refPreview->setToolTip(QString("%1 (%2x%3)")
				.arg(state.templatePath).arg(state.templateMat.cols).arg(state.templateMat.rows));
		}
		else {
			refPreview->setPixmap(QPixmap());
			refPreview->setText("—");
			refPreview->setToolTip("");
		}
		curPreview->setPixmap(QPixmap());
		curPreview->setText("—");

		const QString res = (state.videoW > 0 && state.videoH > 0)
			? QString("%1 × %2").arg(state.videoW).arg(state.videoH) : "—";
		infoLabel->setText(QString("%1   /   %2   /   %3").arg(vName, tName, res));
		infoLabel->setToolTip(QString("视频: %1\n模板: %2").arg(state.videoPath, state.templatePath));

		const bool ready = state.hasVideo && state.hasTemplate;
		btnReplay->setEnabled(ready);
		btnExport->setEnabled(ready);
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
		state.ds = tt::computeAdaptiveDs(state.videoW, state.templateMat.cols, state.templateMat.rows);
		state.totalFrames = static_cast<int>(state.cap.get(cv::CAP_PROP_FRAME_COUNT));
		state.videoFps = state.cap.get(cv::CAP_PROP_FPS);
		if (!(state.videoFps > 1.0 && state.videoFps < 120.0))
			state.videoFps = 25.0;
		qDebug().noquote() << QString("[Init] video=%1x%2 template=%3x%4 ds=%5")
			.arg(state.videoW).arg(state.videoH).arg(state.templateMat.cols).arg(state.templateMat.rows).arg(state.ds);
		if (state.recordRequested) {
			const QString ext = QFileInfo(state.exportPath).suffix().toLower();
			const int fourcc = (ext == "avi")
				? cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
				: cv::VideoWriter::fourcc('m', 'p', '4', 'v');
			if (state.writer.open(state.tempExportPath.toLocal8Bit().toStdString(),
				fourcc, state.videoFps, cv::Size(state.videoW, state.videoH))) {
				state.recording = true;
				statusBar->showMessage(QString("正在从头播放并录制 → %1").arg(state.exportPath));
			}
			else {
				state.recording = false;
				QMessageBox::warning(&window, "导出失败", "无法创建输出视频，请检查编码支持");
			}
			state.recordRequested = false;
		}

		// 重置检测器、DCF 内核、模板与彩色软色度参考（不对局部裁切模板做暗光提亮，避免深色物体模板失真）
		state.detector.resetDcf();
		const tt::Image templSmall = tt::downsampleBox(matToImage(state.templateMat), state.ds);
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
		if (state.recording) {
			statusBar->showMessage(QString("正在导出：从头播放并录制 → %1").arg(state.exportPath));
		}
		else {
			statusBar->showMessage(QString("跟踪运行中 | 视频 %1x%2 | 模板 %3x%4")
				.arg(state.videoW).arg(state.videoH).arg(state.templateMat.cols).arg(state.templateMat.rows));
		}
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
	QObject::connect(btnExport, &QPushButton::clicked, &window, [&]() {
		if (!(state.hasVideo && state.hasTemplate)) return;
		const QString chosen = QFileDialog::getSaveFileName(
			&window, "导出视频",
			QDir(lastDialogDir).filePath("output.mp4"),
			"MP4 视频 (*.mp4);;AVI 视频 (*.avi)");
		if (chosen.isEmpty()) return;

		state.exportPath = QDir::cleanPath(chosen);
		const QString ext = QFileInfo(state.exportPath).suffix().toLower();
		state.tempExportPath = QDir::temp().filePath("tt_export_tmp." + ext);
		state.recordRequested = true;
		if (!restartSession(true)) state.recordRequested = false;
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
