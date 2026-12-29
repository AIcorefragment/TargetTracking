#include<QApplication>
#include<QMainWindow>
#include<QDebug>
#include<QTimer>
#include<chrono>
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

	for (int y = 0;y < bgr.rows;++y) {
		const cv::Vec3b* p = bgr.ptr<cv::Vec3b>(y);
		for (int x = 0;x < bgr.cols;++x) {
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
	for(int y=0;y<d.height;++y)
		for (int x = 0;x < d.width;++x) {
			int sum = 0;
			for (int j = 0;j < f;++j)
				for (int i = 0;i < f;++i)
					sum += s.at(x * f + i, y * f + j);
			d.data[(size_t)y * d.width + x] = (unsigned char)(sum / (f * f));
		}
	return d;
}

const int DS = 2;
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

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

	cv::Mat ref = cv::imread("../testuse/test.png");
	if (ref.empty()) {
		qDebug() << "无法读取参考图";
		return -1;
	}

	NccDetector detector;
	Image tp1 = downsample(matToImage(ref), DS);
	detector.setTemplate(tp1);
	LoggingDetector loggedDetector(&detector);

	StubTracker tracker;
	// [Lead fix] 显式同步后端与 UI 滑块初值（满足 ncc <= trackLow <= trackHigh）
	detector.setScoreThreshold(0.40);
	tracker.setTrackLow(0.40);
	tracker.setTrackHigh(0.60);

	Pipeline pipeline;
	pipeline.setDetector(&loggedDetector);
	pipeline.setTracker(&tracker);

	cv::VideoCapture cap("../testuse/test.mp4");
	if (!cap.isOpened()) {
		qDebug() << "无法打开视频";
		return -1;
	}

	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(1000, 660);
	ScreenView* view = new ScreenView(&window);
	window.setCentralWidget(view);

	QObject::connect(view, &ScreenView::nccThresholdChanged, [&](double v) {
		detector.setScoreThreshold(v);
	});
	QObject::connect(view, &ScreenView::trackHighChanged, [&](double v) {
		tracker.setTrackHigh(v);
	});
	QObject::connect(view, &ScreenView::trackLowChanged, [&](double v) {
		tracker.setTrackLow(v);
	});
	QObject::connect(view, &ScreenView::lostFramesChanged, [&](int v) {
		tracker.setLostFrames(v);
	});

	QTimer* timer = new QTimer(&window);
	int frameIdx = 0;
	QObject::connect(timer, &QTimer::timeout, [&]() {
		cv::Mat frame;
		if (!cap.read(frame)) {
			timer->stop();
			return;
		}
		Image small = downsample(matToImage(frame), DS);
		auto t0 = std::chrono::steady_clock::now();
		TrackResult r{};
		if (kEnableTracker) {
			r = pipeline.process(small);
			// [Lead fix] online template update with initial anchor
			if (r.state == 1 && loggedDetector.lastTopScore >= 0.55) {
				detector.updateTemplate(small, r.rect, 0.20, 0.02);
			}
		} else {
			vector<BBox> boxes = loggedDetector.detect(small, { 0, 0, small.width, small.height });
			if (!boxes.empty()) {
				const BBox* best = &boxes[0];
				for (const auto& b : boxes) {
					if (b.score > best->score) best = &b;
				}
				r.rect = best->rect;
				r.state = 1;
			}
		}
		double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		qDebug().noquote() << QString("frame=%1 mode=%2 state=%3 score=%4 cand=%5 search=%6x%7 box=(%8,%9,%10x%11) time=%12ms")
			.arg(frameIdx)
			.arg(kEnableTracker ? "track" : "detect")
			.arg(r.state)
			.arg(loggedDetector.lastTopScore, 0, 'f', 3)
			.arg(loggedDetector.lastCandCount)
			.arg(loggedDetector.lastRegion.w).arg(loggedDetector.lastRegion.h)
			.arg(r.rect.x * DS).arg(r.rect.y * DS).arg(r.rect.w * DS).arg(r.rect.h * DS)
			.arg(ms, 0, 'f', 1);
		++frameIdx;
		QImage qing(frame.data, frame.cols, frame.rows, (int)frame.step, QImage::Format_BGR888);
		view->setImage(qing.copy());
		view->setBox(QRect(r.rect.x * DS, r.rect.y * DS, r.rect.w * DS, r.rect.h * DS), r.state);
	});

	timer->start(33);
	
	window.show();

	return app.exec();	// 进入Qt事件循环
}