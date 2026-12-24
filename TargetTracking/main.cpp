#include<QApplication>
#include<QMainWindow>
#include<QDebug>
#include<QVector>
#include<QTimer>
#include<QWidget>
#include<QVBoxLayout>
#include<QHBoxLayout>
#include<QSlider>
#include<QLabel>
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

const int DS = 4;

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

	cv::Mat ref = cv::imread("E:/TargetTracking/target-tracking/testuse/test.png");
	if (ref.empty()) {
		qDebug() << "无法读取参考图";
		return -1;
	}

	NccDetector detector;
	Image tp1 = downsample(matToImage(ref), DS);
	detector.setTemplate(tp1);

	StubTracker tracker;
	Pipeline pipeline;
	pipeline.setDetector(&detector);
	pipeline.setTracker(&tracker);

	cv::VideoCapture cap("E:/TargetTracking/target-tracking/testuse/test.mp4");
	if (!cap.isOpened()) {
		qDebug() << "无法打开视频";
		return -1;
	}

	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(1000, 660);
	ScreenView* view = new ScreenView(&window);
	QWidget* central = new QWidget(&window);
	QVBoxLayout* root = new QVBoxLayout(central);
	root->setContentsMargins(4, 4, 4, 4);

	root->addWidget(view, 1);

	QHBoxLayout* bar = new QHBoxLayout();

	double nccThreshold = 0.80;
	double trackHigh = 0.60;
	double trackLow = 0.30;
	int lostFrames = 8;

	auto makeThresholdRow = [&](const QString& name, int init)->QSlider* {
		QLabel* lb = new QLabel(name);
		lb->setMinimumWidth(70);
		QSlider* sl = new QSlider(Qt::Horizontal);
		sl->setRange(30, 90);
		sl->setValue(init);
		QLabel* val = new QLabel(QString::number(init / 100.0, 'f', 2));
		val->setFixedWidth(40);
		QObject::connect(sl, &QSlider::valueChanged, [val](int v) {
			val->setText(QString::number(v / 100.0, 'f', 2));
			});
		bar->addWidget(lb);
		bar->addWidget(sl, 1);
		bar->addWidget(val);
		return sl;
	};

	auto makeIntRow = [&](const QString& name, int lo, int hi, int init)->QSlider* {
		QLabel* lb = new QLabel(name);
		lb->setMinimumWidth(70);
		QSlider* sl = new QSlider(Qt::Horizontal);
		sl->setRange(lo, hi);
		sl->setValue(init);
		QLabel* val = new QLabel(QString::number(init));
		val->setFixedWidth(40);
		QObject::connect(sl, &QSlider::valueChanged, [val](int v) {
			val->setText(QString::number(v));
		});
		bar->addWidget(lb);
		bar->addWidget(sl, 1);
		bar->addWidget(val);
		return sl;
	};

	QSlider* sNcc = makeThresholdRow("匹配阈值", 80);
	QObject::connect(sNcc, &QSlider::valueChanged, [&](int v) {nccThreshold = v / 100.0;});

	QSlider* sHigh = makeThresholdRow("跟踪高分", 60);
	QObject::connect(sHigh, &QSlider::valueChanged, [&](int v) {trackHigh = v / 100.0;});

	QSlider* sLow = makeThresholdRow("跟踪低分", 30);
	QObject::connect(sLow, &QSlider::valueChanged, [&](int v) {trackLow = v / 100.0;});

	QSlider* sLost = makeIntRow("丢失帧数", 1, 30, 8);
	QObject::connect(sLost, &QSlider::valueChanged, [&](int v) {lostFrames = v;});

	root->addLayout(bar);
	window.setCentralWidget(central);

	QTimer* timer = new QTimer(&window);
	QObject::connect(timer, &QTimer::timeout, [&]() {
		cv::Mat frame;
		if (!cap.read(frame)) {
			timer->stop();
			return;
		}
		Image small = downsample(matToImage(frame), DS);
		TrackResult r = pipeline.process(small);
		QImage qing(frame.data, frame.cols, frame.rows, (int)frame.step, QImage::Format_BGR888);
		view->setImage(qing.copy());
		view->setBox(QRect(r.rect.x * DS, r.rect.y * DS, r.rect.w * DS, r.rect.h * DS), r.state);
	});

	timer->start(33);
	
	window.show();

	return app.exec();	// 进入Qt事件循环
}