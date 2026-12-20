#include<QApplication>
#include<QMainWindow>
#include<QDebug>
#include<QVector>
#include<QTimer>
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
	window.resize(960, 600);
	ScreenView* view = new ScreenView(&window);
	window.setCentralWidget(view);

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