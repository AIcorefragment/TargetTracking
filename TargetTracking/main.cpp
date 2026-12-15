#include<QApplication>
#include<QMainWindow>
#include<QDebug>
#include<QVector>
#include<QTimer>
#include"NccDetector.h"
#include"ScreenView.h"
using namespace std;
using namespace tt;

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

	/* cjh test code begin */
	Image templ;
	templ.width = 2;
	templ.height = 2;
	templ.data = { 10,20,30,40 };

	NccDetector det;
	det.setTemplate(templ);

	Image frame1;
	frame1.width = 20;
	frame1.height = 14;
	frame1.data.assign(frame1.width * frame1.height, 0);
	frame1.data[9 * 20 + 7] = 10;
	frame1.data[9 * 20 + 8] = 20;
	frame1.data[10 * 20 + 7] = 30;
	frame1.data[10 * 20 + 8] = 40;
	Rect region{ 0,0,20,14 };
	auto boxes1 = det.detect(frame1, region);
	if (!boxes1.empty()) {
		for (const auto& b:boxes1)
			qDebug() << "score =" << b.score << " x =" << b.rect.x << " y =" << b.rect.y;
	}
	else qDebug() << "test1:detect empty";

	/* cjh test code end */

	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(800, 600);
	ScreenView* view = new ScreenView(&window);
	window.setCentralWidget(view);

	QVector<QString>files = {
		"E:/TargetTracking/target-tracking/test picture/p1.jpg",
		"E:/TargetTracking/target-tracking/test picture/p2.jpg",
		"E:/TargetTracking/target-tracking/test picture/p3.jpg",
		"E:/TargetTracking/target-tracking/test picture/p4.jpg",
		"E:/TargetTracking/target-tracking/test picture/p5.jpg",
		"E:/TargetTracking/target-tracking/test picture/p6.jpg",
		"E:/TargetTracking/target-tracking/test picture/p7.jpg",
		"E:/TargetTracking/target-tracking/test picture/p8.jpg",
	};

	QTimer* timer = new QTimer(&window);
	QObject::connect(timer, &QTimer::timeout, [&]() {
		static int idx = 0;
		view->setImage(QImage(files[idx]));
		idx = (idx + 1) % files.size();
		});

	timer->start(33);
	
	window.show();

	return app.exec();	// 进入Qt事件循环
}