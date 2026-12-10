#include<QApplication>
#include<QMainWindow>
#include<QDebug>
#include"NccDetector.h"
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
	frame1.width = 4;
	frame1.height = 4;
	frame1.data = { 0,0,0,0, 0,10,20,0, 0,30,40,0, 0,0,0,0 };
	Rect region{ 0,0,4,4 };
	auto boxes1 = det.detect(frame1, region);
	if (!boxes1.empty())qDebug() << "score = " << boxes1[0].score << " x="<<boxes1[0].rect.x<<" y="<<boxes1[0].rect.y;
	else qDebug() << "test1:detect empty";

	/* cjh test code end */

	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(800, 600);
	window.show();

	return app.exec();	// 进入Qt事件循环
}