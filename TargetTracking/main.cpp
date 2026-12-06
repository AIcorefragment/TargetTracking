#include<QApplication>
#include<QMainWindow>

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);
	QMainWindow window;
	window.setWindowTitle("TargetTracking");
	window.resize(800, 600);
	window.show();
	return app.exec();	// 进入Qt事件循环
}