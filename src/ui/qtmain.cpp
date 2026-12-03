// ============================================================
//  ui/qtmain.cpp  ——  Qt 程序入口
//
//  Qt 程序的第一行必须是 QApplication，它负责整栋楼的地基：
//  窗口、消息循环、剪贴板、字体……都在里面。
// ============================================================
#include <QApplication>
#include <QFont>
#include "mainwindow.h"

int main(int argc, char** argv)
{
    QApplication app(argc, argv);

    // 中文界面字体（不设的话某些系统上中文会显示成方块）
    QFont f(QString::fromUtf8("Microsoft YaHei"), 10);
    app.setFont(f);

    MainWindow w;
    w.show();

    return app.exec();   // 进入事件循环，程序在这里"待命"
}
