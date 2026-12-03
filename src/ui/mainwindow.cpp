// ============================================================
//  src/ui/mainwindow.cpp  ——  主窗口实现
//  【负责人：马誉铭】
//
//  待实现。要做的：搭布局、连信号槽、定时器驱动播放、状态显示。
//  用假数据先把界面做出来：cmake -DUSE_STUB_TRACKER=ON
// ============================================================
#include "mainwindow.h"
#include "imageview.h"

#include <QRect>

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent)
{
    // TODO(马誉铭): 创建控件、搭布局、连接信号槽、创建定时器
}

MainWindow::~MainWindow()
{
    if (cap_.isOpened()) cap_.release();
}

void MainWindow::buildUi()
{
    // TODO(马誉铭)
}

void MainWindow::updateStatus(const api::Result& r)
{
    (void)r;
    // TODO(马誉铭): 把分数、丢失帧数、耗时、帧率显示到界面
}

void MainWindow::log(const QString& s)
{
    (void)s;
    // TODO(马誉铭): 状态栏提示
}

void MainWindow::onOpenVideo()
{
    // TODO(马誉铭): 文件对话框选视频
}

void MainWindow::onOpenRef()
{
    // TODO(马誉铭): 文件对话框选参考图，转成 core::Gray
}

void MainWindow::onStart()
{
    // TODO(马誉铭): 打开视频、读首帧、tracker_.init、启动定时器
}

void MainWindow::onPause()
{
    // TODO(马誉铭): 暂停 / 继续
}

void MainWindow::onSelectMode()
{
    // TODO(马誉铭): 进入鼠标框选模式
}

void MainWindow::onSnapshot()
{
    // TODO(马誉铭): 保存当前画面
}

void MainWindow::onNextFrame()
{
    // TODO(马誉铭): 读一帧 -> 转灰度 -> tracker_.step -> 刷新显示
}

void MainWindow::onApplyParams()
{
    // TODO(马誉铭): 把界面上的参数推给 tracker_
}

void MainWindow::onRegionSelected(const QRect& imageRect)
{
    (void)imageRect;
    // TODO(马誉铭): 把选中的区域当参考图
}
