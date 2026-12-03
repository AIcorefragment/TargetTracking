// ============================================================
//  src/ui/imageview.cpp  ——  画面显示控件实现
//  【负责人：马誉铭】
//
//  待实现。这个控件要解决三件事：
//    1. 画面按比例缩放、居中显示（不变形）
//    2. 跟踪框、轨迹按同一套比例画上去（不会偏）
//    3. 鼠标坐标 <-> 原图坐标 的换算
// ============================================================
#include "imageview.h"

#include <QPainter>
#include <QMouseEvent>
#include <QRectF>

ImageView::ImageView(QWidget* parent) : QWidget(parent)
{
    // TODO(马誉铭): 最小尺寸、尺寸策略、鼠标追踪
}

void ImageView::setImage(const QImage& img)
{
    (void)img;
    // TODO(马誉铭): 保存图像并刷新
}

void ImageView::setOverlay(const QRect& rect, bool ok, bool coasting)
{
    (void)rect; (void)ok; (void)coasting;
    // TODO(马誉铭): 记录跟踪框，实线绿 / 虚线橙
}

void ImageView::clearOverlay()
{
    // TODO(马誉铭)
}

void ImageView::setTrail(const QVector<QPoint>& trail)
{
    (void)trail;
    // TODO(马誉铭): 记录轨迹点
}

void ImageView::setTrailVisible(bool on)
{
    (void)on;
    // TODO(马誉铭)
}

void ImageView::clearTrail()
{
    // TODO(马誉铭)
}

void ImageView::setSelectMode(bool on)
{
    (void)on;
    // TODO(马誉铭): 切换十字光标 / 拖框状态
}

void ImageView::paintEvent(QPaintEvent* e)
{
    (void)e;
    // TODO(马誉铭): 背景 -> 等比缩放画图像 -> 画跟踪框 -> 画轨迹 -> 画正在拖的框
}

void ImageView::mousePressEvent(QMouseEvent* e)
{
    (void)e;
    // TODO(马誉铭)
}

void ImageView::mouseMoveEvent(QMouseEvent* e)
{
    (void)e;
    // TODO(马誉铭)
}

void ImageView::mouseReleaseEvent(QMouseEvent* e)
{
    (void)e;
    // TODO(马誉铭): 换算成原图坐标后 emit rectSelected(...)
}

QRectF ImageView::imageRectOnWidget() const
{
    // TODO(马誉铭): 按等比缩放 + 居中算出图像占据的矩形
    return QRectF();
}

QPoint ImageView::widgetToImage(const QPoint& p) const
{
    (void)p;
    // TODO(马誉铭): 窗口坐标 -> 原图坐标（夹到边界内）
    return QPoint(0, 0);
}

QRectF ImageView::imageToWidget(const QRect& r) const
{
    (void)r;
    // TODO(马誉铭)
    return QRectF();
}
