// ============================================================
//  src/ui/imageview.h  ——  画面显示控件
//  【负责人：马誉铭】
//
//  这个控件要解决三件事：
//    1. 画面按比例缩放、居中显示（不变形）
//    2. 跟踪框、轨迹按同一套比例画上去（不会偏）
//    3. 鼠标坐标 <-> 原图坐标 的换算
// ============================================================
#pragma once
#include <QWidget>
#include <QImage>
#include <QRect>
#include <QPoint>
#include <QVector>

class ImageView : public QWidget
{
    Q_OBJECT
public:
    explicit ImageView(QWidget* parent = nullptr);

    // 设置要显示的画面（灰度图）
    void setImage(const QImage& img);

    // 设置跟踪框（原视频坐标）
    // ok=true 实线绿框；coasting=true 虚线橙框；都 false 不画
    void setOverlay(const QRect& rect, bool ok, bool coasting);
    void clearOverlay();

    // 轨迹：目标中心点走过的路径（原视频坐标，按时间顺序）
    void setTrail(const QVector<QPoint>& trail);
    void setTrailVisible(bool on);
    void clearTrail();

    // 进入/退出"鼠标框选"模式
    void setSelectMode(bool on);
    bool selectMode() const { return selectMode_; }

    QSize imageSize() const { return img_.size(); }
    QImage currentImage() const { return img_; }

signals:
    // 用户拖出一个框（原视频坐标）
    void rectSelected(const QRect& imageRect);

protected:
    void paintEvent(QPaintEvent* e) override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;

private:
    QRectF imageRectOnWidget() const;          // 图像在控件上占的矩形
    QPoint widgetToImage(const QPoint& p) const;  // 坐标换算
    QRectF imageToWidget(const QRect& r) const;   // 反方向换算

    QImage img_;
    QRect  overlay_;
    bool   hasOverlay_ = false;
    bool   overlayOk_  = true;
    bool   overlayCoast_ = false;

    QVector<QPoint> trail_;
    bool   showTrail_ = true;

    bool   selectMode_ = false;
    bool   dragging_   = false;
    QPoint dragStart_;
    QPoint dragCur_;
};
