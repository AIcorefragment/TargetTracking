// ============================================================
//  ui/mainwindow.h  ——  主窗口
// ============================================================
#pragma once
#include <QMainWindow>
#include <QString>
#include <QTimer>
#include <QVector>
#include <QPoint>

#include <opencv2/opencv.hpp>
#include "tracker_api.h"

class ImageView;
class QLabel;
class QSlider;
class QCheckBox;
class QPushButton;

class MainWindow : public QMainWindow
{
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

private slots:
    void onOpenVideo();
    void onOpenRef();
    void onStart();
    void onPause();
    void onSelectMode();
    void onSnapshot();
    void onNextFrame();
    void onApplyParams();
    void onRegionSelected(const QRect& imageRect);

private:
    void buildUi();
    void updateStatus(const api::Result& r);
    void log(const QString& s);

    // 界面控件
    ImageView*   view_       = nullptr;
    QPushButton* btnVideo_   = nullptr;
    QPushButton* btnRef_     = nullptr;
    QPushButton* btnStart_   = nullptr;
    QPushButton* btnPause_   = nullptr;
    QPushButton* btnSelect_  = nullptr;
    QPushButton* btnShot_    = nullptr;
    QSlider*     slThresh_   = nullptr;
    QSlider*     slRoi_      = nullptr;
    QSlider*     slLost_     = nullptr;
    QSlider*     slUpdate_   = nullptr;
    QCheckBox*   cbFilter_   = nullptr;
    QCheckBox*   cbTrail_    = nullptr;
    QLabel*      lbThresh_   = nullptr;
    QLabel*      lbRoi_      = nullptr;
    QLabel*      lbLost_     = nullptr;
    QLabel*      lbUpdate_   = nullptr;
    QLabel*      lbStatus_   = nullptr;
    QLabel*      lbInfo_     = nullptr;

    // 运行状态
    cv::VideoCapture cap_;
    api::Tracker     tracker_;
    QTimer*          timer_  = nullptr;
    QString          videoPath_;
    core::Gray       refGray_;
    core::Gray       lastGray_;
    QVector<QPoint>  trail_;          // 目标中心点轨迹（最多保留 300 个）
    int              frameIndex_ = 0;
    bool             running_    = false;
};
