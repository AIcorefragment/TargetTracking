#pragma once

#include<QWidget>
#include<QImage>
#include<QRect>
#include<chrono>	// [Lead fix] 用于平滑计算渲染 FPS

class QPainter;	// [Lead fix] 前置声明，用于 HUD 绘制辅助函数

class ScreenView :public QWidget {
	Q_OBJECT
public:
	explicit ScreenView(QWidget* parent = nullptr);
	void setImage(const QImage& img);
	void setBox(const QRect& box, int state);//state:0:lost/1:accept/2:coast

public slots:
	// [Lead fix] 合并帧图、框与 HUD 指标更新，单次 update() 完成渲染刷新
	void setFrame(const QImage& img, const QRect& box, int state, double score, double ms);

protected:
	void paintEvent(QPaintEvent* e)override;

private:
	// [Lead fix] 在画面左上角绘制半透明黑底白字 HUD
	void drawHud(QPainter& painter, int originX, int originY) const;

	QImage m_img;
	QRect m_box;
	int m_state = 0;

	// [Lead fix] HUD 显示指标与帧率平滑状态
	double m_score = 0.0;
	double m_frameMs = 0.0;
	double m_fps = 0.0;
	bool m_hasHud = false;
	std::chrono::steady_clock::time_point m_lastFrameTime{};
	bool m_hasLastFrameTime = false;

signals:
	void nccThresholdChanged(double v);
	void trackHighChanged(double v);
	void trackLowChanged(double v);
	void lostFramesChanged(int v);
};