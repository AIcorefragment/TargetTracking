#pragma once

#include<QWidget>
#include<QImage>
#include<QRect>

class ScreenView :public QWidget {
	Q_OBJECT
public:
	explicit ScreenView(QWidget* parent = nullptr);
	void setImage(const QImage& img);
	void setBox(const QRect& box, int state);//state:0:lost/1:accept/2:coast

protected:
	void paintEvent(QPaintEvent* e)override;

private:
	QImage m_img;
	QRect m_box;
	int m_state = 0;

signals:
	void nccThresholdChanged(double v);
	void trackHighChanged(double v);
	void trackLowChanged(double v);
	void lostFramesChanged(int v);
};