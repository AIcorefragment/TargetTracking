#pragma once

#include<QWidget>
#include<QImage>

class ScreenView :public QWidget {
	Q_OBJECT
public:
	explicit ScreenView(QWidget* parent = nullptr);
	void setImage(const QImage& img);

protected:
	void paintEvent(QPaintEvent* e)override;

private:
	QImage m_img;
};