#include"ScreenView.h"
#include<QPainter>

ScreenView::ScreenView(QWidget* parent)
	:QWidget(parent) {
	
}

void ScreenView::setImage(const QImage& img) {
	m_img = img;
	update();
}

void ScreenView::paintEvent(QPaintEvent* e) {
	Q_UNUSED(e);
	QPainter painter(this);
	if (m_img.isNull())
		return;
	painter.drawImage(rect(), m_img);
}