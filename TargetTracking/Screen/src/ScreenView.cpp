#include"ScreenView.h"
#include<QPainter>
#include<QPen>

ScreenView::ScreenView(QWidget* parent)
	:QWidget(parent) {
	
}

void ScreenView::setImage(const QImage& img) {
	m_img = img;
	update();
}

void ScreenView::setBox(const QRect& box, int state) {
	m_box = box;
	m_state = state;
	update();
}

void ScreenView::paintEvent(QPaintEvent* e) {
	Q_UNUSED(e);
	QPainter painter(this);
	if (m_img.isNull())
		return;

	double sw = (double)width() / m_img.width();
	double sh = (double)height() / m_img.height();
	double s = sw < sh ? sw : sh;
	int w = (int)(m_img.width() * s);
	int h = (int)(m_img.height() * s);
	int x = (width() - w) / 2;
	int y = (height() - h) / 2;

	painter.drawImage(QRect(x, y, w, h), m_img);

	if (m_state == 0 || m_box.isEmpty())
		return;
	QRect drawBox(x + (int)(m_box.x() * s), y + (int)(m_box.y() * s), (int)(m_box.width() * s), (int)(m_box.height() * s));
	QPen pen;
	if (m_state == 1) {
		pen.setColor(Qt::green);
		pen.setWidth(2);
	}
	else {
		pen.setColor(QColor(255, 165, 0));
		pen.setWidth(2);
		pen.setStyle(Qt::DashLine);
	}

	painter.setPen(pen);
	painter.setBrush(Qt::NoBrush);
	painter.drawRect(drawBox);
}