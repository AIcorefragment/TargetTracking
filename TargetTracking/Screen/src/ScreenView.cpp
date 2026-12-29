#include"ScreenView.h"
#include<QPainter>
#include<QPen>
#include<QVBoxLayout>
#include<QHBoxLayout>
#include<QLabel>
#include<QSlider>

static const int kPanelHeight = 44;

ScreenView::ScreenView(QWidget* parent)
	:QWidget(parent) {
	
	QWidget* panel = new QWidget(this);
	panel->setFixedHeight(kPanelHeight);
	QHBoxLayout* bar = new QHBoxLayout(panel);
	bar->setContentsMargins(0, 0, 0, 0);

	auto makeThresholdRow = [&](const QString& name, int init)->QSlider* {
		QLabel* lb = new QLabel(name);
		lb->setMinimumWidth(70);
		QSlider* sl = new QSlider(Qt::Horizontal);
		sl->setRange(30, 90);
		sl->setValue(init);
		QLabel* val = new QLabel(QString::number(init / 100.0, 'f', 2));
		val->setFixedWidth(40);
		QObject::connect(sl, &QSlider::valueChanged, [val](int v) {
			val->setText(QString::number(v / 100.0, 'f', 2));
			});
		bar->addWidget(lb);
		bar->addWidget(sl, 1);
		bar->addWidget(val);
		return sl;
		};

	auto makeIntRow = [&](const QString& name, int lo, int hi, int init)->QSlider* {
		QLabel* lb = new QLabel(name);
		lb->setMinimumWidth(70);
		QSlider* sl = new QSlider(Qt::Horizontal);
		sl->setRange(lo, hi);
		sl->setValue(init);
		QLabel* val = new QLabel(QString::number(init));
		val->setFixedWidth(40);
		QObject::connect(sl, &QSlider::valueChanged, [val](int v) {
			val->setText(QString::number(v));
			});
		bar->addWidget(lb);
		bar->addWidget(sl, 1);
		bar->addWidget(val);
		return sl;
		};

	// [Lead fix] 对齐后端初始阈值（ncc=0.40 <= trackLow=0.40 <= trackHigh=0.60）
	QSlider* sNcc = makeThresholdRow("匹配阈值", 40);
	QObject::connect(sNcc, &QSlider::valueChanged, this, [this](int v) {emit nccThresholdChanged(v / 100.0);});

	QSlider* sHigh = makeThresholdRow("跟踪高分", 60);
	QObject::connect(sHigh, &QSlider::valueChanged, this, [this](int v) {emit trackHighChanged(v / 100.0);});

	QSlider* sLow = makeThresholdRow("跟踪低分", 40);
	QObject::connect(sLow, &QSlider::valueChanged, this, [this](int v) {emit trackLowChanged(v / 100.0);});

	QSlider* sLost = makeIntRow("丢失帧数", 1, 30, 8);
	QObject::connect(sLost, &QSlider::valueChanged, this, [this](int v) {emit lostFramesChanged(v);});

	QVBoxLayout* root = new QVBoxLayout(this);
	root->setContentsMargins(4, 4, 4, 4);
	root->addStretch(1);
	root->addWidget(panel);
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

	const int topH = height() - kPanelHeight - 8;
	if (topH <= 0)
		return;

	double sw = (double)width() / m_img.width();
	double sh = (double)topH / m_img.height();
	double s = sw < sh ? sw : sh;
	int w = (int)(m_img.width() * s);
	int h = (int)(m_img.height() * s);
	int x = (width() - w) / 2;
	int y = (topH - h) / 2;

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