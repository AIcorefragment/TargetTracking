#include"ScreenView.h"
#include<QPainter>
#include<QPen>
#include<QFont>			// [Lead fix] HUD 字体设置
#include<QFontMetrics>	// [Lead fix] HUD 文本尺寸测量
#include<QVBoxLayout>
#include<QHBoxLayout>
#include<QLabel>
#include<QSlider>
#include<algorithm>		// [Lead fix] 用于 std::max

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

// [Lead fix] 合并帧图、框、状态与性能指标更新，单次 update() 避免双次重绘闪烁
void ScreenView::setFrame(const QImage& img, const QRect& box, int state, double score, double ms) {
	const auto now = std::chrono::steady_clock::now();
	double instFps = 0.0;
	// 优先按实际到达帧间隔计算瞬时 FPS，首帧或极短间隔时回退算法耗时，避免除零
	if (m_hasLastFrameTime) {
		const double dtMs = std::chrono::duration<double, std::milli>(now - m_lastFrameTime).count();
		if (dtMs > 0.5) instFps = 1000.0 / dtMs;
	} else if (ms > 0.5) {
		instFps = 1000.0 / ms;
	}
	m_lastFrameTime = now;
	m_hasLastFrameTime = true;
	if (instFps > 0.0) {
		m_fps = (m_fps <= 0.0) ? instFps : (0.85 * m_fps + 0.15 * instFps);
	}

	m_img = img;
	m_box = box;
	m_state = state;
	m_score = score;
	m_frameMs = ms;
	m_hasHud = true;
	update();
}

// [Lead fix] 在视频画布左上角绘制半透明黑底白字 HUD
void ScreenView::drawHud(QPainter& painter, int originX, int originY) const {
	const QString stateText = (m_state == 1) ? "TRACK" : ((m_state == 2) ? "COAST" : "LOST");
	const QString lines[4] = {
		QString("State: %1").arg(stateText),
		QString("Score: %1").arg(m_score, 0, 'f', 3),
		QString("Time : %1 ms").arg(m_frameMs, 0, 'f', 1),
		QString("FPS  : %1").arg(m_fps, 0, 'f', 1)
	};

	QFont font = painter.font();
	font.setPointSize(10);
	font.setBold(true);
	painter.setFont(font);
	const QFontMetrics fm(font);

	// 根据字体度量计算黑底背景框大小，适配不同 DPI 缩放
	int maxW = 0;
	for (const QString& line : lines) {
		maxW = std::max(maxW, fm.horizontalAdvance(line));
	}
	const int lineH = fm.height() + 2;
	const int padX = 8;
	const int padY = 6;
	const QRect bgRect(originX, originY, maxW + padX * 2, lineH * 4 + padY * 2);

	painter.setPen(Qt::NoPen);
	painter.setBrush(QColor(0, 0, 0, 165));
	painter.drawRoundedRect(bgRect, 6, 6);

	painter.setPen(Qt::white);
	int textY = originY + padY + fm.ascent();
	for (const QString& line : lines) {
		painter.drawText(originX + padX, textY, line);
		textY += lineH;
	}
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

	// [Lead fix] 仅在非 LOST 且框非空时画目标框，避免提前 return 跳过 HUD 绘制
	if (m_state != 0 && !m_box.isEmpty()) {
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

	// [Lead fix] 左上角叠层显示状态、分数、耗时与平滑 FPS
	if (m_hasHud) {
		drawHud(painter, x + 10, y + 10);
	}
}