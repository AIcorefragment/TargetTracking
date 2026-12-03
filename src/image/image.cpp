// ============================================================
//  src/image/image.cpp  ——  图像基础模块实现
//  【负责人：周雨欣】
//
//  待实现。函数签名见 image.h，逐个填 TODO。
//  未实现时返回安全值（全黑图 / 0），保证程序不崩。
// ============================================================
#include "image.h"

namespace core {

Gray toGray(const unsigned char* bgr, int w, int h, int stride)
{
    (void)bgr;
    (void)stride;
    // TODO(周雨欣): 彩色转灰度
    return Gray(w, h);
}

Gray downsample(const Gray& s, int f)
{
    if (f <= 1) return s;
    int nw = s.w / f, nh = s.h / f;
    if (nw < 1) nw = 1;
    if (nh < 1) nh = 1;
    // TODO(周雨欣): 缩小 f 倍
    return Gray(nw, nh);
}

Gray resizeBilinear(const Gray& s, int nw, int nh)
{
    (void)s;
    if (nw < 1 || nh < 1) return Gray();
    // TODO(周雨欣): 缩放到任意尺寸
    return Gray(nw, nh);
}

Gray crop(const Gray& s, int x0, int y0, int w, int h)
{
    (void)s;
    (void)x0;
    (void)y0;
    if (w <= 0 || h <= 0) return Gray();
    // TODO(周雨欣): 从大图裁出一块
    return Gray(w, h);
}

Gray gammaCorrect(const Gray& s, double gamma)
{
    (void)gamma;
    // TODO(周雨欣): 伽玛矫正
    return s;
}

Gray gaussianBlur(const Gray& s, double sigma)
{
    (void)sigma;
    // TODO(周雨欣): 高斯模糊
    return s;
}

Gray downsampleGauss(const Gray& s, int f, double sigma)
{
    (void)sigma;
    // TODO(周雨欣): 高斯后降采样
    return downsample(s, f);
}

double colorSimilarity(const Gray& a, const Gray& b)
{
    (void)a;
    (void)b;
    // TODO(周雨欣): 两张图的颜色相似度，返回 0~1
    return 0.0;
}

void Integral::build(const Gray& g)
{
    (void)g;
    // TODO(周雨欣): 建积分图
    w = 0;
    h = 0;
    S.clear();
    S2.clear();
}

long long Integral::sum(int x, int y, int tw, int th) const
{
    (void)x; (void)y; (void)tw; (void)th;
    // TODO(周雨欣): 查矩形像素和
    return 0;
}

long long Integral::sum2(int x, int y, int tw, int th) const
{
    (void)x; (void)y; (void)tw; (void)th;
    // TODO(周雨欣): 查矩形像素平方和
    return 0;
}

void Pyramid::build(const Gray& src)
{
    (void)src;
    // TODO(周雨欣): 建原图 / 1/2 / 1/4 三级
    lv[0] = Gray();
    lv[1] = Gray();
    lv[2] = Gray();
}

ViewMap ViewMap::fit(int imgW, int imgH, int viewW, int viewH)
{
    (void)viewW;
    (void)viewH;
    ViewMap m;
    m.imgW = imgW;
    m.imgH = imgH;
    // TODO(周雨欣): 计算缩放比与偏移
    return m;
}

int ViewMap::toImageX(int mx) const
{
    (void)mx;
    // TODO(周雨欣): 窗口 x 换算成图像 x
    return 0;
}

int ViewMap::toImageY(int my) const
{
    (void)my;
    // TODO(周雨欣): 窗口 y 换算成图像 y
    return 0;
}

} // namespace core
