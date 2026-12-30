#include "App/inc/Pipeline.h"
#include "Core/inc/Types.h"
#include "Detect/inc/NccDetector.h"
#include "Track/inc/StubTracker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// 压测配置参数（ds=0 表示按分辨率与模板尺寸自适应降采样）
struct BenchConfig {
    int ds = 0;
    bool dsAuto = false;
    int videoW = 0;
    int videoH = 0;
    int templW = 0;
    int templH = 0;
    int maxFrames = 300;
    bool noUpdate = false;
    double alpha = 0.15;
    double beta = 0.05;
    double ncc = 0.40;
    double low = 0.40;
    double high = 0.60;
    std::string templatePath;
    std::string videoPath;
    double videoFps = 0.0;
    int videoFrameCount = 0;
    bool diag = false;
    bool maxFramesSet = false;
    std::string diagDir;
    std::string diagTag;
};

// f >= 200 期间连续 state == 1 段落摘要
struct AcceptSegment {
    int startFrame = 0;
    int endFrame = 0;
    double maxScore = 0.0;
    tt::Rect repBox{};
};

// 全程及后半段（f >= 200）量化统计指标
struct BenchStats {
    int totalFrames = 0;
    int acceptFrames = 0;
    int coastFrames = 0;
    int lostFrames = 0;
    int maxAcceptStreak = 0;
    int initAcceptFrames = 0;
    int lostToCoastCount = 0;
    int stateFlips = 0;
    bool hasCoastBox = false;
    int coastMinWorkDim = 0;
    int coastMinOrigW = 0;
    int coastMinOrigH = 0;
    int localCount = 0;
    int fullCount = 0;
    double localTotalMs = 0.0;
    double fullTotalMs = 0.0;
    int lateAccept = 0;
    int lateCoast = 0;
    int lateLost = 0;
    int lateFalseLockY210 = 0;
    double lateMaxScore = 0.0;
    std::vector<AcceptSegment> lateAcceptSegs;
    std::vector<AcceptSegment> allAcceptSegs;
    int trackJumpCount = 0;
    int shortLostJumpCount = 0;
    int coastShrinkCount = 0;
    int dupSkips = 0;
};

// 全程段落与异常跳变跟踪状态
struct AnomalyTracker {
    int prevState = -1;
    bool hasLastTrack = false;
    double lastTrackCx = 0.0;
    double lastTrackCy = 0.0;
    int preCoastW = 0;
    int preCoastH = 0;
    int lostGap = 0;
    bool inAllSeg = false;
};

// 每 20 帧抽样记录
struct SampleRow {
    int frame = 0;
    int state = 0;
    bool isFull = false;
    double score = 0.0;
    tt::Rect box{};
    double ms = 0.0;
};

// 包装检测器，记录每帧搜索窗口与最高分（不修改核心类接口）
class LoggingDetector : public IDetector {
public:
    explicit LoggingDetector(IDetector* inner) : inner_(inner) {}
    void setTemplate(const tt::Image& templ) override { inner_->setTemplate(templ); }

    std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override {
        lastRegion = searchRegion;
        auto boxes = inner_->detect(frame, searchRegion);
        lastTopScore = 0.0;
        for (const auto& b : boxes) {
            if (b.score > lastTopScore) lastTopScore = b.score;
        }
        return boxes;
    }

    tt::Rect lastRegion{};
    double lastTopScore = 0.0;

private:
    IDetector* inner_;
};

// 从当前工作目录向上最多 4 级查找默认资源文件
std::string findAssetPath(const std::string& relPath) {
    namespace fs = std::filesystem;
    fs::path dir = fs::current_path();
    for (int i = 0; i <= 4; ++i) {
        fs::path candidate = dir / relPath;
        if (fs::exists(candidate)) return candidate.string();
        if (!dir.has_parent_path() || dir == dir.parent_path()) break;
        dir = dir.parent_path();
    }
    return relPath;
}

// 将 OpenCV 图像转为内部灰度 tt::Image（与 main.cpp 灰度权重一致）
tt::Image matToGrayImage(const cv::Mat& src) {
    tt::Image img;
    img.width = src.cols;
    img.height = src.rows;
    img.data.resize(static_cast<size_t>(img.width) * static_cast<size_t>(img.height));

    for (int y = 0; y < src.rows; ++y) {
        if (src.channels() == 1) {
            const unsigned char* row = src.ptr<unsigned char>(y);
            for (int x = 0; x < src.cols; ++x) {
                img.data[static_cast<size_t>(y) * img.width + x] = row[x];
            }
        } else {
            const cv::Vec3b* row = src.ptr<cv::Vec3b>(y);
            for (int x = 0; x < src.cols; ++x) {
                int b = row[x][0], g = row[x][1], r = row[x][2];
                img.data[static_cast<size_t>(y) * img.width + x] =
                    static_cast<unsigned char>((r * 77 + g * 150 + b * 29) >> 8);
            }
        }
    }
    return img;
}

// 盒式均值降采样（与 main.cpp 的 downsample 保持一致）
tt::Image downsampleImage(const tt::Image& src, int factor) {
    if (factor <= 1) return src;
    tt::Image dst;
    dst.width = src.width / factor;
    dst.height = src.height / factor;
    dst.data.resize(static_cast<size_t>(dst.width) * static_cast<size_t>(dst.height));

    const int area = factor * factor;
    for (int y = 0; y < dst.height; ++y) {
        for (int x = 0; x < dst.width; ++x) {
            int sum = 0;
            for (int j = 0; j < factor; ++j) {
                for (int i = 0; i < factor; ++i) {
                    sum += src.at(x * factor + i, y * factor + j);
                }
            }
            dst.data[static_cast<size_t>(y) * dst.width + x] = static_cast<unsigned char>(sum / area);
        }
    }
    return dst;
}

// 按视频分辨率自适应计算降采样倍率，并保护小目标模板短边不低于 16px
int computeAdaptiveDs(int frameW, int templW, int templH) {
    int safeW = (frameW > 0) ? frameW : 1280;
    int ds = std::clamp(static_cast<int>(std::lround(safeW / 640.0)), 1, 6);
    if (std::min(templW, templH) >= 16) {
        while (ds > 1 && std::min(templW / ds, templH / ds) < 16) {
            --ds;
        }
    }
    return ds;
}

// 解析命令行参数，校验缺少值或非法参数
bool parseArgs(int argc, char* argv[], BenchConfig& cfg) {
    auto needVal = [&](int& i, const std::string& opt) -> const char* {
        if (i + 1 >= argc) {
            std::cerr << "Missing value for option: " << opt << "\n";
            return nullptr;
        }
        return argv[++i];
    };

    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--no-update") cfg.noUpdate = true;
            else if (arg == "--diag") cfg.diag = true;
            else if (arg == "--ds") { if (auto* v = needVal(i, arg)) cfg.ds = std::max(0, std::stoi(v)); else return false; }
            else if (arg == "--max-frames") {
                if (auto* v = needVal(i, arg)) { cfg.maxFrames = std::stoi(v); cfg.maxFramesSet = true; }
                else return false;
            }
            else if (arg == "--alpha") { if (auto* v = needVal(i, arg)) cfg.alpha = std::stod(v); else return false; }
            else if (arg == "--beta") { if (auto* v = needVal(i, arg)) cfg.beta = std::stod(v); else return false; }
            else if (arg == "--ncc") { if (auto* v = needVal(i, arg)) cfg.ncc = std::stod(v); else return false; }
            else if (arg == "--low") { if (auto* v = needVal(i, arg)) cfg.low = std::stod(v); else return false; }
            else if (arg == "--high") { if (auto* v = needVal(i, arg)) cfg.high = std::stod(v); else return false; }
            else if (arg == "--template") { if (auto* v = needVal(i, arg)) cfg.templatePath = v; else return false; }
            else if (arg == "--video") { if (auto* v = needVal(i, arg)) cfg.videoPath = v; else return false; }
            else if (arg == "--diag-dir") { if (auto* v = needVal(i, arg)) cfg.diagDir = v; else return false; }
            else if (arg == "--diag-tag") { if (auto* v = needVal(i, arg)) cfg.diagTag = v; else return false; }
            else {
                std::cerr << "Unknown option: " << arg << "\n";
                return false;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Argument parse error: " << e.what() << "\n";
        return false;
    }
    return true;
}

// 累计单帧全局状态、耗时、状态翻转、COAST 最小框与 LOST->COAST 幽灵跳变
void recordFrameState(uint8_t state, bool isFull, double ms, const tt::Rect& workBox,
                      const tt::Rect& origBox, BenchStats& st, int& prevState,
                      bool& inInitAccept, int& curAcceptStreak) {
    if (isFull) { ++st.fullCount; st.fullTotalMs += ms; }
    else { ++st.localCount; st.localTotalMs += ms; }

    // 统计状态翻转次数及 LOST(0) -> COAST(2) 幽灵跳变
    if (prevState != -1 && prevState != static_cast<int>(state)) ++st.stateFlips;
    if (prevState == 0 && state == 2) ++st.lostToCoastCount;
    prevState = static_cast<int>(state);

    if (inInitAccept) {
        if (state == 1) ++st.initAcceptFrames;
        else inInitAccept = false;
    }

    if (state == 1) {
        ++st.acceptFrames;
        ++curAcceptStreak;
        st.maxAcceptStreak = std::max(st.maxAcceptStreak, curAcceptStreak);
    } else if (state == 2) {
        ++st.coastFrames;
        curAcceptStreak = 0;
        int workMin = std::min(workBox.w, workBox.h);
        if (!st.hasCoastBox || workMin < st.coastMinWorkDim) {
            st.hasCoastBox = true;
            st.coastMinWorkDim = workMin;
            st.coastMinOrigW = origBox.w;
            st.coastMinOrigH = origBox.h;
        }
    } else {
        ++st.lostFrames;
        curAcceptStreak = 0;
    }
}

// 记录后半段（f >= 200）三态帧数、最高分、y<210 误锁及所有 state==1 段落
void recordLateFrame(int frameIdx, uint8_t state, double score, const tt::Rect& origBox,
                     BenchStats& st, bool& inLateSeg) {
    if (frameIdx < 200) return;
    st.lateMaxScore = std::max(st.lateMaxScore, score);

    if (state == 1) {
        ++st.lateAccept;
        if (origBox.y < 210) ++st.lateFalseLockY210;
        if (!inLateSeg) {
            st.lateAcceptSegs.push_back(AcceptSegment{frameIdx, frameIdx, score, origBox});
            inLateSeg = true;
        } else {
            auto& seg = st.lateAcceptSegs.back();
            seg.endFrame = frameIdx;
            if (score > seg.maxScore) {
                seg.maxScore = score;
                seg.repBox = origBox;
            }
        }
    } else {
        inLateSeg = false;
        if (state == 2) ++st.lateCoast;
        else ++st.lateLost;
    }
}

// 记录全片 state==1 连续段落与 4 项逐帧异常计数（不含 dup_skips）
void recordAllSegmentsAndAnomalies(int frameIdx, uint8_t state, double score,
                                   const tt::Rect& workBox, const tt::Rect& origBox,
                                   BenchStats& st, AnomalyTracker& trk) {
    const double cx = origBox.x + origBox.w * 0.5;
    const double cy = origBox.y + origBox.h * 0.5;
    if (state == 1) {
        if (trk.prevState == 1 && trk.hasLastTrack && std::hypot(cx - trk.lastTrackCx, cy - trk.lastTrackCy) > 200.0) {
            ++st.trackJumpCount;
        } else if (trk.prevState == 0 && trk.hasLastTrack && trk.lostGap <= 30 &&
                   std::hypot(cx - trk.lastTrackCx, cy - trk.lastTrackCy) > 300.0) {
            ++st.shortLostJumpCount;
        }
        trk.hasLastTrack = true;
        trk.lastTrackCx = cx;
        trk.lastTrackCy = cy;
        trk.preCoastW = workBox.w;
        trk.preCoastH = workBox.h;
        trk.lostGap = 0;
        if (!trk.inAllSeg) {
            st.allAcceptSegs.push_back(AcceptSegment{frameIdx, frameIdx, score, origBox});
            trk.inAllSeg = true;
        } else {
            auto& seg = st.allAcceptSegs.back();
            seg.endFrame = frameIdx;
            if (score > seg.maxScore) { seg.maxScore = score; seg.repBox = origBox; }
        }
    } else {
        trk.inAllSeg = false;
        if (state == 2) {
            if (trk.preCoastW > 0 && trk.preCoastH > 0 &&
                (static_cast<float>(workBox.w) < 0.80f * static_cast<float>(trk.preCoastW) ||
                 static_cast<float>(workBox.h) < 0.80f * static_cast<float>(trk.preCoastH))) {
                ++st.coastShrinkCount;
            }
            trk.lostGap = 0;
        } else {
            trk.preCoastW = 0;
            trk.preCoastH = 0;
            ++trk.lostGap;
        }
    }
    trk.prevState = static_cast<int>(state);
}

// 计算两矩形 IoU（用于非重叠主次峰差值计算）
double computeRectIoU(const tt::Rect& a, const tt::Rect& b) {
    int x1 = std::max(a.x, b.x);
    int y1 = std::max(a.y, b.y);
    int x2 = std::min(a.x + a.w, b.x + b.w);
    int y2 = std::min(a.y + a.h, b.y + b.h);
    double inter = static_cast<double>(std::max(0, x2 - x1)) * std::max(0, y2 - y1);
    double areaA = static_cast<double>(std::max(0, a.w)) * std::max(0, a.h);
    double areaB = static_cast<double>(std::max(0, b.w)) * std::max(0, b.h);
    double uni = areaA + areaB - inter;
    return (uni > 0.0) ? (inter / uni) : 0.0;
}

// 打印 --diag 素材几何信息与全图金字塔实际原图覆盖范围（含低尺度 0.35/0.42 与高尺度 1.65/1.85）
void printDiagGeometry(const BenchConfig& cfg, const tt::Image& templDs, float initGyRatio) {
    NccDetector::Config dcfg;
    const bool useExtraLow = (std::min(templDs.width, templDs.height) >= 36);
    std::vector<double> scales;
    if (useExtraLow) { scales.push_back(0.35); scales.push_back(0.42); }
    for (double s = dcfg.minScale; s <= dcfg.maxScale + 1e-6; s += dcfg.coarseScaleStep) {
        scales.push_back(s);
    }
    scales.push_back(1.65);
    scales.push_back(1.85);
    const int workFrameW = (cfg.ds > 0) ? (cfg.videoW / cfg.ds) : cfg.videoW;
    const int workFrameH = (cfg.ds > 0) ? (cfg.videoH / cfg.ds) : cfg.videoH;
    int minW = 0, minH = 0, maxW = 0, maxH = 0;
    for (double s : scales) {
        int sw = static_cast<int>(std::lround(templDs.width * s));
        int sh = static_cast<int>(std::lround(templDs.height * s));
        if (std::min(sw, sh) < dcfg.minTemplateDim) continue;
        if (workFrameW > 0 && workFrameH > 0 && (sw > workFrameW || sh > workFrameH)) continue;
        if (minW == 0) { minW = sw; minH = sh; }
        maxW = sw;
        maxH = sh;
    }
    double hwRatio = (cfg.templW > 0) ? (static_cast<double>(cfg.templH) / cfg.templW) : 0.0;
    std::cout << "=== Diag Geometry ===\n"
              << std::fixed << std::setprecision(2)
              << "video=" << cfg.videoW << "x" << cfg.videoH << " @ " << cfg.videoFps
              << " fps (" << cfg.videoFrameCount << " frames)\n"
              << "templ=" << cfg.templW << "x" << cfg.templH << " (h/w=" << hwRatio
              << ") | auto_ds=" << cfg.ds << " | templ_ds=" << templDs.width << "x" << templDs.height
              << " | initGyRatio=" << std::setprecision(3) << initGyRatio << "\n"
              << "pyramid_cover_orig=" << minW * cfg.ds << "x" << minH * cfg.ds
              << " .. " << maxW * cfg.ds << "x" << maxH * cfg.ds
              << " (scales " << (useExtraLow ? "0.35/0.42+" : "")
              << "0.50..1.50+1.65/1.85, minDim=" << dcfg.minTemplateDim << ")\n";
}

// 打印关键帧 Top-5 候选分项表及非重叠主次峰差值
void printDiagTop5(int frameIdx, const std::string& label, int ds, const tt::TrackResult& r,
                   const std::vector<NccDetector::DiagCand>& cands) {
    bool hasMargin = false;
    double margin = 0.0;
    if (!cands.empty()) {
        for (size_t i = 1; i < cands.size(); ++i) {
            if (computeRectIoU(cands[0].box.rect, cands[i].box.rect) < 0.2) {
                margin = static_cast<double>(cands[0].finalScore) - cands[i].finalScore;
                hasMargin = true;
                break;
            }
        }
    }
    std::cout << "[DIAG_FRAME] f=" << frameIdx << " (" << label << ") state=" << static_cast<int>(r.state)
              << " cands=" << cands.size() << " margin=";
    if (hasMargin) std::cout << std::fixed << std::setprecision(3) << margin << "\n";
    else std::cout << "N/A\n";
    size_t limit = std::min<size_t>(5, cands.size());
    for (size_t i = 0; i < limit; ++i) {
        const auto& c = cands[i];
        std::cout << "  #" << (i + 1) << " box=(" << c.box.rect.x * ds << "," << c.box.rect.y * ds << ","
                  << c.box.rect.w * ds << "x" << c.box.rect.h * ds << ") "
                  << std::fixed << std::setprecision(3)
                  << "final=" << c.finalScore << " gray=" << c.grayNcc << " grad=" << c.gradNcc
                  << " hog=" << c.hogSim << " gyRatio=" << c.gyRatio << " chroma=";
        if (c.chromaSim < 0.0f) std::cout << "N/A\n";
        else std::cout << c.chromaSim << "\n";
    }
}

// 在关键帧绘制 Top-3 候选框与分项标注并保存 JPG
void saveDiagSnapshot(const cv::Mat& frame, const std::vector<NccDetector::DiagCand>& cands,
                      const tt::Rect& fallbackOrigBox, int ds, const std::string& outPath) {
    cv::Mat vis = frame.clone();
    const cv::Scalar colors[3] = {{0, 255, 0}, {0, 255, 255}, {0, 0, 255}};
    size_t count = std::min<size_t>(3, cands.size());
    for (size_t i = 0; i < count; ++i) {
        const auto& c = cands[i];
        cv::Rect rc(c.box.rect.x * ds, c.box.rect.y * ds, c.box.rect.w * ds, c.box.rect.h * ds);
        cv::rectangle(vis, rc, colors[i], 2);
        std::ostringstream oss;
        oss << "#" << (i + 1) << std::fixed << std::setprecision(2)
            << " f=" << c.finalScore << " g=" << c.grayNcc
            << " gr=" << c.gradNcc << " h=" << c.hogSim;
        cv::putText(vis, oss.str(), cv::Point(rc.x, std::max(18, rc.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, colors[i], 1, cv::LINE_AA);
    }
    if (count == 0 && fallbackOrigBox.w > 0 && fallbackOrigBox.h > 0) {
        cv::Rect rc(fallbackOrigBox.x, fallbackOrigBox.y, fallbackOrigBox.w, fallbackOrigBox.h);
        cv::rectangle(vis, rc, colors[0], 2);
        cv::putText(vis, "DCF_LOCK", cv::Point(rc.x, std::max(18, rc.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, colors[0], 1, cv::LINE_AA);
    }
    cv::imwrite(outPath, vis);
}

// 逐帧运行检测与跟踪流水线，由 syncTrackState 驱动双引擎与原型库（支持 3 通道 BGR 侧通道）
BenchStats runBenchmark(const BenchConfig& cfg, cv::VideoCapture& cap, const tt::Image& templ,
                        const cv::Mat& colorTempl, std::vector<SampleRow>& samples) {
    NccDetector detector;
    detector.setTemplate(templ);
    if (!colorTempl.empty() && colorTempl.channels() == 3) {
        detector.setColorTemplate(colorTempl.data, colorTempl.cols, colorTempl.rows,
                                  static_cast<int>(colorTempl.step));
    }
    detector.setScoreThreshold(cfg.ncc);
    if (cfg.diag) {
        detector.setDiagEnabled(true);
        printDiagGeometry(cfg, templ, detector.initGyRatio());
        if (!cfg.diagDir.empty()) std::filesystem::create_directories(cfg.diagDir);
    }
    LoggingDetector logged(&detector);

    StubTracker tracker;
    tracker.setTrackLow(cfg.low);
    tracker.setTrackHigh(cfg.high);

    Pipeline pipeline;
    pipeline.setDetector(&logged);
    pipeline.setTracker(&tracker);

    BenchStats st;
    int prevState = -1, curAcceptStreak = 0;
    bool inInitAccept = true, inLateSeg = false, seenFirstLock = false;
    AnomalyTracker anomalyTrk;
    std::string tag = cfg.diagTag.empty() ? std::filesystem::path(cfg.videoPath).stem().string() : cfg.diagTag;
    cv::Mat frame, colorSmall;

    while ((cfg.maxFrames <= 0 || st.totalFrames < cfg.maxFrames) && cap.read(frame)) {
        tt::Image small = downsampleImage(matToGrayImage(frame), cfg.ds);
        if (!colorTempl.empty() && frame.channels() == 3 && small.width > 0 && small.height > 0) {
            if (frame.cols == small.width && frame.rows == small.height) {
                colorSmall = frame;
            } else {
                cv::resize(frame, colorSmall, cv::Size(small.width, small.height), 0.0, 0.0, cv::INTER_AREA);
            }
            detector.setColorFrame(colorSmall.data, colorSmall.cols, colorSmall.rows,
                                   static_cast<int>(colorSmall.step));
        }

        auto t0 = Clock::now();
        tt::TrackResult r = pipeline.process(small);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        if (!cfg.noUpdate) {
            detector.syncTrackState(small, r.rect, static_cast<int>(r.state));
        }
        detector.clearColorFrame();

        bool isFull = (logged.lastRegion.w == small.width && logged.lastRegion.h == small.height);
        tt::Rect origBox{r.rect.x * cfg.ds, r.rect.y * cfg.ds, r.rect.w * cfg.ds, r.rect.h * cfg.ds};
        recordFrameState(r.state, isFull, ms, r.rect, origBox, st, prevState, inInitAccept, curAcceptStreak);
        recordLateFrame(st.totalFrames, r.state, logged.lastTopScore, origBox, st, inLateSeg);
        recordAllSegmentsAndAnomalies(st.totalFrames, r.state, logged.lastTopScore, r.rect, origBox, st, anomalyTrk);

        if (cfg.diag) {
            const int f = st.totalFrames;
            const bool isFirstLock = (!seenFirstLock && r.state == 1);
            if (isFirstLock) seenFirstLock = true;
            const bool isKey = (f == 0 || f == 30 || f == 60 || isFirstLock);
            if (isKey) {
                std::string lbl = isFirstLock ? (f == 0 ? "f0+FIRST_LOCK" : "FIRST_LOCK") : ("f" + std::to_string(f));
                printDiagTop5(f, lbl, cfg.ds, r, detector.lastFullScanDiag());
            }
            if (!cfg.diagDir.empty()) {
                std::filesystem::path dir(cfg.diagDir);
                if (f == 0) saveDiagSnapshot(frame, detector.lastFullScanDiag(), origBox, cfg.ds, (dir / (tag + "_f0.jpg")).string());
                if (isFirstLock) saveDiagSnapshot(frame, detector.lastFullScanDiag(), origBox, cfg.ds, (dir / (tag + "_lock_f" + std::to_string(f) + ".jpg")).string());
            }
        }

        if (st.totalFrames % 20 == 0) {
            samples.push_back(SampleRow{st.totalFrames, static_cast<int>(r.state), isFull, logged.lastTopScore, origBox, ms});
        }
        ++st.totalFrames;
    }
    st.dupSkips = detector.duplicateSkipCount();
    return st;
}

// 输出全片所有 state == 1 连续段落清单及 5 项结构化异常计数
void printTrajectoryReport(const BenchStats& st) {
    std::cout << "=== All Accept Segments (f0..end) ===\n";
    if (st.allAcceptSegs.empty()) {
        std::cout << "  (none)\n";
    } else {
        for (const auto& seg : st.allAcceptSegs) {
            int len = seg.endFrame - seg.startFrame + 1;
            std::cout << "  SEG [" << seg.startFrame << ".." << seg.endFrame << "] len=" << len
                      << " rep=(" << seg.repBox.x << "," << seg.repBox.y << ","
                      << seg.repBox.w << "x" << seg.repBox.h << ") max="
                      << std::fixed << std::setprecision(3) << seg.maxScore << "\n";
        }
    }
    std::cout << "Anomalies: track_jump=" << st.trackJumpCount
              << " short_lost_jump=" << st.shortLostJumpCount
              << " coast_shrink=" << st.coastShrinkCount
              << " late_y210=" << st.lateFalseLockY210
              << " dup_skips=" << st.dupSkips << "\n\n";
}

// 输出后半段（f >= 200）详细统计与全部 state == 1 段落摘要
void printLateSummary(const BenchStats& st) {
    std::cout << "=== Late Clip Stats (f >= 200) ===\n";
    int lateTotal = st.lateAccept + st.lateCoast + st.lateLost;
    if (lateTotal <= 0) {
        std::cout << "(no frames >= 200)\n\n";
        return;
    }
    std::cout << "Late accept/coast/lost     | " << st.lateAccept << " / " << st.lateCoast
              << " / " << st.lateLost << " (total=" << lateTotal << ")\n";
    std::cout << "Late max score             | " << std::fixed << std::setprecision(3) << st.lateMaxScore << "\n";
    std::cout << "Late y<210 false-lock(s=1) | " << st.lateFalseLockY210 << "\n";
    std::cout << "Late state==1 segments     | " << st.lateAcceptSegs.size() << "\n";
    for (const auto& seg : st.lateAcceptSegs) {
        int len = seg.endFrame - seg.startFrame + 1;
        std::cout << "  - f" << seg.startFrame << "..f" << seg.endFrame << " (len=" << len
                  << "), maxScore=" << std::setprecision(3) << seg.maxScore
                  << ", repBox=(" << seg.repBox.x << "," << seg.repBox.y << ","
                  << seg.repBox.w << "," << seg.repBox.h << ")\n";
    }
    std::cout << "\n";
}

// 输出结构化量化汇总表与每 20 帧抽样表
void printSummary(const BenchConfig& cfg, const BenchStats& st, const std::vector<SampleRow>& samples) {
    auto pct = [&](int n) { return st.totalFrames > 0 ? 100.0 * n / st.totalFrames : 0.0; };
    auto avg = [](double total, int n) { return n > 0 ? total / n : 0.0; };

    std::cout << "=== TargetTracking Headless Video Benchmark ===\n";
    std::cout << "Video: " << cfg.videoW << "x" << cfg.videoH
              << ", Template: " << cfg.templW << "x" << cfg.templH
              << ", DS: " << cfg.ds << " (" << (cfg.dsAuto ? "auto" : "manual") << ")\n";
    std::cout << "Config: ds=" << cfg.ds << ", maxFrames=" << cfg.maxFrames
              << ", update=" << (cfg.noUpdate ? "OFF" : "ON")
              << ", alpha=" << cfg.alpha << ", beta=" << cfg.beta
              << ", ncc=" << cfg.ncc << ", low=" << cfg.low << ", high=" << cfg.high << "\n";
    std::cout << "Assets: template=" << cfg.templatePath << " | video=" << cfg.videoPath << "\n\n";

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Metric                     | Value\n";
    std::cout << "---------------------------+-------------------------------------------\n";
    std::cout << "Total frames               | " << st.totalFrames << "\n";
    std::cout << "Accept frames              | " << st.acceptFrames << " (" << pct(st.acceptFrames) << "%)\n";
    std::cout << "Coast frames               | " << st.coastFrames << " (" << pct(st.coastFrames) << "%)\n";
    std::cout << "Lost frames                | " << st.lostFrames << " (" << pct(st.lostFrames) << "%)\n";
    std::cout << "Init accept streak         | " << st.initAcceptFrames
              << (st.initAcceptFrames > 0 ? " (f0..f" + std::to_string(st.initAcceptFrames - 1) + ")" : " (none)") << "\n";
    std::cout << "Longest accept streak      | " << st.maxAcceptStreak << "\n";
    double flipsPer100 = (st.totalFrames > 0) ? (100.0 * st.stateFlips / st.totalFrames) : 0.0;
    std::cout << "State flips                | " << st.stateFlips
              << " (state_flips_per_100=" << flipsPer100 << ")\n";
    if (st.hasCoastBox) {
        std::cout << "Coast min box              | work_min_dim=" << st.coastMinWorkDim
                  << " px, orig_min=" << st.coastMinOrigW << "x" << st.coastMinOrigH << "\n";
    } else {
        std::cout << "Coast min box              | N/A\n";
    }
    std::cout << "Ghost LOST->COAST count    | " << st.lostToCoastCount << "\n";
    std::cout << "Local search avg time      | " << avg(st.localTotalMs, st.localCount) << " ms (n=" << st.localCount << ")\n";
    std::cout << "Full search avg time       | " << avg(st.fullTotalMs, st.fullCount) << " ms (n=" << st.fullCount << ")\n\n";

    printTrajectoryReport(st);
    printLateSummary(st);

    std::cout << "=== Per-20-Frame Samples ===\n";
    std::cout << "frame | state | mode  | score  | box(x,y,w,h)         | time(ms)\n";
    std::cout << "------+-------+-------+--------+----------------------+---------\n";
    for (const auto& s : samples) {
        std::ostringstream boxOss;
        boxOss << "(" << s.box.x << "," << s.box.y << "," << s.box.w << "," << s.box.h << ")";
        std::cout << std::setw(5) << s.frame << " | " << std::setw(5) << s.state << " | "
                  << std::setw(5) << (s.isFull ? "full" : "local") << " | "
                  << std::setw(6) << std::setprecision(3) << s.score << " | "
                  << std::left << std::setw(20) << boxOss.str() << std::right << " | "
                  << std::setw(7) << std::setprecision(2) << s.ms << "\n";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    BenchConfig cfg;
    if (!parseArgs(argc, argv, cfg)) return 1;
    if (cfg.templatePath.empty()) cfg.templatePath = findAssetPath("testuse/test.png");
    if (cfg.videoPath.empty()) cfg.videoPath = findAssetPath("testuse/test.mp4");

    // 读取参考模板与打开测试视频
    cv::Mat ref = cv::imread(cfg.templatePath);
    if (ref.empty()) {
        std::cerr << "Failed to read template: " << cfg.templatePath << "\n";
        return 1;
    }
    cv::VideoCapture cap(cfg.videoPath);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video: " << cfg.videoPath << "\n";
        return 1;
    }

    // 获取视频分辨率、帧率与帧数，并计算生效降采样倍率（ds=0 时自动自适应）
    int videoW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int videoH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    cfg.videoW = (videoW > 0) ? videoW : 1280;
    cfg.videoH = (videoH > 0) ? videoH : 720;
    cfg.videoFps = cap.get(cv::CAP_PROP_FPS);
    cfg.videoFrameCount = static_cast<int>(std::lround(cap.get(cv::CAP_PROP_FRAME_COUNT)));
    if (cfg.diag && !cfg.maxFramesSet) cfg.maxFrames = 0;
    cfg.templW = ref.cols;
    cfg.templH = ref.rows;
    cfg.dsAuto = (cfg.ds <= 0);
    cfg.ds = cfg.dsAuto ? computeAdaptiveDs(cfg.videoW, cfg.templW, cfg.templH) : cfg.ds;

    tt::Image templ = downsampleImage(matToGrayImage(ref), cfg.ds);
    cv::Mat colorTempl;
    if (ref.channels() == 3 && templ.width > 0 && templ.height > 0) {
        if (ref.cols == templ.width && ref.rows == templ.height) {
            colorTempl = ref.clone();
        } else {
            cv::resize(ref, colorTempl, cv::Size(templ.width, templ.height), 0.0, 0.0, cv::INTER_AREA);
        }
    }
    std::vector<SampleRow> samples;
    BenchStats stats = runBenchmark(cfg, cap, templ, colorTempl, samples);
    printSummary(cfg, stats, samples);
    return (stats.totalFrames > 0) ? 0 : 1;
}
