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
    int updateOk = 0;
    int updateReject = 0;
    int switchLastGoodCount = 0;
    int resetInitCount = 0;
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

// C++20 概念：兼容检测器并行新增的快照更新与交替回滚接口
template <typename T>
concept HasSnapshotUpdate = requires(T& det, const tt::Image& img, const tt::Rect& box,
                                     double a, double b, bool snap) {
    det.updateTemplate(img, box, a, b, snap);
};

template <typename T>
concept HasUseLastGoodTemplate = requires(T& det) {
    det.useLastGoodTemplate();
};

template <typename T>
concept HasResetToInitTemplate = requires(T& det) {
    det.resetToInitTemplate();
};

template <typename Detector>
bool tryUpdateTemplate(Detector& det, const tt::Image& frame, const tt::Rect& box,
                       double alpha, double beta, bool saveSnapshot) {
    // 优先调用带高分快照保存的新签名，旧签名自动降级兼容
    if constexpr (HasSnapshotUpdate<Detector>) {
        return det.updateTemplate(frame, box, alpha, beta, saveSnapshot);
    } else {
        (void)saveSnapshot;
        return det.updateTemplate(frame, box, alpha, beta);
    }
}

template <typename Detector>
bool tryUseLastGoodTemplate(Detector& det) {
    if constexpr (HasUseLastGoodTemplate<Detector>) {
        return det.useLastGoodTemplate();
    } else {
        return false;
    }
}

template <typename Detector>
bool tryResetToInitTemplate(Detector& det) {
    if constexpr (HasResetToInitTemplate<Detector>) {
        det.resetToInitTemplate();
        return true;
    } else {
        return false;
    }
}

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
            else if (arg == "--ds") { if (auto* v = needVal(i, arg)) cfg.ds = std::max(0, std::stoi(v)); else return false; }
            else if (arg == "--max-frames") { if (auto* v = needVal(i, arg)) cfg.maxFrames = std::stoi(v); else return false; }
            else if (arg == "--alpha") { if (auto* v = needVal(i, arg)) cfg.alpha = std::stod(v); else return false; }
            else if (arg == "--beta") { if (auto* v = needVal(i, arg)) cfg.beta = std::stod(v); else return false; }
            else if (arg == "--ncc") { if (auto* v = needVal(i, arg)) cfg.ncc = std::stod(v); else return false; }
            else if (arg == "--low") { if (auto* v = needVal(i, arg)) cfg.low = std::stod(v); else return false; }
            else if (arg == "--high") { if (auto* v = needVal(i, arg)) cfg.high = std::stod(v); else return false; }
            else if (arg == "--template") { if (auto* v = needVal(i, arg)) cfg.templatePath = v; else return false; }
            else if (arg == "--video") { if (auto* v = needVal(i, arg)) cfg.videoPath = v; else return false; }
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

// 累计单帧全局状态、耗时、初始连续 accept 段与 LOST->COAST 幽灵跳变
void recordFrameState(uint8_t state, bool isFull, double ms, BenchStats& st,
                      int& prevState, bool& inInitAccept, int& curAcceptStreak, int& lostStreak) {
    if (isFull) { ++st.fullCount; st.fullTotalMs += ms; }
    else { ++st.localCount; st.localTotalMs += ms; }

    // 统计上一帧 LOST(0) 却直接跳回 COAST(2) 的异常跳变
    if (prevState == 0 && state == 2) ++st.lostToCoastCount;
    prevState = static_cast<int>(state);

    // 统计从第 0 帧起的初始连续 accept 长度
    if (inInitAccept) {
        if (state == 1) ++st.initAcceptFrames;
        else inInitAccept = false;
    }

    if (state == 1) {
        ++st.acceptFrames;
        ++curAcceptStreak;
        st.maxAcceptStreak = std::max(st.maxAcceptStreak, curAcceptStreak);
        lostStreak = 0;
    } else if (state == 2) {
        ++st.coastFrames;
        curAcceptStreak = 0;
        lostStreak = 0;
    } else {
        ++st.lostFrames;
        curAcceptStreak = 0;
        ++lostStreak;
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

// 在线模板维护：高分保存快照，连续 LOST 每 15 帧在最近快照与初始模板间交替切换
void maintainTemplate(const BenchConfig& cfg, NccDetector& detector, const tt::Image& small,
                      const tt::TrackResult& r, double topScore, int lostStreak, BenchStats& st) {
    if (cfg.noUpdate) return;
    if (r.state == 1 && topScore >= 0.55) {
        bool ok = tryUpdateTemplate(detector, small, r.rect, cfg.alpha, cfg.beta, topScore >= 0.70);
        ok ? ++st.updateOk : ++st.updateReject;
    }
    if (lostStreak > 0 && lostStreak % 15 == 0) {
        // 奇数次（15/45...）切回最近高分快照，若无快照则兜底回滚初始模板；偶数次（30/60...）回滚初始模板
        bool oddCycle = ((lostStreak / 15) % 2 == 1);
        if (oddCycle && tryUseLastGoodTemplate(detector)) {
            ++st.switchLastGoodCount;
        } else if (tryResetToInitTemplate(detector)) {
            ++st.resetInitCount;
        }
    }
}

// 逐帧运行检测与跟踪流水线，收集统计与抽样
BenchStats runBenchmark(const BenchConfig& cfg, cv::VideoCapture& cap, const tt::Image& templ,
                        std::vector<SampleRow>& samples) {
    NccDetector detector;
    detector.setTemplate(templ);
    detector.setScoreThreshold(cfg.ncc);
    LoggingDetector logged(&detector);

    StubTracker tracker;
    tracker.setTrackLow(cfg.low);
    tracker.setTrackHigh(cfg.high);

    Pipeline pipeline;
    pipeline.setDetector(&logged);
    pipeline.setTracker(&tracker);

    BenchStats st;
    int prevState = -1, curAcceptStreak = 0, lostStreak = 0;
    bool inInitAccept = true, inLateSeg = false;
    cv::Mat frame;

    while ((cfg.maxFrames <= 0 || st.totalFrames < cfg.maxFrames) && cap.read(frame)) {
        tt::Image small = downsampleImage(matToGrayImage(frame), cfg.ds);
        auto t0 = Clock::now();
        tt::TrackResult r = pipeline.process(small);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        bool isFull = (logged.lastRegion.w == small.width && logged.lastRegion.h == small.height);
        tt::Rect origBox{r.rect.x * cfg.ds, r.rect.y * cfg.ds, r.rect.w * cfg.ds, r.rect.h * cfg.ds};
        recordFrameState(r.state, isFull, ms, st, prevState, inInitAccept, curAcceptStreak, lostStreak);
        recordLateFrame(st.totalFrames, r.state, logged.lastTopScore, origBox, st, inLateSeg);
        maintainTemplate(cfg, detector, small, r, logged.lastTopScore, lostStreak, st);

        // 每 20 帧记录一次原视频尺度坐标与最高分
        if (st.totalFrames % 20 == 0) {
            samples.push_back(SampleRow{st.totalFrames, static_cast<int>(r.state), isFull, logged.lastTopScore, origBox, ms});
        }
        ++st.totalFrames;
    }
    return st;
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
    std::cout << "Ghost LOST->COAST count    | " << st.lostToCoastCount << "\n";
    std::cout << "Template update ok/reject  | " << st.updateOk << " / " << st.updateReject << "\n";
    std::cout << "Switch lastGood / init     | " << st.switchLastGoodCount << " / " << st.resetInitCount << "\n";
    std::cout << "Local search avg time      | " << avg(st.localTotalMs, st.localCount) << " ms (n=" << st.localCount << ")\n";
    std::cout << "Full search avg time       | " << avg(st.fullTotalMs, st.fullCount) << " ms (n=" << st.fullCount << ")\n\n";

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

    // 获取视频分辨率并计算生效降采样倍率（ds=0 时自动自适应）
    int videoW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int videoH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    cfg.videoW = (videoW > 0) ? videoW : 1280;
    cfg.videoH = (videoH > 0) ? videoH : 720;
    cfg.templW = ref.cols;
    cfg.templH = ref.rows;
    cfg.dsAuto = (cfg.ds <= 0);
    cfg.ds = cfg.dsAuto ? computeAdaptiveDs(cfg.videoW, cfg.templW, cfg.templH) : cfg.ds;

    tt::Image templ = downsampleImage(matToGrayImage(ref), cfg.ds);
    std::vector<SampleRow> samples;
    BenchStats stats = runBenchmark(cfg, cap, templ, samples);
    printSummary(cfg, stats, samples);
    return (stats.totalFrames > 0) ? 0 : 1;
}
