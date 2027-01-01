#pragma once

#include "Types.h"
#include "Detector.h"
#include "DcfCore.h"
#include "HeliosIntegral.h"
#include "TargetVerifier.h"

#include <array>
#include <cstdint>
#include <vector>

class NccDetector : public IDetector {
public:
    struct Config {
        double scoreThreshold = 0.45;
        double nmsIoU = 0.4;
        double minScale = 0.50;
        double maxScale = 1.50;
        double coarseScaleStep = 0.05;
        double fineScaleStep = 0.01;
        int minTemplateDim = 16;
        int maxPyramidLevels = 3;
        int topKCoarse = 10;
        int refineRadius = 3;
    };

    struct DiagCand {
        tt::BBox box{};
        float grayNcc = 0.0f;
        float gradNcc = 0.0f;
        float hogSim = 0.0f;
        float gyRatio = 0.0f;
        float chromaSim = -1.0f;
        float finalScore = 0.0f;
    };

    NccDetector() = default;
    explicit NccDetector(const Config& cfg) : cfg_(cfg) {}

    void setScoreThreshold(double threshold);

    void setTemplate(const tt::Image& templ) override;
    void setColorTemplate(const unsigned char* bgr, int width, int height, int stride = 0);
    void setColorFrame(const unsigned char* bgr, int width, int height, int stride = 0);
    void clearColorFrame();
    std::vector<tt::BBox> detect(const tt::Image& frame, const tt::Rect& searchRegion) override;
    bool updateTemplate(const tt::Image& frame, const tt::Rect& box, double alpha = 0.15, double beta = 0.05, bool saveSnapshot = false);
    void resetToInitTemplate();
    bool useLastGoodTemplate();
    void syncTrackState(const tt::Image& frame, const tt::Rect& box, int state);
    void resetDcf();
    int duplicateSkipCount() const { return dupSkipCount_; }
    void setDiagEnabled(bool enabled);
    const std::vector<DiagCand>& lastFullScanDiag() const;
    float initGyRatio() const;

private:
    struct HeliosStage2Cand {
        tt::Rect rect{};
        float cx = 0.0f;
        float cy = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        tt::detail::HeliosVerifier::EvalResult ev{};
        bool colorSpecCand = false;
        bool sideReentryCand = false;
        double finalScore = 0.0;
    };

    Config cfg_;
    tt::Image rawTempl_;
    tt::Image initTempl_;
    tt::Image lastGoodTempl_;
    int hogW_ = 32;
    int hogH_ = 64;
    std::vector<float> initHog_;
    std::vector<float> rawHog_;

    // Helios-V12 核心（已验证 7/7 DcfCore + 灰世界积分图 + Core 4 双轨全图与局部多视图验证）
    tt::DcfCore dcf_;
    tt::HeliosIntegral heliosInt_;
    tt::detail::HeliosVerifier heliosVerifier_;
    bool dcfActive_ = false;
    float apceMean_ = 0.0f;
    int frameIdx_ = 0;
    int partialOccStreak_ = 0;
    tt::Rect lastDcfBox_{};
    double lastDcfScore_ = 0.0;
    std::array<unsigned char, 64> prevSig_{};
    bool hasPrevSig_ = false;

    // 全图 Track-Before-Detect (TBD) 时序一致性状态（跨唯一帧确认遮挡目标、过滤单帧噪点）
    bool tbdValid_ = false;
    tt::Rect tbdRect_{};
    float tbdStartCx_ = 0.0f;
    float tbdStartCy_ = 0.0f;
    int tbdHits_ = 0;
    int tbdMisses_ = 0;
    std::array<unsigned char, 64> tbdFrameSig_{};
    bool hasTbdSig_ = false;

    // 短期丢帧分阶段尺度先验（仅在连续稳态跟踪 >=10 帧后激活，丢帧 >20 帧或复位即退回全尺度）
    float lastGoodScale_ = 1.0f;
    float lastLockH_ = 0.0f;
    tt::Rect templCropRect_{};
    int rawInputTemplW_ = 0;
    int rawInputTemplH_ = 0;
    int stableTrackFrames_ = 0;
    int lostFullFrames_ = 0;
    bool vehicleLikeTempl_ = false;
    bool hasScalePrior_ = false;

    // 高瘦行人上 40% 头肩子模板降频兜底状态（仅 !vehicleLikeTempl_ && H/W >= 1.8 时启用）
    tt::detail::HeliosVerifier hsVerifier_;
    tt::Image hsInitTempl_;
    bool hsEnabled_ = false;
    int hsLostTick_ = 0;
    bool hsTbdValid_ = false;
    tt::Rect hsTbdRect_{};
    int hsTbdHits_ = 0;
    bool hsPendingLock_ = false;
    bool hsLockedMode_ = false;

    // 当前帧非拥有 BGR 侧信道视图（1 通道灰度输入时为空指针，自动关闭色彩分支）
    const unsigned char* colorFramePtr_ = nullptr;
    int colorFrameW_ = 0;
    int colorFrameH_ = 0;
    int colorFrameStride_ = 0;

    int dupSkipCount_ = 0;
    bool diagEnabled_ = false;
    float initGyRatio_ = 0.0f;
    mutable std::vector<DiagCand> lastFullScanDiag_;

    // 全图搜索热路径可复用工作缓冲（避免逐帧堆分配/扩容）
    std::vector<tt::BBox> fusedPoolBuf_;
    std::vector<tt::BBox> structPoolBuf_;
    std::vector<HeliosStage2Cand> stage2Buf_;
    std::vector<HeliosStage2Cand> dedupBuf_;
    std::vector<HeliosStage2Cand> sortedDedupBuf_;
    std::vector<double> baseScoresBuf_;
    std::vector<float> t0AnchorsBuf_;
    std::vector<unsigned char> structEscapesBuf_;
    std::vector<double> marginsBuf_;
    std::vector<size_t> orderBuf_;
    std::vector<double> sortedMarginsBuf_;

    void recordFullScanDiag(const tt::Image& frame,
                            const std::vector<HeliosStage2Cand>& stage2,
                            const std::vector<tt::BBox>& finalOut) const;
    static std::array<unsigned char, 64> sampleFrameSig64(const tt::Image& frame, const tt::Rect& roi);
    bool isDuplicateFrame(const tt::Image& frame, const tt::Rect& roi);
    tt::detail::HeliosVerifier::EvalResult evalLocalHsOcclusion(
        const tt::Image& frame, const tt::DcfOutput& dcfOut,
        float useW, float useH, float& hsBestCx, float& hsBestCy);
    bool tryLocalColorAntiDrag(
        const tt::Image& frame, const tt::DcfOutput& prevDcf,
        float& bestCx, float& bestCy, float& useW, float& useH,
        tt::detail::HeliosVerifier::EvalResult& bestEv);
    std::vector<tt::BBox> detectWithDcf(const tt::Image& frame);
    std::vector<tt::BBox> detectFullFrameHelios(const tt::Image& frame, const tt::Rect& region, bool isFullFrame);
    bool runHeadShoulderFallback(const tt::Image& frame, const tt::Rect& region, bool isUniqueFrame, tt::BBox& outBox);
};
