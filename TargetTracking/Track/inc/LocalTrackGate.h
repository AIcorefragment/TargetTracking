#pragma once
// [Lead fix] 归位至 Track 模块：局部跟踪多模态准入与在线学习门控策略

#include "TargetVerifier.h"

#include <algorithm>

namespace tt {
namespace detail {

// ==================== Helios-V12 局部跟踪门控与在线学习准入策略 ====================

struct LocalGateCfg {
    float hsInitPeakMin = 0.22f;
    float hsInitStructMin = 0.52f;
    float hsInitColorMin = 0.32f;
    float hsInitStructEscape = 0.64f;

    float hsMidPeakMin = 0.26f;
    float hsMidStructMin = 0.56f;
    float hsMidGradMin = 0.45f;
    float hsMidPhi2dMin = 0.35f;
    float hsMidColorMin = 0.42f;

    float sideChromaConfMin = 0.35f;
    float sidePeakMin = 0.45f;
    float sideApceMin = 22.0f;
    float sideStructMin = 0.45f;
    float sidePartColMin = 0.84f;
    float sideContrastMin = 0.10f;
    float sideCScoreMin = 0.70f;
    float sideZ0Min = 0.44f;
    float sidePhi2dMin = 0.18f;
    float sideEdgePhi2dMin = 0.10f;
    float sideEdgePartColMin = 0.88f;
    float sideEdgeContrastMin = 0.12f;
};

inline constexpr LocalGateCfg kLocalGateCfg{};

// 贴边裁切会人为压低二维去均值残差 phi2d，仅在中心在画面内且 3 段色度/反差更严时放宽 phi2d 阈值
inline bool isSideSnapPhi2dOk(bool nearEdge, float phi2d, float partColScore, float partColContrast) {
    return nearEdge
        ? (phi2d >= kLocalGateCfg.sideEdgePhi2dMin &&
           partColScore >= kLocalGateCfg.sideEdgePartColMin &&
           partColContrast >= kLocalGateCfg.sideEdgeContrastMin)
        : (phi2d >= kLocalGateCfg.sidePhi2dMin);
}

struct LocalGateInput {
    HeliosVerifier::EvalResult ev{};
    float dcfPeakVal = 0.0f;
    float dcfApce = 0.0f;
    float apceMean = 0.0f;
    bool dcfUpdated = false;
    bool scaleSane = true;
    bool nearEdge = false;
    int partialOccStreak = 0;
    int stableTrackFrames = 0;
    float templateChromaConf = 0.0f;
    bool partColActive = false;
    bool partColArmed = false;
    float partColScore = 0.5f;
    float partColContrast = 0.0f;
    float deepPartScore = 0.0f;
    bool vehicleLikeTempl = false;
    float horizontalPartScore = 0.0f;
    bool hsLockedMode = false;
    bool hsEnabled = false;
    float hsPartStruct = 0.0f;
    float hsPartGrad = 0.0f;
    float hsPartPhi2d = 0.0f;
    float hsPartColor = 0.0f;
    bool hasSideSnap = false;
    bool centerInFrame = true;
    float sideSnapStruct = 0.0f;
};

struct LocalGateDecision {
    bool accepted = false;
    bool normalPass = false;
    bool strongAppearance = false;
    bool partialOccHold = false;
    bool colorTurnHold = false;
    bool colorSpecHold = false;
    bool partColOccHold = false;
    bool deepPartOccHold = false;
    bool hsOccHold = false;
    bool sideSnapHold = false;
    bool partColGhostBrake = false;
    bool pureStructEscape = false;
    bool apceHealthy = false;
    bool occOnlyHold = false;
    bool canLearn = false;
    float t0Struct = 0.0f;
    float effTotal = 0.0f;
};

inline LocalGateDecision evaluateLocalTrackGate(const LocalGateInput& in) {
    LocalGateDecision out{};
    const auto& ev = in.ev;
    const bool useColor = ev.useColor;

    // 严格零幽灵 APCE + 外观双门控（禁止用 dcfUpdated 绕过 APCE 遮挡判定）
    out.apceHealthy = (in.apceMean <= 1e-3f) ||
                      (in.dcfApce >= 0.42f * in.apceMean) ||
                      (in.dcfApce >= 18.0f);
    out.t0Struct = std::max(ev.s0, 0.97f * ev.sFlip);
    out.pureStructEscape = useColor && (
        ((ev.structS >= 0.64f) && (ev.patchZncc >= 0.34f) && (ev.phi2d >= 0.25f)) ||
        ((ev.structS >= 0.56f) && (ev.patchGrad >= 0.44f) && (ev.patchHog >= 0.50f) &&
         (ev.phi2d >= 0.24f) && (ev.partScore >= 0.56f)));
    const bool colorOk = (!useColor) || (ev.cScore >= 0.42f && ev.z0 >= 0.34f) || out.pureStructEscape;

    // 非否决色彩互补：局部跟踪中当多线索结构强吻合时，不让衣物色差一票否决
    out.effTotal = out.pureStructEscape
        ? std::max(ev.total, std::min(ev.structS, 0.88f * ev.structS + 0.12f * ev.cScore))
        : ev.total;

    const float trackThr = useColor ? 0.46f : 0.38f;
    const float structFloor = useColor ? 0.38f : 0.36f;

    out.strongAppearance =
        (out.effTotal >= (useColor ? 0.62f : 0.52f)) &&
        (ev.structS >= 0.44f) &&
        (out.t0Struct >= 0.36f) && colorOk && (in.dcfPeakVal >= 0.16f);

    // 不可变锚点 T0 防漂移底线：杜绝动态原型库自嗨漂移到墙角/空地（捕空气）
    const float t0Floor = in.nearEdge ? 0.14f : 0.07f;
    out.normalPass =
        out.apceHealthy && (in.dcfPeakVal >= 0.20f) &&
        (out.effTotal >= trackThr) && (ev.structS >= structFloor) &&
        (out.t0Struct >= t0Floor) && colorOk;

    // 半遮挡保活：要求局部部件高置信(>=0.56)且整体二维相关性仍在线，上限 6 帧且不参与在线学习；
    // 仅车辆通道额外纳入横向左/右半区部件分，以应对错车横向遮挡（行人通道保持纯纵向三段不变）
    const float effPartScore = in.vehicleLikeTempl
        ? std::max(ev.partScore, in.horizontalPartScore)
        : ev.partScore;
    out.partialOccHold =
        (in.partialOccStreak < 6) && out.apceHealthy &&
        (effPartScore >= 0.56f) && (ev.structS >= 0.34f) && (out.t0Struct >= t0Floor) &&
        (ev.phi2d >= 0.16f) && (in.dcfPeakVal >= 0.20f) && (!useColor || ev.cScore >= 0.38f);

    // 无遮挡中度转身保活：高饱和目标 DCF 峰锐利且不可变 T0 色彩吻合时允许姿态形变过渡
    out.colorTurnHold =
        useColor && (in.templateChromaConf >= 0.35f) &&
        out.apceHealthy && (in.dcfPeakVal >= 0.24f) &&
        (ev.cScore >= 0.52f) && (ev.z0 >= 0.48f) &&
        (ev.structS >= 0.24f) && (ev.phi2d >= 0.14f);

    // 稳态在线分层颜色特化大侧身接管（不依赖 P1..P3 侧身原型写入）：
    // 要求稳态武装(partColArmed)、非边缘、DCF 峰清晰、3 段颜色高吻合且实时外环反差达标；兜底期严禁学习防漂移/虚胖
    out.colorSpecHold =
        useColor && in.partColArmed && (in.templateChromaConf >= 0.35f) && !in.nearEdge &&
        out.apceHealthy && (in.dcfPeakVal >= 0.30f) &&
        (in.partColScore >= 0.78f) && (in.partColContrast >= 0.055f) &&
        (ev.z0 >= 0.42f) && (ev.phi2d >= 0.12f);

    // 在线分块颜色特训防漂移闸门
    out.partColGhostBrake = in.partColActive && (in.partColScore < 0.28f) && (ev.structS < 0.50f);

    // 画面内短暂遮挡保活辅助（严禁在离场边界误保活）
    const bool partColChromatic = (in.templateChromaConf >= 0.25f);
    out.partColOccHold =
        in.partColActive && partColChromatic && !in.nearEdge && (in.partialOccStreak < 6) &&
        out.apceHealthy && (in.partColScore >= 0.68f) && (ev.partScore >= 0.52f) &&
        (ev.structS >= 0.34f) && (ev.phi2d >= 0.16f) && (in.dcfPeakVal >= 0.20f);

    // 深度局部遮挡保活：仅在稳定跟踪(>=10帧)、非边缘、连续遮挡<8帧、不可变头肩/半区高吻合时启用，严禁参与在线学习
    out.deepPartOccHold =
        (in.stableTrackFrames >= 10) && !in.nearEdge && (in.partialOccStreak < 8) &&
        out.apceHealthy && (in.dcfPeakVal >= 0.22f) &&
        (in.deepPartScore >= 0.62f) && (out.t0Struct >= 0.14f) &&
        (ev.phi2d >= 0.14f) && (!useColor || ev.cScore >= 0.42f);

    // 头肩局部遮挡保活（仅非车辆高瘦行人，直接校验不可变 T0 顶部 40% 可见头肩锚点，严禁学习/写入原型）：
    // 1) 头肩冷启动过渡态 (hsLockedMode) 维持原过渡门限；
    // 2) 常规中途下半身遮挡 (!hsLockedMode && hsEnabled) 采用收紧后的多线索头肩门限，防空背景漂移
    const bool hsInitHold =
        in.hsLockedMode && (in.dcfPeakVal >= kLocalGateCfg.hsInitPeakMin) &&
        (in.hsPartStruct >= kLocalGateCfg.hsInitStructMin) &&
        (!useColor || in.hsPartColor >= kLocalGateCfg.hsInitColorMin ||
         in.hsPartStruct >= kLocalGateCfg.hsInitStructEscape);
    const bool hsMidHold =
        !in.hsLockedMode && in.hsEnabled && (in.dcfPeakVal >= kLocalGateCfg.hsMidPeakMin) &&
        (in.hsPartStruct >= kLocalGateCfg.hsMidStructMin) &&
        (in.hsPartGrad >= kLocalGateCfg.hsMidGradMin) &&
        (in.hsPartPhi2d >= kLocalGateCfg.hsMidPhi2dMin) &&
        (!useColor || in.hsPartColor >= kLocalGateCfg.hsMidColorMin);
    out.hsOccHold =
        !in.vehicleLikeTempl && !in.nearEdge && out.apceHealthy && (hsInitHold || hsMidHold);

    // 只读侧身快照局部保活（仅非车辆高饱和行人、中心在画面内、强 DCF 峰/APCE + 3 段高色度反差 + 干净侧身结构，严禁学习/写入原型与覆写 sideSnap_）
    const bool sidePhi2dOk = isSideSnapPhi2dOk(in.nearEdge, ev.phi2d, in.partColScore, in.partColContrast);
    out.sideSnapHold =
        !in.vehicleLikeTempl && useColor && in.hasSideSnap && in.partColArmed &&
        (in.templateChromaConf >= kLocalGateCfg.sideChromaConfMin) && in.centerInFrame &&
        out.apceHealthy && (in.dcfPeakVal >= kLocalGateCfg.sidePeakMin) &&
        (in.dcfApce >= kLocalGateCfg.sideApceMin) &&
        (in.sideSnapStruct >= kLocalGateCfg.sideStructMin) &&
        (in.partColScore >= kLocalGateCfg.sidePartColMin) &&
        (in.partColContrast >= kLocalGateCfg.sideContrastMin) &&
        (ev.cScore >= kLocalGateCfg.sideCScoreMin) &&
        (ev.z0 >= kLocalGateCfg.sideZ0Min) && sidePhi2dOk;

    out.accepted = !out.partColGhostBrake &&
        (out.normalPass || out.strongAppearance || out.partialOccHold ||
         out.colorTurnHold || out.colorSpecHold || out.partColOccHold ||
         out.deepPartOccHold || out.hsOccHold || out.sideSnapHold);

    out.occOnlyHold = (out.partialOccHold || out.partColOccHold || out.deepPartOccHold ||
                       out.colorSpecHold || out.hsOccHold || out.sideSnapHold) &&
                      !(out.normalPass || out.strongAppearance || out.colorTurnHold);

    out.canLearn =
        out.accepted && !out.occOnlyHold && out.apceHealthy && in.dcfUpdated && in.scaleSane &&
        (in.dcfPeakVal >= 0.22f) &&
        (out.effTotal >= (useColor ? 0.50f : 0.42f)) &&
        (ev.structS >= 0.34f) &&
        (out.t0Struct >= 0.28f) &&
        (!useColor || ev.z0 >= 0.46f || (out.pureStructEscape && out.t0Struct >= 0.48f));

    return out;
}

} // namespace detail
} // namespace tt
