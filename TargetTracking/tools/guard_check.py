#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TargetTracking 确定性防错守门、诊断体检、防污染提交与远端同步预演脚本（纯标准库）。"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

VCVARS_PATH = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat")
OPENCV_INC = Path(r"D:\software\opencv\build\include")
OPENCV_LIB = Path(r"D:\software\opencv\build\x64\vc16\lib\opencv_world510.lib")
OPENCV_BIN = Path(r"D:\software\opencv\build\x64\vc16\bin")

FORBIDDEN_DEPS = ("opencv2/", "QWidget", "QImage", "QApplication", "fftw")
SCAN_DIRS = ("Core", "Image", "Detect", "Track", "App")
LEAD_EXEMPT_PREFIXES = ("TargetTracking/Detect/", "TargetTracking/tests/", "TargetTracking/tools/")
LOCKED_CONTRACT_FILES = {"TargetTracking/Core/inc/Types.h", "TargetTracking/Detect/inc/Detector.h"}
VCXPROJ_FORBIDDEN = ("additionalincludedirectories", "additionallibrarydirectories", "qtinstall", "opencv")
PHASE2_BASELINE_VIDEOS = ("test", "test1")
FORBIDDEN_COMMIT_EXTS = {".mp4", ".png", ".jpg", ".jpeg", ".exe", ".obj", ".pyc"}
CMD_TIMEOUT_SEC = 120
GIT_FETCH_TIMEOUT_SEC = 30
REQUIRED_PROBES = (
    "P1_FFT_ROUNDTRIP",
    "P2_SHIFT_SIGN",
    "P3_ZERO_BIAS",
    "P4_BORDER_CLAMP",
    "P5_APCE_OCCLUSION",
    "P6_DSST_SCALE",
    "P7_FAST_MOTION_STOP",
)
BENCH_SOURCES = [
    "TargetTracking/tests/bench_video.cpp",
    "TargetTracking/App/src/Pipeline.cpp",
    "TargetTracking/Track/src/StubTracker.cpp",
    "TargetTracking/Detect/src/Fft2d.cpp",
    "TargetTracking/Detect/src/DcfCore.cpp",
    "TargetTracking/Detect/src/ImageOps.cpp",
    "TargetTracking/Detect/src/IntegralImage.cpp",
    "TargetTracking/Detect/src/NccDetector.cpp",
    "TargetTracking/Detect/src/Nms.cpp",
    "TargetTracking/Image/src/Image.cpp",
]
BENCH_INCS = [
    "TargetTracking", r"TargetTracking\Core\inc", r"TargetTracking\Image\inc",
    r"TargetTracking\Detect\inc", r"TargetTracking\Track\inc", r"TargetTracking\App\inc",
]


def find_repo_root() -> Path:
    """定位仓库根目录（包含 TargetTracking 子目录）。"""
    here = Path(__file__).resolve()
    for p in (here.parent.parent.parent, Path.cwd()):
        if (p / "TargetTracking").is_dir():
            return p
    return Path.cwd()


def _decode_stream(data: bytes | str | None) -> str:
    """将超时异常或子进程流安全解码为文本。"""
    if data is None:
        return ""
    return data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data


def run_cmd_checked(cmd: str | list[str], cwd: Path, step: str, shell: bool = False,
                    env: dict[str, str] | None = None,
                    timeout: int = CMD_TIMEOUT_SEC) -> tuple[bool, int, str, list[str]]:
    """统一带超时保护的外部命令执行器（超时输出 [FAIL] [E_TIMEOUT] 与末尾 15 行）。"""
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), shell=shell, env=env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return True, proc.returncode, proc.stdout + "\n" + proc.stderr, []
    except subprocess.TimeoutExpired as exc:
        merged = (_decode_stream(exc.stdout) + "\n" + _decode_stream(exc.stderr)).splitlines()
        tail = [ln.rstrip() for ln in merged if ln.strip()][-15:]
        return False, -1, "", [f"[FAIL] [E_TIMEOUT] {step} (>{timeout}s)", *tail]


def run_git(repo: Path, args: list[str]) -> str:
    """执行 git 子命令并返回标准输出。"""
    proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    return proc.stdout if proc.returncode == 0 else ""


def get_changed_files(repo: Path) -> set[str]:
    """收集工作区与暂存区所有改动路径（统一正斜杠）。"""
    out = run_git(repo, ["diff", "--name-only"]) + "\n" + run_git(repo, ["diff", "--cached", "--name-only"])
    return {ln.strip().replace("\\", "/") for ln in out.splitlines() if ln.strip()}


def parse_git_status_entries(repo: Path) -> list[tuple[str, str]]:
    """解析 git status --porcelain -uall -z，返回 (XY状态码, 正斜杠路径) 列表。"""
    proc = subprocess.run(["git", "status", "--porcelain", "-uall", "-z"], cwd=str(repo), capture_output=True)
    if proc.returncode != 0:
        return []
    items: list[tuple[str, str]] = []
    entries = proc.stdout.split(b"\x00")
    i = 0
    while i < len(entries):
        raw = entries[i]
        i += 1
        if len(raw) < 4:
            continue
        status = raw[:2].decode("ascii", errors="ignore")
        path_str = raw[3:].decode("utf-8", errors="replace").replace("\\", "/")
        if status.startswith(("R", "C")):
            i += 1
        items.append((status, path_str))
    return items


def get_touched_code_files(repo: Path) -> list[str]:
    """收集所有新建与改动的代码文件（排除删除项）。"""
    res = [p for st, p in parse_git_status_entries(repo)
           if "D" not in st and Path(p).suffix.lower() in {".h", ".cpp", ".py", ".md"}]
    return sorted(set(res))


def check_locked_files(repo: Path, phase1: bool) -> list[str]:
    """检查锁定契约文件及 Phase 1 下的 vcxproj 是否被误改。"""
    locked = set(LOCKED_CONTRACT_FILES)
    if phase1:
        locked.add("TargetTracking/TargetTracking.vcxproj")
    return [f"[E_LOCKED_FILE] modified locked file: {f}" for f in sorted(get_changed_files(repo) & locked)]


def check_vcxproj_paths(repo: Path) -> list[str]:
    """检查 vcxproj 仅增删 ClInclude/ClCompile，禁止触碰路径/Qt/OpenCV 配置。"""
    rel = "TargetTracking/TargetTracking.vcxproj"
    if rel not in get_changed_files(repo):
        return []
    diff = run_git(repo, ["diff", "-U0", "--", rel]) + "\n" + run_git(repo, ["diff", "--cached", "-U0", "--", rel])
    tag_re = re.compile(r"^\s*<(ClInclude|ClCompile)\s+Include=")
    errors: list[str] = []
    for line in diff.splitlines():
        if not line.startswith(("+", "-")) or line.startswith(("+++", "---")):
            continue
        body = line[1:].strip()
        if body and (any(k in body.lower() for k in VCXPROJ_FORBIDDEN) or not tag_re.match(body)):
            errors.append(f"[E_VCXPROJ_PATH] illegal vcxproj diff: {body[:80]}")
    return errors


def check_dep_leak(repo: Path) -> list[str]:
    """扫描核心模块是否存在禁止第三方依赖头文件。"""
    inc_re = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')
    errors: list[str] = []
    for mod in SCAN_DIRS:
        mod_dir = repo / "TargetTracking" / mod
        if not mod_dir.is_dir():
            continue
        for fp in sorted(mod_dir.rglob("*")):
            if fp.suffix.lower() not in {".h", ".cpp"} or not fp.is_file():
                continue
            for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                m = inc_re.match(line)
                if m and any(k.lower() in m.group(1).lower() for k in FORBIDDEN_DEPS):
                    errors.append(f"[E_DEP_LEAK] {fp.relative_to(repo).as_posix()}:{idx} includes {m.group(1)}")
    return errors


def check_utf8_bom(repo: Path) -> list[str]:
    """检查所有新建或改动的代码文件是否含 UTF-8 BOM 或非法 UTF-8。"""
    errors: list[str] = []
    for rel in get_touched_code_files(repo):
        fp = repo / rel
        if not fp.is_file():
            continue
        raw = fp.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            errors.append(f"[E_UTF8_BOM] UTF-8 BOM found: {rel}")
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"[E_UTF8_BOM] invalid UTF-8 in {rel}: {exc.reason}")
    return errors


def _diff_missing_lead_tag(diff_text: str) -> bool:
    """判断文件 diff 中存在新增非空行时是否包含 // [Lead fix] 标记。"""
    added = [ln[1:] for ln in diff_text.splitlines()
             if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()]
    return bool(added) and not any("// [Lead fix]" in s for s in added)


def check_lead_tag(repo: Path) -> list[str]:
    """检查 Detect/tests/tools 之外改动的 .h/.cpp 新增行是否含 // [Lead fix]。"""
    errors: list[str] = []
    changed = get_changed_files(repo)
    for rel in get_touched_code_files(repo):
        if Path(rel).suffix.lower() not in {".h", ".cpp"} or any(rel.startswith(p) for p in LEAD_EXEMPT_PREFIXES):
            continue
        if rel in changed:
            combined = run_git(repo, ["diff", "-U0", "--", rel]) + "\n" + run_git(repo, ["diff", "--cached", "-U0", "--", rel])
            if _diff_missing_lead_tag(combined):
                errors.append(f"[E_LEAD_TAG] missing '// [Lead fix]' in {rel}")
        else:
            fp = repo / rel
            if fp.is_file() and "// [Lead fix]" not in fp.read_text(encoding="utf-8", errors="replace"):
                errors.append(f"[E_LEAD_TAG] untracked outside file missing '// [Lead fix]': {rel}")
    return errors


def run_static_checks(repo: Path, phase1: bool) -> list[str]:
    """聚合全部 5 项静态防错守门。"""
    return (
        check_locked_files(repo, phase1)
        + check_vcxproj_paths(repo)
        + check_dep_leak(repo)
        + check_utf8_bom(repo)
        + check_lead_tag(repo)
    )


def run_msvc_build(repo: Path, out_dir: Path, exe_name: str, sources: list[str],
                   inc_dirs: list[str], with_opencv: bool) -> tuple[bool, list[str], Path]:
    """通用 MSVC /W3 /O2 /arch:AVX2 /std:c++20 零告警构建辅助函数。"""
    exe_path = out_dir / exe_name
    missing = [s for s in sources if not (repo / s).is_file()]
    if missing:
        return False, [f"[E_BUILD] missing source: {m}" for m in missing[:4]], exe_path
    if not VCVARS_PATH.is_file():
        return False, [f"[E_BUILD] vcvars64 not found: {VCVARS_PATH}"], exe_path
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_dir = out_dir.relative_to(repo).as_posix().replace("/", "\\")
    inc_flags = " ".join(f"/I {d}" for d in inc_dirs)
    ext_flag = f'/external:I "{OPENCV_INC}" /external:W0 ' if with_opencv else ""
    link_flag = f' /link "{OPENCV_LIB}"' if with_opencv else ""
    src_args = " ".join(s.replace("/", "\\") for s in sources)
    cmd = (
        f'call "{VCVARS_PATH}" >nul && cl /nologo /W3 /O2 /arch:AVX2 /std:c++20 /utf-8 /EHsc '
        f'{ext_flag}{inc_flags} /Fo{rel_dir}\\ /Fe{rel_dir}\\{exe_name} {src_args}{link_flag}'
    )
    ok_run, rc, out, t_msgs = run_cmd_checked(cmd, repo, f"cl:{exe_name}", shell=True)
    if not ok_run:
        return False, t_msgs, exe_path
    lines = out.splitlines()
    if rc != 0:
        errs = [ln.strip() for ln in lines if "error " in ln.lower() or "fatal error" in ln.lower()]
        return False, [f"[E_BUILD] {e}" for e in (errs[:5] or [f"{exe_name} exit {rc}"])], exe_path
    warns = [ln.strip() for ln in lines if re.search(r":\s*warning\s+(C|LNK)\d+", ln)]
    if warns:
        return False, [f"[E_BUILD_WARN] {w}" for w in warns[:5]], exe_path
    return True, [], exe_path


def build_phase1(repo: Path) -> tuple[bool, list[str], Path]:
    """编译链接 Phase 1 test_dcf.exe。"""
    sources = [
        "TargetTracking/tests/test_dcf.cpp",
        "TargetTracking/Detect/src/Fft2d.cpp",
        "TargetTracking/Detect/src/DcfCore.cpp",
        "TargetTracking/Detect/src/ImageOps.cpp",
        "TargetTracking/Image/src/Image.cpp",
    ]
    incs = ["TargetTracking", r"TargetTracking\Core\inc", r"TargetTracking\Image\inc", r"TargetTracking\Detect\inc"]
    return run_msvc_build(repo, repo / "out" / "build" / "test_dcf", "test_dcf.exe", sources, incs, True)


def run_phase1_probes(repo: Path, exe_path: Path) -> tuple[bool, list[str]]:
    """运行 test_dcf.exe 并解析 P1~P6 与 D5 摘要。"""
    env = os.environ.copy()
    env["PATH"] = f"{OPENCV_BIN};{env.get('PATH', '')}"
    ok_run, rc, out, t_msgs = run_cmd_checked([str(exe_path)], repo, "test_dcf.exe", env=env)
    if not ok_run:
        return False, t_msgs

    pat = re.compile(r"^\[(PASS|FAIL|WARN)\]\s+\[(P[1-7]_[A-Z0-9_]+|D5_[A-Z0-9_]+)\]\s*(.*)$")
    parsed: dict[str, tuple[str, str]] = {}
    for line in out.splitlines():
        m = pat.match(line.strip())
        if m:
            parsed[m.group(2)] = (m.group(1), m.group(3))

    lines, failed = [], []
    for pid in (*REQUIRED_PROBES, "D5_REAL_VIDEO_720P"):
        if pid in parsed:
            st, detail = parsed[pid]
            lines.append(f"[{st}] [{pid}] {detail}")
            if pid in REQUIRED_PROBES and st != "PASS":
                failed.append(pid)
        else:
            lines.append(f"[FAIL] [{pid}] missing_probe_output")
            if pid in REQUIRED_PROBES:
                failed.append(pid)
    if rc != 0 and not failed:
        failed.append(f"exit={rc}")
    ok = len(failed) == 0
    total = len(REQUIRED_PROBES)
    lines.append(f"[GUARD] RESULT={'PASS (' + str(total) + '/' + str(total) + ' probes)' if ok else 'FAIL (' + ', '.join(failed) + ')'}")
    return ok, lines


def run_msbuild_release(repo: Path) -> tuple[bool, list[str]]:
    """执行 MSBuild Release|x64 Rebuild，校验 0 错误 0 警告。"""
    if not VCVARS_PATH.is_file():
        return False, [f"[E_MSBUILD] vcvars64 not found: {VCVARS_PATH}"]
    cmd = (
        f'call "{VCVARS_PATH}" >nul && '
        f'msbuild TargetTracking\\TargetTracking.vcxproj /p:Configuration=Release /p:Platform=x64 '
        f'/t:Rebuild /nologo /v:minimal'
    )
    ok_run, rc, out, t_msgs = run_cmd_checked(cmd, repo, "msbuild:Release|x64", shell=True)
    if not ok_run:
        return False, t_msgs
    lines = out.splitlines()
    if rc != 0:
        errs = [ln.strip() for ln in lines if ": error " in ln.lower() or ": fatal error" in ln.lower()]
        return False, [f"[E_MSBUILD] {e}" for e in (errs[:5] or [f"msbuild exit {rc}"])]
    warns = [ln.strip() for ln in lines if re.search(r":\s*warning\s+[A-Z]+\d+", ln)]
    if warns:
        return False, [f"[E_MSBUILD_WARN] {w}" for w in warns[:5]]
    return True, ["[PASS] [MSBUILD] Release|x64 Rebuild 0 errors 0 warnings"]


def run_test_detect_gate(repo: Path) -> tuple[bool, list[str]]:
    """编译运行 test_detect.exe，校验 12/12 PASS 及 T5a<=6ms、T5b<=50ms。"""
    sources = [
        "TargetTracking/tests/test_detect.cpp",
        "TargetTracking/Detect/src/Fft2d.cpp",
        "TargetTracking/Detect/src/DcfCore.cpp",
        "TargetTracking/Detect/src/ImageOps.cpp",
        "TargetTracking/Detect/src/IntegralImage.cpp",
        "TargetTracking/Detect/src/NccDetector.cpp",
        "TargetTracking/Detect/src/Nms.cpp",
        "TargetTracking/Image/src/Image.cpp",
    ]
    incs = ["TargetTracking", r"TargetTracking\Core\inc", r"TargetTracking\Image\inc", r"TargetTracking\Detect\inc"]
    ok, msgs, exe = run_msvc_build(repo, repo / "out" / "build" / "test_detect", "test_detect.exe", sources, incs, False)
    if not ok:
        return False, msgs
    ok_run, rc, out, t_msgs = run_cmd_checked([str(exe)], repo, "test_detect.exe")
    if not ok_run:
        return False, t_msgs
    m_sum = re.search(r"Summary:\s*(\d+)\s*PASS,\s*(\d+)\s*FAIL", out)
    m_t5a = re.search(r"T5a\s*\(Perf Local\).*?time=([\d.]+)\s*ms", out)
    m_t5b = re.search(r"T5b\s*\(Perf Full\).*?time=([\d.]+)\s*ms", out)
    passed = int(m_sum.group(1)) if m_sum else 0
    failed = int(m_sum.group(2)) if m_sum else 1
    t5a = float(m_t5a.group(1)) if m_t5a else 999.0
    t5b = float(m_t5b.group(1)) if m_t5b else 999.0
    if rc != 0 or passed != 12 or failed != 0 or t5a > 6.0 or t5b > 50.0:
        return False, [f"[E_TEST_DETECT] pass={passed}/12 fail={failed} T5a={t5a:.2f}ms T5b={t5b:.2f}ms"]
    return True, [f"[PASS] [TEST_DETECT] 12/12 PASS T5a={t5a:.2f}ms T5b={t5b:.2f}ms"]


def _format_trajectory_summary(stem: str, out: str) -> list[str]:
    """解析全片 state==1 段落与 5 项异常计数，生成紧凑自动摘要。"""
    seg_re = re.compile(r"SEG\s+\[(\d+)\.\.(\d+)\]\s+len=(\d+)\s+rep=\(([^)]+)\)\s+max=([\d.]+)")
    segs = [f"[{m.group(1)}..{m.group(2)}](len={m.group(3)}, rep=({m.group(4)}), max={m.group(5)})"
            for m in seg_re.finditer(out)]
    seg_text = ", ".join(segs) if segs else "(none)"
    m_anom = re.search(
        r"Anomalies:\s*track_jump=(\d+)\s+short_lost_jump=(\d+)\s+coast_shrink=(\d+)\s+late_y210=(\d+)\s+dup_skips=(\d+)",
        out,
    )
    anom_text = (f"track_jump={m_anom.group(1)} short_lost_jump={m_anom.group(2)} "
                 f"coast_shrink={m_anom.group(3)} late_y210={m_anom.group(4)} dup_skips={m_anom.group(5)}") if m_anom else "missing"
    return [f"[TRAJ:{stem}] segs: {seg_text}", f"[TRAJ:{stem}] anomalies: {anom_text}"]


def _parse_bench_output(stem: str, out: str, check_gates: bool = True) -> tuple[bool, list[str]]:
    """解析 bench_video.exe 输出并校验 P7~P10 与轨迹异常摘要。"""
    m_tot = re.search(r"Total frames\s*\|\s*(\d+)", out)
    m_acc = re.search(r"Accept frames\s*\|\s*\d+\s*\(([\d.]+)%\)", out)
    m_flp = re.search(r"State flips\s*\|\s*\d+\s*\(state_flips_per_100=([\d.]+)\)", out)
    m_cst = re.search(r"Coast min box\s*\|\s*(N/A|work_min_dim=(\d+))", out)
    m_gho = re.search(r"Ghost LOST->COAST count\s*\|\s*(\d+)", out)
    m_loc = re.search(r"Local search avg time\s*\|\s*([\d.]+)\s*ms\s*\(n=(\d+)\)", out)
    m_ful = re.search(r"Full search avg time\s*\|\s*([\d.]+)\s*ms\s*\(n=(\d+)\)", out)
    if not all((m_tot, m_acc, m_flp, m_cst, m_gho, m_loc, m_ful)):
        return False, [f"[E_BENCH_PARSE] incomplete output for {stem}"]

    flips = float(m_flp.group(1))
    coast_na = (m_cst.group(1) == "N/A")
    coast_min = 999 if coast_na else int(m_cst.group(2))
    ghost = int(m_gho.group(1))
    loc_ms, loc_n = float(m_loc.group(1)), int(m_loc.group(2))
    ful_ms, ful_n = float(m_ful.group(1)), int(m_ful.group(2))

    fails: list[str] = []
    if check_gates:
        if flips > 15.0:
            fails.append(f"[FAIL] [P7_NO_PINGPONG] video={stem} flips={flips:.2f}/100f (>15.0)")
        if not coast_na and coast_min < 16:
            fails.append(f"[FAIL] [P8_NO_COAST_SHRINK] video={stem} work_min_dim={coast_min}px (<16)")
        if ghost != 0:
            fails.append(f"[FAIL] [P9_ZERO_GHOST] video={stem} ghost={ghost} (!=0)")
        if (loc_n > 0 and loc_ms > 6.0) or (ful_n > 0 and ful_ms > 50.0):
            fails.append(f"[FAIL] [P10_SPEED_BUDGET] video={stem} local={loc_ms:.2f}ms(n={loc_n}) full={ful_ms:.2f}ms(n={ful_n})")

    coast_s = "N/A" if coast_na else f"{coast_min}px"
    tag = ("PASS" if not fails else "FAIL") if check_gates else "INFO"
    summary = (f"[{tag}] [BENCH:{stem}] f={m_tot.group(1)} acc={m_acc.group(1)}% "
               f"flips={flips:.1f}/100f coast={coast_s} ghost={ghost} loc={loc_ms:.2f}ms ful={ful_ms:.2f}ms")
    return len(fails) == 0, [summary, *_format_trajectory_summary(stem, out), *fails]


def ensure_bench_exe(repo: Path, force_rebuild: bool = False) -> tuple[bool, list[str], Path]:
    """确保 bench_video.exe 存在且为最新（缺失或源码较新时自动编译）。"""
    out_dir = repo / "out" / "build" / "bench_video"
    exe = out_dir / "bench_video.exe"
    need_build = force_rebuild or not exe.is_file()
    if not need_build:
        exe_mtime = exe.stat().st_mtime
        watch_dirs = [repo / "TargetTracking" / d for d in ("Detect", "Track", "App", "Image", "Core")]
        watch_files = [repo / s for s in BENCH_SOURCES]
        for wd in watch_dirs:
            if wd.is_dir():
                watch_files.extend(p for p in wd.rglob("*.h") if p.is_file())
        need_build = any(p.is_file() and p.stat().st_mtime > exe_mtime for p in watch_files)
    if not need_build:
        return True, [], exe
    return run_msvc_build(repo, out_dir, "bench_video.exe", BENCH_SOURCES, BENCH_INCS, True)


def run_bench_gate(repo: Path) -> tuple[bool, list[str]]:
    """编译 bench_video.exe 并仅对基线素材 test/test1 逐组校验 P7~P10。"""
    ok, msgs, exe = ensure_bench_exe(repo, force_rebuild=True)
    if not ok:
        return False, msgs

    pairs: list[tuple[str, str, str]] = []
    for stem in PHASE2_BASELINE_VIDEOS:
        vid = repo / "testuse" / f"{stem}.mp4"
        if not vid.is_file():
            continue
        for ext in (".png", ".jpg", ".jpeg"):
            cand = vid.with_suffix(ext)
            if cand.is_file():
                pairs.append((stem, vid.relative_to(repo).as_posix().replace("/", "\\"),
                              cand.relative_to(repo).as_posix().replace("/", "\\")))
                break
    if not pairs:
        return False, ["[E_BENCH_ASSETS] no baseline test/test1 pairs found in testuse/"]

    env = os.environ.copy()
    env["PATH"] = f"{OPENCV_BIN};{env.get('PATH', '')}"
    all_ok, report = True, []
    for stem, rel_vid, rel_tmpl in pairs:
        cmd = [str(exe), "--ds", "0", "--max-frames", "1000", "--template", rel_tmpl, "--video", rel_vid]
        ok_run, rc, out, t_msgs = run_cmd_checked(cmd, repo, f"bench_video:{stem}", env=env)
        if not ok_run:
            all_ok = False
            report.extend(t_msgs)
            continue
        if rc != 0:
            all_ok = False
            report.append(f"[E_BENCH_RUN] video={stem} exit={rc}")
            continue
        v_ok, v_lines = _parse_bench_output(stem, out, check_gates=True)
        all_ok = all_ok and v_ok
        report.extend(v_lines)
    return all_ok, report


def discover_diag_pairs(repo: Path, names: list[str]) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    """发现诊断视频及其全部命名变体模板（支持 name.png / name(1).png / name (2).png）。"""
    assets = repo / "testuse"
    if not assets.is_dir():
        return [], ["[E_DIAG_ASSETS] testuse/ directory not found"]
    stems = [Path(n).stem for n in names] if names else sorted(p.stem for p in assets.glob("test*.mp4"))
    pairs: list[tuple[str, str, str, str]] = []
    warns: list[str] = []
    all_files = sorted(p for p in assets.iterdir() if p.is_file())
    for stem in dict.fromkeys(stems):
        vid = assets / f"{stem}.mp4"
        if not vid.is_file():
            warns.append(f"[E_DIAG_ASSETS] missing video: testuse/{stem}.mp4")
            continue
        pat = re.compile(rf"^{re.escape(stem)}(?:\s*\([^)]+\))?\.(png|jpg|jpeg)$", re.IGNORECASE)
        tmpls = sorted({p for p in all_files if pat.match(p.name)}, key=lambda p: p.name.lower())
        if not tmpls:
            warns.append(f"[E_DIAG_ASSETS] no templates matched for testuse/{stem}.mp4")
            continue
        rel_v = vid.relative_to(repo).as_posix().replace("/", "\\")
        for t in tmpls:
            rel_t = t.relative_to(repo).as_posix().replace("/", "\\")
            tag = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{stem}_{t.stem}").strip("_")
            pairs.append((f"{stem}+{t.name}", rel_v, rel_t, tag))
    return pairs, warns


def _extract_diag_metrics(out: str) -> dict[str, float | int | None]:
    """从单组 --diag 输出提取 acc / first_lock / coast_shrink / f0_top1 / margin。"""
    m_acc = re.search(r"Accept frames\s*\|\s*\d+\s*\(([\d.]+)%\)", out)
    m_lock = re.search(r"\[DIAG_FRAME\]\s+f=(\d+)\s+\((?:f0\+)?FIRST_LOCK\)", out)
    m_cs = re.search(r"Anomalies:.*?coast_shrink=(\d+)", out)
    m_f0 = re.search(r"\[DIAG_FRAME\]\s+f=0\s+\([^)]+\)[^\n]*margin=([-\d.]+|N/A)", out)
    m_top1 = re.search(r"\[DIAG_FRAME\]\s+f=0\s+\([^)]+\)[^\n]*\n\s+#1\s+[^\n]*final=([-\d.]+)", out)
    margin_val = None if (not m_f0 or m_f0.group(1) == "N/A") else float(m_f0.group(1))
    return {
        "acc": float(m_acc.group(1)) if m_acc else None,
        "first_lock": int(m_lock.group(1)) if m_lock else None,
        "coast_shrink": int(m_cs.group(1)) if m_cs else None,
        "f0_top1": float(m_top1.group(1)) if m_top1 else None,
        "margin": margin_val,
    }


def _fmt_diff_val(val: float | int | None, fmt: str) -> str:
    """格式化 [DIAG_DIFF] 单项数值，缺失值统一显示 N/A。"""
    if val is None:
        return "N/A"
    return format(val, fmt)


def _format_diag_diff(tag: str, prev: dict[str, float | int | None],
                      cur: dict[str, float | int | None]) -> str:
    """生成单素材程序化 [DIAG_DIFF] 对比行。"""
    return (
        f"[DIAG_DIFF] {tag}: "
        f"acc={_fmt_diff_val(prev.get('acc'), '.2f')}%->{_fmt_diff_val(cur.get('acc'), '.2f')}% "
        f"first_lock={_fmt_diff_val(prev.get('first_lock'), 'd')}->{_fmt_diff_val(cur.get('first_lock'), 'd')} "
        f"coast_shrink={_fmt_diff_val(prev.get('coast_shrink'), 'd')}->{_fmt_diff_val(cur.get('coast_shrink'), 'd')} "
        f"f0_top1={_fmt_diff_val(prev.get('f0_top1'), '.3f')}->{_fmt_diff_val(cur.get('f0_top1'), '.3f')} "
        f"margin={_fmt_diff_val(prev.get('margin'), '.3f')}->{_fmt_diff_val(cur.get('margin'), '.3f')}"
    )


def run_diag_mode(repo: Path, names: list[str]) -> int:
    """运行 --diag 体检：打印几何、Top-5 分项、轨迹摘要及程序化 [DIAG_DIFF]。"""
    ok, msgs, exe = ensure_bench_exe(repo, force_rebuild=False)
    if not ok:
        for ln in msgs:
            print(ln)
        return 2
    pairs, errs = discover_diag_pairs(repo, names)
    for e in errs:
        print(e)
    if not pairs:
        return 2

    diag_root = repo / "TargetTracking" / "out" / "diag"
    json_path = diag_root / "last_diag.json"
    prev_diag: dict[str, dict[str, float | int | None]] = {}
    if json_path.is_file():
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_diag = loaded
        except (OSError, ValueError):
            prev_diag = {}

    env = os.environ.copy()
    env["PATH"] = f"{OPENCV_BIN};{env.get('PATH', '')}"
    diag_dir = r"TargetTracking\out\diag"
    had_err = bool(errs)
    cur_diag: dict[str, dict[str, float | int | None]] = {}
    diff_lines: list[str] = []
    for label, rel_vid, rel_tmpl, tag in pairs:
        print(f"=== [DIAG] {rel_vid} + {rel_tmpl} (tag={tag}) ===")
        cmd = [str(exe), "--ds", "0", "--diag", "--diag-dir", diag_dir,
               "--diag-tag", tag, "--template", rel_tmpl, "--video", rel_vid]
        ok_run, rc, out, t_msgs = run_cmd_checked(cmd, repo, f"diag:{tag}", env=env)
        if not ok_run:
            had_err = True
            for ln in t_msgs:
                print(ln)
            continue
        if rc != 0:
            had_err = True
            print(f"[E_DIAG_RUN] {label} exit={rc}")
            continue
        for ln in out.splitlines():
            s = ln.rstrip()
            if s.startswith(("video=", "templ=", "pyramid_cover_orig=", "[DIAG_FRAME]", "  #")):
                print(s)
        _, b_lines = _parse_bench_output(tag, out, check_gates=False)
        for ln in b_lines:
            print(ln)
        metrics = _extract_diag_metrics(out)
        cur_diag[tag] = metrics
        if tag in prev_diag and isinstance(prev_diag[tag], dict):
            diff_lines.append(_format_diag_diff(tag, prev_diag[tag], metrics))

    if diff_lines:
        print("=== [DIAG_DIFF] vs last_diag.json ===")
        for ln in diff_lines:
            print(ln)
    if cur_diag:
        diag_root.mkdir(parents=True, exist_ok=True)
        merged = {**prev_diag, **cur_diag}
        json_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if had_err else 0


def is_forbidden_artifact(path_str: str) -> bool:
    """判断路径是否属于禁止提交的大媒体、构建产物或缓存文件。"""
    norm = path_str.replace("\\", "/")
    low = norm.lower()
    parts = [p for p in low.split("/") if p]
    if any(p in {"testuse", "out", "__pycache__"} for p in parts):
        return True
    return Path(low).suffix in FORBIDDEN_COMMIT_EXTS


def run_commit_mode(repo: Path, msg: str, dry_run: bool, allow_main: bool) -> int:
    """防污染本地提交（拦截媒体/构建产物，复用静态守门，严禁自动 git push）。"""
    branch = run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]).strip()
    if branch == "main" and not allow_main:
        print("[E_COMMIT_BRANCH] refusing to commit on 'main' (pass --allow-main to override)")
        return 1

    entries = parse_git_status_entries(repo)
    staged_bad = [p for st, p in entries if st[0] not in (" ", "?") and is_forbidden_artifact(p)]
    if staged_bad:
        for p in staged_bad:
            print(f"[E_DIRTY_ARTIFACT] forbidden file already staged: {p}")
        return 1

    safe_files = sorted({p for _, p in entries if not is_forbidden_artifact(p)})
    blocked_files = sorted({p for _, p in entries if is_forbidden_artifact(p)})
    static_errors = run_static_checks(repo, phase1=False)
    if static_errors:
        for err in static_errors[:16]:
            print(err)
        print(f"[GUARD] STATIC=FAIL ({len(static_errors)} issue(s))")
        return 1

    print(f"[COMMIT] branch={branch} mode={'DRY-RUN' if dry_run else 'COMMIT'} static=PASS")
    print(f"[COMMIT] message={msg}")
    print(f"[COMMIT] safe_files ({len(safe_files)}):")
    for p in safe_files:
        print(f"  + {p}")
    print(f"[COMMIT] blocked_artifacts ({len(blocked_files)}):")
    for p in blocked_files:
        print(f"  ! {p}")

    if dry_run:
        print("[COMMIT] DRY-RUN complete (no git add / git commit executed)")
        return 0
    if not safe_files:
        print("[E_COMMIT_EMPTY] no safe code files to commit")
        return 1

    add_proc = subprocess.run(["git", "add", "--", *safe_files], cwd=str(repo), capture_output=True, text=True)
    if add_proc.returncode != 0:
        print(f"[E_COMMIT_ADD] {add_proc.stderr.strip()}")
        return 1
    staged_now = [ln.strip().replace("\\", "/") for ln in run_git(repo, ["diff", "--cached", "--name-only"]).splitlines() if ln.strip()]
    bad_now = [p for p in staged_now if is_forbidden_artifact(p)]
    if bad_now:
        print(f"[E_DIRTY_ARTIFACT] aborted before commit: {', '.join(bad_now)}")
        return 1
    cm_proc = subprocess.run(["git", "commit", "-m", msg], cwd=str(repo), capture_output=True, text=True)
    if cm_proc.returncode != 0:
        print(f"[E_COMMIT_FAIL] {(cm_proc.stdout + cm_proc.stderr).strip()}")
        return 1
    print(f"[COMMIT] OK (local commit only, no push): {cm_proc.stdout.splitlines()[0] if cm_proc.stdout.splitlines() else 'committed'}")
    return 0


def _parse_git_version(ver_text: str) -> tuple[int, int]:
    """解析 git --version 返回的主次版本号。"""
    m = re.search(r"(\d+)\.(\d+)", ver_text)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def run_sync_check(repo: Path) -> int:
    """只读远端同步与内存合并冲突预演（严禁修改工作区或索引）。"""
    ok_f, rc_f, out_f, t_msgs = run_cmd_checked(["git", "fetch", "origin"], repo, "git:fetch", timeout=GIT_FETCH_TIMEOUT_SEC)
    if not ok_f:
        for ln in t_msgs:
            print(ln)
        return 2
    if rc_f != 0:
        print(f"[FAIL] [E_SYNC_FETCH] git fetch origin failed (exit={rc_f}): {out_f.strip()[:200]}")
        return 2

    branch = run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]).strip()
    counts = run_git(repo, ["rev-list", "--left-right", "--count", "HEAD...origin/main"]).strip().split()
    ahead, behind = (counts[0], counts[1]) if len(counts) == 2 else ("?", "?")
    print(f"[SYNC] branch={branch} vs origin/main: ahead={ahead}, behind={behind}")

    upstream_changed = {ln.strip().replace("\\", "/") for ln in run_git(repo, ["diff", "--name-only", "HEAD...origin/main"]).splitlines() if ln.strip()}
    touched_locked = sorted(upstream_changed & LOCKED_CONTRACT_FILES)
    print(f"[SYNC] origin/main locked_files_touched: {', '.join(touched_locked) if touched_locked else 'none'}")

    ver_str = run_git(repo, ["--version"]).strip()
    major, minor = _parse_git_version(ver_str)
    conflicts: list[str] = []
    if (major, minor) >= (2, 38):
        ok_m, rc_m, out_m, mt_msgs = run_cmd_checked(
            ["git", "merge-tree", "--write-tree", "HEAD", "origin/main"], repo, "git:merge-tree", timeout=30
        )
        if not ok_m:
            for ln in mt_msgs:
                print(ln)
            return 2
        if rc_m != 0:
            for ln in out_m.splitlines():
                m_c = re.search(r"CONFLICT\s*\([^)]*\):.*in\s+(.+)$", ln)
                if m_c:
                    conflicts.append(m_c.group(1).strip())
            if not conflicts:
                conflicts = [ln.strip() for ln in out_m.splitlines()[1:10] if ln.strip()]
    else:
        print(f"[SYNC] {ver_str} (<2.38), fallback to overlapping file check")
        local_changed = {ln.strip().replace("\\", "/") for ln in run_git(repo, ["diff", "--name-only", "origin/main...HEAD"]).splitlines() if ln.strip()}
        conflicts = sorted(local_changed & upstream_changed)

    print(f"[SYNC] conflicts ({len(conflicts)}): {', '.join(conflicts) if conflicts else 'none'}")
    verdict = "CONFLICT_DETECTED" if (conflicts or touched_locked) else "SAFE_TO_MERGE"
    print(f"[SYNC] VERDICT={verdict}")
    return 0 if verdict == "SAFE_TO_MERGE" else 4


def run_phase2(repo: Path) -> int:
    """串联 Phase 2 全量动态门禁：MSBuild + test_dcf + test_detect + bench_video(test/test1)。"""
    print("[GUARD] PHASE2 STATIC=PASS")
    overall_ok = True

    ms_ok, ms_lines = run_msbuild_release(repo)
    for ln in ms_lines:
        print(ln)
    if not ms_ok:
        print("[GUARD] PHASE2 RESULT=FAIL (msbuild)")
        return 2

    dcf_built, dcf_bmsgs, dcf_exe = build_phase1(repo)
    if not dcf_built:
        for ln in dcf_bmsgs:
            print(ln)
        print("[GUARD] PHASE2 RESULT=FAIL (test_dcf build)")
        return 2
    dcf_ok, dcf_lines = run_phase1_probes(repo, dcf_exe)
    if dcf_ok:
        d5 = next((ln for ln in dcf_lines if "[D5_REAL_VIDEO_720P]" in ln), "")
        n_p = len(REQUIRED_PROBES)
        print(f"[PASS] [TEST_DCF] P1~P{n_p}={n_p}/{n_p} {d5.split('] ')[-1] if d5 else ''}".strip())
    else:
        overall_ok = False
        for ln in dcf_lines:
            if "[FAIL]" in ln or "[E_" in ln:
                print(ln)

    det_ok, det_lines = run_test_detect_gate(repo)
    overall_ok = overall_ok and det_ok
    for ln in det_lines:
        print(ln)

    b_ok, b_lines = run_bench_gate(repo)
    overall_ok = overall_ok and b_ok
    for ln in b_lines:
        print(ln)

    print(f"[GUARD] PHASE2 RESULT={'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 3


def main() -> int:
    """入口函数：分发静态守门、--phase1/--phase2、--diag、--commit 与 --sync-check。"""
    parser = argparse.ArgumentParser(description="TargetTracking deterministic guard & diagnostics")
    parser.add_argument("--phase1", action="store_true", help="run Phase 1 build + DCF probes")
    parser.add_argument("--phase2", action="store_true", help="run Phase 2 full baseline gates")
    parser.add_argument("--diag", nargs="*", default=None, help="run diagnostic check on testuse/<names>.mp4")
    parser.add_argument("--commit", type=str, default=None, help="safe local commit with message")
    parser.add_argument("--dry-run", action="store_true", help="preview --commit without staging/committing")
    parser.add_argument("--allow-main", action="store_true", help="allow --commit on main branch")
    parser.add_argument("--sync-check", action="store_true", help="read-only fetch & merge-tree check vs origin/main")
    args = parser.parse_args()
    repo = find_repo_root()

    if args.sync_check:
        return run_sync_check(repo)
    if args.commit is not None:
        return run_commit_mode(repo, args.commit, args.dry_run, args.allow_main)
    if args.diag is not None:
        return run_diag_mode(repo, args.diag)

    static_errors = run_static_checks(repo, args.phase1)
    if static_errors:
        for msg in static_errors[:16]:
            print(msg)
        print(f"[GUARD] STATIC=FAIL ({len(static_errors)} issue(s))")
        return 1

    if args.phase2:
        return run_phase2(repo)
    if not args.phase1:
        print("[GUARD] STATIC=PASS (locked/vcxproj/dep/utf8/lead_tag)")
        return 0

    built, build_msgs, exe_path = build_phase1(repo)
    if not built:
        print("[GUARD] STATIC=PASS BUILD=FAIL")
        for msg in build_msgs[:15]:
            print(msg)
        return 2
    ok, probe_lines = run_phase1_probes(repo, exe_path)
    print("[GUARD] STATIC=PASS BUILD=PASS")
    for line in probe_lines[:16]:
        print(line)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
