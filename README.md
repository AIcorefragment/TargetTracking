# 目标跟踪

给定一段视频和一张参考图，在每一帧中定位并框出该目标（行人 / 车辆）。

## 目录

| 路径 | 内容 |
|---|---|
| `src/image` | 图像基础：灰度、缩放、积分图、金字塔 |
| `src/detect` | 目标识别：NCC 匹配、NMS |
| `src/track` | 跟踪决策：滤波、双阈值判定 |
| `src/app` | 主流程与命令行入口 |
| `src/ui` | Qt 界面 |
| `tests` | 自测程序 |

## 构建

需要 Visual Studio（含 C++ 桌面开发）和 CMake。

```powershell
cmake -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
```

装有 OpenCV 时，配置命令加 `-DOpenCV_DIR=<你的 opencv>/build`。
没装也能编出 `bench` 和 `test_tracker`，只是不出 `track`。

## 运行

```powershell
.\build\Release\bench.exe                              # 算法自测
.\build\Release\track.exe assets\person.mp4 assets\ref_person.png
```

或双击 `一键运行-算法测试.bat`。
