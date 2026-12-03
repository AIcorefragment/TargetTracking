@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "VCVARS="
if exist "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\17\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\17\Community\VC\Auxiliary\Build\vcvars64.bat"

if not defined VCVARS (
    echo.
    echo [错误] 找不到 Visual Studio 的编译环境 vcvars64.bat
    echo 请确认已安装 "使用 C++ 的桌面开发"
    echo.
    pause
    exit /b 1
)

call "%VCVARS%" >nul 2>&1
if not exist build mkdir build

echo.
echo ==========================================
echo   编译 + 运行 算法核心自测（不需要 OpenCV）
echo ==========================================
echo.

cl /nologo /O2 /EHsc /std:c++17 /utf-8 /W3 ^
   /Isrc /Isrc\common /Isrc\image /Isrc\detect /Isrc\track /Isrc\app ^
   src\image\image.cpp src\detect\detect.cpp src\track\track.cpp src\app\pipeline.cpp ^
   tests\bench.cpp ^
   /Fe:build\bench.exe /Fo:build\ 2>&1

if errorlevel 1 (
    echo.
    echo [编译失败] 把上面的红色报错截图发到群里
    echo.
    pause
    exit /b 1
)

echo.
build\bench.exe

echo.
echo ==========================================
echo   运行结束：看到 "正确性总判定: 全部通过" 就说明算法层是好的
echo ==========================================
pause
