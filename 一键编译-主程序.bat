@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "VCVARS="
if exist "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\17\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\17\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS (
    echo [错误] 找不到 Visual Studio 的编译环境
    pause
    exit /b 1
)

REM OpenCV 路径：装在别处就改这一行
set "OCV=E:\opencv\build"

if not exist "%OCV%\x64" (
    echo.
    echo ==========================================
    echo   [还没装 OpenCV]
    echo   请先把 OpenCV 解压到 E:\opencv
    echo   下载 https://opencv.org/releases/ 选 Windows 版
    echo.
    echo   现在可以先跑 一键运行-算法测试.bat，
    echo   那个不需要 OpenCV。
    echo ==========================================
    echo.
    pause
    exit /b 1
)

call "%VCVARS%" >nul 2>&1
if not exist build mkdir build

set "OCVBIN="
for /d %%d in ("%OCV%\x64\*") do if exist "%%d\bin" set "OCVBIN=%%d\bin"
if not defined OCVBIN (
    echo [错误] 在 %OCV%\x64 下没找到 bin 目录
    pause
    exit /b 1
)

set "OCVLIB="
for %%f in ("%OCVBIN%\..\lib\opencv_world*.lib") do set "OCVLIB=%%~nxf"
if not defined OCVLIB (
    echo [错误] 没找到 opencv_world*.lib
    pause
    exit /b 1
)

echo.
echo ==========================================
echo   编译命令行版 track
echo ==========================================
echo.

cl /nologo /O2 /EHsc /std:c++17 /utf-8 /W3 ^
   /Isrc /Isrc\common /Isrc\image /Isrc\detect /Isrc\track /Isrc\app ^
   /I "%OCV%\include" ^
   src\app\console_main.cpp src\image\image.cpp src\detect\detect.cpp ^
   src\track\track.cpp src\app\pipeline.cpp ^
   /Fe:build\track.exe /Fo:build\ ^
   /link /LIBPATH:"%OCVBIN%\..\lib" %OCVLIB%

if errorlevel 1 (
    echo.
    echo [编译失败] 常见原因：OpenCV 路径不对，或版本号不匹配
    pause
    exit /b 1
)

copy /y "%OCVBIN%\opencv_world*.dll" build\ >nul 2>&1

echo.
echo ==========================================
echo   成功：build\track.exe
echo   用法：build\track.exe assets\person.mp4 assets\ref_person.png
echo ==========================================
pause
