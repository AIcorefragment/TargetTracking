cmake_minimum_required(VERSION 3.12)
project(PedTrack CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 中文 Windows 必加：/utf-8 防止中文注释被当成 GBK 读坏
if(MSVC)
    add_compile_options(/utf-8 /W3 /O2)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# ---------------------------------------------------------------------
#  头文件搜索路径：每个模块一个目录
# ---------------------------------------------------------------------
set(MODULE_DIRS
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/image
    ${CMAKE_SOURCE_DIR}/src/detect
    ${CMAKE_SOURCE_DIR}/src/track
    ${CMAKE_SOURCE_DIR}/src/app)

# ---------------------------------------------------------------------
#  源码分组（对应四个人）
# ---------------------------------------------------------------------
set(IMG_SRC     src/image/image.cpp)     # 周雨欣
set(DETECT_SRC  src/detect/detect.cpp)   # 程嘉禾
set(TRACK_SRC   src/track/track.cpp)     # 王荷颖
set(APP_SRC     src/app/pipeline.cpp)    # 马誉铭（主流程）

set(CORE_SRC ${IMG_SRC} ${DETECT_SRC} ${TRACK_SRC})

# ---------------------------------------------------------------------
#  1) bench：算法自测 + 性能（不需要 OpenCV）
# ---------------------------------------------------------------------
add_executable(bench tests/bench.cpp ${CORE_SRC} ${APP_SRC})
target_include_directories(bench PRIVATE ${MODULE_DIRS})

# ---------------------------------------------------------------------
#  2) test_tracker：接口自测（不需要 OpenCV）
# ---------------------------------------------------------------------
add_executable(test_tracker tests/test_tracker.cpp ${CORE_SRC} ${APP_SRC})
target_include_directories(test_tracker PRIVATE ${MODULE_DIRS})

# ---------------------------------------------------------------------
#  OpenCV 可选
# ---------------------------------------------------------------------
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

find_package(OpenCV QUIET)
if(OpenCV_FOUND)
    message(STATUS "OpenCV ${OpenCV_VERSION}  (${OpenCV_DIR})")
else()
    message(STATUS "未找到 OpenCV —— 只编译 bench / test_tracker")
endif()

function(copy_opencv_dlls target)
    if(WIN32 AND OpenCV_DIR)
        file(GLOB OPENCV_DLLS "${OpenCV_DIR}/x64/*/bin/*.dll")
        foreach(dll ${OPENCV_DLLS})
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${dll}" "$<TARGET_FILE_DIR:${target}>")
        endforeach()
    endif()
endfunction()

# ---------------------------------------------------------------------
#  3) track：命令行版（保底方案）
# ---------------------------------------------------------------------
if(OpenCV_FOUND)
    add_executable(track src/app/console_main.cpp ${CORE_SRC} ${APP_SRC})
    target_include_directories(track PRIVATE ${MODULE_DIRS} ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(track PRIVATE ${OpenCV_LIBS})
    copy_opencv_dlls(track)
endif()

# ---------------------------------------------------------------------
#  4) track_qt：Qt 界面版（加分项）
#     -DUSE_STUB_TRACKER=ON  用假数据做界面
# ---------------------------------------------------------------------
option(USE_STUB_TRACKER "界面对接假数据（不依赖 pipeline.cpp）" OFF)

if(OpenCV_FOUND)
    find_package(Qt6 COMPONENTS Widgets QUIET)
    if(Qt6_FOUND)
        set(CMAKE_AUTOMOC ON)

        if(USE_STUB_TRACKER)
            message(STATUS "track_qt 使用【假数据】 stub_tracker.cpp")
            set(TRACK_IMPL src/ui/stub_tracker.cpp)
        else()
            message(STATUS "track_qt 使用【真主流程】 pipeline.cpp")
            set(TRACK_IMPL ${APP_SRC})
        endif()

        add_executable(track_qt
            src/ui/qtmain.cpp
            src/ui/mainwindow.cpp
            src/ui/imageview.cpp
            ${CORE_SRC}
            ${TRACK_IMPL})

        target_include_directories(track_qt PRIVATE ${MODULE_DIRS} ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(track_qt PRIVATE Qt6::Widgets ${OpenCV_LIBS})
        copy_opencv_dlls(track_qt)
    else()
        message(STATUS "未找到 Qt6 —— 跳过 track_qt")
        message(STATUS "  配置时加：-DCMAKE_PREFIX_PATH=C:/Qt/6.5.3/msvc2019_64")
    endif()
endif()
