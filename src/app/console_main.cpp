// ============================================================
//  src/app/console_main.cpp  ——  命令行版入口
//  【负责人：马誉铭】
//
//  待实现。这个文件只负责"把视频读出来、把结果显示出来"，
//  下面保留了打开文件和逐帧读取的外壳，其余都是 TODO：
//    · 参考图 / 视频帧 转成 core::Gray
//    · api::Tracker 初始化与逐帧调用
//    · 绘制跟踪框（自己画像素，不调用 OpenCV 的 rectangle）
//    · 绘制状态文字（分数、丢失帧数、耗时、帧率）
//    · 键盘控制（空格暂停、S 截图、K 开关滤波）
//
//  用法：track.exe 视频.mp4 参考图.png
// ============================================================
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

#include "tracker_api.h"

int main(int argc, char** argv)
{
    std::string videoPath = (argc > 1) ? argv[1] : "assets/person.mp4";
    std::string refPath   = (argc > 2) ? argv[2] : "assets/ref_person.png";

    cv::Mat refBGR = cv::imread(refPath, cv::IMREAD_COLOR);
    if (refBGR.empty()) {
        std::cout << "[错误] 参考图读取失败: " << refPath << std::endl;
        return -1;
    }

    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        std::cout << "[错误] 视频打开失败: " << videoPath << std::endl;
        return -1;
    }

    // TODO(马誉铭): 参考图转灰度；读首帧；api::Tracker 初始化，失败要提示

    cv::Mat frame;
    while (cap.read(frame)) {
        // TODO(马誉铭): 帧转灰度 -> tracker.step -> 画框 -> 画状态文字

        cv::imshow("Tracking", frame);

        int key = cv::waitKey(1);
        if (key == 27 || key == 'q') break;
        // TODO(马誉铭): 空格暂停 / S 截图 / K 开关滤波
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
