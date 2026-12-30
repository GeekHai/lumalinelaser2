#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace luma {

// 中心线提取参数（不依赖 OpenCV / Qt）
struct CenterlineConfig {
    std::string algorithm = "intensity_centroid"; // 注册表中的中心线算法名，默认灰度重心法
    int grayThreshold = 40;                       // 灰度阈值 0..255
    int gaussianKernelSize = 1;                   // 高斯平滑核（1..31 奇数，1 表示不平滑）
    int minimumBrightPixels = 1;                  // 每行最少有效亮像素数
};

struct CenterlineAlgorithmInfo {
    std::string name;        // 算法唯一标识（如 "intensity_centroid"）
    std::string displayName; // 界面显示名（如 "灰度重心法"）
};

struct ReconstructionState {
    bool calibrationLoaded = false; // 是否已加载有效双目标定（含 R1/R2/P1/P2/Q）
    bool active = false;            // 当前是否处于扫描采帧会话中
    bool processing = false;        // 算法线程是否仍在处理队列帧
    std::uint64_t sessionId = 0;    // 扫描会话序号
    std::uint64_t revision = 0;     // 点云内容修订号（点云变化时递增）
    int calibrationWidth = 0;
    int calibrationHeight = 0;
    double baselineMm = 0.0;
    int processedFrames = 0;        // 本次会话已处理帧数
    int droppedFrames = 0;          // 队列满时丢弃的旧帧数
    std::uint64_t totalPoints = 0;  // 当前完整点云总点数
    std::uint64_t matchedRows = 0;
    std::uint64_t zeroDisparityCount = 0;
    std::uint64_t invalidProjectionCount = 0;
    std::uint64_t nonPositiveDepthCount = 0;
    CenterlineConfig centerline;
    std::string message;
    std::string error;
};

enum class PointCloudFormat {
    PcdBinary,
    PcdAscii,
    PlyAscii,
};

}
