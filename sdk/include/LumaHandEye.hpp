#pragma once
#include "LumaCalibration.hpp"
#include <cstdint>
#include <string>
#include <vector>

/*
机械臂连接与手眼标定对外数据类型（纯 C++17，不依赖 Qt、OpenCV 或 AUBO SDK）。
*/

namespace luma {

// 机械臂连接配置（支持 AUBO ARCS 30004 端口与无真机离线仿真）
struct RobotConfig {
    std::string source = "aubo_arcs";   // "aubo_arcs" | "simulator"
    std::string host = "127.0.0.1";     // 机械臂控制器 IP
    int port = 30004;                   // AUBO ARCS RPC 默认端口 30004
    std::string username = "aubo";      // 登录用户名
    std::string password = "123456";    // 登录密码
    std::string poseFrame = "flange";   // "flange" (法兰盘 ToolPose) | "tcp" (TcpPose)
};

// 机械臂/靶标六自由度位姿（毫米 + ZYX 欧拉角/度）
struct RobotPose {
    double xMm = 0.0;
    double yMm = 0.0;
    double zMm = 0.0;
    double rxDeg = 0.0;
    double ryDeg = 0.0;
    double rzDeg = 0.0;
    bool valid = false;
    std::string poseFrame = "flange";
};

// 机械臂实时状态
struct RobotState {
    RobotConfig config;
    bool connected = false;
    std::string robotName;
    std::string robotMode;
    bool steady = true;
    RobotPose pose;
    std::string fault;
    std::string message;
};

// 手眼标定参数（支持 OpenCV 标准棋盘格 / 对称圆点阵 / 非对称圆点阵 + calibrateHandEye）
struct HandEyeOptions {
    std::string mode = "eye_in_hand";   // "eye_in_hand" | "eye_to_hand"
    std::string cameraEye = "left";     // "left" | "right"
    std::string method = "tsai";        // "tsai" | "park" | "horaud" | "andreff" | "daniilidis"
    std::string pattern = "chessboard"; // "chessboard" | "symmetric_circles" | "asymmetric_circles"
    bool lightCirclesOnDark = false;    // false: 白底黑圆, true: 黑底白圆（仅圆点板生效）
    int columns = 9;                    // 特征点列数（内角点或圆点列数）
    int rows = 6;                       // 特征点行数（内角点或圆点行数）
    double spacingMm = 25.0;            // 格距 (mm)；非对称圆点为相邻行距 d（同行相邻圆心距 2d）
    int requiredSamples = 12;           // 目标样本数 (3..100)
};

// 单组手眼采集样本摘要
struct HandEyeSampleSummary {
    int index = 0;
    std::uint64_t sequence = 0;
    RobotPose robotPose;
    RobotPose boardPoseCam;
    double reprojErrorPx = 0.0;
    int cornerCount = 0;
};

// 手眼标定求解结果（平移单位 mm，姿态为 ZYX 欧拉角度）
struct HandEyeResult {
    std::string mode = "eye_in_hand";
    std::string cameraEye = "left";
    std::string poseFrame = "flange";
    std::string method = "tsai";
    int samples = 0;
    double reprojRmsPx = 0.0;
    double transRmsMm = 0.0;
    double transMaxMm = 0.0;
    double rotRmsDeg = 0.0;
    double rotMaxDeg = 0.0;
    CalibrationMatrix R; // 3x3
    CalibrationMatrix T; // 3x1 (mm)
    CalibrationMatrix H; // 4x4 齐次变换 (Eye-in-Hand: T_tool_cam; Eye-to-Hand: T_base_cam)
    double txMm = 0.0, tyMm = 0.0, tzMm = 0.0;
    double rxDeg = 0.0, ryDeg = 0.0, rzDeg = 0.0;
    std::string yaml;
};

// 单次手眼验证采样记录
struct HandEyeVerifyPoint {
    int sampleIndex = 0;
    int cornerIndex = 0;
    RobotPose robotPose;
    std::vector<double> camPointMm;       // [x, y, z] 相机坐标系下角点坐标 (mm)
    std::vector<double> basePointMm;      // [x, y, z] 机器人基坐标系下角点坐标 (mm)
    std::vector<double> invariantPointMm; // [x, y, z] 多姿态不动点不变量 (mm)
    double reprojErrorPx = 0.0;
};

// 手眼验证统计状态（同时服务于单帧戳点核对与多姿态不动点一致性验证）
struct HandEyeVerifyState {
    int cornerIndex = 0;
    std::vector<HandEyeVerifyPoint> samples;
    std::vector<double> meanBaseMm;       // 不变量均值 [x, y, z] (mm)
    std::vector<double> stdBaseMm;        // 不变量三轴标准差 [sx, sy, sz] (mm)
    double rmsMm = 0.0;                   // 3D RMS 离散度 (mm)
    double maxRangeMm = 0.0;              // 三维最大两两极差 (mm)
    std::vector<double> latestCamMm;      // 最新单帧相机坐标 (mm)
    std::vector<double> latestBaseMm;     // 最新单帧基坐标 (mm)
    bool hasLatest = false;
};

// 手眼标定完整状态
struct HandEyeState {
    RobotState robot;
    HandEyeOptions options;
    bool hasCameraIntrinsics = false;
    std::string intrinsicsSummary;
    std::vector<HandEyeSampleSummary> samples;
    HandEyeResult result;
    bool hasResult = false;
    HandEyeVerifyState verify;
    bool busy = false;
    std::uint64_t revision = 0;
    std::string operation;
    std::string message;
    std::string error;
};

} // namespace luma
