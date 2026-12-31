#pragma once
#include <LumaSensor.hpp>
#include <nlohmann/json.hpp>

/*
C++ 数据类型的 JSON 序列化映射。
修改字段时同时检查公共头文件、序列化映射和远程调用方。图像与完整点云走独立的 Base64 路径。
*/

namespace luma {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CameraConfig, exposureUs, gainDb, fps)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(MotorConfig, amplitudeDeg, frequencyHz)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Rs485MotorConfig, portName, baudRate, deviceAddress,
                                   speedDegPerSec, startAngleDeg, endAngleDeg, testAngleDeg)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(SerialPortInfo, portName, description, manufacturer, ch340)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(MotorState, source, mode, stage, connected, running,
                                   scanning, angleDeg, fault, rs485)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CenterlineConfig, algorithm, grayThreshold,
                                   gaussianKernelSize, minimumBrightPixels)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CenterlineAlgorithmInfo, name, displayName)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ReconstructionState, calibrationLoaded, active, processing,
                                   sessionId, revision, calibrationWidth, calibrationHeight,
                                   baselineMm, processedFrames, droppedFrames, totalPoints,
                                   matchedRows, zeroDisparityCount, invalidProjectionCount,
                                   nonPositiveDepthCount, centerline, message, error)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Status, camera, motor, motorState, reconstruction, acquiring,
                                   sweeping, algorithmReady, angleDeg, sequence, device, fault,
                                   cameraSource, captureFps)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Point, x, y, z)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CalibrationOptions, mode, pattern, columns, rows, requiredSamples, spacingMm)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CalibrationMatrix, rows, cols, data)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CalibrationResult, width, height, samples, leftRms, rightRms, stereoRms,
    baselineMm, leftCameraMatrix, leftDistCoeffs, rightCameraMatrix, rightDistCoeffs,
    R, T, E, F, R1, R2, P1, P2, Q, yaml)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(CalibrationState, options, result, samples, busy, hasResult,
    revision, operation, message, error, device)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RobotConfig, source, host, port, username, password, poseFrame)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RobotPose, xMm, yMm, zMm, rxDeg, ryDeg, rzDeg, valid, poseFrame)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RobotState, config, connected, robotName, robotMode, steady,
    pose, fault, message)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(HandEyeOptions, mode, cameraEye, method, pattern,
    lightCirclesOnDark, columns, rows, spacingMm, requiredSamples)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(HandEyeSampleSummary, index, sequence, robotPose,
    boardPoseCam, reprojErrorPx, cornerCount)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(HandEyeResult, mode, cameraEye, poseFrame, method, samples,
    reprojRmsPx, transRmsMm, transMaxMm, rotRmsDeg, rotMaxDeg, R, T, H,
    txMm, tyMm, tzMm, rxDeg, ryDeg, rzDeg, yaml)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(HandEyeVerifyPoint, sampleIndex, cornerIndex, robotPose,
    camPointMm, basePointMm, invariantPointMm, reprojErrorPx)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(HandEyeVerifyState, cornerIndex, samples, meanBaseMm,
    stdBaseMm, rmsMm, maxRangeMm, latestCamMm, latestBaseMm, hasLatest)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(HandEyeState, robot, options, hasCameraIntrinsics,
    intrinsicsSummary, samples, result, hasResult, verify, busy, revision, operation, message, error)
}
