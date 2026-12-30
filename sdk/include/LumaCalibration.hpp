#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace luma {
struct CalibrationOptions {
    std::string mode = "stereo"; // stereo, mono_left, mono_right
    std::string pattern = "chessboard"; // symmetric_circles, asymmetric_circles
    int columns = 9, rows = 6, requiredSamples = 12;
    double spacingMm = 40;
};

// Row-major matrices, without an OpenCV dependency in the buyer SDK.
struct CalibrationMatrix {
    int rows = 0, cols = 0;
    std::vector<double> data;
};

struct CalibrationResult {
    int width = 0, height = 0, samples = 0;
    double leftRms = 0, rightRms = 0, stereoRms = 0, baselineMm = 0;
    CalibrationMatrix leftCameraMatrix, leftDistCoeffs, rightCameraMatrix, rightDistCoeffs;
    CalibrationMatrix R, T, E, F, R1, R2, P1, P2, Q;
    std::string yaml;
};

struct CalibrationState {
    CalibrationOptions options;
    CalibrationResult result;
    int samples = 0;
    bool busy = false, hasResult = false;
    std::uint64_t revision = 0;
    std::string operation, message, error, device;
};
}
