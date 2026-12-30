#pragma once
#include <LumaSensor.hpp>
#include <opencv2/core.hpp>
#include <vector>

namespace luma {
// Adapted from the original LumaLineSensor src/calibration/stereo_calibrator module.
// This layer owns samples and OpenCV matrices; it has no Qt, RPC, or vendor SDK dependency.
class Calibrator {
public:
    static void validate(const CalibrationOptions &options);
    void configure(CalibrationOptions options);
    StereoFrame add(const StereoFrame &frame);
    StereoFrame removeLast();
    void clear();
    int sampleCount() const { return int(samples.size()); }
    const CalibrationOptions &options() const { return settings; }
    CalibrationResult solve();
    CalibrationResult importYaml(const std::string &yaml);
    StereoFrame corrected() const;
private:
    struct Sample {
        cv::Mat left, right;
        std::vector<cv::Point2f> leftPoints, rightPoints;
        std::uint64_t sequence = 0;
    };
    std::vector<cv::Point3f> boardPoints() const;
    StereoFrame samplePreview(const Sample &sample) const;
    CalibrationOptions settings;
    std::vector<Sample> samples;
    cv::Size imageSize;
    cv::Mat K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q;
    CalibrationResult report;
};
}
