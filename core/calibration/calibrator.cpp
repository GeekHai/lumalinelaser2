#include "calibrator.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace luma {
namespace {
CalibrationMatrix matrix(const cv::Mat &input) {
    if (input.empty()) return {};
    cv::Mat m;
    input.convertTo(m, CV_64F);
    return {m.rows, m.cols, std::vector<double>(m.ptr<double>(), m.ptr<double>() + m.total())};
}

void pixels(const cv::Mat &image, StereoFrame &frame, bool right) {
    if (image.empty()) return;
    cv::Mat gray;
    if (image.channels() == 3) cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else gray = image;
    frame.width = gray.cols;
    frame.height = gray.rows;
    auto &out = right ? frame.right : frame.left;
    out.resize(gray.total());
    for (int y = 0; y < gray.rows; ++y)
        std::copy_n(gray.ptr<std::uint8_t>(y), gray.cols, out.data() + y * gray.cols);
}

bool detect(const cv::Mat &gray, const CalibrationOptions &o, std::vector<cv::Point2f> &points) {
    const cv::Size board(o.columns, o.rows);
    if (o.pattern == "chessboard") {
        const bool found = cv::findChessboardCorners(gray, board, points,
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
        if (found)
            cv::cornerSubPix(gray, points, {11, 11}, {-1, -1},
                {cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, .001});
        return found;
    }
    return cv::findCirclesGrid(gray, board, points, o.pattern == "symmetric_circles"
        ? cv::CALIB_CB_SYMMETRIC_GRID : cv::CALIB_CB_ASYMMETRIC_GRID);
}

bool validMatrix(const cv::Mat &m, int rows, int cols) {
    return !m.empty() && m.rows == rows && m.cols == cols && m.channels() == 1 &&
           (m.depth() == CV_64F || m.depth() == CV_32F) && cv::checkRange(m);
}
}

void Calibrator::validate(const CalibrationOptions &o) {
    if (o.mode != "stereo" && o.mode != "mono_left" && o.mode != "mono_right")
        throw std::invalid_argument("Mode must be stereo, mono_left, or mono_right");
    if (o.pattern != "chessboard" && o.pattern != "symmetric_circles" && o.pattern != "asymmetric_circles")
        throw std::invalid_argument("Unknown calibration pattern");
    if (o.columns < 2 || o.columns > 30 || o.rows < 2 || o.rows > 30 ||
        !std::isfinite(o.spacingMm) || o.spacingMm < .01 || o.spacingMm > 1000 ||
        o.requiredSamples < 3 || o.requiredSamples > 100)
        throw std::invalid_argument("Invalid board dimensions, spacing, or sample count (3..100)");
}

void Calibrator::configure(CalibrationOptions o) {
    validate(o);
    clear();
    settings = std::move(o);
}

void Calibrator::clear() {
    samples.clear();
    imageSize = {};
    K1.release(); D1.release(); K2.release(); D2.release();
    R.release(); T.release(); E.release(); F.release();
    R1.release(); R2.release(); P1.release(); P2.release(); Q.release();
    report = {};
}

StereoFrame Calibrator::add(const StereoFrame &frame) {
    if (sampleCount() >= settings.requiredSamples)
        throw std::runtime_error("Target sample count reached; remove a sample or solve");
    if (frame.width < 24 || frame.height < 24 || frame.width > 8192 || frame.height > 8192)
        throw std::runtime_error("No valid full-resolution camera frame");
    const auto bytes = std::size_t(frame.width) * frame.height;
    const bool needLeft = settings.mode != "mono_right", needRight = settings.mode != "mono_left";
    if ((needLeft && frame.left.size() != bytes) || (needRight && frame.right.size() != bytes))
        throw std::runtime_error("Selected calibration mode requires the missing camera image");
    const cv::Size size(frame.width, frame.height);
    if (!samples.empty() && size != imageSize)
        throw std::runtime_error("Image resolution changed; clear calibration samples");
    for (const auto &s : samples)
        if (s.sequence == frame.sequence)
            throw std::runtime_error("This frame was already sampled; acquire a new frame");
    if (bytes * (needLeft + needRight) * (samples.size() + 1) > 256ull * 1024 * 1024)
        throw std::runtime_error("Calibration image memory limit (256 MiB) reached");
    Sample sample;
    sample.sequence = frame.sequence;
    if (needLeft) {
        sample.left = cv::Mat(frame.height, frame.width, CV_8UC1,
            const_cast<std::uint8_t *>(frame.left.data())).clone();
        if (!detect(sample.left, settings, sample.leftPoints))
            throw std::runtime_error("Left image: complete calibration board not found");
    }
    if (needRight) {
        sample.right = cv::Mat(frame.height, frame.width, CV_8UC1,
            const_cast<std::uint8_t *>(frame.right.data())).clone();
        if (!detect(sample.right, settings, sample.rightPoints))
            throw std::runtime_error("Right image: complete calibration board not found");
    }
    imageSize = size;
    samples.push_back(std::move(sample));
    report = {};
    return samplePreview(samples.back());
}

StereoFrame Calibrator::samplePreview(const Sample &s) const {
    StereoFrame frame;
    frame.sequence = s.sequence;
    for (const bool right : {false, true}) {
        const auto &gray = right ? s.right : s.left;
        if (gray.empty()) continue;
        cv::Mat annotated;
        cv::cvtColor(gray, annotated, cv::COLOR_GRAY2BGR);
        cv::drawChessboardCorners(annotated, {settings.columns, settings.rows},
            right ? s.rightPoints : s.leftPoints, true);
        // A mono-right preview occupies the left preview slot.
        pixels(annotated, frame, right && settings.mode == "stereo");
    }
    return frame;
}

StereoFrame Calibrator::removeLast() {
    if (!samples.empty()) samples.pop_back();
    report = {};
    if (samples.empty()) { imageSize = {}; return {}; }
    return samplePreview(samples.back());
}

std::vector<cv::Point3f> Calibrator::boardPoints() const {
    std::vector<cv::Point3f> points;
    for (int row = 0; row < settings.rows; ++row)
        for (int col = 0; col < settings.columns; ++col)
            points.emplace_back(float((settings.pattern == "asymmetric_circles"
                ? 2 * col + row % 2 : col) * settings.spacingMm), float(row * settings.spacingMm), 0.f);
    return points;
}

CalibrationResult Calibrator::solve() {
    if (sampleCount() < settings.requiredSamples)
        throw std::runtime_error("Not enough valid calibration samples");
    const std::vector<std::vector<cv::Point3f>> objects(samples.size(), boardPoints());
    std::vector<std::vector<cv::Point2f>> left, right;
    for (const auto &s : samples) { left.push_back(s.leftPoints); right.push_back(s.rightPoints); }
    CalibrationResult result;
    result.width = imageSize.width; result.height = imageSize.height; result.samples = sampleCount();
    std::vector<cv::Mat> rotations, translations;
    // 工业定焦镜头采用 4 参数畸变模型 (k1, k2, p1, p2)，固定 k3 = 0 避免少量样本/小标定板在视野边缘外推发散
    const int monoFlags = cv::CALIB_FIX_K3;
    if (settings.mode != "mono_right")
        result.leftRms = cv::calibrateCamera(objects, left, imageSize, K1, D1, rotations, translations, monoFlags);
    if (settings.mode != "mono_left")
        result.rightRms = cv::calibrateCamera(objects, right, imageSize, K2, D2, rotations, translations, monoFlags);
    if (settings.mode == "stereo") {
        result.stereoRms = cv::stereoCalibrate(objects, left, right, K1, D1, K2, D2, imageSize,
            R, T, E, F, cv::CALIB_FIX_INTRINSIC,
            {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 100, 1e-6});
        if (cv::norm(T) < 1e-6) throw std::runtime_error("Degenerate stereo baseline");
        cv::stereoRectify(K1, D1, K2, D2, imageSize, R, T, R1, R2, P1, P2, Q,
            cv::CALIB_ZERO_DISPARITY, -1, imageSize);
        result.baselineMm = cv::norm(T);
    }
    if ((!K1.empty() && !cv::checkRange(K1)) || (!K2.empty() && !cv::checkRange(K2)) ||
        !std::isfinite(result.leftRms + result.rightRms + result.stereoRms))
        throw std::runtime_error("Calibration produced non-finite parameters");
    cv::FileStorage file("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
    file << "format_version" << 2 << "calibration_mode" << settings.mode;
    file << "board_columns" << settings.columns << "board_rows" << settings.rows;
    file << "square_size_mm" << settings.spacingMm << "pattern_type" << settings.pattern;
    file << "image_width" << result.width << "image_height" << result.height;
    file << "sample_count" << result.samples << "left_rms" << result.leftRms;
    file << "right_rms" << result.rightRms << "stereo_rms" << result.stereoRms;
    file << "left_camera_matrix" << K1 << "left_dist_coeffs" << D1;
    file << "right_camera_matrix" << K2 << "right_dist_coeffs" << D2;
    file << "R" << R << "T" << T << "E" << E << "F" << F;
    file << "R1" << R1 << "R2" << R2 << "P1" << P1 << "P2" << P2 << "Q" << Q;
    // Parsing our own output uses the same matrix validation as imported legacy YAML.
    return importYaml(file.releaseAndGetString());
}

CalibrationResult Calibrator::importYaml(const std::string &yaml) {
    if (yaml.empty() || yaml.size() > 128 * 1024) throw std::invalid_argument("YAML size must be 1..131072 bytes");
    cv::FileStorage file(yaml, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    if (!file.isOpened()) throw std::invalid_argument("Invalid calibration YAML");
    if (!file["format_version"].empty()) {
        int version = 0;
        file["format_version"] >> version;
        if (version != 1 && version != 2) throw std::invalid_argument("Unsupported calibration format version");
    }
    auto options = settings;
    options.mode = "stereo"; // Legacy version 1 files are stereo.
    if (!file["calibration_mode"].empty()) file["calibration_mode"] >> options.mode;
    file["board_columns"] >> options.columns; file["board_rows"] >> options.rows;
    file["square_size_mm"] >> options.spacingMm; file["pattern_type"] >> options.pattern;
    CalibrationResult result;
    file["image_width"] >> result.width; file["image_height"] >> result.height;
    file["sample_count"] >> result.samples;
    if (result.samples < 0 || result.samples > 10000) throw std::invalid_argument("Invalid YAML sample count");
    // Legacy/demo files may describe fewer samples than a new solve is allowed to use.
    options.requiredSamples = std::clamp(result.samples, 3, 100);
    validate(options);
    file["left_rms"] >> result.leftRms; file["right_rms"] >> result.rightRms;
    file["stereo_rms"] >> result.stereoRms;
    cv::Mat k1, d1, k2, d2, r, t, e, f, r1, r2, p1, p2, q;
    file["left_camera_matrix"] >> k1; file["left_dist_coeffs"] >> d1;
    file["right_camera_matrix"] >> k2; file["right_dist_coeffs"] >> d2;
    file["R"] >> r; file["T"] >> t; file["E"] >> e; file["F"] >> f;
    file["R1"] >> r1; file["R2"] >> r2; file["P1"] >> p1; file["P2"] >> p2; file["Q"] >> q;
    for (auto *m : {&k1, &d1, &k2, &d2, &r, &t, &e, &f})
        if (!m->empty()) m->convertTo(*m, CV_64F);
    auto validCamera = [](const cv::Mat &k, const cv::Mat &d) {
        return validMatrix(k, 3, 3) && !d.empty() && d.channels() == 1 &&
            (d.rows == 1 || d.cols == 1) &&
            (d.total() == 4 || d.total() == 5 || d.total() == 8 || d.total() == 12 || d.total() == 14) &&
            cv::checkRange(d) && k.at<double>(0, 0) > 0 && k.at<double>(1, 1) > 0 &&
            std::abs(k.at<double>(2, 0)) < 1e-9 && std::abs(k.at<double>(2, 1)) < 1e-9 &&
            std::abs(k.at<double>(2, 2) - 1) < 1e-9;
    };
    if (result.width < 24 || result.height < 24 || result.width > 8192 || result.height > 8192 ||
        !std::isfinite(result.leftRms + result.rightRms + result.stereoRms) ||
        result.leftRms < 0 || result.rightRms < 0 || result.stereoRms < 0 ||
        (options.mode != "mono_right" && !validCamera(k1, d1)) ||
        (options.mode != "mono_left" && !validCamera(k2, d2)))
        throw std::invalid_argument("YAML camera matrices or dimensions are invalid");
    if (options.mode == "stereo") {
        if (!validMatrix(r, 3, 3) || !validMatrix(t, 3, 1) ||
            !validMatrix(e, 3, 3) || !validMatrix(f, 3, 3) || cv::norm(t) < 1e-6 ||
            std::abs(cv::determinant(r) - 1) > .001 ||
            cv::norm(r.t() * r - cv::Mat::eye(3, 3, CV_64F)) > .001)
            throw std::invalid_argument("YAML stereo extrinsics are invalid");
        // Old YAML may omit rectification; recompute consistently from validated intrinsics.
        cv::stereoRectify(k1, d1, k2, d2, {result.width, result.height},
            r, t, r1, r2, p1, p2, q, cv::CALIB_ZERO_DISPARITY, -1);
        result.baselineMm = cv::norm(t);
    }
    result.leftCameraMatrix = matrix(k1); result.leftDistCoeffs = matrix(d1);
    result.rightCameraMatrix = matrix(k2); result.rightDistCoeffs = matrix(d2);
    result.R = matrix(r); result.T = matrix(t); result.E = matrix(e); result.F = matrix(f);
    result.R1 = matrix(r1); result.R2 = matrix(r2); result.P1 = matrix(p1); result.P2 = matrix(p2); result.Q = matrix(q);
    result.yaml = yaml;
    settings = options;
    K1 = k1; D1 = d1; K2 = k2; D2 = d2; R = r; T = t; E = e; F = f;
    R1 = r1; R2 = r2; P1 = p1; P2 = p2; Q = q;
    report = result;
    return result;
}

StereoFrame Calibrator::corrected() const {
    if (samples.empty() || report.yaml.empty()) return {};
    StereoFrame frame;
    frame.sequence = samples.back().sequence;
    for (const bool right : {false, true}) {
        const auto &image = right ? samples.back().right : samples.back().left;
        if (image.empty()) continue;
        cv::Mat out;
        if (settings.mode == "stereo") {
            cv::Mat mx, my;
            cv::initUndistortRectifyMap(right ? K2 : K1, right ? D2 : D1,
                right ? R2 : R1, right ? P2 : P1, imageSize, CV_32FC1, mx, my);
            cv::remap(image, out, mx, my, cv::INTER_LINEAR);
            for (int row = 1; row < 8; ++row)
                cv::line(out, {0, out.rows * row / 8}, {out.cols - 1, out.rows * row / 8}, {200}, 1);
        } else cv::undistort(image, out, right ? K2 : K1, right ? D2 : D1);
        pixels(out, frame, right && settings.mode == "stereo");
    }
    return frame;
}
}
