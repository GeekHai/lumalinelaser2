#include "capture_tool/recorder.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

luma::StereoFrame makeTestFrame(int w, int h, std::uint64_t seq, std::uint8_t leftVal, std::uint8_t rightVal) {
    luma::StereoFrame f;
    f.width = w;
    f.height = h;
    f.sequence = seq;
    f.angleDeg = static_cast<double>(seq) * 0.5;
    f.left.assign(static_cast<std::size_t>(w) * h, leftVal);
    f.right.assign(static_cast<std::size_t>(w) * h, rightVal);
    return f;
}

void testNamingAndValidation() {
    using namespace luma::capture;
    SaveConfig cfg;
    cfg.outputDir = "D:/tmp";
    cfg.separateFolders = true;
    cfg.leftPrefix = "l";
    cfg.rightPrefix = "r";
    cfg.startIndex = 1;
    cfg.zeroPadWidth = 0;
    cfg.format = SaveFormat::PngFast;
    auto [l1, r1] = previewRelativePaths(cfg);
    require(l1 == "left/l1.png" && r1 == "right/r1.png", "Separate folder preview mismatch");

    cfg.separateFolders = false;
    cfg.zeroPadWidth = 4;
    cfg.format = SaveFormat::Bmp;
    auto [l2, r2] = previewRelativePaths(cfg);
    require(l2 == "l0001.bmp" && r2 == "r0001.bmp", "Flat padded preview mismatch");

    // 同目录不允许左右前缀相同
    SaveConfig bad = cfg;
    bad.rightPrefix = "l";
    bool threw = false;
    try { validateSaveConfig(bad); } catch (const std::invalid_argument &) { threw = true; }
    require(threw, "Expected invalid_argument for duplicate flat prefixes");
}

void testBurstBmpAndManifest() {
    using namespace luma::capture;
    const auto root = std::filesystem::temp_directory_path() / std::filesystem::u8path("luma_capture_测试_bmp");
    std::filesystem::remove_all(root);

    SaveConfig cfg;
    cfg.outputDir = root.u8string();
    cfg.createSessionFolder = true;
    cfg.separateFolders = true;
    cfg.leftPrefix = "l";
    cfg.rightPrefix = "r";
    cfg.startIndex = 1;
    cfg.zeroPadWidth = 0;
    cfg.format = SaveFormat::Bmp;
    cfg.maxBufferMB = 512;

    CaptureRecorder recorder;
    const std::string sessionDir = recorder.startSession(cfg);
    const int total = 40;
    for (int i = 1; i <= total; ++i) {
        const bool ok = recorder.enqueue(makeTestFrame(1280, 1024, i, static_cast<std::uint8_t>(i * 3),
                                                       static_cast<std::uint8_t>(200 - i)));
        require(ok, "Expected enqueue to succeed within 512 MB RAM buffer");
    }
    recorder.finishRecording();
    recorder.waitForFlush();

    const auto st = recorder.stats();
    require(!st.recording && !st.flushing, "Recorder should be idle after flush");
    require(st.capturedFrames == total && st.savedFrames == total && st.droppedFrames == 0,
            "Burst BMP capture lost frames");
    require(st.lastError.empty(), st.lastError.c_str());

    const auto sessionPath = std::filesystem::u8path(sessionDir);
    const auto left1 = sessionPath / "left" / "l1.bmp";
    const auto right40 = sessionPath / "right" / "r40.bmp";
    require(std::filesystem::exists(left1) && std::filesystem::exists(right40), "Expected BMP files missing");

    // 校验 BMP 可由 OpenCV 无损读回且像素值完全一致
    {
        std::ifstream inL(left1, std::ios::binary);
        std::vector<std::uint8_t> bufL((std::istreambuf_iterator<char>(inL)), std::istreambuf_iterator<char>());
        cv::Mat decodedL = cv::imdecode(bufL, cv::IMREAD_GRAYSCALE);
        require(decodedL.cols == 1280 && decodedL.rows == 1024 && decodedL.at<std::uint8_t>(500, 600) == 3,
                "Decoded left BMP content mismatch");
    }
    {
        std::ifstream inR(right40, std::ios::binary);
        std::vector<std::uint8_t> bufR((std::istreambuf_iterator<char>(inR)), std::istreambuf_iterator<char>());
        cv::Mat decodedR = cv::imdecode(bufR, cv::IMREAD_GRAYSCALE);
        require(decodedR.cols == 1280 && decodedR.rows == 1024 && decodedR.at<std::uint8_t>(500, 600) == 160,
                "Decoded right BMP content mismatch");
    }

    // 校验 frames.csv 行数 = 1 header + 40 rows
    {
        std::ifstream csv(sessionPath / "frames.csv");
        int lines = 0;
        std::string line;
        while (std::getline(csv, line)) if (!line.empty()) ++lines;
        require(lines == total + 1, "Manifest line count mismatch");
    }

    std::filesystem::remove_all(root);
}

void testFlatPngNaming() {
    using namespace luma::capture;
    const auto root = std::filesystem::temp_directory_path() / std::filesystem::u8path("luma_capture_测试_png");
    std::filesystem::remove_all(root);

    SaveConfig cfg;
    cfg.outputDir = root.u8string();
    cfg.createSessionFolder = false;
    cfg.separateFolders = false;
    cfg.leftPrefix = "l";
    cfg.rightPrefix = "r";
    cfg.startIndex = 1;
    cfg.zeroPadWidth = 0;
    cfg.format = SaveFormat::PngFast;
    cfg.maxBufferMB = 256;

    CaptureRecorder recorder;
    recorder.startSession(cfg);
    for (int i = 1; i <= 6; ++i)
        require(recorder.enqueue(makeTestFrame(320, 240, i, 50, 150)), "PNG enqueue failed");
    recorder.finishRecording();
    recorder.waitForFlush();

    const auto st = recorder.stats();
    require(st.savedFrames == 6 && st.droppedFrames == 0 && st.lastError.empty(), "Flat PNG save failed");
    require(std::filesystem::exists(root / "l1.png") && std::filesystem::exists(root / "r1.png") &&
            std::filesystem::exists(root / "l6.png") && std::filesystem::exists(root / "r6.png"),
            "Flat l1/r1..l6/r6 PNG files missing");

    std::filesystem::remove_all(root);
}
}

int main() {
    try {
        testNamingAndValidation();
        testBurstBmpAndManifest();
        testFlatPngNaming();
        std::cout << "PASS: CaptureRecorder naming, RAM burst buffer, parallel BMP/PNG flush, and UTF-8 paths verified\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
