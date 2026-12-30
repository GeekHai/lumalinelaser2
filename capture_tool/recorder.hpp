#pragma once
#include <LumaSensor.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace luma::capture {

enum class SaveFormat {
    PngFast, // 无损快速 PNG（zlib level 1，兼容性最好且多线程下速度高）
    Bmp,     // 8-bit 灰度无压缩 BMP（极速零压缩落盘，Windows/OpenCV 原生可读）
    Pgm,     // 8-bit 原始二进制 P5 PGM（极简无损裸灰度格式）
};

struct SaveConfig {
    std::string outputDir;          // 根目录（UTF-8）
    bool createSessionFolder = true;// 每次扫描自动建立 scan_YYYYMMDD_HHMMSS 子目录，防止覆盖
    bool separateFolders = true;    // 左右相机分 left/ 与 right/ 子目录保存；关闭时保存在同目录按前缀区分
    std::string leftPrefix = "l";   // 左相机文件前缀（如 l -> l1.png）
    std::string rightPrefix = "r";  // 右相机文件前缀（如 r -> r1.png）
    int startIndex = 1;             // 起始编号（如 1 -> l1, r1, l2, r2）
    int zeroPadWidth = 0;           // 补零位数（0 不补零；4 -> l0001）
    SaveFormat format = SaveFormat::PngFast;
    int maxBufferMB = 2048;         // 内存缓冲上限（MB），吸收高速采图突发流量
    int writerThreads = 0;          // 后台写盘线程数（0=自动 2..4 线程）
};

struct RecorderStats {
    bool recording = false;         // 是否正在接收相机帧入队
    bool flushing = false;          // 扫描已停止但后台线程仍在把内存缓冲区剩余图像落盘
    std::uint64_t capturedFrames = 0;
    std::uint64_t savedFrames = 0;
    std::uint64_t droppedFrames = 0;
    std::uint64_t bufferedFrames = 0;
    std::uint64_t bufferedBytes = 0;
    std::uint64_t maxBufferBytes = 0;
    double writeFps = 0.0;
    std::string activeSessionDir;
    std::string lastError;
};

std::string formatExtension(SaveFormat format);
std::string formatImageFilename(const std::string &prefix, std::uint64_t index,
                                int zeroPadWidth, SaveFormat format);
void validateSaveConfig(const SaveConfig &config);
// 返回示例相对路径（左图, 右图），用于界面实时预览命名规则
std::pair<std::string, std::string> previewRelativePaths(const SaveConfig &config);

/*
工业高速采图异步落盘器：
- 采集线程调用 enqueue() 仅做零拷贝 std::move 入队（微秒级），绝不阻塞相机取图节拍；
- 内存有界缓冲队列吸收采图与磁盘 I/O 速率差，防止 OOM；
- 后台多线程池并行编码并分文件写入左右相机图像；
- 电机扫描结束后调用 finishRecording()，后台线程自动将缓冲区剩余图像全部落盘。
*/
class CaptureRecorder {
public:
    CaptureRecorder();
    ~CaptureRecorder();

    std::string startSession(const SaveConfig &config);
    bool enqueue(StereoFrame frame);
    void finishRecording();
    void waitForFlush();
    RecorderStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
