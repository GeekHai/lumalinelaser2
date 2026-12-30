#pragma once
#include <LumaSensor.hpp>
#include <memory>
#include <string>
#include <vector>

namespace luma {
class ICenterlineExtractor;

/*
独立中心线提取与三维重建后台线程服务。
Engine 设备线程只做非阻塞入队（enqueueFrame），所有极线校正、中心线提取、
同行匹配与 Q 矩阵三角测量均在专用算法工作线程中串行执行，避免阻塞 90 FPS 采图节拍。
*/
class ReconstructionService {
public:
    ReconstructionService();
    explicit ReconstructionService(std::unique_ptr<ICenterlineExtractor> extractor);
    ~ReconstructionService();

    bool hasCalibration() const;
    void loadCalibration(const CalibrationResult &calibration);
    void loadCalibrationYaml(const std::string &yaml);

    std::vector<CenterlineAlgorithmInfo> listAlgorithms() const;
    void configureCenterline(const CenterlineConfig &config);
    void setExtractor(std::unique_ptr<ICenterlineExtractor> extractor);

    void beginSession();
    void enqueueFrame(StereoFrame frame);
    void finishSession();
    void clearCloud();

    ReconstructionState status() const;
    Cloud previewCloud() const;
    Cloud fullCloud() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
