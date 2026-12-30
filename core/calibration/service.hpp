#pragma once
#include <LumaSensor.hpp>
#include <functional>
#include <memory>

namespace luma {
// One shared calibration session per server. Long jobs run on a dedicated worker.
class CalibrationService {
public:
    using StereoReadyCallback = std::function<void(const CalibrationResult &)>;
    explicit CalibrationService(StereoReadyCallback onStereoReady = {});
    ~CalibrationService();
    void configure(CalibrationOptions options);
    void capture(Preview snapshot);
    void removeLast();
    void clear();
    void run();
    void importYaml(std::string yaml);
    CalibrationState status() const;
    Preview preview() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
