#include "devices.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace luma {
namespace {
class Mirror final : public IMotor {
    using Clock = std::chrono::steady_clock;
    MotorConfig settings;
    Clock::time_point epoch;
    bool moving = false;
public:
    std::string source() const override { return "simulator"; }
    std::string mode() const override { return "simulator"; }
    std::string stage() const override { return moving ? "sweeping" : "idle"; }
    bool isConnected() const override { return true; }
    bool isRunning() const override { return moving; }
    bool isScanning() const override { return moving; }
    MotorConfig simConfig() const override { return settings; }
    void configure(MotorConfig c) override { settings = c; epoch = Clock::now(); }
    void configureRs485(const Rs485MotorConfig &) override {
        throw std::invalid_argument("当前电机源为 simulator，请将 config/camera.ini 中 [motor] source 改为 rs485。");
    }
    void connect() override {}
    void disconnect() noexcept override { moving = false; }
    void start() override { epoch = Clock::now(); moving = true; }
    double angleDeg() const override {
        const double seconds = std::chrono::duration<double>(Clock::now() - epoch).count();
        return moving ? settings.amplitudeDeg * std::sin(6.28318530718 * settings.frequencyHz * seconds) : 0;
    }
    void stop() noexcept override { moving = false; }
    void moveTo(double) override {
        throw std::invalid_argument("模拟振镜不支持单点绝对定位，请使用 rs485 电机源。");
    }
    void returnToStartFast() override {
        throw std::invalid_argument("模拟振镜不支持高速回初始位，请使用 rs485 电机源。");
    }
};

class FixedPair final : public IStereoCamera {
    static constexpr int w = 480, h = 288;
    bool active = false;
    double brightness = 1;
    // Static brushed panels with a central groove. Only the projected stripe moves.
    std::vector<std::uint8_t> background[2];
    double groove[2][w]{};
public:
    FixedPair() {
        for (int eye = 0; eye < 2; ++eye) {
            background[eye].resize(w * h);
            std::uint32_t seed = 1107 + eye;
            auto noise = [&] { seed = seed * 1664525u + 1013904223u; return (seed >> 24) / 255. - .5; };
            for (int x = 0; x < w; ++x) {
                const double dx = x - w / 2 + (eye ? 17 : -17);
                groove[eye][x] = std::max(0., 1 - std::abs(dx) / 34.);
                const double grain = noise() * 14;
                for (int y = 0; y < h; ++y) {
                    double base = 72 + 32 * std::cos(dx / 50. + y * .002) + grain + noise() * 19;
                    if (std::abs(dx) < 34) base = (dx < 0 ? 105 : 56) - groove[eye][x] * 38 + noise() * 12;
                    if (std::abs(dx) < 3) base = 11;
                    if (std::abs(dx) == 34) base = 154;
                    background[eye][y*w+x] = static_cast<std::uint8_t>(base);
                }
            }
        }
    }
    void configure(CameraConfig c) override {
        brightness = std::clamp(std::sqrt(c.exposureUs / 4000.) * std::pow(10., (c.gainDb-3)/40.), .15, 2.);
    }
    void start() override { active = true; }
    void stop() noexcept override { active = false; }
    StereoFrame capture(double angle) override {
        if (!active) throw std::logic_error("Camera stopped");
        StereoFrame frame;
        frame.width = w; frame.height = h; frame.angleDeg = angle;
        for (int eye = 0; eye < 2; ++eye) {
            auto &pixels = eye ? frame.right : frame.left;
            pixels.resize(w*h);
            for (int i = 0; i < w*h; ++i)
                pixels[i] = static_cast<std::uint8_t>(std::min(190., background[eye][i] * brightness));
            for (int x = 0; x < w; ++x) {
                const double line = 130 + angle * 5 + groove[eye][x] * 32 + (eye ? -1 : 1) * (x-240) * .018;
                for (int y = int(line)-9; y <= int(line)+9; ++y) {
                    if (y < 0 || y >= h) continue;
                    const double d = y - line;
                    auto &v = pixels[y*w+x];
                    v = static_cast<std::uint8_t>(std::min(255., v + brightness * (225*std::exp(-d*d*.58) + 53*std::exp(-d*d*.045))));
                }
            }
        }
        return frame;
    }
};
}
std::unique_ptr<IStereoCamera> makeSimCamera() {
    return std::make_unique<FixedPair>();
}
std::unique_ptr<IMotor> makeSimMotor() {
    return std::make_unique<Mirror>();
}
}
