#include "devices.hpp"
#include <QCoreApplication>
#include <QLibrary>
#include <algorithm>
#include <stdexcept>

#pragma warning(push)
#pragma warning(disable: 4091 4819 4828)
#include <GxIAPI.h>
#pragma warning(pop)

namespace luma {
namespace {
void check(GX_STATUS status, const char *operation) {
    if (status != GX_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " (GX " + std::to_string(status) + ")");
}

// Only load Galaxy when requested. Keep its ABI declarations in the vendor headers.
class Galaxy {
    QLibrary dll{QCoreApplication::applicationDirPath() + "/GxIAPI.dll"};
    template<class F> F load(const char *name) {
        if (!dll.isLoaded() && !dll.load())
            throw std::runtime_error("无法加载 GxIAPI.dll，请安装大恒 Galaxy x64 运行库及驱动");
        auto fn = dll.resolve(name);
        if (!fn) throw std::runtime_error(std::string("Galaxy SDK 缺少接口 ") + name);
        return reinterpret_cast<F>(fn);
    }
public:
    decltype(&GXInitLib) init = load<decltype(init)>("GXInitLib");
    decltype(&GXCloseLib) close = load<decltype(close)>("GXCloseLib");
    decltype(&GXUpdateDeviceList) scan = load<decltype(scan)>("GXUpdateDeviceList");
    decltype(&GXGetAllDeviceBaseInfo) list = load<decltype(list)>("GXGetAllDeviceBaseInfo");
    decltype(&GXOpenDevice) open = load<decltype(open)>("GXOpenDevice");
    decltype(&GXCloseDevice) release = load<decltype(release)>("GXCloseDevice");
    decltype(&GXSetEnum) setEnum = load<decltype(setEnum)>("GXSetEnum");
    decltype(&GXGetEnum) getEnum = load<decltype(getEnum)>("GXGetEnum");
    decltype(&GXSetFloat) setFloat = load<decltype(setFloat)>("GXSetFloat");
    decltype(&GXSendCommand) command = load<decltype(command)>("GXSendCommand");
    decltype(&GXDQBuf) dequeue = load<decltype(dequeue)>("GXDQBuf");
    decltype(&GXQBuf) requeue = load<decltype(requeue)>("GXQBuf");

    Galaxy() { check(init(), "Galaxy 初始化失败"); }
    ~Galaxy() { close(); }
};

bool bayer8(int64_t format) {
    return format == GX_PIXEL_FORMAT_BAYER_RG8 || format == GX_PIXEL_FORMAT_BAYER_BG8 ||
           format == GX_PIXEL_FORMAT_BAYER_GR8 || format == GX_PIXEL_FORMAT_BAYER_GB8;
}

class Camera {
    Galaxy &gx;
    GX_DEV_HANDLE handle = nullptr;
    bool running = false;
public:
    Camera(Galaxy &api, std::string serial) : gx(api) {
        GX_OPEN_PARAM param{serial.data(), GX_OPEN_SN, GX_ACCESS_CONTROL};
        check(gx.open(&param, &handle), "无法打开大恒相机，请检查设备占用");
    }
    ~Camera() {
        stop();
        gx.release(handle);
    }
    void prepare() {
        check(gx.setEnum(handle, GX_ENUM_TRIGGER_MODE, GX_TRIGGER_MODE_OFF), "关闭触发失败");
        check(gx.setEnum(handle, GX_ENUM_ACQUISITION_MODE, GX_ACQ_MODE_CONTINUOUS), "连续采集设置失败");
        // 尽量固定为手动定时曝光、关闭自动增益并启用硬件帧率控制，避免室内灯光频闪或自动曝光跳变。
        gx.setEnum(handle, GX_ENUM_EXPOSURE_MODE, GX_EXPOSURE_MODE_TIMED);
        gx.setEnum(handle, GX_ENUM_EXPOSURE_AUTO, GX_EXPOSURE_AUTO_OFF);
        gx.setEnum(handle, GX_ENUM_GAIN_AUTO, GX_GAIN_AUTO_OFF);
        gx.setEnum(handle, GX_ENUM_ACQUISITION_FRAME_RATE_MODE, GX_ACQUISITION_FRAME_RATE_MODE_ON);
        gx.setEnum(handle, GX_DS_ENUM_STREAM_BUFFER_HANDLING_MODE,
                   GX_DS_STREAM_BUFFER_HANDLING_MODE_NEWEST_ONLY);
        int64_t format = 0;
        check(gx.getEnum(handle, GX_ENUM_PIXEL_FORMAT, &format), "读取像素格式失败");
        if (format != GX_PIXEL_FORMAT_MONO8 && !bayer8(format))
            check(gx.setEnum(handle, GX_ENUM_PIXEL_FORMAT, GX_PIXEL_FORMAT_MONO8),
                  "请在 GalaxyView 中选择 Mono8 或 Bayer8");
    }
    void configure(CameraConfig c) {
        gx.setEnum(handle, GX_ENUM_EXPOSURE_MODE, GX_EXPOSURE_MODE_TIMED);
        gx.setEnum(handle, GX_ENUM_EXPOSURE_AUTO, GX_EXPOSURE_AUTO_OFF);
        gx.setEnum(handle, GX_ENUM_GAIN_AUTO, GX_GAIN_AUTO_OFF);
        check(gx.setFloat(handle, GX_FLOAT_EXPOSURE_TIME, c.exposureUs), "曝光设置失败");
        check(gx.setFloat(handle, GX_FLOAT_GAIN, c.gainDb), "增益设置失败");
        // 尝试将目标帧率同步到相机硬件（部分型号或夹具可能不支持该节点，忽略非致命返回）。
        gx.setEnum(handle, GX_ENUM_ACQUISITION_FRAME_RATE_MODE, GX_ACQUISITION_FRAME_RATE_MODE_ON);
        gx.setFloat(handle, GX_FLOAT_ACQUISITION_FRAME_RATE, c.fps);
    }
    void start() {
        check(gx.command(handle, GX_COMMAND_ACQUISITION_START), "启动采集失败");
        running = true;
    }
    void stop() noexcept {
        if (running) gx.command(handle, GX_COMMAND_ACQUISITION_STOP);
        running = false;
    }
    void grab(StereoFrame &frame, bool right, bool sideBySide = false) {
        PGX_FRAME_BUFFER buf = nullptr;
        check(gx.dequeue(handle, &buf, 600), "大恒取帧失败，请检查连接或触发模式");
        if (!buf) throw std::runtime_error("大恒返回空缓冲区");
        // Return the SDK buffer even when validation or vector allocation fails.
        struct Lease {
            Galaxy &gx;
            GX_DEV_HANDLE device;
            PGX_FRAME_BUFFER buffer;
            ~Lease() { gx.requeue(device, buffer); }
        } lease{gx, handle, buf};
        const int w = buf->nWidth, h = buf->nHeight;
        if (buf->nStatus != GX_FRAME_STATUS_SUCCESS || !buf->pImgBuf ||
            w < 1 || h < 1 || w > 8192 || h > 8192 || buf->nImgSize < w * h)
            throw std::runtime_error("大恒图像不完整或尺寸异常");
        if (right && (frame.width != w || frame.height != h))
            throw std::runtime_error("左右相机分辨率不一致，请先设置相同的 ROI");
        if (sideBySide && (right || w % 2 != 0))
            throw std::runtime_error("拼接双目图像宽度必须为偶数，且只能配置一台相机");
        const int imageWidth = sideBySide ? w / 2 : w;
        frame.width = imageWidth;
        frame.height = h;
        std::vector<std::uint8_t> image;
        const auto *data = reinterpret_cast<const std::uint8_t *>(buf->pImgBuf);
        if (buf->nPixelFormat == GX_PIXEL_FORMAT_MONO8) {
            image.assign(data, data + w * h);
        } else if (bayer8(buf->nPixelFormat) && w >= 2 && h >= 2) {
            // Average one Bayer cell per pixel for a grayscale preview, not calibration.
            image.resize(w * h);
            for (int y = 0; y < h; ++y) {
                const auto *row = data + std::min(y, h - 2) * w;
                for (int x = 0; x < w; ++x) {
                    const auto *p = row + std::min(x, w - 2);
                    image[y * w + x] = (p[0] + p[1] + p[w] + p[w + 1]) / 4;
                }
            }
        } else throw std::runtime_error("当前仅支持 Mono8 或 Bayer8 预览");
        if (sideBySide) {
            frame.left.resize(std::size_t(imageWidth) * h);
            frame.right.resize(std::size_t(imageWidth) * h);
            for (int y = 0; y < h; ++y) {
                const auto *row = image.data() + std::size_t(y) * w;
                std::copy_n(row, imageWidth, frame.left.data() + std::size_t(y) * imageWidth);
                std::copy_n(row + imageWidth, imageWidth, frame.right.data() + std::size_t(y) * imageWidth);
            }
        } else {
            auto &pixels = right ? frame.right : frame.left;
            pixels = std::move(image);
        }
    }
};

class Daheng final : public IStereoCamera {
    Galaxy gx;
    std::vector<std::unique_ptr<Camera>> cameras;
    bool sideBySide = false;
    CameraConfig settings;
    bool configured = false;
public:
    Daheng(std::string &name, const std::string &left, const std::string &right, const std::string &layout) {
        if (!right.empty() && (left.empty() || left == right))
            throw std::runtime_error("camera.ini: 请设置不同的 leftSerial 和 rightSerial，或仅填写 leftSerial");
        if (layout != "side_by_side" && layout != "separate" && layout != "mono")
            throw std::runtime_error("camera.ini: layout 必须是 side_by_side、separate 或 mono");
        sideBySide = layout == "side_by_side";
        if (sideBySide && !right.empty())
            throw std::runtime_error("camera.ini: side_by_side 布局只能配置一台相机，请清空 rightSerial");
        if (layout == "mono" && !right.empty())
            throw std::runtime_error("camera.ini: mono 布局只能配置一台相机，请清空 rightSerial");
        uint32_t count = 0;
        check(gx.scan(&count, 600), "枚举大恒相机失败");
        if (!count) throw std::runtime_error("未发现大恒相机，请检查 USB、网口及 Galaxy 驱动");
        std::vector<GX_DEVICE_BASE_INFO> info(count);
        size_t bytes = count * sizeof(GX_DEVICE_BASE_INFO);
        check(gx.list(info.data(), &bytes), "读取大恒设备信息失败");
        std::vector<std::string> serials;
        for (auto &item : info) {
            item.szSN[sizeof(item.szSN) - 1] = 0;
            if (*item.szSN) serials.emplace_back(item.szSN);
        }
        std::sort(serials.begin(), serials.end());
        if (!left.empty()) {
            for (const auto &sn : {left, right})
                if (!sn.empty() && std::find(serials.begin(), serials.end(), sn) == serials.end())
                    throw std::runtime_error("未发现配置的大恒相机: " + sn);
            serials = {left};
            if (!right.empty()) serials.push_back(right);
        } else if (count > 2 || serials.size() != count) {
            throw std::runtime_error("请在 camera.ini 中用 leftSerial 和 rightSerial 指定相机");
        }
        if ((sideBySide || layout == "mono") && serials.size() != 1)
            throw std::runtime_error("camera.ini: side_by_side/mono 布局必须只选择一台相机，请设置 leftSerial 并清空 rightSerial");
        name = "Daheng";
        for (const auto &sn : serials) {
            cameras.push_back(std::make_unique<Camera>(gx, sn));
            cameras.back()->prepare();
            name += " " + sn;
        }
    }
    void configure(CameraConfig c) override {
        try {
            for (auto &camera : cameras) camera->configure(c);
        } catch (...) {
            if (configured) {
                for (auto &camera : cameras) camera->configure(settings);
            }
            throw;
        }
        settings = c;
        configured = true;
    }
    void start() override {
        try {
            for (auto &camera : cameras) camera->start();
        } catch (...) {
            stop();
            throw;
        }
    }
    void stop() noexcept override {
        for (auto &camera : cameras) camera->stop();
    }
    StereoFrame capture(double angle) override {
        StereoFrame frame;
        frame.angleDeg = angle;
        cameras.front()->grab(frame, false, sideBySide);
        if (!sideBySide && cameras.size() == 2) cameras.back()->grab(frame, true);
        return frame;
    }
};
}

std::unique_ptr<IStereoCamera> makeDahengCamera(std::string &name, const std::string &left,
                                                const std::string &right, const std::string &layout) {
    return std::make_unique<Daheng>(name, left, right, layout);
}
}
