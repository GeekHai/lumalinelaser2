// Test double for the small subset of the Galaxy C ABI used by the adapter.
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#pragma warning(push)
#pragma warning(disable: 4091 4819 4828)
#include <GxIAPI.h>
#pragma warning(pop)

namespace {
struct Device {
    GX_FRAME_BUFFER frame{};
    unsigned char pixels[2560 * 1024]{};
    std::vector<unsigned char> board;
    bool active = false;
    bool borrowed = false;
    int grabs = 0;
};
Device devices[2];
bool mode(const char *name) {
    const auto *value = std::getenv("LUMA_FIXTURE");
    return value && std::strcmp(value, name) == 0;
}
}

#define EXPORT GX_API
EXPORT GXInitLib() { return 0; }
EXPORT GXCloseLib() { return 0; }
EXPORT GXUpdateDeviceList(uint32_t *count, uint32_t) {
    *count = mode("empty") ? 0 : mode("mono") || mode("packed") ? 1 : 2;
    return 0;
}
EXPORT GXGetAllDeviceBaseInfo(GX_DEVICE_BASE_INFO *info, size_t *size) {
    const auto n = *size / sizeof(*info);
    for (size_t i = 0; i < n; ++i) strcpy_s(info[i].szSN, i == n - 1 ? "TEST-A" : "TEST-B");
    return 0;
}
EXPORT GXOpenDevice(GX_OPEN_PARAM *param, GX_DEV_HANDLE *out) {
    if (param->openMode != GX_OPEN_SN) return GX_STATUS_INVALID_PARAMETER;
    *out = &devices[std::strcmp(param->pszContent, "TEST-A") == 0 ? 0 : 1];
    return 0;
}
EXPORT GXCloseDevice(GX_DEV_HANDLE) { return 0; }
EXPORT GXGetEnum(GX_DEV_HANDLE, GX_FEATURE_ID_CMD, int64_t *v) { *v = GX_PIXEL_FORMAT_MONO8; return 0; }
EXPORT GXSetEnum(GX_DEV_HANDLE, GX_FEATURE_ID_CMD, int64_t) { return 0; }
EXPORT GXSetFloat(GX_DEV_HANDLE, GX_FEATURE_ID_CMD, double) { return 0; }
EXPORT GXSendCommand(GX_DEV_HANDLE h, GX_FEATURE_ID_CMD cmd) {
    static_cast<Device *>(h)->active = cmd == GX_COMMAND_ACQUISITION_START;
    return 0;
}
EXPORT GXDQBuf(GX_DEV_HANDLE h, PGX_FRAME_BUFFER *out, uint32_t) {
    auto &d = *static_cast<Device *>(h);
    if (!d.active || d.borrowed) return GX_STATUS_ERROR;
    if (++d.grabs > 2 && mode("disconnect")) return GX_STATUS_OFFLINE;
    const bool right = h == &devices[1];
    auto &f = d.frame;
    if (mode("calibration")) {
        const auto *root = std::getenv("LUMA_CALIBRATION_DIR");
        if (!root) return GX_STATUS_ERROR;
        int index = 0;
        std::ifstream(std::string(root) + "/control.txt") >> index;
        std::ifstream file(std::string(root) + "/" + (right ? "right" : "left") +
            std::to_string(index) + ".pgm", std::ios::binary);
        std::string magic;
        int width = 0, height = 0, limit = 0;
        file >> magic >> width >> height >> limit;
        if (!file || magic != "P5" || width != 640 || height != 480 || limit != 255)
            return GX_STATUS_ERROR;
        file.get();
        d.board.resize(width * height);
        file.read(reinterpret_cast<char *>(d.board.data()), d.board.size());
        if (!file) return GX_STATUS_ERROR;
        f.nWidth = width; f.nHeight = height; f.nImgSize = int(d.board.size());
        f.nPixelFormat = GX_PIXEL_FORMAT_MONO8;
        f.pImgBuf = reinterpret_cast<uint64_t>(d.board.data());
        *out = &f; d.borrowed = true;
        return 0;
    }
    const bool packed = mode("packed");
    f.nWidth = packed ? 2560 : mode("mismatch") && right ? 300 : 320;
    f.nHeight = packed ? 1024 : 240;
    f.nImgSize = f.nWidth * f.nHeight;
    f.nPixelFormat = right ? GX_PIXEL_FORMAT_BAYER_RG8 : GX_PIXEL_FORMAT_MONO8;
    f.pImgBuf = reinterpret_cast<uint64_t>(d.pixels);
    for (int i = 0; i < f.nImgSize; ++i)
        d.pixels[i] = packed ? (i % 2560 < 1280 ? 40 : 200)
            : (i % 320 / 40 + i / 320 / 40) % 2 ? 120 : right ? 200 : 40;
    *out = &f;
    d.borrowed = true;
    return 0;
}
EXPORT GXQBuf(GX_DEV_HANDLE h, PGX_FRAME_BUFFER) {
    auto &d = *static_cast<Device *>(h);
    d.borrowed = false;
    std::memset(d.pixels, 0, sizeof(d.pixels));
    return 0;
}
