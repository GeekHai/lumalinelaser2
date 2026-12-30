#include <LumaSensor.hpp>
#include <cstdlib>
#include <iostream>
#ifdef _WIN32
#include <windows.h>
#endif

/*
示例：连接服务并读取一对图。
按位置传 host、port，可从环境读取令牌。示例不改动相机或电机。
*/

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        // 读取环境变量中的鉴权 token
        const char *token = std::getenv("LUMA_TOKEN");
        // 构造 luma RPC 客户端：
        // 参数1：命令行第1个参数为服务地址，默认 127.0.0.1
        // 参数2：命令行第2个参数为端口，默认 18686
        // 参数3：token，环境变量不存在则传空字符串
        luma::Client sensor(argc > 1 ? argv[1] : "127.0.0.1",
                            argc > 2 ? std::stoi(argv[2]) : 18686, token ? token : "");

        // 调用 RPC 获取传感器当前状态
        auto state = sensor.status();
        luma::Preview snapshot;
        if (state.acquiring) {
            snapshot = sensor.preview();
            state = snapshot.status; // Report the state belonging to this frame.
        }
        std::cout << "rpc=online source=" << state.cameraSource << " device=" << state.device
                  << " state=" << (!state.fault.empty() ? "fault" : state.acquiring ? "acquiring" : "paused")
                  << " sequence=" << state.sequence << " fps=" << state.camera.fps
                  << " exposureUs=" << state.camera.exposureUs << " gainDb=" << state.camera.gainDb
                  << " captureFps=" << state.captureFps << '\n';
        if (!state.fault.empty()) {
            std::cout << "fault=" << state.fault << '\n';
            return 2;
        }
        if (!state.acquiring) return 0;
        // 打印帧序列号、图像分辨率、左右图像字节数、点云点数
        std::cout << "frame=" << snapshot.frame.sequence << " size=" << snapshot.frame.width
                  << "x" << snapshot.frame.height << " left=" << snapshot.frame.left.size()
                  << " right=" << snapshot.frame.right.size() << " points=" << snapshot.cloud.size() << '\n';

        return 0;
    } catch (const std::exception &e) {
        // 捕获 RPC 通信、参数解析等异常，输出错误信息
        std::cerr << "Request failed: " << e.what() << '\n';
        return 1;
    }
}

