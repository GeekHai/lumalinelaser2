#pragma once
#include <memory>
#include <string>

/*
封装监听器生命周期，隐藏 HTTP 细节。
Impl 使 main.cpp 无需包含网络库头文件。Server 使用的 Engine 必须活得更久。
*/

namespace luma {
class Engine;
class Server {
public:
    Server(Engine &engine, const std::string &bind, int port, const std::string &token);
    ~Server();
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
