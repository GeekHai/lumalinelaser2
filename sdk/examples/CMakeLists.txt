# 指定最低CMake版本要求
cmake_minimum_required(VERSION 3.21)
# 项目名称，使用C++语言
project(LumaCustomer LANGUAGES CXX)

# 生成可执行程序 customer，源码为 main.cpp
add_executable(customer main.cpp)

# 指定该目标使用 C++17 标准
target_compile_features(customer PRIVATE cxx_std_17)
target_compile_options(customer PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)

# 添加头文件搜索路径，引入上层的 include 目录
target_include_directories(customer PRIVATE ../include)

# 链接静态库 LumaClient.lib，以及 Windows 依赖库：网络库ws2_32、加密库crypt32
target_link_libraries(customer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../lib/LumaClient.lib" ws2_32 crypt32)

