# 要求 CMake 最低版本
cmake_minimum_required(VERSION 3.21)
# 项目名称、版本、编程语言
project(LumaLineSensor VERSION 0.1 LANGUAGES CXX)

# 指定 C++17 标准，并且强制要求编译器支持
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    # Qt Creator and VsDevCmd may choose different locales; Ninja must parse the same prefix.
    get_filename_component(_luma_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    if(EXISTS "${_luma_compiler_dir}/1033/clui.dll")
        set(_luma_compiler_language 1033)
        set(CMAKE_CL_SHOWINCLUDES_PREFIX "Note: including file: ")
    elseif(EXISTS "${_luma_compiler_dir}/2052/clui.dll")
        set(_luma_compiler_language 2052)
        set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")
    endif()
    if(_luma_compiler_language)
        set(CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "${CMAKE_CL_SHOWINCLUDES_PREFIX}")
        list(PREPEND CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_COMMAND}" -E env
            "VSLANG=${_luma_compiler_language}" cmd /d /c "${CMAKE_CURRENT_SOURCE_DIR}/cmake/msvc_utf8.cmd")
    endif()
endif()

# MSVC 编译参数
# /utf-8：源码按 UTF-8 解析，解决中文乱码
# /bigobj：模板多、头文件量大时，避免目标文件 section 超限报错
# /MP：开启多进程并行编译，加快编译速度
add_compile_options(/utf-8 /bigobj /MP)
# 宏定义：NOMINMAX 防止 windows.h 定义 min/max 宏和标准库冲突
# WIN32_LEAN_AND_MEAN：精简 windows.h，减少多余头文件引入
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)

# 追加 Qt 搜索路径，告诉 CMake 去哪里找 Qt5
list(APPEND CMAKE_PREFIX_PATH "E:/software/qt/qt/5.15.0/msvc2019_64")
# 查找 Qt5，必须找到指定组件
find_package(Qt5 5.15 REQUIRED COMPONENTS Widgets Concurrent Svg SerialPort)
if(NOT OpenCV_DIR AND EXISTS "E:/software/OPENCV-4.10.0/opencv/build/OpenCVConfig.cmake")
    set(OpenCV_DIR "E:/software/OPENCV-4.10.0/opencv/build" CACHE PATH "OpenCV CMake package")
endif()
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d features2d)

# 依赖随工程保存，避免旧构建目录缓存的外部绝对路径
set(JSON_RPC_CXX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/json-rpc-cxx-master")
set(DAHENG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/daheng")
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
set(AUBO_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/aubo_sdk")
set(AUBO_SDK_LIB "$<IF:$<CONFIG:Debug>,${AUBO_SDK_ROOT}/lib/aubo_sdkd.lib,${AUBO_SDK_ROOT}/lib/aubo_sdk.lib>")
set(AUBO_SDK_DLL "$<IF:$<CONFIG:Debug>,${AUBO_SDK_ROOT}/lib/aubo_sdkd.dll,${AUBO_SDK_ROOT}/lib/aubo_sdk.dll>")
set(LUMA_MODEL_FILE "${CMAKE_CURRENT_SOURCE_DIR}/models/laser_repunet_dyn_640x512.onnx")
set(LUMA_MODEL_FILE_V11 "${CMAKE_CURRENT_SOURCE_DIR}/models/laser_repunet_v11_dyn_640x512.onnx")
set(ONNXRUNTIME_RUNTIME_DLLS
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll"
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_cuda.dll")
# 强制关闭 json-rpc-cxx 自带测试和示例，不编译无关代码
set(COMPILE_TESTS OFF CACHE BOOL "" FORCE)
set(COMPILE_EXAMPLES OFF CACHE BOOL "" FORCE)
# 引入子项目，EXCLUDE_FROM_ALL：不会默认构建子项目目标，被依赖时才构建
add_subdirectory("${JSON_RPC_CXX_ROOT}" upstream EXCLUDE_FROM_ALL)

# INTERFACE 接口库：没有源码，只打包头文件路径和链接依赖
add_library(transport INTERFACE)
# 把 vendor 目录加入头文件搜索路径（内含 cpp-httplib、nlohmann json）
target_include_directories(transport INTERFACE "${JSON_RPC_CXX_ROOT}/vendor")
# 链接 json-rpc-cxx 本身 + Windows 网络库 ws2_32
target_link_libraries(transport INTERFACE json-rpc-cxx ws2_32)

# 静态库 LumaClient：对外 SDK，RPC 客户端
add_library(LumaClient STATIC sdk/client.cpp sdk/include/LumaSensor.hpp sdk/include/LumaCalibration.hpp
    sdk/include/LumaHandEye.hpp sdk/include/LumaMotor.hpp sdk/include/LumaReconstruction.hpp rpc/wire.hpp)
# PUBLIC：依赖这个库的目标自动继承 sdk/include 头文件路径
target_include_directories(LumaClient PUBLIC sdk/include)
# PRIVATE 内部依赖：传输层 + Windows 加密库
target_link_libraries(LumaClient PRIVATE transport crypt32)

# SDK 示例也作为主工程目标，供 Qt Creator 直接构建和运行。
add_executable(customer sdk/examples/main.cpp)
target_link_libraries(customer PRIVATE LumaClient)

# 静态库 SensorCalibration：单目/双目相机标定算法与异步服务
add_library(SensorCalibration STATIC core/calibration/calibrator.cpp core/calibration/calibrator.hpp
    core/calibration/service.cpp core/calibration/service.hpp)
target_include_directories(SensorCalibration PUBLIC sdk/include PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(SensorCalibration PUBLIC Qt5::Core PRIVATE ${OpenCV_LIBS})

# 静态库 SensorHandEye：AUBO ARCS 机械臂适配、标准 OpenCV 棋盘格手眼标定与双模式验证服务
add_library(SensorHandEye STATIC
    core/robot/aubo_client.cpp core/robot/aubo_client.hpp
    core/handeye/hand_eye_calibrator.cpp core/handeye/hand_eye_calibrator.hpp
    core/handeye/service.cpp core/handeye/service.hpp)
target_include_directories(SensorHandEye PUBLIC sdk/include
    PRIVATE ${OpenCV_INCLUDE_DIRS} "${AUBO_SDK_ROOT}/include")
target_link_libraries(SensorHandEye PUBLIC Qt5::Core
    PRIVATE SensorCalibration ${OpenCV_LIBS} "${AUBO_SDK_LIB}")

# 静态库 SensorReconstruction：解耦中心线提取算法、双目三角测量与后台重建线程
add_library(SensorReconstruction STATIC
    core/reconstruction/centerline.cpp core/reconstruction/centerline_v4.cpp
    core/reconstruction/centerline_v5.cpp core/reconstruction/centerline_v6.cpp
    core/reconstruction/centerline_v7.cpp core/reconstruction/centerline_v8.cpp
    core/reconstruction/centerline_v9.cpp core/reconstruction/centerline_v10.cpp
    core/reconstruction/centerline_v11.cpp core/reconstruction/centerline_v12.cpp
    core/reconstruction/ort_runtime.hpp
    core/reconstruction/centerline.hpp
    core/reconstruction/reconstructor.cpp core/reconstruction/reconstructor.hpp
    core/reconstruction/service.cpp core/reconstruction/service.hpp)
target_include_directories(SensorReconstruction PUBLIC sdk/include
    PRIVATE ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_ROOT}/include")
target_compile_definitions(SensorReconstruction
    PRIVATE "LUMA_DEFAULT_MODEL_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/models\"")
target_link_libraries(SensorReconstruction PUBLIC Qt5::Core
    PRIVATE SensorCalibration ${OpenCV_LIBS} "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")

# 静态库 SensorCore：传感器业务核心、仿真、相机与 RS485 电机设备逻辑
add_library(SensorCore STATIC core/engine.cpp core/simulator.cpp core/daheng.cpp
    core/motor/rs485.cpp core/motor/rs485.hpp core/devices.hpp core/engine.hpp)
target_include_directories(SensorCore PUBLIC sdk/include PRIVATE "${DAHENG_ROOT}/include" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(SensorCore PUBLIC Qt5::Core PRIVATE Qt5::SerialPort SensorReconstruction)

# 查找 OpenCV imgcodecs 供专用高速采图工具（LumaCaptureTool）PNG 编码使用
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d features2d imgcodecs)

# 静态库 SensorRpc：RPC 服务端，把核心逻辑暴露成 jsonrpc 接口
add_library(SensorRpc STATIC rpc/server.cpp rpc/server.hpp)
target_link_libraries(SensorRpc PRIVATE SensorCore SensorCalibration SensorHandEye SensorReconstruction transport)

# 编译 Qt 资源文件（图标等资源）
qt5_add_resources(icons ui/icons.qrc)
# WIN32：Windows 窗口程序，默认不弹出控制台黑窗口
add_executable(LumaLineSensor WIN32 main.cpp ui/window.cpp ui/window.hpp ui/window.ui ui/views.cpp ui/views.hpp ${icons})
target_sources(LumaLineSensor PRIVATE ui/calibration_dialog.cpp ui/calibration_dialog.hpp ui/calibration_dialog.ui
    ui/handeye_dialog.cpp ui/handeye_dialog.hpp ui/handeye_dialog.ui
    ui/motor_dialog.cpp ui/motor_dialog.hpp ui/motor_dialog.ui)
# 用 Qt 的 uic 编译 Designer 表单，生成的 ui_window.h 需要引用提升控件的 views.hpp
set_target_properties(LumaLineSensor PROPERTIES AUTOUIC ON)
target_include_directories(LumaLineSensor PRIVATE ui)
# 主程序链接业务库和 Qt 模块
target_link_libraries(LumaLineSensor PRIVATE SensorRpc SensorCore LumaClient Qt5::Widgets Qt5::Concurrent Qt5::Svg)
add_custom_command(TARGET LumaLineSensor POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:opencv_world>" "${AUBO_SDK_DLL}"
        "$<TARGET_FILE_DIR:LumaLineSensor>" VERBATIM)
add_custom_command(TARGET LumaLineSensor POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${ONNXRUNTIME_RUNTIME_DLLS}
        "$<TARGET_FILE_DIR:LumaLineSensor>"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:LumaLineSensor>/models"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${LUMA_MODEL_FILE}" "${LUMA_MODEL_FILE_V11}"
        "$<TARGET_FILE_DIR:LumaLineSensor>/models"
    VERBATIM)
install(FILES "$<TARGET_FILE:opencv_world>" "${AUBO_SDK_ROOT}/lib/aubo_sdk.dll" DESTINATION bin)
install(FILES ${ONNXRUNTIME_RUNTIME_DLLS} DESTINATION bin)
install(FILES "${LUMA_MODEL_FILE}" "${LUMA_MODEL_FILE_V11}" DESTINATION bin/models)
target_sources(LumaLineSensor PRIVATE config/camera.ini)
add_custom_command(TARGET LumaLineSensor POST_BUILD
    COMMAND "${CMAKE_COMMAND}" "-Dcamera_dir=$<TARGET_FILE_DIR:LumaLineSensor>/config"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/config/deploy.cmake" VERBATIM)
install(CODE "set(camera_dir \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/config\")
    include(\"${CMAKE_CURRENT_SOURCE_DIR}/config/deploy.cmake\")")

# 大恒 SDK 的头文件是 GBK。运行时按需加载 DLL，未安装 Galaxy 驱动也能使用模拟相机。
file(GLOB DAHENG_RUNTIME_DLLS CONFIGURE_DEPENDS "${DAHENG_ROOT}/bin/x64/*.dll")
if(MSVC)
    # Galaxy ships an older VC runtime. Use the compiler's matching set for the entire process.
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    include(InstallRequiredSystemLibraries)
    foreach(runtime IN LISTS CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
        get_filename_component(runtime_name "${runtime}" NAME)
        list(REMOVE_ITEM DAHENG_RUNTIME_DLLS "${DAHENG_ROOT}/bin/x64/${runtime_name}")
    endforeach()
    foreach(required IN ITEMS msvcp140.dll msvcp140_1.dll vcruntime140.dll vcruntime140_1.dll concrt140.dll)
        if(NOT "${MSVC_CRT_DIR}/${required}" IN_LIST CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
            install(CODE "message(FATAL_ERROR \"Missing x64 MSVC redistributable: ${required}. Check MSVC_REDIST_DIR.\")")
        endif()
    endforeach()
endif()
add_custom_command(TARGET LumaLineSensor POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DAHENG_RUNTIME_DLLS} ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}
        "$<TARGET_FILE_DIR:LumaLineSensor>"
    VERBATIM)
install(FILES ${DAHENG_RUNTIME_DLLS} ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION bin)

# 仅供显式构建的集成测试使用，不替换主程序旁的真实 DLL。
add_library(GalaxyFixture SHARED EXCLUDE_FROM_ALL tests/galaxy_fixture.cpp)
target_include_directories(GalaxyFixture PRIVATE "${DAHENG_ROOT}/include")
set_target_properties(GalaxyFixture PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/fixtures")
add_executable(CalibrationUiTest EXCLUDE_FROM_ALL tests/calibration_ui.cpp
    ui/window.cpp ui/window.hpp ui/window.ui ui/views.cpp ui/views.hpp
    ui/calibration_dialog.cpp ui/calibration_dialog.hpp ui/calibration_dialog.ui
    ui/handeye_dialog.cpp ui/handeye_dialog.hpp ui/handeye_dialog.ui
    ui/motor_dialog.cpp ui/motor_dialog.hpp ui/motor_dialog.ui ${icons})
set_target_properties(CalibrationUiTest PROPERTIES AUTOUIC ON)
target_include_directories(CalibrationUiTest PRIVATE ui)
target_link_libraries(CalibrationUiTest PRIVATE LumaClient Qt5::Widgets Qt5::Concurrent Qt5::Svg)

add_executable(HandEyeTest EXCLUDE_FROM_ALL tests/hand_eye_test.cpp)
target_include_directories(HandEyeTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(HandEyeTest PRIVATE SensorHandEye SensorCalibration ${OpenCV_LIBS})
add_custom_command(TARGET HandEyeTest POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:opencv_world>" "${AUBO_SDK_DLL}"
        "$<TARGET_FILE_DIR:HandEyeTest>" VERBATIM)

add_executable(MotorProtocolTest EXCLUDE_FROM_ALL tests/motor_test.cpp)
target_include_directories(MotorProtocolTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(MotorProtocolTest PRIVATE SensorCore Qt5::Core)

add_executable(ReconstructionTest EXCLUDE_FROM_ALL tests/reconstruction_test.cpp)
target_include_directories(ReconstructionTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${JSON_RPC_CXX_ROOT}/vendor" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ReconstructionTest PRIVATE SensorReconstruction SensorCalibration LumaClient ${OpenCV_LIBS})
add_custom_command(TARGET ReconstructionTest POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:opencv_world>" ${ONNXRUNTIME_RUNTIME_DLLS}
        "$<TARGET_FILE_DIR:ReconstructionTest>"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:ReconstructionTest>/models"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${LUMA_MODEL_FILE}" "${LUMA_MODEL_FILE_V11}"
        "$<TARGET_FILE_DIR:ReconstructionTest>/models"
    VERBATIM)

# 专用双目高速采图软件（进程内直连 SensorCore，内存高速缓冲 + 多线程并行落盘）
add_executable(LumaCaptureTool WIN32
    capture_tool/main.cpp
    capture_tool/recorder.cpp capture_tool/recorder.hpp
    capture_tool/session.cpp capture_tool/session.hpp
    capture_tool/capture_window.cpp capture_tool/capture_window.hpp capture_tool/capture_window.ui
    capture_tool/capture_motor_dialog.cpp capture_tool/capture_motor_dialog.hpp
    ui/motor_dialog.ui
    ui/views.cpp ui/views.hpp ${icons})
set_target_properties(LumaCaptureTool PROPERTIES
    AUTOUIC ON
    AUTOUIC_SEARCH_PATHS "${CMAKE_CURRENT_SOURCE_DIR}/capture_tool;${CMAKE_CURRENT_SOURCE_DIR}/ui")
target_include_directories(LumaCaptureTool PRIVATE capture_tool ui ${OpenCV_INCLUDE_DIRS})
target_link_libraries(LumaCaptureTool PRIVATE SensorCore ${OpenCV_LIBS} Qt5::Widgets Qt5::Svg Qt5::Core)

add_executable(CaptureRecorderTest EXCLUDE_FROM_ALL tests/capture_recorder_test.cpp
    capture_tool/recorder.cpp capture_tool/recorder.hpp)
target_include_directories(CaptureRecorderTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(CaptureRecorderTest PRIVATE SensorCore ${OpenCV_LIBS})

# 构建后自动复制 Qt 运行库 dll 到 exe 同级目录；install 打包时一并复制
foreach(module IN ITEMS Core Gui Widgets Concurrent Svg SerialPort)
    add_custom_command(TARGET LumaLineSensor POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:Qt5::${module}>" "$<TARGET_FILE_DIR:LumaLineSensor>" VERBATIM)
    install(FILES "$<TARGET_FILE:Qt5::${module}>" DESTINATION bin)
endforeach()

# 复制 Qt Windows 平台插件，必须放在 platforms 子目录，否则 GUI 无法启动
add_custom_command(TARGET LumaLineSensor POST_BUILD COMMAND ${CMAKE_COMMAND} -E make_directory
    "$<TARGET_FILE_DIR:LumaLineSensor>/platforms" COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "$<TARGET_FILE:Qt5::QWindowsIntegrationPlugin>" "$<TARGET_FILE_DIR:LumaLineSensor>/platforms" VERBATIM)
install(FILES "$<TARGET_FILE:Qt5::QWindowsIntegrationPlugin>" DESTINATION bin/platforms)
install(FILES config/qt.conf DESTINATION bin)
install(FILES docs/README-Windows.txt DESTINATION .)

# install 安装规则：可执行程序放到 bin，静态库 lib 放到 sdk/lib；同时打包 sdk 头文件、示例
install(TARGETS LumaLineSensor LumaCaptureTool customer LumaClient RUNTIME DESTINATION bin ARCHIVE DESTINATION sdk/lib)
install(DIRECTORY sdk/include sdk/examples DESTINATION sdk)

# 自定义目标 learning：执行外部 cmake 脚本生成学习文档；主程序构建前自动执行
add_custom_target(learning ALL
    COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/docs/learning/sources.cmake"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" VERBATIM)
add_dependencies(LumaLineSensor learning)
# 把生成好的网页文档安装到目标目录
install(FILES docs/learning/index.html "${CMAKE_CURRENT_BINARY_DIR}/sources.js" DESTINATION docs/learning)

# 收集各个开源组件 LICENSE，统一放到 licenses 目录，满足开源合规
install(FILES ui/icons/LICENSE DESTINATION licenses RENAME lucide.txt)
install(FILES "${JSON_RPC_CXX_ROOT}/LICENSE" DESTINATION licenses RENAME json-rpc-cxx.txt)
find_file(LUMA_OPENCV_LICENSE NAMES LICENSE LICENSE.txt
    PATHS "${OpenCV_DIR}" "${OpenCV_DIR}/.." NO_DEFAULT_PATH NO_CACHE REQUIRED)
install(FILES "${LUMA_OPENCV_LICENSE}" DESTINATION licenses RENAME opencv.txt)
install(FILES "${JSON_RPC_CXX_ROOT}/vendor/cpp-httplib/LICENSE" DESTINATION licenses RENAME cpp-httplib.txt)
if(EXISTS "${ONNXRUNTIME_ROOT}/LICENSE")
    install(FILES "${ONNXRUNTIME_ROOT}/LICENSE" DESTINATION licenses RENAME onnxruntime.txt)
endif()
# 读取 nlohmann json 头部版权通知，生成 txt 再安装
file(STRINGS "${JSON_RPC_CXX_ROOT}/vendor/nlohmann/json.hpp" notice LIMIT_COUNT 29)
string(REPLACE ";" "\n" notice "${notice}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/nlohmann.txt" "${notice}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/nlohmann.txt" DESTINATION licenses)
