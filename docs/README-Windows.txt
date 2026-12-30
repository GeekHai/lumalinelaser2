LumaLineSensor 便携版（Windows 10 / 11 x64）

完整解压后，双击 bin\LumaLineSensor.exe。请保留 bin 下的 DLL 和所有子目录。
程序随附 Qt、OpenCV 和 Visual C++ 运行库。打开界面和使用模拟相机无需安装大恒软件。
Windows N 版或精简系统若提示缺少 MFPlat.dll、MF.dll 或 MFReadWrite.dll，
请在 Windows 可选功能中补齐媒体功能。

相机设置
关闭程序后编辑 bin\config\camera.ini 中 [camera] 下的 source，再重新启动。
source=daheng 使用真实相机。采集需要相应的设备驱动和传输组件。
layout=side_by_side 将一帧 2560x1024 的左右拼接图拆成两幅 1280x1024 图像。
设备不可用时会显示相机故障，主窗口和 RPC 仍可使用。
source=simulator 使用模拟双目图像，无需连接硬件。

二次开发
主程序启动后默认监听本机 127.0.0.1 的 18686 端口，请避免重复启动。
在命令行运行 bin\customer.exe 可查看 RPC 连接和相机状态。
rpc=online 表示已连接服务。state=fault 表示相机异常，请查看下一行的故障信息。
开发示例位于 sdk\examples，离线手册位于 docs\learning\index.html。
