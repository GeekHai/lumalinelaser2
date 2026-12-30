# LumaLineSensor 安装说明

在 Windows 10 或 11 x64 上将 ZIP 全部解压到本地文件夹，关闭正在运行的 LumaLineSensor 和 customer，双击 `Install.bat`。确认安装内容并同意 Windows 管理员权限请求。无需手动输入命令。

含驱动版的 `drivers` 目录中有 Galaxy Runtime SDK 2.6.2611.9241。安装程序根据 `payload` 和 `drivers` 目录判断安装内容，不依赖 `package.json` 的解析。未检测到已安装的 Galaxy SDK 或 Runtime 时，安装程序会调用该组件并等待结束。检测到已有版本则保留原版本，跳过运行库安装。不自动移除现有驱动。检测依据是 Windows 卸载记录，不代表设备已连接或驱动正常。

该版本的运行库安装程序未附带 Authenticode 签名。只使用可信来源的安装包。脚本核对 SHA-256 以检查文件一致性。安装中可能出现系统、设备驱动或厂商提示。若提示重启，请重启后再使用相机。运行库安装日志位于安装账户的 `%TEMP%\Luma-Galaxy-*.log`。

默认安装到 `C:\Program Files\LumaLineSensor`，创建公共桌面和开始菜单快捷方式。升级保留 `bin\config\camera.ini`。

## 卸载

退出 LumaLineSensor 和 customer，双击解压目录或安装目录中的 `Uninstall.bat`，确认卸载并允许 Windows 管理员权限请求。也可以通过 Windows 设置中的“已安装的应用”卸载。

卸载会移除清单中的程序、SDK、手册、快捷方式和系统卸载记录，保留 `bin\config\camera.ini`、用户新增文件、目录、Galaxy Runtime 及相机驱动。原始 ZIP 和解压包会保留。仅使用便携版时没有系统安装记录。

## 开发人员

运行 `Install.bat --check` 可检查包结构和相机安装文件。`Uninstall.bat --check` 只检查安装记录和文件清单。两种检查均无需管理员权限，不会执行安装或卸载。
从项目根目录重新打包时可用以下命令，将路径换成本地实际路径。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File installer\build-package.ps1 -CameraInstaller "D:\packages\Galaxy_Windows_Runtime_CN_32bits-64bits_2.6.2611.9241.exe"
```

生成 `dist\LumaSensor-Setup-x64.zip`。省略 `-CameraInstaller` 可生成只含应用的 `dist\LumaSensor-Installer.zip`。换用其他版本时需重新核对厂商参数、授权和 `galaxy.ps1` 中的文件名和哈希值。对外分发前确认厂商再分发授权。
