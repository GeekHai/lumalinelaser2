#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$InstallRoot = "$env:ProgramFiles\LumaLineSensor",
    [string]$CameraInstaller,
    [switch]$FromPackage,
    [switch]$SkipCameraDriver,
    [switch]$NoLaunch,
    [switch]$CheckOnly,
    [switch]$Elevated
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\galaxy.ps1"
if (![Environment]::Is64BitProcess) { throw '请使用 64 位 Windows PowerShell。' }
$InstallRoot = [IO.Path]::GetFullPath($InstallRoot).TrimEnd('\')
if ((Split-Path -Leaf $InstallRoot) -ne 'LumaLineSensor') { throw '安装目录名必须是 LumaLineSensor。' }
$source = Join-Path $PSScriptRoot 'payload'
if ($FromPackage) {
    if (!(Test-Path -LiteralPath "$source\bin\LumaLineSensor.exe" -PathType Leaf)) {
        throw '安装包不完整，请解压全部文件后重新运行 Install.bat。'
    }
    $bundledDriver = "$PSScriptRoot\drivers\$GalaxyFileName"
    if (Test-Path -LiteralPath $bundledDriver -PathType Leaf) {
        $CameraInstaller = $bundledDriver
    }
} elseif (!(Test-Path -LiteralPath $source)) {
    $source = (Resolve-Path -LiteralPath "$PSScriptRoot\..\dist").Path
}
if ($SkipCameraDriver) { $CameraInstaller = $null }
foreach ($name in 'bin\LumaLineSensor.exe','bin\config\camera.ini','bin\platforms\qwindows.dll','bin\customer.exe') {
    if (!(Test-Path -LiteralPath "$source\$name" -PathType Leaf)) { throw "文件缺失，请完整解压安装包。$name" }
}
if ($CameraInstaller) {
    $CameraInstaller = (Resolve-Path -LiteralPath $CameraInstaller).Path
    Assert-GalaxyRuntime $CameraInstaller
    $existing = Get-GalaxyInstallation
    if ($existing) { Write-Host "保留已有的 $existing，跳过相机运行库安装。" }
}
if ($CheckOnly) {
    Write-Host "Package OK. Source: $source"
    Write-Host "Camera installer: $CameraInstaller"
    exit 0
}

$principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
$admin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (!$Elevated) {
    Add-Type -AssemblyName System.Windows.Forms
    $info = "将安装 LumaLineSensor 并创建快捷方式。`r`n安装位置为 $InstallRoot"
    if ($CameraInstaller) {
        if ($existing) { $info += "`r`n已检测到 $existing，将保留现有相机组件。" }
        else { $info += "`r`n同时安装 Galaxy Runtime 2.6.2611.9241 及相机驱动。`r`n该运行库安装程序未签名，请确认安装包来源可信。" }
    }
    if ([Windows.Forms.MessageBox]::Show($info, 'LumaLineSensor 安装', 'OKCancel', 'Information') -ne 'OK') { exit 1223 }
    if (!$admin) {
        $options = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Elevated -InstallRoot `"$InstallRoot`""
        if ($FromPackage) { $options += ' -FromPackage' }
        elseif ($CameraInstaller) { $options += " -CameraInstaller `"$CameraInstaller`"" }
        if ($SkipCameraDriver) { $options += ' -SkipCameraDriver' }
        if ($NoLaunch) { $options += ' -NoLaunch' }
        $child = Start-Process -FilePath "$PSHOME\powershell.exe" -Verb RunAs -ArgumentList $options -Wait -PassThru
        if ($child.ExitCode -eq 0 -and !$NoLaunch) {
            Start-Process -FilePath "$InstallRoot\bin\LumaLineSensor.exe" -WorkingDirectory "$InstallRoot\bin"
        }
        exit $child.ExitCode
    }
}
if (!$admin) { throw '安装需要管理员权限。' }
if (Get-Process -Name LumaLineSensor,customer -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$InstallRoot\bin\*" }) {
    throw '请先关闭正在运行的 LumaLineSensor 和 customer，再重新安装。'
}
$result = 0
if ($CameraInstaller) { $result = Install-GalaxyRuntime $CameraInstaller }

Write-Host '正在安装 LumaLineSensor ...'
$owned = foreach ($part in 'bin','docs','licenses','sdk','README-Windows.txt') {
    foreach ($file in Get-ChildItem -LiteralPath "$source\$part" -File -Recurse) {
        $relative = $file.FullName.Substring($source.Length + 1)
        $target = Join-Path $InstallRoot $relative
        $isConfig = $relative -eq 'bin\config\camera.ini'
        if ($isConfig -and (Test-Path -LiteralPath $target)) { continue }
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target))
        Copy-Item -LiteralPath $file.FullName -Destination $target -Force
        if (!$isConfig) { $relative }
    }
}
Copy-Item -LiteralPath "$PSScriptRoot\Uninstall.bat" -Destination "$InstallRoot\Uninstall.bat" -Force
$owned += 'Uninstall.bat'
Set-Content -LiteralPath "$InstallRoot\installed-files.txt" -Value $owned -Encoding UTF8
$uninstall = "$InstallRoot\Uninstall-LumaLineSensor.ps1"
Copy-Item -LiteralPath "$PSScriptRoot\uninstall.ps1" -Destination $uninstall -Force
$key = 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LumaLineSensor'
New-Item -Path $key -Force | Out-Null
$values = @{
    DisplayName='LumaLineSensor'
    Publisher='Luma'
    DisplayVersion='0.1.0'
    InstallLocation=$InstallRoot
    UninstallString="`"$PSHOME\powershell.exe`" -NoProfile -ExecutionPolicy Bypass -File `"$uninstall`""
}
foreach ($item in $values.GetEnumerator()) {
    New-ItemProperty -Path $key -Name $item.Key -Value $item.Value -PropertyType String -Force | Out-Null
}
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'CommonDesktopDirectory','CommonPrograms') {
    $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($folder)) 'LumaLineSensor.lnk'))
    $link.TargetPath = "$InstallRoot\bin\LumaLineSensor.exe"
    $link.WorkingDirectory = "$InstallRoot\bin"
    $link.Save()
}
Write-Host 'LumaLineSensor 安装完成。'
if ($result -eq 0 -and !$NoLaunch -and !$Elevated) {
    Start-Process -FilePath "$InstallRoot\bin\LumaLineSensor.exe" -WorkingDirectory "$InstallRoot\bin"
}
exit $result
