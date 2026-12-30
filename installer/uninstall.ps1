#requires -Version 5.1
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$Elevated)
$ErrorActionPreference = 'Stop'
$key = 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LumaLineSensor'

function Get-InstalledFiles([string]$Root) {
    $manifest = Join-Path $Root 'installed-files.txt'
    if (!(Test-Path -LiteralPath $manifest -PathType Leaf)) {
        throw '缺少安装文件清单。请用新版安装包修复安装，再卸载。'
    }
    $entries = @(Get-Content -LiteralPath $manifest -Encoding UTF8)
    if ('bin\LumaLineSensor.exe' -notin $entries) { throw '安装清单不完整，已停止卸载。' }
    foreach ($relative in $entries) {
        if ($relative -notmatch '^(bin\\|docs\\|sdk\\|licenses\\|README-Windows\.txt$|Uninstall\.bat$)' -or
            $relative -match '[:/]|(^|\\)\.{1,2}(\\|$)') { throw "安装清单路径无效。$relative" }
        if ($relative -eq 'bin\config\camera.ini') { continue }
        $target = [IO.Path]::GetFullPath((Join-Path $Root $relative))
        if (!$target.StartsWith("$Root\",[StringComparison]::OrdinalIgnoreCase)) { throw '安装清单路径越界。' }
        $parent = [IO.Path]::GetDirectoryName($target)
        while ($parent -ne $Root) {
            if ((Test-Path -LiteralPath $parent) -and
                ((Get-Item -LiteralPath $parent -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "安装目录含有链接，已停止卸载。$parent"
            }
            $parent = [IO.Path]::GetDirectoryName($parent)
        }
        if (Test-Path -LiteralPath $target -PathType Leaf) { $target }
    }
}

if (![Environment]::Is64BitProcess) { throw '请使用 64 位 Windows PowerShell。' }
if (!$CheckOnly) { Add-Type -AssemblyName System.Windows.Forms }
if (!(Test-Path -LiteralPath $key)) {
    $message = '未检测到已安装的 LumaLineSensor。未删除任何文件。'
    if ($CheckOnly) { Write-Host $message }
    else { [void][Windows.Forms.MessageBox]::Show($message, 'LumaLineSensor 卸载') }
    exit 0
}
$registered = (Get-ItemProperty -LiteralPath $key).InstallLocation
if ($registered -notmatch '^[A-Za-z]:\\(?:.+\\)?LumaLineSensor$' -or
    [IO.Path]::GetFullPath($registered) -ne $registered -or
    ((Get-Item -LiteralPath $registered -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw '无法确认安装目录，已停止卸载。'
}
$manifest = Join-Path $registered 'installed-files.txt'
$files = @(Get-InstalledFiles $registered)
if ($CheckOnly) {
    Write-Host "已检查 $registered，清单中有 $($files.Count) 个现存文件。未执行卸载。"
    exit 0
}
if (!$Elevated) {
    $info = "确认卸载 LumaLineSensor？`r`n$registered`r`n`r`n将保留相机配置、用户新增文件、Galaxy Runtime 和相机驱动。"
    if ([Windows.Forms.MessageBox]::Show($info, 'LumaLineSensor 卸载', 'YesNo', 'Question', 'Button2') -ne 'Yes') { exit 0 }
}
$principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (!$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    if ($Elevated) { throw '卸载需要管理员权限。' }
    $child = Start-Process -FilePath "$PSHOME\powershell.exe" -Verb RunAs -Wait -PassThru `
        -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Elevated"
    exit $child.ExitCode
}
if (Get-Process -Name LumaLineSensor,customer -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -in "$registered\bin\LumaLineSensor.exe","$registered\bin\customer.exe" }) {
    [void][Windows.Forms.MessageBox]::Show('请关闭 LumaLineSensor 和 customer，再重新卸载。', 'LumaLineSensor 卸载')
    exit 1
}
foreach ($file in $files) { Remove-Item -LiteralPath $file -Force }
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'CommonDesktopDirectory','CommonPrograms') {
    $link = Join-Path ([Environment]::GetFolderPath($folder)) 'LumaLineSensor.lnk'
    if ((Test-Path -LiteralPath $link) -and $shell.CreateShortcut($link).TargetPath -eq "$registered\bin\LumaLineSensor.exe") {
        Remove-Item -LiteralPath $link -Force
    }
}
Remove-Item -LiteralPath $key -Force
Remove-Item -LiteralPath $manifest -Force
$installedScript = Join-Path $registered 'Uninstall-LumaLineSensor.ps1'
if (Test-Path -LiteralPath $installedScript -PathType Leaf) { Remove-Item -LiteralPath $installedScript -Force }
[void][Windows.Forms.MessageBox]::Show('LumaLineSensor 已卸载。相机配置和共享驱动已保留。', 'LumaLineSensor 卸载')
