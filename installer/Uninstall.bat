@echo off
setlocal DisableDelayedExpansion
title LumaLineSensor Uninstall
set "script=%~dp0uninstall.ps1"
if not exist "%script%" set "script=%~dp0Uninstall-LumaLineSensor.ps1"
set "mode="
if /i "%~1"=="--check" set "mode=-CheckOnly"
rem Read the entire block before the installed batch file is removed.
(
    "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%script%" %mode%
    if errorlevel 1 (
        if not defined mode pause
        exit /b 1
    )
    exit /b 0
)
