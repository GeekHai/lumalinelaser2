@echo off
setlocal DisableDelayedExpansion
title LumaLineSensor Setup
set "mode="
if /i "%~1"=="--check" set "mode=-CheckOnly"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -FromPackage %mode%
set "result=%errorlevel%"
if defined mode exit /b %result%
if "%result%"=="1223" exit /b %result%
if "%result%"=="0" exit /b 0
if "%result%"=="3010" echo Restart Windows before using the camera.
if not "%result%"=="3010" echo LumaLineSensor setup failed or was cancelled. Code %result%
pause
exit /b %result%
