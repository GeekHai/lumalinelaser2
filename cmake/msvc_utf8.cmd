@echo off
rem Keep /showIncludes output in the same encoding as Ninja's UTF-8 build file.
chcp 65001 >nul
%*
