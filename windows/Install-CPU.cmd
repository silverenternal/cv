@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -Inference CPU
set "result=%errorlevel%"
pause
exit /b %result%
