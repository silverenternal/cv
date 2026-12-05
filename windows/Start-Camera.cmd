@echo off
setlocal
set "calib=%~dp0runs\camera-calibration.json"
if exist "%calib%" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" live -UseCamera -Camera 0 -Calib "%calib%"
) else (
    if not exist "%~dp0runs" mkdir "%~dp0runs"
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" live -UseCamera -Camera 0 -SaveCalib "%calib%"
)
set "result=%errorlevel%"
pause
exit /b %result%
