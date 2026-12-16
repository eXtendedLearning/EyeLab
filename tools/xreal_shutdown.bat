@echo off
rem Stop everything that talks to the XREAL glasses, verify, and confirm unplug.
rem Logic lives in xreal_shutdown.ps1 (same folder) (pass -NoWait to skip the unplug wait).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0xreal_shutdown.ps1" %*
set RC=%ERRORLEVEL%
echo.
pause
exit /b %RC%
