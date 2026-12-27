@echo off
rem Double-click to start SignalForge on Windows. Close the window to stop it.
title SignalForge
cd /d "%~dp0"

rem Read and write text as UTF-8, as on Linux and Mac.
set PYTHONUTF8=1
set UV_PYTHON=3.12

where uv >nul 2>nul
if not errorlevel 1 goto have_uv
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if not errorlevel 1 goto have_uv

echo SignalForge needs "uv", a free tool that installs Python and the packages.
echo It comes from https://astral.sh/uv and does not need administrator rights.
echo.
echo Press any key to install it, or close this window to cancel.
pause >nul
rem Started from PowerShell 7, its module list would break the older one used here.
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
where uv >nul 2>nul
if errorlevel 1 goto failed

:have_uv
echo.
echo Installing packages. The first time takes a few minutes...
uv sync --no-dev
if errorlevel 1 goto failed

echo.
echo Checking the data. The first time downloads and prepares it, about 10 to 20 minutes...
uv run --no-dev signalforge prepare
if errorlevel 1 goto failed

echo.
echo Starting. Your browser opens by itself. Keep this window open while you use it.
uv run --no-dev signalforge serve --open %*
if errorlevel 1 goto failed
goto :eof

:failed
echo.
echo Something went wrong. The message above says what.
echo You can close this window, fix it and start again: finished steps are not repeated.
pause
exit /b 1
