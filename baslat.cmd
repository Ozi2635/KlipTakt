@echo off
setlocal EnableExtensions
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
set "PYW=%APP_DIR%\.venv\Scripts\pythonw.exe"
set "APP_SCRIPT=%APP_DIR%\ui\app.py"

if not exist "%PYW%" (
    echo [HATA] Sanal ortam (.venv^) bulunamadi.
    echo Lutfen once kurulum.bat dosyasini calistirin.
    echo.
    pause
    exit /b 1
)

start "" /D "%APP_DIR%" "%PYW%" "%APP_SCRIPT%"
exit /b 0
