@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ====================================================================
echo   KlipTakt - One-Click Environment Setup
echo ====================================================================
echo.

:: 1. Python kontrolu
set "PY_CMD="
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.12"
if defined PY_CMD goto :python_ok

python --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :python_ok

echo [HATA] Python bulunamadi. Lutfen Python 3.12 yukleyip tekrar deneyin.
echo https://www.python.org/downloads/
pause
exit /b 1

:python_ok
for /f "tokens=*" %%v in ('%PY_CMD% --version') do echo [OK] Bulundu: %%v

:: 2. FFmpeg kontrolu
where ffmpeg >nul 2>&1
if not errorlevel 1 goto :ffmpeg_ok

echo [BILGI] FFmpeg bulunamadi, winget ile kuruluyor...
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
if errorlevel 1 goto :ffmpeg_warn
echo [OK] FFmpeg kuruldu.
goto :venv_step

:ffmpeg_warn
echo [UYARI] FFmpeg otomatik kurulamadi. Lutfen manuel kurup PATH'e ekleyin.
goto :venv_step

:ffmpeg_ok
echo [OK] FFmpeg sistemde mevcut.

:: 3. Sanal ortam olusturma
:venv_step
if exist ".venv\Scripts\python.exe" goto :venv_ok
echo [BILGI] Sanal ortam olusturuluyor: .venv ...
%PY_CMD% -m venv .venv
if errorlevel 1 goto :venv_fail
echo [OK] .venv olusturuldu.
goto :pip_step

:venv_ok
echo [OK] Mevcut .venv bulundu.
goto :pip_step

:venv_fail
echo [HATA] .venv olusturulamadi!
pause
exit /b 1

:: 4. Paket kurulumu
:pip_step
echo [BILGI] pip guncelleniyor ve requirements.txt kuruluyor...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :pip_fail
echo [OK] Temel paketler kuruldu.

:: 5. NVIDIA GPU / CUDA kontrolu
where nvidia-smi >nul 2>&1
if errorlevel 1 goto :no_gpu
nvidia-smi >nul 2>&1
if errorlevel 1 goto :no_gpu

echo [BILGI] NVIDIA GPU algilandi. CUDA kutuphaneleri kuruluyor...
".venv\Scripts\pip.exe" install nvidia-cublas-cu12 nvidia-cudnn-cu12
if errorlevel 1 echo [UYARI] CUDA paketleri kurulamadi, uygulama CPU modunda calisabilir.
goto :shortcut_step

:no_gpu
echo [BILGI] NVIDIA GPU algilanmadi, CPU modu ile devam edilecek.

:: 6. Windows 11 uyumlu kisayol (KlipTakt.lnk) olusturma
:shortcut_step
set "KLIPTAKT_ROOT=%CD%"
echo [BILGI] Windows kisayolu olusturuluyor: KlipTakt.lnk ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root = $env:KLIPTAKT_ROOT; $q = [char]34; $ws = New-Object -ComObject WScript.Shell; $sc = $ws.CreateShortcut((Join-Path $root 'KlipTakt.lnk')); $sc.TargetPath = Join-Path $root '.venv\Scripts\pythonw.exe'; $sc.Arguments = $q + (Join-Path $root 'ui\app.py') + $q; $sc.WorkingDirectory = $root; $ico = Join-Path $root 'assets\kliptakt.ico'; if (Test-Path $ico) { $sc.IconLocation = $ico + ',0' }; $sc.Description = 'KlipTakt'; $sc.Save()"
if errorlevel 1 (
    echo [UYARI] KlipTakt.lnk olusturulamadi; uygulamayi baslat.cmd ile acabilirsiniz.
) else (
    echo [OK] KlipTakt.lnk olusturuldu.
)

:done
echo.
echo ====================================================================
echo   Kurulum tamamlandi! Uygulamayi KlipTakt.lnk veya baslat.cmd ile acabilirsiniz.
echo ====================================================================
pause
exit /b 0

:pip_fail
echo [HATA] Paket kurulumu sirasinda sorun olustu.
pause
exit /b 1