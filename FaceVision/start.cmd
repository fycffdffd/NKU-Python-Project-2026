@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "VENV=%CD%\.venv"
if exist "%CD%\..\..\work\venv\facevision-local.txt" set "VENV=%CD%\..\..\work\venv"
set "APP=%VENV%\Scripts\python.exe"
if exist "%APP%" goto check
py -3.13 -m venv "%VENV%" 2>nul
if not exist "%APP%" python -m venv "%VENV%"
if not exist "%APP%" goto fail
:check
"%APP%" -c "import importlib.metadata as m,sys;sys.exit(any(m.version(k)!=v for k,v in (s.strip().split('==') for s in open('requirements.txt') if s.strip())))" 2>nul
if not errorlevel 1 goto launch
"%APP%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fail
:launch
if /i "%~1"=="--self-check" goto test
if /i "%~1"=="--study" goto study
"%APP%" main.py %*
if errorlevel 1 goto fail
exit /b 0
:study
"%APP%" experiments\study_wizard.py
if errorlevel 1 goto fail
exit /b 0
:test
"%APP%" -m unittest discover -s tests -v
exit /b %errorlevel%
:fail
echo FaceVision failed. Check Python 3.13 x64, packages and input device.
pause
exit /b 1
