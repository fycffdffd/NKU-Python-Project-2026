@echo off
setlocal
if not exist "%~dp0demo\index.html" (
    echo Missing demo\index.html. Please extract the complete project.
    pause
    exit /b 1
)
start "" "%~dp0demo\index.html"
