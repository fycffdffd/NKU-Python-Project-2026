@echo off
call "%~dp0start.cmd" --camera 0 --export
if errorlevel 1 exit /b 1
pause
