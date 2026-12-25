@echo off
call "%~dp0start.cmd" --report
if errorlevel 1 exit /b 1
start "" "%~dp0results\report.html"
