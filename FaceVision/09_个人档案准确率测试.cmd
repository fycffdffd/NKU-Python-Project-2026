@echo off
call "%~dp0start.cmd" --camera 0 --profile profiles/default.json --test --repeats 10
if errorlevel 1 exit /b 1
pause
