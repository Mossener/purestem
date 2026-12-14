@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
echo Starting PureStem...
"C:\Users\SZKES\AppData\Local\Programs\Python\Python311\python.exe" -m purestem %*
pause
