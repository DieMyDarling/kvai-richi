@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project environment not found. Follow Installation in README.md.
    exit /b 1
)
".venv\Scripts\python.exe" "make_reel.py" %*
exit /b %ERRORLEVEL%
