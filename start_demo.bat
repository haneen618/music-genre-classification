@echo off
rem Double-click to start the offline genre demo. Close this window to stop it.
cd /d "%~dp0"
echo Starting the music genre demo... the browser opens in a few seconds.
".venv\Scripts\python.exe" app.py
pause
