@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "launch_app.pyw"
) else (
    start "" pythonw "launch_app.pyw"
)
