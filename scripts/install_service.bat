@echo off
:: Umberto Indexing Worker — Windows Service Installer
:: Requires Administrator privileges — auto-elevates if needed.

setlocal

:: ---- Auto-elevate if not already running as Administrator ----
net session >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Requesting Administrator privileges...
    powershell -Command "Start-Process -FilePath '%~f0' -ArgumentList '%*' -Verb RunAs"
    exit /b 0
)

set SCRIPT_DIR=%~dp0
set PROJECT_ROOT=%SCRIPT_DIR%..

:: Activate venv if present
if exist "%PROJECT_ROOT%\.venv\Scripts\activate.bat" (
    call "%PROJECT_ROOT%\.venv\Scripts\activate.bat"
)

echo Installing pywin32...
pip install pywin32 --quiet
python -m pywin32_postinstall -install 2>nul

echo.
echo Removing any previous UmbertoIndexer service registration...
net stop UmbertoIndexer >nul 2>&1
python "%SCRIPT_DIR%service_windows.py" remove >nul 2>&1

echo.
echo Installing UmbertoIndexer service...
python "%SCRIPT_DIR%service_windows.py" install

echo.
echo Starting UmbertoIndexer service...
net start UmbertoIndexer

echo.
echo Done.  Use "net stop UmbertoIndexer" to stop the service.
echo To uninstall: python scripts\service_windows.py remove
pause
