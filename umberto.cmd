@echo off
setlocal
rem ===========================================================================
rem  Umberto CLI wrapper for Windows (cmd / PowerShell)
rem  Native counterpart of the WSL2 `umberto` bash script: same commands,
rem  no WSL required.
rem
rem  Usage:
rem    umberto search "quantum computing"
rem    umberto search -k "machine learning" --json
rem    umberto dupes --collection Zotero --top 20
rem    umberto list --json
rem    umberto doc-get --doc-id doc_abc123 --json
rem
rem  Environment variables:
rem    UMBERTO_PYTHON   Python interpreter override
rem                      (default: .venv\Scripts\python.exe next to this
rem                      script, else system `python`)
rem ===========================================================================

set "SCRIPT_DIR=%~dp0"

rem Resolve interpreter: UMBERTO_PYTHON > .venv > system python
set "PYTHON="
if defined UMBERTO_PYTHON goto :use_env_python
if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" goto :use_venv_python
set "PYTHON=python"
goto :run_cli

:use_env_python
set "PYTHON=%UMBERTO_PYTHON%"
goto :run_cli

:use_venv_python
set "PYTHON=%SCRIPT_DIR%.venv\Scripts\python.exe"

:run_cli
if not exist "%SCRIPT_DIR%src\cli\commands.py" (
    echo ERROR: Umberto CLI not found at %SCRIPT_DIR%src\cli\commands.py >&2
    echo Run this script from the Umberto project root. >&2
    exit /b 1
)

rem UTF-8 stdout so JSON and Polish characters survive redirection
set "PYTHONIOENCODING=utf-8"

if "%~1"=="" (
    "%PYTHON%" "%SCRIPT_DIR%src\cli\commands.py" --help
) else (
    "%PYTHON%" "%SCRIPT_DIR%src\cli\commands.py" %*
)
endlocal
