@echo off
rem Install the Umberto MCP HTTP server as a hidden logon starter.
rem Uses the Startup folder + a VBS wrapper (no admin rights, no Task
rem Scheduler — schtasks /SC ONLOGON was denied in restricted shells).
setlocal
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
copy /Y "D:\git\umberto\scripts\install\run_mcp_server_hidden.vbs" "%STARTUP%\" || (
    echo INSTALL FAILED - cannot copy to Startup folder.
    exit /b 1
)
echo Installed: %STARTUP%\run_mcp_server_hidden.vbs
echo Starting the server now (hidden)...
wscript.exe "D:\git\umberto\scripts\install\run_mcp_server_hidden.vbs"
timeout /t 4 /nobreak >nul
netstat -ano | findstr ":8766" | findstr "LISTENING" >nul
if errorlevel 1 (
    echo WARNING: nothing listening on 8766 yet - check data\logs\mcp_server.log
) else (
    echo OK: Umberto MCP server listening on http://127.0.0.1:8766/mcp
)
echo Claude Code connects via .mcp.json (project scope).
