@echo off
rem Remove the Umberto MCP HTTP server logon starter and stop the server.
setlocal
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
del /Q "%STARTUP%\run_mcp_server_hidden.vbs" 2>nul
echo Removed Startup\run_mcp_server_hidden.vbs (if present).
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe'\" | Where-Object { $_.CommandLine -like '*mcp*server*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('Stopped PID ' + $_.ProcessId) }"
echo Umberto MCP server uninstalled.
