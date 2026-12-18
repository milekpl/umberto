@echo off
rem Umberto MCP persistent HTTP server.
rem Started by the UmbertoMcpServer logon task (scripts\install\install_mcp_server.bat).
rem Port 8766 (8765 is the code default but may be occupied; .mcp.json points at 8766).
cd /d D:\git\umberto
.venv\Scripts\pythonw.exe src\mcp\server.py --http --host 127.0.0.1 --port 8766 >> data\logs\mcp_server.log 2>&1
