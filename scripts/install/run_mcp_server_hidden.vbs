' Umberto MCP HTTP server — hidden launcher.
' Copied to the user's Startup folder by install_mcp_server.bat.
' Runs run_mcp_server.bat fully hidden (no console window) at logon.
Set sh = CreateObject("WScript.Shell")
sh.Run """D:\git\umberto\scripts\install\run_mcp_server.bat""", 0, False
