@echo off
REM Start Qdrant in Docker for Umberto
REM Usage: double-click this file or run from command line

echo Starting Qdrant in Docker...
docker compose up -d

echo.
echo Qdrant is now running at:
echo   - REST API: http://localhost:6333
echo   - Dashboard: http://localhost:6333/dashboard
echo.
echo To stop: docker compose down
echo.
pause
