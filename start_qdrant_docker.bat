@echo off
REM Start Umberto services in Docker (Qdrant + worker + Streamlit UI)
REM Usage: double-click this file or run from command line

echo Starting Umberto services in Docker...
docker compose up -d

echo.
echo Services started:
echo   - Qdrant: http://localhost:6333
echo   - UI:     http://localhost:8501
echo.
echo To stop: docker compose down
echo.
pause
