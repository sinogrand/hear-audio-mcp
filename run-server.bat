@echo off
title hear-audio MCP server (keep this window open)
setlocal
set "HEAR_PUBLIC_HOST=audio.sinogrand.net"
set "HEAR_PORT=7860"
set "FFMPEG_PATH=D:\AI技能仓库\ffmpeg.exe"
set "MPLBACKEND=Agg"
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HOME=D:\AI技能仓库\hear-audio-mcp\.hf-cache"
set "PY=D:\AI技能仓库\Python310-embed\python.exe"
"%PY%" "D:\AI技能仓库\hear-audio-mcp\server.py"
echo.
echo [server exited with code %ERRORLEVEL%]
pause
