@echo off
setlocal
cd /d "%~dp0vercel-site"
start "EdgeVision AI" http://127.0.0.1:8000
python -m http.server 8000 --bind 127.0.0.1
