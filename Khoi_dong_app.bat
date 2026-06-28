@echo off
chcp 65001 >nul
cd /d "%~dp0"
title STT - Trich xuat & Tom tat ghi am

REM ============================================================
REM   BAM DUP FILE NAY DE MO APP
REM ============================================================

REM --- Dam bao tim thay ffmpeg va ollama ---
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%LOCALAPPDATA%\Programs\Ollama;%PATH%"

REM --- (TUY CHON) Bat phan biet nguoi noi: bo dau REM o dong duoi va dan token cua ban vao ---
set "HF_TOKEN=hf_xxx"

REM --- Khoi dong Ollama server (de tom tat) neu chua chay ---
powershell -NoProfile -WindowStyle Hidden -Command "if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) { Start-Process ollama -ArgumentList 'serve' -WindowStyle Hidden }"

echo ============================================================
echo   Dang khoi dong STT...
echo   (Lan dau chay se tai model large-v3 - vai GB - vui long doi)
echo   Trinh duyet se TU DONG mo. De TAT app: dong cua so nay.
echo ============================================================
echo.

".venv\Scripts\python.exe" app.py

echo.
echo App da dung. Nhan phim bat ky de dong cua so.
pause >nul
