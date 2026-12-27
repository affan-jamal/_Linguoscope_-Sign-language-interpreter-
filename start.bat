@echo off
title Linguoscope
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo Linguoscope needs Docker Desktop. The download page opens now.
  echo Install it, then double-click this file again.
  start "" https://www.docker.com/products/docker-desktop/
  pause
  exit /b 1
)

docker info >nul 2>nul
if errorlevel 1 (
  echo Waking up Docker. This can take a minute...
  start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
)
:wait
docker info >nul 2>nul
if errorlevel 1 (
  ping -n 4 127.0.0.1 >nul
  goto wait
)

echo Getting Linguoscope ready. The first time takes a few minutes.
docker compose up --build --detach --wait
if errorlevel 1 (
  echo.
  echo Linguoscope did not start. The lines above say why.
  pause
  exit /b 1
)

start "" http://localhost:8000
echo.
echo Linguoscope is open in your browser. Have fun!
echo To turn it off, press any key in this window.
pause >nul
docker compose down
