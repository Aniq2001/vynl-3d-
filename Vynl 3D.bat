@echo off
rem Double-click to start Vynl 3D (you can also drop a .las/.bin/.obj file onto this icon)
pushd "%~dp0"
python -m vynl3d %*
if errorlevel 1 pause
popd
