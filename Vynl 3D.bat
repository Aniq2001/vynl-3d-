@echo off
rem Double-click to start Vynl 3D (you can also drop a .las/.bin/.obj file onto this icon)
python "%~dp0vynl.py" %*
if errorlevel 1 pause
