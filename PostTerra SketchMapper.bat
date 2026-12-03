@echo off
rem Double-click to start PostTerra SketchMapper (you can also drop a 3D model or project file onto this icon)
pushd "%~dp0"
python -m postterra_sketchmapper %*
if errorlevel 1 pause
popd
