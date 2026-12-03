@echo off
rem Double-click to open the PostTerra SketchMapper launcher page in your web browser.
rem From there you can start PostTerra SketchMapper, open recent files or the demo data, and run the checks.
pushd "%~dp0"
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw -m postterra_sketchmapper.launcher %*
) else (
    python -m postterra_sketchmapper.launcher %*
    if errorlevel 1 pause
)
popd
