@echo off
rem Double-click once on each PC that works on SketchMapper (Anthony's, Aniq's, ...).
rem From then on this folder commits, pulls and pushes to GitHub every 5 minutes by itself,
rem so every copy stays up to date. Undo:  python tools\autosync.py --uninstall
pushd "%~dp0"
python tools\autosync.py --install "%~dp0."
echo.
pause
popd
