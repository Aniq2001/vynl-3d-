"""Get a newly installed copy ready: load what the app loads, once, with no window on the screen.

Windows Defender checks every program file the first time it is opened, and the graphics driver builds its shader
cache for each new program path. Straight after an install that made the first start of the app take 20 to 40
seconds (about 5 s after that). The setup runs this module at the end of the install instead
(``"PostTerra SketchMapper.exe" -m postterra_sketchmapper.warmup``, hidden), so all that happens while the progress
bar is still up and the first start is about as quick as any other.

It only loads, reads and draws one small picture off the screen: nothing is written by it, and a part that will not
load is skipped (it must never stop an install, and never show a crash or error box)."""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

# what the window loads as it starts, then what opening a scan or a model, outlines and the map load later
MODULES = (
    "postterra_sketchmapper.gui",
    "postterra_sketchmapper.project",
    "scipy.ndimage",
    "scipy.spatial",
    "contourpy",
    "laspy",
    "lazrs",
    "trimesh",
    "pyogrio",
    "pyproj",
)

PROGRAM_FILES = (".dll", ".pyd", ".exe")


def quiet_errors() -> None:
    """No Windows crash box and no 'missing disk' box for this process: a problem here must never show anything."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)  # FAILCRITICALERRORS, NOGPFAULTERRORBOX, NOOPENFILEERRORBOX
        except Exception:  # noqa: BLE001
            pass


def package_root(here: Path | None = None) -> Path | None:
    """The installed (or unzipped) folder, which holds runtime/python313.dll; None when run from the source folder,
    where there is nothing new for Windows to check."""
    root = (here or Path(__file__).resolve()).parents[2]
    return root if (root / "runtime" / "python313.dll").is_file() else None


def load(modules=MODULES) -> dict:
    """Import each module; {name: seconds, or the error's name when it would not load}."""
    out = {}
    for name in modules:
        t = time.perf_counter()
        try:
            importlib.import_module(name)
            out[name] = round(time.perf_counter() - t, 2)
        except Exception as e:  # noqa: BLE001 - anything at all: skip it
            out[name] = type(e).__name__
    return out


def read_program_files(root: Path, kinds=PROGRAM_FILES) -> tuple:
    """Read every program file under *root* once, so Windows checks each now and not when the app first needs it
    (most DLLs of the 3D drawing and of Qt load only when a window opens). (files, bytes)"""
    files = size = 0
    for p in root.rglob("*"):
        if p.suffix.lower() in kinds:
            try:
                with open(p, "rb") as f:
                    while chunk := f.read(1 << 20):
                        size += len(chunk)
                files += 1
            except OSError:
                pass
    return files, size


def load_qt_plugins():
    """Qt's own plugins (the Windows platform, picture formats, icons) load only once there is an application: make
    one without a window and ask for the picture formats. The application, or None."""
    try:
        from PySide6 import QtGui, QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0] or "warmup"])
        QtGui.QImageReader.supportedImageFormats()
        QtGui.QIcon.fromTheme("document-open")
        return app
    except Exception:  # noqa: BLE001
        return None


def draw_once() -> str:
    """Draw one small picture off the screen with the 3D view's drawing code, so the graphics driver builds its
    shaders for this program now. Only when the app's own graphics check finds OpenGL working (on a PC where it is
    broken, the app itself starts in its safe mode and this must not try)."""
    try:
        from .ui import graphics

        if not graphics.probe().get("ok"):
            return "skipped (no working OpenGL)"
        import numpy as np
        import pyvista as pv
        from vtkmodules.vtkCommonCore import vtkObject

        vtkObject.GlobalWarningDisplayOff()  # no VTK error window, whatever happens
        pl = pv.Plotter(off_screen=True, window_size=(96, 96))
        pl.add_mesh(pv.Cube(), color="white", smooth_shading=True, show_edges=True)
        pl.add_points(np.random.default_rng(0).random((200, 3)), scalars=np.arange(200), point_size=4)
        pl.screenshot(return_img=True)
        pl.close()
        return "drawn"
    except Exception as e:  # noqa: BLE001
        return f"skipped ({type(e).__name__})"


def main(argv=None) -> int:
    quiet_errors()
    t = time.perf_counter()
    root = package_root()
    files = read_program_files(root) if root else (0, 0)
    done = load()
    app = load_qt_plugins()
    drawn = draw_once() if app is not None else "skipped (no Qt)"
    if "--report" in (argv if argv is not None else sys.argv[1:]):
        print(f"program files read: {files[0]} ({files[1] / 2**20:.0f} MB)" if root else "program files: from source")
        for name, took in done.items():
            print(f"{name:32s} {took}")
        print(f"Qt plugins: {'loaded' if app is not None else 'skipped'}; 3D picture: {drawn}; "
              f"{time.perf_counter() - t:.1f} s in all")
    return 0  # always: a part that would not load is no reason to fail the install


if __name__ == "__main__":
    sys.exit(main())
