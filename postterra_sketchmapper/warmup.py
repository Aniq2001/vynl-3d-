"""Get a newly installed copy ready: load what the app loads, once, with no window.

Windows Defender checks every program file the first time it is loaded. Straight after an install that made the
first start of the app take 20 to 40 seconds (about 5 s after that). The setup runs this module at the end of the
install instead (``"PostTerra SketchMapper.exe" -m postterra_sketchmapper.warmup``, hidden), so the checking happens
while the progress bar is still up and the first start is as quick as any other.

It only loads: nothing is written, no window opens, and a part that will not load is skipped (it must never stop an
install)."""
from __future__ import annotations

import importlib
import sys
import time

# what the window loads as it starts, then what opening a scan or a model, outlines and the map load later
MODULES = (
    "postterra_sketchmapper.gui",
    "scipy.ndimage",
    "scipy.spatial",
    "contourpy",
    "laspy",
    "lazrs",
    "trimesh",
    "pyogrio",
    "pyproj",
)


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


def load_qt_plugins() -> bool:
    """Qt's own plugins (the Windows platform, picture formats, icons) load only once there is an application: make
    one without a window, ask for the picture formats, and let it go."""
    try:
        from PySide6 import QtGui, QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0] or "warmup"])
        QtGui.QImageReader.supportedImageFormats()
        QtGui.QIcon.fromTheme("document-open")
        del app
        return True
    except Exception:  # noqa: BLE001
        return False


def main(argv=None) -> int:
    t = time.perf_counter()
    done = load()
    qt = load_qt_plugins()
    if "--report" in (argv if argv is not None else sys.argv[1:]):
        for name, took in done.items():
            print(f"{name:32s} {took}")
        print(f"Qt plugins: {'loaded' if qt else 'skipped'}; {time.perf_counter() - t:.1f} s in all")
    return 0  # always: a part that would not load is no reason to fail the install


if __name__ == "__main__":
    sys.exit(main())
