"""Save pictures of every festive theme: the whole window with its decorations, Khubaib close up in his outfit, three
frames of the Chinese New Year dragon's flight and the window in Present.

    python tools/festive_shots.py OUT_FOLDER

Uses a throw-away settings folder, so the user's own settings are not touched. Run it on a hidden desktop.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path


def main(out: str) -> int:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["POSTTERRA_HOME"] = tempfile.mkdtemp(prefix="postterra_home_")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import numpy as np
    from PySide6 import QtCore, QtWidgets

    from postterra_sketchmapper import khubaib as kb
    from postterra_sketchmapper.gui import MainWindow
    from postterra_sketchmapper.ui import appearance as ap
    from postterra_sketchmapper.ui import dragon, festive
    from postterra_sketchmapper.ui import theme as th

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    th.apply(app, ap.preset("light"))
    win = MainWindow()
    win.synchronous = True
    win.resize(1500, 950)
    win.show()

    def settle(seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            app.processEvents()
            QtCore.QThread.msleep(10)

    clock = festive.clock()
    if app.applicationState() != QtCore.Qt.ApplicationActive:  # a hidden desktop never puts the app in front
        clock._active = lambda: True
    settle(0.6)
    win.khubaib_greets_act.setChecked(True)
    saved = []
    for pid in ap.FESTIVE_ORDER:
        win.apply_ui_theme(ap.preset(pid))
        win.new_scene()
        win.greet_new_design(delay_ms=0)  # he says the festival's greeting
        settle(1.0)
        path = out_dir / f"{pid}.png"
        win.grab().save(str(path))
        saved.append(path)
        if pid == "cny":  # the dragon's flight, before the close-up moves his bubble
            stage = win._festive_stage
            for i, at in enumerate((0.25, 0.5, 0.75), 1):
                stage._dragon_t0 = clock.time() - at * dragon.PASS_S
                stage.repaint()
                path = out_dir / f"cny_dragon_{i}.png"
                win.grab(stage.geometry()).save(str(path))
                saved.append(path)
        him = kb.figures(win.project)[0]
        feet = np.asarray(him.matrix, float)[:3, 3]
        top = kb.full_height(pid)
        cam = win.plotter.camera
        cam.focal_point = tuple(feet + (0.0, 0.0, top * 0.55))
        cam.position = tuple(feet + (1.6, -4.2, top * 0.75))
        cam.up = (0.0, 0.0, 1.0)
        win.plotter.reset_camera_clipping_range()
        win.plotter.render()
        settle(0.4)
        path = out_dir / f"{pid}_khubaib.png"
        win.plotter.screenshot(str(path))
        saved.append(path)
    win.apply_ui_theme(ap.preset("cny"))
    win.new_scene()
    win.greet_new_design(delay_ms=0)
    settle(0.5)
    win.enter_present()
    settle(1.2)
    stage = win._festive_stage
    stage._dragon_t0 = clock.time() - 0.5 * dragon.PASS_S
    stage.repaint()
    path = out_dir / "present_cny.png"
    win.grab().save(str(path))
    saved.append(path)
    win.leave_present()
    win.apply_ui_theme(ap.preset("light"))
    settle(0.2)
    win.close()
    for p in saved:
        print(p)
    print(f"{len(saved)} pictures")
    return 0


def _quit(code: int) -> None:
    """Leave at once with *code*, the pictures saved: no shutdown code and no unloading of the libraries (unloading
    the graphics libraries sometimes faulted on a hidden desktop, after the last picture)."""
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), int(code))
    os._exit(code)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    _quit(main(sys.argv[1]))
