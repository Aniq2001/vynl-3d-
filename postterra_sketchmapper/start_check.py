"""The publisher's check of a new build (tools/publish_update.py): the app starts the real way
(``python -m postterra_sketchmapper``: __main__.py, the start card, gui.main) with POSTTERRA_START_CHECK set to a file.

gui.main then leaves out what needs a person (the welcome tour, Khubaib's greeting, sending feedback, any message box)
and, once the start has finished (the window is up and the work started later has run), this module draws a 12 x 8 m
building, renders one frame, saves it as a project in a temp folder and opens that again. It writes "START CHECK OK",
or "START CHECK FAILED" and what went wrong, to the file, and the app ends at once (a check has nobody to ask whether to
save). Nothing here runs in a normal start."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path

ENV = "POSTTERRA_START_CHECK"
OK = "START CHECK OK"
FAILED = "START CHECK FAILED"
LOAD_LATER_THREAD = "postterra-load-later"  # ui/splash.load_later's helper thread
SETTLE_MS = 500  # after splash.LATER_MS: gui.main's _load_later has been started by then


def result_file() -> str | None:
    """The file the check's result goes to, or None in a normal start."""
    return os.environ.get(ENV, "").strip() or None


def _write(path: str, text: str) -> None:
    try:
        Path(path).write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    except OSError:
        pass


def _end(code: int) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001 - a missing console: nothing to flush
            pass
    os._exit(code)


def fail(path: str, why: str) -> int:
    """The start could not go on (gui.main says why instead of showing a box): the check failed. Returns 1."""
    _write(path, f"{FAILED}\n{why}")
    return 1


def steps(win) -> None:
    """Draw a 12 x 8 m building 6 m high, render one frame, save the project and open it again: one building."""
    import shapely
    from PySide6 import QtWidgets

    from .project import Project

    win.synchronous = True  # nobody is there to answer a question; background work runs inline
    win.project.add_building(shapely.box(0, 0, 12, 8), 6.0)
    redraw = getattr(win, "_after_model_change", None)
    if redraw is not None:
        redraw()
    win.plotter.render()
    QtWidgets.QApplication.processEvents()
    with tempfile.TemporaryDirectory(prefix="ptsm_check_", ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "check.ptsm"
        win.project.save(path)
        n = len(Project.open(path).buildings)
        assert n == 1, f"the saved project opened with {n} buildings"


def run(win, path: str, wait_s: float = 60.0) -> None:
    """The check itself (the start has finished): the steps, the result in *path*, then the app ends."""
    try:
        for t in threading.enumerate():
            if t.name == LOAD_LATER_THREAD and t is not threading.current_thread():
                t.join(wait_s)
        steps(win)
    except BaseException:  # noqa: BLE001 - every failure is the check's answer
        _write(path, f"{FAILED}\n{traceback.format_exc()}")
        _end(1)
        return
    _write(path, OK)
    _end(0)


def after_start(win, path: str) -> None:
    """gui.main, at the end of the start: run the check once the work started later (splash.LATER_MS) has run."""
    from PySide6 import QtCore

    from .ui import splash

    QtCore.QTimer.singleShot(splash.LATER_MS + SETTLE_MS, lambda: run(win, path))
