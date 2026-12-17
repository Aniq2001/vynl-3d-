"""A live file: a GLB or OBJ of the design that is written again a few seconds after every change, for a program that
shows the file and reads it again when it changes. Off until it is switched on, and for one project only.

The design is copied (Project.snapshot) and written beside its place on a helper thread, then put in place at once, so
the other program never reads half a file and the work goes on meanwhile."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import zlib
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

KINDS = {".glb": "glTF binary (*.glb)", ".obj": "Wavefront OBJ (*.obj)"}
LOOK_MS = 700  # how often to look for a change
QUIET_S = 2.5  # nothing changed for so long: write
SHARE = 4.0  # and write at most 1 part in this of the time
AGAIN_S = 8.0  # after a write that failed (the other program has the file open)


def write_live(prj, path) -> None:
    """Write *prj* to *path* (.glb or .obj): whole or not at all, an OBJ after its materials and pictures."""
    path = Path(path)
    work = Path(tempfile.mkdtemp(prefix=f"~{path.stem}.", dir=path.parent))
    try:
        prj.export_3d(work / path.name)
        made = sorted((p for p in work.rglob("*") if p.is_file()), key=lambda p: p.name == path.name)
        for p in made:  # the file itself last
            to = path.parent / p.relative_to(work)
            to.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, to)
    finally:
        shutil.rmtree(work, ignore_errors=True)


class LiveFile(QtCore.QObject):
    def __init__(self, win, path, stopped=None):
        super().__init__(win)
        self.win, self.path, self.project = win, Path(path), win.project
        self.stopped = stopped  # called when it ends by itself (another project was opened)
        self.written = 0
        self.error = ""
        self._seen = self._done = None
        self._since = self._last = -1e9
        self._took = 0.0
        self._thread = self._result = None
        self.timer = QtCore.QTimer(self, interval=LOOK_MS)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def state(self) -> tuple:
        """Changes whenever the file would look different."""
        prj = self.project
        crc = 0
        for m in prj.models:
            crc = zlib.crc32(m.matrix.tobytes(), crc)
        return (prj._rev, id(prj.building_mesh), len(prj.models), len(prj.stickers), crc,
                tuple((lay.name, lay.visible) for lay in prj.layers), tuple(st.visible for st in prj.storeys))

    def stop(self) -> None:
        self.timer.stop()
        self.project = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def tick(self, now: float | None = None) -> bool:
        """Look for a change, and write when the design has been quiet for a moment. True when a write began."""
        now = time.monotonic() if now is None else now
        if self.project is None:
            return False
        if self.win.project is not self.project:  # another project: its changes don't belong in this file
            self.stop()
            if self.stopped is not None:
                self.stopped()
            return False
        if self.busy:
            return False
        self._finish(now)
        state = self.state()
        if state != self._seen:
            self._seen, self._since = state, now
        if state == self._done or now - self._since < QUIET_S or now - self._last < max(
                AGAIN_S if self.error else 0.0, SHARE * self._took):
            return False
        if (QtWidgets.QApplication.mouseButtons() != Qt.NoButton or getattr(self.win, "_in_fast_drag", False)
                or getattr(self.win, "_tasks", None)):
            return False
        if not self.project.buildings and not self.project.models:
            return False
        copy_ = self.project.snapshot()
        self._result = None

        def run():
            began = time.monotonic()
            try:
                write_live(copy_, self.path)
                self._result = (state, "", time.monotonic() - began)
            except Exception as e:  # noqa: BLE001 - said in the status bar
                self._result = (state, str(e) or type(e).__name__, time.monotonic() - began)

        self._last = now
        if self.win.synchronous:
            run()
            self._finish(now)
        else:
            self._thread = threading.Thread(target=run, name="live file", daemon=True)
            self._thread.start()
        return True

    def _finish(self, now) -> None:
        """What came of the last write."""
        if self._result is None:
            return
        state, error, self._took = self._result
        self._result = None
        self._last = now
        if error:
            if not self.error:
                self.win.statusBar().showMessage(f"The live file {self.path.name} could not be written ({error}). "
                                                 "It is tried again.", 10000)
            self.error = error
            return
        self.error, self._done = "", state
        self.written += 1
