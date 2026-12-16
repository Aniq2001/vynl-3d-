"""Safe saving: Ctrl+S straight to the open project file, a backup of the file before, and automatic copies that are
offered again after a crash (a part of MainWindow).

The automatic copy is written in the app's own data folder (store.app_data_dir()/autosave), never over the project
file, and it never counts as saving: closing still asks. Each running app has its own copy ("slot"):
``<slot>.ptsm``, ``<slot>.json`` (written last: without it the copy does not count) and ``<slot>.lock``, held while
the app runs, so a start finds only the copies of apps that ended without closing.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import store

EVERY_S = 120.0  # an automatic copy at most this often
SHARE = 20.0  # and never more than 1 part in this of the time (a design that takes 10 s to write: every 200 s)
LOOK_MS = 10_000  # how often to see whether one is due
BACKUP = ".backup"  # house.ptsm -> house.backup.ptsm


def backup_path(path) -> Path | None:
    """Where the version before of project file *path* is kept (beside it); None for a backup itself."""
    path = Path(path)
    if path.stem.lower().endswith(BACKUP):
        return None
    return path.with_name(path.stem + BACKUP + path.suffix)


def folder() -> Path:
    path = store.app_data_dir() / "autosave"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _remove(*paths) -> None:
    for p in paths:
        try:
            Path(p).unlink()
        except OSError:
            pass


def _lock(slot: Path) -> QtCore.QLockFile | None:
    """The slot's lock, or None while a running app holds it."""
    lock = QtCore.QLockFile(str(slot.with_suffix(".lock")))
    lock.setStaleLockTime(0)  # only the end of the app that made it frees it
    return lock if lock.tryLock(0) else None


class Recovered:
    """A copy left by an app that ended without closing; it stays locked until open or release."""

    def __init__(self, slot: Path, about: dict, lock):
        self.slot, self.lock = slot, lock
        self.file = slot.with_suffix(".ptsm")
        self.name = str(about.get("name") or "Untitled design")
        self.path = about.get("path") or None  # the project file it belongs to
        self.when = float(about.get("time") or 0.0)

    def release(self):
        self.lock.unlock()

    def delete(self):
        _remove(self.slot.with_suffix(".json"), self.file)
        self.lock.unlock()


def left_behind() -> list:
    """The copies of apps that ended without closing, newest first; leftovers that are no copy are cleared away."""
    out = []
    try:
        here = folder()
        for j in here.glob("*.json"):
            lock = _lock(j)
            if lock is None:
                continue
            try:
                about = json.loads(j.read_text(encoding="utf-8"))
                good = isinstance(about, dict) and j.with_suffix(".ptsm").is_file()
            except (OSError, ValueError):
                good = False
            if good:
                out.append(Recovered(j, about, lock))
            else:
                lock.unlock()
        for p in [*here.glob("*.ptsm"), *here.glob(".*.tmp"), *here.glob("*.lock")]:  # a copy that was never finished
            if not p.with_suffix(".json").exists() and time.time() - p.stat().st_mtime > 86400:
                _remove(p)
    except OSError:
        pass
    return sorted(out, key=lambda r: -r.when)


class Autosaver(QtCore.QObject):
    """Keeps an automatic copy of the window's unsaved design (start_autosave)."""

    def __init__(self, win, every: float = EVERY_S):
        super().__init__(win)
        self.win, self.every = win, float(every)
        self.slot = folder() / f"{os.getpid()}-{uuid.uuid4().hex[:8]}.x"
        self.lock = _lock(self.slot)
        self.last, self.took = time.monotonic(), 0.0
        self.key = None  # the state the copy holds
        self.error = ""  # why the last one could not be written
        self._told = False
        self._thread, self._turn = None, 0  # _turn: a copy begun before clear() does not count any more
        self._guard = threading.Lock()
        self.timer = QtCore.QTimer(self, interval=LOOK_MS)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def _state(self) -> tuple:
        prj = self.win.project
        return id(prj), prj._rev, prj._side_state(), prj.file_path

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def tick(self) -> bool:
        """Write a copy when one is due. True when it was begun."""
        win = self.win
        if self.error and not self._told:
            self._told = True
            win.statusBar().showMessage(f"The automatic copy could not be written ({self.error}). Press Ctrl+S to "
                                        "save your work.", 15000)
        if self.busy or win.synchronous or time.monotonic() - self.last < max(self.every, SHARE * self.took):
            return False
        if (QtWidgets.QApplication.mouseButtons() != Qt.NoButton or getattr(win, "_in_fast_drag", False)
                or getattr(win, "_tasks", None)):  # in the middle of something: in a moment
            return False
        if not win.project.has_unsaved_changes or self._state() == self.key:
            return False
        return self.write()

    def write(self) -> bool:
        win = self.win
        prj = win.project
        key, copy_ = self._state(), prj.snapshot()
        label = getattr(getattr(win, "top_bar", None), "file_label", None)
        about = {"name": (Path(prj.file_path).name if prj.file_path else label.toolTip() if label is not None else "")
                 or "Untitled design", "path": prj.file_path, "time": time.time()}
        self.last = time.monotonic()
        turn = self._turn

        def run():
            began = time.monotonic()
            file, j = self.slot.with_suffix(".ptsm"), self.slot.with_suffix(".json")
            try:
                copy_.save(file)
                with self._guard:
                    if turn != self._turn:  # saved or closed meanwhile
                        return _remove(j, file)
                    part = j.with_suffix(".part")
                    part.write_text(json.dumps(about), encoding="utf-8")
                    os.replace(part, j)
                    self.key, self.error = key, ""
            except Exception as e:  # noqa: BLE001 - no room, no right to write: said once, tried again later
                self.error = str(e) or type(e).__name__
            finally:
                self.took = time.monotonic() - began

        self._thread = threading.Thread(target=run, name="autosave", daemon=True)
        self._thread.start()
        return True

    def wait(self, seconds: float = 30.0) -> None:
        if self._thread is not None:
            self._thread.join(seconds)

    def clear(self) -> None:
        """The design is saved, or closed for good: the copy goes."""
        with self._guard:
            self._turn += 1
            self.key, self.last = None, time.monotonic()
            _remove(self.slot.with_suffix(".json"), self.slot.with_suffix(".ptsm"))

    def adopt(self, old: Recovered) -> None:
        """The recovered copy that was just opened is this app's copy from now on."""
        try:
            os.replace(old.file, self.slot.with_suffix(".ptsm"))
            os.replace(old.slot.with_suffix(".json"), self.slot.with_suffix(".json"))
            self.key = self._state()
        except OSError:
            pass  # it stays where it is: the next start offers it again
        old.release()

    def stop(self) -> None:
        self.timer.stop()
        self.clear()
        self.wait(5.0)
        if self.lock is not None:
            self.lock.unlock()


class SafeSave:
    """Save, Save as and the automatic copies of MainWindow."""

    autosaver = None

    def save_project(self):
        """Save (Ctrl+S): straight to the project file that is open; a design without one asks for its name."""
        path = self.project.file_path
        if path and Path(path).parent.is_dir():
            from . import save_as

            return save_as.save_as(self, path, ".ptsm")
        self.save_project_as()

    def save_project_as(self):
        """Save as: the project (.ptsm), or the design as GDB, SLPK, OBJ, KMZ, DAE or SKP (ui/save_as.py)."""
        from . import save_as

        path, ext = save_as.ask_path(self)
        if path:
            save_as.save_as(self, path, ext)

    def project_file_is(self, path) -> None:
        """The design is in project file *path* now: opened from it or saved to it. A backup or an old .vynl file is
        not saved over: Save asks for a name."""
        path = Path(path)
        own = path.suffix.lower() == ".ptsm" and backup_path(path) is not None
        self.project.file_path = str(path.resolve()) if own else None

    def project_saved(self, path) -> None:
        self.project_file_is(path)
        if self.autosaver is not None:
            self.autosaver.clear()

    # ------------------------------------------------------------------ automatic copies
    def start_autosave(self) -> None:
        """From the app's start (gui.main) only: scripts and tests that make a window leave no copies."""
        try:
            self.autosaver = Autosaver(self)
        except OSError:  # no data folder to write in: the app works without
            self.autosaver = None

    def stop_autosave(self) -> None:
        if self.autosaver is not None:
            self.autosaver.stop()
            self.autosaver = None

    def offer_recovered(self) -> bool:
        """At the start: offer the work of an app that ended without closing. True when it is being opened."""
        left = left_behind()
        try:
            while left:
                answer = self._ask_recovered(left[0])
                if answer == "open":
                    self._open_recovered(left.pop(0))
                    return True
                if answer != "delete":
                    return False
                left.pop(0).delete()
            return False
        finally:
            for r in left:
                r.release()

    def _ask_recovered(self, r: Recovered) -> str:
        """"open", "delete" or "" (not now)."""
        when = QtCore.QLocale().toString(QtCore.QDateTime.fromSecsSinceEpoch(int(r.when)), "d MMMM, h:mm ap")
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setWindowTitle("Open your unsaved work?")
        box.setText(f"SketchMapper ended before your work on {r.name} was saved.")
        box.setInformativeText(f"An automatic copy from {when} was kept. Do you want to open it? Your own file is "
                               "not changed until you save.")
        yes = box.addButton("Open it", QtWidgets.QMessageBox.AcceptRole)
        later = box.addButton("Not now", QtWidgets.QMessageBox.RejectRole)
        gone = box.addButton("Delete the copy", QtWidgets.QMessageBox.DestructiveRole)
        box.setDefaultButton(yes)
        box.setEscapeButton(later)
        box.exec()
        return "open" if box.clickedButton() is yes else "delete" if box.clickedButton() is gone else ""

    def _open_recovered(self, r: Recovered) -> None:
        from ..project import Project

        def opened(prj):
            self._project_opened(prj)
            if r.path:
                self.project_file_is(r.path)
            prj.mark_changed()  # it isn't saved yet
            name = r.name if r.name.endswith("(recovered)") else f"{r.name} (recovered)"
            self.top_bar.set_file_name(name)
            if self.autosaver is not None:
                self.autosaver.adopt(r)
            else:
                r.release()
            self.statusBar().showMessage("Your unsaved work is open again. Press Ctrl+S to save it.", 15000)

        self.run_task("Opening your unsaved work…", lambda: Project.open(r.file), opened)
