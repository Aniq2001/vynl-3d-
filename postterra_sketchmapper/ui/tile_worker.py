"""Draws the pictures of the ready-made pieces in a helper program of its own.

Building a detailed piece is Python work from start to end. On a background thread it fights the window for Python's
one lock, and the first look at a kind with 90 pieces made the window stop answering. A second Python has a lock of
its own, and runs below the window's priority, so the window stays free however much there is to draw.

It is rarely needed: a picture of each piece ships with the app (ui/designs_panel.ready_picture). The helper draws a
piece whose code has changed since. It starts with the first picture asked for and stops by itself after a minute
with nothing to do, or when the app closes. When it can't be started, draw() gives None and the caller draws the
picture itself, as before.

One line in, {"key", "size", "dpr"}; one line out, {"png": base64} or {"error": text}."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import shiboken6
from PySide6 import QtCore, QtGui

IDLE_S = 60.0  # the helper stops after this long with nothing to draw
SLOW_S = 60.0  # a picture that takes longer is given up (the slowest piece takes about 1 s)


def command() -> list:
    """How the helper is started. In the packaged app sys.executable is the app's own exe, which runs "-c" code as
    Python does (tools/build_package.run_bundled)."""
    return [sys.executable, "-c", "from postterra_sketchmapper.ui.tile_worker import serve; serve()"]


class Painter:
    """The helper program, as the app sees it. draw() is for background threads: it waits for the picture."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()  # one picture at a time
        self.closed = self.broken = False
        self.used = 0.0  # when it last drew something (time.monotonic)
        self.timer = None  # the one waiting to see whether it can stop

    def draw(self, key: str, size: int, dpr: float) -> QtGui.QImage | None:
        """The picture of piece *key*, or None when the helper can't make it."""
        with self.lock:
            for _try in range(2):  # it may have stopped for want of work: started again once
                if self.closed or self.broken or not self._start():
                    return None
                answer = self._ask({"key": key, "size": int(size), "dpr": float(dpr)})
                if answer is not None:
                    break
                self._stop()
            else:
                self.broken = not self.closed  # twice without an answer: not tried for every picture to come
                return None
            self.used = time.monotonic()
            self._rest_later()
        img = QtGui.QImage.fromData(base64.b64decode(answer.get("png", "")))
        if img.isNull():
            return None
        img.setDevicePixelRatio(dpr)
        return img

    def _start(self) -> bool:
        if self.proc is not None and self.proc.poll() is None:
            return True
        root = str(Path(__file__).resolve().parent.parent.parent)
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
        flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        try:
            self.proc = subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, env=env, creationflags=flags)
        except OSError:
            self.proc, self.broken = None, True
            return False
        return True

    def _ask(self, what: dict) -> dict | None:
        """The helper's answer; None when it stopped or took too long."""
        proc = self.proc
        watch = threading.Timer(SLOW_S, proc.kill)
        watch.daemon = True
        watch.start()
        try:
            proc.stdin.write(json.dumps(what).encode() + b"\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            return json.loads(line) if line.endswith(b"\n") else None
        except (OSError, ValueError):
            return None
        finally:
            watch.cancel()

    def _rest_later(self, wait: float | None = None) -> None:
        """Have _rest look in later (one timer at a time, however many pictures are drawn)."""
        if wait is None and self.timer is not None:
            return
        self.timer = threading.Timer(IDLE_S if wait is None else wait, self._rest)
        self.timer.daemon = True
        self.timer.start()

    def _rest(self) -> None:
        """Nothing was drawn for a while: the helper stops (it holds about 150 MB), and starts again when needed."""
        with self.lock:
            left = self.used + IDLE_S - time.monotonic()
            if left > 0.05 and not self.closed:
                self._rest_later(left)
                return
            self.timer = None
            self._stop()

    def _stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass
        proc.wait(5)

    def close(self) -> None:
        """The app is closing: the helper goes, and a picture being waited for is given up."""
        self.closed = True
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.kill()  # whoever waits in _ask gets the end of the stream, and lets go of the lock
        with self.lock:
            self._stop()


# ---------------------------------------------------------------- the app's one helper
_painter: Painter | None = None
_asker: "_Asker | None" = None
_one = threading.Lock()


def _the_painter() -> Painter:
    global _painter
    with _one:
        if _painter is None:
            _painter = Painter()
        return _painter


def draw(key: str, size: int, dpr: float) -> QtGui.QImage | None:
    """The picture of piece *key* from the helper program (waits for it: background threads only), or None."""
    return _the_painter().draw(key, size, dpr)


class _Asker(QtCore.QObject):
    """Draws in the background for a widget, and brings the picture back to the window's thread."""

    made = QtCore.Signal(object, object)  # done, QImage

    def __init__(self, app):
        super().__init__(app)
        self.pool = QtCore.QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.made.connect(self._give)
        app.aboutToQuit.connect(self._close)

    def _give(self, done, img):
        done(img)

    def _close(self):
        self.pool.clear()
        _the_painter().close()
        self.pool.waitForDone(5000)


def later(key: str, size: int, dpr: float, done) -> None:
    """done(QImage) on the window's thread once the picture is drawn. Call it from the window's thread."""
    global _asker
    app = QtCore.QCoreApplication.instance()
    if _asker is None or not shiboken6.isValid(_asker):
        _asker = _Asker(app)
    asker = _asker

    def work():
        from .designs_panel import design_image

        img = design_image(key, size, dpr)
        try:
            asker.made.emit(done, img)
        except RuntimeError:  # the app is gone
            pass

    asker.pool.start(work)


# ---------------------------------------------------------------- the helper program itself
def serve() -> None:
    """The helper's loop: draws what it is asked, until the app closes the pipe (or is gone). One thread only: on
    Windows, while a thread waits on the pipe, anything else that looks at it waits too, and some libraries do as
    they load."""
    say = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - whatever a library prints must not look like an answer
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(["tiles"])  # noqa: F841 - kept while drawing
    from .designs_panel import _draw_design

    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            break
        try:
            q = json.loads(line)
            img = _draw_design(q["key"], int(q["size"]), float(q["dpr"]))
            buf = QtCore.QBuffer()
            buf.open(QtCore.QIODevice.WriteOnly)
            img.save(buf, "PNG")
            answer = {"png": base64.b64encode(bytes(buf.data())).decode()}
        except Exception as e:  # noqa: BLE001 - told to the app, which draws this one itself
            answer = {"error": f"{type(e).__name__}: {e}"}
        say.write(json.dumps(answer).encode() + b"\n")
        say.flush()
