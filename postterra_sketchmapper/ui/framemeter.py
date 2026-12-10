"""View › Frame rate: frames per second and the time each frame of the 3D view takes to draw, in a small label over
the view's top-left corner. Off by default (POSTTERRA_FPS=1 starts it on). While off it does not listen to the view at
all; while on it only notes two clock readings per frame and rewrites its label four times a second."""
from __future__ import annotations

import time
from collections import deque

from PySide6 import QtCore, QtWidgets


class FrameStats:
    """(start, end) of the recent frames, in seconds: frames per second, mean and worst draw time of the last second."""

    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._frames: deque[tuple[float, float]] = deque()

    @property
    def count(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def add(self, start: float, end: float) -> None:
        self._frames.append((start, end))
        while len(self._frames) > 1000:  # a cap, in case nobody reads the summary
            self._frames.popleft()

    def summary(self, now: float) -> tuple[int, float, float]:
        """(frames that ended in the last second, their mean draw ms, their worst draw ms)."""
        while self._frames and self._frames[0][1] <= now - self.window_s:
            self._frames.popleft()
        if not self._frames:
            return 0, 0.0, 0.0
        ms = [(e - s) * 1000.0 for s, e in self._frames]
        return len(ms), sum(ms) / len(ms), max(ms)

    def text(self, now: float) -> str:
        fps, mean_ms, worst_ms = self.summary(now)
        return f"{fps} fps · {mean_ms:.1f} ms (worst {worst_ms:.1f})"


class FrameMeter(QtCore.QObject):
    def __init__(self, plotter, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self._plotter = plotter
        self.stats = FrameStats()
        self._start = None
        self._tags: list[int] = []
        self.label = QtWidgets.QLabel(parent)
        self.label.setObjectName("frameMeter")
        self.label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.label.setStyleSheet("QLabel#frameMeter { background: rgba(0, 0, 0, 150); color: #b8ffb0; "
                                 "font: 11px 'Consolas'; padding: 3px 6px; border-radius: 4px; }")
        self.label.move(10, 10)
        self.label.hide()
        self._timer = QtCore.QTimer(self, interval=250, timeout=self._show)

    @property
    def on(self) -> bool:
        return bool(self._tags)

    def set_on(self, on: bool) -> None:
        if bool(on) == self.on:
            return
        rw = self._plotter.ren_win
        if on:
            self._tags = [rw.AddObserver("StartEvent", self._frame_start),
                          rw.AddObserver("EndEvent", self._frame_end)]
            self._show()
            self.label.show()
            self.label.raise_()
            self._timer.start()
        else:
            for tag in self._tags:
                rw.RemoveObserver(tag)
            self._tags, self._start = [], None
            self._timer.stop()
            self.label.hide()
            self.stats.clear()

    def _frame_start(self, *_):
        self._start = time.perf_counter()

    def _frame_end(self, *_):
        if self._start is not None:
            self.stats.add(self._start, time.perf_counter())
            self._start = None

    def _show(self):
        self.label.setText(self.stats.text(time.perf_counter()))
        self.label.adjustSize()
