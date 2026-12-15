"""Record the problem (Send feedback…): a short silent MP4 of PostTerra itself.

Each frame is drawn from PostTerra's own windows, never from the screen: the main window, then every other visible
PostTerra window on top of it where it sits (its menus, the ☰ panel, drop-down lists, tooltips and dialogs), then the
pointer as a drawn arrow. The desktop and other programs never show, and neither does the Recording strip. About
10 frames a second, at most 1280 wide, no sound; it stops by itself after MAX_SECONDS. Frames are encoded by Qt
Multimedia's FFmpeg backend (H.264 in MP4), which ui.media makes load.
"""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPoint, QRect, Qt, Signal

from .media import can_record

MAX_SECONDS = 60
FPS = 10
MAX_WIDTH = 1280
BITRATE = 450_000  # bits a second
_STEP_US = 1_000_000 // FPS

_ON_TOP = (Qt.Popup, Qt.ToolTip)  # drawn last: they float over everything else


def _windows(main: QtWidgets.QWidget, leave_out) -> list:
    """PostTerra's visible windows other than *main* and *leave_out*, bottom first: windows and dialogs, then
    menus and drop-downs, then tooltips."""
    found = []
    for i, w in enumerate(QtWidgets.QApplication.topLevelWidgets()):
        if w is main or w is leave_out or not w.isVisible() or w.width() <= 0 or w.height() <= 0:
            continue
        if leave_out is not None and leave_out.isAncestorOf(w):
            continue
        kind = w.windowType()
        rank = 2 if kind == Qt.ToolTip else 1 if kind == Qt.Popup else 0
        found.append((rank, w.isActiveWindow(), i, w))
    found.sort(key=lambda x: x[:3])
    return [w for *_rest, w in found]


def _arrow(p: QtGui.QPainter, tip: QPoint) -> None:
    x, y = tip.x(), tip.y()
    path = QtGui.QPainterPath()
    path.moveTo(x, y)
    for dx, dy in ((0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)):
        path.lineTo(x + dx, y + dy)
    path.closeSubpath()
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    p.setPen(QtGui.QPen(QtGui.QColor(20, 22, 28), 1.4))
    p.setBrush(QtGui.QColor(255, 255, 255))
    p.drawPath(path)


def compose_frame(main: QtWidgets.QWidget, pointer: QPoint | None, leave_out: QtWidgets.QWidget | None,
                  max_width: int = MAX_WIDTH) -> QtGui.QImage:
    """One frame: *main* (its own drawing, 3D view included), PostTerra's other visible windows over it where they
    are, and an arrow at *pointer* (a screen position; None or outside: no arrow). Never *leave_out* (the Recording
    strip). At most *max_width* wide, both sides even (the video encoder needs them so)."""
    size = main.size()
    img = QtGui.QImage(size, QtGui.QImage.Format_RGB32)
    img.fill(main.palette().color(QtGui.QPalette.Window))
    origin = main.mapToGlobal(QPoint(0, 0))
    p = QtGui.QPainter(img)
    try:
        p.drawPixmap(QRect(QPoint(0, 0), size), main.grab())
        frame = QRect(QPoint(0, 0), size)
        for w in _windows(main, leave_out):
            at = w.mapToGlobal(QPoint(0, 0)) - origin
            where = QRect(at, w.size())
            if where.intersects(frame):
                p.drawPixmap(where, w.grab())
        if pointer is not None:
            tip = pointer - origin
            if frame.contains(tip):
                _arrow(p, tip)
    finally:
        p.end()
    if img.width() > max_width:
        img = img.scaledToWidth(max_width, Qt.SmoothTransformation)
    w, h = img.width() - img.width() % 2, img.height() - img.height() % 2
    if (w, h) != (img.width(), img.height()):
        img = img.copy(0, 0, max(2, w), max(2, h))
    return img


class RecordingStrip(QtWidgets.QWidget):
    """The small bar shown while recording: "● Recording 0:12" and Stop. Esc stops only while it has the focus, so
    a user showing Esc in PostTerra is recorded, not stopped. Never in the video."""
    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setObjectName("RecordingStrip")
        self.setAccessibleName("Recording the problem")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(12, 6, 8, 6)
        self.label = QtWidgets.QLabel()
        self.label.setObjectName("RecordingStripTime")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setObjectName("RecordingStripStop")
        self.stop_btn.setToolTip("Stop recording and add the video to the report")
        self.stop_btn.clicked.connect(self.stop_requested)
        row.addWidget(self.label)
        row.addSpacing(10)
        row.addWidget(self.stop_btn)
        self.show_time(0)

    def show_time(self, seconds: float) -> None:
        s = int(seconds)
        self.label.setText(f"● Recording {s // 60}:{s % 60:02d}  (stops by itself at {MAX_SECONDS // 60}:"
                           f"{int(MAX_SECONDS) % 60:02d})")

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.stop_requested.emit()
            return
        super().keyPressEvent(e)


class ProblemRecorder(QtCore.QObject):
    """Records *main* (and PostTerra's windows over it) into an MP4 at *path*. finished(path) once the file is
    complete; failed(reason) when it could not record. cancel() stops and deletes the file (no finished)."""
    finished = Signal(str)
    failed = Signal(str)
    tick = Signal(float)  # seconds recorded so far, about 10 times a second

    def __init__(self, parent=None, leave_out: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.leave_out = leave_out
        self._main = None
        self._path = ""
        self._session = self._input = self._recorder = None
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1000 // FPS)
        self._timer.timeout.connect(self._grab)
        self._clock = QtCore.QElapsedTimer()
        self._size = None
        self._pending = None  # the newest frame not yet taken by the encoder
        self._last_us = -1
        self._cancelled = self._stopping = self._over = False

    @property
    def seconds(self) -> float:
        return self._clock.elapsed() / 1000 if self._clock.isValid() else 0.0

    @property
    def seconds_left(self) -> float:
        return max(0.0, MAX_SECONDS - self.seconds)

    def is_recording(self) -> bool:
        return self._recorder is not None and not self._over

    def start(self, main: QtWidgets.QWidget, path: str) -> bool:
        ok, why = can_record()
        if not ok:
            self.failed.emit(why)
            return False
        from PySide6 import QtMultimedia as M

        self._main, self._path = main, str(path)
        first = compose_frame(main, QtGui.QCursor.pos(), self.leave_out)
        self._size = first.size()
        self._session = M.QMediaCaptureSession(self)
        self._input = M.QVideoFrameInput(M.QVideoFrameFormat(self._size,
                                                             M.QVideoFrameFormat.PixelFormat.Format_RGBA8888), self)
        self._session.setVideoFrameInput(self._input)
        self._recorder = M.QMediaRecorder(self)
        self._session.setRecorder(self._recorder)
        fmt = M.QMediaFormat(M.QMediaFormat.FileFormat.MPEG4)
        fmt.setVideoCodec(M.QMediaFormat.VideoCodec.H264)
        self._recorder.setMediaFormat(fmt)
        self._recorder.setVideoFrameRate(FPS)
        self._recorder.setEncodingMode(M.QMediaRecorder.EncodingMode.AverageBitRateEncoding)
        self._recorder.setVideoBitRate(BITRATE)  # about 3.5 MB a minute: a full minute stays far under 25 MB
        self._recorder.setOutputLocation(QtCore.QUrl.fromLocalFile(self._path))
        self._recorder.errorOccurred.connect(self._error)
        self._recorder.recorderStateChanged.connect(self._state)
        self._input.readyToSendVideoFrame.connect(self._send)
        self._recorder.record()
        self._clock.start()
        self._pending = (0, first)
        self._timer.start()
        QtCore.QTimer.singleShot(0, self, self._send)
        return True

    def _grab(self) -> None:
        if self._over or self._stopping:
            return
        if self.seconds >= MAX_SECONDS:
            self.stop()
            return
        try:
            img = compose_frame(self._main, QtGui.QCursor.pos(), self.leave_out)
        except RuntimeError:  # the window went
            self.cancel()
            return
        if img.size() != self._size:  # the window changed size: the video keeps its first size
            img = img.scaled(self._size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self._pending = (self._clock.elapsed() * 1000, img)
        self.tick.emit(self.seconds)
        self._send()

    def _send(self) -> None:
        if self._pending is None or self._input is None or self._over:
            return
        from PySide6 import QtMultimedia as M

        at_us, img = self._pending
        at_us = max(at_us, self._last_us + _STEP_US)
        frame = M.QVideoFrame(img.convertToFormat(QtGui.QImage.Format_RGBA8888))
        frame.setStartTime(at_us)
        frame.setEndTime(at_us + _STEP_US)
        if self._input.sendVideoFrame(frame):  # else the encoder is busy: the next frame goes when it is ready
            self._pending, self._last_us = None, at_us

    def stop(self) -> None:
        """Stop and finish the file (finished(path) follows)."""
        if self._recorder is None or self._stopping or self._over:
            return
        self._stopping = True
        self._timer.stop()
        self._send()
        self._recorder.stop()

    def cancel(self) -> None:
        """Stop and throw the recording away: no file, no finished."""
        self._cancelled = True
        if self._recorder is None or self._over:
            self._remove_file()
            return
        if not self._stopping:
            self.stop()

    def _state(self, state) -> None:
        from PySide6 import QtMultimedia as M

        if state != M.QMediaRecorder.RecorderState.StoppedState or self._over or not self._stopping:
            return
        self._over = True
        if self._cancelled:
            self._remove_file()
        elif os.path.isfile(self._path) and os.path.getsize(self._path) > 0:
            self.finished.emit(self._path)
        else:
            self.failed.emit("The recording could not be saved.")

    def _error(self, _error, text: str) -> None:
        if self._over:
            return
        self._over = True
        self._timer.stop()
        self._remove_file()
        if not self._cancelled:
            self.failed.emit(f"The recording stopped: {text or 'the video encoder failed'}.")

    def _remove_file(self) -> None:
        try:
            if self._path and os.path.isfile(self._path):
                os.remove(self._path)
        except OSError:
            pass
