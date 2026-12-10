"""ui/media.py: Qt's FFmpeg video encoder loads, so PostTerra can record its own window as an MP4. Without the preload
Qt quietly falls back to its "windows" backend, which cannot record from pictures ("Failed to start recording")."""
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui import media


def test_load_ffmpeg_is_idempotent():
    assert media.load_ffmpeg() == media.load_ffmpeg()


def test_can_record_says_why_when_it_cannot(monkeypatch):
    monkeypatch.setattr(media, "load_ffmpeg", lambda: False)
    ok, why = media.can_record()
    assert ok is False and why.strip()


def _record(frames: list, path: Path, timeout_ms: int = 20000) -> list:
    """Send *frames* (QImages) through Qt's recorder into *path*; the errors it reported."""
    from PySide6 import QtMultimedia as M

    size = frames[0].size()
    session = M.QMediaCaptureSession()
    inp = M.QVideoFrameInput(M.QVideoFrameFormat(size, M.QVideoFrameFormat.PixelFormat.Format_RGBA8888))
    session.setVideoFrameInput(inp)
    rec = M.QMediaRecorder()
    session.setRecorder(rec)
    rec.setMediaFormat(M.QMediaFormat(M.QMediaFormat.FileFormat.MPEG4))
    rec.setOutputLocation(QtCore.QUrl.fromLocalFile(str(path)))
    errors, sent = [], [0]
    loop = QtCore.QEventLoop()
    rec.errorOccurred.connect(lambda _e, s: (errors.append(s), loop.quit()))

    def send():
        while sent[0] < len(frames):
            f = M.QVideoFrame(frames[sent[0]].convertToFormat(QtGui.QImage.Format_RGBA8888))
            f.setStartTime(sent[0] * 100000)
            f.setEndTime((sent[0] + 1) * 100000)
            if not inp.sendVideoFrame(f):
                return
            sent[0] += 1
        if rec.recorderState() == M.QMediaRecorder.RecorderState.RecordingState:
            rec.stop()

    inp.readyToSendVideoFrame.connect(send)
    rec.recorderStateChanged.connect(
        lambda s: loop.quit() if s == M.QMediaRecorder.RecorderState.StoppedState and sent[0] else None)
    rec.record()
    QtCore.QTimer.singleShot(0, send)
    QtCore.QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    return errors


def test_frames_become_an_mp4(qapp, tmp_path):
    ok, why = media.can_record()
    if not ok:
        pytest.skip(why)
    frames = []
    for i in range(5):
        img = QtGui.QImage(320, 240, QtGui.QImage.Format_RGBA8888)
        img.fill(QtGui.QColor(20 * i, 90, 60))
        frames.append(img)
    out = tmp_path / "t.mp4"
    assert _record(frames, out) == []
    assert out.is_file() and out.stat().st_size > 0
