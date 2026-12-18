"""ui/recorder.py — Record the problem: frames of PostTerra's own visible windows (the main window, its menus, the ☰
panel, drop-down lists, tooltips and dialogs, layered as on screen) plus a drawn pointer, never the screen or other
programs and never the Recording strip; about 10 a second, at most 1280 wide, stopping by itself at 60 s."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPoint, Qt

from postterra_sketchmapper.ui import media, recorder

RED, BLUE = QtGui.QColor(200, 30, 30), QtGui.QColor(20, 40, 220)


@pytest.fixture
def main(qapp, monkeypatch):
    def never(*_a, **_k):
        raise AssertionError("the screen was grabbed")

    monkeypatch.setattr(QtGui.QScreen, "grabWindow", never)  # windows only, never a picture of the screen
    for left in qapp.topLevelWidgets():  # a window an earlier test left showing would be drawn into the frames
        left.hide()
    w = QtWidgets.QWidget()
    w.setStyleSheet("background: rgb(200, 30, 30);")
    w.setAttribute(Qt.WA_StyledBackground, True)
    w.setGeometry(100, 100, 400, 300)
    w.show()
    qapp.processEvents()
    yield w
    w.close()
    w.deleteLater()
    qapp.processEvents()


def _close(c, x, y, colour, tol=40):
    got = QtGui.QColor(c.pixel(x, y))
    return all(abs(a - b) <= tol for a, b in zip((got.red(), got.green(), got.blue()),
                                                  (colour.red(), colour.green(), colour.blue())))


def test_a_frame_shows_a_menu_over_the_window(main, qapp):
    menu = QtWidgets.QMenu()
    menu.setStyleSheet("QMenu { background: rgb(20, 40, 220); }")
    for name in ("Open", "Save", "Close"):
        menu.addAction(name)
    menu.popup(main.mapToGlobal(QPoint(50, 40)))
    qapp.processEvents()
    try:
        img = recorder.compose_frame(main, None, None)
        assert (img.width(), img.height()) == (400, 300)
        assert _close(img, 60, 50, BLUE)  # the menu, where it is on the window
        assert _close(img, 350, 250, RED)  # the window around it
    finally:
        menu.close()
        menu.deleteLater()


def test_the_strip_and_other_programs_never_show(main, qapp):
    strip = recorder.RecordingStrip()
    strip.setStyleSheet("background: rgb(20, 40, 220);")
    strip.setAttribute(Qt.WA_StyledBackground, True)
    strip.setGeometry(110, 110, 200, 40)
    strip.show()
    qapp.processEvents()
    try:
        img = recorder.compose_frame(main, None, strip)
        assert _close(img, 50, 25, RED)  # where the strip is: the window, not the strip
        with_strip = recorder.compose_frame(main, None, None)
        assert _close(with_strip, 50, 25, BLUE)  # (it would show if not left out)
    finally:
        strip.close()
        strip.deleteLater()


def test_the_pointer_is_drawn_where_the_mouse_is(main):
    plain = recorder.compose_frame(main, None, None)
    tip = main.mapToGlobal(QPoint(200, 150))
    img = recorder.compose_frame(main, tip, None)
    assert img.pixel(203, 157) != plain.pixel(203, 157)  # inside the arrow, just below its tip
    assert img.pixel(150, 150) == plain.pixel(150, 150)  # nowhere else
    outside = recorder.compose_frame(main, main.mapToGlobal(QPoint(900, 900)), None)
    assert outside == plain


def test_frames_are_at_most_1280_wide_and_even(main, qapp):
    main.setGeometry(0, 0, 1601, 901)
    qapp.processEvents()
    img = recorder.compose_frame(main, None, None)
    assert img.width() <= 1280 and img.width() % 2 == 0 and img.height() % 2 == 0 and img.height() > 600
    main.setGeometry(0, 0, 301, 201)
    qapp.processEvents()
    small = recorder.compose_frame(main, None, None)
    assert (small.width(), small.height()) == (300, 200)


def _wait(rec, ms):
    got = {"finished": [], "failed": []}
    loop = QtCore.QEventLoop()
    rec.finished.connect(lambda p: (got["finished"].append(p), loop.quit()))
    rec.failed.connect(lambda why: (got["failed"].append(why), loop.quit()))
    QtCore.QTimer.singleShot(ms, loop.quit)
    loop.exec()
    return got


def _needs_recording():
    ok, why = media.can_record()
    if not ok:
        pytest.skip(why)


def test_a_short_recording_makes_an_mp4(main, tmp_path):
    _needs_recording()
    rec = recorder.ProblemRecorder()
    out = tmp_path / "problem.mp4"
    assert rec.start(main, str(out))
    QtCore.QTimer.singleShot(1000, rec.stop)
    got = _wait(rec, 20000)
    assert got == {"finished": [str(out)], "failed": []}
    assert out.is_file() and out.stat().st_size > 0


def test_it_stops_by_itself_at_60_seconds(main, tmp_path, monkeypatch):
    _needs_recording()
    monkeypatch.setattr(recorder, "MAX_SECONDS", 0.3)
    rec = recorder.ProblemRecorder()
    assert rec.start(main, str(tmp_path / "p.mp4"))
    got = _wait(rec, 20000)
    assert got["finished"] == [str(tmp_path / "p.mp4")]


def test_closing_while_recording_leaves_nothing(main, tmp_path):
    _needs_recording()
    rec = recorder.ProblemRecorder()
    out = tmp_path / "gone.mp4"
    assert rec.start(main, str(out))
    QtCore.QTimer.singleShot(400, rec.cancel)
    got = _wait(rec, 3000)
    assert got["finished"] == [] and not out.exists()


def test_recording_says_why_when_it_cannot(main, tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "can_record", lambda: (False, "no encoder here"))
    rec = recorder.ProblemRecorder()
    failed = []
    rec.failed.connect(failed.append)
    assert rec.start(main, str(tmp_path / "x.mp4")) is False and failed == ["no encoder here"]


def test_the_video_is_kept_small(main, tmp_path):
    _needs_recording()
    rec = recorder.ProblemRecorder()
    assert rec.start(main, str(tmp_path / "s.mp4"))
    try:
        assert 0 < rec._recorder.videoBitRate() <= 1_000_000  # a minute stays well under 25 MB
    finally:
        rec.cancel()
        _wait(rec, 3000)
