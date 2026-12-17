"""The pictures of the ready-made pieces: one of each ships with the app (icons/design_pictures, drawn by
tools/draw_design_pictures.py), so a kind with 90 pieces opens at once; a piece whose code has changed since is drawn
again, in a helper program of its own (ui/tile_worker.py), so the window stays free."""
import threading
import time

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.ui import designs_panel as dp
from postterra_sketchmapper.ui import tile_worker as tw


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def no_kept(monkeypatch, tmp_path):
    """No drawing kept on this PC from before."""
    monkeypatch.setattr(dp, "_tile_files", lambda key, size, dpr: [tmp_path / f"{key}-{size}-{dpr:g}.png"])
    dp.design_pixmap.cache_clear()
    yield tmp_path
    dp.design_pixmap.cache_clear()


def pixels(img: QtGui.QImage) -> np.ndarray:
    """(h, w, 3): the picture on white."""
    out = QtGui.QImage(img.size(), QtGui.QImage.Format_RGB888)
    out.fill(QtCore.Qt.white)
    plain = QtGui.QImage(img)
    plain.setDevicePixelRatio(1.0)
    p = QtGui.QPainter(out)
    p.drawImage(0, 0, plain)
    p.end()
    a = np.frombuffer(out.constBits(), np.uint8).reshape(out.height(), out.bytesPerLine())
    return a[:, :out.width() * 3].reshape(out.height(), out.width(), 3).astype(float)


def in_thread(fn):
    got = []
    t = threading.Thread(target=lambda: got.append(fn()))
    t.start()
    while t.is_alive():
        QtWidgets.QApplication.processEvents()
        time.sleep(0.005)
    return got[0]


# ---------------------------------------------------------------- the pictures that ship
def test_nearly_every_piece_has_its_picture(qapp):
    """A piece changed since its picture was drawn is drawn again on the PC, so a few missing are no mistake: run
    tools/draw_design_pictures.py when many are."""
    ready = [d.key for d in ds.DESIGNS if dp.ready_picture(d.key) is not None]
    assert len(ready) >= 0.8 * len(ds.DESIGNS), "run: python tools/draw_design_pictures.py"
    assert set(dp.ready_index()) <= set(ds.BY_KEY), "run: python tools/draw_design_pictures.py"


def test_a_shipped_picture_is_used_without_building_the_piece(qapp, no_kept, monkeypatch):
    key = next(d.key for d in ds.DESIGNS if d.category == "Longhouse" and dp.ready_picture(d.key) is not None)
    monkeypatch.setattr(dp, "_draw_design", lambda *a: pytest.fail("drawn although its picture ships"))
    for size, dpr in ((dp.ICON, 2.0), (104, 2.0), (240, 2.0), (256, 1.0)):
        img = dp.design_image(key, size, dpr)
        assert (img.width(), img.height()) == (int(size * dpr),) * 2 and img.devicePixelRatio() == dpr
        assert pixels(img).std() > 5  # something is drawn on it
    assert list(no_kept.iterdir()) == []  # reading it again is as quick as a kept one: no second copy on the PC


def test_the_shipped_pictures_look_like_the_pieces(qapp):
    seen = set()
    for d in ds.DESIGNS:
        source = dp.design_source(d.key)
        if source in seen or dp.ready_picture(d.key) is None:
            continue
        seen.add(source)
        a, b = pixels(dp.ready_picture(d.key)), pixels(dp._draw_design(d.key, dp.READY_PX // 2, 2.0))
        assert np.abs(a - b).mean() < 4.0, f"{d.key}: run python tools/draw_design_pictures.py"
    assert len(seen) > 25


def test_a_piece_whose_code_changed_is_drawn_again(qapp, no_kept, monkeypatch):
    key = next(d.key for d in ds.DESIGNS if dp.ready_picture(d.key) is not None)
    monkeypatch.setattr(dp, "design_stamp", lambda _key: "another code")
    assert dp.ready_picture(key) is None
    drawn = []
    monkeypatch.setattr(dp, "_draw_design", lambda k, s, r: drawn.append(k) or dp._canvas(s, r))
    dp.design_image(key, 52, 2.0)
    assert drawn == [key]


def test_the_stamp_is_the_same_from_source_and_from_a_packaged_file(tmp_path):
    """The packaged app has compiled files only; its pictures must still match."""
    import importlib.util
    import py_compile

    src = tmp_path / "mod.py"
    src.write_bytes(b"A = 1\r\nB = 2\r\n")
    crlf = dp._source_stamp(src)
    src.write_bytes(b"A = 1\nB = 2\n")
    dp._source_stamp.cache_clear()
    out = py_compile.compile(str(src), cfile=str(tmp_path / "mod.pyc"),
                             invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    assert dp._source_stamp(src) == crlf == dp._source_stamp(tmp_path / "mod.pyc")
    assert crlf == importlib.util.source_hash(b"A = 1\nB = 2\n").hex() and out
    src.unlink()
    dp._source_stamp.cache_clear()
    assert dp._source_stamp(src) == crlf  # only mod.pyc is there, as in the packaged app


# ---------------------------------------------------------------- the helper program
@pytest.fixture
def painter(qapp):
    p = tw.Painter()
    yield p
    p.close()


def test_the_helper_draws_the_same_picture(painter):
    for key in ("bench", "door_panel"):
        img = in_thread(lambda k=key: painter.draw(k, 52, 2.0))
        assert img is not None and img.devicePixelRatio() == 2.0
        assert np.array_equal(pixels(img), pixels(dp._draw_design(key, 52, 2.0)))
    pid = painter.proc.pid
    in_thread(lambda: painter.draw("tree_palm", 52, 2.0))
    assert painter.proc.pid == pid  # one helper, kept for the next picture
    proc = painter.proc
    painter.close()
    assert proc.wait(10) is not None  # and gone with the app


def test_a_helper_that_stops_is_started_again(painter):
    assert in_thread(lambda: painter.draw("bench", 52, 2.0)) is not None
    painter.proc.kill()
    painter.proc.wait(10)
    assert in_thread(lambda: painter.draw("bench", 52, 2.0)) is not None


def test_a_helper_with_nothing_to_do_stops(painter, monkeypatch):
    monkeypatch.setattr(tw, "IDLE_S", 0.4)
    assert in_thread(lambda: painter.draw("bench", 52, 2.0)) is not None
    proc = painter.proc
    assert proc.wait(10) is not None
    monkeypatch.setattr(tw, "IDLE_S", 60.0)
    assert in_thread(lambda: painter.draw("bench", 52, 2.0)) is not None  # and starts again when needed


def test_without_a_helper_the_picture_is_drawn_here(painter, monkeypatch):
    monkeypatch.setattr(tw, "command", lambda: ["no-such-program-anywhere"])
    assert painter.draw("bench", 52, 2.0) is None
    t = time.time()
    assert painter.draw("bench", 52, 2.0) is None and time.time() - t < 0.5  # not tried again for each picture


def test_background_work_uses_the_helper_and_the_window_does_not_wait_for_one(qapp, no_kept, monkeypatch):
    monkeypatch.setattr(dp, "ready_picture", lambda _key: None)
    asked, drawn = [], []
    monkeypatch.setattr(tw, "draw", lambda k, s, r: asked.append(k) or dp._canvas(s, r))
    monkeypatch.setattr(dp, "_draw_design", lambda k, s, r: drawn.append(k) or dp._canvas(s, r))
    in_thread(lambda: dp.design_image("bench", 52, 2.0))
    assert asked == ["bench"] and drawn == []
    dp.design_image("gate", 52, 2.0)  # on the window's thread: starting a helper would take longer than drawing
    assert asked == ["bench"] and drawn == ["gate"]


# ---------------------------------------------------------------- the Designs panel
def test_a_tile_still_to_draw_does_not_hold_up_the_window(qapp, no_kept, monkeypatch):
    monkeypatch.setattr(dp, "ready_picture", lambda _key: None)
    hold = threading.Event()
    real = dp._draw_design

    def slow(key, size, dpr):
        assert threading.current_thread() is not threading.main_thread(), "drawn on the window's thread"
        hold.wait(10)
        return real(key, size, dpr)

    monkeypatch.setattr(tw, "draw", slow)
    tile = dp.DesignTile(ds.design("bench"))
    t = time.time()
    tile.ensure_icon()
    assert time.time() - t < 0.5 and not tile.icon().isNull()  # its placeholder, at once
    before = tile.icon().cacheKey()
    hold.set()
    end = time.time() + 10
    while tile.icon().cacheKey() == before and time.time() < end:
        qapp.processEvents()
        time.sleep(0.005)
    assert tile.icon().cacheKey() != before and tile._drawn
    tile.deleteLater()
