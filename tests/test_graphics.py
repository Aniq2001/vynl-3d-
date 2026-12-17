"""Runs on any PC: graphics quality picked from the computer (ui/graphics.py), glass that waits for the view to stop
on slow graphics, smaller textures, Designs tiles kept on disk, one style pass at start-up, few BLAS threads."""
import os
import subprocess
import sys

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui import glass, graphics
from postterra_sketchmapper.ui import theme as th


def _facts(renderer, vendor="", ram=16.0, **kw):
    return graphics.Facts(ram_gb=ram, vendor=vendor, renderer=renderer, version="4.6", max_texture=16384, **kw)


@pytest.mark.parametrize("vendor, renderer, kw, level", [
    ("NVIDIA Corporation", "NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2", {}, "high"),
    ("Intel", "Intel(R) Arc(TM) A770 Graphics", {}, "high"),  # an Arc card
    ("Intel", "Intel(R) UHD Graphics 770", {}, "balanced"),  # built into the processor
    ("Intel", "Intel(R) Arc(TM) Graphics", {}, "balanced"),  # built into a Core Ultra
    ("ATI Technologies Inc.", "AMD Radeon(TM) Graphics", {}, "balanced"),
    ("Intel", "Intel(R) HD Graphics 4000", {}, "low"),  # 2012
    ("Mesa", "llvmpipe (LLVM 15.0.7, 256 bits)", {}, "low"),  # software
    ("Microsoft Corporation", "GDI Generic", {}, "low"),
    ("VMware, Inc.", "SVGA3D; build: RELEASE", {}, "low"),
    ("NVIDIA Corporation", "NVIDIA GeForce RTX 4060", {"remote": True}, "low"),
    ("NVIDIA Corporation", "NVIDIA GeForce RTX 4060", {"virtual": True}, "low"),
    ("NVIDIA Corporation", "NVIDIA GeForce RTX 4060", {"ram": 4.0}, "low"),
    ("NVIDIA Corporation", "NVIDIA GeForce GTX 1050", {"ram": 8.0}, "balanced"),
    ("NVIDIA Corporation", "NVIDIA GeForce RTX 4060", {"gl_ok": False}, "low"),
])
def test_automatic_picks_a_level_from_the_computer(vendor, renderer, kw, level):
    ram = kw.pop("ram", 16.0)
    got, reason = graphics.judge(_facts(renderer, vendor, ram, **kw))
    assert got == level and reason  # always says why


def test_each_level_draws_lighter_than_the_one_above():
    hi, mid, lo = (graphics.PROFILES[k] for k in ("high", "balanced", "low"))
    assert (hi.glass, mid.glass, lo.glass) == ("live", "adaptive", "off")
    assert hi.peels > mid.peels > lo.peels == 0 and hi.fxaa and mid.fxaa and not lo.fxaa
    assert hi.max_texture > mid.max_texture > lo.max_texture and lo.max_points < hi.max_points
    assert hi.animations and not lo.animations


def test_textures_stay_within_the_driver_and_small_memory():
    big = _facts("NVIDIA GeForce RTX 4060", "NVIDIA Corporation")
    assert graphics.choose("high", big).max_texture == 8192
    assert graphics.choose("high", graphics.Facts(ram_gb=8, max_texture=16384)).max_texture == 2048
    assert graphics.choose("high", graphics.Facts(ram_gb=32, max_texture=4096)).max_texture == 4096
    p = graphics.choose("auto", _facts("Intel(R) UHD Graphics 770", "Intel"))
    assert p.level == "balanced" and "built-in" in p.reason
    assert graphics.choose("low", big).reason == ""  # chosen by hand: no reason to give


def test_a_level_set_by_hand_is_kept_and_the_environment_wins(monkeypatch):
    monkeypatch.delenv(graphics.ENV, raising=False)
    assert graphics.saved_level() == "auto"
    try:
        assert graphics.set_level("low").level == "low" and graphics.saved_level() == "low"
        monkeypatch.setenv(graphics.ENV, "high")
        assert graphics.saved_level() == "high"
        monkeypatch.setenv(graphics.ENV, "nonsense")
        assert graphics.saved_level() == "low"
        assert graphics.set_level("not a level").level in ("high", "balanced", "low")  # taken as auto
        assert graphics.saved_level() == "auto"
    finally:
        graphics._current = None  # other tests draw at the default (High)


def test_the_computer_facts_can_be_read():
    assert graphics.memory_gb() > 0.5
    assert isinstance(graphics.remote_session(), bool) and isinstance(graphics.virtual_machine(), bool)
    f = graphics.gather({"ok": True, "vendor": "Intel", "renderer": "Intel(R) UHD Graphics 770", "version": "3.2",
                         "max_texture": 16384})
    assert f.gl_ok and f.max_texture == 16384 and "UHD" in f.gpu()
    msg = graphics.unsupported_message(graphics.Facts(gl_ok=False, renderer="GDI Generic", version="1.1.0"))
    assert "OpenGL 3.2" in msg and "GDI Generic" in msg and "driver" in msg


def test_a_big_picture_is_averaged_down_to_the_limit():
    img = np.zeros((5000, 3000, 3), np.uint8)
    img[:, 1500:] = 200
    small = graphics.fit_texture(img, 2048)
    assert small.shape == (1666, 1000, 3) and small.dtype == np.uint8
    assert small[:, :499].max() == 0 and small[:, 501:].min() == 200  # the halves stay where they were
    tiny = np.zeros((10, 10, 4), np.uint8)
    assert graphics.fit_texture(tiny, 2048) is tiny  # fits already: untouched


def test_the_renderer_follows_the_level(qapp):
    from vtkmodules.vtkRenderingCore import vtkRenderer

    r = vtkRenderer()
    graphics.apply_to_renderer(r, graphics.PROFILES["low"])
    assert not r.GetUseFXAA() and not r.GetUseDepthPeeling()
    graphics.apply_to_renderer(r, graphics.PROFILES["balanced"])
    assert r.GetUseFXAA() and r.GetUseDepthPeeling() and r.GetMaximumNumberOfPeels() == 4


def test_the_probe_needs_no_real_screen_in_tests(qapp):
    assert graphics.probe()["ok"]  # off screen: whatever there is draws


# ------------------------------------------------------------------ glass that waits for the view to stop
class _View:
    """The render window: 400 x 200 grey pixels, running its start and end observers on render()."""

    def __init__(self):
        self.reads, self.renders, self.observers = 0, 0, {}

    def AddObserver(self, event, fn, priority=0.0):
        self.observers.setdefault(event, []).append((priority, fn))
        return 1

    def GetSize(self):
        return (400, 200)

    def GetPixelData(self, x0, y0, x1, y1, front, arr, right):
        self.reads += 1
        arr.SetNumberOfValues((x1 - x0 + 1) * (y1 - y0 + 1) * 3)
        arr.Fill(120)

    def render(self):
        self.renders += 1
        for event in ("StartEvent", "EndEvent"):
            for _, fn in sorted(self.observers.get(event, []), key=lambda t: -t[0]):
                fn(self, event)


def _moved():
    from vtkmodules.vtkRenderingCore import vtkCamera

    vtkCamera().Azimuth(10)  # any change to the scene


def _flush_deletes():
    """Delete what deleteLater() asked for now: tests run no event loop, so it would happen inside a later test."""
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    QtWidgets.QApplication.processEvents()


@pytest.fixture
def _glass(qapp):
    """make(mode) -> (window, card, view, glass). Everything made is closed and deleted when the test ends: left to
    Python's garbage collector (the glass and the fake view hold each other), a shown window with a glass timer was
    deleted at a random moment of a later test, inside another widget's constructor, and crashed the whole run."""
    made = []

    def make(mode):
        host = QtWidgets.QWidget()
        host.resize(400, 200)
        host.show()
        card = QtWidgets.QLabel("card", host)
        card.setGeometry(QtCore.QRect(250, 10, 120, 180))
        card.show()
        QtWidgets.QApplication.processEvents()
        rw = _View()
        plotter = type("P", (), {"ren_win": rw})()
        plotter.render = rw.render
        g = glass.GlassBackdrop(plotter, host, lambda: th.PALETTES["dark"])
        g.attach(card, 22, blur_radius=26, style="liquid")
        g.set_mode(mode)
        made.append((host, card, rw, g))
        return host, card, rw, g

    yield make
    for host, card, rw, g in made:
        g._catch_up.stop()
        card.removeEventFilter(g)
        rw.observers.clear()  # the cycle between the glass and the view is broken
        host.close()
        host.deleteLater()
        g.deleteLater()
    _flush_deletes()


@pytest.fixture
def _app_as_before(qapp):
    """The test may dress the app in a theme: afterwards it looks as before, and the window-glass filter that
    theme.apply() puts on the whole app is taken off again unless it was there already (left on, it painted every
    dialog of the tests after this one)."""
    from postterra_sketchmapper.ui import windowglass as wg

    had_glass = wg.installed() is not None
    sheet, palette, style = qapp.styleSheet(), QtGui.QPalette(qapp.palette()), qapp.style().name()
    name, active = qapp.property("ptTheme"), dict(th._active)
    applied = th._APPLIED.get(id(qapp))
    yield
    if not had_glass:
        wg.uninstall()
    qapp.setStyle(style)
    qapp.setPalette(palette)
    qapp.setStyleSheet(sheet)
    qapp.setProperty("ptTheme", name)
    th._active.update(active)
    if applied is None:
        th._APPLIED.pop(id(qapp), None)
    else:
        th._APPLIED[id(qapp)] = applied


def test_still_glass_keeps_its_picture_while_the_view_moves_and_reads_once_it_stops(_glass):
    host, card, rw, g = _glass("still")
    for _ in range(3):  # the view moves: nothing is read
        _moved()
        rw.render()
    assert rw.reads == 0
    g._read_again()  # it stopped: read once, from the last frame (it is up to date: nothing drawn again)
    assert rw.reads == 1 and rw.renders == 3 and g.pictures(card)[0] is not None
    _moved()
    rw.render()
    _moved()  # changed again after that frame: it is drawn once more, and that frame is read
    g._read_again()
    assert rw.renders == 5 and rw.reads == 2
    g._read_again()  # nothing waits any more
    assert rw.renders == 5 and rw.reads == 2
    assert not g.clock.changed()  # the read's own pixel array is no change: the 5 a second redraw stays idle


def test_after_a_catch_up_read_the_auto_redraw_has_nothing_to_draw(_glass):
    host, card, rw, g = _glass("still")
    rw.render()
    assert rw.reads == 0
    g._read_again()  # nothing changed since that render: read straight from the last frame
    assert rw.reads == 1 and rw.renders == 1
    assert not g.clock.changed()


def test_adaptive_glass_goes_still_once_reading_is_slow(_glass):
    host, card, rw, g = _glass("adaptive")
    g.max_fps = 1e9
    g.slow_ms = -1.0  # every read counts as slow
    for _ in range(2):
        _moved()
        rw.render()
    assert rw.reads == 2 and g.slow  # two live reads measured slow
    _moved()
    rw.render()
    assert rw.reads == 2  # now it waits for the view to stop
    g.slow_ms = 1e9
    g.set_mode("live")
    _moved()
    rw.render()
    assert rw.reads == 3  # live reads again


def test_live_glass_held_by_a_drawing_tool_reads_once_the_mouse_rests(_glass):
    """A preview line moving with the mouse changes nothing the glass shows: reading the view back for it (a few ms a
    frame) is put off until the moves stop, as when the view moves on slow graphics."""
    host, card, rw, g = _glass("live")
    g.max_fps = 1e9
    rw.render()
    assert rw.reads == 1
    with g.held():
        assert g.holding
        for _ in range(3):
            _moved()
            rw.render()
    assert not g.holding and rw.reads == 1 and g._catch_up.isActive()
    g._read_again()  # the mouse rests: read once, from the last frame
    assert rw.reads == 2 and rw.renders == 4
    _moved()
    rw.render()  # not held: live again
    assert rw.reads == 3


def _reads_in_a_second(clock, rw, fps=60):
    """Frames of a moving view at *fps* for the next second of the fake *clock*: how many times the glass read it."""
    before = rw.reads
    for _ in range(fps):
        _moved()
        rw.render()
        clock["t"] += 1.0 / fps
    return rw.reads - before


def test_live_glass_reads_the_view_ten_times_a_second_while_the_camera_is_dragged(_glass, monkeypatch):
    """The user's pick (2026-12-10): orbiting is smoother with the glass following the view 10 times a second instead
    of 20 (each read waits for the graphics card); it reads the last frame once more when the view stops."""
    host, card, rw, g = _glass("live")
    clock = {"t": 1000.0}
    monkeypatch.setattr(glass.time, "perf_counter", lambda: clock["t"])
    assert _reads_in_a_second(clock, rw) >= 15  # (at most 20 a second; 60 frames don't split evenly)
    g.camera_moving(True)
    assert 8 <= _reads_in_a_second(clock, rw) <= 10
    assert g._catch_up.isActive()  # the frames it skipped: the last one is read once the view stops
    g.camera_moving(False)
    assert _reads_in_a_second(clock, rw) >= 15


def test_glass_off_reads_nothing_and_drops_its_pictures(_glass):
    host, card, rw, g = _glass("live")
    rw.render()
    assert rw.reads == 1 and g.pictures(card)[0] is not None
    g.set_mode("off")
    assert g.pictures(card) == (None, None)
    _moved()
    rw.render()
    g._read_again()
    assert rw.reads == 1
    g.set_mode("live")  # back on: read again (once the view is still)
    g._read_again()
    assert rw.reads == 2


# ------------------------------------------------------------------ a quick start
def test_designs_tiles_are_kept_on_disk_and_the_first_kind_waits_until_shown(qapp, monkeypatch):
    from postterra_sketchmapper import designs as ds
    from postterra_sketchmapper.ui import designs_panel as dp

    dp.design_pixmap.cache_clear()
    first = ds.in_category(ds.CATEGORIES[0])
    panel = dp.DesignsPanel()
    assert all(not panel.tiles[d.key]._drawn for d in first)  # nothing drawn while the window is made
    assert [t.key for t in panel._waiting] == [d.key for d in first]
    with monkeypatch.context() as m:
        m.setattr(dp, "ready_picture", lambda key: None)  # a piece whose picture does not ship: drawn, and kept
        pm = dp.design_pixmap(first[0].key)
    kept = dp._tile_files(first[0].key, dp.ICON, 2.0)[-1]
    assert kept.is_file() and dp.drawing_stamp() in str(kept)
    dp.design_pixmap.cache_clear()
    again = dp.design_pixmap(first[0].key)  # from disk now
    assert again.size() == pm.size() and again.toImage() == pm.toImage().convertToFormat(again.toImage().format())
    panel2 = dp.DesignsPanel()
    assert panel2.tiles[first[0].key]._drawn and panel2.tiles[first[0].key] not in panel2._waiting
    panel.show()
    for _ in range(len(first) + 3):
        QtWidgets.QApplication.processEvents()
    assert all(panel.tiles[d.key]._drawn for d in first) and not panel._waiting
    panel.close()
    panel.deleteLater()
    panel2.deleteLater()
    _flush_deletes()


def test_the_same_theme_given_again_restyles_nothing(qapp, monkeypatch, _app_as_before):
    from postterra_sketchmapper.ui import appearance

    calls = []
    real = th._restyle
    monkeypatch.setattr(th, "_restyle", lambda *a: (calls.append(1), real(*a)))
    th._APPLIED.clear()
    th.apply(qapp, appearance.preset("light"))
    th.apply(qapp, appearance.preset("light"))
    assert len(calls) == 1
    th.apply(qapp, appearance.preset("dark"))
    assert len(calls) == 2
    qapp.setStyleSheet("")  # someone else changed it: the theme is given in full again
    th.apply(qapp, appearance.preset("dark"))
    assert len(calls) == 3


def test_numpy_starts_with_a_few_blas_threads():
    code = "import postterra_sketchmapper, os, numpy; print(os.environ['OPENBLAS_NUM_THREADS'])"
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr
    assert 1 <= int(out.stdout.split()[-1]) <= 4
    env["OPENBLAS_NUM_THREADS"] = "12"  # set outside the app: kept
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert out.stdout.split()[-1] == "12"
