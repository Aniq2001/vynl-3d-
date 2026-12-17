"""Verify the 'Powered by Esri' / map credit overlay banner stays hidden everywhere."""
import io

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore, QtGui

from postterra_sketchmapper import osm
from postterra_sketchmapper.ui import mappicker as mp
from postterra_sketchmapper.ui.maplayer import MAP_NAME


KUCHING = (1.5597561, 110.345397)


def _png_bytes(rgb=(120, 140, 160)):
    buf = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), rgb, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeMapService:
    """Offline stand-in for satellite imagery and terrain height tiles."""

    def __init__(self):
        self.tile_png = _png_bytes((120, 140, 160))
        self.height_png = _png_bytes((128, 0, 0))  # 0 m flat terrarium tile
        self.asked = []

    def __call__(self, req, timeout=None):
        url = req.full_url
        self.asked.append(url)
        return io.BytesIO(self.height_png if "terrarium" in url else self.tile_png)


class _FakePickerFetcher:
    """Offline stand-in for MapPicker tiles with a uniform solid colour."""

    def __init__(self, color=(40, 90, 200)):
        self.color = color
        self.tile_bytes = _png_bytes(color)
        self.tiles = []

    def tile(self, key, url, done):
        self.tiles.append(url)
        done(self.tile_bytes, False)

    def get(self, url, done):
        done(None, False)

    def keep_only(self, keys):
        return []

    def stop(self):
        pass


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._map_opener = _FakeMapService()
    yield w
    w._may_close = lambda *a: True
    w.close()


def _assert_credit_hidden(win):
    assert hasattr(win, "map_credit")
    assert not win.map_credit.GetVisibility(), "map_credit actor must stay hidden"
    text = win.map_credit.GetInput() or ""
    assert text == "" and "Esri" not in text and "Powered by" not in text


def test_viewport_map_credit_stays_hidden_on_startup_map_load_and_theme_switch(win):
    # 1. Startup
    _assert_credit_hidden(win)

    # 2. Displaying the satellite map layer
    win.map_wanted = True
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.map_follow(now=True)
    actor = win.plotter.actors.get(MAP_NAME)
    assert actor is not None and actor.GetVisibility(), "satellite map layer should be visible"
    _assert_credit_hidden(win)

    # 3. Switching themes (calls _colour_credit) must not make map_credit visible
    start_theme = win.theme_name
    other_theme = "dark" if start_theme != "dark" else "light"
    win.set_theme(other_theme)
    _assert_credit_hidden(win)
    win.set_theme(start_theme)
    _assert_credit_hidden(win)

    # 4. Toggling terrain heights on and off must keep map_credit hidden
    win.set_map_terrain(True)
    assert win.plotter.actors.get(MAP_NAME) is not None
    _assert_credit_hidden(win)
    win.set_map_terrain(False)
    _assert_credit_hidden(win)

    # 5. Hiding and re-enabling the map layer must keep map_credit hidden
    win.set_map_wanted(False, save=False)
    assert win.plotter.actors.get(MAP_NAME) is None
    _assert_credit_hidden(win)
    win.set_map_wanted(True, save=False)
    assert win.plotter.actors.get(MAP_NAME) is not None
    _assert_credit_hidden(win)


def test_osm_credit_constant_and_picker_sources_remain_intact():
    assert "Esri" in osm.CREDIT
    for key in ("streets", "satellite"):
        assert key in mp.SOURCES
        for field in ("name", "url", "max_zoom", "credit"):
            assert field in mp.SOURCES[key]


@pytest.mark.parametrize("source", ["satellite", "streets"])
def test_mappicker_does_not_render_credit_overlay(qapp, source):
    tile_rgb = (40, 90, 200)
    w = mp.MapPicker(fetcher=_FakePickerFetcher(tile_rgb))
    try:
        w.resize(640, 480)
        w.set_source(source)
        w.center_on(KUCHING[0], KUCHING[1], 16)
        w.grab()  # triggers tile load
        img = w.grab().toImage()

        # Previously _paint_credit drew a 20px-tall glass pill in the bottom-right corner
        # at y in [height - MARGIN - 20, height - MARGIN], x near [width - MARGIN - 200, width - MARGIN].
        expected = QtGui.QColor(*tile_rgb)
        for dx in (20, 60, 120, 180):
            x = w.width() - w.MARGIN - dx
            y = w.height() - w.MARGIN - 10
            assert img.pixelColor(x, y) == expected, f"unexpected overlay pixel at ({x}, {y}) for {source}"

        # Direct _paint_credit call is a no-op and draws nothing onto a blank canvas
        canvas = QtGui.QImage(640, 480, QtGui.QImage.Format_RGB32)
        canvas.fill(expected)
        before = bytes(canvas.constBits())
        p = QtGui.QPainter(canvas)
        w._paint_credit(p)
        p.end()
        assert bytes(canvas.constBits()) == before
    finally:
        w.deleteLater()
