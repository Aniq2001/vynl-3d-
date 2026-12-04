"""The map for placing the design on Earth (ui/mappicker.py): tile maths, typed coordinates and links, the place
search and ground height answers, and the map widget itself, drawn off-screen with made-up tiles (no network)."""
import json
import math

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui import mappicker as mp


class FakeFetcher:
    """Stands in for the internet: plain blue tiles (or nothing, offline) and canned web answers."""

    def __init__(self, offline=False, answers=None):
        self.offline = offline
        self.answers = answers or {}
        self.tiles, self.gets = [], []

    def tile(self, key, url, done):
        self.tiles.append(url)
        done(None, True) if self.offline else done(png((40, 90, 200)), False)

    def get(self, url, done):
        self.gets.append(url)
        for part, data in self.answers.items():
            if part in url:
                return done(data, False)
        return done(None, self.offline)

    def keep_only(self, keys):
        return []

    def stop(self):
        pass


def png(color):
    img = QtGui.QImage(256, 256, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(*color))
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


@pytest.fixture
def picker(qapp):
    w = mp.MapPicker(fetcher=FakeFetcher())
    w.resize(640, 480)
    yield w
    w.deleteLater()


def mouse(widget, kind, pos, modifiers=QtCore.Qt.NoModifier):
    types = {"press": QtCore.QEvent.MouseButtonPress, "move": QtCore.QEvent.MouseMove,
             "release": QtCore.QEvent.MouseButtonRelease}
    button = QtCore.Qt.NoButton if kind == "move" else QtCore.Qt.LeftButton
    pos = QtCore.QPointF(*pos)
    ev = QtGui.QMouseEvent(types[kind], pos, widget.mapToGlobal(pos), button, QtCore.Qt.LeftButton, modifiers)
    QtWidgets.QApplication.sendEvent(widget, ev)


def drag(widget, start, end, steps=6, modifiers=QtCore.Qt.NoModifier):
    mouse(widget, "press", start)
    for k in range(1, steps + 1):
        t = k / steps
        mouse(widget, "move", (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t), modifiers)
    mouse(widget, "release", end)


# ---------------------------------------------------------------- maths and text
def test_web_mercator_goes_there_and_back():
    for lon, lat, z in ((0, 0, 0), (110.3441, 1.5583, 17), (-74.0445, 40.6892, 12), (151.2, -33.86, 5)):
        x, y = mp.lonlat_to_world(lon, lat, z)
        back = mp.world_to_lonlat(x, y, z)
        assert back == pytest.approx((lon, lat), abs=1e-9)
    assert mp.lonlat_to_world(0, 0, 1) == pytest.approx((256, 256))
    assert mp.metres_per_pixel(0, 0) == pytest.approx(156543.03, rel=1e-6)
    assert mp.metres_per_pixel(60, 10) == pytest.approx(156543.03 / 1024 / 2, rel=1e-6)


@pytest.mark.parametrize("text, expected", [
    ("1.5583, 110.3441", (1.5583, 110.3441)),
    ("  -33.8568 151.2153 ", (-33.8568, 151.2153)),
    ("1.5583° N, 110.3441° E", (1.5583, 110.3441)),
    ("33.8568 S 151.2153 E", (-33.8568, 151.2153)),
    ("110.3441 E, 1.5583 N", (1.5583, 110.3441)),
    ("151.2153, -33.8568", (-33.8568, 151.2153)),  # longitude first: it can't be a latitude
    ("1°33'29.9\"N 110°20'38.8\"E", (1.558306, 110.344111)),
    ("40°41′21″N 74°02′40″W", (40.689167, -74.044444)),
    ("https://www.google.com/maps/@1.5583,110.3441,17z", (1.5583, 110.3441)),
    ("https://www.google.com/maps/place/Kuching/@1.55,110.33,14z/data=!3m1!4b1!4m6!3m5!1s0x0:0x0!8m2"
     "!3d1.5535!4d110.3593!16s", (1.5535, 110.3593)),
    ("https://maps.google.com/?q=1.5583,110.3441", (1.5583, 110.3441)),
    ("https://www.google.com/maps/search/?api=1&query=1.5583%2C110.3441", (1.5583, 110.3441)),
])
def test_typed_coordinates_and_map_links_are_understood(text, expected):
    assert mp.parse_coordinates(text) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("text", ["", "Kuching Waterfront", "Jalan Padungan 12", "95, 200", "1.5, 190"])
def test_place_names_and_nonsense_are_not_taken_for_coordinates(text):
    assert mp.parse_coordinates(text) is None


def test_search_and_height_answers_are_read_and_questions_are_encoded():
    url = mp.search_url("Jalan Tun Abang Haji Openg & Main Bazaar")
    assert url.startswith(mp.NOMINATIM + "?") and "format=jsonv2" in url and "%26" in url and " " not in url
    answer = json.dumps([
        {"display_name": "Kuching Waterfront, Kuching", "lat": "1.5604", "lon": "110.3423",
         "boundingbox": ["1.5600", "1.5609", "110.3413", "110.3449"]},
        {"display_name": "Broken", "lat": "x"},
        {"lat": "2.0", "lon": "111.0"}]).encode()
    places = mp.parse_places(answer)
    assert [p["name"] for p in places] == ["Kuching Waterfront, Kuching", "2.00000, 111.00000"]
    assert places[0]["box"] == (1.56, 1.5609, 110.3413, 110.3449) and places[1]["box"] is None
    assert mp.parse_places(b"not json") == [] and mp.parse_places(b'{"error": 1}') == []
    assert mp.parse_elevation(b'{"results": [{"elevation": 16.0}], "status": "OK"}') == 16.0
    assert mp.parse_elevation(b'{"results": [{"elevation": null}]}') is None
    assert mp.parse_elevation(b"<html>") is None
    assert mp.elevation_url(1.5583, 110.3441).endswith("locations=1.558300,110.344100")


def test_requests_to_one_server_are_at_least_a_second_apart(qapp, monkeypatch):
    monkeypatch.setattr(mp, "_last_call", {})
    f = FakeFetcher(answers={"example": b"{}"})
    got = []
    mp.polite_get(f, "https://example.org/a", lambda d, o: got.append("a"))
    mp.polite_get(f, "https://example.org/b", lambda d, o: got.append("b"))
    mp.polite_get(f, "https://other.org/c", lambda d, o: got.append("c"))
    assert got == ["a", "c"]
    QtCore.QThread.msleep(1100)
    for _ in range(5):
        qapp.processEvents()
    assert got == ["a", "c", "b"]


# ---------------------------------------------------------------- the map
def test_the_map_shows_tiles_with_their_credit_and_a_grey_grid_offline(qapp):
    w = mp.MapPicker(fetcher=FakeFetcher())
    w.resize(640, 480)
    w.center_on(1.5583, 110.3441, 16)
    w.grab()  # the first paint asks for the tiles
    assert w.fetcher.tiles and all("tile.openstreetmap.org/16/" in u for u in w.fetcher.tiles)
    img = w.grab().toImage()
    assert QtGui.QColor(img.pixel(320, 240)) == QtGui.QColor(40, 90, 200)
    assert not w.offline and "Click the map" in w.note()
    w.set_source("satellite")
    w.grab()
    assert any("World_Imagery/MapServer/tile/16/" in u for u in w.fetcher.tiles)
    off = mp.MapPicker(fetcher=FakeFetcher(offline=True))
    off.resize(640, 480)
    off.grab()
    img = off.grab().toImage()
    assert off.offline and "No internet" in off.note()
    assert QtGui.QColor(img.pixel(320, 300)).blue() < 245  # a light grey grid, not tiles
    w.deleteLater()
    off.deleteLater()


def test_a_click_puts_the_design_there_and_dragging_it_moves_it(picker):
    picker.set_design([[np.array([[0, 0], [20, 0], [20, 10], [0, 10]])]])
    picker.center_on(1.5583, 110.3441, 18)
    placed = []
    picker.placeChanged.connect(lambda lat, lon: placed.append((lat, lon)))
    mouse(picker, "press", (300, 260))
    mouse(picker, "release", (300, 260))
    ox, oy = picker._origin()
    lon, lat = mp.world_to_lonlat(ox + 300, oy + 260, picker.zoom)
    assert placed[-1] == pytest.approx((lat, lon)) and picker.place() == pytest.approx((lat, lon))
    g = picker._geometry()
    assert g.anchor.x() == pytest.approx(300) and g.anchor.y() == pytest.approx(260)
    mpp = mp.metres_per_pixel(lat, picker.zoom)
    assert g.size == pytest.approx(20 / mpp, rel=0.01)  # drawn at its true size
    # drag the building itself 80 px to the right: the place moves the same
    inside = (300 + 10 / mpp, 260 - 5 / mpp)
    drag(picker, inside, (inside[0] + 80, inside[1]))
    lat2, lon2 = picker.place()
    assert lat2 == pytest.approx(lat, abs=1e-9) and (lon2 - lon) * 111320 * math.cos(math.radians(lat)) == \
        pytest.approx(80 * mpp, rel=0.01)
    # dragging the empty map only pans it
    before = picker.place()
    drag(picker, (60, 400), (160, 420))
    assert picker.place() == before


def test_the_round_handle_turns_the_design(picker):
    picker.set_design([[np.array([[0, 0], [20, 0], [20, 10], [0, 10]])]])
    picker.center_on(1.5583, 110.3441, 18)
    picker.set_place(1.5583, 110.3441)
    turns = []
    picker.northChanged.connect(turns.append)
    g = picker._geometry()
    assert g.handle.x() == pytest.approx(g.anchor.x()) and g.handle.y() < g.anchor.y()  # straight up: +Y is north
    target = (g.anchor.x() + 100, g.anchor.y())  # pull it round to the east
    drag(picker, (g.handle.x(), g.handle.y()), target)
    assert turns[-1] == pytest.approx(90.0) and picker.north() == pytest.approx(90.0)
    e, n = picker._rings_lonlat()[0][0][2] - picker._rings_lonlat()[0][0][0]  # corner (20, 10) from (0, 0)
    assert e > 0 and n < 0  # +X now points south, +Y east
    drag(picker, picker._geometry().handle.toTuple(), (g.anchor.x() + 60, g.anchor.y() - 66),
         modifiers=QtCore.Qt.ShiftModifier)
    assert picker.north() % 15 == pytest.approx(0)


def test_the_wheel_zooms_about_the_cursor(picker):
    picker.center_on(1.5583, 110.3441, 15)
    ox, oy = picker._origin()
    under = mp.world_to_lonlat(ox + 100, oy + 120, 15)
    ev = QtGui.QWheelEvent(QtCore.QPointF(100, 120), picker.mapToGlobal(QtCore.QPointF(100, 120)),
                           QtCore.QPoint(), QtCore.QPoint(0, 240), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                           QtCore.Qt.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(picker, ev)
    assert picker.zoom == 17
    ox, oy = picker._origin()
    assert mp.world_to_lonlat(ox + 100, oy + 120, 17) == pytest.approx(under, abs=1e-9)


def test_a_scan_at_its_real_place_can_not_be_moved_and_the_view_fits_the_design(picker):
    ring = np.array([[110.3440, 1.5580], [110.3446, 1.5580], [110.3446, 1.5585], [110.3440, 1.5585]])
    picker.set_fixed([[ring]])
    assert not picker.movable
    assert picker.fit_design() and picker.zoom >= 17
    placed = []
    picker.placeChanged.connect(placed.append)
    mouse(picker, "press", (320, 240))
    mouse(picker, "release", (320, 240))
    assert not placed and picker._geometry().handle is None
    lat, lon = picker.center()
    assert lat == pytest.approx(1.55825, abs=2e-5) and lon == pytest.approx(110.3443, abs=2e-5)
    picker.set_fixed(None)
    assert picker.movable
