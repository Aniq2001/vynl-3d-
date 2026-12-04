"""The Maps and GIS part of the window: Location dialog, map export buttons, and the SketchUp set-up dialog."""
import zipfile

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely.geometry import box

pytest.importorskip("pyproj")

from postterra_sketchmapper import skp  # noqa: E402
from postterra_sketchmapper.geo import Location, LocationError  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402
from postterra_sketchmapper.ui import store  # noqa: E402
from postterra_sketchmapper.ui.maptools import MAP_FORMATS, MapTools  # noqa: E402


class _Log:
    def __init__(self):
        self.lines = []

    def log(self, text):
        self.lines.append(text)


class FakeFetcher:
    """Stands in for the internet: plain tiles, and canned answers for web requests (by a part of their address)."""

    def __init__(self, answers=None, offline=False):
        self.answers = answers or {}
        self.offline = offline
        self.tiles, self.gets = [], []

    def tile(self, key, url, done):
        self.tiles.append(url)
        done(None, True) if self.offline else done(_png(), False)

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


def _png(color=(170, 200, 230)):
    img = QtGui.QImage(256, 256, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(*color))
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


class Host(MapTools, QtWidgets.QMainWindow):
    """Just enough of the main window for the mixin."""
    synchronous = True

    def __init__(self):
        super().__init__()
        self.project = Project()
        self.project.new_scene()
        self.cmd_bar = _Log()
        self.errors = []
        self.map_fetcher = FakeFetcher()
        self.sun_lat = QtWidgets.QDoubleSpinBox(minimum=-89, maximum=89, value=40.0)

    def run_task(self, label, fn, on_done):
        on_done(fn())

    def error(self, msg, details=""):
        self.errors.append(msg)


@pytest.fixture
def host(qapp):
    w = Host()
    yield w
    w.deleteLater()


def test_the_export_card_shows_where_the_design_is_and_a_button_per_map_format(host):
    parts = host._map_export_card()
    texts = [p.text() for p in parts if isinstance(p, QtWidgets.QPushButton)]
    assert texts == ["Location on Earth…"] + [t for t, _f, _tip in MAP_FORMATS.values()]
    assert "Not placed yet" in host.location_label.text()
    host.project.set_location(lat=48.8584, lon=2.2945, elevation=35)
    host._refresh_location_label()
    assert "48.858400, 2.294500" in host.location_label.text()


def test_the_location_dialog_keeps_a_latitude_and_longitude(host):
    host._map_export_card()
    dlg = host.location_dialog()
    assert dlg.by_lat_lon.isChecked()  # drawn by hand: no real-world coordinates
    dlg.lat.setValue(-33.8568)
    dlg.lon.setValue(151.2153)
    dlg.elevation.setValue(5)
    host.apply_location_dialog(dlg)
    assert host.project.location == Location(lat=-33.8568, lon=151.2153, elevation=5.0)
    assert "-33.856800" in host.location_label.text() and host.cmd_bar.lines


def test_the_location_dialog_starts_on_the_coordinate_system_for_a_scan_and_checks_it(host):
    host.project.offset = np.array([500000.0, 5000000.0, 100.0])
    dlg = host.location_dialog()
    assert dlg.by_epsg.isChecked()
    dlg.epsg.setText("4326")
    with pytest.raises(LocationError, match="degrees"):
        host.apply_location_dialog(dlg)
    dlg.epsg.setText("")
    with pytest.raises(LocationError, match="EPSG"):
        host.apply_location_dialog(dlg)
    dlg.epsg.setText("EPSG:32633")
    host.apply_location_dialog(dlg)
    assert host.project.location == Location(epsg=32633)


def test_map_exports_need_a_location_and_write_the_file(host, tmp_path):
    host.export_map(".kmz", tmp_path / "x.kmz")
    assert host.errors and "nothing" in host.errors[0]
    host.project.add_building(box(0, 0, 10, 8), 6.0)
    with pytest.raises(LocationError):
        host.export_map(".kmz", tmp_path / "x.kmz")
    host.project.set_location(lat=40.0, lon=-74.0)
    host.export_map(".kmz", str(tmp_path / "x.kmz"))
    assert zipfile.ZipFile(tmp_path / "x.kmz").namelist()[0] == "doc.kml"
    host.export_map(".slpk", str(tmp_path / "x.slpk"))
    assert (tmp_path / "x.slpk").stat().st_size > 0
    pytest.importorskip("pyogrio")
    host.export_map(".gdb", str(tmp_path / "x.gdb"))
    host.export_map(".gdb", str(tmp_path / "x.gdb"))  # a path given by the caller replaces the old one
    assert "Footprints" in host.cmd_bar.lines[-1]


def test_the_sketchup_dialog_says_how_to_set_up_and_remembers_the_chosen_folder(host, monkeypatch, tmp_path):
    monkeypatch.setattr(skp, "_api_instance", None)
    dlg = host.sketchup_setup_dialog("Couldn't open x.skp")
    assert "Not set up yet" in dlg.state.text() and skp.SDK_PAGE in dlg.state.text()
    buttons = [b.text() for b in dlg.findChildren(QtWidgets.QPushButton)]
    assert {"Open the SDK page", "Choose the SDK folder…", "Check again"} <= set(buttons)
    store.set_sketchup_sdk(str(tmp_path))
    assert tmp_path in skp._search_dirs()
    with pytest.raises(skp.SketchUpUnavailable):
        host.sketchup_ready_or_explain()
    store.set_sketchup_sdk("")
