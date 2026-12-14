"""The Maps and GIS part of the window: Location dialog, map export buttons, and the SketchUp set-up dialog."""
import json
import zipfile

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely.geometry import box

pytest.importorskip("pyproj")

from postterra_sketchmapper import features, skp  # noqa: E402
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
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "skp_open", False)  # the old path: the SDK is required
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


@pytest.fixture
def built_in_reader(monkeypatch):
    """The "skp_open" switch on (the built-in reader and writer) and no SDK set up."""
    monkeypatch.setenv("POSTTERRA_FEATURES", "skp_open")
    monkeypatch.setattr(skp, "status", lambda: (False, "SketchUpAPI.dll was not found."))
    monkeypatch.setattr(skp, "downloaded_sdk_zips", lambda folder=None: [])


def test_with_the_built_in_reader_a_file_it_could_not_open_is_not_told_everything_works(host, built_in_reader):
    dlg = host.sketchup_setup_dialog()
    assert dlg.state.text() == "Optional, not set up. Everything works without it."
    dlg = host.sketchup_setup_dialog("SketchMapper could not open x.skp (odd).")
    assert dlg.state.text() == "Optional, not set up."


def test_with_the_built_in_reader_a_downloaded_sdk_zip_is_still_pointed_out(host, built_in_reader, monkeypatch,
                                                                           tmp_path):
    monkeypatch.setattr(skp, "downloaded_sdk_zips", lambda folder=None: [tmp_path / "SketchUp-SDK-2024.zip"])
    lines = host.sketchup_setup_dialog().state.text().split("\n")
    assert lines == ["Optional, not set up. Everything works without it.",
                     "SketchUp-SDK-2024.zip is in Downloads: click Install the downloaded SDK."]


# ---------------------------------------------------------------- the map in the Location dialog
PLACES = json.dumps([
    {"display_name": "Kuching Waterfront, Kuching, Sarawak, Malaysia", "lat": "1.5604547", "lon": "110.342304",
     "boundingbox": ["1.5600254", "1.5609079", "110.341318", "110.3449468"]},
    {"display_name": "Kuching, Sarawak, Malaysia", "lat": "1.5574", "lon": "110.3439",
     "boundingbox": ["1.40", "1.70", "110.20", "110.50"]}]).encode()


@pytest.fixture
def no_wait(monkeypatch):
    from postterra_sketchmapper.ui import mappicker

    monkeypatch.setattr(mappicker, "_last_call", {})
    monkeypatch.setattr(mappicker, "polite_get", lambda fetcher, url, done, min_gap=1.0: fetcher.get(url, done))


def test_finding_a_place_puts_the_design_there_and_another_result_moves_it(host, no_wait):
    host.project.add_building(box(0, 0, 20, 10), 8.0)
    host.map_fetcher = FakeFetcher(answers={"nominatim": PLACES})
    dlg = host.location_dialog()
    assert dlg.map.place() is None and "Click the map" in dlg.map.note()
    dlg.search.setText("Kuching Waterfront")
    dlg.find.click()
    assert "q=Kuching+Waterfront" in host.map_fetcher.gets[0]
    assert dlg.results.count() == 2 and dlg.results.currentRow() == 0
    assert dlg.map.place() == pytest.approx((1.5604547, 110.342304))
    assert (dlg.lat.value(), dlg.lon.value()) == pytest.approx((1.5604547, 110.342304))
    assert dlg.map.zoom >= 16  # a small place: close in
    dlg.results.setCurrentRow(1)
    assert dlg.map.place() == pytest.approx((1.5574, 110.3439)) and dlg.map.zoom <= 12  # a town: wide
    dlg.north.setValue(30)
    assert dlg.map.north() == 30
    host.apply_location_dialog(dlg)
    assert host.project.location == Location(lat=1.5574, lon=110.3439, elevation=0.0, north=30.0)
    assert host.sun_lat.value() == pytest.approx(1.56, abs=0.01)  # the sun follows the place


def test_pasted_coordinates_and_links_need_no_internet(host, no_wait):
    dlg = host.location_dialog()
    dlg.search.setText("https://www.google.com/maps/@-33.8568,151.2153,17z")
    dlg.search.returnPressed.emit()
    assert not host.map_fetcher.gets and dlg.results.isHidden()
    assert dlg.map.place() == pytest.approx((-33.8568, 151.2153))
    assert "-33.856800" in dlg.search_note.text()


def test_ok_needs_a_place_and_the_search_says_when_it_is_offline(host, no_wait):
    host.map_fetcher = FakeFetcher(offline=True)
    dlg = host.location_dialog()
    with pytest.raises(LocationError, match="map first"):
        host.apply_location_dialog(dlg)
    dlg.search.setText("Kuching")
    dlg.find.click()
    assert "No internet" in dlg.search_note.text() and dlg.results.isHidden()
    dlg.lookup.click()
    assert "on the map first" in dlg.ground_note.text()
    dlg.lat.setValue(1.5583)
    dlg.lon.setValue(110.3441)
    dlg.lookup.click()
    assert "No internet" in dlg.ground_note.text()


def test_look_up_fills_in_the_ground_height(host, no_wait):
    host.map_fetcher = FakeFetcher(answers={"opentopodata": b'{"results": [{"elevation": 16.4}]}'})
    dlg = host.location_dialog()
    dlg.lat.setValue(1.5583)
    dlg.lon.setValue(110.3441)
    dlg.lookup.click()
    assert "locations=1.558300,110.344100" in host.map_fetcher.gets[0]
    assert dlg.elevation.value() == pytest.approx(16.4) and "About 16 m" in dlg.ground_note.text()


def test_a_scan_with_real_coordinates_is_shown_where_it_is_and_can_not_be_moved(host):
    host.project.offset = np.array([424000.0, 172200.0, 0.0])  # UTM 49N, Kuching
    host.project.add_building(box(-10, -10, 10, 10), 12.0)
    host.project.set_location(epsg=32649)
    dlg = host.location_dialog()
    assert dlg.by_epsg.isChecked() and dlg.advanced.isChecked() and not dlg.map.movable
    box_ll = dlg.map.design_box()
    assert box_ll[0] == pytest.approx(1.5576, abs=0.001) and box_ll[2] == pytest.approx(110.3157, abs=0.001)
    assert dlg.lat.value() == pytest.approx((box_ll[0] + box_ll[1]) / 2) and not dlg.lat.isEnabled()
    assert "Shown where the scan's coordinates say" in dlg.map_hint.text()
    dlg.epsg.setText("32650")  # the wrong zone puts it 600 km away: the map shows that too
    assert dlg.map.design_box()[2] > 115
    dlg.utm.click()  # the zone of what the map shows
    dlg.epsg.setText("32649")
    dlg.by_lat_lon.setChecked(True)
    assert dlg.map.movable and dlg.lat.isEnabled()


def test_the_sun_follows_a_location_set_by_the_scan_itself(host):
    host._map_export_card()
    host.project.offset = np.array([500000.0, 5800000.0, 0.0])
    host.project.add_building(box(0, 0, 10, 10), 5.0)
    host.project.location = Location(epsg=32633)  # as a LAS file that names its system
    host._refresh_location_label()
    assert host.sun_lat.value() == pytest.approx(52.34, abs=0.02)
    host.sun_lat.setValue(10.0)  # the user's own choice stays until the place changes again
    host._refresh_location_label()
    assert host.sun_lat.value() == 10.0


# ---------------------------------------------------------------- a file that knows (or half knows) its place
def _scan_with_real_coordinates(host):
    host.project.offset = np.array([424000.0, 172200.0, 0.0])  # UTM 49N numbers, Kuching
    host.project.add_building(box(-10, -10, 10, 10), 12.0)


def test_what_a_file_said_about_its_place_goes_to_the_log_once_with_where_that_is(host):
    host._map_export_card()
    _scan_with_real_coordinates(host)
    host.project.location = Location(epsg=32649)
    host.project.location_note = "Placed on the map from site.prj: EPSG:32649 (WGS 84 / UTM zone 49N)"
    host._refresh_location_label()
    said = [t for t in host.cmd_bar.lines if t.startswith("Placed on the map")]
    assert said == ["Placed on the map from site.prj: EPSG:32649 (WGS 84 / UTM zone 49N) · 1.5578° N, 110.3168° E"]
    host._refresh_location_label()
    assert len([t for t in host.cmd_bar.lines if "Placed on the map" in t]) == 1 and not host.project.location_note


def test_real_world_coordinates_with_no_system_are_shown_on_the_map_with_the_systems_that_fit(host):
    _scan_with_real_coordinates(host)
    store.settings().setValue("map/last_place", "1.55,110.34")  # where the user worked before
    host.project.location_guess = {"what": "site.obj"}
    host._map_export_card()  # synchronous: says so, but opens no window by itself
    assert any(t.startswith("site.obj has real-world coordinates") for t in host.cmd_bar.lines)
    assert host.project.location_guess is None and not host.project.location.is_set
    dlg = host._confirm_location_guess()  # what the window opens a moment later
    try:
        assert not dlg.banner.isHidden() and not dlg.guesses.isHidden()
        assert dlg.guesses.itemData(0) == 32649 and "WGS 84 / UTM zone 49N" in dlg.guesses.itemText(0)
        assert dlg.by_epsg.isChecked() and dlg.epsg.text() == "32649" and not dlg.map.movable
        lat0, lat1, lon0, lon1 = dlg.map.design_box()
        assert (lat0, lon0) == pytest.approx((1.5576, 110.3157), abs=0.001)  # shown at that place, to check
        other = dlg.guesses.findData(29849)  # Timbalai 1948 / UTM 49N: a few hundred metres off
        assert other > 0
        dlg.guesses.setCurrentIndex(other)
        assert dlg.epsg.text() == "29849"
        dlg.guesses.setCurrentIndex(0)
        host.apply_location_dialog(dlg)  # OK keeps it
        assert host.project.location == Location(epsg=32649) and not host.errors
        lat, lon = (float(v) for v in store.settings().value("map/last_place").split(","))
        assert (lat, lon) == pytest.approx((1.5578, 110.3168), abs=2e-4)
    finally:
        dlg.done(0)


def test_with_no_hint_the_user_finds_the_place_then_the_systems_used_there(host):
    _scan_with_real_coordinates(host)
    dlg = host._confirm_location_guess()
    try:
        assert not dlg.banner.isHidden() and dlg.guesses.isHidden() and "Find the system here" in dlg.banner_text.text()
        dlg.map.center_on(1.56, 110.34, 12)  # as after searching for "Kuching"
        dlg.find_system.click()
        assert dlg.guesses.itemData(0) == 32649 and dlg.epsg.text() == "32649"
        dlg.map.center_on(51.5, -0.12, 12)  # somewhere the numbers don't fit
        dlg.find_system.click()
        assert all(dlg.guesses.itemData(i) != 32649 for i in range(dlg.guesses.count()))
    finally:
        dlg.done(0)


def test_a_design_that_names_its_system_shows_no_banner(host):
    _scan_with_real_coordinates(host)
    host.project.set_location(epsg=32649)
    dlg = host.location_dialog()
    assert dlg.banner.isHidden()
    host.project.offset = np.zeros(3)  # a drawn design
    host.project.location = Location()
    assert host.location_dialog().banner.isHidden()


def test_a_placemark_for_a_design_already_on_the_map_is_shown_there_to_confirm(host, tmp_path):
    pytest.importorskip("pyproj")
    from postterra_sketchmapper.geo import GeoFrame

    host._map_export_card()
    prj = host.project
    prj.add_building(box(0, 0, 20, 10), 6.0)
    prj.set_location(lat=1.55, lon=110.33, north=12.0, elevation=9.0)
    host._refresh_location_label()
    (tmp_path / "pin.kml").write_text(
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark><name>New site</name>'
        "<Point><coordinates>110.3441,1.5583,0</coordinates></Point></Placemark></kml>")
    prj.import_kmz(tmp_path / "pin.kml")
    offer = prj.location_offer
    host._refresh_location_label()  # synchronous: says so, opens nothing, moves nothing
    assert any("has the placemark 'New site'" in t for t in host.cmd_bar.lines) and prj.location_offer is None
    assert prj.location == Location(lat=1.55, lon=110.33, north=12.0, elevation=9.0)
    dlg = host._confirm_location_offer(offer)  # what the window opens a moment later
    try:
        assert not dlg.banner.isHidden() and dlg.guesses.isHidden() and dlg.find_system.isHidden()
        assert "placemark 'New site'" in dlg.banner_text.text() and dlg.by_lat_lon.isChecked()
        assert dlg.north.value() == pytest.approx(12.0) and dlg.elevation.value() == pytest.approx(9.0)
        host.apply_location_dialog(dlg)  # OK
        mid = GeoFrame(prj.location).lonlat([[10.0, 5.0, 0.0]])[0]
        assert mid[:2] == pytest.approx((110.3441, 1.5583), abs=3e-7)  # to the spin boxes' 7 decimals
    finally:
        dlg.done(0)


# ---------------------------------------------------------------- Find location (the model's button, LOCATE)
def _answer(name, lat, lon, half=0.0005):
    return json.dumps([{"display_name": name, "lat": str(lat), "lon": str(lon),
                        "boundingbox": [str(lat - half), str(lat + half), str(lon - half), str(lon + half)]}]).encode()


SEGI = _answer("SEGi College Sarawak, Jalan Tun Jugah, Kuching, Sarawak, Malaysia", 1.5312, 110.3605)
BINTULU = _answer("Bintulu, Sarawak, Malaysia", 3.1700, 113.0300, half=0.08)
ADDRESS = json.dumps({"display_name": "Jalan Tun Abang Haji Openg, Kuching, Sarawak, Malaysia"}).encode()


def _model(prj, name, source="", x=50.0, y=0.0):
    from postterra_sketchmapper.loaders import MeshPart
    from postterra_sketchmapper.project import ModelObject, _translation

    v = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0], [0, 0, 8]], float)
    f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    m = ModelObject(id=prj._next_model_id(), name=name, parts=[MeshPart(vertices=v, faces=f, name="p")],
                    matrix=_translation(x, y, 0), source=source)
    prj.models.append(m)
    return m


def test_find_location_looks_up_the_models_file_name_and_puts_that_model_there(host, no_wait, tmp_path):
    host.map_fetcher = FakeFetcher(answers={"q=Segi+College": SEGI})
    m = _model(host.project, "building_part_2", str(tmp_path / "101_Segi_College_With_LAS.gdb"), x=50.0)
    host.selected_models = {m.id}
    dlg = host.find_location()
    try:
        assert "q=Segi+College" in host.map_fetcher.gets[0]  # "building part 2" says nothing: the file's name does
        assert "from its name" in dlg.search_note.text() and dlg.search.text() == "Segi College"
        assert dlg.results.count() == 1 and dlg.map.movable and dlg.move_here.isHidden()
        host.apply_location_dialog(dlg)  # OK keeps it
        # the model (50 m east of the drawing's origin), not the origin, stands on the place found
        assert host._xy_lat_lon((50.0, 0.0)) == pytest.approx((1.5312, 110.3605), abs=2e-6)
    finally:
        dlg.done(0)


def test_a_name_not_on_the_map_is_tried_shorter_and_a_town_says_to_click_the_exact_spot(host, no_wait):
    host.map_fetcher = FakeFetcher(answers={"q=Bintulu": BINTULU})
    _model(host.project, "203_Flat_Bintulu")
    dlg = host.find_location()
    try:
        searched = [u for u in host.map_fetcher.gets if "/search" in u]
        assert "q=Flat+Bintulu" in searched[0] and "q=Bintulu" in searched[1]  # nothing for the whole name
        assert dlg.map.movable and "wide area" in dlg.search_note.text()
        assert (dlg.lat.value(), dlg.lon.value()) == pytest.approx((3.17, 113.03 - 50 / 111320), abs=1e-4)
    finally:
        dlg.done(0)


def test_a_model_its_file_put_on_the_map_is_shown_with_its_address_and_moved_only_when_asked(host, no_wait):
    prj = host.project
    prj.offset = np.array([427927.0, 171946.0, 0.0])  # UTM 49N coordinates, as a geodatabase gives them
    prj.set_location(epsg=32649)
    _model(prj, "building_part_2", "C:/data/203_Flat_Bintulu.gdb", x=0.0)
    host.map_fetcher = FakeFetcher(answers={"/reverse": ADDRESS, "q=Bintulu": BINTULU})
    dlg = host.find_location()
    try:
        assert "building_part_2 is at 1.555" in dlg.where_note.text()
        assert "Jalan Tun Abang Haji Openg" in dlg.where_note.text()
        assert any("Jalan Tun Abang Haji Openg" in t for t in host.cmd_bar.lines)
        search = next(u for u in host.map_fetcher.gets if "q=Bintulu" in u)
        assert "viewbox=" in search  # places near the design come first
        assert not dlg.map.movable and not dlg.move_here.isHidden()
        assert "km from “Bintulu”" in dlg.search_note.text()
        assert prj.location == Location(epsg=32649)  # nothing moved yet
        dlg.move_here.click()
        assert dlg.by_lat_lon.isChecked() and dlg.map.movable and dlg.move_here.isHidden()
        host.apply_location_dialog(dlg)
        assert prj.location.epsg is None
        assert host._xy_lat_lon((0.0, 0.0)) == pytest.approx((3.17, 113.03), abs=2e-6)
    finally:
        dlg.done(0)


def test_a_file_place_that_matches_the_name_just_says_so(host, no_wait):
    prj = host.project
    prj.offset = np.array([427927.0, 171946.0, 0.0])
    prj.set_location(epsg=32649)
    _model(prj, "Segi College", x=0.0)
    where = host._xy_lat_lon((0.0, 0.0))
    host.map_fetcher = FakeFetcher(answers={"q=Segi+College": _answer("SEGi College", where[0] + 0.001, where[1])})
    dlg = host.find_location()
    try:
        assert "matches “Segi College”" in dlg.search_note.text() and dlg.move_here.isHidden()
    finally:
        dlg.done(0)


def test_locate_with_a_road_name_finds_that_road_and_with_nothing_to_go_on_asks_for_one(host, no_wait):
    road = _answer("Jalan Padungan, Kuching, Sarawak, Malaysia", 1.5560, 110.3500)
    host.map_fetcher = FakeFetcher(answers={"q=Jalan+Padungan": road})
    host.project.add_building(box(0, 0, 20, 10), 8.0)
    host._cmd_locate("Jalan Padungan")
    dlg = host._find_location_dialog
    try:
        assert dlg.map.place() is not None and dlg.results.count() == 1
        assert "Jalan Padungan" in dlg.results.item(0).text()
    finally:
        dlg.done(0)
    host.map_fetcher = FakeFetcher()
    host.project.title = ""
    dlg = host.find_location()  # a drawn design with no name: nothing to look up
    try:
        assert not host.map_fetcher.gets and "type a building, road or place name" in dlg.search_note.text()
    finally:
        dlg.done(0)


def test_the_command_line_passes_the_rest_of_the_line_to_locate():
    from postterra_sketchmapper.ui.cadtools import CadTools

    class Cmd:
        is_presenting = False
        run_command = CadTools.run_command

        def __init__(self):
            self.cmd_bar, self.got = _Log(), []

        def cancel_command(self, quiet=False):
            pass

        def _cmd_finished(self):
            pass

        def _cmd_locate(self, text=""):
            self.got.append(text)

        def _cmd_move(self):
            self.got.append("move")

    c = Cmd()
    assert c.run_command("LOCATE Jalan Padungan, Kuching") and c.got == ["Jalan Padungan, Kuching"]
    assert c.run_command("loc") and c.got[-1] == ""
    assert not c.run_command("move here")  # other commands don't take words after them
    assert 'Unknown command "move here"' in c.cmd_bar.lines[-1]
