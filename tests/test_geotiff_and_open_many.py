"""GeoTIFF maps on the ground (their own tags say where), several files picked or dropped at once (each in turn), and
installing the SketchUp SDK zip downloaded from Trimble's page."""
import zipfile

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin
from shapely.geometry import box

from postterra_sketchmapper import skp
from postterra_sketchmapper.photo_ground import (MANY_SIDE, MAX_SIDE, load_photo, photo_place, read_geotiff,
                                                 side_for_many, world_corners)
from postterra_sketchmapper.project import Project

UTM49N = 32649  # Kuching
X0, Y0 = 426948.0, 172200.0  # a map's upper-left corner in UTM 49N


def _keys(*entries):
    """A GeoKeyDirectory holding *entries* (key, value) as short numbers."""
    out = [1, 1, 0, len(entries)]
    for key, value in entries:
        out += [key, 0, 1, value]
    return tuple(out)


def geotiff(path, w=40, h=20, x=X0, y=Y0, pixel=0.5, epsg=UTM49N, point=False, matrix=None, colour=(90, 120, 80),
            geographic=False, tie_at=(0, 0)):
    """A small GeoTIFF: tiepoint + pixel scale (or a ModelTransformation *matrix*) and the GeoKeys."""
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    if matrix is not None:
        ifd[34264] = tuple(float(v) for v in matrix)
        ifd.tagtype[34264] = 12
    else:
        ifd[33550] = (pixel, pixel, 0.0)
        ifd.tagtype[33550] = 12
        ifd[33922] = (float(tie_at[0]), float(tie_at[1]), 0.0, x, y, 0.0)
        ifd.tagtype[33922] = 12
    keys = [(1024, 2 if geographic else 1), (1025, 2 if point else 1)]
    if epsg is not None:
        keys.append((2048 if geographic else 3072, epsg))
    ifd[34735] = _keys(*keys)
    ifd.tagtype[34735] = 3
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = colour
    Image.fromarray(img).save(path, tiffinfo=ifd)
    return path


# ---------------------------------------------------------------------------------------------- reading the tags
def test_a_geotiff_says_its_place_and_system(tmp_path):
    wf, code = read_geotiff(geotiff(tmp_path / "map.tif"))
    assert code == UTM49N
    assert wf == pytest.approx((0.5, 0.0, 0.0, -0.5, X0 + 0.25, Y0 - 0.25))  # pixel centres, as a world file
    assert np.allclose(world_corners(wf, 40, 20), [[X0, Y0], [X0 + 20, Y0], [X0 + 20, Y0 - 10], [X0, Y0 - 10]])


def test_pixel_is_point_tags_give_pixel_centres(tmp_path):
    wf, _ = read_geotiff(geotiff(tmp_path / "map.tif", point=True))
    assert wf[4:] == pytest.approx((X0, Y0))


def test_a_tiepoint_away_from_the_corner(tmp_path):
    wf, _ = read_geotiff(geotiff(tmp_path / "map.tif", tie_at=(10, 4), x=X0 + 5.0, y=Y0 - 2.0))
    assert wf[4:] == pytest.approx((X0 + 0.25, Y0 - 0.25))


def test_a_model_transformation_turned_map(tmp_path):
    m = (0.4, 0.3, 0, X0, 0.3, -0.4, 0, Y0, 0, 0, 0, 0, 0, 0, 0, 1)  # 0.5 m pixels, turned
    wf, _ = read_geotiff(geotiff(tmp_path / "map.tif", matrix=m))
    assert wf == pytest.approx((0.4, 0.3, 0.3, -0.4, X0 + 0.35, Y0 - 0.05))


def test_degrees_user_defined_and_plain_tiffs(tmp_path):
    assert read_geotiff(geotiff(tmp_path / "deg.tif", x=110.3, y=1.56, pixel=1e-5, epsg=4326, geographic=True))[1] \
        == 4326
    assert read_geotiff(geotiff(tmp_path / "own.tif", epsg=32767)) == (pytest.approx(
        (0.5, 0.0, 0.0, -0.5, X0 + 0.25, Y0 - 0.25)), None)
    Image.new("RGB", (8, 8)).save(tmp_path / "plain.tif")
    assert read_geotiff(tmp_path / "plain.tif") == (None, None)
    (tmp_path / "junk.tif").write_bytes(b"not a picture")
    assert read_geotiff(tmp_path / "junk.tif") == (None, None)


def test_a_world_file_beside_it_wins_and_a_prj_names_the_system(tmp_path):
    tif = geotiff(tmp_path / "map.tif", epsg=None)
    place = photo_place(tif)
    assert place.how == "its GeoTIFF tags" and place.epsg is None
    import pyproj

    (tmp_path / "map.prj").write_text(pyproj.CRS.from_epsg(UTM49N).to_wkt("WKT1_ESRI"))
    assert photo_place(tif).epsg == UTM49N
    (tmp_path / "map.tfw").write_text("1\n0\n0\n-1\n100.5\n199.5\n")
    place = photo_place(tif)
    assert place.how == "its world file" and place.wf == pytest.approx((1, 0, 0, -1, 100.5, 199.5))


def test_many_tiles_are_made_smaller_together():
    assert side_for_many(1) == side_for_many(4) == MAX_SIDE
    assert MANY_SIDE <= side_for_many(16) < MAX_SIDE and side_for_many(16) % 64 == 0
    assert side_for_many(400) == MANY_SIDE


def test_height_maps_and_big_maps_load(tmp_path):
    dem = np.linspace(10, 50, 60 * 30, dtype=np.float32).reshape(30, 60)
    dem[0, 0] = np.nan
    Image.fromarray(dem, mode="F").save(tmp_path / "dem.tif")
    grey = load_photo(tmp_path / "dem.tif")
    assert grey.shape == (30, 60, 3) and grey.dtype == np.uint8
    assert grey[0, 0, 0] == 0 and grey[-1, -1, 0] == 255 and grey[15, 1, 0] < grey[15, 58, 0]
    Image.new("RGB", (3000, 1000), (200, 10, 10)).save(tmp_path / "big.tif")
    small = load_photo(tmp_path / "big.tif", max_side=256)
    assert small.shape == (85, 256, 3) and tuple(small[40, 100]) == (200, 10, 10)


def test_a_maps_no_data_is_soft_grey_not_black(tmp_path):
    from postterra_sketchmapper.photo_ground import NO_DATA

    rgba = np.zeros((10, 20, 4), np.uint8)
    rgba[:, :10] = (30, 140, 60, 255)  # the left half is map, the right half no data (see-through black)
    Image.fromarray(rgba, "RGBA").save(tmp_path / "ortho.tif")
    img = load_photo(tmp_path / "ortho.tif")
    assert tuple(img[5, 2]) == (30, 140, 60) and tuple(img[5, 15]) == NO_DATA


# ---------------------------------------------------------------------------------------------- placing
def _place(prj, tif):
    place = photo_place(tif)
    with Image.open(tif) as im:
        corners = world_corners(place.wf, *im.size)
    return prj.add_photo_ground(tif, corners, epsg=place.epsg)


def test_a_map_in_an_empty_design_puts_the_design_on_the_map(tmp_path):
    prj = Project()
    m = _place(prj, geotiff(tmp_path / "a.tif"))
    assert prj.location.epsg == UTM49N and "a.tif" in prj.location_note
    lo, hi = m.bounds()
    assert np.allclose(lo[:2] + prj.offset[:2], (X0, Y0 - 10)) and np.allclose(hi[:2] + prj.offset[:2], (X0 + 20, Y0))
    assert np.all(np.abs(lo[:2]) < 50), "near the drawing's origin (the offset keeps the big numbers)"


def test_tiles_of_one_map_meet_edge_to_edge(tmp_path):
    prj = Project()
    left = _place(prj, geotiff(tmp_path / "left.tif"))
    right = _place(prj, geotiff(tmp_path / "right.tif", x=X0 + 20))
    (l_lo, l_hi), (r_lo, r_hi) = left.bounds(), right.bounds()
    assert r_lo[0] == pytest.approx(l_hi[0]) and r_lo[1] == pytest.approx(l_lo[1])


def test_a_map_in_another_system_is_turned_into_the_designs_place(tmp_path):
    from postterra_sketchmapper.geo import GeoFrame

    prj = Project()
    prj.add_building(box(0, 0, 10, 6), height=5.0)
    import pyproj

    lon, lat = pyproj.Transformer.from_crs(UTM49N, 4326, always_xy=True).transform(X0 + 10, Y0 - 5)
    prj.set_location(lat=lat, lon=lon)  # the design's origin is the map's middle
    m = _place(prj, geotiff(tmp_path / "a.tif"))
    lo, hi = m.bounds()
    assert np.allclose((lo[:2] + hi[:2]) / 2, (0, 0), atol=0.05)
    assert hi[0] - lo[0] == pytest.approx(20, abs=0.05)
    assert prj.location.epsg is None, "the design keeps its own place"
    assert GeoFrame(prj.location).lonlat([[0, 0, 0]])[0][:2] == pytest.approx((lon, lat))


def test_a_map_in_degrees_places_the_design_by_latitude_and_longitude(tmp_path):
    prj = Project()
    m = _place(prj, geotiff(tmp_path / "deg.tif", x=110.34, y=1.56, pixel=1e-5, epsg=4326, geographic=True))
    assert prj.location.is_set and prj.location.epsg is None
    assert prj.location.lat == pytest.approx(1.56 - 10e-5, abs=1e-6)
    lo, hi = m.bounds()
    assert hi[0] - lo[0] == pytest.approx(40 * 1e-5 * 111320 * np.cos(np.radians(1.56)), rel=0.01)  # true metres


def test_a_map_with_no_system_keeps_its_numbers_and_asks(tmp_path):
    prj = Project()
    m = _place(prj, geotiff(tmp_path / "a.tif", epsg=None))
    assert not prj.location.is_set and prj.location_guess == {"what": "a.tif"}
    assert np.allclose(prj.offset[:2], (round(X0 + 10), round(Y0 - 5)))
    lo, _hi = m.bounds()
    assert np.allclose(lo[:2] + prj.offset[:2], (X0, Y0 - 10))


def test_a_scan_in_real_coordinates_and_a_map_line_up(tmp_path):
    prj = Project()
    prj.offset = np.array([X0, Y0 - 100, 0.0])  # a scan opened in UTM numbers, no system named
    m = _place(prj, geotiff(tmp_path / "a.tif"))
    lo, _hi = m.bounds()
    assert np.allclose(lo[:2], (0, 90)) and prj.location.epsg == UTM49N


# ---------------------------------------------------------------------------------------------- the SketchUp SDK zip
def _sdk_zip(path, dll=True):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("headers/SketchUpAPI/sketchup.h", "// header")
        z.writestr("samples/readme.txt", "samples")
        if dll:
            z.writestr("binaries/sketchup/x64/SketchUpAPI.dll", b"MZ fake")
            z.writestr("binaries/sketchup/x64/SketchUpCommonPreferences.dll", b"MZ fake 2")
            z.writestr("binaries/sketchup/x86/SketchUpAPI.dll", b"MZ 32-bit")
    return path


def test_the_sdk_zip_installs_only_its_64_bit_dlls(tmp_path):
    zp = _sdk_zip(tmp_path / "SDK_WIN_x64_2024-0-594.zip")
    dll = skp.install_sdk_zip(zp, folder=tmp_path / "sdk")
    assert dll == tmp_path / "sdk" / "SDK_WIN_x64_2024-0-594" / "SketchUpAPI.dll"
    assert dll.read_bytes() == b"MZ fake"
    assert sorted(p.name for p in dll.parent.iterdir()) == ["SketchUpAPI.dll", "SketchUpCommonPreferences.dll"]


def test_a_zip_without_the_sdk_says_what_to_download(tmp_path):
    with pytest.raises(skp.SketchUpUnavailable, match="C API SDK for Windows"):
        skp.install_sdk_zip(_sdk_zip(tmp_path / "ruby_sdk.zip", dll=False), folder=tmp_path / "sdk")
    (tmp_path / "broken_sdk.zip").write_bytes(b"not a zip")
    with pytest.raises(skp.SketchUpUnavailable, match="can't be read"):
        skp.install_sdk_zip(tmp_path / "broken_sdk.zip", folder=tmp_path / "sdk")


def test_downloaded_sdk_zips_are_found_newest_first(tmp_path):
    import os

    old = _sdk_zip(tmp_path / "SDK_WIN_x64_2023.zip")
    new = _sdk_zip(tmp_path / "SDK_WIN_x64_2024.zip")
    _sdk_zip(tmp_path / "sketchup_ruby_sdk.zip", dll=False)
    (tmp_path / "holiday.zip").write_bytes(b"x")
    os.utime(old, (1, 1))
    assert skp.downloaded_sdk_zips(tmp_path) == [new, old]


# ---------------------------------------------------------------------------------------------- the main window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.map_wanted = False  # no satellite tiles from the internet here
    w.error = lambda msg, details="": (_ for _ in ()).throw(AssertionError(msg))
    yield w
    w._may_close = lambda *a: True
    w.close()


def _pick(monkeypatch, paths):
    from PySide6 import QtWidgets

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: ([str(p) for p in paths], "")))


def _obj(path, x=0.0):
    path.write_text(f"v {x} 0 0\nv {x + 1} 0 0\nv {x} 1 0\nf 1 2 3\n")
    return path


def test_import_3d_model_brings_in_every_picked_file_in_order(win, tmp_path, monkeypatch):
    files = [_obj(tmp_path / f"part{i}.obj", i * 3.0) for i in range(3)]
    _pick(monkeypatch, files)
    win.import_model_dialog()
    assert [m.name for m in win.project.models] == ["part0", "part1", "part2"]


def test_picking_tiles_puts_them_all_under_the_design(win, tmp_path, monkeypatch):
    tiles = [geotiff(tmp_path / f"tile{i}.tif", x=X0 + 20 * i) for i in range(3)]
    _pick(monkeypatch, tiles)
    win.add_photo_ground_dialog()
    assert [m.name for m in win.project.models] == ["tile0", "tile1", "tile2"]
    assert win.project.location.epsg == UTM49N
    xs = sorted(m.bounds()[0][0] for m in win.project.models)
    assert np.allclose(np.diff(xs), 20.0)


def test_a_geotiff_opens_from_the_open_window_and_by_drop(win, tmp_path):
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt

    win.open_data(str(geotiff(tmp_path / "site.tif")))
    assert [m.name for m in win.project.models] == ["site"] and win.project.location.epsg == UTM49N
    plain = tmp_path / "logo.tif"
    Image.new("RGB", (16, 16), (1, 2, 3)).save(plain)
    mapped = geotiff(tmp_path / "next.tif", x=X0 + 20)
    added = []
    win.add_library_image = lambda name, image, category=None: added.append(name)
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in (plain, mapped)])
    win.dropEvent(QtGui.QDropEvent(QtCore.QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    assert added == ["logo"], "a plain picture still goes to the library"
    assert [m.name for m in win.project.models] == ["site", "next"], "a map goes on the ground"


def test_the_open_window_opens_several_files_and_only_one_new_design(win, tmp_path, monkeypatch):
    opened = []
    win.open_data = lambda path=None: opened.append(path)
    picked = [tmp_path / n for n in ("chair.obj", "site.ptsm", "plan.dxf", "scan.las", "map.tif")]
    _pick(monkeypatch, picked)
    win.open_project()
    assert opened == [str(tmp_path / n) for n in ("site.ptsm", "chair.obj", "plan.dxf", "map.tif")]


def test_each_file_waits_for_the_one_before(qapp, win, tmp_path):
    from PySide6.QtTest import QTest

    win.synchronous = False
    calls = []

    def one(p):
        calls.append(p)
        win._tasks.append(p)  # still reading it

    win.open_many(["a.obj", "b.obj", "c.obj"], one)
    QTest.qWait(400)
    assert calls == ["a.obj"]
    win._tasks.clear()
    QTest.qWait(400)
    assert calls == ["a.obj", "b.obj"]
    win._tasks.clear()
    QTest.qWait(400)
    assert calls == ["a.obj", "b.obj", "c.obj"]
    win._tasks.clear()
    QTest.qWait(300)
    assert not win._open_timer.isActive()


def test_a_model_on_the_mouse_holds_the_next_file_until_placed_or_cancelled(qapp, win):
    from PySide6.QtTest import QTest

    win.synchronous = False
    calls = []
    win.open_many(["chair.skp", "table.skp"], calls.append)
    win._wh_place, win.click_mode = ("chair", [], (1, 1, 1)), "warehouse"  # the chair is on the mouse
    QTest.qWait(400)
    assert calls == ["chair.skp"]
    win.click_mode = "select"  # Esc / another tool: the chair is dropped (its _wh_place stays set)
    QTest.qWait(400)
    assert calls == ["chair.skp", "table.skp"]


def test_the_sketchup_window_installs_the_downloaded_zip(win, tmp_path):
    from PySide6 import QtWidgets

    dlg = win.sketchup_setup_dialog()
    assert "Install the downloaded SDK…" in [b.text() for b in dlg.findChildren(QtWidgets.QPushButton)]
    dll = dlg.install(_sdk_zip(tmp_path / "SDK_WIN_x64_2024-0-594.zip"))
    assert dll is not None and dll.parent.parent == skp.sdk_folder() and dll.is_file()
    assert skp.find_dll() == dll
    dlg.close()
