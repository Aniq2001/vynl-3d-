"""Skyline 3DML (.3dml), TerraExplorer's 3D mesh layer: saved and opened through Skyline's own converter
(postterra_sketchmapper/skyline3dml.py).

3DML is Skyline's closed format, so these tests run a stand-in for its converter (tests/fake_slmeshconverter.py) that
does with our files what Skyline's does: 3D Tiles in -> a 3DML (an SQLite stand-in, not Skyline's coded meshes), and a
3DML in -> a scene layer package in longitude / latitude and heights above sea level. The stand-in undoes the tiles'
placing with pyproj, apart from the app's own sums, and like Skyline's it turns glTF's y-up after a child tile's own
transform and drops plain colours, so the traps CloudMapper met show here too."""
import json
import sqlite3
import subprocess
import sys
import threading
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

pyproj = pytest.importorskip("pyproj")

from fake_slmeshconverter import read_b3dm  # noqa: E402
from postterra_sketchmapper import skyline3dml  # noqa: E402
from postterra_sketchmapper.loaders import MeshPart  # noqa: E402
from postterra_sketchmapper.project import ModelObject, Project, _translation  # noqa: E402

FAKE = Path(__file__).with_name("fake_slmeshconverter.py")
RED = (220, 20, 20)


@pytest.fixture
def fake(monkeypatch):
    """Skyline's converter stood in for by tests/fake_slmeshconverter.py."""
    monkeypatch.setattr(skyline3dml, "converter_command", lambda: [sys.executable, str(FAKE)])
    monkeypatch.delenv("FAKE_SLMC_SAY", raising=False)
    monkeypatch.delenv("FAKE_SLMC_SLEEP", raising=False)
    return monkeypatch


@pytest.fixture
def no_converter(monkeypatch, tmp_path):
    """No Skyline converter on this computer."""
    monkeypatch.setenv("POSTTERRA_SLMESHCONVERTER", str(tmp_path / "nowhere" / "SLMeshConverter.exe"))


def _design(epsg=None) -> Project:
    """Two buildings and a red textured sign, placed by latitude / longitude (Kuching) or in a projected *epsg*."""
    prj = Project()
    prj.new_scene()
    if epsg:
        prj.set_location(epsg=epsg)
        prj.offset = np.array([427800.0, 171400.0, 0.0])
    else:
        prj.set_location(lat=1.5583, lon=110.3441, elevation=12.0, north=20.0)
    prj.add_building(box(0, 0, 12, 8), 9.0)
    prj.add_building(box(20, 0, 30, 10), 15.0)
    v = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    img = np.zeros((8, 8, 3), np.uint8)
    img[...] = RED
    prj.models.append(ModelObject(id=prj._next_model_id(), name="Sign", matrix=_translation(40.0, 5.0, 0.0),
                                  parts=[MeshPart(vertices=v, faces=f, uv=uv, image=img, name="sign")]))
    prj.build_3d()
    return prj


def _world_points(prj: Project) -> np.ndarray:
    return np.vstack([np.asarray(o.vertices, float) for o in prj.scene_objects()])


def _model_points(m) -> np.ndarray:
    pts = np.vstack([np.asarray(p.vertices, float) for p in m.parts])
    return (np.asarray(m.matrix, float) @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :3]


def _nearest(a: np.ndarray, b: np.ndarray) -> float:
    """The farthest any point of *a* is from its nearest point of *b* (metres)."""
    from scipy.spatial import cKDTree

    return float(cKDTree(b).query(a)[0].max())


# ---------------------------------------------------------------- the geoid
def test_geoid_heights_are_egm96s():
    # NGA's EGM96 test points (latitude, longitude, geoid height in metres); the 15' grid is good to a few cm here
    for lat, lon, n in [(38.6281550, 269.7791550, -31.628), (-14.6212170, 305.0211140, -2.969),
                        (46.8743190, 102.4487290, -43.575), (-23.6174460, 133.8747120, 15.871),
                        (38.6254730, 359.9995000, 50.066), (-0.4667440, 0.0023000, 17.329)]:
        assert skyline3dml.geoid_height(lat, lon) == pytest.approx(n, abs=0.3)
        assert skyline3dml.geoid_height(lat, lon - 360.0) == pytest.approx(n, abs=0.3)
    many = skyline3dml.geoid_height(np.array([1.5583, -0.466744]), np.array([110.3441, 0.0023]))
    assert many.shape == (2,) and many[1] == pytest.approx(17.329, abs=0.3)


# ---------------------------------------------------------------- the 3D Tiles that Skyline's converter reads
def test_the_design_is_written_as_3d_tiles_placed_by_the_root_alone(tmp_path):
    prj = _design()
    frame = prj.geo_frame()
    n = skyline3dml.write_tiles(prj.scene_objects(), frame, tmp_path, "Site")
    doc = json.loads((tmp_path / "tileset.json").read_text(encoding="utf-8"))
    root = doc["root"]
    assert len(root["transform"]) == 16 and len(root["children"]) == n >= 2
    assert all("transform" not in c for c in root["children"])  # Skyline turns y-up after a child's own transform
    R = np.array(root["transform"], float).reshape(4, 4).T
    to_geo = pyproj.Transformer.from_crs(4978, 4979, always_xy=True)
    got = []
    for child in root["children"]:
        pos, _uv, picture, colours = read_b3dm((tmp_path / child["content"]["uri"]).read_bytes())
        assert picture is not None and not colours  # every tile has a picture: plain colours are painted in one
        p = np.column_stack([pos[:, 0], -pos[:, 2], pos[:, 1]])  # glTF's y-up to z-up, then the root's transform
        e = (R @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]
        lon, lat, h = to_geo.transform(e[:, 0], e[:, 1], e[:, 2])
        lo, la, hi = child["boundingVolume"]["region"][:2], child["boundingVolume"]["region"][2:4], \
            child["boundingVolume"]["region"][4:]
        assert np.radians(np.min(lon)) >= lo[0] and np.radians(np.max(lon)) <= la[0]
        assert np.radians(np.min(lat)) >= lo[1] and np.radians(np.max(lat)) <= la[1]
        assert hi[0] <= np.min(h) and np.max(h) <= hi[1]
        got.append(np.column_stack([lon, lat, h]))
    got = np.vstack(got)
    want = frame.lonlat(_world_points(prj))
    mid = (want.min(0) + want.max(0)) / 2
    want[:, 2] += skyline3dml.geoid_height(want[:, 1], want[:, 0])  # on the ellipsoid: Skyline takes it off again
    metres = np.array([111320 * np.cos(np.radians(mid[1])), 110574, 1.0])
    assert _nearest(got * metres, want * metres) < 0.002 and _nearest(want * metres, got * metres) < 0.002


def test_plain_colours_are_painted_into_pictures_and_see_through_stays_see_through(tmp_path):
    from PIL import Image
    import io

    from postterra_sketchmapper.export import SceneObject

    tri = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], float)
    objects = [SceneObject("wall", tri, np.array([[0, 1, 2]]), color=(10, 120, 200)),
               SceneObject("glass", tri + [10, 0, 0], np.array([[0, 1, 2]]), color=(90, 160, 220), opacity=0.4)]
    frame = _design().geo_frame()
    skyline3dml.write_tiles(objects, frame, tmp_path, "Colours")
    doc = json.loads((tmp_path / "tileset.json").read_text(encoding="utf-8"))
    seen = {}
    for child in doc["root"]["children"]:
        data = (tmp_path / child["content"]["uri"]).read_bytes()
        _pos, uv, picture, _c = read_b3dm(data)
        img = np.asarray(Image.open(io.BytesIO(picture)).convert("RGBA"))
        h, w = img.shape[:2]
        px = img[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
        seen[tuple(px[0][:3])] = (int(px[0][3]), b'"BLEND"' in data)
    assert seen[(10, 120, 200)] == (255, False)
    alpha, blend = seen[(90, 160, 220)]
    assert alpha == pytest.approx(102, abs=2) and blend


# ---------------------------------------------------------------- round trips
def test_a_design_comes_back_where_it_was_with_its_picture(fake, tmp_path):
    prj = _design()
    path = tmp_path / "site.3dml"
    prj.export_map(path)
    assert path.is_file() and not (tmp_path / "site.prj").exists()  # latitude / longitude: no grid to note
    before = _world_points(prj)
    r = prj.import_geo(path)
    assert len(r.models) == 1 and not r.buildings and "real place" in r.placed
    back = _model_points(r.models[0])
    assert _nearest(back, before) < 0.005 and _nearest(before, back) < 0.005  # on top of the design, within 5 mm
    reds = [p for p in r.models[0].parts if p.image is not None
            and np.abs(np.asarray(p.image)[..., :3].reshape(-1, 3).mean(0) - RED).max() < 25]
    assert reds, "the sign's red picture did not come back"
    prj.undo()
    assert len(prj.models) == 1  # one undo step takes the 3DML out again


def test_a_new_design_takes_the_3dmls_place(fake, tmp_path):
    prj = _design()
    prj.export_map(tmp_path / "site.3dml")
    new = Project()
    new.new_scene()
    r = new.import_geo(tmp_path / "site.3dml")
    assert "from the file" in r.placed and new.location.is_set
    lonlat_new = new.geo_frame().lonlat(_model_points(r.models[0]))
    lonlat_old = prj.geo_frame().lonlat(_world_points(prj))
    metres = np.array([111320 * np.cos(np.radians(1.5583)), 110574, 1.0])
    assert _nearest(lonlat_new * metres, lonlat_old * metres) < 0.005


def test_a_design_in_a_projected_grid_keeps_it_through_the_prj(fake, tmp_path):
    prj = _design(epsg=32649)
    prj.export_map(tmp_path / "utm.3dml")
    prj_text = (tmp_path / "utm.prj").read_text(encoding="utf-8")
    assert pyproj.CRS.from_wkt(prj_text).to_epsg() == 32649
    new = Project()
    new.new_scene()
    r = new.import_geo(tmp_path / "utm.3dml")
    assert new.location.epsg == 32649
    real_new = _model_points(r.models[0]) + new.offset
    real_old = _world_points(prj) + prj.offset
    assert _nearest(real_new, real_old) < 0.005 and _nearest(real_old, real_new) < 0.005


def test_a_prj_already_there_is_left_alone_and_the_model_still_lands_right(fake, tmp_path):
    theirs = pyproj.CRS.from_epsg(3376).to_wkt("WKT1_GDAL")  # e.g. a shapefile's, with the same name
    (tmp_path / "utm.prj").write_text(theirs, encoding="utf-8")
    prj = _design(epsg=32649)
    prj.export_map(tmp_path / "utm.3dml")
    assert (tmp_path / "utm.prj").read_text(encoding="utf-8") == theirs
    new = Project()
    new.new_scene()
    r = new.import_geo(tmp_path / "utm.3dml")
    assert new.location.epsg == 3376  # opened in that grid, but at the same place on Earth
    a = new.geo_frame().lonlat(_model_points(r.models[0]))
    b = prj.geo_frame().lonlat(_world_points(prj))
    metres = np.array([111320 * np.cos(np.radians(1.55)), 110574, 1.0])
    assert _nearest(a * metres, b * metres) < 0.01


def test_save_as_3dml_from_the_file_menu_writes_one_that_opens_again(fake, tmp_path, qapp):
    from test_save_as import Host
    from postterra_sketchmapper.ui import save_as

    assert save_as.SAVE_TYPES[".3dml"] == "Skyline 3D mesh layer (*.3dml)" and ".3dml" in save_as.MAP_EXTS
    assert save_as.ext_for("site.3dml") == ".3dml"
    assert save_as.ext_for("site", "Skyline 3D mesh layer (*.3dml)") == ".3dml"
    host = Host()
    try:
        host.project = _design()
        save_as.save_as(host, tmp_path / "site", ".3dml")
        assert not host.errors and (tmp_path / "site.3dml").is_file()
        assert host.cmd_bar.lines[-1].startswith("Exported site.3dml")
        r = Project().import_geo(tmp_path / "site.3dml")
        assert r.models and sum(len(p.faces) for p in r.models[0].parts) == \
            sum(len(o.faces) for o in host.project.scene_objects())
    finally:
        host.deleteLater()


def test_the_grid_is_read_from_the_prj_else_from_the_3dml_itself(tmp_path):
    photomesh = tmp_path / "mesh.3dml"
    db = sqlite3.connect(photomesh)
    db.execute("CREATE TABLE ThreeDML_Projects(Id INTEGER PRIMARY KEY, WKTFull TEXT)")
    utm = pyproj.CRS.from_epsg(32649).to_wkt("WKT1_GDAL")
    db.execute("INSERT INTO ThreeDML_Projects VALUES (1, ?)",
               (f'COMPD_CS["UTM zone 49, Northern Hemisphere + 5773",{utm},VERT_CS["EGM96 height",'
                'VERT_DATUM["EGM96 geoid",2005],UNIT["metre",1],AUTHORITY["EPSG","5773"]]]',))
    db.commit()
    db.close()
    assert skyline3dml.grid_of(photomesh) == 32649  # PhotoMesh's own grid (UTM zone 49 + 5773)
    (tmp_path / "mesh.prj").write_text(pyproj.CRS.from_epsg(3376).to_wkt("WKT1_GDAL"), encoding="utf-8")
    assert skyline3dml.grid_of(photomesh) == 3376  # the .prj beside it comes first
    (tmp_path / "plain.3dml").write_bytes(b"not a database at all")
    assert skyline3dml.grid_of(tmp_path / "plain.3dml") is None


# ---------------------------------------------------------------- refusals, in plain words
def test_without_skylines_converter_it_says_so_and_writes_nothing(no_converter, tmp_path):
    prj = _design()
    ok, why = skyline3dml.status()
    assert not ok and "TerraExplorer Pro" in why and "SLMeshConverter.exe" in why
    with pytest.raises(skyline3dml.SkylineUnavailable, match="TerraExplorer Pro"):
        prj.export_map(tmp_path / "site.3dml")
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "given.3dml").write_bytes(b"x" * 100)
    with pytest.raises(skyline3dml.SkylineUnavailable, match="SLMeshConverter.exe"):
        prj.import_geo(tmp_path / "given.3dml")
    assert len(prj.models) == 1


def test_an_expired_skyline_licence_is_said_plainly(fake, tmp_path):
    fake.setenv("FAKE_SLMC_SAY", "expired")
    with pytest.raises(skyline3dml.SkylineUnavailable) as e:
        _design().export_map(tmp_path / "site.3dml")
    text = str(e.value)
    assert "licence" in text and "expired" in text and "8814-400-0-9049" in text and "License Manager" in text
    assert not (tmp_path / "site.3dml").exists()


def test_a_converter_error_is_passed_on_in_its_words(fake, tmp_path):
    fake.setenv("FAKE_SLMC_SAY", "fail")
    with pytest.raises(ValueError, match="Skyline's converter.*bad tile"):
        _design().export_map(tmp_path / "site.3dml")


def test_open_refusals(fake, tmp_path, monkeypatch):
    prj = _design()
    with pytest.raises(ValueError, match="was not found"):
        prj.import_geo(tmp_path / "missing.3dml")
    (tmp_path / "empty.3dml").write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        prj.import_geo(tmp_path / "empty.3dml")
    (tmp_path / "big.3dml").write_bytes(b"x" * 1000)
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(skyline3dml.shutil, "disk_usage", lambda _p: Usage(10 ** 9, 10 ** 9, 5 * 10 ** 8))
    with pytest.raises(ValueError, match="GB free"):
        prj.import_geo(tmp_path / "big.3dml")
    assert len(prj.models) == 1


def test_a_3dml_too_big_even_coarse_names_skylines_tools_not_arcgis(fake, tmp_path, monkeypatch):
    from postterra_sketchmapper import slpk_import

    _design().export_map(tmp_path / "site.3dml")
    monkeypatch.setattr(slpk_import, "MAX_TRIANGLES", 1)
    with pytest.raises(ValueError) as e:
        Project().import_geo(tmp_path / "site.3dml")
    assert "site.3dml" in str(e.value) and "ArcGIS" not in str(e.value) and ".slpk" not in str(e.value)


def test_the_converter_never_opens_a_window(monkeypatch, tmp_path):
    seen = {}

    class Stop(Exception):
        pass

    def popen(cmd, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(skyline3dml, "converter_command", lambda: ["SLMeshConverter.exe"])
    monkeypatch.setattr(skyline3dml.subprocess, "Popen", popen)
    with pytest.raises(Stop):
        skyline3dml.run_converter(["-cmd", "convert"])
    if sys.platform == "win32":
        assert seen["creationflags"] & subprocess.CREATE_NO_WINDOW
    assert seen["stdin"] == subprocess.DEVNULL


def test_a_running_converter_is_stopped_when_the_app_quits(fake, tmp_path):
    fake.setenv("FAKE_SLMC_SLEEP", "60")
    failed = []

    def save():
        try:
            _design().export_map(tmp_path / "site.3dml")
        except ValueError as e:
            failed.append(str(e))

    t = threading.Thread(target=save)
    t.start()
    for _ in range(200):
        if skyline3dml.running():
            break
        time.sleep(0.05)
    assert skyline3dml.running()
    skyline3dml.stop_all()
    t.join(20)
    assert not t.is_alive() and failed and "stopped" in failed[0]
    assert not skyline3dml.running()


# ---------------------------------------------------------------- the menus
def test_3dml_is_on_the_map_menu_the_export_window_and_save_as(qapp):
    from postterra_sketchmapper.ui import export_dialog, save_as
    from postterra_sketchmapper.ui.maptools import MAP_FORMATS

    assert MAP_FORMATS[".3dml"][0] == "Skyline 3DML…"
    assert ".3dml" in export_dialog.EXPORT_KINDS and ".3dml" in export_dialog.MAP_KINDS
    assert list(save_as.SAVE_TYPES)[-1] == ".3dml"


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _menu(win, title):
    return next(a.menu() for a in win.main_menu.actions() if a.menu() is not None
                and a.menu().title().replace("&", "") == title)


def test_the_window_imports_exports_and_opens_a_3dml(fake, win, tmp_path, monkeypatch):
    from postterra_sketchmapper import gui

    m = _menu(win, "Map")
    texts = [a.text() for a in m.actions()]
    assert "Import Skyline 3DML…" in texts
    maps = next(a.menu() for a in m.actions() if a.menu() is not None and a.text() == "Export for maps")
    assert "Skyline 3DML…" in [a.text() for a in maps.actions()]
    assert "*.3dml" in gui.OPEN_FILTER and ".3dml" in gui.SKYLINE_EXTS
    win.project = _design()
    win.export_map(".3dml", str(tmp_path / "site.3dml"))
    assert (tmp_path / "site.3dml").is_file()
    before = len(win.project.models)
    win.open_data(str(tmp_path / "site.3dml"))  # Open, a dropped file and the Import item all come here
    assert len(win.project.models) == before + 1
    monkeypatch.setattr(win, "_ask_open_paths", lambda *a, **k: [str(tmp_path / "site.3dml")])
    win.import_3dml_dialog()
    assert len(win.project.models) == before + 2
