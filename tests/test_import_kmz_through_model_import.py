"""A Google Earth file (KMZ, KML) picked in Import 3D model (Ctrl+I, the Warehouse's Import…) comes in through the
Google Earth import, as Open and drag and drop already did: its models go to their place on the map instead of an
error box. A geodatabase picked there goes to its own import too. The message for scripts names the Map menu,
where those imports are. Off-screen, no network."""
import numpy as np
import pytest

pytest.importorskip("pyproj")
pytest.importorskip("collada")

from postterra_sketchmapper.project import Project  # noqa: E402
from test_kmz_import import WATERFRONT, dae_box, kml, model_pm, polygon_pm, ring_at, write_kmz  # noqa: E402


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.map_wanted = False  # no satellite map: nothing reaches the network
    errors = []
    monkeypatch.setattr(w, "error", lambda msg, *a, **k: errors.append(msg))
    w.errors_seen = errors
    yield w
    w._may_close = lambda *a: True
    w.close()


def _house_kmz(tmp_path):
    return write_kmz(tmp_path / "1_The_White_Barouk.kmz", kml(model_pm("House", "models/house.dae", *WATERFRONT)),
                     {"models/house.dae": dae_box((10, 8, 6))})


def _obj(tmp_path):
    p = tmp_path / "cube.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                 "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n")
    return p


def test_a_kmz_picked_in_import_3d_model_comes_in_at_its_place(win, tmp_path):
    win.import_model_dialog(str(_house_kmz(tmp_path)))
    assert win.errors_seen == []
    prj = win.project
    assert len(prj.models) == 1 and prj.location.is_set, "the model came in and the design got its place"
    lo, hi = prj.models[0].bounds()
    assert np.allclose(np.asarray(hi) - np.asarray(lo), (10, 8, 6), atol=0.05)
    assert "Placed on the map from 1_The_White_Barouk.kmz" in win.statusBar().currentMessage()


def test_a_kml_outline_picked_in_import_3d_model_becomes_a_building(win, tmp_path):
    p = tmp_path / "plot.kml"
    p.write_text(kml(polygon_pm("Plot", [ring_at(*WATERFRONT, 30, 20)], alt=9.0)))
    win.import_model_dialog(str(p))
    assert win.errors_seen == [] and len(win.project.buildings) == 1


def test_a_kmz_and_a_model_picked_together_both_come_in(win, tmp_path, monkeypatch):
    picked = [str(_obj(tmp_path)), str(_house_kmz(tmp_path))]
    monkeypatch.setattr(win, "_ask_open_paths", lambda *a, **k: picked)
    win.import_model_dialog()
    assert win.errors_seen == []
    assert len(win.project.models) == 2 and win.project.location.is_set


def test_a_geodatabase_picked_in_import_3d_model_goes_to_its_own_import(win, tmp_path, monkeypatch):
    gdb = tmp_path / "THE_WHITE_BAROUK.gdb"
    gdb.mkdir()
    asked = []
    monkeypatch.setattr(win.project, "import_gdb", lambda path, height=6.0: asked.append(str(path)) or (
        _ for _ in ()).throw(ValueError("no outlines in it")))
    win.import_model_dialog(str(gdb))
    assert asked == [str(gdb)], "it went to the geodatabase import, not the 3D model reader"
    assert win.errors_seen == ["Couldn't import THE_WHITE_BAROUK.gdb: no outlines in it"]


def test_the_message_for_scripts_names_the_map_menu(tmp_path):
    prj = Project()
    with pytest.raises(ValueError, match="Map → Import Google Earth"):
        prj.import_model(_house_kmz(tmp_path))
    gdb = tmp_path / "x.gdb"
    gdb.mkdir()
    with pytest.raises(ValueError, match="Map → Import File Geodatabase"):
        prj.import_model(gdb)
