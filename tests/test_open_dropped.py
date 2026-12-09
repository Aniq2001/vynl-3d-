"""Files dropped on PostTerra's icon or window, or handed over by a second start: a small 3D model lands on the mouse
in the open design (as a 3D Warehouse download does); everything else opens as before."""
import zipfile

import pytest

from postterra_sketchmapper import warehouse as wh


def _file(folder, name, data=b"solid x\nendsolid x\n"):
    p = folder / name
    p.write_bytes(data)
    return p


def _zip(folder, name, members):
    p = folder / name
    with zipfile.ZipFile(p, "w") as z:
        for m in members:
            z.writestr(m, "x")
    return p


# ---------------------------------------------------------------------------------------------- the rule
def test_a_small_model_goes_on_the_mouse(tmp_path):
    skp, glb, obj = (_file(tmp_path, n) for n in ("chair.skp", "chair.glb", "chair.obj"))
    assert all(wh.goes_on_mouse(p) for p in (skp, glb, obj))
    assert wh.goes_on_mouse(str(skp)), "a path given as text works too"


def test_a_model_over_100_mb_does_not(tmp_path):
    big = tmp_path / "city.obj"
    with open(big, "wb") as f:
        f.truncate(wh.PLACE_MAX + 1)
    assert wh.PLACE_MAX == 100 * 1024 * 1024 and not wh.goes_on_mouse(big)


def test_a_gltf_does_not_it_needs_the_files_beside_it(tmp_path):
    assert not wh.goes_on_mouse(_file(tmp_path, "chair.gltf", b"{}"))


def test_a_zip_goes_only_with_a_model_inside(tmp_path):
    with_model = _zip(tmp_path, "chair.zip", ["chair/chair.obj", "chair/readme.txt"])
    without = _zip(tmp_path, "notes.zip", ["readme.txt"])
    assert wh.goes_on_mouse(with_model) and not wh.goes_on_mouse(without)


def test_a_kmz_goes_only_with_a_dae_model_inside(tmp_path):
    with_dae = _zip(tmp_path, "house.kmz", ["doc.kml", "models/house.dae"])
    places_only = _zip(tmp_path, "places.kmz", ["doc.kml"])
    assert wh.goes_on_mouse(with_dae) is (".dae" in wh._model_exts()) and not wh.goes_on_mouse(places_only)


def test_scans_drawings_projects_folders_and_broken_files_do_not(tmp_path):
    las, dxf, ptsm = (_file(tmp_path, n) for n in ("scan.las", "plan.dxf", "site.ptsm"))
    gdb_folder = tmp_path / "site.gdb"
    gdb_folder.mkdir()
    missing = tmp_path / "gone.skp"
    broken_zip = _file(tmp_path, "broken.zip", b"not a zip")
    assert not any(wh.goes_on_mouse(p) for p in (las, dxf, ptsm, gdb_folder, missing, broken_zip))


# ---------------------------------------------------------------------------------------------- the main window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.placed, w.opened = [], []
    w.bring_in_warehouse_file = lambda path, *a, **k: w.placed.append(str(path))  # what lands on the mouse
    w.open_data = lambda path=None: w.opened.append(str(path))  # what opens as before (import windows, projects)
    yield w
    w._may_close = lambda: True
    w.close()


def test_a_dropped_small_model_goes_on_the_mouse_and_the_rest_opens_as_before(win, tmp_path):
    chair_skp, scan_las, site_ptsm = (_file(tmp_path, n) for n in ("chair.skp", "scan.las", "site.ptsm"))
    for p in (chair_skp, scan_las, site_ptsm):
        win.open_dropped(str(p))
    assert win.placed == [str(chair_skp)] and win.opened == [str(scan_las), str(site_ptsm)]


def _unsaved(win, answer):
    """The open design has a building that isn't saved; *answer* is what the person picks in the question."""
    from shapely.geometry import box

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    assert win.project.has_unsaved_changes
    win.synchronous = False  # somebody is there to answer
    win.asked = []
    win._ask_before_close = lambda *opening: win.asked.append(opening) or answer


def test_a_dropped_project_or_scan_asks_before_it_replaces_unsaved_work(win, tmp_path):
    site_ptsm, scan_las = _file(tmp_path, "site.ptsm"), _file(tmp_path, "scan.las")
    _unsaved(win, "cancel")
    win.open_dropped(str(site_ptsm))
    win.open_dropped(str(scan_las))
    assert win.opened == [] and win.asked == [("site.ptsm",), ("scan.las",)]


def test_open_without_saving_opens_it_and_what_only_adds_to_the_design_never_asks(win, tmp_path):
    site_ptsm, chair_skp, plan_dxf = (_file(tmp_path, n) for n in ("site.ptsm", "chair.skp", "plan.dxf"))
    _unsaved(win, "close")
    for p in (site_ptsm, chair_skp, plan_dxf):
        win.open_dropped(str(p))
    assert win.asked == [("site.ptsm",)]
    assert win.opened == [str(site_ptsm), str(plan_dxf)] and win.placed == [str(chair_skp)]


def test_a_model_dropped_while_presenting_leaves_present_before_it_goes_on_the_mouse(win, tmp_path):
    chair_skp = _file(tmp_path, "chair.skp")
    steps = []
    win._present_state = {}  # presenting: placing refuses then (warehousetools.start_warehouse_placing)
    win.leave_present = lambda: (steps.append("left Present"), setattr(win, "_present_state", None))
    win.bring_in_warehouse_file = lambda path, *a, **k: steps.append("refused" if win.is_presenting else "placed")
    win.open_dropped(str(chair_skp))
    assert steps == ["left Present", "placed"]


def test_a_model_dropped_on_the_window_goes_on_the_mouse(win, tmp_path):
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt

    chair_skp = _file(tmp_path, "chair.skp")
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(chair_skp))])
    win.dropEvent(QtGui.QDropEvent(QtCore.QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    assert win.placed == [str(chair_skp)] and win.opened == []


def test_handed_over_files_bring_a_minimised_window_up_and_arrive_in_order(qapp, win, tmp_path):
    chair_skp, car_glb = (_file(tmp_path, n) for n in ("chair.skp", "car.glb"))
    win.show()
    win.showMinimized()
    qapp.processEvents()
    assert win.isMinimized()
    win.take_handed_over([str(chair_skp), str(car_glb)])
    qapp.processEvents()
    assert not win.isMinimized() and win.placed == [str(chair_skp), str(car_glb)]


def test_the_window_listens_under_this_profiles_name(win):
    from postterra_sketchmapper import handoff

    assert win.listen_for_handoff() is True and win._handoff is not None
    assert win._handoff.name == handoff.server_name()
