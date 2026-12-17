"""Level snap with the real camera and real picking (no stand-ins): what is hidden behind the dragged face, the dragged
building or the moved building is never a target (review of PR #23)."""
import numpy as np
import pytest
from shapely.geometry import box


@pytest.fixture
def rwin(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1200, 800)
    w.show()
    qapp.processEvents()
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


def _look(w, qapp, cam, focal):
    w.plotter.ren_win.SetSize(1000, 700)
    w.plotter.camera_position = [cam, focal, (0, 0, 1)]
    w.plotter.render()
    qapp.processEvents()


def _push(w, b1, pos, normal):
    w.set_mode("pushpull")
    hit = {"bid": b1, "mid": None, "pos": np.asarray(pos, float), "normal": np.asarray(normal, float)}
    d = w._begin_face_drag(hit, w.project.building(b1))
    w.project.checkpoint()
    d["base"] = w.project.building_pose([b1])
    w._drag = d
    return d


def test_a_roof_pulled_up_never_snaps_to_a_roof_hidden_behind_its_building(rwin, qapp):
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    prj.add_building(box(-20, -5, -2, 10), 3.0, base_z=0.0)  # lower, behind B1 in the view
    rwin._after_model_change()
    _look(rwin, qapp, (40, 3, 20), (5, 3, 6))
    d = _push(rwin, b1, (5.0, 3.0, 6.0), (0.0, 0.0, 1.0))
    for t in (0.3, 0.6, 1.0, 1.37):
        rwin._drag_update(*rwin._label_display(np.array([5.0, 3.0, 6.0 + t])))
        assert d["t"] == pytest.approx(t, abs=1e-6), rwin.statusBar().currentMessage()
    rwin._end_drag()


def test_a_wall_pulled_out_never_snaps_to_a_wall_hidden_behind_its_building(rwin, qapp):
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    prj.add_building(box(-14, -30, -10, 10), 10.0, base_z=0.0)  # its east wall faces the same way, behind B1
    rwin._after_model_change()
    _look(rwin, qapp, (30, 25, 4), (10, 3, 3))
    d = _push(rwin, b1, (10.0, 3.0, 3.0), (1.0, 0.0, 0.0))
    for t in (0.3, 0.6, 1.0, 1.37):
        rwin._drag_update(*rwin._label_display(np.array([10.0 + t, 3.0, 3.0])))
        assert d["t"] == pytest.approx(t, abs=1e-6), rwin.statusBar().currentMessage()
    rwin._end_drag()


def test_a_building_moved_up_never_snaps_to_an_edge_hidden_behind_it(rwin, qapp):
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    prj.add_building(box(-30, -40, -12, 20), 9.0, base_z=0.0)  # behind B1 in the view
    rwin._after_model_change()
    rwin.set_mode("movebld")
    _look(rwin, qapp, (40, 3, 8), (10, 3, 3))
    rwin._pp_scene_snap()
    prj.checkpoint()
    pos = np.array([10.0, 3.0, 3.0])  # grabbed on its east wall; the cursor stays on that wall
    d = {"kind": "move", "ids": [b1], "mids": [], "pos": pos, "origin": pos[:2].copy(), "copy": None, "a0": 0.0,
         "axis": "z", "r0": 1.0, "lock": "z", "base": prj.item_pose([b1], [])}
    rwin._drag = d
    for dz in (0.25, 0.5, 1.0, 2.5):
        rwin._drag_update(*rwin._label_display(pos + (0.0, 0.0, dz)))
        assert prj.building(b1).base_z == pytest.approx(dz, abs=1e-6), rwin.statusBar().currentMessage()
    rwin._end_drag()
