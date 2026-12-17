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


def test_a_roof_pulled_down_to_a_shared_corner_snaps_from_any_side_of_it(rwin, qapp):
    """The dragged building's own faces hide only what is behind them on the line of sight to the target, not on the
    cursor's ray: a corner it shares with a terraced neighbour snaps with the mouse a few pixels to any side."""
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    prj.add_building(box(10, 0, 14, 6), 4.0, base_z=0.0)  # terraced: shares x = 10
    rwin._after_model_change()
    _look(rwin, qapp, (25, -25, 18), (8, 3, 4))
    d = _push(rwin, b1, (5.0, 3.0, 6.0), (0.0, 0.0, 1.0))
    missed = []
    for corner in ((10, 0, 4), (10, 6, 4)):
        cx, cy = rwin._label_display(np.array(corner, float))
        for off in ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4), (-6, -6), (6, 6), (-6, 6), (6, -6)):
            rwin._drag_update(*rwin._label_display(np.array([5.0, 3.0, 6.3])))
            rwin._drag_update(cx + off[0], cy + off[1])
            if abs(d["t"] + 2.0) > 1e-6:
                missed.append((corner, off, round(d["t"], 3)))
    rwin._end_drag()
    assert missed == []


def test_a_roof_held_over_a_taller_roof_stays_level_with_it(rwin, qapp):
    """Level with a face: on the next mouse move that face is at the dragged face's level, but it is not the dragged
    face, so it is still the target (no flicker between the two)."""
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    prj.add_building(box(14, 8, 18, 12), 8.0, base_z=0.0)
    rwin._after_model_change()
    _look(rwin, qapp, (40, 3, 20), (5, 3, 6))
    d = _push(rwin, b1, (5.0, 3.0, 6.0), (0.0, 0.0, 1.0))
    rwin._drag_update(*rwin._label_display(np.array([5.0, 3.0, 6.5])))
    got = []
    for p in [(16.5, 9.5, 8), (16.6, 9.5, 8), (16.7, 9.6, 8), (16.8, 9.6, 8), (16.9, 9.7, 8), (17.0, 9.7, 8)]:
        rwin._drag_update(*rwin._label_display(np.array(p, float)))
        got.append(round(d["t"], 6))
    rwin._end_drag()
    assert got == [2.0] * 6



@pytest.mark.parametrize("target", [(0, 12, 9), (10, 12, 9), (5, 12, 9), (0, 18, 9)])
def test_a_roof_pulled_up_snaps_to_a_taller_building_seen_above_it(rwin, qapp, target):
    """The tester's case: a box's roof pulled up level with a taller building behind it. On the screen its corners
    are above the dragged roof; the mouse on them points at them (the roof is not in the way)."""
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0).id
    prj.add_building(box(0, 12, 10, 18), 9.0, base_z=0.0)
    rwin._after_model_change()
    _look(rwin, qapp, (5, -30, 12), (5, 3, 4))
    d = _push(rwin, b1, (5.0, 3.0, 4.0), (0.0, 0.0, 1.0))
    rwin._drag_update(*rwin._label_display(np.array([5.0, 3.0, 4.4])))
    rwin._drag_update(*rwin._label_display(np.array(target, float)))
    msg = rwin.statusBar().currentMessage()
    rwin._end_drag()
    assert d["t"] == pytest.approx(5.0, abs=1e-6), msg


@pytest.mark.parametrize("target", [(0, 12, 9), (10, 12, 9), (5, 12, 9), (0, 18, 9)])
def test_a_building_moved_up_snaps_to_a_taller_building_seen_above_it(rwin, qapp, target):
    prj = rwin.project
    b1 = prj.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0).id
    prj.add_building(box(0, 12, 10, 18), 9.0, base_z=0.0)
    rwin._after_model_change()
    rwin.set_mode("movebld")
    _look(rwin, qapp, (5, -40, 25), (5, 6, 4))
    rwin._pp_scene_snap()
    prj.checkpoint()
    pos = np.array([5.0, 0.0, 4.0])  # grabbed at its roof's front edge middle
    d = {"kind": "move", "ids": [b1], "mids": [], "pos": pos, "origin": pos[:2].copy(), "copy": None, "a0": 0.0,
         "axis": "z", "r0": 1.0, "lock": "z", "base": prj.item_pose([b1], [])}
    rwin._drag = d
    rwin._drag_update(*rwin._label_display(pos + (0.0, 0.0, 0.3)))
    rwin._drag_update(*rwin._label_display(np.array(target, float)))
    msg = rwin.statusBar().currentMessage()
    rwin._end_drag()
    assert prj.building(b1).base_z == pytest.approx(5.0, abs=1e-6), msg
