"""Level snap in the window: Push/Pull (and later Move) snaps to the level of what the cursor points at, a parallel
face nearby pulls the dragged face flush, OSNAP off turns it off (spec 2026-12-17-level-snap-design.md)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.level_snap import LevelTarget

D = np.array([-0.3, 1.0, -0.3]) / np.linalg.norm([-0.3, 1.0, -0.3])


def _screen(p):
    x, y, z = (float(c) for c in np.asarray(p, float)[:3])
    return 100 * x + 30 * y, 100 * z + 30 * y, y


def _ray(sx, sy):
    return np.array([sx / 100.0, 0.0, sy / 100.0]) - 100 * D, D


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._grip_ray = w._display_ray = _ray
    w._grip_screen = _screen
    w._label_display = lambda p: _screen(p)[:2]  # 100 px a metre across x: the 8 px pull is 0.08 m
    w._grip_keys = lambda: (False, False)
    w._view_at = lambda x, y: w.main_view
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


def _no_target(win, monkeypatch):
    monkeypatch.setattr(win, "_level_find", lambda *a, **k: None)


def _target(win, monkeypatch, point, kind="endpoint", label="Endpoint", owner="Building #2"):
    monkeypatch.setattr(win, "_level_find",
                        lambda *a, **k: LevelTarget(np.asarray(point, float), kind, label, owner))


def _east_push(win, b2_height=4.0, extra=()):
    """B1 box(0,0,10,6) 6 m, B2 box(10.5,0,14,6) beside it; Push/Pull pressed on B1's east wall."""
    b1 = win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    b2 = win.project.add_building(box(10.5, 0, 14, 6), b2_height, base_z=0.0)
    others = [win.project.add_building(p, 6.0, base_z=0.0) for p in extra]
    win._after_model_change()
    win.set_mode("pushpull")
    hit = {"bid": b1.id, "mid": None, "pos": np.array([10.0, 3.0, 3.0]), "normal": np.array([1.0, 0.0, 0.0])}
    d = win._begin_face_drag(hit, win.project.building(b1.id))
    assert d is not None
    win.project.checkpoint()
    d["base"] = win.project.building_pose([b1.id])
    return b1.id, b2.id, others, d


def _drag(win, d, raw):
    sx, sy = _screen(np.asarray(d["pos"], float) + np.asarray(d["dir"], float) * raw)[:2]
    win._drag = d
    win._drag_update(sx, sy)
    return win.statusBar().currentMessage()


# =========================================================================== A. point to snap
def test_point_snap_to_other_buildings_endpoint(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    _target(win, monkeypatch, (10.5, 0.0, 4.0))
    msg = _drag(win, d, 1.3)
    assert d["t"] == pytest.approx(0.5, abs=1e-9)
    assert "level with Endpoint (Building #2)" in msg
    assert d["_lvl_kind"] == "point"


def test_point_snap_on_face_flush(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    _target(win, monkeypatch, (10.5, 2.0, 1.0), "on_face", "On Face")
    msg = _drag(win, d, 2.0)
    assert d["t"] == pytest.approx(0.5, abs=1e-9) and "level with On Face (Building #2)" in msg


# =========================================================================== B. magnet
def test_cursor_on_dragged_face_uses_magnet(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    _no_target(win, monkeypatch)
    msg = _drag(win, d, 0.46)
    assert d["t"] == pytest.approx(0.5, abs=1e-9) and "flush with Building #2" in msg
    assert d["_lvl_kind"] == "magnet"
    msg = _drag(win, d, 0.40)
    assert d["t"] == pytest.approx(0.40, abs=1e-9) and "flush with" not in msg


def test_far_parallel_wall_is_not_a_magnet(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win, extra=[box(10.47, 50, 13, 56)])  # its west wall would be nearer (0.47)
    _no_target(win, monkeypatch)
    _drag(win, d, 0.46)
    assert d["t"] == pytest.approx(0.5, abs=1e-9)


def test_hidden_building_is_not_a_magnet(win, monkeypatch):
    _b1, b2, _o, d = _east_push(win)
    win.hidden_ids = set(win.hidden_ids) | {b2}
    _no_target(win, monkeypatch)
    _drag(win, d, 0.46)
    assert d["t"] == pytest.approx(0.46, abs=1e-9)


def test_osnap_off_keeps_the_raw_distance(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    _target(win, monkeypatch, (10.5, 0.0, 4.0))
    win.osnap_on = False
    msg = _drag(win, d, 0.46)
    assert d["t"] == pytest.approx(0.46, abs=1e-9) and "level with" not in msg and "flush with" not in msg


# =========================================================================== with what was there
def test_carve_limit_still_caps_a_snapped_push(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    d["_push_limit"] = -3.0  # as a gable triangle carved to the back wall would have (Solid.push_limit)
    _target(win, monkeypatch, (-5.0, 3.0, 3.0))  # 15 m in: past the limit
    msg = _drag(win, d, -1.0)
    assert d.get("limited") is True and msg.startswith("Offset limited")
    assert "level with" not in msg  # clamped, so not level with the target


def test_session_follows_direction_toggle(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    _no_target(win, monkeypatch)
    _drag(win, d, 0.2)
    d["dir"] = np.array([0.0, 0.0, 1.0])  # as Up/V does on a sloped face
    _drag(win, d, 0.2)
    assert len(d["_lvl"]) == 2


def test_snapped_push_commits_one_undo_and_typed_after(win, monkeypatch):
    b1, _b2, _o, d = _east_push(win)
    _no_target(win, monkeypatch)
    undo0 = len(win.project._undo)
    _drag(win, d, 0.46)
    win._end_drag()
    assert win.project.building(b1).polygon.bounds[2] == pytest.approx(10.5, abs=1e-9)
    assert len(win.project._undo) == undo0
    assert win._typed_after_drag("0.7")
    assert win.project.building(b1).polygon.bounds[2] == pytest.approx(10.7, abs=1e-9)
    win.project.undo()
    assert win.project.building(b1).polygon.bounds[2] == pytest.approx(10.0, abs=1e-9)


def test_end_drag_removes_the_dotted_line(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    _target(win, monkeypatch, (10.5, 0.0, 4.0))
    _drag(win, d, 1.3)
    assert "level_snap_line" in win.plotter.actors
    win._end_drag()
    assert "level_snap_line" not in win.plotter.actors
