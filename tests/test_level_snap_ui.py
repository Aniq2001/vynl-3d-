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


# =========================================================================== edge raise, box drags, roof side pull
def _two_blocks(win, h1=6.0, h2=4.0):
    b1 = win.project.add_building(box(0, 0, 10, 6), h1, base_z=0.0)
    b2 = win.project.add_building(box(10.5, 0, 14, 6), h2, base_z=0.0)
    win._after_model_change()
    win.project.checkpoint()
    return b1.id, b2.id


def test_edge_raise_goes_to_a_point_under_the_mouse_by_the_edge_drags_own_snap(win, monkeypatch):
    """Edges and corners have their own snap since main's ui/edge_drags.py: the level snap stands aside (no dotted
    line, no second answer), and the tester's case still works."""
    from postterra_sketchmapper.pinpoint3d import PinpointHit
    from postterra_sketchmapper.ui.level_snap_tools import LINE_NAME

    b1, b2 = _two_blocks(win, h2=7.5)
    win.set_mode("movebld")
    d = _edge_drag(win, b1)
    d["lock"] = "z"
    hit = PinpointHit(np.array([10.5, 0.0, 7.5]), "endpoint", "Endpoint", "#16a34a", 0.0, owner_key=("building", b2))
    monkeypatch.setattr(win, "pinpoint_pick_3d", lambda *a, **k: hit)
    called = []
    monkeypatch.setattr(win, "_level_t", lambda *a, **k: called.append(1) or 0.0)
    _drag(win, d, 0.4)
    assert float(win.project.view_solid(b1).vertices[:, 2].max()) == pytest.approx(7.5, abs=1e-9)
    assert called == [] and LINE_NAME not in win.plotter.actors


def _edge_drag(win, b1):
    a, b = np.array([10.0, 0.0, 6.0]), np.array([10.0, 6.0, 6.0])  # B1's top east edge
    d = {"kind": "edge", "ids": [b1], "a": a, "b": b, "pos": np.array([10.0, 3.0, 6.0]),
         "dir": np.array([0.0, 0.0, 1.0]), "point": False}
    d["base"] = win.project.building_pose([b1])
    return d






def test_box_height_drag_snaps_to_level(win, monkeypatch):
    b1, _b2 = _two_blocks(win)
    win.set_mode("pushpull")
    d = {"kind": "roof", "ids": [b1], "pos": np.array([5.0, 3.0, 6.0]), "dir": np.array([0.0, 0.0, 1.0]), "h0": 6.0}
    d["base"] = win.project.building_pose([b1])
    _target(win, monkeypatch, (12.0, 3.0, 7.25), "on_face", "On Face")
    msg = _drag(win, d, 0.6)
    assert win.project.building(b1).height == pytest.approx(7.25, abs=1e-9)
    assert "level with On Face (Building #2)" in msg


def test_box_wall_drag_magnet(win, monkeypatch):
    from postterra_sketchmapper.gui import nearest_edge

    b1, _b2 = _two_blocks(win)
    win.set_mode("pushpull")
    ring, edge = nearest_edge(win.project.building(b1).polygon, (10.0, 3.0))
    d = {"kind": "wall", "ids": [b1], "pos": np.array([10.0, 3.0, 3.0]), "dir": np.array([1.0, 0.0, 0.0]),
         "ring": ring, "edge": edge}
    d["base"] = win.project.building_pose([b1])
    _no_target(win, monkeypatch)
    msg = _drag(win, d, 0.45)
    assert win.project.building(b1).polygon.bounds[2] == pytest.approx(10.5, abs=1e-9)
    assert "flush with Building #2" in msg


def _roof_side(win):
    b1, b2 = _two_blocks(win, h2=8.0)  # B2 taller: its west wall faces back across the 0.5 m gap above B1's roof
    win.set_mode("pushpull")
    base = win.project.building_pose([b1])
    c = {"pos": np.array([9.8, 3.0, 6.0]), "n": np.array([1.0, 0.0, 0.0]), "bid": b1}
    d = win._roof_edge_drag({"base": base}, c)
    assert d["gaps"] and d["gaps"][0][0] == pytest.approx(0.5)
    return b1, d


def test_roof_side_pull_point_beats_gap(win, monkeypatch):
    _b1, d = _roof_side(win)
    _target(win, monkeypatch, (10.7, 0.0, 8.0))  # the side (at x = 10) goes out 0.7 m, though the gap is 0.5
    msg = _drag(win, d, 0.5)
    assert d["t"] == pytest.approx(0.7, abs=1e-9) and "level with Endpoint" in msg


def test_roof_side_pull_gap_beats_magnet(win, monkeypatch):
    _b1, d = _roof_side(win)
    _no_target(win, monkeypatch)
    msg = _drag(win, d, 0.3)  # the side 0.2 m short: the gap stop closes it
    assert d["t"] == pytest.approx(0.5, abs=1e-9)
    assert "the gap is closed" in msg and d.get("_lvl_kind") != "magnet"


# =========================================================================== Move along an axis / Alt vertical
def _cube_model(prj, x, y, z):
    from postterra_sketchmapper.loaders import MeshPart
    from postterra_sketchmapper.project import ModelObject, _translation

    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    m = ModelObject(id=prj._next_model_id(), name="Crate", parts=[MeshPart(vertices=v, faces=f, name="p")],
                    matrix=_translation(x, y, z))
    prj.models.append(m)
    return m.id


def _blue_move(win, mid, pos):
    win.set_mode("movebld")
    d = {"kind": "move", "ids": [], "mids": [mid], "pos": np.asarray(pos, float), "origin": np.asarray(pos[:2], float),
         "copy": None, "a0": 0.0, "axis": "z", "r0": 1.0, "lock": "z",
         "base": win.project.item_pose([], [mid])}
    return d


def _move_drag(win, d, dz):
    sx, sy = _screen(np.asarray(d["pos"], float) + (0.0, 0.0, dz))[:2]
    win._drag = d
    win._drag_update(sx, sy)
    return win.statusBar().currentMessage()


def test_blue_locked_move_of_a_model_to_a_roof_corner(win, monkeypatch):
    b1 = win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    mid = _cube_model(win.project, 2.0, -5.0, 0.0)
    win._after_model_change()
    d = _blue_move(win, mid, (2.5, -4.5, 1.0))  # grabbed by its top
    _target(win, monkeypatch, (10.0, 0.0, 6.0), owner="Building #1")
    msg = _move_drag(win, d, 3.3)
    lo, hi = win.project.model(mid).bounds()
    assert hi[2] == pytest.approx(6.0, abs=1e-9) and lo[2] == pytest.approx(5.0, abs=1e-9)
    assert "level with Endpoint (Building #1)" in msg
    assert b1.id in [b.id for b in win.project.buildings]


def test_blue_locked_move_magnet_puts_model_bottom_on_roof(win, monkeypatch):
    win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    mid = _cube_model(win.project, 4.0, 2.0, 8.0)  # over B1's roof
    win._after_model_change()
    d = _blue_move(win, mid, (4.5, 2.5, 8.0))  # grabbed by its bottom
    _no_target(win, monkeypatch)
    msg = _move_drag(win, d, -1.96)
    lo, _hi = win.project.model(mid).bounds()
    assert lo[2] == pytest.approx(6.0, abs=1e-9)
    assert "flush with Building #1 · Roof" in msg


def test_moving_items_do_not_snap_to_themselves(win):
    win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    mid = _cube_model(win.project, 4.0, 2.0, 8.0)
    win._after_model_change()
    d = _blue_move(win, mid, (4.5, 2.5, 8.0))
    sess = win._level_session(d, (0.0, 0.0, 1.0))
    assert sess["faces"] and all(tuple(f.key[:2]) != ("m", mid) for f in sess["faces"])
    assert not any(np.allclose(p, (4.0, 2.0, 8.0)) for p in sess["scene"].endpoints)
    assert sorted(sess["offsets"]) == pytest.approx([0.0, 1.0])  # its bottom and its top


def test_note_goes_when_the_axis_lock_is_let_go(win, monkeypatch):
    win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    mid = _cube_model(win.project, 2.0, -5.0, 0.0)
    win._after_model_change()
    d = _blue_move(win, mid, (2.5, -4.5, 1.0))
    _target(win, monkeypatch, (10.0, 0.0, 6.0), owner="Building #1")
    assert "level with" in _move_drag(win, d, 3.3)
    d["lock"] = None  # the arrow key let go: a free move
    monkeypatch.setattr(win, "_move_lock", lambda dd: dd.get("lock"))
    assert "level with" not in _move_drag(win, d, 0.5)


# =========================================================================== C. horizontal Move flush
def _slide_setup(win, monkeypatch, infer=None, angle=0.0):
    from shapely import affinity

    rot = (lambda g: affinity.rotate(g, angle, origin=(0, 0))) if angle else (lambda g: g)
    m = win.project.add_building(rot(box(0, 0, 4, 4)), 4.0, base_z=0.0)
    a = win.project.add_building(rot(box(10.5, 0, 14, 4)), 4.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("movebld")
    win.project.checkpoint()
    pos = np.array([2.0, 2.0, 0.0])
    d = {"kind": "move", "ids": [m.id], "mids": [], "pos": pos, "origin": pos[:2].copy(), "copy": None, "a0": 0.0,
         "axis": "z", "r0": 1.0, "lock": None, "base": win.project.item_pose([m.id], [])}

    def fake_infer(dd, raw_xy, z, screen=None, **kw):
        dx, dy = float(raw_xy[0] - pos[0]), float(raw_xy[1] - pos[1])
        return (dx, dy, None) if infer is None else (*infer(dx, dy), )

    monkeypatch.setattr(win, "_infer_move_snap", fake_infer)
    monkeypatch.setattr(win, "_move_lock", lambda dd: None)
    return m.id, a.id, d


def _slide(win, d, delta):
    sx, sy = _screen(np.asarray(d["pos"], float) + (delta[0], delta[1], 0.0))[:2]
    win._drag = d
    win._drag_update(sx, sy)
    return win.statusBar().currentMessage()


def _res(kind, line_dir=None):
    from postterra_sketchmapper.inference import InferenceResult

    return InferenceResult(point=(0.0, 0.0), kind=kind, label=kind, color="#000000",
                           line_origin=None if line_dir is None else (2.0, 2.0), line_dir=line_dir)


def test_slide_flush_across_facing_walls(win, monkeypatch):
    m, _a, d = _slide_setup(win, monkeypatch)
    msg = _slide(win, d, (6.45, 0.3))
    x0, y0, x1, _y1 = win.project.building(m).polygon.bounds
    assert x1 == pytest.approx(10.5, abs=1e-9) and y0 == pytest.approx(0.3, abs=1e-9)
    assert "flush with Building #2" in msg


def test_slide_point_inference_wins(win, monkeypatch):
    m, _a, d = _slide_setup(win, monkeypatch, infer=lambda dx, dy: (dx, dy, _res("end")))
    _slide(win, d, (6.45, 0.3))
    assert win.project.building(m).polygon.bounds[2] == pytest.approx(10.45, abs=1e-9)


def test_slide_keeps_red_axis_and_sets_distance(win, monkeypatch):
    m, _a, d = _slide_setup(win, monkeypatch, infer=lambda dx, dy: (dx, 0.0, _res("axis_x", (1.0, 0.0))))
    _slide(win, d, (6.45, 0.2))
    x0, y0, x1, _y1 = win.project.building(m).polygon.bounds
    assert x1 == pytest.approx(10.5, abs=1e-9) and y0 == pytest.approx(0.0, abs=1e-9)


def test_slide_along_the_wall_does_not_flush(win, monkeypatch):
    m, _a, d = _slide_setup(win, monkeypatch, infer=lambda dx, dy: (dx, dy, _res("axis_y", (0.0, 1.0))))
    msg = _slide(win, d, (6.45, 0.3))
    assert win.project.building(m).polygon.bounds[2] == pytest.approx(10.45, abs=1e-9) and "flush with" not in msg


def test_slide_flush_rotated_pair(win, monkeypatch):
    m, a, d = _slide_setup(win, monkeypatch, angle=30.0)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    rot = lambda v: (c * v[0] - s * v[1], s * v[0] + c * v[1])
    _slide(win, d, rot((6.45, 0.3)))
    got = np.asarray(win.project.building(m).polygon.exterior.coords)[:-1]
    want = np.asarray(rot_poly := [rot((x + 6.5, y + 0.3)) for x, y in [(0, 0), (4, 0), (4, 4), (0, 4)]])
    for p in want:
        assert np.min(np.linalg.norm(got - p, axis=1)) < 1e-6


# =========================================================================== review of the whole suite
def test_dragged_face_corners_are_not_targets(win):
    _b1, _b2, _o, d = _east_push(win)
    ends = win._level_session(d, d["dir"])["scene"].endpoints
    for corner in [(10, 0, 0), (10, 6, 0), (10, 6, 6), (10, 0, 6)]:
        assert not any(np.allclose(p, corner) for p in ends)
    assert any(np.allclose(p, (0, 0, 6)) for p in ends)  # the rest of B1 still counts


def test_a_target_not_under_the_cursor_is_ignored(win, monkeypatch):
    from postterra_sketchmapper.pinpoint3d import PinpointHit

    _b1, _b2, _o, d = _east_push(win)
    far = PinpointHit(np.array([10.5, 0.0, 4.0]), "endpoint", "Endpoint", "#22c55e", 1.0, ("b", 2))
    monkeypatch.setattr("postterra_sketchmapper.pinpoint3d.find_pinpoint_3d", lambda *a, **k: far)
    monkeypatch.setattr(win, "_pick", lambda *a, **k: None)
    _drag(win, d, 1.3)  # the cursor is on the face pulled 1.3 m out, nowhere near (10.5, 0, 4) on the screen
    assert d["t"] == pytest.approx(1.3, abs=1e-9)


def test_a_target_behind_the_dragged_face_is_ignored(win, monkeypatch):
    from postterra_sketchmapper.pinpoint3d import PinpointHit

    _b1, _b2, _o, d = _east_push(win)
    monkeypatch.setattr(win, "_pick", lambda *a, **k: None)
    monkeypatch.setattr("postterra_sketchmapper.pinpoint3d.find_pinpoint_3d", lambda *a, **k: None)
    _drag(win, d, 1.3)  # the face is drawn 1.3 m out (this mouse move puts it there)
    on_face = np.array([11.31, 3.0, 3.0])  # where the cursor is next: on that face
    behind = on_face + 5.0 * D  # straight behind it along the view
    hit = PinpointHit(behind, "on_edge", "On Edge", "#ef4444", 0.0, ("b", 2))
    monkeypatch.setattr("postterra_sketchmapper.pinpoint3d.find_pinpoint_3d", lambda *a, **k: hit)
    monkeypatch.setattr(win, "_level_near_cursor", lambda *a, **k: True)  # the stand-in view: no real screen
    _drag(win, d, 1.31)
    assert d["t"] == pytest.approx(1.31, abs=1e-9)



# =========================================================================== final review fixes
def _real_find(win, monkeypatch, pick):
    """The real _level_find, with no pinpoint point found and *pick* (or None) as the picked face."""
    monkeypatch.setattr("postterra_sketchmapper.pinpoint3d.find_pinpoint_3d", lambda *a, **k: None)
    monkeypatch.setattr(win, "_pick", lambda *a, **k: pick)


def test_box_height_drag_does_not_stick_to_its_own_top(win, monkeypatch):
    b1, _b2 = _two_blocks(win)
    win.set_mode("pushpull")
    d = {"kind": "roof", "ids": [b1], "pos": np.array([5.0, 3.0, 6.0]), "dir": np.array([0.0, 0.0, 1.0]), "h0": 6.0}
    d["base"] = win.project.building_pose([b1])
    _real_find(win, monkeypatch, None)
    _drag(win, d, 0.6)
    assert win.project.building(b1).height == pytest.approx(6.6, abs=1e-9)
    # the cursor now over the box's own top, drawn at 6.6 m, on its way to 7.0 m
    _real_find(win, monkeypatch, (None, 0, np.array([4.6, 13.0 / 3.0, 6.6]), np.array([0.0, 0.0, 1.0])))
    msg = _drag(win, d, 1.0)
    assert win.project.building(b1).height == pytest.approx(7.0, abs=1e-9) and "level with" not in msg


def test_locked_move_does_not_stick_to_its_own_roof(win, monkeypatch):
    b1 = win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    win.project.add_building(box(30, 0, 34, 4), 3.0, base_z=0.0)  # drawn in the same meshes as B1
    win._after_model_change()
    win.set_mode("movebld")
    win.project.checkpoint()
    d = {"kind": "move", "ids": [b1], "mids": [], "pos": np.array([5.0, 3.0, 6.0]), "origin": np.array([5.0, 3.0]),
         "copy": None, "a0": 0.0, "axis": "z", "r0": 1.0, "lock": "z", "base": win.project.item_pose([b1], [])}
    _real_find(win, monkeypatch, None)
    _move_drag(win, d, 0.5)
    _real_find(win, monkeypatch, (None, 0, np.array([4.5, 14.0 / 3.0, 6.5]), np.array([0.0, 0.0, 1.0])))
    msg = _move_drag(win, d, 1.0)
    assert win.project.building(b1).base_z == pytest.approx(1.0, abs=1e-9) and "level with" not in msg


def test_roof_side_pull_does_not_stick_to_its_own_end(win, monkeypatch):
    _b1, d = _roof_side(win)
    d["gaps"] = []  # no neighbour's gap stop: only the snap
    _real_find(win, monkeypatch, None)
    _drag(win, d, 0.1)
    assert d["t"] == pytest.approx(0.1, abs=1e-9)
    # the wall top under the side, drawn at x = 10.1, under the cursor on its way out to raw 0.2
    _real_find(win, monkeypatch, (None, 0, np.array([10.1, 8.0 / 3.0, 5.9]), np.array([1.0, 0.0, 0.0])))
    _drag(win, d, 0.2)
    assert d["t"] == pytest.approx(0.2, abs=1e-9)


def test_no_magnet_when_the_dragged_face_is_not_across_the_drag(win):
    _b1, _b2, _o, d = _east_push(win)
    assert win._level_session(d, (0.0, 0.0, 1.0))["faces"] == []  # a wall dragged straight up (as Up/V)


def test_dragged_face_midpoints_and_centre_are_not_targets(win):
    _b1, _b2, _o, d = _east_push(win)
    sc = win._level_session(d, d["dir"])["scene"]
    for p in [(10, 3, 0), (10, 6, 3), (10, 3, 6), (10, 0, 3)]:
        assert not any(np.allclose(q, p) for q in sc.midpoints)
    assert not any(np.allclose(q, (10, 3, 3)) for q in sc.centers)




def test_a_snap_error_never_breaks_the_drag(win, monkeypatch):
    _b1, _b2, _o, d = _east_push(win)
    monkeypatch.setattr(win, "_level_build", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    _drag(win, d, 0.46)
    assert d["t"] == pytest.approx(0.46, abs=1e-9)


def test_drag_start_is_quick_on_a_city(win):
    import time

    prj = win.project
    for i in range(2000):
        x, y = (i % 50) * 20.0, (i // 50) * 20.0
        prj.add_building(box(x, y, x + 8, y + 8), 6.0, base_z=0.0, checkpoint=False)
    b1 = prj.buildings[0]
    win._pp_scene_snap()  # what the hover has already worked out before the press
    hit = {"bid": b1.id, "mid": None, "pos": np.array([8.0, 4.0, 3.0]), "normal": np.array([1.0, 0.0, 0.0])}
    d = win._begin_face_drag(hit, b1)
    d["base"] = prj.building_pose([b1.id])
    t0 = time.perf_counter()
    win._level_session(d, d["dir"])
    assert time.perf_counter() - t0 < 0.3
    md = {"kind": "move", "ids": [b1.id], "mids": [], "pos": np.array([4.0, 4.0, 0.0]),
          "base": prj.item_pose([b1.id], [])}
    t0 = time.perf_counter()
    win._level_slide(md, 11.0, 0.0, None)
    win._level_slide(md, 11.5, 0.0, None)
    assert time.perf_counter() - t0 < 0.3


def test_a_move_works_the_scene_out_once(win, monkeypatch):
    _m, _a, d = _slide_setup(win, monkeypatch)
    calls = []
    real = win._level_items
    monkeypatch.setattr(win, "_level_items", lambda: calls.append(1) or real())
    _slide(win, d, (1.0, 0.0))  # the moved building changes the scene every frame
    _slide(win, d, (2.0, 0.0))
    _slide(win, d, (3.0, 0.0))
    assert len(calls) == 1


def test_an_edited_building_is_still_a_target(win):
    from postterra_sketchmapper.project import _solid_of, _with_solid

    _b1, b2, _o, d = _east_push(win)
    prj = win.project
    i = next(k for k, b in enumerate(prj.buildings) if b.id == b2)
    prj.buildings[i] = _with_solid(prj.buildings[i], _solid_of(prj.buildings[i]))  # as after a Push/Pull on it
    keys = {f.key[:2] for f in win._level_session(d, d["dir"])["faces"]}
    assert ("b", b2) in keys



def test_an_axis_lock_mid_move_reuses_the_scene_from_the_drag_start(win, monkeypatch):
    import postterra_sketchmapper.pinpoint3d as p3
    import postterra_sketchmapper.ui.pinpoint_tools as ppt

    b1 = win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0).id
    win.project.add_building(box(30, 0, 34, 4), 3.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("movebld")
    win.project.checkpoint()
    win._pp_scene_snap()  # the hover has worked the scene out before the press
    calls = []
    real = p3.extract_scene_snap_3d
    counted = lambda *a, **k: calls.append(1) or real(*a, **k)  # noqa: E731
    monkeypatch.setattr(p3, "extract_scene_snap_3d", counted)
    monkeypatch.setattr(ppt, "extract_scene_snap_3d", counted)
    pos = np.array([10.0, 3.0, 3.0])
    d = {"kind": "move", "ids": [b1], "mids": [], "pos": pos, "origin": pos[:2].copy(), "copy": None, "a0": 0.0,
         "axis": "z", "r0": 1.0, "lock": None, "base": win.project.item_pose([b1], [])}
    win._drag = d
    for dx in (0.5, 1.0):  # it moves first: the scene the hover worked out is out of date now
        win._drag_update(*_screen(pos + (dx, 0.0, 0.0))[:2])
    d["lock"] = "z"  # then an arrow key holds it to the blue axis
    win._drag_update(*_screen(pos + (1.0, 0.0, 0.5))[:2])
    assert d.get("_lvl") and calls == []


def test_a_cancelled_drag_takes_the_dotted_line_away(win, monkeypatch):
    from postterra_sketchmapper.ui.level_snap_tools import LINE_NAME

    _b1, _b2, _o, d = _east_push(win)
    _target(win, monkeypatch, (10.5, 0.0, 6.0))
    _drag(win, d, 0.46)
    assert LINE_NAME in win.plotter.actors
    win.set_mode("select")  # another tool mid-drag
    assert LINE_NAME not in win.plotter.actors


def test_letting_go_of_the_axis_lock_takes_the_dotted_line_away(win, monkeypatch):
    from postterra_sketchmapper.ui.level_snap_tools import LINE_NAME

    win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    mid = _cube_model(win.project, 2.0, -5.0, 0.0)
    win._after_model_change()
    d = _blue_move(win, mid, (2.5, -4.5, 1.0))
    _target(win, monkeypatch, (10.0, 0.0, 6.0), owner="Building #1")
    _move_drag(win, d, 3.3)
    assert LINE_NAME in win.plotter.actors
    d["lock"] = None  # the arrow let go
    _move_drag(win, d, 3.0)
    assert LINE_NAME not in win.plotter.actors



def test_roof_side_pull_leaves_out_the_sides_own_points_and_edge(win):
    _b1, d = _roof_side(win)
    sc = win._level_session(d, d["dir"])["scene"]
    side = [(10.0, 0.0, 6.0), (10.0, 6.0, 6.0), (10.0, 3.0, 6.0)]  # its ends and its middle
    pts = list(sc.endpoints) + list(sc.midpoints)
    assert not any(np.allclose(q, p) for q in pts for p in side)
    top = [(a, b) for a, b in zip(sc.edges_a, sc.edges_b) if np.allclose([a[0], b[0]], 10.0)]
    assert not any(np.allclose([a[2], b[2]], 6.0) for a, b in top)  # the side's edge (its wall's foot stays)


def test_the_hidden_behind_check_is_quick_with_a_hundred_buildings_moved(win):
    import time

    prj = win.project
    ids = [prj.add_building(box((i % 10) * 12.0, (i // 10) * 12.0, (i % 10) * 12.0 + 8, (i // 10) * 12.0 + 8),
                            6.0, base_z=0.0, checkpoint=False).id for i in range(100)]
    pos = np.array([4.0, 4.0, 0.0])
    d = {"kind": "move", "ids": ids, "mids": [], "pos": pos, "base": prj.item_pose(ids, []), "last": (0.0, 0.0, 1.0)}
    sess = win._level_session(d, (0.0, 0.0, 1.0))
    o, p = np.array([500.0, -300.0, 200.0]), np.array([-50.0, 300.0, 0.0])  # a sight line clear of most of them
    win._level_behind_moving(p, o, None, d, sess, (0.0, 0.0, 1.0), 0.5)
    t0 = time.perf_counter()
    for _ in range(5):
        win._level_behind_moving(p, o, None, d, sess, (0.0, 0.0, 1.0), 0.5)
    assert (time.perf_counter() - t0) / 5 < 0.02


def test_a_held_drag_let_go_by_another_change_takes_the_dotted_line_away(win, monkeypatch):
    from postterra_sketchmapper.ui.level_snap_tools import LINE_NAME

    _b1, _b2, _o, d = _east_push(win)
    _target(win, monkeypatch, (10.5, 0.0, 6.0))
    _drag(win, d, 0.46)
    assert LINE_NAME in win.plotter.actors
    d["was"], d["top"] = {"prj": None}, None  # the design changed under the held drag (a menu, a script)
    assert win._held_stale(d)
    assert LINE_NAME not in win.plotter.actors
