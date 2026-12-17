"""Regression tests for Feedback 11: SketchUp-style horizontal & vertical wall ruler guides
(Tape Measure + Guides) and wall-face Rectangle (R) / Line (L) snapping to wall guides & intersections.

Uses the real MainWindow mapped to a 12 x 7.2 x 6 m building's south wall (y = 0, normal = (0, -1, 0)):
(x, y) px -> (x / 100, 0, y / 100) m.
"""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import Solid
from postterra_sketchmapper.ui.sketchtools import classify_face_line_snap, face_guides_2d

SOUTH = np.array([0.0, -1.0, 0.0], float)


@pytest.fixture
def wall_win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    b = w.project.add_building(box(0, 0, 12, 7.2), 6.0)  # south wall: x in [0, 12], y = 0, z in [0, 6]
    w.render_model()

    def at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0], float)

    def current_solid():
        return w.project.view_solid(b.id)

    def face_under(x, y):
        s = current_solid()
        p = at(x, y)
        f = s.face_at(p, SOUTH, tol=0.1)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": p, "normal": s.normal(f)}

    w._face_under = face_under
    w._on_face_plane = lambda x, y, fd: at(x, y)
    w._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at(x, y), "normal": SOUTH.copy()}
    w._tape_point = lambda x, y: at(x, y)
    w._pick_tolerance = lambda screen, pixels=10: 0.35
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))  # disable grid step unless a test sets it
    yield w, b.id
    w._may_close = lambda: True
    w.close()


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


# ------------------------------------------------------------------ 1. Pure-geometry face_guides_2d & Line snap
def test_face_guides_2d_projects_2d_and_3d_guides_and_intersections():
    origin = np.array([0.0, 0.0, 0.0])
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 0.0, 1.0])
    normal = SOUTH
    wall_poly = Polygon([(0.0, 0.0), (12.0, 0.0), (12.0, 6.0), (0.0, 6.0)])

    guides = [
        # Legacy 2D horizontal guide at z = 1.0 on south wall y = 0
        {"p": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 1.0},
        # 3D vertical guide at x = 2.0 on south wall y = 0
        {"p": np.array([2.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 1.0,
         "p3": np.array([2.0, 0.0, 1.0]), "u3": np.array([0.0, 0.0, 1.0])},
        # Off-plane guide on back wall y = 7.2 (must be ignored!)
        {"p": np.array([0.0, 7.2]), "u": np.array([1.0, 0.0]), "z": 1.0},
        # Perpendicular guide piercing the south wall (u3 along Y, must be ignored!)
        {"p": np.array([4.0, 0.0]), "u": np.array([0.0, 1.0]), "z": 1.0,
         "p3": np.array([4.0, 0.0, 1.0]), "u3": np.array([0.0, 1.0, 0.0])},
    ]
    gpts = [
        np.array([5.5, 0.0, 2.5]),   # on south wall
        np.array([5.5, 5.0, 2.5]),   # off south wall
    ]

    fg = face_guides_2d(guides, gpts, origin, u, v, normal, poly=wall_poly)
    assert len(fg["lines"]) == 2
    assert len(fg["points"]) == 1
    assert np.allclose(fg["points"][0], (5.5, 2.5))

    ixs = fg["intersections"]
    # Guide x Guide intersection at (2.0, 1.0)
    assert any(np.allclose(pt, (2.0, 1.0), atol=1e-6) for pt in ixs)
    # Guide x Face boundary intersections: (0, 1), (12, 1), (2, 0), (2, 6)
    for expected in ((0.0, 1.0), (12.0, 1.0), (2.0, 0.0), (2.0, 6.0)):
        assert any(np.allclose(pt, expected, atol=1e-6) for pt in ixs), f"missing boundary crossing {expected}"


def test_classify_face_line_snap_snaps_to_guide_intersection_point_and_line():
    wall_poly = Polygon([(0.0, 0.0), (12.0, 0.0), (12.0, 6.0), (0.0, 6.0)])
    guides_2d = [
        (np.array([0.0, 1.0]), np.array([1.0, 0.0])),  # horizontal sill z = 1.0
        (np.array([2.0, 0.0]), np.array([0.0, 1.0])),  # vertical jamb x = 2.0
    ]
    guide_pts_2d = [np.array([6.5, 3.2])]

    # 1. Near guide x guide intersection (2.0, 1.0)
    pt, kind, label = classify_face_line_snap(
        wall_poly, None, (2.12, 0.91), tol=0.35, guides_2d=guides_2d, guide_pts_2d=guide_pts_2d,
    )
    assert label == "Intersection"
    assert kind == "inside"
    assert np.allclose(pt, (2.0, 1.0), atol=1e-6)

    # 2. Near guide x wall bottom edge intersection (2.0, 0.0) -> kind must be "edge" so door/split works!
    pt, kind, label = classify_face_line_snap(
        wall_poly, None, (2.08, 0.06), tol=0.35, guides_2d=guides_2d, guide_pts_2d=guide_pts_2d,
    )
    assert label == "Intersection"
    assert kind == "edge"
    assert np.allclose(pt, (2.0, 0.0), atol=1e-6)

    # 3. Near guide point (6.5, 3.2)
    pt, kind, label = classify_face_line_snap(
        wall_poly, None, (6.60, 3.10), tol=0.35, guides_2d=guides_2d, guide_pts_2d=guide_pts_2d,
    )
    assert label == "Guide Point"
    assert kind == "inside"
    assert np.allclose(pt, (6.5, 3.2), atol=1e-6)

    # 4. Near horizontal guide line away from intersection
    pt, kind, label = classify_face_line_snap(
        wall_poly, None, (8.0, 1.15), tol=0.35, guides_2d=guides_2d, guide_pts_2d=guide_pts_2d,
    )
    assert label == "On Guide"
    assert kind == "inside"
    assert np.allclose(pt, (8.0, 1.0), atol=1e-6)


# ------------------------------------------------------------------ 2. Horizontal & vertical wall ruler guides
def test_horizontal_wall_guide_from_bottom_edge_and_typed_height(wall_win):
    win, _bid = wall_win
    # Default _guide_mode must remain False (selftest_more compatibility)
    assert win._guide_mode is False
    win.set_mode("tape")
    assert "Wall & Ground Ruler Guides" in win.statusBar().currentMessage() or "Wall & Ground Ruler Guides" in win.tool_actions["tape"].toolTip()

    win.toggle_guide_mode()
    assert win._guide_mode is True

    # Click bottom horizontal edge of south wall at x = 4.0 m, z = 0.0 m
    assert win.click_at(400, 0)
    assert win._guide is not None and win._guide["kind"] == "line"
    # Drag vertically up along the wall and type exact 1.0
    _move(win, 400, 167)
    assert win._guide_typed("1.0") is True
    assert len(win.guides) == 1
    g = win.guides[0]
    assert g["z"] == pytest.approx(1.0, abs=1e-6)
    assert abs(g["u"][1]) < 1e-6  # runs along X on the south wall


def test_vertical_wall_guide_from_left_vertical_edge_and_typed_offset(wall_win):
    win, _bid = wall_win
    win.set_mode("tape")
    win.toggle_guide_mode()

    # Click left vertical edge of south wall at x = 0.0 m, z = 2.5 m (well away from corners z=0 and z=6)
    assert win.click_at(0, 250)
    assert win._guide is not None and win._guide["kind"] == "line3d"
    assert abs(abs(float(win._guide["u3"][2])) - 1.0) < 1e-6

    # Drag horizontally across south wall to x = 2.4 m, then type exact 1.88
    _move(win, 240, 250)
    assert win._guide_typed("1.88") is True
    assert len(win.guides) == 1
    g = win.guides[0]
    assert g.get("p3") is not None and g.get("u3") is not None
    assert abs(abs(float(g["u3"][2])) - 1.0) < 1e-6
    assert g["p3"][0] == pytest.approx(1.88, abs=1e-5)
    assert g["p3"][1] == pytest.approx(0.0, abs=1e-5)

    # Vertical 3D guide must NOT inject a bogus horizontal line into ground 2D _on_guide
    xy_test = np.array([9.0, 0.05])
    assert np.allclose(win._on_guide(xy_test, 0.3), xy_test)


def test_corner_click_still_creates_guide_point(wall_win):
    win, _bid = wall_win
    win.set_mode("tape")
    win.toggle_guide_mode()

    # Click very close to bottom-left 3D corner (0, 0, 0) -> must start a Guide Point, not a line3d
    assert win.click_at(5, 5)
    assert win._guide is not None and win._guide["kind"] == "point"


def test_parallel_guides_pulled_from_existing_horizontal_and_vertical_wall_guides(wall_win):
    win, _bid = wall_win
    win.set_mode("tape")
    win.toggle_guide_mode()

    # Create first horizontal wall guide at z = 1.0 m
    assert win.click_at(500, 0)
    _move(win, 500, 120)
    assert win._guide_typed("1.0")

    # Click existing horizontal wall guide at (5.0, 0, 1.0) and pull parallel guide 1.2 m up -> z = 2.2 m
    assert win.click_at(500, 100)
    assert win._guide is not None and win._guide["kind"] == "line"
    assert win._guide["z"] == pytest.approx(1.0, abs=1e-5)
    _move(win, 500, 250)
    assert win._guide_typed("1.2")
    assert len(win.guides) == 2
    assert win.guides[1]["z"] == pytest.approx(2.2, abs=1e-5)

    # Create first vertical wall guide at x = 2.0 m
    assert win.click_at(0, 300)
    _move(win, 210, 300)
    assert win._guide_typed("2.0")
    assert len(win.guides) == 3
    assert win.guides[2]["p3"][0] == pytest.approx(2.0, abs=1e-5)

    # Click existing vertical wall guide at (2.0, 0, 3.0) and pull parallel guide 1.5 m right -> x = 3.5 m
    assert win.click_at(200, 300)
    assert win._guide is not None and win._guide["kind"] == "line3d"
    assert win._guide["anchor3"][0] == pytest.approx(2.0, abs=1e-5)
    _move(win, 380, 300)
    assert win._guide_typed("1.5")
    assert len(win.guides) == 4
    assert win.guides[3]["p3"][0] == pytest.approx(3.5, abs=1e-5)
    assert abs(abs(float(win.guides[3]["u3"][2])) - 1.0) < 1e-6


# ------------------------------------------------------------------ 3. Exact window with Rectangle (R) & Line (L)
def test_rectangle_on_wall_snaps_to_guide_intersections_exact_window(wall_win):
    win, bid = wall_win
    # 2 horizontal wall guides (z = 1.0, z = 2.2) + 2 vertical wall guides (x = 2.0, x = 3.5)
    win.project.add_guide((0.0, 0.0), (1.0, 0.0), 1.0)
    win.project.add_guide((0.0, 0.0), (1.0, 0.0), 2.2)
    win.project.add_guide_3d((2.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    win.project.add_guide_3d((3.5, 0.0, 0.0), (0.0, 0.0, 1.0))
    win.render_guides()

    # Enable a coarse 0.5 m grid snap too — guide intersections must STILL win with exact precision!
    win.snap.setCurrentIndex(max(0, win.snap.findData(0.5)))

    win.set_mode("rect")
    # Click slightly off intersection (2.0, 1.0) at (2.14, 0.89)
    assert win.click_at(214, 89)
    assert win._face_draw is not None
    assert win._face_draw["start_snap"] == "Intersection"
    assert np.allclose(win._face_draw["start"], (2.0, 0.0, 1.0), atol=1e-5)

    # Preview slightly off opposite intersection (3.5, 2.2) at (3.39, 2.31)
    _move(win, 339, 231)
    assert win._face_draw["snap_label"] == "Intersection"
    assert np.allclose(win._face_draw["snap_pt"], (3.5, 0.0, 2.2), atol=1e-5)

    # Finish rectangle by clicking slightly off (3.5, 2.2)
    assert win.click_at(339, 231)
    assert win._face_draw is None

    s = win.project.view_solid(bid)
    win_face = s.face_at((2.75, 0.0, 1.6), SOUTH)
    assert win_face is not None
    assert s.area(win_face) == pytest.approx(1.50 * 1.20, abs=1e-5)
    poly, _o, _u, _v = s.polygon2d(win_face)
    x0, y0, x1, y1 = poly.bounds
    assert (x1 - x0) == pytest.approx(1.50, abs=1e-5)
    assert (y1 - y0) == pytest.approx(1.20, abs=1e-5)


def test_line_on_wall_snaps_to_wall_guides_and_splits_exact_door(wall_win):
    win, bid = wall_win
    # Door guides: vertical jambs at x = 6.0 and x = 7.2, horizontal lintel at z = 2.1
    win.project.add_guide((0.0, 0.0), (1.0, 0.0), 2.1)
    win.project.add_guide_3d((6.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    win.project.add_guide_3d((7.2, 0.0, 0.0), (0.0, 0.0, 1.0))
    win.project.add_guide_point((9.5, 0.0, 3.0))
    win.render_guides()

    win.set_mode("line")
    # Check _line_point snaps directly to Intersection, Guide Point, and On Guide
    fd = win._face_under(610, 10)
    pt_ix, kind_ix = win._line_point(fd, np.array([6.10, 0.0, 0.08]), None)
    assert fd["snap_label"] == "Intersection" and kind_ix == "edge"
    assert np.allclose(pt_ix, (6.0, 0.0, 0.0), atol=1e-5)

    pt_gp, kind_gp = win._line_point(fd, np.array([9.60, 0.0, 2.92]), None)
    assert fd["snap_label"] == "Guide Point" and kind_gp == "inside"
    assert np.allclose(pt_gp, (9.5, 0.0, 3.0), atol=1e-5)

    pt_og, kind_og = win._line_point(fd, np.array([4.0, 0.0, 2.19]), None)
    assert fd["snap_label"] == "On Guide" and kind_og == "inside"
    assert np.allclose(pt_og, (4.0, 0.0, 2.1), atol=1e-5)

    # Draw a 3-segment door outline clicking slightly off each guide intersection:
    # (6.0, 0.0) -> (6.0, 2.1) -> (7.2, 2.1) -> (7.2, 0.0)
    assert win.click_at(610, 6)    # bottom-left jamb x floor edge
    assert win.click_at(590, 218)  # top-left jamb x lintel
    assert win.click_at(730, 202)  # top-right jamb x lintel
    assert win.click_at(712, 8)    # bottom-right jamb x floor edge -> splits wall!

    s = win.project.view_solid(bid)
    door_face = s.face_at((6.6, 0.0, 1.0), SOUTH)
    assert door_face is not None
    assert s.area(door_face) == pytest.approx(1.2 * 2.1, abs=1e-5)


# ------------------------------------------------------------------ 4. Persistence, Undo/Redo, Delete Guides
def test_wall_3d_guides_undo_redo_ptsm_roundtrip_and_delete(wall_win, tmp_path):
    win, _bid = wall_win
    prj = win.project

    prj.add_guide((0.0, 0.0), (1.0, 0.0), 1.0)
    prj.add_guide_3d((2.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    win.render_guides()
    assert len(prj.guides) == 2

    # Undo removes the vertical 3D guide; Redo restores it faithfully
    assert prj.undo() is True
    assert len(prj.guides) == 1
    assert prj.redo() is True
    assert len(prj.guides) == 2
    assert np.allclose(prj.guides[1]["p3"], (2.0, 0.0, 1.0))
    assert np.allclose(prj.guides[1]["u3"], (0.0, 0.0, 1.0))

    # .ptsm file save & load preserves both 2D horizontal and 3D vertical wall guides
    ptsm = tmp_path / "wall_guides.ptsm"
    prj.save(ptsm)
    loaded = Project.open(ptsm)
    assert len(loaded.guides) == 2
    assert loaded.guides[0]["z"] == pytest.approx(1.0)
    assert loaded.guides[1].get("p3") is not None and loaded.guides[1].get("u3") is not None
    assert np.allclose(loaded.guides[1]["p3"], (2.0, 0.0, 1.0))
    assert np.allclose(loaded.guides[1]["u3"], (0.0, 0.0, 1.0))

    # Delete Guides clears everything cleanly
    assert win.delete_guides() == 2
    assert not prj.guides and not prj.guide_points
    assert win.plotter.actors.get("guides") is None
