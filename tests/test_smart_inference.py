"""Tests for SketchUp-style Smart Inference Engine (inference.py + ui/inference_tools.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import inference as inf


# =========================================================================== Pure geometry engine
def _angled_edge(origin=(0.0, 0.0), length=10.0, deg=30.0):
    rad = math.radians(deg)
    x0, y0 = origin
    return (x0, y0, x0 + length * math.cos(rad), y0 + length * math.sin(rad))


def test_direct_snaps_endpoint_midpoint_center_intersection_on_edge():
    # Two crossing segments forming an X at (5, 5)
    segs = [
        ((0.0, 0.0), (10.0, 10.0)),
        ((0.0, 10.0), (10.0, 0.0)),
    ]
    centers = [(20.0, 20.0)]

    # Endpoint (Green)
    r_end = inf.resolve_inference((0.15, 0.1), segs, centers, tolerance=0.5)
    assert r_end is not None and r_end.kind == "end"
    assert r_end.color == inf.INFER_COLORS["end"]
    assert r_end.point == pytest.approx((0.0, 0.0))

    # Midpoint / Intersection at (5, 5) — midpoint beats intersection when both coincide
    r_mid = inf.resolve_inference((5.1, 4.9), segs, centers, tolerance=0.5)
    assert r_mid is not None and r_mid.kind == "mid"
    assert r_mid.color == inf.INFER_COLORS["mid"]
    assert r_mid.point == pytest.approx((5.0, 5.0))

    # Pure Intersection (non-midpoint)
    segs_cross = [
        ((0.0, 0.0), (10.0, 0.0)),
        ((2.0, -3.0), (2.0, 9.0)),
    ]
    r_int = inf.resolve_inference((2.1, 0.1), segs_cross, (), tolerance=0.5)
    assert r_int is not None and r_int.kind == "int"
    assert r_int.color == inf.INFER_COLORS["int"]
    assert r_int.point == pytest.approx((2.0, 0.0))

    # Center (Blue)
    r_cen = inf.resolve_inference((20.1, 19.9), segs, centers, tolerance=0.5)
    assert r_cen is not None and r_cen.kind == "cen"
    assert r_cen.color == inf.INFER_COLORS["cen"]
    assert r_cen.point == pytest.approx((20.0, 20.0))

    # On Edge (Red)
    r_edge = inf.resolve_inference((7.0, 0.15), segs_cross, (), tolerance=0.5)
    assert r_edge is not None and r_edge.kind == "on_edge"
    assert r_edge.color == inf.INFER_COLORS["on_edge"]
    assert r_edge.point == pytest.approx((7.0, 0.0))


def test_parallel_and_perpendicular_to_angled_edge_magenta():
    e30 = _angled_edge((0.0, 0.0), 12.0, 30.0)
    segs = [((e30[0], e30[1]), (e30[2], e30[3]))]
    base = (0.0, 10.0)

    # Move ~31° from base (within 3° of 30°): snaps Parallel to Edge (Magenta)
    rad31 = math.radians(31.2)
    raw_par = (base[0] + 8.0 * math.cos(rad31), base[1] + 8.0 * math.sin(rad31))
    r_par = inf.resolve_inference(raw_par, segs, (), tolerance=0.4, base=base)
    assert r_par is not None and r_par.kind == "parallel"
    assert r_par.color == inf.INFER_COLORS["parallel"]
    dx, dy = r_par.point[0] - base[0], r_par.point[1] - base[1]
    assert math.degrees(math.atan2(dy, dx)) == pytest.approx(30.0, abs=1e-4)
    assert r_par.ref_edge is not None

    # Move ~121° from base (within 3° of 120° = 30° + 90°): snaps Perpendicular to Edge (Magenta)
    rad121 = math.radians(121.0)
    raw_perp = (base[0] + 8.0 * math.cos(rad121), base[1] + 8.0 * math.sin(rad121))
    r_perp = inf.resolve_inference(raw_perp, segs, (), tolerance=0.4, base=base)
    assert r_perp is not None and r_perp.kind == "perpendicular"
    assert r_perp.color == inf.INFER_COLORS["perpendicular"]
    dx2, dy2 = r_perp.point[0] - base[0], r_perp.point[1] - base[1]
    assert math.degrees(math.atan2(dy2, dx2)) == pytest.approx(120.0, abs=1e-4)


def test_perpendicular_to_previous_polygon_segment():
    # Previous segment went at 25°; next segment near 115° snaps perpendicular
    rad25 = math.radians(25.0)
    prev_dir = (math.cos(rad25), math.sin(rad25))
    base = (5.0, 5.0)
    rad116 = math.radians(116.2)
    raw = (base[0] + 6.0 * math.cos(rad116), base[1] + 6.0 * math.sin(rad116))
    r = inf.resolve_inference(raw, None, (), tolerance=0.4, base=base, prev_dir=prev_dir)
    assert r is not None and r.kind == "perpendicular"
    dx, dy = r.point[0] - base[0], r.point[1] - base[1]
    assert math.degrees(math.atan2(dy, dx)) == pytest.approx(115.0, abs=1e-4)


def test_collinear_edge_extension_snap():
    e30 = _angled_edge((0.0, 0.0), 10.0, 30.0)
    segs = [((e30[0], e30[1]), (e30[2], e30[3]))]
    # Point 15 m along the 30° ray (5 m past the end of the segment), slightly off by 0.15 m
    rad30 = math.radians(30.0)
    raw = (15.0 * math.cos(rad30) - 0.15 * math.sin(rad30), 15.0 * math.sin(rad30) + 0.15 * math.cos(rad30))
    r = inf.resolve_inference(raw, segs, (), tolerance=0.4)
    assert r is not None and r.kind == "extension"
    assert r.color == inf.INFER_COLORS["extension"]
    assert r.point == pytest.approx((15.0 * math.cos(rad30), 15.0 * math.sin(rad30)), abs=1e-3)


def test_hover_to_teach_from_point_single_and_dual_intersection():
    mem = inf.InferenceMemory()
    mem.teach_point((0.0, 0.0))
    mem.teach_point((10.0, 6.0))

    # Single From-Point Y alignment with (10, 6) at x ≈ 10.15, y = 14
    r1 = inf.resolve_inference((10.15, 14.0), None, (), tolerance=0.5, memory=mem)
    assert r1 is not None and r1.kind == "from_y"
    assert r1.point == pytest.approx((10.0, 14.0))
    assert len(r1.guides) == 1

    # Dual From-Point intersection: aligned in X with (0, 0) and in Y with (10, 6) -> (10, 0)!
    r2 = inf.resolve_inference((10.12, 0.18), None, (), tolerance=0.5, memory=mem)
    assert r2 is not None and r2.kind == "from_both"
    assert r2.color == inf.INFER_COLORS["from_both"]
    assert r2.point == pytest.approx((10.0, 0.0))
    assert len(r2.guides) == 2


def test_directional_guide_crosses_from_point_guide():
    # Drawing east along Red Axis from (0, 0), and (10, 6) was taught -> snaps at (10, 0)!
    mem = inf.InferenceMemory()
    mem.teach_point((10.0, 6.0))
    r = inf.resolve_inference((10.15, 0.12), None, (), tolerance=0.5, base=(0.0, 0.0), memory=mem)
    assert r is not None and r.kind == "axis_x"
    assert r.point == pytest.approx((10.0, 0.0))
    assert len(r.guides) == 2
    assert "From Point" in r.label


def test_shift_inference_lock_projects_hovered_corner_onto_angled_ray():
    e30 = _angled_edge((0.0, 0.0), 10.0, 30.0)
    # Building corner at (8, 0)
    segs = [
        ((e30[0], e30[1]), (e30[2], e30[3])),
        ((8.0, 0.0), (8.0, 5.0)),
    ]
    base = (0.0, 2.0)
    rad30 = math.radians(30.0)
    # First obtain a Parallel-to-Edge inference and lock it (Shift!)
    r_par = inf.resolve_inference((base[0] + 5.0 * math.cos(rad30), base[1] + 5.0 * math.sin(rad30)), segs, (),
                                  tolerance=0.4, base=base)
    assert r_par is not None and r_par.kind == "parallel"
    lock = r_par.as_lock()
    assert lock is not None

    # Now move cursor far off the ray to hover over corner (8, 0): locked result MUST project (8, 0) onto the ray!
    r_locked = inf.resolve_inference((8.05, 0.05), segs, (), tolerance=0.5, base=base, lock=lock)
    assert r_locked is not None and r_locked.locked is True
    assert r_locked.label.startswith("Locked")
    assert r_locked.guides[0].dashed is False  # solid line when locked
    u = np.array([math.cos(rad30), math.sin(rad30)])
    expected = np.array(base) + u * float(np.dot(np.array([8.0, 0.0]) - np.array(base), u))
    assert r_locked.point == pytest.approx(tuple(expected), abs=1e-5)


def test_memory_dedup_and_eviction():
    mem = inf.InferenceMemory()
    for i in range(5):
        mem.teach_point((float(i), 0.0))
    assert len(mem.points) == inf.MAX_TAUGHT_POINTS
    assert mem.points == [(2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    # Re-teaching an existing point moves it to most-recent without growing
    mem.teach_point((2.0, 0.0))
    assert mem.points == [(3.0, 0.0), (4.0, 0.0), (2.0, 0.0)]


def test_turned_drawing_axes_inference():
    # Drawing axes turned 30°: moving along 30° snaps to Red Axis (axis_x), along 120° snaps to Green Axis (axis_y)
    base = (0.0, 0.0)
    r_x = inf.resolve_inference((10.0 * math.cos(math.radians(31.0)), 10.0 * math.sin(math.radians(31.0))),
                                None, (), tolerance=0.4, base=base, axes_angle=30.0)
    assert r_x is not None and r_x.kind == "axis_x"
    assert math.degrees(math.atan2(r_x.point[1], r_x.point[0])) == pytest.approx(30.0, abs=1e-4)

    r_y = inf.resolve_inference((10.0 * math.cos(math.radians(119.0)), 10.0 * math.sin(math.radians(119.0))),
                                None, (), tolerance=0.4, base=base, axes_angle=30.0)
    assert r_y is not None and r_y.kind == "axis_y"
    assert math.degrees(math.atan2(r_y.point[1], r_y.point[0])) == pytest.approx(120.0, abs=1e-4)


# =========================================================================== MainWindow UI integration
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _top_view(win, monkeypatch):
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([x / 100.0, y / 100.0, 50.0]),
                                                           np.array([0.0, 0.0, -1.0])))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([x / 100.0, y / 100.0, 0.0]))
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)


def test_no_method_clash_from_inference_tools():
    import importlib.util
    from pathlib import Path

    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui.inference_tools import InferenceTools

    spec = importlib.util.spec_from_file_location(
        "_test_window_parts", Path(__file__).with_name("test_window_parts.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    clashes = mod._clashes(gui.MainWindow)
    # InferenceTools itself must NEVER introduce any clash
    for method, owners in clashes.items():
        assert all("InferenceTools" not in o for o in owners), f"InferenceTools clashed on {method}: {owners}"
    assert issubclass(gui.MainWindow, InferenceTools)


def test_poly_drawing_uses_parallel_and_shift_lock_and_cleans_up(win, monkeypatch):
    from PySide6.QtCore import Qt

    # Add a 30°-angled building to infer parallel against
    rad30 = math.radians(30.0)
    u = np.array([math.cos(rad30), math.sin(rad30)])
    v = np.array([-math.sin(rad30), math.cos(rad30)])
    poly = Polygon([(0, 0), tuple(10 * u), tuple(10 * u + 4 * v), tuple(4 * v)])
    win.project.add_building(poly, 3.0, base_z=0.0)
    win._after_model_change()
    _top_view(win, monkeypatch)
    win.ortho_on = False
    win.set_mode("poly")

    # Start polygon at (0, 12)
    assert win._poly_click(0, 1200)
    # Move near 31° from (0, 12) -> snaps Parallel to Edge (Magenta)
    rad31 = math.radians(31.0)
    tx, ty = int(round((8.0 * math.cos(rad31)) * 100)), int(round((12.0 + 8.0 * math.sin(rad31)) * 100))
    win._cad_mouse_move(tx, ty)
    assert win._infer_result is not None and win._infer_result.kind == "parallel"
    assert "infer_marker" in win.plotter.actors
    assert "infer_guide_0" in win.plotter.actors

    # Hold Shift: locks the parallel inference!
    monkeypatch.setattr(win, "_mouse_xy", lambda: (tx, ty))
    assert win._hold_lock_on(Qt.Key_Shift)
    assert win._infer_lock is not None and win._infer_lock.kind == "parallel"

    # Click far away (0, 20) while locked -> projected onto the 30° parallel line from (0, 12)!
    assert win._poly_click(0, 2000)
    p1 = win._draw_pts[-1]
    d = np.asarray(p1, float) - np.array([0.0, 12.0])
    assert math.degrees(math.atan2(d[1], d[0])) == pytest.approx(30.0, abs=1e-3)

    # Release Shift & cancel drawing -> all inference actors & lock cleared cleanly
    assert win._hold_lock_off(Qt.Key_Shift)
    assert win._infer_lock is None
    win._cancel_drawing()
    assert "infer_marker" not in win.plotter.actors
    assert "infer_guide_0" not in win.plotter.actors


def test_rect_far_corner_supports_from_point_without_flattening(win, monkeypatch):
    _top_view(win, monkeypatch)
    win.ortho_on = False
    win.set_mode("rect")

    # Teach an existing corner at (10, 8)
    win._infer_teach_point((10.0, 8.0))
    # First corner of rectangle at (0, 0)
    assert win._rect_click(0, 0)
    # Far corner near (10.1, 0.2): MUST NOT flatten y=0.2 onto X axis, MUST align x=10.0 from taught point!
    out, _snap = win._cad_xy((10.1, 0.2), base=np.array([0.0, 0.0, 0.0]), screen=(1010, 20))
    assert out[0] == pytest.approx(10.0, abs=1e-4)
    assert out[1] == pytest.approx(0.2, abs=1e-4)


def test_hover_to_teach_dwell_teaches_corner(win):
    b = win.project.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    win._after_model_change()
    assert b.id is not None

    # Hover at corner (6, 4) at t=1.0 -> starts timer, not yet taught
    r1 = win._infer_resolve_ground((6.05, 4.02), now=1.0)
    assert r1 is not None and r1.kind == "end"
    assert len(win._infer_mem.points) == 0

    # Still hovering at t=1.30 (>= 0.22s dwell) -> corner taught!
    r2 = win._infer_resolve_ground((6.05, 4.02), now=1.30)
    assert r2 is not None and r2.kind == "end"
    assert len(win._infer_mem.points) == 1
    assert win._infer_mem.points[0] == pytest.approx((6.0, 4.0))


def test_move_drag_snaps_to_neighbor_corner_without_self_snapping(win, monkeypatch):
    # Neighbor building A at (0..4, 0..4), moving building B at (10..14, 0..4)
    a = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    b = win.project.add_building(box(10, 0, 14, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    _top_view(win, monkeypatch)
    monkeypatch.setattr(
        win,
        "_model_hit",
        lambda x, y: {
            "bid": b.id,
            "mid": None,
            "roof": False,
            "pos": np.array([10.0, 0.0, 0.0]),
            "normal": np.array([0.0, 0.0, 1.0]),
        },
    )
    monkeypatch.setattr(win, "_edge_under", lambda x, y, bid: None)
    win.ortho_on = False
    win.set_mode("movebld")

    assert win._begin_drag(1000, 0)
    # Drag near B's own original corner (10.25, 0.25): must NOT self-snap back to (10, 0)!
    win._drag_update(1025, 25)
    bx0, by0, _, _ = win.project.building(b.id).polygon.bounds
    assert (bx0, by0) == pytest.approx((10.25, 0.25), abs=1e-4)

    # Drag near neighbor A's corner (4.05, 4.05): MUST snap cleanly to (4.0, 4.0)!
    win._drag_update(405, 405)
    bx0, by0, _, _ = win.project.building(b.id).polygon.bounds
    assert (bx0, by0) == pytest.approx((4.0, 4.0), abs=1e-4)
    assert win._infer_result is not None and win._infer_result.kind == "end"

    win._end_drag()
    assert "infer_marker" not in win.plotter.actors
    assert a.id != b.id


def test_inference_edge_cases_osnap_off_degenerate_inputs_and_cleanup(win, monkeypatch):
    from PySide6.QtCore import Qt

    # 1. NaN/Inf inputs, numpy array centers, negative tolerance, and zero-length segments must not crash
    segs = [
        ((0.0, 0.0), (0.0, 0.0)),
        ((float("nan"), 0.0), (5.0, 0.0)),
        ((0.0, 0.0), (10.0, 0.0)),
    ]
    centers = np.array([[20.0, 20.0], [float("inf"), 0.0]])
    assert inf.resolve_inference((float("nan"), 1.0), segs, centers) is None
    assert inf.resolve_inference((5.0, 0.1), segs, centers, tolerance=-1.0) is None
    r_cen = inf.resolve_inference((20.05, 19.95), segs, centers, tolerance=0.5)
    assert r_cen is not None and r_cen.kind == "cen"

    # 2. Corner point aligned along an angled edge still carries a lockable parallel direction
    e30 = _angled_edge((0.0, 0.0), 10.0, 30.0)
    corner_segs = [
        ((e30[0], e30[1]), (e30[2], e30[3])),
        ((8.0 * math.cos(math.radians(30.0)), 2.0 + 8.0 * math.sin(math.radians(30.0))),
         (8.0 * math.cos(math.radians(30.0)), 6.0 + 8.0 * math.sin(math.radians(30.0)))),
    ]
    base = (0.0, 2.0)
    pt_on_par = (8.0 * math.cos(math.radians(30.0)), 2.0 + 8.0 * math.sin(math.radians(30.0)))
    r_corner_par = inf.resolve_inference(pt_on_par, corner_segs, (), tolerance=0.5, base=base)
    assert r_corner_par is not None and r_corner_par.kind == "end"
    assert r_corner_par.guides and r_corner_par.guides[0].kind == "parallel"
    assert win._infer_lock_from_result(r_corner_par) is not None

    # 3. With OSNAP off, Move drag still provides directional axis guides without endpoint/parallel/from-point snaps
    a = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    b = win.project.add_building(box(10, 0, 14, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    _top_view(win, monkeypatch)
    monkeypatch.setattr(
        win,
        "_model_hit",
        lambda x, y: {
            "bid": b.id,
            "mid": None,
            "roof": False,
            "pos": np.array([10.0, 0.0, 0.0]),
            "normal": np.array([0.0, 0.0, 1.0]),
        },
    )
    monkeypatch.setattr(win, "_edge_under", lambda x, y, bid: None)
    win.osnap_on = False
    win.ortho_on = False
    win.set_mode("movebld")
    assert win._begin_drag(1000, 0)
    # Near neighbor corner (4.05, 4.05), OSNAP is off so no endpoint snap occurs, yet axis guide still works
    win._drag_update(1500, 12)
    assert win._infer_result is not None and win._infer_result.kind == "axis_x"
    win._end_drag()

    # 4. Locked inference projecting back onto origin still renders its guide line and cleans up on _clear_scene
    win.osnap_on = True
    win.set_mode("poly")
    assert win._poly_click(0, 0)
    e45 = _angled_edge((0.0, 20.0), 10.0, 45.0)
    win.project.add_building(box(0, 20, 4, 24), 3.0, base_z=0.0)
    win._snap_cache = None
    win._infer_lock = inf.InferenceLock(
        origin=(0.0, 0.0),
        direction=(math.cos(math.radians(45.0)), math.sin(math.radians(45.0))),
        kind="parallel",
        label="Parallel to edge",
        color=inf.INFER_COLORS["parallel"],
        ref_edge=e45,
    )
    win._cad_mouse_move(0, 0)
    assert "infer_guide_0" in win.plotter.actors
    assert "infer_marker" in win.plotter.actors
    win._clear_scene()
    assert win._infer_lock is None
    assert win._infer_result is None
    assert "infer_marker" not in win.plotter.actors
    assert len(win._infer_mem.points) == 0
    assert a.id != b.id
    win._hold_lock_off(Qt.Key_Shift)


def test_qa_regressions_render_count_ortho_osnap_vcb_and_load_reset(win, monkeypatch):
    from PySide6.QtCore import Qt

    # 1. _infer_render must NOT invoke synchronous plotter.render() directly (0 renders per call)
    rad30 = math.radians(30.0)
    u = np.array([math.cos(rad30), math.sin(rad30)])
    v = np.array([-math.sin(rad30), math.cos(rad30)])
    poly30 = Polygon([(0, 0), tuple(10 * u), tuple(10 * u + 4 * v), tuple(4 * v)])
    win.project.add_building(poly30, 3.0, base_z=0.0)
    win._after_model_change()
    _top_view(win, monkeypatch)

    render_calls = 0
    orig_render = win.plotter.render

    def _counting_render(*a, **k):
        nonlocal render_calls
        render_calls += 1
        return orig_render(*a, **k)

    monkeypatch.setattr(win.plotter, "render", _counting_render)
    win._infer_teach_point((4.0, 7.0))
    res = win._infer_resolve_ground((8.0 * math.cos(math.radians(31.0)), 10.0 + 8.0 * math.sin(math.radians(31.0))),
                                    base=(0.0, 10.0))
    assert res is not None and res.kind == "parallel"
    render_calls = 0
    assert win._infer_render(res, 0.0) is True
    assert render_calls == 0

    # 2. ortho_on=True must not be bypassed by From-Point in Draw or by Parallel/Perp in Move
    win.ortho_on = True
    win.osnap_on = True
    win.set_mode("poly")
    win._infer_teach_point((4.0, 7.0))
    out_draw, _ = win._cad_xy((4.02, 12.0), base=np.array([0.0, 0.0, 0.0]))
    assert out_draw[0] == pytest.approx(0.0, abs=1e-4)
    assert out_draw[1] == pytest.approx(12.0, abs=1e-4)

    b_move = win.project.add_building(box(12, 12, 16, 16), 3.0, base_z=0.0)
    win._after_model_change(select=[b_move.id])
    monkeypatch.setattr(
        win,
        "_model_hit",
        lambda x, y: {
            "bid": b_move.id,
            "mid": None,
            "roof": False,
            "pos": np.array([12.0, 12.0, 0.0]),
            "normal": np.array([0.0, 0.0, 1.0]),
        },
    )
    monkeypatch.setattr(win, "_edge_under", lambda x, y, bid: None)
    win.set_mode("movebld")
    assert win._begin_drag(1200, 1200)
    # Drag along 30° from (12, 12) -> must stay strictly orthogonal (dy == 0), not parallel to poly30!
    tx = int(round((12.0 + 6.0 * math.cos(rad30)) * 100))
    ty = int(round((12.0 + 6.0 * math.sin(rad30)) * 100))
    win._drag_update(tx, ty)
    bx0, by0, _, _ = win.project.building(b_move.id).polygon.bounds
    assert by0 == pytest.approx(12.0, abs=1e-4)
    assert bx0 > 15.0
    win._end_drag()

    # 3. osnap_on=False disables parallel, extension, and from-point geometry snaps (keeps Red/Green axes)
    win.ortho_on = False
    win.osnap_on = False
    win.set_mode("poly")
    win._infer_teach_point((4.0, 7.0))
    r_no_par = win._infer_resolve_ground(
        (8.0 * math.cos(math.radians(31.0)), 10.0 + 8.0 * math.sin(math.radians(31.0))),
        base=(0.0, 10.0),
    )
    assert r_no_par is None
    r_no_from = win._infer_resolve_ground((4.02, 12.0), base=None)
    assert r_no_from is None
    r_axis_still_works = win._infer_resolve_ground((10.0, 10.1), base=(0.0, 10.0))
    assert r_axis_still_works is not None and r_axis_still_works.kind == "axis_x"

    # 4. VCB bare-length typing honours active Shift Inference Lock (30° parallel)
    win.osnap_on = True
    win.ortho_on = False
    win.set_mode("poly")
    assert win._poly_click(0, 1000)
    p31x = int(round((8.0 * math.cos(math.radians(31.0))) * 100))
    p31y = int(round((10.0 + 8.0 * math.sin(math.radians(31.0))) * 100))
    win._cad_mouse_move(p31x, p31y)
    monkeypatch.setattr(win, "_mouse_xy", lambda: (p31x, p31y))
    assert win._hold_lock_on(Qt.Key_Shift)
    assert win._infer_lock is not None and win._infer_lock.kind == "parallel"
    # Move cursor off-angle to (0, 20), then type "10" -> must place 10 m along 30°!
    win._cad_mouse_move(0, 2000)
    win._cmd_submit("10")
    p_typed = win._draw_pts[-1]
    d_typed = np.asarray(p_typed, float) - np.array([0.0, 10.0])
    assert float(np.linalg.norm(d_typed)) == pytest.approx(10.0, abs=1e-4)
    assert math.degrees(math.atan2(d_typed[1], d_typed[0])) == pytest.approx(30.0, abs=1e-3)
    win._hold_lock_off(Qt.Key_Shift)

    # 5. _project_opened resets taught memory and inference state cleanly
    win._infer_teach_point((9.0, 9.0))
    assert len(win._infer_mem.points) >= 1
    from postterra_sketchmapper.project import Project

    win._project_opened(Project())
    assert len(win._infer_mem.points) == 0
    assert win._infer_lock is None
    assert win._infer_result is None


def test_a_move_along_an_axis_still_snaps_its_distance():
    """Snap 1 m: pulled 10.06 m along red it goes 10 m; onto a corner it goes exactly there (it was 10.06 m)."""
    from types import SimpleNamespace

    from postterra_sketchmapper.ui.inference_tools import InferenceTools

    def move(kind, to, step):
        res = SimpleNamespace(kind=kind, point=np.array(to, float))
        host = SimpleNamespace(inference_on=True, _infer_neighbor_geometry=lambda *a: None, _infer_render=lambda *a: None,
                               _infer_resolve_ground=lambda *a, **k: res, _snap_step=lambda: step)
        return InferenceTools._infer_move_snap(host, {"pos": (2.0, 1.0, 0.0)}, to, 0.0)[:2]

    assert np.allclose(move("axis_x", (12.06, 1.0), 1.0), (10, 0))
    assert np.allclose(move("axis_y", (2.0, -3.4), 1.0), (0, -4))
    assert np.allclose(move("parallel", (2 + 3 * 1.02, 1 + 4 * 1.02), 1.0), (3, 4))
    assert np.allclose(move("end", (12.06, 1.0), 1.0), (10.06, 0))
    assert np.allclose(move("axis_x", (12.06, 1.0), 0.0), (10.06, 0))  # Snap off


def test_no_key_is_on_two_commands(win):
    """F3 (OSNAP) and Alt+3 (Stickers) were also on the 3D Move bar, and a key on two commands works for neither."""
    from PySide6 import QtGui

    owners = {}
    for a in win.findChildren(QtGui.QAction):
        if a is not win.present_esc_act:  # only on while presenting, when Esc's other command is off
            for k in a.shortcuts():
                owners.setdefault(k.toString(), []).append(a.text())
    assert {k: v for k, v in owners.items() if len(v) > 1} == {}


def test_a_click_that_shows_a_pinpoint_keeps_the_last_push(win):
    """A double click with Push/Pull repeats the last distance: the pinpoint under the mouse used to wipe it."""
    win._note_pushpull({"kind": "wall", "t": 2.0})
    win._pp_clear()
    assert win._pushpull_last == 2.0


def test_a_point_on_an_edge_line_still_snaps(win):
    """Snap 0.5 m: a click on the line of a wall, 14.05 m past its corner, lands at 14 m (it stayed at 14.05)."""
    from shapely.geometry import box

    win.project.add_building(box(0, 0, 6, 4), 3.0)
    win._after_model_change(select=[])
    win.snap.setCurrentIndex(win.snap.findData(0.5))
    res = win._infer_resolve_ground((20.05, 0.001))
    assert res is not None and res.kind == "extension" and np.allclose(res.point, (20.0, 0.0), atol=1e-6)
