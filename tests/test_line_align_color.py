"""Tests for Report 10: SketchUp-style live alignment color feedback on drawn preview lines.

Verifies:
1. Pure ``classify_line_alignment`` across world/turned Red, Green, Blue axes, parallel/perpendicular
   reference edges (Magenta), explicit ``infer_kind`` overrides, and off-axis / crooked segments (Black).
2. Wall / face Line preview (``_face_preview``): diagonal -> Black, vertical -> Blue,
   South wall horizontal -> Red, East wall horizontal -> Green, angled wall horizontal -> Magenta,
   plus multi-segment ``preview_active`` highlight.
3. Ground Line / Polygon preview (``_poly_preview``): Red, Green, Magenta (perpendicular to angled edge),
   and Black (off-axis).
4. Tape Measure preview (``_tape_start``): Blue, Red, Green, and Black.
5. Clean teardown in ``_cancel_drawing()``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import Polygon, box

from postterra_sketchmapper import inference
from postterra_sketchmapper.line_align import (
    ALIGN_BADGE_COLORS,
    ALIGN_COLORS,
    OFF_AXIS_COLOR,
    LineAlignment,
    classify_line_alignment,
)
from postterra_sketchmapper.solid import Solid

SOUTH = (0.0, -1.0, 0.0)
EAST = (1.0, 0.0, 0.0)


def _actor_rgb(actor) -> tuple[float, float, float]:
    return tuple(float(c) for c in actor.GetProperty().GetColor())


def _hex_rgb(hex_color: str) -> tuple[float, float, float]:
    return tuple(float(c) for c in pv.Color(hex_color).float_rgb)


def _preview_label_text(win) -> str:
    kept = getattr(win, "_preview_kept", None)
    actor = kept[2] if kept and len(kept) >= 3 else win.plotter.actors.get("preview_label")
    assert actor is not None, "expected preview_label actor"
    data = actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    arr = data.GetPointData().GetAbstractArray("labels")
    assert arr is not None and arr.GetNumberOfValues() > 0
    return str(arr.GetValue(0))


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(round(x)), int(round(y)))

    def GetEventPosition(self):
        return self.xy


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


# ---------------------------------------------------------------------------
# 1. Pure classify_line_alignment tests
# ---------------------------------------------------------------------------
def test_classify_world_and_turned_axes():
    # Re-exports exist on inference module too
    assert inference.classify_line_alignment is classify_line_alignment
    assert inference.LineAlignment is LineAlignment
    assert inference.OFF_AXIS_COLOR == "#111827"

    # World Red (X), Green (Y), Blue (Z)
    ax = classify_line_alignment((0, 0), (5, 0))
    assert ax == LineAlignment(True, "axis_x", "#ef4444", "#b91c1c", "On Red Axis")

    ay = classify_line_alignment((0, 0, 0), (0, -4, 0))
    assert ay == LineAlignment(True, "axis_y", "#22c55e", "#15803d", "On Green Axis")

    az = classify_line_alignment((2, 3, 0), (2, 3, 6))
    assert az == LineAlignment(True, "axis_z", "#2563eb", "#1d4ed8", "On Blue Axis")

    # Turned axes at +30 deg
    rad = math.radians(30.0)
    tx = classify_line_alignment((0, 0), (4 * math.cos(rad), 4 * math.sin(rad)), axes_angle=30.0)
    assert tx.aligned and tx.kind == "axis_x" and tx.color == ALIGN_COLORS["axis_x"]

    ty = classify_line_alignment((0, 0), (-4 * math.sin(rad), 4 * math.cos(rad)), axes_angle=30.0)
    assert ty.aligned and ty.kind == "axis_y" and ty.color == ALIGN_COLORS["axis_y"]

    # World X is off-axis when axes are turned 30 deg
    off_turned = classify_line_alignment((0, 0), (4, 0), axes_angle=30.0)
    assert not off_turned.aligned and off_turned.kind == "off_axis" and off_turned.color == OFF_AXIS_COLOR


def test_classify_parallel_perpendicular_explicit_and_off_axis():
    rad25 = math.radians(25.0)
    u = (math.cos(rad25), math.sin(rad25), 0.0)
    v = (-math.sin(rad25), math.cos(rad25), 0.0)

    # Parallel to angled edge -> Magenta
    par = classify_line_alignment((0, 0, 0), (6 * u[0], 6 * u[1], 0.0), ref_dirs=[u])
    assert par == LineAlignment(True, "parallel", "#d946ef", "#a21caf", "Parallel to edge")

    # Perpendicular to angled edge -> Magenta
    perp = classify_line_alignment((0, 0, 0), (5 * v[0], 5 * v[1], 0.0), ref_dirs=[u])
    assert perp == LineAlignment(True, "perpendicular", "#d946ef", "#a21caf", "Perpendicular to edge")

    # Sloped roof edge parallel in 3D -> Magenta
    slope = (0.0, math.cos(math.radians(35.0)), math.sin(math.radians(35.0)))
    par_roof = classify_line_alignment((1, 1, 2), (1, 1 + 4 * slope[1], 2 + 4 * slope[2]), ref_dirs=[slope])
    assert par_roof.aligned and par_roof.kind == "parallel" and par_roof.color == "#d946ef"

    # Explicit infer_kind honored even if geometry is noisy
    exp_perp = classify_line_alignment((0, 0), (1, 1), infer_kind="perp")
    assert exp_perp.aligned and exp_perp.kind == "perpendicular" and exp_perp.color == "#d946ef"

    exp_red = classify_line_alignment((0, 0), (1, 1), infer_kind="axis_x")
    assert exp_red.aligned and exp_red.kind == "axis_x" and exp_red.color == "#ef4444"

    # Crooked / diagonal -> Black (#111827)
    crooked_2d = classify_line_alignment((0, 0), (3.0, 2.0))
    assert crooked_2d == LineAlignment(False, "off_axis", "#111827", "#374151", None)

    crooked_3d = classify_line_alignment((0, 0, 0), (3.0, 0.0, 2.5), ref_dirs=[(1, 0, 0), (0, 0, 1)])
    assert not crooked_3d.aligned and crooked_3d.color == "#111827" and crooked_3d.badge_color == "#374151"
    assert crooked_3d.label is None

    # Zero-length segment -> off-axis (safe fallback)
    zero = classify_line_alignment((1, 2, 3), (1, 2, 3))
    assert not zero.aligned and zero.color == OFF_AXIS_COLOR


# ---------------------------------------------------------------------------
# 2. Wall Face Line preview (_face_preview)
# ---------------------------------------------------------------------------
def test_wall_line_preview_colors_south_and_east_walls(win):
    b = win.project.add_building(box(0, 0, 12, 8), 6.0)
    win.render_model()
    s = Solid.from_prism(b.polygon, b.base_z, b.roof_z)

    # --- South wall (y = 0, normal = SOUTH): x along X (Red), z along Z (Blue) ---
    def at_south(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0])

    def face_south(x, y):
        f = s.face_at(at_south(x, y), SOUTH)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": at_south(x, y), "normal": s.normal(f)}

    win._in_plan = lambda x, y: False
    win._face_under = face_south
    win._on_face_plane = lambda x, y, fd: at_south(x, y)
    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at_south(x, y), "normal": np.array(SOUTH)}

    win.set_mode("line")
    assert win.click_at(300, 0)  # (3, 0, 0) on bottom edge of South wall
    assert win._face_draw is not None

    # Diagonal / crooked drag on wall -> BLACK (#111827)
    _move(win, 540, 260)  # (5.4, 0, 2.6): ~47 deg diagonal
    assert win._preview_alignment is not None
    assert win._preview_alignment.aligned is False
    assert win._preview_alignment.color == OFF_AXIS_COLOR
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#111827"), abs=1e-3)
    assert "Axis" not in _preview_label_text(win)

    # Vertical drag on wall -> BLUE (#2563eb)
    _move(win, 300, 300)  # (3.0, 0, 3.0): straight up Z
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "axis_z"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#2563eb"), abs=1e-3)
    assert "On Blue Axis" in _preview_label_text(win)

    # Horizontal drag on South wall (along X) -> RED (#ef4444)
    # Start a fresh line mid-height on left edge (0, 0, 3) and drag right to (5, 0, 3)
    win._cancel_drawing()
    assert win.click_at(0, 300)
    _move(win, 500, 300)
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "axis_x"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#ef4444"), abs=1e-3)
    assert "On Red Axis" in _preview_label_text(win)

    # Multi-segment bent line on wall: click inside (5, 0, 3), then drag crooked vs vertical
    assert win.click_at(500, 300)
    assert len(win._face_draw["path"]) == 2
    _move(win, 750, 500)  # diagonal second segment -> preview_active is BLACK, preview is cyan
    assert "preview_active" in win.plotter.actors
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#00e5ff"), abs=1e-3)
    assert _actor_rgb(win.plotter.actors["preview_active"]) == pytest.approx(_hex_rgb("#111827"), abs=1e-3)
    _move(win, 500, 500)  # vertical second segment -> preview_active turns BLUE
    assert _actor_rgb(win.plotter.actors["preview_active"]) == pytest.approx(_hex_rgb("#2563eb"), abs=1e-3)
    assert "On Blue Axis" in _preview_label_text(win)

    # --- East wall (x = 12, normal = EAST): horizontal drag is along Y -> GREEN (#22c55e) ---
    win._cancel_drawing()

    def at_east(x, y):
        return np.array([12.0, x / 100.0, y / 100.0])

    def face_east(x, y):
        f = s.face_at(at_east(x, y), EAST)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": at_east(x, y), "normal": s.normal(f)}

    win._face_under = face_east
    win._on_face_plane = lambda x, y, fd: at_east(x, y)
    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at_east(x, y), "normal": np.array(EAST)}

    assert win.click_at(0, 300)  # (12, 0, 3) on East wall edge
    _move(win, 450, 300)         # (12, 4.5, 3) horizontal along Y
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "axis_y"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#22c55e"), abs=1e-3)
    assert "On Green Axis" in _preview_label_text(win)


def test_wall_line_preview_magenta_on_angled_wall(win):
    rad30 = math.radians(30.0)
    u = np.array([math.cos(rad30), math.sin(rad30)])
    v = np.array([-math.sin(rad30), math.cos(rad30)])
    poly = Polygon([
        (0.0, 0.0),
        tuple(10.0 * u),
        tuple(10.0 * u + 6.0 * v),
        tuple(6.0 * v),
    ])
    b = win.project.add_building(poly, 5.0)
    win.render_model()
    s = Solid.from_prism(b.polygon, b.base_z, b.roof_z)
    wall_n = np.array([math.sin(rad30), -math.cos(rad30), 0.0])

    def at_angled(x, y):
        dist = x / 100.0
        return np.array([dist * u[0], dist * u[1], y / 100.0])

    def face_angled(x, y):
        f = s.face_at(at_angled(x, y), wall_n)
        return None if f is None else {"bid": b.id, "solid": s, "face": f, "pos": at_angled(x, y), "normal": s.normal(f)}

    win._in_plan = lambda x, y: False
    win._face_under = face_angled
    win._on_face_plane = lambda x, y, fd: at_angled(x, y)
    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at_angled(x, y), "normal": wall_n}

    win.set_mode("line")
    assert win.click_at(0, 250)  # left vertical edge at z = 2.5 m
    _move(win, 500, 250)         # horizontal along the 30-deg angled wall -> Parallel to edge (Magenta)
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "parallel"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#d946ef"), abs=1e-3)
    assert "Parallel to edge" in _preview_label_text(win)

    # Diagonal on the angled wall -> Black
    _move(win, 400, 420)
    assert win._preview_alignment.aligned is False
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#111827"), abs=1e-3)


# ---------------------------------------------------------------------------
# 3. Ground Polygon / Line preview (_poly_preview)
# ---------------------------------------------------------------------------
def test_ground_poly_preview_colors_axes_perp_and_off_axis(win):
    px = 40.0
    win._in_plan = lambda x, y: False
    win._ground_point = lambda x, y: np.array([x / px, y / px, 0.0], float)
    win._model_hit = lambda x, y: None
    win.ortho_on = False
    win.osnap_on = True
    win.inference_on = True
    win.set_mode("poly")

    # Click first corner at (0, 0)
    assert win._poly_click(0, 0)

    # Along Red Axis -> RED (#ef4444)
    _move(win, 240, 0)  # (6, 0)
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "axis_x"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#ef4444"), abs=1e-3)
    assert "On Red Axis" in _preview_label_text(win)

    # Along Green Axis -> GREEN (#22c55e)
    _move(win, 0, 240)  # (0, 6)
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "axis_y"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#22c55e"), abs=1e-3)
    assert "On Green Axis" in _preview_label_text(win)

    # Crooked / off-axis -> BLACK (#111827)
    _move(win, 200, 140)  # (5.0, 3.5) ~35 deg
    assert win._preview_alignment.aligned is False
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#111827"), abs=1e-3)

    # Click corner 2 at 25 deg angled edge, then drag perpendicular -> MAGENTA on preview_active!
    rad25 = math.radians(25.0)
    u = np.array([math.cos(rad25), math.sin(rad25)])
    v = np.array([-math.sin(rad25), math.cos(rad25)])
    c1 = 8.0 * u
    assert win._poly_click(c1[0] * px, c1[1] * px)

    c2_perp = c1 + 5.0 * v
    _move(win, c2_perp[0] * px, c2_perp[1] * px)
    assert win._preview_alignment.aligned is True
    assert win._preview_alignment.kind == "perpendicular"
    assert "preview_active" in win.plotter.actors
    assert _actor_rgb(win.plotter.actors["preview_active"]) == pytest.approx(_hex_rgb("#d946ef"), abs=1e-3)
    assert "Perpendicular" in _preview_label_text(win)

    # Drag crooked on segment 2 -> preview_active turns BLACK (#111827)
    c2_crooked = c1 + np.array([2.5, 4.0])  # ~58 deg (not 0, 90, 25, or 115 deg)
    _move(win, c2_crooked[0] * px, c2_crooked[1] * px)
    assert win._preview_alignment.aligned is False
    assert _actor_rgb(win.plotter.actors["preview_active"]) == pytest.approx(_hex_rgb("#111827"), abs=1e-3)


# ---------------------------------------------------------------------------
# 4. Tape Measure preview (_tape_start)
# ---------------------------------------------------------------------------
def test_tape_measure_preview_colors(win):
    target_pt = [np.array([0.0, 0.0, 0.0], float)]
    win._tape_point = lambda x, y: target_pt[0].copy()
    win._in_plan = lambda x, y: False
    win.set_mode("tape")

    assert win._tape_at(np.array([1.0, 2.0, 0.0], float))
    assert win._tape_start is not None

    # Vertical -> BLUE (#2563eb)
    target_pt[0] = np.array([1.0, 2.0, 5.0], float)
    win._update_preview(100, 100)
    assert win._preview_alignment.kind == "axis_z"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#2563eb"), abs=1e-3)
    assert "On Blue Axis" in _preview_label_text(win)

    # Along X -> RED (#ef4444)
    target_pt[0] = np.array([6.0, 2.0, 0.0], float)
    win._update_preview(120, 100)
    assert win._preview_alignment.kind == "axis_x"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#ef4444"), abs=1e-3)
    assert "On Red Axis" in _preview_label_text(win)

    # Along Y -> GREEN (#22c55e)
    target_pt[0] = np.array([1.0, 8.0, 0.0], float)
    win._update_preview(100, 140)
    assert win._preview_alignment.kind == "axis_y"
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#22c55e"), abs=1e-3)
    assert "On Green Axis" in _preview_label_text(win)

    # Diagonal 3D -> BLACK (#111827)
    target_pt[0] = np.array([4.0, 5.0, 2.0], float)
    win._update_preview(150, 150)
    assert win._preview_alignment.aligned is False
    assert _actor_rgb(win.plotter.actors["preview"]) == pytest.approx(_hex_rgb("#111827"), abs=1e-3)
    assert "Axis" not in _preview_label_text(win)


# ---------------------------------------------------------------------------
# 5. Cleanup in _cancel_drawing()
# ---------------------------------------------------------------------------
def test_cancel_drawing_clears_preview_active_and_alignment(win):
    px = 40.0
    win._in_plan = lambda x, y: False
    win._ground_point = lambda x, y: np.array([x / px, y / px, 0.0], float)
    win._model_hit = lambda x, y: None
    win.set_mode("poly")

    assert win._poly_click(0, 0)
    assert win._poly_click(200, 0)
    _move(win, 200, 200)
    assert "preview" in win.plotter.actors
    assert "preview_active" in win.plotter.actors
    assert win._preview_alignment is not None

    win._cancel_drawing()
    assert "preview" not in win.plotter.actors
    assert "preview_active" not in win.plotter.actors
    assert "preview_label" not in win.plotter.actors
    assert win._preview_alignment is None
