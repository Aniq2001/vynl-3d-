"""Tests for 3D model no-overlap rule with clean stacking-on-top support."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import editable, face_make, line_erase, lines3d, overlap, solid as sd
from postterra_sketchmapper.gui import MainWindow
from postterra_sketchmapper.project import MeshPart, ModelObject, Project


def _hex_poly(cx: float, cy: float, radius: float) -> Polygon:
    pts = [
        (cx + radius * math.cos(math.radians(60 * k)), cy + radius * math.sin(math.radians(60 * k)))
        for k in range(6)
    ]
    return Polygon(pts)


def _add_locked_map_layer(prj: Project, name: str = "KU1099_EBEELS2026") -> ModelObject:
    """Create a large locked GeoTIFF/map ground quad like the real locked terrain/map layer."""
    V = np.array([
        [-50.0, -50.0, 0.0],
        [50.0, -50.0, 0.0],
        [50.0, 50.0, 0.0],
        [-50.0, 50.0, 0.0],
    ], dtype=float)
    F = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    m = prj._add_geo_model(name, [MeshPart(V, F, (180, 180, 180), name="map")], "geotiff:KU1099_EBEELS2026.tif")
    m.locked = True
    return m


def _add_box_model(prj: Project, x0: float, y0: float, x1: float, y1: float, z0: float, z1: float,
                   name: str = "BoxModel", source: str = "custom:box") -> ModelObject:
    V = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    F = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return prj._add_geo_model(name, [MeshPart(V, F, (160, 180, 200), name="body")], source)


def _create_b(win: MainWindow, poly: Polygon, height: float):
    win.new_h.setValue(float(height))
    win._create_building(poly)


# =========================================================================== 1. Pure-Python / zero-Qt check
def test_overlap_module_has_zero_qt_imports():
    path = Path(overlap.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide", "PyQt", "qtpy"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide", "PyQt", "qtpy"))


# =========================================================================== 2. Exact geometry predicates
def test_side_by_side_touching_flush_is_allowed():
    a = overlap.collider_from_polygon(box(0, 0, 4, 4), 0.0, 3.0, name="A")
    b = overlap.collider_from_polygon(box(4, 0, 8, 4), 0.0, 3.0, name="B")
    assert overlap.xy_overlap_area(a.footprint, b.footprint) <= overlap.XY_EPS
    assert overlap.shapes_overlap(a, b) is False


def test_stacked_flush_vertically_is_allowed():
    lower = overlap.collider_from_polygon(box(0, 0, 6, 6), 0.0, 3.0, name="Lower")
    upper = overlap.collider_from_polygon(box(1, 1, 5, 5), 3.0, 5.5, name="Upper")
    assert overlap.shapes_overlap(lower, upper) is False
    assert overlap.shapes_overlap(upper, lower) is False


def test_3d_interpenetration_is_detected():
    a = overlap.collider_from_polygon(box(0, 0, 4, 4), 0.0, 3.0, name="A")
    b = overlap.collider_from_polygon(box(2, 0, 6, 4), 0.0, 3.0, name="B")
    assert overlap.shapes_overlap(a, b) is True
    # Overlapping Z by 0.2 m also counts as overlap
    c = overlap.collider_from_polygon(box(1, 1, 3, 3), 2.8, 5.0, name="C")
    assert overlap.shapes_overlap(a, c) is True


def test_flat_face_vs_solid_and_flat_face_rules():
    solid_c = overlap.collider_from_polygon(box(0, 0, 4, 4), 0.0, 0.9, name="Building #6")
    # Flat face at ground (z=0) overlapping Building #6 -> OVERLAP (Screenshot 1)
    f_ground = overlap.collider_from_polygon(box(2, -1, 8, 5), 0.0, 0.0, name="Face")
    assert overlap.shapes_overlap(f_ground, solid_c) is True
    assert overlap.shapes_overlap(solid_c, f_ground) is True
    # Flat face strictly inside Building #6 (z=0.5) -> OVERLAP
    f_inside = overlap.collider_from_polygon(box(1, 1, 3, 3), 0.5, 0.5, name="FaceIn")
    assert overlap.shapes_overlap(f_inside, solid_c) is True
    # Flat face flush on TOP of Building #6 (z=0.9) -> ALLOWED (stacking on top!)
    f_top = overlap.collider_from_polygon(box(0.5, 0.5, 3.5, 3.5), 0.9, 0.9, name="FaceTop")
    assert overlap.shapes_overlap(f_top, solid_c) is False
    # Flat face vs flat face at same Z -> OVERLAP; different Z -> ALLOWED
    f_same = overlap.collider_from_polygon(box(2, 0, 5, 3), 0.9, 0.9, name="FaceSame")
    assert overlap.shapes_overlap(f_top, f_same) is True
    f_diff = overlap.collider_from_polygon(box(2, 0, 5, 3), 2.0, 2.0, name="FaceDiff")
    assert overlap.shapes_overlap(f_top, f_diff) is False


def test_resolve_placement_stacking_vs_blocking():
    prj = Project()
    prj.new_scene()

    # Screenshot 2: Building #1 (gambrel roof, ~31 m^2, z=0..3.2) vs large ground hex slab (~110 m^2, h=0.1)
    b1 = prj.add_building(box(0, 0, 6.2, 5.0), height=2.2)
    ds.apply_roof(prj, "roof_gambrel", b1.id, {"pitch": 35.0})
    cols = overlap.iter_colliders(prj)
    assert len(cols) == 1
    assert cols[0].is_flat_top is False

    hex_slab = overlap.collider_from_polygon(_hex_poly(3.0, 2.5, 6.5), 0.0, 0.1, name="Building #2")
    ok, z0, ref = overlap.resolve_placement(hex_slab, cols, allow_stack=True)
    assert ok is False
    assert ref is not None

    # Flat-topped building supports stacking smaller/matching footprint cleanly on top
    prj2 = Project()
    prj2.new_scene()
    base_b = prj2.add_building(box(0, 0, 10, 10), height=3.0)
    cols2 = overlap.iter_colliders(prj2)
    assert cols2[0].is_flat_top is True

    # Small upper block placed at z=0 inside base_b footprint -> auto-stacks at z=3.0!
    upper = overlap.collider_from_polygon(box(2, 2, 8, 8), 0.0, 2.5, name="Upper")
    ok, stack_z, support = overlap.resolve_placement(upper, cols2, allow_stack=True)
    assert ok is True
    assert np.isclose(stack_z, 3.0, atol=1e-4)
    assert support is not None

    # Huge ground slab extending far outside base_b (only ~25% supported) -> BLOCKED, not floating!
    huge = overlap.collider_from_polygon(box(-5, -5, 15, 15), 0.0, 1.0, name="Huge")
    ok_h, _zh, ref_h = overlap.resolve_placement(huge, cols2, allow_stack=True)
    assert ok_h is False
    assert ref_h is not None


def test_exclusions_locked_map_1d_lines_and_hidden_never_collide():
    prj = Project()
    prj.new_scene()

    # Locked GeoTIFF map layer
    _add_locked_map_layer(prj, "KU1099_EBEELS2026")
    # Unlocked ground photo quad (photo_ground style)
    V = np.array([[-20, -20, 0], [20, -20, 0], [20, 20, 0], [-20, 20, 0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    prj._add_geo_model("SitePhoto", [MeshPart(V, F, (200, 200, 200), name="photo")], "map-photo:aerial.png")
    # 1D lines (lines3d)
    lines3d.add_lines(prj, [(np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]]), False)], name="Line")
    # Locked building & hidden layer building
    b_locked = prj.add_building(box(0, 0, 4, 4), height=3.0)
    prj.add_layer("LockedLyr", (100, 100, 100))
    prj.set_layer_locked("LockedLyr", True)
    b_locked.layer = "LockedLyr"

    b_hidden = prj.add_building(box(5, 0, 9, 4), height=3.0)
    prj.add_layer("HiddenLyr", (100, 100, 100))
    prj.set_layer_visible("HiddenLyr", False)
    b_hidden.layer = "HiddenLyr"

    # Active colliders should be EMPTY!
    assert overlap.iter_colliders(prj) == []


def test_clamp_push_z_and_clamp_move_delta():
    lower = overlap.collider_from_polygon(box(0, 0, 6, 6), 0.0, 3.0, name="Lower")
    upper = overlap.collider_from_polygon(box(1, 1, 5, 5), 6.0, 9.0, name="Upper")

    # Pushing lower roof (z=3.0) UP by +5.0 -> clamps cleanly at +3.0 (z=6.0, flush with Upper.z0)
    dz, blocker = overlap.clamp_push_z(lower.footprint, 0.0, 3.0, 5.0, [upper])
    assert np.isclose(dz, 3.0, atol=1e-4)
    assert blocker == "Upper"

    # Flat face sitting on Lower's roof (z=3.0): pushing UP by +2.0 succeeds, pushing DOWN by -1.0 clamps at 0.0!
    face_fp = box(1, 1, 4, 4)
    dz_up, blk_up = overlap.clamp_push_z(face_fp, 3.0, 3.0, 2.0, [lower, upper])
    assert np.isclose(dz_up, 2.0, atol=1e-4)
    assert blk_up is None

    dz_dn, blk_dn = overlap.clamp_push_z(face_fp, 3.0, 3.0, -1.5, [lower, upper])
    assert np.isclose(dz_dn, 0.0, atol=1e-4)
    assert blk_dn == "Lower"

    # Horizontal move clamping: box [0..2] moving +5 in X toward wall [4..6] clamps at +2.0 (flush contact!)
    mover = overlap.collider_from_polygon(box(0, 0, 2, 2), 0.0, 3.0, name="Mover")
    wall = overlap.collider_from_polygon(box(4, 0, 6, 2), 0.0, 3.0, name="Wall")
    cdx, cdy, cdz, clamped, blk = overlap.clamp_move_delta([mover], 5.0, 0.0, 0.0, [wall])
    assert clamped is True
    assert blk == "Wall"
    assert np.isclose(cdx, 2.0, atol=1e-2)
    assert np.isclose(cdy, 0.0, atol=1e-6)
    assert overlap.shapes_overlap(overlap.shift_collider(mover, cdx, cdy, cdz), wall) is False


# =========================================================================== 3. Interactive MainWindow UI tests
@pytest.fixture
def win(qapp):
    w = MainWindow()
    w.synchronous = True
    w.project.new_scene()
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_screenshot2_gambrel_house_blocks_overlapping_ground_hexagon(win):
    """Screenshot 2 repro: Building #1 (gambrel, 31 m^2, z=0..3.2) + overlapping Building #2 (110 m^2 hex, h=0.1)."""
    b1 = win.project.add_building(box(0, 0, 6.2, 5.0), height=2.2)
    ds.apply_roof(win.project, "roof_gambrel", b1.id, {"pitch": 35.0})
    undo_before = len(win.project._undo)

    hex_poly = _hex_poly(3.0, 2.5, 6.5)  # ~110 m^2 overlapping Building #1
    _create_b(win, hex_poly, 0.1)

    assert len(win.project.buildings) == 1
    assert len(win.project._undo) == undo_before
    assert "cannot overlap" in win.statusBar().currentMessage().lower()


def test_screenshot1_hex_building_blocks_overlapping_ground_flat_face(win):
    """Screenshot 1 repro: Building #6 (hexagonal, z=0..0.9) + overlapping 48.1 m^2 ground flat face at z=0."""
    win.project.add_building(_hex_poly(0.0, 0.0, 2.0), height=0.9)
    undo_before = len(win.project._undo)

    ok = win._flat_face(box(-1.0, -3.5, 6.0, 3.5))  # ~49 m^2 at z=0 overlapping Building #6
    assert ok is False
    assert len(win.project.models) == 0
    assert len(win.project._undo) == undo_before
    assert "cannot overlap" in win.statusBar().currentMessage().lower()


def test_stacking_buildings_and_flat_faces_on_top_and_pushpull(win):
    """Stacking on top works for buildings, flat faces, 3 tiers, and Push/Pull up/down clamps cleanly."""
    # Tier 1: flat building 10x10, z=0..3
    _create_b(win, box(0, 0, 10, 10), 3.0)
    assert len(win.project.buildings) == 1
    b1 = win.project.buildings[0]
    assert np.isclose(b1.base_z, 0.0) and np.isclose(b1.roof_z, 3.0)

    # Tier 2: smaller building drawn over Tier 1 -> auto-stacks cleanly at base_z=3.0!
    _create_b(win, box(2, 2, 8, 8), 2.5)
    assert len(win.project.buildings) == 2
    b2 = win.project.buildings[1]
    assert np.isclose(b2.base_z, 3.0, atol=1e-4)
    assert np.isclose(b2.roof_z, 5.5, atol=1e-4)
    assert "stacked on top" in win.statusBar().currentMessage().lower()

    # Tier 3: smaller building over Tier 2 -> auto-stacks at base_z=5.5!
    _create_b(win, box(3, 3, 7, 7), 2.0)
    assert len(win.project.buildings) == 3
    b3 = win.project.buildings[2]
    assert np.isclose(b3.base_z, 5.5, atol=1e-4)
    assert np.isclose(b3.roof_z, 7.5, atol=1e-4)

    # All 3 tiers have ZERO pairwise overlap
    cols = overlap.iter_colliders(win.project)
    assert len(cols) == 3
    for i in range(3):
        for j in range(i + 1, 3):
            assert overlap.shapes_overlap(cols[i], cols[j]) is False

    # Trying to raise Tier 1's height from 3.0 -> 5.0 via set_building_height clamps at 3.0 (blocked by Tier 2!)
    win._after_model_change(select=[b1.id])
    win.bld_height.setValue(5.0)
    win.set_building_height()
    assert np.isclose(win.project.building(b1.id).height, 3.0, atol=1e-3)

    # Flat face drawn on top of Tier 3 (z=7.5) is allowed!
    win._flat_face(box(3.5, 3.5, 6.5, 6.5))
    drawn = [m for m in win.project.models if line_erase.is_drawn_face(m)]
    assert len(drawn) == 1
    lo, hi = drawn[0].bounds()
    assert np.isclose(lo[2], 7.5, atol=1e-3) and np.isclose(hi[2], 7.5, atol=1e-3)

    # Push/Pull on a flat face sitting on a roof: UP succeeds, DOWN into the roof is clamped to 0!
    b_roof = win.project.add_building(box(20, 0, 26, 6), height=3.0)
    plane = face_make.Plane.of((21.0, 1.0, 3.0), (0.0, 0.0, 1.0))
    f_mod = face_make.add_face(win.project, plane, box(0.0, 0.0, 4.0, 4.0))
    # Convert to editable sheet as Push/Pull does
    got = editable.make_editable(win.project, [f_mod.id])
    b_sheet_id = got["ids"][f_mod.id]
    drag_d = {"ids": [b_sheet_id], "pos": (23.0, 3.0, 3.0), "normal": (0.0, 0.0, 1.0)}
    # Clamp DOWN into b_roof -> clamped to 0.0
    t_dn, blk_dn = win._overlap_clamp_face_t(drag_d, -1.5)
    assert abs(t_dn) <= 1e-3
    assert blk_dn is not None
    # Clamp UP above b_roof -> allowed (+2.0)!
    t_up, blk_up = win._overlap_clamp_face_t(drag_d, 2.0)
    assert np.isclose(t_up, 2.0, atol=1e-3)
    assert blk_up is None


def test_side_by_side_and_move_nudge_and_freemove_guards(win):
    """Side-by-side touching flush is allowed; moving/nudging/elevating into another model is clamped/blocked."""
    _create_b(win, box(0, 0, 4, 4), 3.0)
    _create_b(win, box(4, 0, 8, 4), 3.0)  # flush shared wall at x=4 -> allowed!
    assert len(win.project.buildings) == 2
    b1, b2 = win.project.buildings[0], win.project.buildings[1]
    assert np.isclose(b2.base_z, 0.0)

    # Orient camera looking along +Y so Qt.Key_Left nudges along -X and Qt.Key_Right nudges along +X
    cam = win.plotter.camera
    cam.position = (4.0, -20.0, 12.0)
    cam.focal_point = (4.0, 2.0, 1.5)
    cam.up = (0.0, 0.0, 1.0)
    win.set_mode("select")

    # Nudge b2 left (-X, directly into b1) -> blocked (already flush at x=4), zero undo pollution!
    win._set_selection({b2.id}, set())
    undo_before = len(win.project._undo)
    win.nudge_selection(Qt.Key_Left, times=10)
    assert np.isclose(win.project.building(b2.id).polygon.bounds[0], 4.0, atol=1e-4)
    assert len(win.project._undo) == undo_before
    assert "cannot overlap" in win.statusBar().currentMessage().lower()

    # Move b2 right (+X) away, then nudge left far toward b1 -> clamps cleanly at flush contact x=4.0!
    win.nudge_selection(Qt.Key_Right, times=10)
    x_away = win.project.building(b2.id).polygon.bounds[0]
    assert x_away > 4.2
    win.nudge_selection(Qt.Key_Left, times=40)
    assert win.project.building(b2.id).polygon.bounds[0] >= 4.0 - 1e-2
    assert win.project.building(b2.id).polygon.bounds[0] <= 4.05
    assert overlap.shapes_overlap(
        overlap.collider_from_building(win.project.building(b1.id)),
        overlap.collider_from_building(win.project.building(b2.id)),
    ) is False

    # 3D Model elevation guard: put a 3D model stacked at z=3.0 over b1, try setting its elevation to z=1.0 -> blocked!
    m = _add_box_model(win.project, 1.0, 1.0, 3.0, 3.0, 3.0, 5.0, name="RoofUnit")
    win._set_selection(set(), {m.id})
    undo_m = len(win.project._undo)
    win.set_selected_models_elevation(1.0)
    assert np.isclose(win.project.model(m.id).bounds()[0][2], 3.0, atol=1e-4)
    assert len(win.project._undo) == undo_m
    assert "cannot overlap" in win.statusBar().currentMessage().lower()


def test_design_placement_blocks_overlap_and_stacks_on_flat_roof(win):
    """Placing a 3D design model blocks overlap with ground buildings and auto-stacks on flat tops."""
    # Large flat building 12x12, z=0..3
    b = win.project.add_building(box(0, 0, 12, 12), height=3.0)
    # Small ground building with gable roof at x=30..36, y=0..5
    b_gable = win.project.add_building(box(30, 0, 36, 5), height=2.5)
    ds.apply_roof(win.project, "roof_gable", b_gable.id, {"pitch": 35.0})

    # Placing an A-Frame cabin overlapping the pitched-roof building -> blocked with ValueError & clean undo!
    undo_before = len(win.project._undo)
    with pytest.raises(ValueError, match="cannot overlap"):
        win.place_design("aframe_cabin", position=(33.0, 2.5, 0.0))
    assert len(win.project.models) == 0
    assert len(win.project._undo) == undo_before

    # Placing a smaller 3D design model inside the flat building's roof footprint at z=0 -> stacks on top at z=3.0!
    ok = win.place_design("steel_hollow", position=(6.0, 6.0, 0.0))
    assert ok is True
    assert len(win.project.models) == 1
    lo, _hi = win.project.models[0].bounds()
    assert np.isclose(lo[2], b.roof_z, atol=1e-2)
    assert overlap.shapes_overlap(
        overlap.collider_from_building(b),
        overlap.collider_from_model(win.project.models[0]),
    ) is False


def test_paste_and_duplicate_never_overlap_existing_models(win):
    """Cursor paste overlapping a pitched house is blocked; default duplicate skips an occupied neighbor."""
    b1 = win.project.add_building(box(0, 0, 4, 4), height=3.0)
    ds.apply_roof(win.project, "roof_gable", b1.id, {"pitch": 30.0})

    win._after_model_change(select=[b1.id])
    assert win.copy_selection() is True

    # Pasting directly on top of the pitched-roof house -> blocked, clean undo!
    undo_before = len(win.project._undo)
    assert win.paste_selection(target_pos=(2.0, 2.0, 0.0)) is False
    assert len(win.project.buildings) == 1
    assert len(win.project._undo) == undo_before

    # Place a blocker right where default duplicate (+5 m in X) would land
    win.project.add_building(box(4.5, 0, 9.5, 4), height=3.0)
    win._after_model_change(select=[b1.id])
    assert win.duplicate_selection() is True
    assert len(win.project.buildings) == 3

    # Verify all 3 buildings have zero pairwise overlap
    cols = overlap.iter_colliders(win.project)
    assert len(cols) == 3
    for i in range(3):
        for j in range(i + 1, 3):
            assert overlap.shapes_overlap(cols[i], cols[j]) is False


def test_locked_geotiff_and_lines_never_block_ui_drawing(win):
    """Locked map/GeoTIFF layers (KU1099_EBEELS2026) and 1D lines never block building or flat-face creation."""
    _add_locked_map_layer(win.project, "KU1099_EBEELS2026")
    lines3d.add_lines(win.project, [(np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]]), False)], name="Line 2")

    _create_b(win, box(0, 0, 5, 5), 3.0)
    assert len(win.project.buildings) == 1
    assert np.isclose(win.project.buildings[0].base_z, 0.0)

    ok = win._flat_face(box(6, 0, 10, 4))
    assert ok is True
    drawn = [m for m in win.project.models if line_erase.is_drawn_face(m)]
    assert len(drawn) == 1
    assert np.isclose(drawn[0].bounds()[0][2], 0.0, atol=1e-4)
