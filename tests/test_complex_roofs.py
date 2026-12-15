"""Automated QA tests for SketchUp-style Complex Real-Life Roofs (roof_complex.py + roofs.py + ui/rooftools.py).

Verifies:
- Straight-skeleton complex Hip roofs on L-shaped, T-shaped, and U-shaped footprints:
  watertight closed solid, positive volume, eaves overhang past F, >4 sloped roof facets,
  and valid ROOF/WALL face kinds.
- ``dutch_gable`` and ``multi_tier`` roofs: closed solid, proper multi-tier elevation,
  WALL + ROOF face kinds, and ``RoofSpec`` / ``RoofPiece`` ``to_dict`` / ``from_dict`` round-trip.
- ``gable_dormer``, ``hip_dormer``, and ``cupola`` add-ons: ``snap_addon_to_roof``,
  ``add_roof_addon``, ``clear_roof_addons``, ``RoofPiece.transformed``, and serialization round-trip.
- SketchUp-style Autofold sculpting: ``autofold_lift_vertex`` and ``autofold_lift_edge`` on a flat
  roof produce a pitched closed ``RoofPiece`` with increased top Z.
- Offscreen ``MainWindow`` test: Roof mode chips (``Dutch Gable``, ``Multi-Tier``, ``Dormer``,
  ``Cupola``, ``Fold / Pull``), applying ``Multi-Tier`` to a building, placing a ``Dormer`` add-on,
  ``Clear Dormers`` button, CAD commands (``MULTITIER``, ``DORMER``, ``CUPOLA``), and full Undo.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import roof_complex, roofs
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.roofs import RoofPiece, RoofSpec

# Canonical complex multi-wing footprints
L_POLY = Polygon([(0, 0), (14, 0), (14, 6), (6, 6), (6, 14), (0, 14)])
T_POLY = Polygon([(0, 8), (18, 8), (18, 14), (0, 14), (0, 8)]).union(box(6, 0, 12, 8))
U_POLY = Polygon([
    (0, 0), (18, 0), (18, 14), (12, 14), (12, 6),
    (6, 6), (6, 14), (0, 14),
])
RECT = box(0, 0, 12, 8)


def _sloped_roof_faces(piece: RoofPiece) -> list[int]:
    """Return face indices whose normals tilt upward as sloped roof facets (neither flat nor vertical)."""
    s = piece.solid
    return [f for f in range(len(s.faces)) if 0.25 < float(s.normal(f)[2]) < 0.995]


def _distinct_slope_planes(piece: RoofPiece) -> int:
    """Count distinct sloped roof plane orientations (rounded normals) so coplanar splits aren't overcounted."""
    s = piece.solid
    planes = set()
    for f in _sloped_roof_faces(piece):
        n = s.normal(f)
        d = float(np.dot(n, s.centroid(f)))
        planes.add((round(float(n[0]), 2), round(float(n[1]), 2), round(float(n[2]), 2), round(d, 1)))
    return len(planes)


# =========================================================================== 1. Straight-skeleton complex Hip roofs
@pytest.mark.parametrize("name,poly", [("L", L_POLY), ("T", T_POLY), ("U", U_POLY)])
def test_straight_skeleton_complex_hip_roofs(name, poly):
    assert roof_complex.is_complex_footprint(poly) is True

    # Direct straight-skeleton facet check
    facets = roof_complex.straight_skeleton_facets(poly, eave=6.0, pitch_deg=30.0, grow=0.5)
    assert len(facets) > 4, f"{name}-shape should yield >4 straight-skeleton facets"

    # Full RoofPiece build via roofs.build(RoofSpec("hip", ...))
    spec = RoofSpec("hip", pitch=30.0, overhang=0.5)
    piece = roofs.build(spec, poly, eave=6.0)
    solid = piece.solid

    assert solid.is_closed(), f"{name}-shape hip solid must be watertight closed"
    assert solid.volume() > 0.0

    # Eaves overhang must extend past footprint F on all four sides
    fx0, fy0, fx1, fy1 = poly.bounds
    vx0, vy0 = solid.vertices[:, 0].min(), solid.vertices[:, 1].min()
    vx1, vy1 = solid.vertices[:, 0].max(), solid.vertices[:, 1].max()
    assert vx0 < fx0 - 0.35 and vy0 < fy0 - 0.35
    assert vx1 > fx1 + 0.35 and vy1 > fy1 + 0.35

    # Valleys & hips must produce more than 4 distinct sloped roof facets
    sloped = _sloped_roof_faces(piece)
    assert len(sloped) > 4, f"{name}-shape hip should have >4 sloped roof faces, got {len(sloped)}"
    assert _distinct_slope_planes(piece) > 4, f"{name}-shape hip should have >4 distinct roof slope planes"

    # Face kinds must classify sloped roof faces as ROOF
    kinds = piece.kinds()
    assert len(kinds) == len(solid.faces)
    assert all(kinds[f] == ROOF for f in sloped)
    assert ROOF in kinds


# =========================================================================== 2. Dutch Gable & Multi-Tier roofs
@pytest.mark.parametrize("kind", ["dutch_gable", "multi_tier"])
@pytest.mark.parametrize("poly_name,poly", [("rect", RECT), ("L", L_POLY)])
def test_dutch_gable_and_multi_tier_closed_and_round_trip(kind, poly_name, poly):
    assert kind in roofs.KINDS
    spec = RoofSpec(kind, pitch=28.0, overhang=0.5)
    piece = roofs.build(spec, poly, eave=6.0)
    s = piece.solid

    assert s.is_closed(), f"{kind} on {poly_name} must be closed"
    assert s.volume() > 0.0
    assert piece.top() > 6.5

    kinds = piece.kinds()
    assert ROOF in kinds, f"{kind} must have ROOF faces"
    assert WALL in kinds, f"{kind} must have WALL faces (gablets / clerestory band)"

    # Spec to_dict / from_dict round-trip
    spec_rt = RoofSpec.from_dict(piece.spec.to_dict())
    assert spec_rt == piece.spec

    # Piece to_dict / from_dict round-trip
    piece_rt = RoofPiece.from_dict(piece.to_dict())
    assert piece_rt.spec == piece.spec
    assert piece_rt.eave == pytest.approx(piece.eave)
    assert piece_rt.solid.is_closed()
    assert np.allclose(piece_rt.solid.vertices, piece.solid.vertices)


def test_multi_tier_elevation_exceeds_single_hip_tier():
    """Multi-tier roof includes a raised clerestory band + upper roof cap above the lower hip skirt."""
    hip = roofs.build(RoofSpec("hip", pitch=25.0, overhang=0.5), RECT, eave=6.0)
    mt = roofs.build(RoofSpec("multi_tier", pitch=25.0, overhang=0.5), RECT, eave=6.0)

    assert mt.solid.is_closed() and mt.solid.volume() > 0.0
    # Upper tier cap rises clearly higher than a single hip roof of the same pitch
    assert mt.top() > hip.top() + 0.3
    # Clerestory wall faces exist between lower eave and upper cap
    kinds = mt.kinds()
    wall_zs = [mt.solid.centroid(f)[2] for f in range(len(mt.solid.faces))
               if kinds[f] == WALL and abs(mt.solid.normal(f)[2]) < 0.2]
    assert wall_zs and max(wall_zs) > 6.2


# =========================================================================== 3. Dormers & Cupola add-ons
def test_roof_addons_snap_add_transform_roundtrip_and_clear():
    base = roofs.build(RoofSpec("gable", pitch=32.0, overhang=0.4), RECT, eave=6.0)
    assert base.solid.is_closed()
    base_vol = base.solid.volume()

    # Snap + add Gable Dormer on South slope
    g_xy, g_heading = roof_complex.snap_addon_to_roof(base, (4.0, 2.0), "gable_dormer")
    assert len(g_xy) == 2 and math.isfinite(g_heading)
    p1 = roof_complex.add_roof_addon(base, "gable_dormer", g_xy, heading=g_heading, width=2.2, depth=2.4, height=1.5)
    assert p1.solid.is_closed() and p1.solid.volume() > base_vol
    assert len(p1.spec.extra.get("addons", [])) == 1
    assert p1.spec.extra["addons"][0]["kind"] == "gable_dormer"
    assert ROOF in p1.kinds() and WALL in p1.kinds()

    # Snap + add Hip Dormer on North slope
    h_xy, h_heading = roof_complex.snap_addon_to_roof(p1, (8.0, 6.0), "hip_dormer")
    p2 = roof_complex.add_roof_addon(p1, "hip_dormer", h_xy, heading=h_heading, width=2.2, depth=2.4, height=1.5)
    assert p2.solid.is_closed() and p2.solid.volume() > p1.solid.volume()
    assert len(p2.spec.extra["addons"]) == 2
    assert p2.spec.extra["addons"][1]["kind"] == "hip_dormer"

    # Snap + add Cupola on ridge/peak
    c_xy, c_heading = roof_complex.snap_addon_to_roof(p2, (6.0, 4.0), "cupola")
    # Cupola should snap onto ridge (y ~ 4.0 for 12x8 gable along X)
    assert abs(c_xy[1] - 4.0) < 0.5
    p3 = roof_complex.add_roof_addon(p2, "cupola", c_xy, heading=c_heading, width=1.8, depth=1.8, height=2.2)
    assert p3.solid.is_closed() and p3.solid.volume() > p2.solid.volume()
    assert p3.top() > base.top() + 0.5
    assert len(p3.spec.extra["addons"]) == 3
    assert [a["kind"] for a in p3.spec.extra["addons"]] == ["gable_dormer", "hip_dormer", "cupola"]

    # Serialization round-trip preserves all 3 add-ons and geometry
    rt = RoofPiece.from_dict(p3.to_dict())
    assert rt.solid.is_closed()
    assert rt.spec.extra.get("addons") == p3.spec.extra.get("addons")
    assert np.allclose(rt.solid.vertices, p3.solid.vertices)

    # RoofPiece.transformed (translate +10 in X, +5 in Y, rotate 90° CCW)
    a = np.array([
        [0.0, -1.0, 0.0, 10.0],
        [1.0,  0.0, 0.0,  5.0],
        [0.0,  0.0, 1.0,  0.0],
        [0.0,  0.0, 0.0,  1.0],
    ], dtype=float)
    pt = p3.transformed(a)
    assert pt.solid.is_closed()
    assert len(pt.spec.extra.get("addons", [])) == 3
    orig0 = p3.spec.extra["addons"][0]
    new0 = pt.spec.extra["addons"][0]
    expected_xy = (a[:2, :2] @ np.array(orig0["xy"])) + a[:2, 3]
    assert np.allclose(new0["xy"], expected_xy, atol=1e-5)
    assert math.cos(new0["heading"] - (orig0["heading"] + math.pi / 2)) == pytest.approx(1.0, abs=1e-5)

    # clear_roof_addons removes all add-ons cleanly
    cleared = roof_complex.clear_roof_addons(p3)
    assert cleared.solid.is_closed()
    assert not cleared.spec.extra.get("addons")
    assert cleared.solid.volume() == pytest.approx(base_vol, rel=1e-3)


# =========================================================================== 4. Autofold vertex & ridge lifting
def test_autofold_lift_vertex_turns_flat_roof_into_pitched_closed_piece():
    flat = roofs.build(RoofSpec("flat", overhang=0.3, thickness=0.25), RECT, eave=6.0)
    flat_top = flat.top()

    # Lift center of flat roof by +2.5 m -> pyramid/hip-like folded peak
    lifted = roof_complex.autofold_lift_vertex(flat, (6.0, 4.0), dz=2.5)
    assert lifted.solid.is_closed()
    assert lifted.solid.volume() > flat.solid.volume()
    assert lifted.top() == pytest.approx(flat_top + 2.5, abs=0.15)
    assert len(_sloped_roof_faces(lifted)) >= 4


def test_autofold_lift_edge_turns_flat_roof_into_pitched_ridge():
    flat = roofs.build(RoofSpec("flat", overhang=0.3, thickness=0.25), RECT, eave=6.0)
    flat_top = flat.top()

    # Lift a ridge segment across the flat roof by +2.2 m
    lifted = roof_complex.autofold_lift_edge(flat, (2.0, 4.0), (10.0, 4.0), dz=2.2)
    assert lifted.solid.is_closed()
    assert lifted.solid.volume() > flat.solid.volume()
    assert lifted.top() == pytest.approx(flat_top + 2.2, abs=0.15)
    assert len(_sloped_roof_faces(lifted)) >= 2

    # Also test lifting an existing gable roof ridge higher
    gable = roofs.build(RoofSpec("gable", pitch=25.0, overhang=0.4), RECT, eave=6.0)
    ridge = gable.ridge_line()
    taller = roof_complex.autofold_lift_edge(gable, ridge[0, :2], ridge[-1, :2], dz=1.5)
    assert taller.solid.is_closed()
    assert taller.top() == pytest.approx(gable.top() + 1.5, abs=0.15)


# =========================================================================== 5. Offscreen MainWindow Roof UI QA
def test_mainwindow_complex_roof_chips_multitier_dormer_and_undo(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        b = win.project.add_building(RECT, height=6.0, base_z=0.0)
        win.project.build_3d()
        win._after_model_change()

        # Enter Roof mode and verify all new chips exist
        win.set_mode("roof")
        chip_texts = win.roof_chips.texts()
        for expected in ("Dutch Gable", "Multi-Tier", "Dormer", "Cupola", "Fold / Pull"):
            assert expected in chip_texts, f"Missing Roof chip {expected!r}; got {chip_texts}"

        # Mock hit on top of building b
        def _hit_building(x, y):
            return {
                "bid": b.id,
                "mid": None,
                "pos": np.array([6.0, 2.0, 6.0]),
                "normal": np.array([0.0, 0.0, 1.0]),
                "roof": win.project.building(b.id).roof is not None,
            }
        win._model_hit = _hit_building

        # 1. Apply Multi-Tier roof to building
        steps_before_mt = len(win.project._undo)
        win.choose_roof_kind("multi_tier")
        assert win.roof_chips.lit_text() == "Multi-Tier"
        assert win._roof_click(100, 100) is True
        b_mt = win.project.building(b.id)
        assert b_mt.roof is not None and b_mt.roof.spec.kind == "multi_tier"
        assert b_mt.roof.solid.is_closed()
        assert len(win.project._undo) == steps_before_mt + 1

        # 2. Place a Dormer add-on on the roof
        steps_before_dormer = len(win.project._undo)
        win.choose_roof_kind("dormer")
        assert win.roof_chips.lit_text() == "Dormer"
        assert win._roof_click(100, 100) is True
        b_dormer = win.project.building(b.id)
        addons = b_dormer.roof.spec.extra.get("addons", [])
        assert len(addons) == 1 and addons[0]["kind"] == "gable_dormer"
        assert b_dormer.roof.solid.is_closed()
        assert len(win.project._undo) == steps_before_dormer + 1
        assert win.roof_bar.clear_addons_btn.objectName() == "ClearAddonsBtn"

        # 3. Verify Clear Dormers button works and is undoable
        assert win.clear_edited_roof_addons() is True
        assert not win.project.building(b.id).roof.spec.extra.get("addons")
        win.undo()
        assert len(win.project.building(b.id).roof.spec.extra.get("addons", [])) == 1

        # 4. Verify Undo removes the Dormer add-on, and next Undo removes Multi-Tier roof!
        win.undo()
        b_after_undo1 = win.project.building(b.id)
        assert b_after_undo1.roof is not None and b_after_undo1.roof.spec.kind == "multi_tier"
        assert not b_after_undo1.roof.spec.extra.get("addons")

        win.undo()
        assert win.project.building(b.id).roof is None

        # 5. Verify CAD commands MULTITIER, DORMER, CUPOLA switch mode & roof_kind cleanly
        assert win.run_command("MULTITIER") is True
        assert win.click_mode == "roof" and win.roof_kind == "multi_tier"
        assert win.run_command("DORMER") is True
        assert win.click_mode == "roof" and win.roof_kind == "dormer"
        assert win.run_command("CUPOLA") is True
        assert win.click_mode == "roof" and win.roof_kind == "cupola"
    finally:
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()
