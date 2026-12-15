"""Automated QA tests for SketchUp-style Manual Complicated Roofs
(roof_manual.py + ui/roof_manual_tools.py + ui/rooftools.py + gui.py + ui/cadtools.py).

Verifies all 4 real-life complicated roof styles + offscreen MainWindow integration:
1. Multi-Wing Mixed Heights (Photo 1 & 2 style): L-shaped Hip + taller central Gable +
   lower side Gable + front porch Shed + garage Shed awning at distinct eave_z heights.
2. Half-Hip (Jerkinhead) & Custom Shed Slope Direction across all 4 edges.
3. 3D Profile Extrusion (Photo 3 & 4 style): symmetric & asymmetric Gable, two opposing
   cantilevered split-level Shed roofs with deep overhangs, and Butterfly roof extrusion,
   plus overhang_start / overhang_end lengthening.
4. Split Roof Face + Autofold + Single-Edge Eave Pull (`split_roof_solid_by_line`,
   `roof_complex.autofold_lift_edge`, `extend_roof_eave_edge`).
5. Offscreen `MainWindow` Integration: Roof mode chips (`Draw Wing`, `Extrude Profile`,
   `Split Face`), CAD commands (`ROOFWING`, `MANUALROOF`, `ROOFEXTRUDE`, `ROOFSPLIT`),
   programmatic wing/extrude/split commits in 1 undo step, and clean `Ctrl+Z` undo.
"""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import roof_complex, roof_manual, roofs
from postterra_sketchmapper.project import ModelObject, Project
from postterra_sketchmapper.roof_manual import (
    ManualRoofWingSpec,
    add_profile_roof_to_project,
    add_roof_wing_to_project,
    build_profile_roof_model,
    build_roof_wing_model,
    build_roof_wing_solid,
    butterfly_profile_2d,
    extend_roof_eave_edge,
    extrude_roof_profile_solid,
    gable_profile_2d,
    is_manual_roof_model,
    parse_manual_roof_source,
    shed_profile_2d,
    split_roof_solid_by_line,
)
from postterra_sketchmapper.roofs import RoofSpec

L_FOOTPRINT = [(0.0, 0.0), (14.0, 0.0), (14.0, 6.0), (6.0, 6.0), (6.0, 14.0), (0.0, 14.0)]
RECT_POLY = box(0.0, 0.0, 12.0, 8.0)


def _assert_valid_roof_model(model: ModelObject, *, expect_wall_part: bool = True) -> None:
    """Assert a manual roof ModelObject has valid Roof/Wall MeshParts and finite UVs."""
    assert isinstance(model, ModelObject)
    assert is_manual_roof_model(model) is True
    names = {p.name for p in model.parts}
    assert "Roof" in names, f"Expected 'Roof' part in {names}"
    if expect_wall_part:
        assert "Gable Wall" in names, f"Expected 'Gable Wall' part in {names}"
    for part in model.parts:
        assert len(part.vertices) >= 3
        assert len(part.faces) >= 1
        assert np.all(np.isfinite(part.vertices))
        assert part.uv is not None
        assert len(part.uv) == len(part.vertices)
        assert np.all(np.isfinite(part.uv))


def _sloped_normals(solid) -> list[np.ndarray]:
    return [
        solid.normal(f)
        for f in range(len(solid.faces))
        if 0.15 < float(solid.normal(f)[2]) < 0.995
    ]


# =========================================================================== 1. Multi-Wing Mixed Heights (Photo 1 & 2)
def test_multi_wing_mixed_heights_photo1_and_2_style():
    """L-shaped Hip wing + taller central Gable + lower side Gable + front porch Shed + garage Shed awning."""
    wings = [
        ManualRoofWingSpec(
            kind="hip",
            polygon_xy=L_FOOTPRINT,
            eave_z=6.0,
            pitch_deg=28.0,
            overhang=0.5,
            name="Main L-Hip Wing",
        ),
        ManualRoofWingSpec(
            kind="gable",
            polygon_xy=[(2.0, 2.0), (10.0, 2.0), (10.0, 9.0), (2.0, 9.0)],
            eave_z=7.4,
            pitch_deg=36.0,
            overhang=0.45,
            name="Tall Central Gable",
        ),
        ManualRoofWingSpec(
            kind="gable",
            polygon_xy=[(14.0, 0.0), (20.0, 0.0), (20.0, 6.0), (14.0, 6.0)],
            eave_z=4.2,
            pitch_deg=30.0,
            overhang=0.4,
            turn=True,
            name="Lower Side Gable",
        ),
        ManualRoofWingSpec(
            kind="shed",
            polygon_xy=[(2.0, -3.0), (10.0, -3.0), (10.0, 0.0), (2.0, 0.0)],
            eave_z=3.0,
            pitch_deg=16.0,
            overhang=0.35,
            slope_edge=0,
            name="Front Porch Shed",
        ),
        ManualRoofWingSpec(
            kind="shed",
            polygon_xy=[(14.0, -1.8), (20.0, -1.8), (20.0, 0.0), (14.0, 0.0)],
            eave_z=2.6,
            pitch_deg=18.0,
            overhang=0.25,
            slope_edge=0,
            name="Garage Shed Awning",
        ),
    ]

    prj = Project()
    models: list[ModelObject] = []
    for spec in wings:
        solid = build_roof_wing_solid(spec)
        assert solid.is_closed() is True, f"{spec.name} solid must be watertight closed"
        assert solid.volume() > 0.0

        # Direct model build verification (ROOF part always; WALL part on gable/shed/half_hip + valid UVs + metadata)
        expect_wall = spec.kind in ("gable", "shed", "half_hip")
        direct_model = build_roof_wing_model(spec)
        _assert_valid_roof_model(direct_model, expect_wall_part=expect_wall)
        meta = parse_manual_roof_source(direct_model.source)
        assert meta is not None and meta["mode"] == "wing"
        assert meta["spec"] == spec

        # Add to Project at each wing's distinct eave_z height
        m = add_roof_wing_to_project(prj, spec, checkpoint=True)
        _assert_valid_roof_model(m, expect_wall_part=expect_wall)
        models.append(m)

    assert len(prj.models) == len(wings)
    # Verify distinct eave_z heights are reflected in each wing's 3D world bounds
    lo_zs = [float(m.bounds()[0][2]) for m in models]
    hi_zs = [float(m.bounds()[1][2]) for m in models]
    # Tall Central Gable (eave 7.4) sits well above Garage Shed Awning (eave 2.6) & Front Porch (eave 3.0)
    assert hi_zs[1] > hi_zs[0] > hi_zs[2] > hi_zs[3] > hi_zs[4]
    assert lo_zs[1] > lo_zs[2] > lo_zs[4]
    # All specs round-trip cleanly from Project models
    parsed_eaves = [parse_manual_roof_source(m.source)["spec"].eave_z for m in prj.models]
    assert parsed_eaves == pytest.approx([6.0, 7.4, 4.2, 3.0, 2.6])


# =========================================================================== 2. Half-Hip (Jerkinhead) & Shed Slope Rotation
def test_half_hip_jerkinhead_and_custom_shed_slope_all_four_edges():
    rect_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)]

    # Half-Hip (Jerkinhead): watertight closed solid with 2 main slopes + 2 clipped end mini-hips
    hh_spec = ManualRoofWingSpec(
        kind="half_hip",
        polygon_xy=rect_pts,
        eave_z=5.0,
        pitch_deg=32.0,
        overhang=0.45,
        name="Jerkinhead Wing",
    )
    hh_solid = build_roof_wing_solid(hh_spec)
    assert hh_solid.is_closed() is True
    assert hh_solid.volume() > 0.0
    assert float(hh_solid.bounds[1][2]) > 6.5

    # Distinct sloped planes: at least 4 (N, S main slopes + E, W clipped jerkinhead ends)
    hh_planes = {
        (round(float(n[0]), 2), round(float(n[1]), 2), round(float(n[2]), 2))
        for n in _sloped_normals(hh_solid)
    }
    assert len(hh_planes) >= 4, f"Half-hip should have >=4 distinct sloped planes, got {hh_planes}"

    hh_model = build_roof_wing_model(hh_spec)
    _assert_valid_roof_model(hh_model, expect_wall_part=True)
    assert parse_manual_roof_source(hh_model.source)["spec"] == hh_spec

    # Custom Shed Slope Direction: slope_edge 0, 1, 2, 3 rotates downhill normal cleanly to all 4 edges!
    downhill_dirs: list[tuple[float, float]] = []
    for edge_idx in range(4):
        sh_spec = ManualRoofWingSpec(
            kind="shed",
            polygon_xy=rect_pts,
            eave_z=3.0,
            pitch_deg=20.0,
            overhang=0.4,
            slope_edge=edge_idx,
            name=f"Shed Edge {edge_idx}",
        )
        sh_solid = build_roof_wing_solid(sh_spec)
        assert sh_solid.is_closed() is True
        assert sh_solid.volume() > 0.0
        sh_model = build_roof_wing_model(sh_spec)
        _assert_valid_roof_model(sh_model, expect_wall_part=True)
        assert parse_manual_roof_source(sh_model.source)["spec"].slope_edge == edge_idx

        sloped = _sloped_normals(sh_solid)
        assert len(sloped) >= 1
        # Horizontal component of the upward-pointing roof normal points downhill (toward low eave edge)
        n = sloped[0]
        h_norm = float(np.hypot(n[0], n[1]))
        assert h_norm > 0.1
        downhill_dirs.append((round(float(n[0] / h_norm), 2), round(float(n[1] / h_norm), 2)))

    # Edge 0 (South, y=0) -> normal points South (0, -1)
    # Edge 1 (East, x=10) -> normal points East (+1, 0)
    # Edge 2 (North, y=6) -> normal points North (0, +1)
    # Edge 3 (West, x=0) -> normal points West (-1, 0)
    assert len(set(downhill_dirs)) == 4, f"Expected 4 distinct shed slope directions, got {downhill_dirs}"
    assert set(downhill_dirs) == {(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)}


# =========================================================================== 3. 3D Profile Extrusion (Photo 3 & 4)
def test_profile_extrusion_gable_split_level_sheds_and_butterfly():
    origin = (0.0, 0.0, 4.0)
    u_axis = (1.0, 0.0, 0.0)
    v_axis = (0.0, 1.0, 0.0)

    # 3a. Symmetric & Asymmetric Gable profiles
    sym_prof = gable_profile_2d(span=8.0, rise=2.6, overhang=0.5, thickness=0.22, ridge_t=0.5)
    asym_prof = gable_profile_2d(span=8.0, rise=2.6, overhang=0.5, thickness=0.22, ridge_t=0.32)

    sym_solid = extrude_roof_profile_solid(origin, u_axis, v_axis, sym_prof, depth=10.0)
    asym_solid = extrude_roof_profile_solid(
        origin, u_axis, v_axis, asym_prof, depth=10.0, overhang_start=0.8, overhang_end=1.2,
    )
    assert sym_solid.is_closed() is True and sym_solid.volume() > 0.0
    assert asym_solid.is_closed() is True and asym_solid.volume() > 0.0

    # Verify overhang_start / overhang_end lengthen the extruded solid along v_axis (+Y)
    assert float(sym_solid.bounds[0][1]) == pytest.approx(0.0, abs=1e-4)
    assert float(sym_solid.bounds[1][1]) == pytest.approx(10.0, abs=1e-4)
    assert float(asym_solid.bounds[0][1]) == pytest.approx(-0.8, abs=1e-4)
    assert float(asym_solid.bounds[1][1]) == pytest.approx(11.2, abs=1e-4)

    # Peak X shifts toward u=0.32*8 in asymmetric gable vs u=4.0 in symmetric gable
    sym_peak_x = float(sym_solid.vertices[np.argmax(sym_solid.vertices[:, 2]), 0])
    asym_peak_x = float(asym_solid.vertices[np.argmax(asym_solid.vertices[:, 2]), 0])
    assert sym_peak_x == pytest.approx(4.0, abs=0.15)
    assert asym_peak_x < 3.0

    sym_model = build_profile_roof_model(origin, u_axis, v_axis, sym_prof, depth=10.0, name="Symmetric Gable")
    asym_model = build_profile_roof_model(
        origin, u_axis, v_axis, asym_prof, depth=10.0, overhang_start=0.8, overhang_end=1.2, name="Asymmetric Gable",
    )
    _assert_valid_roof_model(sym_model, expect_wall_part=True)
    _assert_valid_roof_model(asym_model, expect_wall_part=True)

    # 3b. Photo 3 & 4 style: Two opposing cantilevered split-level shed roofs at different heights & opposing slopes
    shed_low_prof = shed_profile_2d(span=6.0, rise=1.5, overhang_low=1.4, overhang_high=1.8, thickness=0.25, flip=False)
    shed_high_prof = shed_profile_2d(span=6.0, rise=1.8, overhang_low=1.5, overhang_high=2.0, thickness=0.25, flip=True)

    shed_low_solid = extrude_roof_profile_solid(
        (0.0, 0.0, 3.6), u_axis, v_axis, shed_low_prof, depth=12.0, overhang_start=1.0, overhang_end=1.2,
    )
    shed_high_solid = extrude_roof_profile_solid(
        (5.5, 0.0, 5.4), u_axis, v_axis, shed_high_prof, depth=12.0, overhang_start=1.2, overhang_end=1.4,
    )
    assert shed_low_solid.is_closed() is True and shed_low_solid.volume() > 0.0
    assert shed_high_solid.is_closed() is True and shed_high_solid.volume() > 0.0

    # Opposing X slope directions (one rises toward +X, the other rises toward -X)
    low_nx = [float(n[0]) for n in _sloped_normals(shed_low_solid)]
    high_nx = [float(n[0]) for n in _sloped_normals(shed_high_solid)]
    assert low_nx and high_nx
    assert low_nx[0] * high_nx[0] < 0.0, "Split-level shed roofs must slope in opposing directions"
    # Higher split-level shed clears the lower shed vertically
    assert float(shed_high_solid.bounds[1][2]) > float(shed_low_solid.bounds[1][2]) + 1.5
    # Deep cantilever overhangs extend well past the 6m span and 12m depth
    assert float(shed_low_solid.bounds[0][0]) <= -1.35
    assert float(shed_low_solid.bounds[1][0]) >= 7.75
    assert float(shed_high_solid.bounds[0][1]) == pytest.approx(-1.2, abs=1e-4)
    assert float(shed_high_solid.bounds[1][1]) == pytest.approx(13.4, abs=1e-4)

    prj = Project()
    m_low = add_profile_roof_to_project(
        prj, (0.0, 0.0, 3.6), u_axis, v_axis, shed_low_prof, 12.0,
        overhang_start=1.0, overhang_end=1.2, name="Lower Cantilever Shed",
    )
    m_high = add_profile_roof_to_project(
        prj, (5.5, 0.0, 5.4), u_axis, v_axis, shed_high_prof, 12.0,
        overhang_start=1.2, overhang_end=1.4, name="Upper Cantilever Shed",
    )
    _assert_valid_roof_model(m_low, expect_wall_part=True)
    _assert_valid_roof_model(m_high, expect_wall_part=True)
    assert len(prj.models) == 2

    # 3c. Butterfly profile extrusion
    bf_prof = butterfly_profile_2d(span=9.0, rise_left=1.8, rise_right=2.2, valley_t=0.45, overhang=0.7, thickness=0.24)
    bf_solid = extrude_roof_profile_solid(
        (0.0, 0.0, 5.0), u_axis, v_axis, bf_prof, depth=11.0, overhang_start=0.6, overhang_end=0.6,
    )
    assert bf_solid.is_closed() is True and bf_solid.volume() > 0.0
    assert float(bf_solid.bounds[0][1]) == pytest.approx(-0.6, abs=1e-4)
    assert float(bf_solid.bounds[1][1]) == pytest.approx(11.6, abs=1e-4)
    bf_model = build_profile_roof_model(
        (0.0, 0.0, 5.0), u_axis, v_axis, bf_prof, depth=11.0, overhang_start=0.6, overhang_end=0.6, name="Butterfly Roof",
    )
    _assert_valid_roof_model(bf_model, expect_wall_part=True)
    assert parse_manual_roof_source(bf_model.source) == {"mode": "extrude", "data": {}}


# =========================================================================== 4. Split Roof Face + Autofold + Single-Edge Eave Pull
def test_split_roof_face_autofold_and_extend_single_eave_edge():
    flat = roofs.build(RoofSpec("flat", overhang=0.3, thickness=0.25), RECT_POLY, eave=6.0)
    assert flat.solid.is_closed() is True
    orig_top_faces = sum(1 for f in range(len(flat.solid.faces)) if float(flat.solid.normal(f)[2]) > 0.5)
    flat_top_z = flat.top()

    # 4a. Split flat roof top face cleanly along center ridge line (x=0..12 at y=4)
    split_piece = split_roof_solid_by_line(flat, (-1.0, 4.0), (13.0, 4.0))
    assert split_piece.solid.is_closed() is True
    assert split_piece.solid.volume() == pytest.approx(flat.solid.volume(), rel=1e-4)
    new_top_faces = sum(1 for f in range(len(split_piece.solid.faces)) if float(split_piece.solid.normal(f)[2]) > 0.5)
    assert new_top_faces >= orig_top_faces + 1

    # Follow with SketchUp Autofold ridge lift -> watertight pitched roof with increased top Z
    pitched = roof_complex.autofold_lift_edge(split_piece, (0.0, 4.0), (12.0, 4.0), dz=2.4)
    assert pitched.solid.is_closed() is True
    assert pitched.solid.volume() > flat.solid.volume()
    assert pitched.top() == pytest.approx(flat_top_z + 2.4, abs=0.15)
    assert len(_sloped_normals(pitched.solid)) >= 2

    # 4b. Single-edge eave pull extends ONLY the chosen eave edge outward along its sloped plane
    gable = roofs.build(RoofSpec("gable", pitch=28.0, overhang=0.4), RECT_POLY, eave=6.0)
    edges = gable.eave_edges()
    assert len(edges) == 2  # North & South eaves on a rectangular gable roof

    # Pull edge 0 outward by +1.2 m and verify ONLY that eave extends (opposite eave stays fixed)
    p, q, out = edges[0]
    out2 = np.asarray(out, float)[:2]
    out2 = out2 / float(np.hypot(out2[0], out2[1]))
    before_max_proj = float((gable.solid.vertices[:, :2] @ out2).max())
    before_min_proj = float((gable.solid.vertices[:, :2] @ out2).min())

    extended = extend_roof_eave_edge(gable, 0, 1.2)
    assert extended.solid.is_closed() is True
    assert extended.solid.volume() > gable.solid.volume()
    after_max_proj = float((extended.solid.vertices[:, :2] @ out2).max())
    after_min_proj = float((extended.solid.vertices[:, :2] @ out2).min())
    assert after_max_proj == pytest.approx(before_max_proj + 1.2, abs=0.05)
    assert after_min_proj == pytest.approx(before_min_proj, abs=0.05)


# =========================================================================== 5. Offscreen MainWindow Integration & Undo
def test_mainwindow_manual_roof_chips_commands_commits_and_undo(qapp):
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt

    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        b = win.project.add_building(RECT_POLY, height=6.0, base_z=0.0)
        win.project.set_roof(b.id, RoofSpec("flat", overhang=0.3, thickness=0.25))
        win.project.build_3d()
        win._after_model_change()

        # Enter Roof mode and verify all 3 new manual sculpting chips are exposed
        win.set_mode("roof")
        chip_texts = win.roof_chips.texts()
        for expected in ("Draw Wing", "Extrude Profile", "Split Face"):
            assert expected in chip_texts, f"Missing manual Roof chip {expected!r}; got {chip_texts}"

        # CAD commands switch to Roof mode and select the right manual chip
        assert win.run_command("ROOFWING") is True
        assert win.click_mode == "roof" and win.roof_kind == "wing"
        assert win.roof_chips.lit_text() == "Draw Wing"
        assert win.roof_bar.wing_kind.objectName() == "ManualRoofKindCombo"

        assert win.run_command("MANUALROOF") is True
        assert win.click_mode == "roof" and win.roof_kind == "wing"

        assert win.run_command("ROOFEXTRUDE") is True
        assert win.click_mode == "roof" and win.roof_kind == "extrude"
        assert win.roof_chips.lit_text() == "Extrude Profile"

        assert win.run_command("ROOFSPLIT") is True
        assert win.click_mode == "roof" and win.roof_kind == "split"
        assert win.roof_chips.lit_text() == "Split Face"

        # 5a. Programmatic Draw Wing commit -> 1 undo step, Ctrl+Z undoes cleanly
        win.choose_roof_kind("wing")
        steps0 = len(win.project._undo)
        models0 = len(win.project.models)
        wing_model = win.commit_manual_roof_wing(
            [(0.0, 0.0), (8.0, 0.0), (8.0, 5.0), (0.0, 5.0)],
            kind="gable",
            eave_z=6.0,
            pitch_deg=30.0,
            overhang=0.45,
        )
        assert wing_model is not None
        _assert_valid_roof_model(wing_model, expect_wall_part=True)
        assert len(win.project.models) == models0 + 1
        assert len(win.project._undo) == steps0 + 1

        # 5b. Programmatic Extrude Profile commit -> 1 undo step
        win.choose_roof_kind("extrude")
        steps1 = len(win.project._undo)
        ext_model = win.commit_manual_roof_extrude(
            (0.0, 8.0),
            (6.0, 8.0),
            rise=1.8,
            depth=9.0,
            eave_z=5.5,
            profile_kind="shed",
            overhang=0.6,
        )
        assert ext_model is not None
        _assert_valid_roof_model(ext_model, expect_wall_part=True)
        assert len(win.project.models) == models0 + 2
        assert len(win.project._undo) == steps1 + 1

        # 5c. Programmatic Split Face commit -> 1 undo step
        win.choose_roof_kind("split")
        steps2 = len(win.project._undo)
        orig_faces = len(win.project.building(b.id).roof.solid.faces)
        assert win.commit_manual_roof_split(b.id, (-1.0, 4.0), (13.0, 4.0)) is True
        b_split = win.project.building(b.id)
        assert b_split.roof.solid.is_closed() is True
        assert len(b_split.roof.solid.faces) > orig_faces
        assert len(win.project._undo) == steps2 + 1

        # Undo via Ctrl+Z shortcut action / win.undo() cleanly reverts Split -> Extrude -> Wing
        undo_act = getattr(win, "undo_act", None)
        if undo_act is not None:
            assert undo_act.shortcut() == QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Undo)
            undo_act.trigger()
        else:
            win.undo()
        assert len(win.project.building(b.id).roof.solid.faces) == orig_faces

        win.undo()
        assert len(win.project.models) == models0 + 1

        win.undo()
        assert len(win.project.models) == models0
        assert len(win.project._undo) == steps0
    finally:
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()
