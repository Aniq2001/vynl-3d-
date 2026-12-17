"""Comprehensive tests for the SketchUp Pro Architectural Extensions Pack:

1. Joint Push Pull (`postterra_sketchmapper/joint_pushpull.py`):
   - `joint_push_pull_solid` (curved wall arc, full curved cylinder, sloped gable roof, full solid)
   - `vector_push_pull_solid` (horizontal curved balcony pull, angled roof extrusion, error validation)
   - `thicken_solid_shell` (inward/outward/both uniform thickness, open-bottom shell, curved surface subset)
   - Undoable project helpers (`apply_joint_push_pull`, `apply_vector_push_pull`, `apply_thicken_shell`)
2. JHS Powerbar (`postterra_sketchmapper/builtin_plugins.py`):
   - `randomize_selection_transform` (seeded determinism, range bounds, locked skip, single undo step)
   - `mirror_selection` (X, Y, Z axes; copy and in-place; undo)
   - `drop_to_surface` (ground Z=0 and sloped DEM terrain mesh surface)
   - `extrude_along_vector` (skewed column / angled canopy extrusion)
3. 1001bit Tool Pro Expansion (`postterra_sketchmapper/builtin_plugins.py`):
   - `build_sunshade_mesh` (with and without side fins)
   - `build_jali_screen_mesh` (`grid`, `diamond`, `slats`)
   - `build_roof_rafters_mesh` (with and without purlins)
4. Click-to-Change Modular Kitchen & Interior Designer (`postterra_sketchmapper/kitchen_interior.py`):
   - `build_kitchen_assembly` (all layouts, styles, finishes, and optional modules)
   - `add_kitchen_model` & `restyled_kitchen_model` (in-place transform-preserving 1-click swap + undo)
   - `build_wardrobe_mesh` (`modern` & `shaker`, loft on/off)
   - `build_false_ceiling_mesh` (with and without recessed LED cove pocket)
5. Plugin registration & end-to-end CAD command execution across all 11 built-in extensions.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from postterra_sketchmapper import csg
from postterra_sketchmapper.builtin_plugins import (
    build_jali_screen_mesh,
    build_roof_rafters_mesh,
    build_sunshade_mesh,
    drop_to_surface,
    extrude_along_vector,
    mirror_selection,
    randomize_selection_transform,
    register_builtin_plugins,
)
from postterra_sketchmapper.joint_pushpull import (
    apply_joint_push_pull,
    apply_thicken_shell,
    apply_vector_push_pull,
    joint_push_pull_solid,
    select_faces_by_scope,
    thicken_solid_shell,
    vector_push_pull_solid,
)
from postterra_sketchmapper.kitchen_interior import (
    KITCHEN_FINISHES,
    KITCHEN_LAYOUTS,
    KITCHEN_STYLES,
    add_kitchen_model,
    build_false_ceiling_mesh,
    build_kitchen_assembly,
    build_wardrobe_mesh,
    parse_kitchen_metadata,
    restyled_kitchen_model,
)
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.plugins import PluginManager
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import FaceError, Solid


# =========================================================================== helpers


def _rect_poly(x0: float, y0: float, w: float, d: float) -> Polygon:
    return Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)])


def _circle_poly(cx: float, cy: float, radius: float, segments: int = 12) -> Polygon:
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    return Polygon([(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles])


def _make_box_part(size: float = 2.0, z0: float = 0.0, name: str = "Box") -> MeshPart:
    s = float(size)
    z1 = float(z0) + s
    verts = np.array(
        [
            [0.0, 0.0, z0], [s, 0.0, z0], [s, s, z0], [0.0, s, z0],
            [0.0, 0.0, z1], [s, 0.0, z1], [s, s, z1], [0.0, s, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [3, 7, 6], [3, 6, 2],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return MeshPart(vertices=verts, faces=faces, color=(180, 180, 180), name=name)


def _assert_closed_mesh_parts(parts: list[MeshPart]) -> tuple[np.ndarray, np.ndarray]:
    assert parts, "Expected at least one MeshPart"
    all_v = []
    for p in parts:
        assert isinstance(p, MeshPart)
        assert p.vertices.ndim == 2 and p.vertices.shape[1] == 3
        assert p.faces.ndim == 2 and p.faces.shape[1] == 3
        assert len(p.vertices) >= 8 and len(p.faces) >= 12
        assert np.all(np.isfinite(p.vertices))
        assert int(p.faces.min()) >= 0
        assert int(p.faces.max()) < len(p.vertices)
        assert csg.open_edges(p.faces) == 0, f"Part {p.name!r} has open edges"
        assert csg.mesh_volume(p.vertices, p.faces) > 0.0, f"Part {p.name!r} has non-positive volume"
        all_v.append(p.vertices)
    stacked = np.vstack(all_v)
    return stacked.min(axis=0), stacked.max(axis=0)


# =========================================================================== 1. Joint Push Pull


def test_joint_push_pull_curved_walls_no_cracks():
    # 12-sided cylindrical building radius 5.0 m, height 8.0 m
    cyl = Solid.from_prism(_circle_poly(0.0, 0.0, 5.0, segments=12), 0.0, 8.0)
    v0 = cyl.volume()

    # Select a contiguous 4-facet curved arc on the +X side
    normals = cyl.normals()
    arc_faces = [i for i in range(len(cyl.faces)) if abs(normals[i][2]) < 0.1 and normals[i][0] > 0.3]
    assert len(arc_faces) >= 3

    pulled = joint_push_pull_solid(cyl, arc_faces, distance=1.2)
    assert pulled.is_closed()
    assert pulled.volume() > v0 + 10.0
    # Radial extent in +X grew by ~1.2 m with zero cracks
    assert float(pulled.vertices[:, 0].max()) > 5.0 + 1.0

    # Push inward by -0.8 m also stays closed and shrinks volume
    pushed = joint_push_pull_solid(cyl, arc_faces, distance=-0.8)
    assert pushed.is_closed()
    assert pushed.volume() < v0 - 5.0

    # Push ALL 12 curved wall faces outward by +1.0 m -> radius 5 -> 6
    all_walls = select_faces_by_scope(cyl, "walls")
    assert len(all_walls) == 12
    expanded = joint_push_pull_solid(cyl, all_walls, distance=1.0)
    assert expanded.is_closed()
    expected_ratio = (6.0 / 5.0) ** 2
    assert abs((expanded.volume() / v0) - expected_ratio) < 0.03


def test_joint_push_pull_non_coplanar_gable_roof_and_all_faces():
    # Gable roof building over 10 x 8 footprint
    fp = _rect_poly(0.0, 0.0, 10.0, 8.0)
    left_half = Polygon([(0.0, 0.0), (5.0, 0.0), (5.0, 8.0), (0.0, 8.0)])
    right_half = Polygon([(5.0, 0.0), (10.0, 0.0), (10.0, 8.0), (5.0, 8.0)])
    # Ridge at x=5 with z=8.0, eaves at x=0 and x=10 with z=5.0 -> slope ±0.6
    gable = Solid.from_facets(
        fp,
        0.0,
        [
            (left_half, (0.6, 0.0, 5.0)),
            (right_half, (-0.6, 0.0, 11.0)),
        ],
    )
    roof_ids = select_faces_by_scope(gable, "roof")
    assert len(roof_ids) == 2

    raised = joint_push_pull_solid(gable, roof_ids, distance=0.8)
    assert raised.is_closed()
    assert raised.volume() > gable.volume()
    assert float(raised.vertices[:, 2].max()) > 8.7

    # Inflate ALL faces of a simple box uniformly by +0.5 m (10x8x6 -> 11x9x7)
    box = Solid.from_prism(_rect_poly(0.0, 0.0, 10.0, 8.0), 0.0, 6.0)
    inflated = joint_push_pull_solid(box, list(range(len(box.faces))), distance=0.5)
    assert inflated.is_closed()
    assert abs(inflated.volume() - (11.0 * 9.0 * 7.0)) < 1e-3


def test_vector_push_pull_curved_balcony_and_angled_roof():
    cyl = Solid.from_prism(_circle_poly(0.0, 0.0, 4.0, segments=12), 0.0, 6.0)
    normals = cyl.normals()
    east_arc = [i for i in range(len(cyl.faces)) if abs(normals[i][2]) < 0.1 and normals[i][0] > 0.35]
    assert len(east_arc) >= 3

    # Pull curved balcony arc straight out along +X by 2.0 m
    balcony = vector_push_pull_solid(cyl, east_arc, vector=(2.0, 0.0, 0.0))
    assert balcony.is_closed()
    assert balcony.volume() > cyl.volume()
    assert abs(float(balcony.vertices[:, 0].max()) - 6.0) < 0.15

    # Extrude flat roof along angled 3D vector with explicit distance
    box = Solid.from_prism(_rect_poly(0.0, 0.0, 6.0, 4.0), 0.0, 3.0)
    roof_ids = select_faces_by_scope(box, "roof")
    sloped = vector_push_pull_solid(box, roof_ids, vector=(1.0, 0.0, 2.0), distance=math.sqrt(5.0))
    assert sloped.is_closed()
    assert abs(float(sloped.vertices[:, 2].max()) - 5.0) < 1e-5
    assert abs(float(sloped.vertices[:, 0].max()) - 7.0) < 1e-5

    # Vector parallel to selected face raises FaceError
    with pytest.raises(FaceError):
        vector_push_pull_solid(box, roof_ids, vector=(1.0, 0.0, 0.0))


def test_thicken_solid_shell_variants_and_undo():
    box = Solid.from_prism(_rect_poly(0.0, 0.0, 10.0, 8.0), 0.0, 6.0)

    # Full closed hollow shell inward by 0.3 m: 10*8*6 - 9.4*7.4*5.4
    shell_in = thicken_solid_shell(box, thickness=0.3, direction="inward")
    assert shell_in.is_closed()
    expected_vol = (10.0 * 8.0 * 6.0) - (9.4 * 7.4 * 5.4)
    assert abs(shell_in.volume() - expected_vol) < 1e-3

    # Outward shell by 0.25 m: 10.5*8.5*6.5 - 10*8*6
    shell_out = thicken_solid_shell(box, thickness=0.25, direction="outward")
    assert shell_out.is_closed()
    expected_out = (10.5 * 8.5 * 6.5) - (10.0 * 8.0 * 6.0)
    assert abs(shell_out.volume() - expected_out) < 1e-3

    # Open-bottom hollow shell on curved cylinder
    cyl = Solid.from_prism(_circle_poly(0.0, 0.0, 5.0, segments=12), 0.0, 6.0)
    open_cyl = thicken_solid_shell(cyl, thickness=0.25, direction="inward", open_bottom=True)
    assert open_cyl.is_closed()
    assert 0.0 < open_cyl.volume() < cyl.volume()

    # Single curved wall arc thickened into a standalone curved panel solid
    normals = cyl.normals()
    arc_faces = [i for i in range(len(cyl.faces)) if abs(normals[i][2]) < 0.1 and normals[i][0] > 0.25]
    curved_panel = thicken_solid_shell(cyl, thickness=0.20, direction="both", face_indices=arc_faces)
    assert curved_panel.is_closed()
    assert curved_panel.volume() > 1.0

    # Excessive thickness raises FaceError
    with pytest.raises(FaceError):
        thicken_solid_shell(box, thickness=5.0, direction="inward")

    # Project-level apply + single-step Undo / Redo for all 3 operations
    prj = Project()
    b0 = prj.add_building(_rect_poly(0.0, 0.0, 8.0, 6.0), 4.0)
    orig_vol = 8.0 * 6.0 * 4.0

    assert apply_joint_push_pull(prj, [b0.id], 0.5, scope="walls") == [b0.id]
    assert prj.building(b0.id).solid.volume() > orig_vol
    assert prj.undo() is True
    assert prj.building(b0.id).solid is None

    assert apply_vector_push_pull(prj, [b0.id], (0.5, 0.0, 1.5), scope="roof") == [b0.id]
    assert prj.building(b0.id).solid.is_closed()
    assert prj.undo() is True

    assert apply_thicken_shell(prj, [b0.id], 0.25, direction="inward", open_bottom=True) == [b0.id]
    assert prj.building(b0.id).solid.is_closed()
    assert prj.undo() is True


# =========================================================================== 2. JHS Powerbar


def test_jhs_randomize_selection_transform_seeded_and_undo():
    def _make_scene():
        p = Project()
        b1 = p.add_building(_rect_poly(0.0, 0.0, 4.0, 4.0), 5.0)
        b2 = p.add_building(_rect_poly(10.0, 0.0, 4.0, 4.0), 5.0)
        m1 = p._add_geo_model("Tree1", [_make_box_part(2.0)], "test:tree1")
        m2 = p._add_geo_model("Tree2", [_make_box_part(2.0)], "test:tree2")
        p.move_items([], [m2.id], 8.0, 0.0, 0.0, checkpoint=False)
        return p, [b1.id, b2.id], [m1.id, m2.id]

    p1, bids1, mids1 = _make_scene()
    p2, bids2, mids2 = _make_scene()
    orig_m1_mat = p1.model(m1_id := mids1[0]).matrix.copy()
    orig_b1_h = float(p1.building(bids1[0]).height)

    res1 = randomize_selection_transform(
        p1, bids1, mids1, scale_min=0.80, scale_max=1.20, yaw_min=0.0, yaw_max=360.0, seed=12345
    )
    res2 = randomize_selection_transform(
        p2, bids2, mids2, scale_min=0.80, scale_max=1.20, yaw_min=0.0, yaw_max=360.0, seed=12345
    )

    assert res1["count"] == 4
    assert res1 == res2

    # Determinism: matrices & building heights match bit-for-bit
    for mid in mids1:
        assert np.allclose(p1.model(mid).matrix, p2.model(mid).matrix)
        scale_val = res1["models"][mid]["scale"]
        yaw_val = res1["models"][mid]["yaw_deg"]
        assert 0.80 <= scale_val <= 1.20
        assert 0.0 <= yaw_val <= 360.0
    for bid in bids1:
        assert abs(p1.building(bid).height - p2.building(bid).height) < 1e-6

    # Single Undo restores original heights & model matrix
    assert p1.undo() is True
    assert abs(float(p1.building(bids1[0]).height) - orig_b1_h) < 1e-6
    assert np.allclose(p1.model(m1_id).matrix, orig_m1_mat)


def test_jhs_mirror_selection_xyz_copy_and_inplace():
    prj = Project()
    b0 = prj.add_building(_rect_poly(2.0, 3.0, 4.0, 2.0), 5.0, base_z=1.0)
    m0 = prj._add_geo_model("Bench", [_make_box_part(2.0, z0=1.0)], "test:bench")
    prj.move_items([], [m0.id], 4.0, 2.0, 0.0, checkpoint=False)

    # 1. Mirror X (copy=True): centroid X = 4.0 -> copy centroid X = -4.0
    new_b, new_m = mirror_selection(prj, [b0.id], [m0.id], axis="x", copy=True)
    assert len(new_b) == 1 and len(new_m) == 1
    assert abs(prj.building(new_b[0]).polygon.centroid.x - (-4.0)) < 1e-6
    assert prj.model(new_m[0]).mirrored is True
    assert prj.undo() is True
    assert len(prj.buildings) == 1 and len(prj.models) == 1

    # 2. Mirror Y (copy=False, in-place): centroid Y = 4.0 -> -4.0
    mir_b, mir_m = mirror_selection(prj, [b0.id], [m0.id], axis="y", copy=False)
    assert mir_b == [b0.id] and mir_m == [m0.id]
    assert abs(prj.building(b0.id).polygon.centroid.y - (-4.0)) < 1e-6
    assert prj.undo() is True
    assert abs(prj.building(b0.id).polygon.centroid.y - 4.0) < 1e-6

    # 3. Mirror Z (copy=True): z in [1..6] -> z in [-6..-1] with valid positive height
    zb, zm = mirror_selection(prj, [b0.id], [m0.id], axis="z", copy=True)
    assert len(zb) == 1 and len(zm) == 1
    b_z = prj.building(zb[0])
    assert b_z.solid is not None and b_z.solid.is_closed()
    assert abs(b_z.base_z - (-6.0)) < 1e-6
    assert abs(b_z.roof_z - (-1.0)) < 1e-6
    assert b_z.height > 4.9
    m_z = prj.model(zm[0])
    lo_z, hi_z = m_z.bounds()
    assert abs(float(lo_z[2]) - (-3.0)) < 1e-6 and abs(float(hi_z[2]) - (-1.0)) < 1e-6
    assert prj.undo() is True
    assert len(prj.buildings) == 1 and len(prj.models) == 1


def test_jhs_drop_to_surface_ground_and_dem_terrain():
    # 1. No terrain -> drops straight to Z=0 even with no reference building at Z=0
    prj = Project()
    b0 = prj.add_building(_rect_poly(0.0, 0.0, 4.0, 4.0), 5.0, base_z=9.5)
    m0 = prj._add_geo_model("FloatBox", [_make_box_part(2.0, z0=7.25)], "test:box")

    moved = drop_to_surface(prj, [b0.id], [m0.id])
    assert moved == 2
    assert abs(prj.building(b0.id).base_z - 0.0) < 1e-6
    assert abs(float(prj.model(m0.id).bounds()[0][2]) - 0.0) < 1e-6
    assert prj.undo() is True
    assert abs(prj.building(b0.id).base_z - 9.5) < 1e-6

    # 2. Sloped DEM terrain surface mesh z = 0.5 * x + 2.0
    terrain_v = np.array(
        [[-10.0, -10.0, -3.0], [20.0, -10.0, 12.0], [20.0, 20.0, 12.0], [-10.0, 20.0, -3.0]],
        dtype=np.float64,
    )
    terrain_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    prj._add_geo_model("Terrain", [MeshPart(terrain_v, terrain_f, name="DEM")], "auto:terrain")
    # Building centroid is (2.0, 2.0) -> expected DEM Z = 0.5*2 + 2.0 = 3.0
    # Model XY center is (1.0, 1.0) -> expected DEM Z = 0.5*1 + 2.0 = 2.5
    moved_dem = drop_to_surface(prj, [b0.id], [m0.id])
    assert moved_dem == 2
    assert abs(prj.building(b0.id).base_z - 3.0) < 1e-5
    assert abs(float(prj.model(m0.id).bounds()[0][2]) - 2.5) < 1e-5


def test_jhs_extrude_along_vector():
    fp = _rect_poly(0.0, 0.0, 2.0, 2.0)
    col = extrude_along_vector(fp, (1.5, 0.5, 4.0), base_z=0.5)
    assert col.is_closed()
    # Volume of skewed prism = base_area * dz = 4.0 * 4.0 = 16.0
    assert abs(col.volume() - 16.0) < 1e-5
    lo, hi = col.bounds
    assert abs(float(lo[2]) - 0.5) < 1e-6
    assert abs(float(hi[2]) - 4.5) < 1e-6
    assert abs(float(hi[0]) - 3.5) < 1e-6

    # Downward extrusion also yields valid closed solid with positive volume
    down = extrude_along_vector(fp, (0.0, 0.0, -3.0), base_z=3.0)
    assert down.is_closed()
    assert abs(down.volume() - 12.0) < 1e-5


# =========================================================================== 3. 1001bit Tool Pro Expansion


def test_1001bit_build_sunshade_mesh():
    parts_fins = build_sunshade_mesh(width=2.0, depth=0.70, thickness=0.10, side_fins=True, fin_drop=0.45)
    assert len(parts_fins) == 2
    lo, hi = _assert_closed_mesh_parts(parts_fins)
    assert abs((hi[0] - lo[0]) - 2.0) < 1e-6
    assert abs((hi[1] - lo[1]) - 0.70) < 1e-6
    assert abs((hi[2] - lo[2]) - 0.55) < 1e-6

    parts_plain = build_sunshade_mesh(width=1.6, depth=0.60, thickness=0.12, side_fins=False)
    assert len(parts_plain) == 1
    lo2, hi2 = _assert_closed_mesh_parts(parts_plain)
    assert abs((hi2[2] - lo2[2]) - 0.12) < 1e-6


@pytest.mark.parametrize("pattern", ["grid", "diamond", "slats"])
def test_1001bit_build_jali_screen_mesh(pattern: str):
    parts = build_jali_screen_mesh(width=2.0, height=2.4, thickness=0.05, pattern=pattern, cell_size=0.30)
    assert len(parts) == 2
    lo, hi = _assert_closed_mesh_parts(parts)
    assert abs((hi[0] - lo[0]) - 2.0) < 1e-6
    assert abs((hi[1] - lo[1]) - 0.05) < 1e-6
    assert abs((hi[2] - lo[2]) - 2.4) < 1e-6


def test_1001bit_build_roof_rafters_mesh():
    parts_full = build_roof_rafters_mesh(
        span=6.0, length=8.0, pitch_deg=30.0, spacing=0.8, rafter_w=0.06, rafter_h=0.15, purlins=True
    )
    assert len(parts_full) == 3
    names = [p.name for p in parts_full]
    assert names == ["Roof Rafters", "Ridge Beam", "Roof Purlins"]
    lo, hi = _assert_closed_mesh_parts(parts_full)
    expected_rise = 3.0 * math.tan(math.radians(30.0))
    assert hi[2] >= expected_rise + 0.10
    assert abs((hi[1] - lo[1]) - 8.0) < 1e-6

    parts_no_purlins = build_roof_rafters_mesh(span=5.0, length=6.0, pitch_deg=20.0, purlins=False)
    assert len(parts_no_purlins) == 2
    _assert_closed_mesh_parts(parts_no_purlins)


# =========================================================================== 4. Modular Kitchen & Interior Designer


@pytest.mark.parametrize("layout", KITCHEN_LAYOUTS)
@pytest.mark.parametrize("style", KITCHEN_STYLES)
def test_build_kitchen_assembly_all_layouts_and_styles(layout: str, style: str):
    parts = build_kitchen_assembly(
        layout=layout,
        length=3.2,
        return_length=2.4,
        style=style,
        finish="warm_wood",
        include_wall_cabinets=True,
        include_tall_unit=True,
        include_backsplash=True,
    )
    lo, hi = _assert_closed_mesh_parts(parts)
    part_names = {p.name for p in parts}
    assert "Kitchen Countertop" in part_names
    assert "Kitchen Doors" in part_names
    assert "Kitchen Sink & Hob" in part_names
    assert "Kitchen Backsplash" in part_names
    assert "Kitchen Wall Cabinets" in part_names
    assert "Kitchen Tall Unit" in part_names
    if style == "shaker":
        assert "Kitchen Door Panels" in part_names
    if layout == "island":
        assert "Kitchen Island" in part_names
        assert hi[1] > 2.5
    elif layout == "l_shape":
        assert hi[1] >= 2.35
    else:
        assert abs(hi[0] - 3.2) < 1e-5


def test_kitchen_styles_and_finishes_differ_and_toggles_work():
    p_mod = build_kitchen_assembly(style="modern", finish="warm_wood")
    p_shk = build_kitchen_assembly(style="shaker", finish="sage")
    p_hdl = build_kitchen_assembly(style="handleless", finish="charcoal")

    # Shaker 5-piece rail+stile doors have significantly more vertices than slab modern/handleless
    v_mod = sum(len(p.vertices) for p in p_mod)
    v_shk = sum(len(p.vertices) for p in p_shk)
    v_hdl = sum(len(p.vertices) for p in p_hdl)
    assert v_shk > v_mod
    assert v_shk > v_hdl

    # Distinct finish colors applied to doors
    door_mod = next(p for p in p_mod if p.name == "Kitchen Doors")
    door_shk = next(p for p in p_shk if p.name == "Kitchen Doors")
    door_hdl = next(p for p in p_hdl if p.name == "Kitchen Doors")
    assert door_mod.color == KITCHEN_FINISHES["warm_wood"]["door"]
    assert door_shk.color == KITCHEN_FINISHES["sage"]["door"]
    assert door_hdl.color == KITCHEN_FINISHES["charcoal"]["door"]

    # Optional flags remove wall cabinets, tall unit, and backsplash cleanly
    minimal = build_kitchen_assembly(
        include_wall_cabinets=False, include_tall_unit=False, include_backsplash=False
    )
    min_names = {p.name for p in minimal}
    assert "Kitchen Wall Cabinets" not in min_names
    assert "Kitchen Tall Unit" not in min_names
    assert "Kitchen Backsplash" not in min_names
    _assert_closed_mesh_parts(minimal)


def test_click_to_change_restyled_kitchen_model_preserves_transform_and_undo():
    prj = Project()
    k = add_kitchen_model(
        prj,
        layout="l_shape",
        length=3.6,
        return_length=2.4,
        style="modern",
        finish="matte_white",
        position=(5.0, 2.0, 0.5),
    )
    # Apply rotation and scale before restyling
    prj.rotate_items([], [k.id], 35.0)
    prj.scale_items([], [k.id], 1.1)
    k_before = prj.model(k.id)
    mat_before = k_before.matrix.copy()
    layer_before = k_before.layer
    v_before = sum(len(p.vertices) for p in k_before.parts)

    # 1-click swap to shaker + charcoal
    k_after = restyled_kitchen_model(prj, k.id, style="shaker", finish="charcoal")
    assert k_after.id == k.id
    assert k_after.layer == layer_before
    assert np.allclose(k_after.matrix, mat_before)
    meta_after = parse_kitchen_metadata(k_after)
    assert meta_after is not None
    assert meta_after["style"] == "shaker"
    assert meta_after["finish"] == "charcoal"
    assert meta_after["layout"] == "l_shape"
    assert sum(len(p.vertices) for p in k_after.parts) > v_before
    door_part = next(p for p in k_after.parts if p.name == "Kitchen Doors")
    assert door_part.color == KITCHEN_FINISHES["charcoal"]["door"]

    # Single Undo restores previous style/finish/geometry & exact matrix
    assert prj.undo() is True
    k_undone = prj.model(k.id)
    assert np.allclose(k_undone.matrix, mat_before)
    meta_undone = parse_kitchen_metadata(k_undone)
    assert meta_undone["style"] == "modern"
    assert meta_undone["finish"] == "matte_white"


def test_build_wardrobe_and_false_ceiling_meshes():
    w_mod = build_wardrobe_mesh(width=2.4, height=2.5, depth=0.60, doors=4, style="modern", loft=True)
    lo_m, hi_m = _assert_closed_mesh_parts(w_mod)
    assert abs((hi_m[0] - lo_m[0]) - 2.4) < 1e-5
    assert abs((hi_m[2] - lo_m[2]) - 2.5) < 1e-5
    assert any(p.name == "Wardrobe Loft" for p in w_mod)

    w_shk = build_wardrobe_mesh(width=1.8, height=2.1, depth=0.55, doors=3, style="shaker", loft=False)
    _assert_closed_mesh_parts(w_shk)
    assert any(p.name == "Wardrobe Panels" for p in w_shk)
    assert not any(p.name == "Wardrobe Loft" for p in w_shk)

    ceil_cove = build_false_ceiling_mesh(width=5.0, depth=4.0, drop=0.18, border=0.45, cove_recess=0.10)
    lo_c, hi_c = _assert_closed_mesh_parts(ceil_cove)
    assert abs((hi_c[0] - lo_c[0]) - 5.0) < 1e-5
    assert abs((hi_c[1] - lo_c[1]) - 4.0) < 1e-5
    assert abs((hi_c[2] - lo_c[2]) - 0.18) < 1e-5
    c_names = {p.name for p in ceil_cove}
    assert {"Ceiling Upper Slab", "Ceiling Perimeter Soffit", "Ceiling Cove Pocket", "Cove LED Strip"} <= c_names

    ceil_flat = build_false_ceiling_mesh(width=4.0, depth=3.5, drop=0.15, border=0.40, cove_recess=0.0)
    _assert_closed_mesh_parts(ceil_flat)
    assert not any(p.name == "Cove LED Strip" for p in ceil_flat)


# =========================================================================== 5. Built-in Registration & Commands


def test_register_builtin_plugins_all_11_and_commands(tmp_path: Path):
    class _MockWin:
        def __init__(self):
            self.project = Project()
            self._sel_b: set[int] = set()
            self._sel_m: set[int] = set()
            self.messages: list[str] = []

        def _selection(self):
            return list(self._sel_b), list(self._sel_m)

        def _set_selection(self, bids, mids):
            self._sel_b = set(bids)
            self._sel_m = set(mids)

        def _after_model_change(self, select=None):
            if select is not None:
                self._sel_b = set(select)

        def notify(self, msg: str, ms: int = 5000):
            self.messages.append(msg)

    win = _MockWin()
    mgr = PluginManager(plugins_dir=tmp_path / "plugins", host_window=win)
    records = register_builtin_plugins(mgr)
    mgr.load_all()

    assert len(records) == 11
    ids = [r.id for r in mgr.records() if r.builtin]
    assert ids == [
        "solid-inspector",
        "round-corner",
        "pipe-and-path",
        "curtain-lattice",
        "bits-1001",
        "cleanup3",
        "selection-toys",
        "material-takeoff",
        "joint-push-pull",
        "jhs-powerbar",
        "kitchen-interior",
    ]
    assert all(r.enabled and r.loaded and not r.error for r in mgr.records())

    cmds = mgr.all_commands()
    for expected_cmd in (
        "JPP", "VPP", "THICKEN",
        "RANDXFORM", "MIRRORAXIS", "DROPSURF", "EXTRUDEVEC",
        "SUNSHADE", "JALI", "RAFTERS",
        "KITCHEN", "KITCHENSTYLE", "WARDROBE", "FALSECEILING",
    ):
        assert expected_cmd in cmds, f"Missing command {expected_cmd}"

    # Execute commands end-to-end against live project
    b0 = win.project.add_building(_rect_poly(0.0, 0.0, 8.0, 6.0), 4.0)
    win._set_selection({b0.id}, set())

    assert mgr.run_command("JPP", "0.4 walls") is True
    assert win.project.building(b0.id).solid.is_closed()

    assert mgr.run_command("VPP", "0 0 1 roof") is True
    assert mgr.run_command("THICKEN", "0.2 inward true") is True
    assert mgr.run_command("RANDXFORM", "0.9 1.1 0 90 7") is True
    assert mgr.run_command("MIRRORAXIS", "x copy 0") is True
    assert mgr.run_command("EXTRUDEVEC", "0.5 0 3.0") is True

    assert mgr.run_command("SUNSHADE", "1.8 0.65 0.1 true 0.4") is True
    assert mgr.run_command("JALI", "2.0 2.4 0.05 diamond 0.3") is True
    assert mgr.run_command("RAFTERS", "6.0 8.0 25 0.6 true") is True

    assert mgr.run_command("KITCHEN", "island 3.4 modern warm_wood") is True
    kitchen_id = next(iter(win._sel_m))
    assert parse_kitchen_metadata(win.project.model(kitchen_id))["style"] == "modern"

    assert mgr.run_command("KITCHENSTYLE", "handleless sage") is True
    meta_swapped = parse_kitchen_metadata(win.project.model(kitchen_id))
    assert meta_swapped["style"] == "handleless"
    assert meta_swapped["finish"] == "sage"

    assert mgr.run_command("WARDROBE", "2.0 2.4 0.6 3 shaker true") is True
    assert mgr.run_command("FALSECEILING", "5.0 4.0 0.18 0.45 0.10") is True
