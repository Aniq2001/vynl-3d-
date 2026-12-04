"""Curves and ready shapes: arcs that carry on from the side before (Polygon + A), walls bent into an arc (Curve tool),
the Canva-like Shapes panel's footprints, and that none of them turn faces inside out or lose colours / textures."""
import math

import numpy as np
import pytest
from shapely.geometry import Point, box

from postterra_sketchmapper import cad, modeling
from postterra_sketchmapper.outlines import WALL, extrude_buildings
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import FaceError


def walls_face_outwards(buildings) -> bool:
    """Every wall triangle's normal points out of its building: a step along it leaves the footprint (into the
    street, or into a courtyard)."""
    bm = extrude_buildings(buildings)
    polys = {b.id: b.polygon for b in buildings}
    v, f = bm.vertices, bm.faces
    for i in np.flatnonzero(bm.kinds == WALL):
        a, b, c = v[f[i]]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n[:2]) < 1e-12:
            continue
        n = n / np.linalg.norm(n)
        mid = (a + b + c) / 3
        poly = polys[int(bm.building_ids[i])]
        if poly.contains(Point(*(mid[:2] + n[:2] * 0.05))) or not poly.buffer(1e-6).contains(
                Point(*(mid[:2] - n[:2] * 0.05))):
            return False
    return True


# ---------------------------------------------------------------- arcs
def test_a_tangent_arc_carries_on_from_the_side_before():
    pts, out_dir, r = modeling.tangent_arc((0, 0), (1, 0), (4, 4), per_turn=24)
    assert r == pytest.approx(4.0)  # a quarter circle about (0, 4)
    assert pts[-1] == pytest.approx((4, 4)) and out_dir == pytest.approx((0, 1))
    assert np.linalg.norm(pts - (0, 4), axis=1) == pytest.approx(np.full(len(pts), 4.0))
    assert len(pts) == 6  # a quarter of a 24-sided circle
    right, _d, _r = modeling.tangent_arc((0, 0), (1, 0), (4, -4))  # turns right just as well
    assert (right[:, 1] <= 1e-9).all() and right[-1] == pytest.approx((4, -4))


def test_a_tangent_arc_straight_ahead_is_a_straight_side():
    pts, out_dir, r = modeling.tangent_arc((0, 0), (1, 0), (5, 0))
    assert math.isinf(r) and pts == pytest.approx(np.array([[5.0, 0.0]])) and out_dir == pytest.approx((1, 0))


def test_a_bulge_arc_stands_the_right_height_off_the_wall():
    mid = modeling.bulge_arc((0, 0), (10, 0), 2.0, (0, 1), per_turn=96)
    assert mid[:, 1].max() == pytest.approx(2.0, abs=1e-3) and (mid[:, 1] > 0).all()
    away = modeling.bulge_arc((0, 0), (10, 0), -2.0, (0, 1))
    assert (away[:, 1] < 0).all()
    assert len(modeling.bulge_arc((0, 0), (10, 0), 0.0, (0, 1))) == 0


# ---------------------------------------------------------------- bending a wall
def test_bending_a_wall_out_and_in():
    b = box(0, 0, 10, 6)
    ring, edge = modeling.nearest_edge(b, (5, 6))
    out = modeling.bend_edge(b, ring, edge, 2.0, per_turn=48)
    r = (25 + 4) / 4  # the arc's radius: (L²/4 + s²) / 2s
    piece = r * r / 2 * (4 * math.atan(4 / 10) - math.sin(4 * math.atan(4 / 10)))
    assert out.area == pytest.approx(60 + piece, rel=0.01) and out.bounds[3] == pytest.approx(8.0, abs=0.01)
    inn = modeling.bend_edge(b, ring, edge, -2.0, per_turn=48)
    assert inn.area == pytest.approx(60 - piece, rel=0.01) and inn.bounds[3] == pytest.approx(6.0)
    assert out.exterior.is_ccw and inn.exterior.is_ccw


@pytest.mark.parametrize("bulge", [-5.9, -6.5, -9.0])
def test_a_bend_deeper_than_the_building_is_refused(bulge):
    b = box(0, 0, 10, 6)
    with pytest.raises(ValueError, match="bend it less"):
        modeling.bend_edge(b, *modeling.nearest_edge(b, (5, 6)), bulge)


# ---------------------------------------------------------------- ready shapes
@pytest.mark.parametrize("key", [k for k, _n, _g in modeling.SHAPES])
def test_every_ready_shape_is_a_clean_footprint_of_the_asked_size(key):
    poly = modeling.preset_shape(key, size=20.0, turn_deg=0.0, centre=(100.0, 50.0))
    x0, y0, x1, y1 = poly.bounds
    assert poly.is_valid and poly.area > 50
    assert max(x1 - x0, y1 - y0) == pytest.approx(20.0)
    assert (x0 + x1) / 2 == pytest.approx(100.0) and (y0 + y1) / 2 == pytest.approx(50.0)
    assert poly.exterior.is_ccw and all(not r.is_ccw for r in poly.interiors)
    turned = modeling.preset_shape(key, size=20.0, turn_deg=30.0)
    assert turned.area == pytest.approx(poly.area)


def test_shapes_with_courtyards_and_names():
    assert len(modeling.preset_shape("ring").interiors) == 1
    assert len(modeling.preset_shape("courtyard").interiors) == 1
    assert modeling.SHAPE_NAMES["lshape"] == "L shape"
    assert len({g for _k, _n, g in modeling.SHAPES}) == 3
    with pytest.raises(ValueError):
        modeling.preset_shape("teapot")
    with pytest.raises(ValueError):
        modeling.preset_shape("star", size=0)


def test_no_shape_or_bent_wall_has_reversed_faces():
    prj = Project()
    prj.new_scene()
    for i, (key, _n, _g) in enumerate(modeling.SHAPES):
        prj.add_building(modeling.preset_shape(key, 12.0, 15.0 * i, (i * 30.0, 0.0)), 6.0)
    blk = prj.add_building(box(0, 60, 12, 68), 5.0)
    prj.curve_wall(blk.id, *modeling.nearest_edge(blk.polygon, (6, 68)), 3.0)
    dent = prj.add_building(box(30, 60, 42, 68), 5.0)
    prj.curve_wall(dent.id, *modeling.nearest_edge(dent.polygon, (36, 60)), -2.0)
    assert walls_face_outwards(prj.buildings)


# ---------------------------------------------------------------- the Curve tool in the project
def test_curving_a_wall_keeps_the_building_its_colours_and_textures_and_undoes():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12, 8), 4.0)
    img = np.full((8, 8, 3), 180, np.uint8)
    prj.set_surface_texture("walls", img, 2.0, name="Brick", building_ids=[b.id])
    prj.set_surface_texture("roof", img, 3.0, name="Tiles", building_ids=[b.id])
    before = dict(prj.building_textures[b.id])
    undo_depth = len(prj._undo)
    nb = prj.curve_wall(b.id, *modeling.nearest_edge(b.polygon, (12, 4)), 2.5, per_turn=24)
    assert nb.id == b.id and nb.polygon.area > 96 and nb.polygon.bounds[2] == pytest.approx(14.5)
    assert nb.height == pytest.approx(4.0)
    assert prj.building_textures[b.id] == before  # the same Brick and Tiles, at the same tile sizes
    assert len(prj._undo) == undo_depth + 1  # one undo step
    prj.undo()
    assert prj.building(b.id).polygon.area == pytest.approx(96.0)
    assert prj.building_textures[b.id] == before


def test_curve_refuses_shaped_buildings_and_impossible_bends_before_changing_anything():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    depth = len(prj._undo)
    with pytest.raises(ValueError):
        prj.curve_wall(b.id, *modeling.nearest_edge(b.polygon, (5, 6)), -8.0)
    assert len(prj._undo) == depth and prj.building(b.id).polygon.area == pytest.approx(60.0)
    prj.push_pull_face(b.id, (5, 3, 4), (0, 0, 1), 1.0)  # a face edit makes it a shaped building
    with pytest.raises(FaceError, match="plain blocks"):
        prj.curve_wall(b.id, *modeling.nearest_edge(prj.building(b.id).polygon, (5, 6)), 1.0)


def test_curve_and_shapes_commands():
    assert cad.resolve_command("cv").name == "curve"
    assert cad.resolve_command("arc").name == "curve"
    assert cad.resolve_command("shp").name == "shapes"


# ---------------------------------------------------------------- soft corners (no line at every short side of a curve)
def test_corner_turns_and_soft_runs():
    sq = np.asarray(box(0, 0, 4, 4).exterior.coords)
    assert modeling.corner_turns(sq) == pytest.approx([90, 90, 90, 90])
    assert modeling.hard_corners(sq).all() and len(modeling.edge_runs(sq)) == 4
    circle = np.asarray(modeling.regular_polygon((0, 0), 5, 24).exterior.coords)
    assert not modeling.hard_corners(circle).any()  # 15° folds: soft
    assert modeling.edge_runs(circle) == [list(range(24))]
    bowed = modeling.preset_shape("bowed", 10, per_turn=24)
    ring = np.asarray(bowed.exterior.coords)
    runs = modeling.edge_runs(ring)
    assert sorted(len(r) for r in runs)[:3] == [1, 1, 1] and len(runs) == 4  # three straight walls and one curve
    assert sum(len(r) for r in runs) == len(ring) - 1
