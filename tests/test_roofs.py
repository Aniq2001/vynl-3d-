"""Roofs as pieces of their own (roofs.py) and the closed solid between two piecewise-flat surfaces they are made
of (Solid.from_layers): every piece is closed and faces outwards."""
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import roofs
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import FaceError, Solid

W = box(0, 0, 10, 6)


def _ok(s):
    assert s.is_closed() and s.volume() > 0


# =========================================================================== Solid.from_layers
def test_from_layers_flat_slab():
    O = box(0, 0, 4, 2)
    s = Solid.from_layers(O, [(O, (0, 0, 3.0))], [(O, (0, 0, 2.8))])
    _ok(s)
    assert abs(s.volume() - 1.6) < 1e-6


def test_from_layers_bottom_step_makes_vertical_faces():
    O, F = box(0, 0, 6, 4), box(1, 1, 5, 3)
    ring = O.difference(F)
    s = Solid.from_layers(O, [(O, (0, 0, 3.0))], [(F, (0, 0, 2.0)), (ring, (0, 0, 2.5))])
    _ok(s)
    assert abs(s.volume() - (24 * 0.5 + 8 * 0.5)) < 1e-6
    west = [f for f in range(len(s.faces)) if s.normal(f)[0] < -0.99 and abs(s.centroid(f)[0] - 1.0) < 1e-6]
    assert west and all(2.0 - 1e-6 <= z <= 2.5 + 1e-6 for f in west for z in s.loop_points(f)[:, 2])


def test_from_layers_sloped_gable_slab():
    O = box(0, 0, 10, 6)
    south, north = box(0, 0, 10, 3), box(0, 3, 10, 6)
    top = [(south, (0, 0.5, 6.2)), (north, (0, -0.5, 9.2))]
    bottom = [(south, (0, 0.5, 6.0)), (north, (0, -0.5, 9.0))]
    _ok(Solid.from_layers(O, top, bottom))


def test_from_layers_refuses_inside_out():
    O = box(0, 0, 2, 2)
    with pytest.raises(FaceError, match="underside comes through its top"):
        Solid.from_layers(O, [(O, (0, 0, 1.0))], [(O, (0, 0, 2.0))])


# =========================================================================== roof types
@pytest.mark.parametrize("kind", roofs.KINDS)
def test_every_kind_is_closed_and_faces_out(kind):
    _ok(roofs.build(RoofSpec(kind), W, 6.0).solid)


def test_gable_rise_from_pitch_and_top():
    p = roofs.build(RoofSpec("gable", pitch=30, overhang=0), W, 6.0)
    assert p.spec.rise == pytest.approx(3 * math.tan(math.radians(30)))
    assert p.top() == pytest.approx(6.0 + p.spec.rise + 0.2 / math.cos(math.radians(30)), abs=1e-6)


def test_rise_sets_pitch():
    p = roofs.build(RoofSpec("gable", rise=3.0, overhang=0), W, 6.0)
    assert p.pitch_deg() == pytest.approx(45.0)


def test_shift_moves_the_ridge_across():
    p = roofs.build(RoofSpec("gable", shift=1.0, overhang=0), W, 6.0)
    c, along, across, L, Wd = p.axes()
    mid = p.ridge_line()[:, :2].mean(0)
    assert np.allclose(mid, c + 1.0 * across, atol=1e-6)


def test_turn_puts_the_ridge_across_the_short_side():
    r = roofs.build(RoofSpec("gable", turn=True, overhang=0), W, 6.0).ridge_line()
    d = r[-1, :2] - r[0, :2]
    assert abs(d[0]) < 1e-6 and abs(abs(d[1]) - 6.0) < 1e-6


def test_overhang_reaches_past_the_walls_and_sits_on_them():
    p = roofs.build(RoofSpec("gable", overhang=0.5), W, 6.0)
    lo, hi = p.solid.vertices[:, :2].min(0), p.solid.vertices[:, :2].max(0)
    assert (*lo, *hi) == pytest.approx((-0.5, -0.5, 10.5, 6.5), abs=1e-6)
    seat = [f for f in range(len(p.solid.faces)) if p.solid.normal(f)[2] < -0.999
            and np.allclose(p.solid.loop_points(f)[:, 2], 6.0)]
    assert sum(p.solid.area(f) for f in seat) == pytest.approx(60.0, abs=1e-6)


def test_flat_slab_thickness():
    p = roofs.build(RoofSpec("flat", thickness=0.3), W, 6.0)
    assert p.top() == pytest.approx(6.3) and p.spec.overhang == pytest.approx(0.3)


def test_gable_triangles_are_wall_kind_and_slopes_roof():
    p = roofs.build(RoofSpec("gable", overhang=0), W, 6.0)
    k, s = p.kinds(), p.solid
    ends = [f for f in range(len(s.faces)) if abs(s.normal(f)[0]) > 0.99 and s.area(f) > 1.0]
    assert ends and all(k[f] == WALL for f in ends)
    assert all(k[f] == ROOF for f in range(len(s.faces)) if s.normal(f)[2] > 0.3)


def test_parapet_forces_no_overhang_and_is_wall_coloured():
    p = roofs.build(RoofSpec("flat", parapet=1.0), W, 6.0)
    assert p.spec.overhang == 0.0 and p.top() == pytest.approx(6.0 + 0.2 + 1.0)
    outer = [f for f in range(len(p.solid.faces)) if abs(p.solid.normal(f)[2]) < 0.01
             and W.exterior.distance(Point(*p.solid.centroid(f)[:2])) < 1e-6]
    assert outer and all(p.kinds()[f] == WALL for f in outer)


def test_shift_past_the_walls_is_refused():
    with pytest.raises(FaceError, match="ridge can't go past the walls"):
        roofs.build(RoofSpec("gable", shift=3.0), W, 6.0)


def test_spire_piece():
    _ok(roofs.build(RoofSpec("spire", extra={"sides": 8, "height": 10.0}), box(0, 0, 6, 6), 9.0).solid)


def test_spec_and_piece_round_trip():
    p = roofs.build(RoofSpec("hip", shift=0.5, overhang=0.3), W, 6.0)
    q = roofs.RoofPiece.from_dict(p.to_dict())
    assert q.spec == p.spec and np.allclose(q.solid.vertices, p.solid.vertices) and q.eave == p.eave


def test_walls_top_of_a_block_and_of_a_stepped_solid():
    F, z = roofs.walls_top(None, W, 6.0)
    assert F.equals(W) and z == 6.0
    tower = box(5, 5, 15, 15)
    stepped = Solid.from_facets(box(0, 0, 20, 20), 0.0,
                                [(box(0, 0, 20, 20).difference(tower), (0, 0, 5.0)), (tower, (0, 0, 15.0))])
    F, z = roofs.walls_top(stepped, stepped.footprint(), 5.0)
    assert z == pytest.approx(15.0) and F.area == pytest.approx(100.0)


# Review Focus 1 and 2: odd footprints and tiny buildings come out closed, or are refused with a sentence
@pytest.mark.parametrize("fp", [Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]),
                                Point(0, 0).buffer(5, 12), box(0, 0, 20, 20).difference(box(8, 8, 12, 12))],
                         ids=["L", "round", "courtyard"])
@pytest.mark.parametrize("kind", roofs.KINDS)
def test_odd_footprints_closed_or_refused(fp, kind):
    try:
        _ok(roofs.build(RoofSpec(kind), fp, 6.0).solid)
    except FaceError as e:
        assert str(e).endswith(".") and len(str(e)) > 10


@pytest.mark.parametrize("kind", roofs.KINDS)
def test_tiny_building_closed_or_refused(kind):
    try:
        _ok(roofs.build(RoofSpec(kind, overhang=2.0, thickness=1.0), box(0, 0, 1.5, 1.0), 3.0).solid)
    except FaceError as e:
        assert str(e).endswith(".")


# =========================================================================== Draw: a roof from a ridge drawn by hand
def _slopes(p):
    return sum(1 for f in range(len(p.solid.faces)) if p.solid.normal(f)[2] > 0.3)


def test_drawn_peak_is_a_pyramid():
    p = roofs.build(RoofSpec("drawn", ridge=((4, 4, 9.0),), overhang=0), box(0, 0, 8, 8), 6.0)
    _ok(p.solid)
    assert _slopes(p) == 4


def test_drawn_ridge_inside_makes_hips():
    p = roofs.build(RoofSpec("drawn", ridge=((2, 3, 8.0), (8, 3, 8.0)), overhang=0), W, 6.0)
    _ok(p.solid)
    assert _slopes(p) == 4


def test_drawn_ridge_on_the_walls_makes_gables():
    p = roofs.build(RoofSpec("drawn", ridge=((0, 3, 8.0), (10, 3, 8.0)), overhang=0), W, 6.0)
    s, k = p.solid, p.kinds()
    _ok(s)
    assert _slopes(p) == 2
    assert sum(1 for f in range(len(s.faces)) if abs(s.normal(f)[0]) > 0.99 and k[f] == WALL and s.area(f) > 1) == 2


def test_drawn_l_ridge_on_an_l_house():
    L = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    p = roofs.build(RoofSpec("drawn", ridge=((10, 2, 8.0), (2, 2, 8.0), (2, 10, 8.0)), overhang=0.3), L, 6.0)
    _ok(p.solid)
    assert _slopes(p) == 4
    assert p.top() == pytest.approx(8.0 + 0.2 * math.sqrt(2), abs=1e-6)


def test_drawn_overhang_carries_the_slopes_out():
    p = roofs.build(RoofSpec("drawn", ridge=((0, 3, 8.0), (10, 3, 8.0)), overhang=0.5), W, 6.0)
    _ok(p.solid)
    lo = p.solid.vertices[:, :2].min(0)
    assert lo == pytest.approx((-0.5, -0.5), abs=1e-6)
    assert p.solid.vertices[:, 2].min() == pytest.approx(6.0 - 0.5 * 2 / 3, abs=1e-6)  # the eaves' soffit slopes on


@pytest.mark.parametrize("ridge", [((12, 3, 8.0),), ((1, 1, 8), (9, 5, 8), (9, 1, 8), (1, 5, 8))],
                         ids=["outside", "crossing"])
def test_bad_ridges_are_refused(ridge):
    with pytest.raises(FaceError, match="Draw the ridge inside the walls, without crossing itself"):
        roofs.build(RoofSpec("drawn", ridge=ridge), W, 6.0)


def test_ridge_points_snap_onto_a_wall():
    assert np.allclose(roofs.snap_ridge_point(W, (0.2, 3.0)), (0.0, 3.0))
    assert np.allclose(roofs.snap_ridge_point(W, (0.5, 3.0)), (0.5, 3.0))


# =========================================================================== lifting an old roof off, joining one back
from types import SimpleNamespace  # noqa: E402

from postterra_sketchmapper import designs as ds  # noqa: E402


def _clipped(poly, key, eave):  # a design roof's pieces kept inside *poly* (roof_facets reach 1 m past it)
    return [(p.intersection(poly), abc) for p, abc in ds.roof_facets(poly, key, {"pitch": 30}, eave)]


def test_split_a_design_gable():
    old = ds.roof_solid(W, "roof_gable", {"pitch": 30}, 0.0, 6.0)
    walls, roof, z = roofs.split_at(old)
    assert z == pytest.approx(6.0)
    _ok(walls)
    _ok(roof)
    assert walls.volume() == pytest.approx(360.0, abs=1e-6)
    assert walls.volume() + roof.volume() == pytest.approx(old.volume(), abs=1e-6)


def test_split_a_podium_with_a_gabled_tower_keeps_the_tower_walls():
    tower = box(5, 5, 15, 15)
    old = Solid.from_facets(box(0, 0, 20, 20), 0.0,
                            [(box(0, 0, 20, 20).difference(tower), (0, 0, 5.0))] + _clipped(tower, "roof_gable", 15.0))
    _ok(old)
    walls, roof, z = roofs.split_at(old)
    assert z == pytest.approx(15.0)
    _ok(walls)
    _ok(roof)
    assert np.allclose(roof.vertices[:, :2].min(0), (5, 5)) and np.allclose(roof.vertices[:, :2].max(0), (15, 15))
    assert walls.vertices[:, 2].max() == pytest.approx(15.0)


def test_split_refuses_walls_above_the_lowest_roof():
    old = Solid.from_facets(box(0, 0, 20, 10), 0.0, _clipped(box(0, 0, 10, 10), "roof_gable", 5.0)
                            + _clipped(box(10, 0, 20, 10), "roof_gable", 8.0))
    _ok(old)
    with pytest.raises(FaceError, match="walls above its lowest roof"):
        roofs.split_at(old)


@pytest.mark.parametrize("make", [lambda: Solid.from_prism(W, 0.0, 6.0),
                                  lambda: ds.roof_solid(W, "roof_parapet", {}, 0.0, 6.0)], ids=["block", "parapet"])
def test_nothing_to_lift_off_a_flat_top(make):
    old = make()
    walls, roof, z = roofs.split_at(old)
    assert roof is None and walls is old


def test_split_keeps_cut_zones_on_their_side():
    from postterra_sketchmapper.solid import CutZone
    old = ds.roof_solid(W, "roof_gable", {"pitch": 30}, 0.0, 6.0)
    door = CutZone(np.array([[4, 0, 0], [5, 0, 0], [5, 0, 2], [4, 0, 2]], float), np.array([0, -1.0, 0]), -0.3)
    gable = CutZone(np.array([[0, 2.5, 6.3], [0, 3.5, 6.3], [0, 3, 7.0]], float), np.array([-1.0, 0, 0]), -0.2)
    walls, roof, z = roofs.split_at(old.with_zones((door, gable)))
    assert walls.zones == (door,) and roof.zones == (gable,)


@pytest.mark.parametrize("overhang", [0.0, 0.4])
def test_joined_is_one_closed_building(overhang):
    walls = Solid.from_prism(W, 0.0, 6.0)
    p = roofs.build(RoofSpec("gable", overhang=overhang), W, 6.0)
    j = roofs.joined(walls, p.solid)
    _ok(j)
    assert j.volume() == pytest.approx(walls.volume() + p.solid.volume(), abs=1e-6)
    if overhang == 0.0:  # the gable end and the wall under it are one face again
        assert sum(1 for f in range(len(j.faces)) if j.normal(f)[0] < -0.99) == 1


def test_joined_flat_slab_with_eaves_keeps_its_soffit():
    walls = Solid.from_prism(W, 0.0, 6.0)
    p = roofs.build(RoofSpec("flat"), W, 6.0)  # 0.3 m eaves all round
    j = roofs.joined(walls, p.solid)
    _ok(j)
    soffit = [f for f in range(len(j.faces)) if j.normal(f)[2] < -0.999 and j.loop_points(f)[:, 2].min() > 5.99]
    assert sum(j.area(f) for f in soffit) == pytest.approx(10.6 * 6.6 - 60.0, abs=1e-6)


def test_whole_is_walls_and_roof_together():
    p = roofs.build(RoofSpec("hip"), W, 6.0)
    block = SimpleNamespace(solid=None, polygon=W, base_z=0.0, roof_z=6.0, roof=p)
    s = roofs.whole(block)
    _ok(s)
    assert s.volume() == pytest.approx(360.0 + p.solid.volume(), abs=1e-6)
    assert roofs.whole(SimpleNamespace(solid=None, polygon=W, base_z=0.0, roof_z=6.0, roof=None)).volume() == \
        pytest.approx(360.0)


# ---------------------------------------------------------------------------------------------- eaves edges (Roof tool)
@pytest.mark.parametrize("kind, n", [("gable", 2), ("hip", 4), ("pyramid", 4), ("flat", 4), ("butterfly", 2),
                                     ("shed", 2), ("mansard", 4)])
def test_eave_edges_are_the_level_outer_edges_at_the_bottom(kind, n):
    from shapely.geometry import box as _box

    piece = roofs.build(roofs.RoofSpec(kind), _box(0, 0, 10, 6), 6.0)
    edges = piece.eave_edges()
    assert len(edges) == n
    V = piece.solid.vertices
    lo, hi = V[:, :2].min(axis=0), V[:, :2].max(axis=0)
    for p, q, out in edges:
        p, q, out = np.asarray(p), np.asarray(q), np.asarray(out)
        assert abs(p[2] - q[2]) < 1e-9 and abs(np.linalg.norm(out) - 1.0) < 1e-9 and abs(out[2]) < 1e-12
        mid = (p + q) / 2
        assert np.any(np.abs(mid[:2] - lo) < 1e-6) or np.any(np.abs(mid[:2] - hi) < 1e-6)  # on the outer edge
        assert np.dot(out[:2], mid[:2] - (lo + hi) / 2) > 0  # pointing out
        col = V[np.all(np.abs(V[:, :2] - p[:2]) < 1e-6, axis=1)]
        assert p[2] <= col[:, 2].min() + 1e-9  # the bottom of the roof there


def test_gable_eaves_are_its_long_sides():
    from shapely.geometry import box as _box

    piece = roofs.build(roofs.RoofSpec("gable"), _box(0, 0, 10, 6), 6.0)
    outs = sorted(tuple(np.round(o, 6)) for _p, _q, o in piece.eave_edges())
    assert outs == [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0)]


@pytest.mark.parametrize("ridge", [((2.8, 3.0, 8.05), (7.0, 3.0, 8.05)),
                                   ((3.005076606185434, 3.0, 8.05), (6.9923435836976, 3.0, 8.05)),
                                   ((3.5, 3.0, 8.0), (6.0, 3.0, 8.0))])
def test_a_drawn_hip_with_uneven_ends_has_one_face_a_slope(ridge):
    piece = roofs.build(RoofSpec("drawn", ridge=ridge), box(0, 0, 10, 6), 6.0)
    n = piece.solid.normals()
    assert int(((n[:, 2] > 0.05) & (n[:, 2] < 0.999)).sum()) == 4
    assert piece.solid.is_closed()
