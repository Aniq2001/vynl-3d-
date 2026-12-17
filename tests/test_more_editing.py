"""More editing (more_editing.py, ui/more_editing.py): Cut, Paste in Place, Repeat, Swap component, Reset scale, own
scale, Everything touching, Same shape, Invert, Ellipse, Smooth Closed Curve, one corner rounded or cut off, Divide an
Edge, and looking straight at a face."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import cad
from postterra_sketchmapper import more_editing as me
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, _solid_of, _translation, _with_solid
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import Solid

CUBE_V = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
CUBE_F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2],
                   [2, 4, 6], [1, 3, 5], [3, 7, 5]])


def new_project():
    prj = Project()
    prj.new_scene()
    return prj


def add_cube(prj, x, y, z=0.0, size=1.0, name="Cube"):
    m = _translation(x, y, z)
    m[:3, :3] *= size
    mo = ModelObject(id=prj._next_model_id(), name=name, parts=[MeshPart(vertices=CUBE_V, faces=CUBE_F, name="p")],
                     matrix=m)
    prj.models.append(mo)
    return mo.id


def picture(rgb=(200, 30, 30)):
    img = np.zeros((8, 8, 4), np.uint8)
    img[:] = (*rgb, 255)
    return img


def shaped(prj, poly, h):
    """A building that has its own solid (a gable made as faces)."""
    b = prj.add_building(poly, h)
    nb = _with_solid(b, Solid.from_prism(poly, 0.0, h))
    prj.buildings = [nb if x.id == b.id else x for x in prj.buildings]
    prj._rebuild()
    return nb.id


def looks(prj):
    """All that can be seen, without the numbers (which are new after a paste)."""
    out = []
    for b in prj.buildings:
        s = prj.view_solid(b.id)
        out.append((b.name, b.layer, round(b.base_z, 6), round(b.roof_z, 6), round(b.polygon.area, 6),
                    len(b.polygon.interiors), b.solid is not None, None if b.roof is None else b.roof.spec,
                    tuple(sorted(map(tuple, np.round(s.vertices, 5)))),
                    
                    sorted((k, v.tile_w, v.image.tobytes()[:3]) for k, v in prj.building_textures.get(b.id, {}).items()
                           if v is not None),
                    sorted((k, v.tile_w) for k, v in prj.building_face_textures.get(b.id, {}).items())))
    models = [(m.name, tuple(np.round(m.matrix, 6).ravel()), m.color) for m in prj.models]
    stickers = [(s.name, tuple(np.round(s.center, 5)), s.width) for s in prj.stickers]
    groups = [(g.name, g.definition, tuple(np.round(g.matrix, 6).ravel()), len(g.buildings), len(g.models))
              for g in prj.groups]
    dims = [(tuple(np.round(d["a"], 5)), tuple(np.round(d["b"], 5)), d["text"]) for d in prj.dimensions]
    return (sorted(out, key=repr), sorted(models), sorted(stickers), sorted(groups), sorted(dims))


# =========================================================================== footprints
def test_ellipse_ring():
    r = me.ellipse_ring((5, 5), 6, 4, 0, 96)
    assert len(r) == 96 and np.allclose(r[0], (11, 5))
    assert Polygon(r).area == pytest.approx(math.pi * 24, rel=2e-3)
    turned = me.ellipse_ring((0, 0), 6, 4, 90, 96)
    assert np.allclose(turned[0], (0, 6)) and np.ptp(turned[:, 0]) == pytest.approx(8)
    assert len(me.ellipse_ring((0, 0), 1, 1, 0, 3)) == 8
    for bad in ((0, 4), (4, -1), (math.nan, 2), (math.inf, 2)):
        with pytest.raises(ValueError, match="radii"):
            me.ellipse_ring((0, 0), *bad)


def test_smooth_ring_goes_through_its_points_and_is_smooth():
    pts = [(0, 0), (10, 0), (12, 7), (4, 9)]
    r = me.smooth_ring(pts, 16)
    assert len(r) == 64
    for p in pts:
        assert np.linalg.norm(r - p, axis=1).min() < 1e-9
    d = np.roll(r, -1, axis=0) - r
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    assert np.abs(np.diff(a)).max() < math.radians(30)  # no corner anywhere
    assert me.footprint_of(r).area > Polygon(pts).area
    assert np.allclose(me.smooth_ring([*pts, pts[0], pts[0]], 16), r)  # repeats don't matter
    with pytest.raises(ValueError, match="3 different"):
        me.smooth_ring([(0, 0), (1, 0), (1, 0)])
    with pytest.raises(ValueError, match="crosses itself"):
        me.footprint_of(me.smooth_ring([(0, 0), (10, 10), (10, 0), (0, 10)]), "curve")


# =========================================================================== one corner
def test_round_and_cut_one_corner_of_a_footprint():
    p = box(0, 0, 10, 6)
    (ring, i, _q), = [c for c in me.footprint_corners(p) if np.allclose(c[2], (10, 6))]
    r = me.corner_cut(p, ring, i, 2.0)
    assert r.area == pytest.approx(60 - (4 - math.pi), abs=0.06) and r.bounds == p.bounds
    assert r.contains(box(0.1, 0.1, 9.9, 3.9)) and not r.covers(box(9.5, 5.5, 10, 6))
    c = me.corner_cut(p, ring, i, 2.0, "bevel")
    assert c.area == pytest.approx(58) and len(c.exterior.coords) == 6
    assert me.biggest_corner(p, ring, i) == pytest.approx(6)
    assert me.corner_cut(p, ring, i, 6.0).is_valid  # the whole short wall may go
    with pytest.raises(ValueError, match=r"doesn't fit.*6\.00 m"):
        me.corner_cut(p, ring, i, 6.5)
    for bad in (0, -1, math.nan):
        with pytest.raises(ValueError, match="more than 0"):
            me.corner_cut(p, ring, i, bad)


def test_inner_corner_hole_corner_and_points_on_a_straight_wall():
    ell = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    ring, i, _ = min(me.footprint_corners(ell), key=lambda c: np.linalg.norm(c[2] - (4, 4)))
    assert me.corner_cut(ell, ring, i, 1.0, "bevel").area == pytest.approx(ell.area + 0.5)  # an inside corner fills
    holed = Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior.coords])
    ring, i, _ = min(me.footprint_corners(holed), key=lambda c: np.linalg.norm(c[2] - (3, 3)))
    assert ring == 1
    out = me.corner_cut(holed, ring, i, 1.0, "bevel")
    assert out.area == pytest.approx(holed.area + 0.5) and len(out.interiors) == 1
    # a corner cut that would run into the courtyard is refused
    near = Polygon(box(0, 0, 10, 10).exterior, [box(7, 7, 9.5, 9.5).exterior.coords])
    ring, i, _ = min(me.footprint_corners(near), key=lambda c: np.linalg.norm(c[2] - (10, 10)))
    with pytest.raises(ValueError, match="courtyard"):
        me.corner_cut(near, ring, i, 5.0, "bevel")
    # points in the middle of a straight wall are no corners and don't limit the size
    extra = Polygon([(0, 0), (9, 0), (10, 0), (10, 1), (10, 6), (0, 6)])
    assert len(me.footprint_corners(extra)) == 4
    ring, i, _ = min(me.footprint_corners(extra), key=lambda c: np.linalg.norm(c[2] - (10, 0)))
    assert me.corner_cut(extra, ring, i, 3.0, "bevel").area == pytest.approx(60 - 4.5)


@pytest.mark.parametrize("style, gone", [("round", 1 - math.pi / 4), ("bevel", 0.5)])
def test_one_corner_of_a_block_and_of_a_shaped_building(style, gone):
    prj = new_project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    keys = [prj.face_key_at(b.id, p, n) for p, n in (((5, 0, 1), (0, -1, 0)), ((0, 3, 1), (-1, 0, 0)))]
    for k in keys:
        prj.set_face_texture(b.id, k, picture(), 1.0)
    undo = len(prj._undo)
    nb = me.cut_building_corner(prj, b.id, (9.5, 5.5), 1.0, style)
    assert len(prj._undo) == undo + 1 and nb is not b and nb.solid is None
    assert nb.polygon.area == pytest.approx(60 - gone, abs=0.02) and b.polygon.area == 60
    assert not nb.polygon.covers(Polygon([(9.9, 5.9), (10, 5.9), (10, 6)])) and nb.polygon.covers(box(0, 0, 1, 1))
    assert len(prj.building_face_textures[b.id]) == 2  # the paint on the other walls stays
    prj.undo()
    assert prj.building(b.id).polygon.area == 60

    s = shaped(prj, box(20, 0, 30, 6), 3.0)
    undo = len(prj._undo)
    nb = me.cut_building_corner(prj, s, (20, 0), 1.0, style)
    assert len(prj._undo) == undo + 1
    assert nb.solid.is_closed() and nb.polygon.area == pytest.approx(60 - gone, abs=0.02)
    assert not nb.polygon.covers(box(20, 0, 20.05, 0.05)) and nb.polygon.covers(box(29, 5, 30, 6))
    with pytest.raises(ValueError, match="doesn't fit"):
        me.cut_building_corner(prj, s, (30, 6), 50, style)
    assert len(prj._undo) == undo + 1  # a refusal leaves no undo step


def test_one_corner_with_a_roof_a_lock_and_a_round_building():
    prj = new_project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    prj.set_roof(b.id, RoofSpec("gable"))
    roof = prj.building(b.id).roof
    nb = me.cut_building_corner(prj, b.id, (0, 0), 1.0)
    assert nb.polygon.area < 60 and nb.roof is not None and np.allclose(nb.roof.solid.vertices, roof.solid.vertices)
    prj.set_roof(b.id, RoofSpec("hip", locked=True))
    nb = me.cut_building_corner(prj, b.id, (10, 6), 1.0)
    assert nb.roof is not None
    g = prj.make_group([b.id], [], "Safe")
    g.locked = True
    with pytest.raises(ValueError, match="locked"):
        me.cut_building_corner(prj, b.id, (10, 0), 1.0)
    round_one = prj.add_building(Polygon(me.ellipse_ring((50, 50), 5, 5, 0, 64)), 3.0)
    with pytest.raises(ValueError, match="no corner"):
        me.cut_building_corner(prj, round_one.id, (50, 50), 1.0)
    with pytest.raises(ValueError, match="no such building"):
        me.cut_building_corner(prj, 999, (0, 0), 1.0)


# =========================================================================== divide
def test_parts_and_guide_points():
    assert me.parts_for(10, 4, False) == 4
    assert me.parts_for(10, 2.5, True) == 4 and me.parts_for(10, 3, True) == 4 and me.parts_for(10, 9.99, True) == 2
    for args, words in (((10, 1, False), "2 parts"), ((10, 2.5, False), "whole number"), ((10, 12, True), "one part"),
                        ((10, 0, False), "Type a number"), ((10, 0.001, True), "at most"),
                        ((10, math.nan, True), "Type a number")):
        with pytest.raises(ValueError, match=words):
            me.parts_for(*args)
    prj = new_project()
    assert me.divide_edge(prj, (0, 0, 0), (10, 0, 5), 4) == 3
    assert np.allclose(prj.guide_points, [(2.5, 0, 1.25), (5, 0, 2.5), (7.5, 0, 3.75)])
    undo = len(prj._undo)
    assert me.divide_edge(prj, (0, 0, 0), (10, 0, 5), 2) == 0 and len(prj._undo) == undo  # there already
    prj.undo()
    assert len(prj.guide_points) == 0
    with pytest.raises(ValueError, match="no length"):
        me.divide_edge(prj, (1, 1, 1), (1, 1, 1), 3)


def test_the_nearest_edge():
    prj = new_project()
    b = prj.add_building(Polygon(box(0, 0, 10, 10).exterior, [box(4, 4, 6, 6).exterior.coords]), 3.0)
    a, e = me.edge_near(b, (5, 4.3, 0))
    assert {a[1], e[1]} == {4.0} and abs(a[0] - e[0]) == 2  # the courtyard's edge
    s = _solid_of(b)
    f = s.face_at((5, 0, 1.5), (0, -1, 0))
    a, e = me.edge_near(b, (5, 0, 2.9), s, f)
    assert a[2] == e[2] == 3.0 and a[1] == e[1] == 0.0


# =========================================================================== touching
def test_touching_spreads_over_buildings_models_and_groups():
    prj = new_project()
    a = prj.add_building(box(0, 0, 5, 5), 3.0).id
    b = prj.add_building(box(5, 0, 10, 5), 3.0).id  # shares a wall
    c = prj.add_building(box(10.01, 0, 12, 5), 9.0).id  # 1 cm away
    far = prj.add_building(box(12.5, 0, 15, 5), 3.0).id
    on_c = add_cube(prj, 11, 2, 9.0)  # on c's roof
    over = add_cube(prj, 2, 2, 8.0)  # in the air above a
    by = add_cube(prj, 12.0, 2, 9.0)  # its side touches on_c
    assert me.touching_items(prj, [a], []) == ({a, b, c}, {on_c, by})
    assert me.touching_items(prj, [far], []) == ({far}, set())
    assert me.touching_items(prj, [], [over]) == (set(), {over})
    assert me.touching_items(prj, [], [by]) == ({a, b, c}, {on_c, by})
    assert me.touching_items(prj, [a], [], skip_b={b}) == ({a}, set())  # nothing spreads through what is hidden
    assert me.touching_items(prj, [], []) == (set(), set())
    prj.make_group([c, far], [], "Pair")
    assert me.touching_items(prj, [a], []) == ({a, b, c, far}, {on_c, by})
    assert me.touching_items(new_project(), [], []) == (set(), set())


def test_touching_needs_more_than_boxes_that_meet():
    prj = new_project()
    ell = prj.add_building(Polygon([(0, 0), (10, 0), (10, 1), (1, 1), (1, 10), (0, 10)]), 3.0).id
    inside_box = add_cube(prj, 5, 5)  # in the L's box, not touching it
    through = add_cube(prj, -0.5, 4.2, 1.0)  # goes through its wall
    prj2 = me.touching_items(prj, [ell], [])
    assert prj2 == ({ell}, {through}) and inside_box not in prj2[1]
    tall = prj.add_building(box(20, 0, 25, 5), 3.0).id
    up = prj.add_building(box(25, 0, 30, 5), 3.0)
    up_id = up.id
    assert me.touching_items(prj, [tall], []) == ({tall, up_id}, set())
    prj.move_items([up_id], [], 0, 0, 10)
    assert me.touching_items(prj, [tall], []) == ({tall}, set())  # beside it in plan, but higher


# =========================================================================== same shape
def test_same_shape():
    prj = new_project()
    ell = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    t = math.radians(37)
    turned = [(50 + math.cos(t) * x - math.sin(t) * y, math.sin(t) * x + math.cos(t) * y) for x, y in ell]
    a = prj.add_building(Polygon(ell), 3.0).id
    b = prj.add_building(Polygon(turned), 3.0).id
    flipped = prj.add_building(Polygon([(100 - x, 2 * 0 + y) for x, y in ell][::-1]), 3.0).id
    extra = prj.add_building(Polygon([(200 + x, y) for x, y in [(0, 0), (5, 0), *ell[1:]]]), 3.0).id  # a point more
    taller = prj.add_building(Polygon([(300 + x, y) for x, y in ell]), 3.5).id
    other = prj.add_building(Polygon([(400, 0), (410, 0), (410, 5), (404, 5), (404, 10), (400, 10)]), 3.0).id
    assert me.same_shape_items(prj, [a], []) == ({a, b, flipped, extra}, set())
    assert me.same_shape_items(prj, [b], [], skip_b={a}) == ({b, flipped, extra}, set())
    prj.set_roof(b, RoofSpec("hip"))
    assert me.same_shape_items(prj, [a], []) == ({a, flipped, extra}, set())
    assert me.same_shape_items(prj, [taller, other], []) == ({taller, other}, set())
    assert me.same_shape_items(prj, [], []) == (set(), set())


def test_same_shape_of_solids_models_and_groups():
    prj = new_project()
    s1, s2 = shaped(prj, box(0, 0, 4, 3), 3.0), shaped(prj, box(10, 0, 13, 4), 3.0)
    block = prj.add_building(box(20, 0, 24, 3), 3.0).id
    assert me.same_shape_items(prj, [s1], [])[0] == {s1, s2, block}
    m1, m2, big = add_cube(prj, 0, 20), add_cube(prj, 5, 20), add_cube(prj, 10, 20, size=2.0)
    assert me.same_shape_items(prj, [], [m1]) == (set(), {m1, m2}) and big
    d, g = prj.make_component([], [m1], "Box")
    prj.place_component("Box", _translation(50, 0, 0))
    prj.place_component("Box", _translation(60, 0, 0) @ np.diag([2, 2, 2, 1.0]))
    copy = prj.groups[1]
    assert me.same_shape_items(prj, [], prj.group_items(g.id)[1])[1] == \
        prj.group_items(g.id)[1] | prj.group_items(copy.id)[1]
    # plain groups: the same things the same way apart
    ids = [prj.add_building(box(x, 100, x + 4, 103), 3.0).id for x in (0, 10, 100, 110, 200, 220)]
    for k in (0, 2, 4):
        prj.make_group(ids[k:k + 2], [])
    assert me.same_shape_items(prj, ids[:2], [])[0] == set(ids[:4])


# =========================================================================== components
def two_components():
    prj = new_project()
    a = add_cube(prj, 0, 0)
    b = prj.add_building(box(10, 0, 14, 3), 3.0).id
    _, box_g = prj.make_component([], [a], "Box")
    _, hut_g = prj.make_component([b], [], "Hut")
    return prj, box_g.id, hut_g.id


def test_swap_keeps_place_turn_and_scale():
    prj, box_g, hut_g = two_components()
    c, s = math.cos(0.7), math.sin(0.7)
    place = np.array([[2 * c, -2 * s, 0, 30], [2 * s, 2 * c, 0, 5], [0, 0, 2, 1], [0, 0, 0, 1]], float)
    far = prj.place_component("Box", place).id
    undo = len(prj._undo)
    done = me.swap_components(prj, [far], "Hut")
    assert done == [far] and len(prj._undo) == undo + 1
    g = prj.group(far)
    assert g.definition == "Hut" and np.allclose(g.matrix, place)
    (bid,), mids = prj.group_items(far)
    b = prj.building(bid)
    assert not mids and b.polygon.area == pytest.approx(48) and b.roof_z - b.base_z == pytest.approx(6)
    assert b.base_z == pytest.approx(1)
    assert prj.group(box_g).definition == "Box" and prj.group_items(box_g)[1]  # the other copy stays
    prj.undo()
    assert prj.group(far).definition == "Box"
    assert len(me.swap_components(prj, [box_g], "Hut", every=True)) == 2
    assert not prj.instances("Box") and len(prj.instances("Hut")) == 3 and prj.definition("Box") is not None


def test_swap_refusals_change_nothing():
    prj, box_g, hut_g = two_components()
    undo = len(prj._undo)
    for gids, name, words in (([box_g], "Nope", "no component called"), ([box_g], "Box", "already"),
                              ([], "Hut", "Select one")):
        with pytest.raises(ValueError, match=words):
            me.swap_components(prj, gids, name)
    prj.group(box_g).locked = True
    with pytest.raises(ValueError, match="locked"):
        me.swap_components(prj, [box_g], "Hut")
    prj.group(box_g).locked = False
    prj.group(box_g).matrix = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    with pytest.raises(ValueError, match="upright"):
        me.swap_components(prj, [box_g], "Hut")
    assert len(prj._undo) == undo


def test_swap_inside_another_component():
    prj, box_g, hut_g = two_components()
    inner = prj.place_component("Box", _translation(20, 0, 0))
    wall = prj.add_building(box(22, 0, 24, 2), 3.0).id
    _, site = prj.make_component([wall], list(prj.group_items(inner.id)[1]), "Site")
    prj.place_component("Site", _translation(0, 50, 0))
    assert len(prj.instances("Box")) == 3
    with pytest.raises(ValueError, match="inside a copy of itself"):
        me.swap_components(prj, [next(g.id for g in prj.instances("Box") if g.parent == site.id)], "Site")
    one = next(g.id for g in prj.instances("Box") if g.parent == site.id)
    me.swap_components(prj, [one], "Hut")  # the other Site follows
    assert len(prj.instances("Box")) == 1 and len(prj.instances("Hut")) == 3
    prj.undo()
    me.swap_components(prj, [box_g], "Hut", every=True)
    assert not prj.instances("Box") and len(prj.instances("Hut")) == 4
    for g in prj.instances("Site"):
        assert len(prj.children(g.id)) == 1


def test_reset_scale():
    prj, box_g, hut_g = two_components()
    place = _translation(30, 5, 0) @ np.diag([-2, 3, 1.5, 1.0])  # also flipped
    g = prj.place_component("Hut", place)
    assert me.group_scale(g) == pytest.approx((2, 3, 1.5))
    undo = len(prj._undo)
    assert me.reset_scale(prj, g.id) and len(prj._undo) == undo + 1
    g = prj.group(g.id)
    assert me.group_scale(g) is None and np.allclose(g.matrix[:3, 3], (30, 5, 0))
    assert np.linalg.det(g.matrix[:3, :3]) == pytest.approx(-1)  # still flipped
    (bid,), _ = prj.group_items(g.id)
    b = prj.building(bid)
    assert b.polygon.area == pytest.approx(12) and b.roof_z == pytest.approx(3) and b.polygon.bounds[2] == pytest.approx(30)
    assert me.reset_scale(prj, g.id) is False and len(prj._undo) == undo + 1
    prj.undo()
    assert me.group_scale(prj.group(g.id)) is not None
    with pytest.raises(ValueError, match="Select a group"):
        me.reset_scale(prj, 999)


def test_own_scale_moves_nothing_and_new_copies_come_bigger():
    prj, box_g, hut_g = two_components()
    big = prj.place_component("Hut", _translation(30, 5, 0) @ np.diag([2, 2, 2, 1.0]))
    before = looks(prj)[:2]
    assert me.own_scale(prj, big.id)
    assert looks(prj)[:2] == before
    assert me.group_scale(prj.group(big.id)) is None
    assert me.group_scale(prj.group(hut_g)) == pytest.approx((0.5,) * 3)
    new = prj.place_component("Hut", _translation(60, 0, 0))
    assert prj.building(next(iter(prj.group_items(new.id)[0]))).polygon.area == pytest.approx(48)
    assert me.reset_scale(prj, hut_g)  # its own size is the new one
    assert prj.building(next(iter(prj.group_items(hut_g)[0]))).polygon.area == pytest.approx(48)
    assert me.own_scale(prj, new.id) is False
    prj.undo(), prj.undo(), prj.undo()
    assert me.group_scale(prj.group(big.id)) == pytest.approx((2,) * 3)


def test_own_scale_of_a_copy_inside_another_component():
    prj, box_g, hut_g = two_components()
    inner = prj.place_component("Box", _translation(20, 0, 0) @ np.diag([3, 3, 3, 1.0]))
    wall = prj.add_building(box(30, 0, 34, 2), 3.0).id
    _, site = prj.make_component([wall], list(prj.group_items(inner.id)[1]), "Site")
    prj.place_component("Site", _translation(0, 50, 0))
    before = looks(prj)[:2]
    assert me.own_scale(prj, next(g.id for g in prj.instances("Box") if g.parent == site.id))
    assert looks(prj)[:2] == before
    third = prj.place_component("Site", _translation(0, 100, 0))
    v = np.vstack([prj.model(i).world_mesh()[0] for i in prj.group_items(third.id)[1]])
    assert np.allclose(np.ptp(v, axis=0), 3)  # as big as in the other copies


# =========================================================================== looking at a face
def test_face_view_and_nearest_wall():
    c, n, up, w, h = me.face_view([(0, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)], (0, -1, 0))
    assert np.allclose(c, (5, 0, 1.5)) and np.allclose(n, (0, -1, 0)) and np.allclose(up, (0, 0, 1))
    assert (w, h) == pytest.approx((10, 3))
    c, n, up, w, h = me.face_view([(0, 0, 3), (10, 0, 3), (10, 4, 3), (0, 4, 3)], (0, 0, 1), (0, 0, 1))
    assert np.allclose(up, (0, 1, 0)) and (w, h) == pytest.approx((10, 4))
    s = Solid.from_prism(box(0, 0, 10, 6), 0, 3)
    assert np.allclose(s.normal(me.nearest_wall(s, (5, -20, 5))), (0, -1, 0))
    assert np.allclose(s.normal(me.nearest_wall(s, (40, 3, 5))), (1, 0, 0))
    assert me.nearest_wall(s, (5, 3, 1)) is not None  # from inside: still a wall


# =========================================================================== the window
def make_window(monkeypatch, tmp_path):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui.more_editing import MoreEditing

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    monkeypatch.setattr(w, "_in_plan", lambda x, y: True)
    monkeypatch.setattr(w, "_ground_point", lambda x, y: np.array([x / 10.0, y / 10.0, 0.0]))
    w.snap.setCurrentIndex(w.snap.findData(0.0))
    return w


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    w = make_window(monkeypatch, tmp_path)
    yield w
    w._may_close = lambda *a: True
    w.close()


def said(win):
    return win.statusBar().currentMessage()


def menu_of(win, title):
    return next(a.menu() for a in win.main_menu.actions()
                if a.menu() is not None and a.menu().title().replace("&", "") == title)


def texts(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def test_menus_and_shortcuts(win):
    edit = texts(menu_of(win, "Edit"))
    assert edit.index("Cut") + 1 == edit.index("Copy")
    assert edit.index("Paste") + 1 == edit.index("Paste in Place")
    assert edit.index("Redo") + 1 == edit.index("Repeat")
    for t in ("Swap with Another Component…", "Reset Scale", "Make This Its Own Size"):
        assert t in edit
    assert {"Same shape", "Everything touching", "Invert selection"} <= set(texts(win.select_same_menu))
    assert "More Drawing and Corners" in texts(menu_of(win, "Tools"))
    assert texts(win.me_tools_menu) == ["Ellipse", "Smooth Closed Curve", "Round One Corner", "Cut Off One Corner",
                                        "Divide an Edge"]
    camera = next(a.menu() for a in menu_of(win, "View").actions() if a.menu() and "Camera" in a.menu().title())
    assert "Look Straight at a Face" in texts(camera)
    from PySide6 import QtGui

    keys = [a.shortcut().toString() for a in win.findChildren(QtGui.QAction) if not a.shortcut().isEmpty()]
    assert keys.count("Ctrl+X") == 1 and keys.count("Ctrl+Alt+V") == 1


def test_command_names_take_nobody_elses(win):
    from postterra_sketchmapper.ui.more_editing import COMMANDS

    mine = {c[0] for c in COMMANDS}
    others = [s for s in cad.COMMANDS if s.name not in mine]
    words = {w for s in others for w in (s.name, *s.aliases)}
    for name, aliases, help_, title in COMMANDS:
        assert not {name, *aliases.split()} & words and help_ and title
    for s in others:  # a short form that worked before still means the same
        for k in range(3, len(s.name)):
            short = s.name[:k]
            if sum(o.name.startswith(short) for o in others) == 1 and short not in words:
                assert not any(n.startswith(short) or short in a.split() for n, a, _h, _t in COMMANDS), short
    mine |= {w for c in COMMANDS for w in c[1].split()}
    assert not mine & {str(n).lower() for n in win.plugin_manager.all_commands()}


def full_scene(win):
    """One of everything the app can have: the numbers of the buildings, and of the models."""
    prj = win.project
    holed = prj.add_building(Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior.coords]), 3.0).id
    solid = shaped(prj, box(20, 0, 30, 6), 4.0)
    roofed = prj.add_building(box(40, 0, 50, 6), 3.0).id
    prj.set_roof(roofed, RoofSpec("gable", overhang=0.5))
    grouped = prj.add_building(box(60, 0, 64, 3), 3.0).id
    cube = add_cube(prj, 66, 0)
    prj.make_component([grouped], [cube], "Hut")
    loose = add_cube(prj, 80, 0, 2.0, 1.5, "Loose")
    prj.set_face_texture(roofed, prj.face_key_at(roofed, (45, 0, 1), (0, -1, 0)), picture(), 1.0)
    prj.set_surface_texture("walls", picture((10, 200, 10)), 2.0, building_ids=[solid])
    prj.add_sticker(picture(), (5.0, 0.0, 1.5), (0.0, -1.0, 0.0), 2.0, name="Sign")
    prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0), ("b", holed), "wide")
    prj.pbr_overrides[f"building:{solid}"] = {"metallic": 1.0}
    prj.pbr_overrides[f"model:{loose}"] = {"roughness": 0.1}
    win._after_model_change()
    return {holed, solid, roofed, grouped}, {cube, loose}


def test_cut_and_paste_brings_everything_back_in_place(win):
    prj = win.project
    bids, mids = full_scene(win)
    before = looks(prj)
    win._set_selection(bids, mids)
    undo = len(prj._undo)
    assert win.cut_selection()
    assert len(prj._undo) == undo + 1 and "Cut 6 items" in said(win)
    assert not prj.buildings and not prj.models and not prj.stickers and not prj.dimensions and not prj.groups
    assert not prj.pbr_overrides
    undo = len(prj._undo)
    assert win.paste_selection()
    assert len(prj._undo) == undo + 1 and looks(prj) == before
    b_new, m_new = win._selection()
    assert len(b_new) == 4 and len(m_new) == 2
    made = {prj.building(i).polygon.bounds[0]: i for i in b_new}
    loose = next(m.id for m in prj.models if m.name.startswith("Loose"))
    assert prj.pbr_overrides == {f"building:{made[20.0]}": {"metallic": 1.0}, f"model:{loose}": {"roughness": 0.1}}
    assert prj.dimensions[0]["owner"] == ["b", made[0.0]]
    assert win.paste_selection() and len(prj.buildings) == 8  # the next one goes beside it
    assert len({b.polygon.bounds for b in prj.buildings}) == 8 and len(prj.dimensions) == 2
    assert prj.dimensions[1]["a"] != prj.dimensions[0]["a"]
    prj.undo(), prj.undo(), prj.undo()
    assert looks(prj) == before


def test_cut_takes_and_brings_back_what_was_made_on_a_building(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 5, 5), 3.0).id
    pipe = add_cube(prj, 5, 1)
    prj.attached[pipe] = b
    win._after_model_change()
    win._set_selection({b}, set())
    assert win.cut_selection() and not prj.models and not prj.attached
    assert win.paste_in_place()
    assert prj.attached == {prj.models[0].id: prj.buildings[0].id}
    assert np.allclose(prj.models[0].matrix, _translation(5, 1, 0))


def test_cut_says_why_not(win):
    prj = win.project
    assert win.cut_selection() is False and "first" in said(win)
    a, b = prj.add_building(box(0, 0, 5, 5), 3.0).id, prj.add_building(box(9, 0, 12, 5), 3.0).id
    prj.make_group([a], []).locked = True
    win._after_model_change()
    win._set_selection({a}, set())
    undo = len(prj._undo)
    assert win.cut_selection() is False and "locked" in said(win) and len(prj._undo) == undo
    win._set_selection({a, b}, set())
    assert win.cut_selection() and "1 locked left" in said(win) and [x.id for x in prj.buildings] == [a]
    assert win.paste_selection() and len(prj.buildings) == 2


def test_paste_in_place_after_copy(win):
    prj = win.project
    assert win.paste_in_place() is False and "Nothing to paste" in said(win)
    bids, mids = full_scene(win)
    win._set_selection(bids, mids)
    assert win.copy_selection()
    undo = len(prj._undo)
    assert win.paste_in_place() and len(prj._undo) == undo + 1
    assert len(prj.buildings) == 8 and len(prj.models) == 4
    assert len({b.polygon.wkt for b in prj.buildings}) == 4  # each on its original
    assert win.paste_selection()  # Ctrl+V still goes beside it
    assert len({b.polygon.wkt for b in prj.buildings}) == 8


def test_repeat(win):
    assert not win.me_repeat_act.isEnabled() and win.repeat_last() is False
    win.tool_actions["circle"].trigger()
    assert win.me_repeat_act.text() == "Repeat Circle" and win.me_repeat_act.isEnabled()
    win.tool_actions["select"].trigger()
    assert win.me_repeat_act.text() == "Repeat Circle"
    win.me_repeat_act.trigger()
    assert win.click_mode == "circle"
    win.set_mode("select")
    win.project.add_building(box(0, 0, 4, 4), 3.0)
    win._after_model_change()
    assert win.run_command("invert") and win.me_repeat_act.text() == "Repeat Invert selection"
    assert len(win._selection()[0]) == 1
    assert win.run_command("repeat") and win._selection()[0] == []
    assert win.run_command("ellipse 6,4")
    win.set_mode("select")
    assert win.repeat_last() and win.click_mode == "ellipse" and win._me_size["ellipse"] == (6, 4, 0)
    assert win.run_command("no_such_command") is False and "Ellipse" in win.me_repeat_act.text()


def test_select_commands(win):
    prj = win.project
    for name in ("touching", "sameshape"):
        assert win.run_command(name) and "Select something first" in said(win)
    a = prj.add_building(box(0, 0, 5, 5), 3.0).id
    b = prj.add_building(box(5, 0, 10, 5), 3.0).id
    c = prj.add_building(box(20, 0, 28, 5), 3.0).id
    m = add_cube(prj, 40, 0)
    win._after_model_change()
    win._set_selection({a}, set())
    assert win.select_touching() and set(win._selection()[0]) == {a, b}
    assert win.select_inverted() and (win._selection()[0], win._selection()[1]) == ([c], [m])
    win._set_selection({b}, set())
    assert win.select_same_shape() and set(win._selection()[0]) == {a, b}
    win._set_selection({c}, set())
    assert win.select_touching() is False and win._selection()[0] == [c] and "Nothing else" in said(win)
    prj.make_group([a, b], [])
    win._set_selection({c}, set())
    win.select_inverted()
    assert set(win._selection()[0]) == {a, b}


# ------------------------------------------------------------------ ellipse
def test_ellipse_by_clicks_and_typed(win):
    prj = win.project
    win.tool_actions["ellipse"].trigger()
    assert win.click_mode == "ellipse"
    assert win.click_at(100, 100)
    win._su_draw_move(100, 160)
    assert win.click_at(100, 160)
    win._su_draw_move(130, 100)
    assert "preview" in win.plotter.actors
    undo = len(prj._undo)
    assert win.click_at(140, 130)
    (b,) = prj.buildings
    assert np.allclose(b.polygon.bounds, (6, 4, 14, 16), atol=0.05) and len(prj._undo) == undo + 1
    assert win._me_state is None and "Ellipse 6.00 by 4.00" in said(win)
    win.click_at(300, 100)
    win._su_draw_move(350, 100)  # along red
    win._cmd_submit("6")
    win._cmd_submit("4")
    assert np.allclose(prj.buildings[-1].polygon.bounds, (24, 6, 36, 14), atol=0.05)
    win.click_at(500, 100)
    win._cmd_submit("6x4")
    assert np.allclose(prj.buildings[-1].polygon.bounds, (44, 6, 56, 14), atol=0.05)
    win._cmd_submit("16s")
    win.run_command("ellipse 5,2,90")
    win.click_at(700, 100)
    assert np.allclose(prj.buildings[-1].polygon.bounds, (68, 5, 72, 15), atol=0.05)
    assert len(prj.buildings[-1].polygon.exterior.coords) == 17


def test_ellipse_bad_input(win):
    win.run_command("el")
    win._cmd_submit("5")
    assert "both radii" in said(win)
    for bad in ("6,-4", "6,0", "1,2,3,4"):
        win._cmd_submit(bad)
        assert not win._me_size.get("ellipse"), bad
    win.click_at(100, 100)
    win._cmd_submit("-3")
    win._cmd_submit("")  # Enter: nothing to finish yet
    assert win._me_state is not None and not win.project.buildings
    win.escape_pressed()
    assert win._me_state is None


# ------------------------------------------------------------------ smooth curve
def test_smooth_closed_curve(win):
    prj = win.project
    win.run_command("closedcurve")
    pts = [(100, 100), (200, 100), (220, 180), (120, 190)]
    for p in pts[:2]:
        win.click_at(*p)
    win._cmd_submit("")
    assert "at least 3" in said(win) and not prj.buildings
    for p in pts[2:]:
        win.click_at(*p)
    win._cmd_submit("99,99")
    win._cmd_submit("u")  # take it back
    assert len(win._me_state["points"]) == 4
    undo = len(prj._undo)
    win._cmd_submit("")
    (b,) = prj.buildings
    assert len(prj._undo) == undo + 1 and len(b.polygon.exterior.coords) == 4 * 8 + 1
    ring = np.asarray(b.polygon.exterior.coords)
    assert all(np.linalg.norm(ring - np.array(p) / 10, axis=1).min() < 1e-6 for p in pts)
    for p in pts:
        win.click_at(p[0] + 300, p[1])
    win.click_at(400, 100)  # the first point again closes it
    assert len(prj.buildings) == 2 and win._me_state is None


def test_smooth_curve_that_crosses_itself(win):
    win.run_command("closedcurve")
    for p in ((0, 0), (100, 100), (100, 0), (0, 100)):
        win.click_at(*p)
    win.finish_polygon()
    assert "crosses itself" in said(win) and len(win._me_state["points"]) == 4 and not win.project.buildings
    win._cmd_submit("u")
    win.finish_polygon()
    assert len(win.project.buildings) == 1


# ------------------------------------------------------------------ one corner
def test_fillet_and_chamfer_tools(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0).id
    win._after_model_change()
    win.tool_actions["onefillet"].trigger()
    win._su_draw_move(95, 55)
    win.click_at(95, 55)
    win._cmd_submit("9")
    assert "doesn't fit" in said(win) and "6.00 m" in said(win) and prj.building(b).polygon.area == 60
    win._cmd_submit("2")  # the corner is still picked
    assert prj.building(b).polygon.area == pytest.approx(60 - (4 - math.pi), abs=0.06)
    win.click_at(2, 2)
    win._cmd_submit("")  # the same radius again
    assert prj.building(b).polygon.area == pytest.approx(60 - 2 * (4 - math.pi), abs=0.12)
    win.undo(), win.undo()
    assert prj.building(b).polygon.area == 60
    win.run_command("chamfer 1")
    win.click_at(2, 2), win.click_at(98, 2)
    assert prj.building(b).polygon.area == pytest.approx(59)
    win.click_at(105, 62)  # just outside the corner is fine
    assert prj.building(b).polygon.area == pytest.approx(58.5)
    win.click_at(500, 500)
    assert prj.building(b).polygon.area == pytest.approx(58.5)
    win._cmd_submit("-1")
    assert win._me_size["onechamfer"] == 1


def test_fillet_in_a_closed_group_is_refused(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0).id
    prj.make_group([b], [])
    win._after_model_change()
    win.run_command("fillet 1")
    win.click_at(2, 2)
    assert "closed group" in said(win) and prj.building(b).polygon.area == 60


# ------------------------------------------------------------------ divide
def test_divide_tool(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 3.0)
    win._after_model_change()
    win.run_command("divide")
    win.click_at(50, 1)
    win._cmd_submit("4")
    assert np.allclose(prj.guide_points, [(2.5, 0, 0), (5, 0, 0), (7.5, 0, 0)]) or \
        np.allclose(prj.guide_points[::-1], [(2.5, 0, 0), (5, 0, 0), (7.5, 0, 0)])
    assert "4 equal parts of 2.5 m: 3 guide points" in said(win)
    win.undo()
    assert len(prj.guide_points) == 0
    win.click_at(50, 59)
    win._cmd_submit("3m")  # no part longer than 3 m
    assert len(prj.guide_points) == 3
    win.click_at(1, 30)
    win._cmd_submit("1")
    assert "2 parts" in said(win) and win._me_state is not None
    win._cmd_submit("9m")
    assert "one part" in said(win)
    win._cmd_submit("2")
    assert len(prj.guide_points) == 4
    win.run_command("divide 2")
    win.click_at(99, 30)
    assert len(prj.guide_points) == 5
    win.click_at(900, 900)
    assert len(prj.guide_points) == 5


def test_divide_an_edge_on_a_wall_in_3d(win, monkeypatch):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0).id
    win._after_model_change()
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([5.0, -20, 2.9]), np.array([0.0, 1, 0])))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": b, "mid": None, "pos": np.array([5.0, 0, 2.9]),
                                                         "normal": np.array([0.0, -1, 0]), "roof": False})
    win.run_command("divide 2")
    win.click_at(10, 10)
    assert np.allclose(prj.guide_points, [(5, 0, 3)])  # the top edge of the wall


# ------------------------------------------------------------------ components in the window
def hut_scene(win):
    prj = win.project
    a = add_cube(prj, 0, 0)
    b = prj.add_building(box(10, 0, 14, 3), 3.0).id
    _, box_g = prj.make_component([], [a], "Box")
    prj.make_component([b], [], "Hut")
    big = prj.place_component("Box", _translation(30, 0, 0) @ np.diag([2, 2, 2, 1.0]))
    win._after_model_change()
    return box_g.id, big.id


def test_swap_dialog_and_typed(win, monkeypatch):
    from postterra_sketchmapper.ui import more_editing as ume

    prj = win.project
    assert win.swap_component_dialog() is False and "Select one" in said(win)
    small, big = hut_scene(win)
    win._set_selection(*prj.group_items(big))
    seen = {}

    def fake_exec(dlg):
        seen["names"] = [dlg.list.item(i).text() for i in range(dlg.list.count())]
        seen["every"] = dlg.every.isEnabled()
        dlg.every.setChecked(True)
        return 1

    monkeypatch.setattr(ume.SwapDialog, "exec", fake_exec)
    undo = len(prj._undo)
    win.me_swap_act.trigger()
    assert seen == {"names": ["Hut"], "every": True} and len(prj.instances("Hut")) == 3
    assert len(prj._undo) == undo + 1 and "Swapped 2 copies" in said(win) and set(win.selected_group_ids()) == {small, big}
    win.undo()
    win._set_selection(*prj.group_items(small))
    win.run_command("swap nothing")
    assert "no component called 'nothing'" in said(win)
    win.run_command("SWAP hut")
    assert prj.group(small).definition == "Hut" and prj.group(big).definition == "Box"
    win.undo()
    win._set_selection(*prj.group_items(small))
    win.run_command("swap all Hut")
    assert not prj.instances("Box")


def test_scale_commands_in_the_window(win):
    prj = win.project
    win.run_command("resetscale")
    assert "select one first" in said(win)
    small, big = hut_scene(win)
    win._set_selection(*prj.group_items(small))
    undo = len(prj._undo)
    win.run_command("resetscale")
    assert "own size already" in said(win) and len(prj._undo) == undo
    win._set_selection(*prj.group_items(big))
    win._me_sync_menu()
    assert win.me_reset_act.isEnabled() and win.me_swap_act.isEnabled()
    win.run_command("ownscale")
    assert len(prj._undo) == undo + 1 and me.group_scale(prj.group(big)) is None
    assert me.group_scale(prj.group(small)) == pytest.approx((0.5,) * 3)
    win.undo()
    win._set_selection(*prj.group_items(big))
    win.run_command("resetscale")
    assert np.ptp(prj.model(next(iter(prj.group_items(big)[1]))).world_mesh()[0][:, 0]) == pytest.approx(1)
    prj.group(small).locked = True
    prj.group(small).matrix = np.diag([2.0, 2, 2, 1])
    win._set_selection(*prj.group_items(small))
    undo = len(prj._undo)
    win.run_command("resetscale")
    assert "locked" in said(win) and len(prj._undo) == undo


# ------------------------------------------------------------------ looking straight at a face
def test_look_at_the_selected_buildings_wall(win, monkeypatch):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0).id
    win._after_model_change()
    win._set_selection({b}, set())
    cam = win._main_camera()
    cam.SetPosition(5, -60, 20), cam.SetFocalPoint(5, 3, 1)
    win.run_command("faceview")
    cam = win._main_camera()
    way = np.array(cam.GetFocalPoint()) - cam.GetPosition()
    assert np.allclose(way / np.linalg.norm(way), (0, 1, 0), atol=1e-6)
    assert np.allclose(cam.GetFocalPoint(), (5, 0, 1.5), atol=1e-6) and np.allclose(cam.GetViewUp(), (0, 0, 1))
    win._set_selection(set(), set())
    win.run_command("faceview")
    assert win.click_mode == "faceview"
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([5.0, 3, 50]), np.array([0.0, 0, -1])))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: None)
    win.click_at(5, 5)
    assert win.click_mode == "faceview"  # nothing there: still waiting for a face
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": b, "mid": None, "pos": np.array([5.0, 3, 3]),
                                                         "normal": np.array([0.0, 0, 1]), "roof": False})
    win.click_at(5, 5)
    cam = win._main_camera()
    way = np.array(cam.GetFocalPoint()) - cam.GetPosition()
    assert win.click_mode == "select" and np.allclose(way / np.linalg.norm(way), (0, 0, -1), atol=1e-6)
    m = add_cube(prj, 40, 0)
    win._after_model_change()
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([30, 0.5, 0.5]), np.array([1.0, 0, 0])))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": None, "mid": m, "pos": np.array([40.0, 0.5, 0.5]),
                                                         "normal": np.array([1.0, 0, 0]), "roof": False})
    win.run_command("lookat")
    if win.click_mode == "faceview":
        win.click_at(5, 5)
    assert np.allclose(win._main_camera().GetFocalPoint(), (40, 0.5, 0.5), atol=1e-6)


def test_right_click_menu(win, monkeypatch):
    prj = win.project
    small, big = hut_scene(win)
    win._set_selection(*prj.group_items(big))
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([0, 0.5, 0.5]), np.array([1.0, 0, 0])))
    (mid,) = prj.group_items(big)[1]
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": None, "mid": mid, "pos": np.array([30.0, 0.5, 0.5]),
                                                         "normal": np.array([-1.0, 0, 0]), "roof": False})
    t = texts(win.view_menu_at(5, 5))
    assert {"Look Straight at This Face", "Swap with Another Component…", "Reset Scale"} <= set(t)


# ------------------------------------------------------------------ nothing there
def test_every_command_on_an_empty_project(win):
    from postterra_sketchmapper.ui.more_editing import COMMANDS

    undo = len(win.project._undo)
    for name, *_ in COMMANDS:
        assert win.run_command(name) in (True, False)
        win.click_at(50, 50)
        win._su_draw_move(60, 60)
        win.escape_pressed()
        win.set_mode("select")
    assert len(win.project._undo) == undo and not win.project.buildings
