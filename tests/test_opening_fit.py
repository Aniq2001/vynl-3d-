"""Doors and windows fitted to openings and panels, glue and unglue (opening_fit.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import designs as ds, opening_fit as of, solid
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project

S = (0, -1, 0)


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


def house(prj, depth=None):
    """A 10 x 6 x 4 m house; a hole right through (a tunnel, depth None) or a recess in its south wall, 2..5 x 1..3."""
    b = prj.add_building(box(0, 0, 10, 6), 4, base_z=0.0)
    prj.draw_on_face(b.id, (3, 0, 2), S, [(2, 0, 1), (5, 0, 1), (5, 0, 3), (2, 0, 3)])
    prj.push_pull_face(b.id, (3, 0, 2), S, -6.0 if depth is None else -depth)
    return prj.building(b.id)


def box_model(prj, poly=box(20, 20, 21, 20.1), z0=0.0, z1=2.0):
    v, f, _ = solid.Solid.from_prism(poly, z0, z1).triangles()
    return prj._add_geo_model("Door", [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name="d")], "x")


def bounds(prj, mids):
    b = [prj.model(i).bounds() for i in mids]
    return np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0)


def test_a_hole_a_recess_and_a_panel_are_found(prj):
    b = house(prj)
    hole = of.place_under(prj, (3, -10, 2), (0, 1, 0))
    assert hole.kind == "hole" and hole.exact and (hole.w, hole.h) == pytest.approx((3, 2)) and hole.bid == b.id
    assert np.allclose(hole.corner, (2, 0, 1)) and np.allclose(hole.right, (1, 0, 0))
    side = of.place_under(prj, (9, -10, 2), (0, 1, 0), b.id, (9, 0, 2), S)
    assert side.kind == "panel" and (side.w, side.h) == pytest.approx((10, 4))
    prj.undo()
    prj.push_pull_face(b.id, (3, 0, 2), S, -0.2)
    back = of.place_under(prj, (3, -10, 2), (0, 1, 0), b.id, (3, 0.2, 2), S)
    assert back.kind == "recess" and np.allclose(back.corner, (2, 0.2, 1))
    top = of.place_under(prj, (3, 3, 20), (0, 0, -1), b.id, (3, 3, 4), (0, 0, 1))
    assert top is None


def test_a_model_is_stretched_into_the_hole(prj):
    house(prj)
    m = box_model(prj)
    steps = len(prj._undo)
    got = of.fit(prj, [], [m.id], of.place_under(prj, (3, -10, 2), (0, 1, 0)))
    lo, hi = bounds(prj, [m.id])
    assert np.allclose(lo, (2, 0, 1)) and np.allclose(hi, (5, 0.1, 3)) and len(prj._undo) == steps + 1
    assert got["kind"] == "hole" and got["exact"]
    prj.undo()
    assert np.allclose(bounds(prj, [m.id])[0], (20, 20, 0))


def test_a_placed_window_design_fits_a_panel_on_a_turned_wall(prj):
    key = next(k for k in ds.BY_KEY if ds.BY_KEY[k].place == "wall")
    import shapely.affinity as aff

    b = prj.add_building(aff.rotate(box(0, 0, 10, 6), 30, origin=(0, 0)), 4, base_z=0.0)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)

    def w(x, y, z):
        return (x * c - y * s, x * s + y * c, z)
    n = w(0, -1, 0)
    _b, g, _m = ds.place_in_wall(prj, key, b.id, w(3, 0, 1.5), n)
    prj.draw_on_face(b.id, w(8, 0, 2), n, [w(7, 0, 1), w(9, 0, 1), w(9, 0, 3), w(7, 0, 3)])
    panel = of.place_under(prj, w(8, -10, 2), w(0, 1, 0), b.id, w(8, 0, 2), n)
    assert (panel.w, panel.h) == pytest.approx((2, 2))
    bids, mids = prj.group_items(g.id)
    of.fit(prj, bids, mids, panel)
    P = prj._items_points(bids, mids)
    x, z = P[:, 0] * c + P[:, 1] * s, P[:, 2]
    assert (x.min(), x.max(), z.min(), z.max()) == pytest.approx((7, 9, 1, 3), abs=1e-6)
    assert of.wall_of(prj, prj.group(g.id))[0] == b.id


def test_what_cannot_be_fitted(prj):
    b = house(prj)
    hole = of.place_under(prj, (3, -10, 2), (0, 1, 0))
    with pytest.raises(ValueError, match="Select a door"):
        of.fit(prj, [], [], hole)
    with pytest.raises(ValueError, match="Buildings"):
        of.fit(prj, [b.id], [], hole)
    with pytest.raises(ValueError, match="one door"):
        of.fit(prj, [], [box_model(prj).id, box_model(prj).id], hole)


def window_on(prj, b):
    m = box_model(prj)
    d, g = prj.make_component([], [m.id], "Win", glue="vertical", cut_opening=True)
    a, axis = prj.glue_matrix("Win", (3, 0, 1), S)
    return prj.place_component("Win", a, glue_axis=axis)


def test_glue_keeps_it_on_the_wall_and_unglue_lets_go(prj):
    b = prj.add_building(box(0, 0, 10, 6), 4, base_z=0.0)
    g = window_on(prj, b)
    bids, mids = prj.group_items(g.id)
    n = of.glued_normal(prj, bids, mids)
    assert np.allclose(n, S) and np.allclose(of.along((1, -2, .5), n), (1, 0, .5))
    assert len(prj.component_openings()) == 2
    steps = len(prj._undo)
    assert of.unglue(prj, bids, mids) == 1 and len(prj._undo) == steps + 1
    assert of.glued_normal(prj, bids, mids) is None and len(prj.component_openings()) == 1
    with pytest.raises(ValueError, match="Nothing here"):
        of.unglue(prj, bids, mids)
    prj.move_items(bids, mids, 1, -0.4, 0)
    assert prj._glue_axis_of(prj.definition("Win")) != (0, 0, 0)
    assert of.glue(prj, bids, mids) == 1
    assert prj.group(g.id).matrix[1, 3] == pytest.approx(0) and of.glued_normal(prj, bids, mids) is not None
    prj.undo()
    assert prj.group(g.id).matrix[1, 3] == pytest.approx(-0.4) and not any(prj.group(g.id).glue_axis)


def mouse(at, eye=(3, -20, 6)):
    """The ray of a mouse over the point *at*."""
    o = np.array(eye, float)
    ray = np.array(at, float) - o
    return o, ray / np.linalg.norm(ray)


def test_the_wall_under_the_mouse(prj):
    b = prj.add_building(box(0, 0, 10, 6), 4, base_z=0.0)
    g = window_on(prj, b)
    bids, mids = prj.group_items(g.id)
    held = g.matrix[:3, 3] + (.5, -.1, .5)  # a point 10 cm in front of the wall
    walls = of.walls_for(prj, bids, mids, held)

    def under(at, seen, eye=(3, -20, 6), walls=walls):
        return walls.under(*mouse(at, eye), seen=None if seen is None else np.array(seen, float))
    assert np.allclose(under((7, -.1, 2), (7, 0, 2)), (7, -.1, 2))  # that point, still 10 cm in front of the wall
    assert np.allclose(under((3.5, -.1, 2), (3.6, 6, 1)), (3.5, -.1, 2))  # seen through the hole the window cuts
    assert np.allclose(under((3.5, -.1, 2), None), (3.5, -.1, 2))  # (the sky through it)
    assert under((7, -.1, 2), (7, 5, 1)) is None  # the wall is not there to see: cut away by a section plane
    assert under((7, -.1, 2), (6.6, -3, 2.6)) is None and under((7, -.1, 2), (7, -.4, 2.1)) is None  # a crate before it
    assert under((12, -.1, 2), None) is None and under((7, -.1, 5), None) is None  # beside, above it
    assert under((7, -.1, 2), (7, 6, 2), eye=(3, 30, 6)) is None  # from behind
    assert under((7, -.1, 2), (7, 0, 2), walls=of.walls_for(prj, bids, mids, held, skip={b.id})) is None
    of.unglue(prj, bids, mids)
    assert of.walls_for(prj, bids, mids, held) is None


def test_a_doorway_is_wall_and_a_porch_is_not(prj):
    """A doorway, 1 m wide from the floor up, leaves a gap in the wall's outline. What is seen in it is its back, 20 cm
    behind the wall; a porch as wide has its own wall, 2 m behind."""
    b = prj.add_building(box(0, 0, 10, 6), 4, base_z=0.0)
    g = window_on(prj, b)
    ids, held = prj.group_items(g.id), g.matrix[:3, 3] + (.5, -.1, .5)
    for deep, y in ((.2, -.1), (2, 1.9)):
        prj.draw_on_face(b.id, (6.5, 0, 1), S, [(6, 0, 0), (7, 0, 0), (7, 0, 2.1), (6, 0, 2.1)])
        prj.push_pull_face(b.id, (6.5, 0, 1), S, -deep)
        ray = mouse((6.5, deep, 1), eye=(6.5, -20, 1))
        assert np.allclose(of.walls_for(prj, *ids, held).under(*ray, seen=np.array((6.5, deep, 1))), (6.5, y, 1))
        prj.undo(), prj.undo()


def test_a_balcony_is_held_in_front_of_what_stands_under_it(prj):
    """1.2 m out: the mouse on its front edge sees the hedge behind it and the wall not at all."""
    b = prj.add_building(box(0, 0, 10, 6), 4, base_z=0.0)
    g = window_on(prj, b)
    walls = of.walls_for(prj, *prj.group_items(g.id), g.matrix[:3, 3] + (.5, -1.2, 1))
    ray = mouse((6, -1.2, 2), eye=(6, -6, 12))
    seen = ray[0] + ray[1] * ((ray[0][2] - 1.5) / -ray[1][2])  # the top of a hedge, 1.5 m high
    assert -1.1 < seen[1] < -.9 and np.allclose(walls.under(*ray, seen=seen), (6, -1.2, 2))


def test_a_loggia_has_a_wall_of_its_own(prj):
    """1.5 m deep, upstairs: a window at its back does not come out to the front; one that stands in the mouth stays."""
    b = prj.add_building(box(0, 0, 16, 8), 7, base_z=0.0)
    prj.draw_on_face(b.id, (8, 0, 5), S, [(5, 0, 3.5), (11, 0, 3.5), (11, 0, 6.5), (5, 0, 6.5)])
    prj.push_pull_face(b.id, (8, 0, 5), S, -1.5)
    g = window_on(prj, b)
    ids, at = prj.group_items(g.id), g.matrix[:3, 3].copy()
    ray, seen = mouse((8, 1.5, 5), eye=(8, -20, 6)), np.array((8, 1.5, 5))
    assert of.walls_for(prj, *ids, at + (.5, -.1, .5)).under(*ray, seen=seen)[1] == pytest.approx(1.4)
    prj.move_items([], ids[1], 4, 0, 3.5)
    assert of.walls_for(prj, *ids, at + (4.5, -.1, 4)).under(*ray, seen=seen)[1] == pytest.approx(-.1)


def test_unglued_is_kept_in_the_file(prj, tmp_path):
    b = prj.add_building(box(0, 0, 10, 6), 4, base_z=0.0)
    g = window_on(prj, b)
    of.unglue(prj, *prj.group_items(g.id))
    prj.save(tmp_path / "a.ptsm")
    q = Project.open(tmp_path / "a.ptsm")
    assert tuple(q.group(g.id).glue_axis) == (0, 0, 0) and len(q.component_openings()) == 1
