"""The Cut tool's geometry (wallcut.py): the four shapes drawn on a face, and cutting them into a building."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.solid import FaceError


def max_turn_deg(c) -> float:
    """The largest angle (degrees) between one side of a closed outline and the next."""
    d = np.roll(c, -1, axis=0) - c
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = (np.roll(a, -1) - a + math.pi) % (2 * math.pi) - math.pi
    return float(np.degrees(np.abs(turn)).max())


def index_of(c, p) -> int:
    return int(np.argmin(np.hypot(c[:, 0] - p[0], c[:, 1] - p[1])))


# ---------------------------------------------------------------- the four shapes
def test_circle_gets_more_sides_as_it_grows():
    assert len(wc.circle_outline((0, 0), 0.2)) == 48
    assert len(wc.circle_outline((0, 0), 0.5)) == 79  # ceil(2π·0.5 / 0.04)
    assert len(wc.circle_outline((0, 0), 3.0)) == 144


def test_circle_is_round_and_counter_clockwise():
    c = wc.circle_outline((1, 2), 0.5)
    assert np.allclose(np.hypot(c[:, 0] - 1, c[:, 1] - 2), 0.5)
    assert Polygon(c).exterior.is_ccw
    assert Polygon(c).area == pytest.approx(math.pi * 0.25, rel=0.002)


def test_square_from_two_corners_in_any_order_and_kept_square():
    assert Polygon(wc.square_outline((2, 1), (0, 0))).bounds == (0, 0, 2, 1)
    assert Polygon(wc.square_outline((0, 0), (2, -1), square=True)).bounds == (0, -2, 2, 0)
    assert Polygon(wc.square_outline((0, 0), (2, 1))).exterior.is_ccw
    assert Polygon(wc.square_outline((2, 1), (0, 0))).exterior.is_ccw


def test_curve_runs_through_every_point_and_bends_softly():
    pts = [(0, 0), (2, 0), (2, 2), (0, 2)]
    c = wc.curve_outline(pts)
    assert all(np.min(np.hypot(*(c - np.array(p)).T)) < 1e-9 for p in pts)
    assert Polygon(c).is_valid and Polygon(c).exterior.is_ccw
    assert max_turn_deg(c) < 20.0


def test_curve_straight_sides_stay_straight():  # an arched window: flat bottom and jambs, a round top
    pts = [(0, 0), (2, 0), (2, 1.5), (1, 2.5), (0, 1.5)]
    c = wc.curve_outline(pts, straight={0, 1, 4})
    i = index_of(c, (0, 0))
    assert np.allclose(c[(i + 1) % len(c)], (2, 0))  # nothing between the bottom corners
    j = index_of(c, (2, 0))
    assert np.allclose(c[(j + 1) % len(c)], (2, 1.5))  # the right jamb is one straight side
    assert Polygon(c).area > 2 * 1.5  # the round top adds to the rectangle
    assert Polygon(c).exterior.is_ccw


def test_curve_drawn_clockwise_comes_out_counter_clockwise():
    c = wc.curve_outline([(0, 0), (0, 2), (2, 2), (2, 0)])
    assert Polygon(c).exterior.is_ccw and Polygon(c).is_valid


def test_free_draw_drops_jitter_smooths_and_closes():
    t = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    pts = np.column_stack([np.cos(t), np.sin(t)]) + np.random.default_rng(1).normal(0, 0.002, (400, 2))
    out = wc.free_outline(pts)
    assert Polygon(out).is_valid and Polygon(out).exterior.is_ccw
    assert 30 <= len(out) < 400
    assert Polygon(out).area == pytest.approx(math.pi, rel=0.03)


def test_free_draw_figure_eight_keeps_the_bigger_loop():
    big = [(math.cos(a) * 2 + 2, math.sin(a) * 2) for a in np.linspace(math.pi, -math.pi, 60)]
    small = [(math.cos(a) * 0.5 - 0.5, math.sin(a) * 0.5) for a in np.linspace(0, 2 * math.pi, 30)]
    out = wc.free_outline(big + small)
    assert Polygon(out).is_valid and Polygon(out).area == pytest.approx(math.pi * 4, rel=0.05)


@pytest.mark.parametrize("fn, args", [(wc.free_outline, ([(0, 0), (0.001, 0)],)),
                                      (wc.square_outline, ((0, 0), (0.005, 2))),
                                      (wc.circle_outline, ((0, 0), 0.004)),
                                      (wc.curve_outline, ([(0, 0), (1, 0)],))])
def test_tiny_shapes_are_refused(fn, args):
    with pytest.raises(FaceError):
        fn(*args)


# ---------------------------------------------------------------- cutting a shape into a building
from shapely.geometry import box  # noqa: E402

from postterra_sketchmapper.modeling import regular_polygon  # noqa: E402
from postterra_sketchmapper.solid import Solid  # noqa: E402
from postterra_sketchmapper.ui import facetools  # noqa: E402

SOUTH = (0.0, -1.0, 0.0)
CIRCLE_AREA = Polygon(wc.circle_outline((5, 3), 1)).area


def block():
    return Solid.from_prism(box(0, 0, 10, 8), 0.0, 6.0)


def on_south(xz):
    xz = np.asarray(xz, float)
    return np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])


def ring(centre, r):
    return on_south(wc.circle_outline(centre, r))


def rect3d(a, b):
    return on_south(wc.square_outline(a, b))


def roof_ring(centre, r):
    c = wc.circle_outline(centre, r)
    return np.column_stack([c, np.full(len(c), 6.0)])


def south_plan(s=None, outline=None):
    s = block() if s is None else s
    f = s.face_at((5, 0, 3), SOUTH)
    return s, wc.plan_cut(s, f, ring((5, 3), 1) if outline is None else outline)


def test_circle_pushed_in_is_a_closed_recess():
    s, plan = south_plan()
    out = wc.cut(s, plan, -0.3)
    assert out.is_closed() and out.volume() == pytest.approx(480 - CIRCLE_AREA * 0.3, rel=1e-6)
    assert len(out.zones) == 1 and out.zones[0].kind == "wall" and out.zones[0].depth == pytest.approx(-0.3)
    assert plan.inside and plan.kind == "wall" and plan.through_reason is None


def test_circle_pulled_out_is_a_closed_bump():
    s, plan = south_plan()
    out = wc.cut(s, plan, 0.4)
    assert out.is_closed() and out.volume() == pytest.approx(480 + CIRCLE_AREA * 0.4, rel=1e-6)
    assert out.heights()[1] == pytest.approx(6.0)


def test_through_a_block_makes_a_tunnel():
    s, plan = south_plan()
    assert plan.thickness == pytest.approx(8.0) and plan.max_depth == pytest.approx(7.98)
    out = wc.cut(s, plan, 0.0, through=True)
    assert out.is_closed() and out.volume() == pytest.approx(480 - CIRCLE_AREA * 8.0, rel=1e-6)
    north = out.face_at((5, 8, 0.5), (0, 1, 0))
    assert len(out.faces[north]) == 2  # the hole comes out in the north wall
    assert out.zones[0].through and out.zones[0].depth == pytest.approx(-8.0)
    assert out.heights()[1] == pytest.approx(6.0)
    tunnel = [f for f in range(len(out.faces)) if 0.01 < out.centroid(f)[1] < 7.99 and 1.9 < out.centroid(f)[2] < 4.1]
    assert tunnel and not any(out.roof_faces()[tunnel])  # the tunnel's floor looks like the wall


def test_through_is_refused_with_a_reason():
    s, touching = south_plan(outline=rect3d((0, 1), (2, 3)))  # runs onto the west edge
    assert touching.through_reason == "Leave 2 cm of wall round a hole through"
    stepped = Solid.from_prism(Polygon([(0, 0), (10, 0), (10, 8), (5, 8), (5, 7), (0, 7)]), 0.0, 6.0)
    _s, across = south_plan(stepped)
    assert across.through_reason == "The back isn't one flat wall behind the shape"
    with pytest.raises(FaceError):
        wc.cut(stepped, across, 0.0, through=True)
    on_roof = wc.plan_cut(s, s.face_at((5, 4, 6), (0, 0, 1)), roof_ring((5, 4), 1))
    assert on_roof.kind == "roof"
    assert on_roof.through_reason == "A hole through goes through a wall, not a roof or floor"


def test_a_door_to_the_floor_keeps_a_2cm_sill_and_the_footprint():
    s, plan = south_plan(outline=rect3d((4, 0), (5, 2.1)))
    assert plan.points3d()[:, 2].min() == pytest.approx(0.02)
    out = wc.cut(s, plan, -0.3)
    assert out.is_closed() and out.footprint().area == pytest.approx(80.0)
    assert out.volume() == pytest.approx(480 - 1.0 * 2.08 * 0.3, rel=1e-6)


def test_a_push_past_the_back_stops_2cm_short():
    s, plan = south_plan()
    out = wc.cut(s, plan, -9.0)
    assert out.is_closed() and out.volume() == pytest.approx(480 - CIRCLE_AREA * 7.98, rel=1e-6)


def test_a_cut_over_an_earlier_cut_stays_closed():
    s, plan = south_plan()
    one = wc.cut(s, plan, -0.3)
    g = one.face_at((6.8, 0, 3.0), SOUTH)
    two = wc.cut(one, wc.plan_cut(one, g, rect3d((5.5, 2), (7, 4))), -0.2)
    assert two.is_closed() and len(two.zones) == 2 and two.volume() < one.volume()


def test_a_shape_on_a_16_sided_wall_is_cut_to_its_facet():
    t = Solid.from_prism(regular_polygon((0, 0), 8.0, sides=16), 0.0, 10.0)
    a = math.radians(11.25)
    f = max(range(len(t.faces)), key=lambda g: float(t.normal(g) @ [math.cos(a), math.sin(a), 0.0]))
    poly, o, u, v = t.polygon2d(f)
    c = poly.centroid
    xy = wc.circle_outline((c.x, c.y), 2.0)  # wider than the facet (3.12 m)
    out = wc.cut(t, wc.plan_cut(t, f, o + xy[:, :1] * u + xy[:, 1:] * v), -0.3)
    assert out.is_closed() and out.volume() < t.volume()


def test_round_cut_sides_draw_no_lines():
    s, plan = south_plan()
    for l in facetools.solid_edge_lines(wc.cut(s, plan, -0.3), lift=0.0):
        mid = (l[:-1] + l[1:]) / 2
        near = (mid[:, 0] > 3.9) & (mid[:, 0] < 6.1) & (mid[:, 2] > 1.9) & (mid[:, 2] < 4.1)
        assert not np.any(near & (np.abs(np.diff(l[:, 1])) > 1e-3)), "a line runs along the hole's sides"
