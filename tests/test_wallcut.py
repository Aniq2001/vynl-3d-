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
