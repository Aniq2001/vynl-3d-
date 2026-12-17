"""Cut and fill (earthwork.py) and the ground with break lines (breaklines.py), against sums done by hand."""
import csv

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import breaklines, earthwork
from postterra_sketchmapper.sandbox import grid_terrain
from postterra_sketchmapper.survey.ground import ground_from_points
from postterra_sketchmapper.survey.model import SurveyPoints


def flat(x0, y0, x1, y1, z):
    V = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    return V, np.array([[0, 1, 2], [0, 2, 3]])


def plane(x0, y0, x1, y1, f, step=1.0):
    V, F = grid_terrain(x0, y0, x1, y1, 0.0, step)
    V = np.asarray(V, float).copy()
    V[:, 2] = f(V[:, 0], V[:, 1])
    return V, F


def test_flat_ground_to_a_level():
    r = earthwork.work_out(flat(0, 0, 20, 10, 3.0), 2.5).figures  # 20 x 10 x 0.5
    assert r["cut"] == pytest.approx(100, abs=1e-9) and r["fill"] == 0 and r["area"] == pytest.approx(200)
    r = earthwork.work_out(flat(0, 0, 20, 10, 3.0), 3.25, box(5, 2, 9, 6)).figures  # 4 x 4 x 0.25
    assert r["fill"] == pytest.approx(4, abs=1e-9) and r["cut"] == 0 and r["net"] == pytest.approx(-4)


def test_a_slope_balances_and_each_half_is_a_wedge():
    # z = x / 10 over 20 x 10 m, to level 1: two wedges of 10 x 10 x 1 / 2 = 50 m3
    now = plane(0, 0, 20, 10, lambda x, y: x / 10, 3.0)
    f = earthwork.work_out(now, 1.0).figures
    assert f["cut"] == pytest.approx(50, abs=1e-9) and f["fill"] == pytest.approx(50, abs=1e-9)
    assert f["cut area"] == pytest.approx(100) and f["fill area"] == pytest.approx(100)
    assert f["mean now"] == pytest.approx(1) and f["deepest cut"] == pytest.approx(1)
    # the level 0.5: cut is the triangle 15 x 1.5 / 2 x 10 = 112.5, fill 5 x 0.5 / 2 x 10 = 12.5
    f = earthwork.work_out(now, 0.5).figures
    assert (f["cut"], f["fill"]) == (pytest.approx(112.5), pytest.approx(12.5)) and f["net"] == pytest.approx(100)


def test_outline_with_a_hole_at_real_coordinates():
    e, n = 412_345.0, 171_234.0
    now = plane(e - 20, n - 20, e + 20, n + 20, lambda x, y: 0.1 * (x - e) + 0.05 * (y - n) + 30, 2.3)
    lot = box(e - 7.3, n - 5.1, e + 8.2, n + 6.4).difference(box(e - 1, n - 1, e + 2, n + 1.5))
    c = lot.centroid
    f = earthwork.work_out(now, 20.0, lot).figures  # all cut: area x height at the middle
    assert f["cut"] == pytest.approx(lot.area * (10 + 0.1 * (c.x - e) + 0.05 * (c.y - n)), rel=1e-9)
    assert f["area"] == pytest.approx(lot.area, rel=1e-9) and f["missing"] == pytest.approx(0, abs=1e-6)


def test_a_pyramid_between_two_grounds():
    V = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [5, 5, 6.0]])
    hill = V, np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    level = plane(-3, -3, 13, 13, lambda x, y: 0 * x, 0.7)
    f = earthwork.work_out(hill, level).figures  # 10 x 10 x 6 / 3
    assert f["cut"] == pytest.approx(200, abs=1e-6) and f["fill"] == pytest.approx(0, abs=1e-9)
    f = earthwork.work_out(level, hill, Polygon([(-3, -3), (13, -3), (13, 13), (-3, 13)])).figures
    assert f["fill"] == pytest.approx(200, abs=1e-6)
    assert f["missing"] == pytest.approx(16 * 16 - 100, abs=1e-6)  # outside the hill there is nothing to compare
    f = earthwork.work_out(hill, 3.0).figures  # its top half: (1/2)^3 of it above
    assert f["cut"] == pytest.approx(25) and f["fill"] == pytest.approx(300 - 200 + 25)


def test_two_rough_grounds_agree_with_a_fine_grid_of_samples():
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    rng = np.random.default_rng(3)
    G = []
    for _ in range(2):
        P = np.vstack([rng.uniform(0, 30, (400, 2)), [[-1, -1], [31, -1], [31, 31], [-1, 31]]])
        G.append(ground_from_points(np.column_stack([P, np.sin(P[:, 0] / 4) + rng.normal(0, 0.2, len(P))])))
    lot = Point(15, 15).buffer(11)
    r = earthwork.work_out(*G, lot)
    g = (np.arange(1500) + 0.5) / 1500 * 22 + 4
    X, Y = np.meshgrid(g, g)
    d = np.subtract(*[LinearTriInterpolator(Triangulation(V[:, 0], V[:, 1], F), V[:, 2])(X, Y).filled(np.nan)
                      for V, F in G])
    import shapely

    d = d[shapely.contains_xy(lot, X, Y)] * (22 / 1500) ** 2
    assert r.figures["cut"] == pytest.approx(d[d > 0].sum(), rel=2e-3)
    assert r.figures["fill"] == pytest.approx(-d[d < 0].sum(), rel=2e-3)
    assert r.figures["area"] == pytest.approx(lot.area, rel=1e-6)
    rows = np.array(earthwork.by_squares(r, 5.0))  # the squares add up to the same
    np.testing.assert_allclose(rows[:, 2:5].sum(axis=0), [r.figures[k] for k in ("area", "cut", "fill")], rtol=1e-6)


def test_csv_and_report(tmp_path):
    r = earthwork.work_out(plane(0, 0, 20, 10, lambda x, y: x / 10), 1.0, box(0, 0, 25, 10))
    assert earthwork.save_csv(r, tmp_path / "c.csv", (1000, 2000, 5)) == 8
    with open(tmp_path / "c.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[1][:2] == ["1002.50", "2002.50"] and rows[-1][0] == "Total" and len(rows) == 10
    assert sum(float(x[3]) for x in rows[1:-1]) == pytest.approx(50, abs=0.01) and float(rows[-1][6]) == 6
    text = earthwork.report(r, "Terrain", "level 1 m", "a lot", "Site")
    assert "Cut (earth to take away): 50.00 m³" in text and "balance at level 1.000 m" in text
    assert "Not counted: 50.00 m²" in text and "(they balance)" in text


def test_bad_grounds_are_said_in_plain_words():
    cube = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4]])
    with pytest.raises(ValueError, match="over itself"):
        earthwork.work_out((cube, F), 0.5)
    with pytest.raises(ValueError, match="no triangles"):
        earthwork.work_out((np.zeros((0, 3)), np.zeros((0, 3), int)), 0.5)
    with pytest.raises(ValueError, match="does not reach"):
        earthwork.work_out(flat(0, 0, 1, 1, 0), 0.5, box(5, 5, 6, 6))
    with pytest.raises(ValueError, match="do not lie over"):
        earthwork.work_out(flat(0, 0, 1, 1, 0), flat(5, 5, 6, 6, 0))


def test_grid_ground_leaves_gaps_out():
    Z = np.arange(12, dtype=float).reshape(4, 3)
    Z[0, 0] = np.nan
    V, F = earthwork.grid_ground((10, 20), 2.0, Z)
    assert len(V) == 12 and len(F) == 10 and tuple(V[4]) == (13, 23, 4)  # two of the twelve touch the gap


# ------------------------------------------------------------------------------------------------- break lines
def sides(F):
    return {tuple(sorted(e)) for t in F.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}


def height(V, F, x, y):
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    return float(LinearTriInterpolator(Triangulation(V[:, 0], V[:, 1], F), V[:, 2])(x, y))


def test_a_ridge_stays_a_ridge():
    # points far from the ridge on both sides, so that plain triangles cross it
    pts = np.array([[x, y, 0.0] for x in np.arange(0, 41, 2.0) for y in (-1.5, 1.5)])
    ridge = np.array([[0, 0, 2.0], [40, 0, 2.0]])
    V, F, added = breaklines.ground(pts, [ridge])
    assert added > 0
    for x in np.linspace(0.1, 39.9, 23):
        assert height(V, F, x, 0) == pytest.approx(2, abs=1e-6)
    on = np.flatnonzero(np.abs(V[:, 1]) < 1e-9)
    assert np.abs(V[on, 2] - 2).max() < 1e-12
    Vp, Fp = ground_from_points(np.vstack([pts, ridge]))
    assert height(Vp, Fp, 20.3, 0) < 1  # the plain triangles lose it


def test_random_lines_are_all_kept():
    rng = np.random.default_rng(5)
    for _ in range(25):
        pts = np.column_stack([rng.uniform(0, 100, (300, 2)), rng.uniform(0, 5, 300)])
        hub = np.array([50, 50, 3.0])
        lines = [np.array([hub, hub + [*(rng.uniform(5, 45) * np.array([np.cos(a), np.sin(a)])), rng.uniform(-2, 2)]])
                 for a in np.sort(rng.uniform(0, 2 * np.pi, 7))]
        V, F, _n = breaklines.ground(pts, lines)
        for ln in lines:
            for t in (0.21, 0.5, 0.83):
                q = ln[0] + t * (ln[1] - ln[0])
                # a survey point within 1 mm of the line has its own height; none here
                assert height(V, F, q[0], q[1]) == pytest.approx(q[2], abs=1e-6)
        a = np.abs(earthwork._area2(V[F])).sum() / 2
        from shapely import MultiPoint

        assert a == pytest.approx(MultiPoint(V[:, :2]).convex_hull.area, rel=1e-9)


def test_lines_that_cross_and_points_on_lines():
    pts = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0], [5, 10, 1.0]])
    a, b = np.array([[0, 10, 1], [20, 10, 1.0]]), np.array([[10, 0, 1], [10, 20, 1.0]])
    V, F, _n = breaklines.ground(pts, [a, b])
    assert height(V, F, 10, 10) == pytest.approx(1) and height(V, F, 3, 10) == pytest.approx(1)
    b[:, 2] = 3
    with pytest.raises(ValueError, match="cross at 10.00, 10.00 with 2.00 m"):
        breaklines.ground(pts, [a, b])
    with pytest.raises(ValueError, match="one line"):
        breaklines.ground(np.zeros((0, 3)), [np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0.0]])])
    with pytest.raises(ValueError, match="at least three"):
        breaklines.ground(pts[:2], [])
    with pytest.raises(ValueError, match="too short"):
        breaklines.ground(pts, [a], 0.5)


def test_codes_join_in_order_and_long_steps_start_anew():
    xyz = np.array([[0, 0, 1], [9, 9, 9], [5, 0, 1], [10, 0, 1], [100, 0, 1], [105, 0, 1.0]])
    s = SurveyPoints(1, "a", list("abcdef"), xyz, ["K1", "T", "K1", "K1 ", "K1", "K1"])
    assert [len(x) for x in breaklines.coded_lines([s], ["K1", "T", "none"])] == [5]
    assert [len(x) for x in breaklines.coded_lines([s], ["K1"], 20)] == [3, 2]
