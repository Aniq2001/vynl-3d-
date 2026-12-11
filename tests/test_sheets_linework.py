"""The hidden-line engine of drawing sheets (sheets.linework): which parts of each edge are seen, which hidden."""
from __future__ import annotations

import time

import numpy as np
import pytest
from sheets_fixtures import box_mesh

from postterra_sketchmapper.sheets import linework
from postterra_sketchmapper.sheets.linework import (
    BARY_TOL, DET_MIN, MIN_LEN, RESOLUTION, SAMPLE_SPACING, Projection, clip_line, clip_triangles, hidden_spans,
    spans_numpy,
)

RECT = (-300.0, -300.0, 300.0, 300.0)

# a box's 12 edges as pairs of its 8 corners (box_mesh's order): bottom ring, top ring, uprights
_BOX_EDGES = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)])


def _box(*corners):
    """A box as triangles (12, 3, 3) and feature edges (12, 2, 3)."""
    V, F = box_mesh(*corners)
    return V[F], V[_BOX_EDGES]


def _hidden(points, tris, look, clip=None, tmin=1e-3):
    """Brute force of rule 4 over every triangle, no grid: is anything between each point and the viewer?
    With *clip* (origin, normal) the triangles are not cut: a hit counts only on the kept side of the plane."""
    p = np.asarray(points, dtype=float).reshape(-1, 1, 3)
    T = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
    d = -np.asarray(look, dtype=float)
    a, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) >= 1e-12
    a, e1, e2, pv, det = a[ok], e1[ok], e2[ok], pv[ok], det[ok]
    s = p - a
    u = np.einsum("ntk,tk->nt", s, pv) / det
    q = np.cross(s, e1)
    v = q @ d / det
    t = np.einsum("ntk,tk->nt", q, e2) / det
    hit = (u >= -1e-5) & (u <= 1 + 1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5) & (t > tmin)
    if clip is not None:
        o, n = (np.asarray(c, dtype=float) for c in clip)
        hit &= (p + t[..., None] * d - o) @ n >= 0
    return hit.any(axis=1)


def _rows(spans, i):
    return spans[spans[:, 0] == i]


def test_constants():
    assert (SAMPLE_SPACING, RESOLUTION, MIN_LEN, BARY_TOL, DET_MIN) == (0.5, 0.05, 0.02, 1e-5, 1e-12)


def test_projection_axes_and_mapping():
    p = Projection.plan((1, 2, 3), 50)
    assert p.k == 20 and np.allclose(p.look, [0, 0, -1]) and np.allclose(p.right, [1, 0, 0])
    assert np.allclose(p.up, [0, 1, 0])
    assert np.allclose(p.to_view([[2, 4, 0]]), [[20, 40]]) and np.allclose(p.depth([[2, 4, 0]]), [3])
    north = Projection.side((0, 0, 0), (0, 2), 100)
    assert np.allclose(north.look, [0, 1, 0]) and np.allclose(north.right, [1, 0, 0])
    assert np.allclose(north.up, [0, 0, 1]) and north.k == 10
    east = Projection.side((0, 0, 0), (1, 0), 100)          # looking east, north is on the left
    assert np.allclose(east.right, [0, -1, 0])
    assert np.allclose(east.to_view([[5, -2, 3]]), [[20, 30]]) and np.allclose(east.depth([[5, -2, 3]]), [5])
    for bad in [(0, 0), (1e-12, -1e-12)]:
        with pytest.raises(ValueError, match="too short"):
            Projection.side((0, 0, 0), bad, 100)
    with pytest.raises(ValueError, match="numbers"):
        Projection.side((0, 0, 0), (np.nan, 1), 100)


def test_clip_triangles_keeps_the_side_the_normal_points_to():
    tri = np.array([[[0, 0, 0], [2, 0, 0], [0, 2, 0]]], dtype=float)

    def area(t):
        return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)

    assert np.array_equal(clip_triangles(tri, (5, 0, 0), (-1, 0, 0)), tri)          # all kept, unchanged
    assert clip_triangles(tri, (-1, 0, 0), (-1, 0, 0)).shape == (0, 3, 3)          # all cut away
    two = clip_triangles(tri, (1, 0, 0), (-1, 0, 0))                                # keep x <= 1: a quad
    assert two.shape == (2, 3, 3) and area(two) == pytest.approx(1.5) and (two[..., 0] <= 1 + 1e-12).all()
    one = clip_triangles(tri, (1, 0, 0), (1, 0, 0))                                 # keep x >= 1: a corner
    assert one.shape == (1, 3, 3) and area(one) == pytest.approx(0.5)
    assert np.allclose(one[0], [[1, 0, 0], [2, 0, 0], [1, 1, 0]])                   # same winding as before
    many = clip_triangles(np.concatenate([tri, tri + 10, tri]), (1, 0, 0), (-1, 0, 0))
    assert many.shape == (4, 3, 3) and np.array_equal(many[:2], two) and np.array_equal(many[2:], two)


def test_clip_line_is_liang_barsky():
    assert clip_line((0, 0), (10, 0), (2, -1, 5, 1)) == pytest.approx((0.2, 0.5))
    assert clip_line((10, 0), (0, 0), (2, -1, 5, 1)) == pytest.approx((0.5, 0.8))
    assert clip_line((0, 2), (10, 2), (2, -1, 5, 1)) is None
    assert clip_line((3, 0), (3, 0), (2, -1, 5, 1)) == (0.0, 1.0)
    assert clip_line((0, 0), (1, 0), (2, -1, 5, 1)) is None


def test_box_elevation_back_edges_are_hidden():
    tris, edges = _box(0, 0, 0, 10, 6, 6)
    s = hidden_spans(tris, edges, Projection.side((5, 3, 3), (0, 1), 100), RECT)
    for i in (0, 4, 8, 9):                  # the edges of the face y = 0, nearest the viewer
        assert np.allclose(_rows(s, i), [[i, 0, 1, 1]])
    for i in (2, 6, 10, 11):                # the edges of the face y = 6, behind it
        assert np.allclose(_rows(s, i), [[i, 0, 1, 0]])
    for i in (1, 3, 5, 7):                  # along Y: points on the paper
        assert len(_rows(s, i)) == 0
    assert s.dtype == np.float64 and s.shape == (8, 4)


def test_box_behind_box_is_hidden_where_covered():
    t1, e1 = _box(0, 0, 0, 10, 6, 6)
    t2, e2 = _box(5, 10, 0, 15, 16, 9)
    proj = Projection.side((7.5, 8, 4.5), (0, 1), 100)
    s = hidden_spans(np.concatenate([t1, t2]), np.concatenate([e1, e2]), proj, RECT)
    r = _rows(s, 12)                        # the back box's bottom front edge, (5, 10, 0) -> (15, 10, 0)
    assert r[:, 3].tolist() == [0.0, 1.0]
    assert r[0, 1] == 0 and r[1, 2] == 1 and r[0, 2] == r[1, 1]
    assert abs(5 + 10 * r[0, 2] - 10) * proj.k <= RESOLUTION
    assert np.allclose(_rows(s, 16), [[16, 0, 1, 1]])      # its top front edge (z = 9) rises above the front box


def test_plan_clip_keeps_below_the_cut():
    tris, edges = _box(0, 0, 0, 10, 6, 6)        # a building with its floor
    s = hidden_spans(tris, edges, Projection.plan((5, 3, 1.2), 100), RECT, clip=((0, 0, 1.2), (0, 0, -1)))
    assert sorted(set(s[:, 0].astype(int))) == [0, 1, 2, 3]       # no span on the roof edges (z = 6)
    for i in range(4):
        assert np.allclose(_rows(s, i), [[i, 0, 1, 1]])


@pytest.mark.parametrize("scale", [100, 20])
def test_a_design_far_from_the_origin_draws_the_same(scale):
    # a 10 x 6 x 6 box turned 30 degrees, cut 1.2 m up. Clipped in world coordinates far out, the cut walls' new
    # corners carried rounding off the wall planes, and those nearly edge-on walls hid their own foot edges
    V, F = box_mesh(-5, -3, 0, 5, 3, 6)
    turn = np.radians(30)
    R = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    near = None
    for off in (0.0, 1e4, 1e5, 5e5):
        shift = np.array([off, 0.6 * off, 0.0])
        W = V @ R.T + shift
        proj = Projection.plan(shift + (0, 0, 1.2), scale)
        s = spans_numpy(W[F], W[_BOX_EDGES], proj, (-400, -400, 400, 400), clip=((0, 0, 1.2), (0, 0, -1)))
        for i in range(4):                                       # the walls' feet: seen whole, in one piece
            assert np.allclose(s[s[:, 0] == i], [[i, 0, 1, 1]]), (off, s[s[:, 0] == i])
        if near is None:
            near = s
            paper = np.hypot(*(proj.to_view(W[_BOX_EDGES[:, 1]]) - proj.to_view(W[_BOX_EDGES[:, 0]])).T)
        assert s.shape == near.shape and np.array_equal(s[:, [0, 3]], near[:, [0, 3]])
        assert (np.abs(s[:, 1:3] - near[:, 1:3]) * paper[near[:, 0].astype(int), None]).max() <= RESOLUTION


def test_edges_cut_by_the_plane_keep_their_own_parameter():
    edges = np.array([[[0, 0, 0], [0, 0, 4]], [[0, 0, 4], [3, 0, 0]]], dtype=float)
    proj = Projection.side((0, 0, 0), (0, 1), 100)
    s = hidden_spans(np.zeros((0, 3, 3)), edges, proj, RECT, clip=((0, 0, 1), (0, 0, -1)))
    assert np.allclose(s, [[0, 0, 0.25, 1], [1, 0.75, 1, 1]])


def test_rect_drops_edges_outside():
    proj = Projection.plan((0, 0, 0), 100)
    edges = np.array([[[-50, 0, 0], [50, 0, 0]],      # across the frame: the middle fifth
                      [[40, 40, 0], [60, 40, 0]],     # wholly outside
                      [[0, -20, 0], [0, 0, 0]]], dtype=float)   # half in
    s = hidden_spans(np.zeros((0, 3, 3)), edges, proj, (-100, -100, 100, 100))
    assert np.allclose(s, [[0, 0.4, 0.6, 1], [2, 0.5, 1, 1]])
    far_box, _ = _box(100, 100, -5, 110, 110, -4)     # under everything but outside the frame
    assert np.array_equal(hidden_spans(far_box, edges, proj, (-100, -100, 100, 100)), s)


def _random_boxes(seed, n=30):
    rng = np.random.default_rng(seed)
    tris, edges = [], []
    for _ in range(n):
        lo = rng.uniform([0, 0, 0], [30, 30, 4])
        t, e = _box(*lo, *(lo + rng.uniform([1, 1, 1], [6, 6, 6])))
        tris.append(t)
        edges.append(e)
    return np.concatenate(tris), np.concatenate(edges)


_VIEWS = {
    "north": (Projection.side((15, 15, 4), (0, 1), 100), None),
    "east-ish": (Projection.side((15, 15, 4), (1, 0.3), 100), None),
    "plan": (Projection.plan((15, 15, 3), 100), ((0, 0, 3.0), (0, 0, -1))),
}


@pytest.mark.parametrize("view", sorted(_VIEWS))
def test_agrees_with_the_brute_force_oracle_on_random_boxes(view):
    proj, clip = _VIEWS[view]
    tris, edges = _random_boxes(7)
    start = time.perf_counter()
    s = hidden_spans(tris, edges, proj, (-400, -400, 400, 400), clip=clip)
    print(f"{view}: {len(s)} spans in {time.perf_counter() - start:.3f} s")
    i = s[:, 0].astype(int)
    a, b = edges[i, 0], edges[i, 1]
    paper = np.hypot(*(proj.to_view(b) - proj.to_view(a)).T) * (s[:, 2] - s[:, 1])
    long = paper > 0.2
    mid = a + (b - a) * ((s[:, 1] + s[:, 2]) / 2)[:, None]
    hid = _hidden(mid[long], tris, proj.look, clip)
    vis = s[long, 3] == 1
    assert not np.any(hid & vis), "a visible span is hidden"
    assert np.all(hid | vis), "a hidden span is in plain sight"
    assert vis.sum() > 50 and (~vis).sum() > 10


def _literal(tris, edges, proj, rect, clip=None):
    """Rules 0-6 read word for word, one edge and one sample at a time, every occluder tried (as the Rust twin does)."""
    tris, edges = tris - proj.anchor, edges - proj.anchor           # rule 0: anchor-relative before anything else
    if clip is not None:
        clip = (np.asarray(clip[0], dtype=float) - proj.anchor, np.asarray(clip[1], dtype=float))
    proj = Projection((0, 0, 0), proj.right, proj.up, proj.look, proj.k)
    T = clip_triangles(tris, *clip) if clip is not None else tris
    x0, y0, x1, y1 = rect
    V = proj.to_view(T.reshape(-1, 3)).reshape(-1, 3, 2)
    T = T[(V[:, :, 0].max(1) >= x0) & (V[:, :, 0].min(1) <= x1) & (V[:, :, 1].max(1) >= y0) & (V[:, :, 1].min(1) <= y1)]
    reach = 4 * max(1.0, float(np.abs(T - proj.anchor).max(initial=0))) + 10
    tmin, d = max(1e-4, 2e-6 * reach), -proj.look
    A, E1, E2 = T[:, 0] - proj.anchor, T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    P = np.cross(d, E2)
    det = (E1 * P).sum(1)

    def visible(p):
        S = (p - proj.anchor) - A
        with np.errstate(divide="ignore", invalid="ignore"):
            u, Q = (S * P).sum(1) / det, np.cross(S, E1)
            v, t = Q @ d / det, (E2 * Q).sum(1) / det
            return not np.any((np.abs(det) >= DET_MIN) & (u >= -BARY_TOL) & (u <= 1 + BARY_TOL) & (v >= -BARY_TOL)
                              & (u + v <= 1 + BARY_TOL) & (t > tmin) & (t < 2 * reach))

    rows = []
    for idx, (a, b) in enumerate(edges):
        ta, tb = 0.0, 1.0
        if clip is not None:
            da, db = ((p - clip[0]) @ np.asarray(clip[1], dtype=float) for p in (a, b))
            if da < 0 and db < 0:
                continue
            if da < 0:
                ta = da / (da - db)
            elif db < 0:
                tb = da / (da - db)
        s, e = a + (b - a) * ta, a + (b - a) * tb
        (pa, pb) = proj.to_view([s, e])
        r = clip_line(pa, pb, rect)
        if r is None:
            continue
        t0, t1 = r
        length = np.hypot(*(pb - pa)) * (t1 - t0)
        if length < MIN_LEN:
            continue
        S0, S1 = s + (e - s) * t0, s + (e - s) * t1
        n = min(max(int(np.ceil(length / SAMPLE_SPACING)), 8), 4000)
        vis = [visible(S0 + (S1 - S0) * (i / n)) for i in range(n + 1)]
        cuts = [(0.0, vis[0])]
        for i in range(n):
            if vis[i] != vis[i + 1]:
                lo, hi = i / n, (i + 1) / n
                while (hi - lo) * length > RESOLUTION:
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if visible(S0 + (S1 - S0) * mid) == vis[i] else (lo, mid)
                cuts.append(((lo + hi) / 2, vis[i + 1]))
        for k, (u0, seen) in enumerate(cuts):
            u1 = cuts[k + 1][0] if k + 1 < len(cuts) else 1.0
            if (u1 - u0) * length >= MIN_LEN:
                g0, g1 = (ta + (tb - ta) * (t0 + (t1 - t0) * u) for u in (u0, u1))
                rows.append((idx, g0, g1, float(seen)))
    return np.array(rows, dtype=float).reshape(-1, 4)


@pytest.mark.parametrize("view", ["east-ish", "plan"])
def test_matches_a_literal_reading_of_the_rules(view):
    proj, clip = _VIEWS[view]
    tris, edges = _random_boxes(23)
    rect = (-400, -400, 400, 400)
    want = _literal(tris, edges, proj, rect, clip)
    got = spans_numpy(tris, edges, proj, rect, clip)
    assert np.array_equal(got, want)


def test_grid_does_not_change_results(monkeypatch):
    tris, edges = _random_boxes(11)
    for proj, clip in _VIEWS.values():
        fine = spans_numpy(tris, edges, proj, (-400, -400, 400, 400), clip)
        monkeypatch.setattr(linework, "_GRID_CELLS", 1)           # one cell: every triangle tested
        monkeypatch.setattr(linework, "_DEPTH_FILTER", False)     # even those behind the sample
        monkeypatch.setattr(linework, "_CHUNK_PAIRS", 1000)       # in many small chunks
        coarse = spans_numpy(tris, edges, proj, (-400, -400, 400, 400), clip)
        monkeypatch.undo()
        assert np.array_equal(fine, coarse)


@pytest.mark.parametrize("tilted", [False, True])
def test_grid_keeps_grazing_hits_near_big_triangles(tilted):
    # a 1 km triangle and, behind it, edges just past its corner C = (0, y, 1000) but inside rule 4's tolerance there
    # (u = -0.9 BARY_TOL, v = 1 + 1.8 BARY_TOL): hidden, and neither the grid nor the depth filter may lose that.
    # Tilted, the hit lies 9 mm nearer the viewer than any corner and only 10.5 mm (just past tmin) before the edge.
    tri = np.array([[[0, 500 * tilted, 0], [1000, 500 * tilted, 0], [0, 0, 1000]]], dtype=float)
    u, v = -0.9 * BARY_TOL, 1 + 1.8 * BARY_TOL
    hit = tri[0, 0] + u * (tri[0, 1] - tri[0, 0]) + v * (tri[0, 2] - tri[0, 0])
    y = hit[1] + (0.0105 if tilted else 5)
    x, z = hit[0], hit[2]
    edges = np.array([[[x - 0.03, y, z], [x + 0.03, y, z]], [[x, y, z - 0.03], [x, y, z + 0.03]]])
    proj = Projection(anchor=(0, 0, 1000), right=(1, 0, 0), up=(0, 0, 1), look=(0, 1, 0), k=1000.0)
    rect = (-40, -40, 40, 40)
    got = spans_numpy(tri, edges, proj, rect)
    assert np.array_equal(got, _literal(tri, edges, proj, rect))
    assert (got[got[:, 0] == 0, 3] == 0).any() and (got[got[:, 0] == 1, 3] == 0).any()


def test_projection_must_be_a_true_parallel_projection():
    with pytest.raises(ValueError):
        Projection(anchor=(0, 0, 0), right=(1, 0, 0), up=(0, 1, 0), look=(0, 0.1, -1), k=10)
    with pytest.raises(ValueError):
        Projection(anchor=(0, 0, 0), right=(2, 0, 0), up=(0, 1, 0), look=(0, 0, -1), k=10)
    with pytest.raises(ValueError):
        Projection.plan((0, 0, 0), 0)
    assert Projection.plan((0, 0, 0), 100) == Projection.plan([0, 0, 0], 100.0)
    assert hash(Projection.plan((0, 0, 0), 100)) == hash(Projection.plan((0, 0, 0), 100))


def test_no_occluders_means_all_visible_and_no_edges_means_empty():
    tris, edges = _box(0, 0, 0, 10, 6, 6)
    proj = Projection.side((5, 3, 3), (0, 1), 100)
    s = hidden_spans(np.zeros((0, 3, 3)), edges, proj, RECT)
    assert s[:, 0].astype(int).tolist() == [0, 2, 4, 6, 8, 9, 10, 11]
    assert np.all(s[:, 3] == 1) and np.allclose(s[:, 1:3], [0, 1])
    assert hidden_spans(np.zeros((0, 3, 3)), np.zeros((0, 2, 3)), proj, RECT).shape == (0, 4)
    assert hidden_spans(tris, np.zeros((0, 2, 3)), proj, RECT).shape == (0, 4)


def test_non_finite_triangles_and_edges_are_dropped():
    tris, edges = _box(0, 0, 0, 10, 6, 6)
    # a NaN triangle, and an inf one in front of the box that would hide it all if it counted
    bad_tris = np.concatenate([tris, [[[np.nan, 0, 0], [1, 0, 0], [0, 0, 1]],
                                      [[0, -1, 0], [np.inf, -1, 0], [0, -1, 9]]]])
    bad_edges = np.concatenate([edges, [[[np.nan, 0, 0], [1, 0, 0]], [[0, 0, 0], [np.inf, 0, 0]]]])
    for proj, clip in [(Projection.side((5, 3, 3), (0, 1), 100), None),
                       (Projection.side((5, 3, 3), (0, 1), 100), ((0, 3, 0), (0, 1, 0))),
                       (Projection.plan((5, 3, 3), 100), ((0, 0, 3), (0, 0, -1)))]:
        good = hidden_spans(tris, edges, proj, RECT, clip=clip)
        with np.errstate(all="raise"):
            assert np.array_equal(hidden_spans(bad_tris, bad_edges, proj, RECT, clip=clip), good)
        assert len(good) and good[:, 0].max() < 12


def test_engine_choice(monkeypatch):
    tris, edges = _box(0, 0, 0, 10, 6, 6)
    proj = Projection.side((5, 3, 3), (0, 1), 100)
    want = spans_numpy(tris, edges, proj, RECT)
    monkeypatch.setenv("POSTTERRA_NO_RUST", "1")      # no Rust engine, even when this copy's _core has one
    assert linework._rust_fn() is None
    assert np.array_equal(hidden_spans(tris, edges, proj, RECT), want)
    assert np.array_equal(hidden_spans(tris, edges, proj, RECT, engine="numpy"), want)
    with pytest.raises(RuntimeError):
        hidden_spans(tris, edges, proj, RECT, engine="rust")
    with pytest.raises(ValueError):
        hidden_spans(tris, edges, proj, RECT, engine="gpu")

    calls = []

    def fake(t, e, anchor, right, up, look, k, rect, clip=None, cover=True):
        calls.append((t.shape, e.shape, t.flags.c_contiguous, list(anchor), list(look), k, list(rect), clip, cover))
        return spans_numpy(t.reshape(-1, 3, 3), e.reshape(-1, 2, 3), proj, rect)

    monkeypatch.setattr(linework, "_rust_fn", lambda: fake)
    assert np.array_equal(hidden_spans(tris, edges, proj, RECT, clip=((0, 1, 2), (0, 1, 0))), want)
    assert calls == [((12, 9), (12, 6), True, [5, 3, 3], [0, 1, 0], 10.0, list(RECT), [0, 1, 2, 0, 1, 0], True)]
    assert np.array_equal(hidden_spans(tris, edges, proj, RECT, engine="numpy"), want) and len(calls) == 1
