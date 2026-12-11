"""Survey: contour lines of a terrain and the long profile along a path (pure, no window)."""
import time

import numpy as np
import pytest

from postterra_sketchmapper.sandbox import grid_terrain, heights
from postterra_sketchmapper.survey.contours import contour_lines
from postterra_sketchmapper.survey.profile import ProfileData, first_terrain_under, profile_csv, sample_profile


def _plane(a=0.3, b=0.1, c=2.05, size=20.0, spacing=1.0):
    V, F = grid_terrain(0, 0, size, size, 0.0, spacing)
    V[:, 2] = a * V[:, 0] + b * V[:, 1] + c
    return V, F


def _random(size=300.0, seed=1):
    V, F = grid_terrain(0, 0, size, size, 0.0, 2.0)
    V[:, 2] = np.random.default_rng(seed).uniform(0, 10, len(V))
    return V, F


# --- contours ---

def test_plane_contours_are_exact_straight_lines():
    a, b, c = 0.3, 0.1, 2.05
    V, F = _plane(a, b, c)
    lines = contour_lines(V, F, interval=1.0, index_every=5)
    levels = [lv for lv, _, _ in lines]
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    want = [k * 1.0 for k in range(int(np.floor(zmin)) + 1, int(np.floor(zmax)) + 1)]
    assert sorted(set(levels)) == want
    assert len(levels) == len(want)  # one unbroken line per level on a plane
    for lv, is_index, pts in lines:
        assert pts.shape[1] == 3 and len(pts) >= 2
        assert np.allclose(pts[:, 2], lv)
        assert np.allclose(a * pts[:, 0] + b * pts[:, 1] + c, lv, atol=1e-9)
        # straight: every point on the line through its two ends
        d = pts[-1, :2] - pts[0, :2]
        r = pts[:, :2] - pts[0, :2]
        assert np.allclose(d[0] * r[:, 1] - d[1] * r[:, 0], 0, atol=1e-8)
        assert is_index == (round(lv / 1.0) % 5 == 0)


def test_index_flags_and_interval():
    V, F = _plane(0.5, 0.0, 0.0, size=40.0)  # z 0 .. 20
    lines = contour_lines(V, F, interval=2.0, index_every=5)
    flags = {lv: ix for lv, ix, _ in lines}
    assert sorted(flags) == [float(x) for x in range(2, 21, 2)]
    assert [lv for lv, ix in sorted(flags.items()) if ix] == [10.0, 20.0]


def test_closed_contour_round_a_hill_is_closed():
    V, F = grid_terrain(-10, -10, 10, 10, 0.0, 0.5)
    V[:, 2] = 10 - np.hypot(V[:, 0], V[:, 1])
    lines = contour_lines(V, F, interval=1.0)
    five = [p for lv, _, p in lines if lv == 5.0]
    assert len(five) == 1
    assert np.allclose(five[0][0], five[0][-1])
    assert np.allclose(np.hypot(five[0][:, 0], five[0][:, 1]), 5.0, atol=0.05)
    p = five[0]
    assert np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]) > 0  # anticlockwise: higher ground on the left


def test_fast_chaining_matches_the_plain_walk(monkeypatch):
    import postterra_sketchmapper.survey.contours as c

    V, F = grid_terrain(0, 0, 60, 60, 0.0, 1.0)
    V[:, 2] = np.random.default_rng(3).uniform(0, 10, len(V))

    def key(lines):
        out = []
        for lv, _, p in lines:
            closed = bool(np.allclose(p[0], p[-1]))
            out.append((lv, len(p), closed, round(float(np.abs(p[:-1] if closed else p).sum()), 5)))
        return sorted(out)

    fast = key(c.contour_lines(V, F, 1.0))
    monkeypatch.setattr(c, "_chain_directed", lambda *a: None)
    assert key(c.contour_lines(V, F, 1.0)) == fast


def test_flat_and_empty_give_no_lines():
    V, F = grid_terrain(0, 0, 10, 10, 3.0, 1.0)
    assert contour_lines(V, F, 1.0) == []
    assert contour_lines(V, np.zeros((0, 3), int)) == []
    with pytest.raises(ValueError):
        contour_lines(V, F, interval=0)


def test_contours_of_a_million_triangles_under_3_seconds():
    n = 708
    x = np.linspace(0, 700, n + 1)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    V = np.column_stack([gx.ravel(), gy.ravel(), (20 * np.sin(gx / 60) * np.cos(gy / 45) + gx / 20).ravel()])
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (i * (n + 1) + j).ravel()
    F = np.vstack([np.column_stack([a, a + n + 1, a + n + 2]), np.column_stack([a, a + n + 2, a + 1])])
    assert len(F) >= 1_000_000
    t = time.perf_counter()
    lines = contour_lines(V, F, interval=1.0)
    assert time.perf_counter() - t < 3.0
    assert len(lines) > 40


# --- profile ---

def test_plane_profile_is_exact():
    a, b, c = 0.3, 0.1, 2.0
    V, F = _plane(a, b, c)
    path = [(1.0, 1.0), (15.0, 3.0), (12.5, 18.0)]
    d = sample_profile(V, F, path, step=1.0)
    assert isinstance(d, ProfileData)
    assert np.all(np.diff(d.chainage) > 0)
    assert np.allclose(d.z, a * d.xy[:, 0] + b * d.xy[:, 1] + c, atol=1e-9)
    total = np.hypot(14, 2) + np.hypot(2.5, 15)
    assert d.chainage[0] == 0 and d.chainage[-1] == pytest.approx(total)
    assert np.allclose(d.vertex_chainage, [0, np.hypot(14, 2), total])
    assert np.allclose(d.vertex_z, [a * x + b * y + c for x, y in path])
    for k in range(int(total) + 1):  # every step is there
        assert np.min(np.abs(d.chainage - k)) < 1e-9


def test_random_mesh_500m_path_matches_barycentric_within_a_millimetre():
    V, F = _random()
    path = np.array([(5.0, 7.0), (290.0, 40.0), (150.0, 280.0), (20.0, 200.0)])
    d = sample_profile(V, F, path, step=1.0)
    assert d.chainage[-1] > 500
    ref = heights(V, F, d.xy)
    assert np.all(np.isfinite(d.z))
    assert np.max(np.abs(d.z - ref)) < 1e-3
    # every triangle-edge crossing is a sample: the profile is straight between samples
    mid = (d.xy[1:] + d.xy[:-1]) / 2
    assert np.max(np.abs(heights(V, F, mid) - (d.z[1:] + d.z[:-1]) / 2)) < 1e-3


def test_off_terrain_is_nan():
    V, F = _plane()
    d = sample_profile(V, F, [(-5.0, 5.0), (25.0, 5.0)], step=1.0)
    off = (d.xy[:, 0] < -1e-9) | (d.xy[:, 0] > 20 + 1e-9)
    assert np.all(np.isnan(d.z[off]))
    assert np.all(np.isfinite(d.z[~off]))
    assert np.isnan(d.vertex_z).all()


def test_first_terrain_under():
    A = grid_terrain(10, 0, 20, 10, 0.0, 1.0)
    B = grid_terrain(30, 0, 40, 10, 0.0, 1.0)
    path = [(0.0, 5.0), (50.0, 5.0)]
    assert first_terrain_under([("b", *B), ("a", *A)], path) == "a"
    assert first_terrain_under([("b", *B), ("a", *A)], path[::-1]) == "b"
    assert first_terrain_under([("b", *B)], [(0.0, 50.0), (50.0, 50.0)]) is None
    assert first_terrain_under([("b", *B), ("a", *A)], [(35.0, 5.0), (15.0, 5.0)]) == "b"


def test_profile_csv():
    V, F = _plane(0.0, 0.0, 1.5)
    d = sample_profile(V, F, [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0)], step=1.0)
    lines = profile_csv(d).strip().splitlines()
    assert lines[0] == "chainage_m,height_m,x,y,point"
    rows = [r.split(",") for r in lines[1:]]
    assert len(rows) == len(d.chainage)
    assert [r[4] for r in rows if r[4]] == ["1", "2", "3"]
    assert rows[0][:4] == ["0.000", "1.500", "0.000", "0.000"]
    assert rows[-1][0] == "5.000"


def _big_grid(n=708, size=700.0):
    x = np.linspace(0, size, n + 1)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    V = np.column_stack([gx.ravel(), gy.ravel(), (20 * np.sin(gx / 60) * np.cos(gy / 45) + gx / 20).ravel()])
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (i * (n + 1) + j).ravel()
    F = np.vstack([np.column_stack([a, a + n + 1, a + n + 2]), np.column_stack([a, a + n + 2, a + 1])])
    return V, F


def test_profile_of_a_2000_point_path_on_a_million_triangles_under_2_seconds():
    V, F = _big_grid()
    assert len(F) >= 1_000_000
    a = np.linspace(0, 6 * np.pi, 2000)
    path = np.column_stack([350 + (20 + 15 * a) * np.cos(a), 350 + (20 + 15 * a) * np.sin(a)])
    t = time.perf_counter()
    d = sample_profile(V, F, path, step=1.0)
    assert time.perf_counter() - t < 2.0
    assert np.all(np.isfinite(d.z))
    # direct barycentric on the grid's own triangles (cell (i, j) split along its (i, j)-(i+1, j+1) diagonal)
    n, h = 708, 700.0 / 708
    Z = V[:, 2].reshape(n + 1, n + 1)
    i = np.clip(np.floor(d.xy[:, 0] / h).astype(int), 0, n - 1)
    j = np.clip(np.floor(d.xy[:, 1] / h).astype(int), 0, n - 1)
    u, v = d.xy[:, 0] / h - i, d.xy[:, 1] / h - j
    z00, z10, z01, z11 = Z[i, j], Z[i + 1, j], Z[i, j + 1], Z[i + 1, j + 1]
    ref = np.where(u >= v, z00 + u * (z10 - z00) + v * (z11 - z10), z00 + u * (z11 - z01) + v * (z01 - z00))
    assert np.max(np.abs(ref - d.z)) < 1e-3
    t = time.perf_counter()
    assert first_terrain_under([("big", V, F)], path) == "big"
    assert time.perf_counter() - t < 2.0


def test_first_terrain_under_a_single_point():
    A = grid_terrain(10, 0, 20, 10, 0.0, 1.0)
    B = grid_terrain(30, 0, 40, 10, 0.0, 1.0)
    assert first_terrain_under([("a", *A), ("b", *B)], [(35.0, 5.0)]) == "b"
    assert first_terrain_under([("a", *A), ("b", *B)], [(25.0, 5.0), (25.0, 5.0)]) is None
    assert first_terrain_under([("a", *A)], []) is None


def test_levels_are_rounded():
    V, F = _plane(0.05, 0.0, 0.0, size=20.0)  # z 0 .. 1
    levels = [lv for lv, _, _ in contour_lines(V, F, interval=0.1)]
    assert 0.3 in levels and 0.7 in levels
    assert all(lv == round(lv, 9) for lv in levels)


def test_fallback_chain_keeps_higher_ground_on_the_left(monkeypatch):
    import postterra_sketchmapper.survey.contours as c

    monkeypatch.setattr(c, "_chain_directed", lambda *a: None)
    V, F = grid_terrain(-10, -10, 10, 10, 0.0, 0.5)
    V[:, 2] = 10 - np.hypot(V[:, 0], V[:, 1])
    for lv, _, p in c.contour_lines(V, F, interval=1.0):
        assert np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]) > 0, lv
