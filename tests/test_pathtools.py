"""Geometry for Pipe Along Path and Copy Along Path (pathtools.py)."""
import math

import numpy as np
import pytest

from postterra_sketchmapper import pathtools as pt


def _volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _edges_used_twice(F) -> bool:
    from collections import Counter

    e = Counter()
    for tri in F:
        for i in range(3):
            u, v = int(tri[i]), int(tri[(i + 1) % 3])
            e[(u, v)] += 1
    return all(n == 1 and e.get((v, u), 0) == 1 for (u, v), n in e.items())


def test_straight_pipe_volume():
    V, F = pt.pipe_mesh(np.array([[0, 0, 0], [10, 0, 0]], float), 0.1, sides=16)
    expected = 0.5 * 16 * 0.01 * math.sin(2 * math.pi / 16) * 10.0
    assert _volume(V, F) == pytest.approx(expected, abs=1e-6)  # outward faces: a positive volume


def test_pipe_is_closed():
    path = np.array([[0, 0, 0], [5, 0, 0], [5, 5, 1], [0, 5, 1]], float)
    for closed in (False, True):
        V, F = pt.pipe_mesh(path, 0.2, sides=12, closed=closed)
        assert _edges_used_twice(F)
        assert _volume(V, F) > 0


def test_mitre_keeps_the_radius_at_a_right_angle():
    V, F = pt.pipe_mesh(np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0]], float), 0.1, sides=16)
    ring = V[16:32]  # the ring at the bend
    for p in ring:  # every point stays r from both centre-lines (x axis before the bend, x=5 after)
        d1 = math.hypot(p[1], p[2])
        d2 = math.hypot(p[0] - 5, p[2])
        assert d1 >= 0.1 * 0.999 and d2 >= 0.1 * 0.999


def test_pipe_refuses_bad_input():
    with pytest.raises(ValueError):
        pt.pipe_mesh(np.array([[0, 0, 0], [0, 0, 0]], float), 0.1)
    with pytest.raises(ValueError):
        pt.pipe_mesh(np.array([[0, 0, 0], [1, 0, 0]], float), 0.0)


def test_points_along_count_hits_both_ends():
    pos, head = pt.points_along(np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]], float), count=5)
    assert len(pos) == 5
    assert np.allclose(pos[0], (0, 0, 0)) and np.allclose(pos[-1], (10, 10, 0))
    assert np.allclose(pos[2], (10, 0, 0))  # half way along 20 m
    pos1, _ = pt.points_along(np.array([[0, 0, 0], [10, 0, 0]], float), count=1)
    assert np.allclose(pos1, [(0, 0, 0)])


def test_points_along_spacing():
    pos, _ = pt.points_along(np.array([[0, 0, 0], [10, 0, 0]], float), spacing=2.5)
    assert np.allclose(pos[:, 0], [0, 2.5, 5, 7.5, 10])
    pos, _ = pt.points_along(np.array([[0, 0, 0], [10, 0, 0]], float), spacing=3.0)
    assert np.allclose(pos[:, 0], [0, 3, 6, 9])


def test_headings_follow_the_path():
    _pos, head = pt.points_along(np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]], float), count=5)
    assert np.allclose(head, [0, 0, 90, 90, 90])  # at the corner: the way out


# ---------------------------------------------------------------------------------------------- review fixes 12-10
def test_a_closed_path_never_puts_two_copies_on_its_start():
    square = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (0, 0, 0)]
    pos, _head = pt.points_along(square, count=4, closed=True)
    assert np.allclose(pos, [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)])
    pos, _head = pt.points_along(square, spacing=10.0, closed=True)
    assert len(pos) == 4
    pos, _head = pt.points_along(square, spacing=15.0, closed=True)
    assert len(pos) == 3  # 0, 15 and 30 m along the 40 m loop
