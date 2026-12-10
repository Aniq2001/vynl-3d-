"""Curtain walls and lattices on a face (curtain.py): frames along the outline and the grid, glass panes between."""
import math

import numpy as np
from shapely.geometry import Point, Polygon

from postterra_sketchmapper import curtain as cw

WALL = np.array([[0, 0, 0], [8, 0, 0], [8, 0, 3], [0, 0, 3]], float)  # the front wall of a block, facing -y
FRONT = np.array([0.0, -1.0, 0.0])


def _part(parts, name):
    return next(p for p in parts if p[0] == name)


def _pieces(F) -> int:
    """How many separate pieces the triangles make (sharing a vertex joins them)."""
    parent = list(range(int(F.max()) + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in F:
        for x, y in ((a, b), (a, c)):
            parent[find(int(x))] = find(int(y))
    return len({find(int(i)) for i in np.unique(F)})


def _uv(V, origin=WALL[0]):
    O, u, v = cw.face_frame(WALL, FRONT)
    return np.stack([(V - O) @ u, (V - O) @ v], 1)


def test_face_frame_of_a_wall_is_along_and_up():
    O, u, v = cw.face_frame(WALL, FRONT)
    assert np.allclose(u, (1, 0, 0)) and np.allclose(v, (0, 0, 1))


def test_four_by_three_gives_twelve_panes():
    parts = cw.curtain_parts(WALL, FRONT, 4, 3)
    assert [p[0] for p in parts] == ["Frame", "Glass"]
    _name, V, F, rgb = _part(parts, "Glass")
    assert _pieces(F) == 12 and tuple(rgb) == (170, 196, 210)


def test_frames_and_panes_stay_inside_a_gable():
    gable = np.array([[0, 0, 0], [8, 0, 0], [8, 0, 3], [4, 0, 5], [0, 0, 3]], float)
    O, u, v = cw.face_frame(gable, FRONT)
    shape = Polygon([((p - O) @ u, (p - O) @ v) for p in gable]).buffer(1e-6)
    for _name, V, F, _rgb in cw.curtain_parts(gable, FRONT, 4, 3):
        for q in np.stack([(V - O) @ u, (V - O) @ v], 1):
            assert shape.covers(Point(q))


def test_hole_in_the_face_is_left_open():
    door = np.array([[3, 0, 0], [3, 0, 2.2], [5, 0, 2.2], [5, 0, 0]], float)
    O, u, v = cw.face_frame(WALL, FRONT)
    hole = Polygon([((p - O) @ u, (p - O) @ v) for p in door]).buffer(-1e-6)
    for _name, V, F, _rgb in cw.curtain_parts(WALL, FRONT, 4, 3, holes=[door]):
        c = V[F].mean(axis=1)
        for q in np.stack([(c - O) @ u, (c - O) @ v], 1):
            assert not hole.contains(Point(q))


def test_diagonal_lattice_bars_are_at_45_degrees():
    shape = cw.frame_shape(Polygon([(0, 0), (8, 0), (8, 3), (0, 3)]), 4, 3, 0.1, "diagonal")
    angles = set()
    geoms = getattr(shape, "geoms", [shape])
    for g in geoms:
        for ring in [g.exterior, *g.interiors]:
            xy = np.asarray(ring.coords)
            for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
                if math.hypot(x1 - x0, y1 - y0) > 1e-6:
                    angles.add(round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180, 3) % 180)
    assert {45.0, 135.0} <= angles <= {0.0, 45.0, 90.0, 135.0}
    parts = cw.curtain_parts(WALL, FRONT, 4, 3, glass=False, pattern="diagonal")
    assert [p[0] for p in parts] == ["Frame"]


def test_everything_sits_a_centimetre_out():
    out = []
    for _name, V, F, _rgb in cw.curtain_parts(WALL, FRONT, 4, 3):
        out.append((V - WALL[0]) @ FRONT)
    out = np.concatenate(out)
    assert abs(out.min() - 0.01) < 1e-9 and out.max() <= 0.01 + 0.12 + 1e-9


def test_sizes_to_cells():
    assert cw.cells_for_sizes(8.0, 3.6, 1.5, 1.2) == (5, 3)
    assert cw.cells_for_sizes(1.0, 1.0, 5.0, 5.0) == (1, 1)
