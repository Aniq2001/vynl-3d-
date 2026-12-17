"""Faces and edges of a solid handled one by one (face_pick.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import face_pick as fp
from postterra_sketchmapper.solid import Solid

UP, SOUTH = (0, 0, 1), (0, -1, 0)


@pytest.fixture
def cube():
    return Solid.from_prism(box(0, 0, 4, 4), 0, 4)


def at(s, p, n):
    f = fp.find_face(s, p, n)
    assert f is not None
    return f


def with_recess(s, d=-1.0, lo=1, hi=3):
    s = s.draw_on_face(at(s, (2, 0, 2), SOUTH), [(lo, 0, lo), (hi, 0, lo), (hi, 0, hi), (lo, 0, hi)])
    return s.push_pull(at(s, (2, 0, 2), SOUTH), d)


def test_neighbours(cube):
    top = at(cube, (2, 2, 4), UP)
    faces, edges = fp.grown(cube, [top])
    assert len(faces) == 5 and not edges
    e = fp.find_edge(cube, (0, 0, 4), (4, 0, 4))
    assert len(fp.grown(cube, [], [e])[1]) == 5
    assert len(fp.groups_of(cube, faces)) == 1 and len(fp.flat_groups(cube, faces)) == 5
    assert fp.edge_length(cube, fp.edges_of_faces(cube, [top])) == pytest.approx(16)


@pytest.mark.parametrize("d", [-1.0, 1.0])
def test_a_deleted_recess_or_bump_closes_up(cube, d):
    s = with_recess(cube, d)
    assert len(s.faces) == 11
    group = [f for f in range(len(s.faces)) if f not in (at(s, (2, 2, 4), UP), at(s, (2, 2, 0), (0, 0, -1)),
             at(s, (0, 2, 2), (-1, 0, 0)), at(s, (4, 2, 2), (1, 0, 0)), at(s, (2, 4, 2), (0, 1, 0)),
             at(s, (.5, 0, .5), SOUTH))]
    assert len(group) == 5
    out, what = fp.without(s, group)
    assert what["closed"] == 1 and what["open"] == 0 and out.is_closed() and len(out.faces) == 6
    assert out.volume() == pytest.approx(64)


def test_a_deleted_face_leaves_an_opening_that_can_be_closed(cube):
    s = with_recess(cube)
    back = at(s, (2, 1, 2), SOUTH)
    out, what = fp.without(s, [back], fp.edges_of_faces(s, [back]))  # (its edges with it: nothing more goes)
    assert what == {"faces": 1, "closed": 0, "joined": 0, "open": 1} and len(out.faces) == 10
    assert not out.is_closed() and len(fp.open_rims(out)) == 1
    again, n, left = fp.close_openings(out)
    assert (n, left) == (1, 0) and again.is_closed() and len(again.faces) == 11 and again.volume() == pytest.approx(60)
    roofless, what = fp.without(cube, [at(cube, (2, 2, 4), UP)])
    assert what["open"] == 1 and len(roofless.faces) == 5
    assert fp.close_openings(roofless)[0].is_closed()


def test_an_opening_in_a_wall_closes_into_the_wall(cube):
    s = cube.draw_on_face(at(cube, (2, 0, 2), SOUTH), [(1, 0, 1), (3, 0, 1), (3, 0, 3), (1, 0, 3)])
    out, what = fp.without(s, [at(s, (2, 0, 2), SOUTH)])
    assert what["open"] == 1 and len(out.faces) == 6 and not out.is_closed()
    again, n, _left = fp.close_openings(out)
    assert n == 1 and again.is_closed() and len(again.faces) == 6


def test_edges(cube):
    wall = at(cube, (2, 0, 2), SOUTH)
    s = cube.split_face(wall, (0, 0, 2), (4, 0, 2))
    e = fp.find_edge(s, (0, 0, 2), (4, 0, 2))
    out, what = fp.without(s, [], [e])
    assert what["joined"] == 1 and len(out.faces) == 6 and out.is_closed()
    ridge = fp.find_edge(cube, (0, 0, 4), (4, 0, 4))
    out, what = fp.without(cube, [], [ridge])
    assert what["faces"] == 2 and what["open"] == 1 and len(out.faces) == 4
    _s, n, left = fp.close_openings(out)
    assert (n, left) == (0, 1)
    assert fp.without(cube, range(6))[0] is None


def test_moving_and_pushing_several(cube):
    top = at(cube, (2, 2, 4), UP)
    s = fp.moved(cube, fp.vertices_of(cube, [top]), (1, 0, 1))
    assert s.volume() == pytest.approx(80) and s.is_closed()
    all_of_it = fp.moved(cube, fp.vertices_of(cube, range(6)), (1, 2, 3))
    assert all_of_it.bounds[0].tolist() == [1, 2, 3]
    rows = [[((2, 2, 4), UP)], [((2, 0, 2), SOUTH)], [((4, 2, 2), (1, 0, 0))]]
    s = fp.pushed(cube, rows, 1.0)
    assert s.volume() == pytest.approx(5 * 5 * 5) and len(s.faces) == 6
    half = cube.split_face(at(cube, (2, 0, 2), SOUTH), (0, 0, 2), (4, 0, 2))
    pair = [at(half, (2, 0, 1), SOUTH), at(half, (2, 0, 3), SOUTH)]
    assert len(fp.flat_groups(half, pair)) == 1
    s = fp.pushed(half, [[(fp.inside_point(half, f), SOUTH) for f in pair]], 1.0)
    assert s.volume() == pytest.approx(80) and len(s.faces) == 7


def test_two_holes_and_a_ring():
    from shapely.geometry import Polygon

    s = Solid.from_prism(Polygon(box(0, 0, 9, 9).exterior.coords, [box(3, 3, 6, 6).exterior.coords]), 0, 2)
    out, what = fp.without(s, [at(s, (1, 1, 2), UP)])
    assert what["open"] >= 1
    again, _n, left = fp.close_openings(out)
    assert left == 0 and again.is_closed() and len(again.faces) == 10 and np.isclose(again.volume(), 144)
