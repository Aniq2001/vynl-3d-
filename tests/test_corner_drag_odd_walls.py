"""Move on a corner or an edge of a house whose walls have more than a plain window in them: niches, bays and drawn
frames with a window inside, thin walls, courtyards, passages, walls that fold; and what belongs to the walls: paint,
hidden lines, dimensions, cut zones (edge_things.py)."""
from __future__ import annotations

import time

import numpy as np
import pytest
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import designs as ds, edge_moves
from postterra_sketchmapper.line_erase import hide_line, mark_key
from postterra_sketchmapper.project import _solid_of
from postterra_sketchmapper.room_ops import wall_designs
from postterra_sketchmapper.solid import FaceError
from test_corner_drag_takes_doors import corner, in_the_wall, walls
from test_house_takes_its_doors import lamp
from test_pushed_wall_takes_its_doors import (  # noqa: F401
    DOOR, E, N, S, W, WINDOW, at, build, house, put, shared, whole, win)

COURT = Polygon([(0, 0), (12, 0), (12, 10), (0, 10)], [[(4, 4), (8, 4), (8, 7), (4, 7)]])


def frame(x0, x1, z0, z1, y=0.0):
    return [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]


def draw(prj, x0, x1, z0, z1, pushed=0.0, y=0.0, at_=None):
    """A shape drawn on the south wall, and pushed or pulled."""
    b, p = prj.buildings[0].id, at_ or ((x0 + x1) / 2, y, (z0 + z1) / 2)
    prj.draw_on_face(b, p, S, frame(x0, x1, z0, z1, y))
    if pushed:
        prj.push_pull_face(b, p, S, pushed)


def its_hole(prj, gid) -> set:
    """The corners of the house round the hole of door *gid*, at its front and its back, seen from the door."""
    key, vals = next((k, v) for g, k, v in wall_designs(prj) if g.id == gid)
    m, line = np.linalg.inv(prj.group(gid).matrix), Polygon(ds.opening_shape(key, vals)).exterior
    P = walls(prj).vertices @ m[:3, :3].T + m[:3, 3]
    out = {tuple((p.round(4) + 0.0).tolist()) for p in P if abs(p[1]) < .5 and line.distance(Point(p[0], p[2])) < 1e-4}
    assert len(out) >= 4, "it has one"
    return out


def edge(prj, a, b, d):
    return prj.move_edge(prj.buildings[0].id, a, b, d)


# ---------------------------------------------------------------------------------------------- something in something
def framed(prj):
    draw(prj, 2.5, 5.5, .5, 3)
    return put(prj, WINDOW, (4, 0, 1.6))


def in_a_niche(prj):
    draw(prj, 2.5, 5.5, .5, 3, -.3)
    return put(prj, WINDOW, (4, .3, 1.6))


def in_a_bay(prj):
    draw(prj, 2.5, 5.5, .5, 3, .3)
    return put(prj, WINDOW, (4, -.3, 1.6))


def surrounded(prj):
    window = put(prj, WINDOW, (4, 0, 1.6))
    draw(prj, 3.2, 4.8, .7, 2.5, at_=(3.3, 0, 1.6))
    return window


def in_a_pulled_surround(prj):
    window = put(prj, WINDOW, (4, 0, 1.6))
    draw(prj, 3.2, 4.8, .7, 2.5, .1, at_=(3.3, 0, 1.6))
    return window


def in_two_niches(prj):
    draw(prj, 2, 6, .3, 3.1, -.3)
    draw(prj, 2.5, 5.5, .5, 3, -.2, y=.3)
    return put(prj, WINDOW, (4, .5, 1.6))


@pytest.mark.parametrize("d", [(0, .1, 0), (0, -1, 0), (-2, -3, 0)])
@pytest.mark.parametrize("made", [framed, in_a_niche, in_a_bay, surrounded, in_a_pulled_surround, in_two_niches])
def test_a_window_inside_something_else_turns_with_all_of_it(made, d):
    prj = house()
    window = made(prj)
    was, faces = walls(prj).volume() - box(0, 0, 12, 8).area * 3.2, len(walls(prj).faces)
    far, h = np.hypot(*(at(prj, window)[:2] - (12, 0))), its_hole(prj, window)
    corner(prj, d, h=3.2)
    s, plan = walls(prj), Polygon([(d[0], d[1]), (12, 0), (12, 8), (0, 8)])
    assert s.is_closed() and edge_moves.through_itself(s) == 0 and len(s.faces) == faces
    assert s.volume() - plan.area * 3.2 == pytest.approx(was), "in one piece, not sheared"
    assert its_hole(prj, window) == h
    assert np.hypot(*(at(prj, window)[:2] - (12, 0))) == pytest.approx(far)


def test_a_shape_drawn_in_a_shape():
    prj = house()
    draw(prj, 2, 6, .5, 3)
    draw(prj, 3, 5, 1, 2.5)
    faces = len(walls(prj).faces)
    corner(prj, (0, -1, 0))
    s = walls(prj)
    n = np.array((1, -12, 0)) / np.hypot(1, 12)
    assert len(s.faces) == faces and s.is_closed()
    assert sorted(round(s.area(f), 6) for f in np.flatnonzero(s.normals() @ n > 1 - 1e-9))[:2] == [3, 7]


# ---------------------------------------------------------------------------------------------- locked, and folded
@pytest.mark.parametrize("pulled", [0, .1])
def test_a_locked_window_with_a_sill_stays_in_its_hole(pulled):
    prj = house()
    window = put(prj, WINDOW, (4, 0, 1.6))
    z = at(prj, window)[2]
    draw(prj, 3.4, 4.6, z - .2, z, pulled)
    prj.group(window).locked = True
    was, h = at(prj, window), its_hole(prj, window)
    corner(prj, (0, -3, 0))
    assert np.array_equal(at(prj, window), was) and its_hole(prj, window) == h and whole(prj).is_closed()


def test_a_locked_window_in_a_niche_holds_the_wall():
    prj = house()
    window = in_a_niche(prj)
    prj.group(window).locked = True
    was, h = at(prj, window), its_hole(prj, window)
    corner(prj, (0, -1, 0))
    assert np.array_equal(at(prj, window), was) and its_hole(prj, window) == h and whole(prj).is_closed()


@pytest.mark.parametrize("second", [((0, 0, 0), (12, 0, 0), (0, -1, 0)), ((0, 0, 0), (0, 0, 0), (-1, -1, 0)),
                                    ((12, 0, 0), (12, 0, 3.2), (1, -1, 0))])
def test_a_wall_that_has_folded_keeps_its_door_on_the_next_move(second):
    prj = house()
    door = put(prj, DOOR, (4, 0, 1.6))
    edge(prj, (0, 0, 3.2), (0, 0, 3.2), (0, -1, 0))
    h, was = its_hole(prj, door), at(prj, door)
    edge(prj, *second)
    assert np.array_equal(at(prj, door), was) and its_hole(prj, door) == h


@pytest.mark.parametrize("key, point, n, lock, a, b, d", [
    (WINDOW, (4, 0, 1.2), S, True, (0, 0, 0), (0, 0, 3.2), (7, .3, 0)),
    ("window_round", (12, 1, 1.2), E, False, (0, 0, 0), (12, 0, 0), (-.3, 3.4, 0))])
def test_a_fold_that_would_tear_the_house_open_is_refused(key, point, n, lock, a, b, d):
    prj = house()
    window = put(prj, key, point, n)
    prj.group(window).locked = lock
    before, was = whole(prj), at(prj, window)
    assert before.is_closed()
    with pytest.raises(FaceError):
        edge(prj, a, b, d)
    assert np.array_equal(whole(prj).vertices, before.vertices) and np.array_equal(at(prj, window), was)


# ---------------------------------------------------------------------------------------------- thin walls
def test_the_side_of_a_thin_wall_that_the_window_is_not_on():
    prj = house(shape=box(0, 0, 8, .2))
    window = put(prj, WINDOW, (4, 0, 1.6))
    z, was = at(prj, window)[2], at(prj, window)
    draw(prj, 3.4, 4.6, z - .2, z)
    front = {p for p in its_hole(prj, window) if p[1] == 0}
    corner(prj, (0, 2, 0), (0, .2))
    assert np.array_equal(at(prj, window), was) and whole(prj).is_closed()
    assert len(front) == 4 and front <= its_hole(prj, window)


@pytest.mark.parametrize("d", [(0, 1), (1, 3)])
def test_a_thin_wall_at_an_angle_far_away(d):
    def there(x, y):
        a = np.radians(41)
        return 612000 + x * np.cos(a) - y * np.sin(a), 172000 + x * np.sin(a) + y * np.cos(a)

    prj = house(shape=translate(rotate(box(0, 0, 8, .2), 41, origin=(0, 0)), 612000, 172000))
    n = np.array((*np.subtract(there(0, -1), there(0, 0)), 0))
    window = put(prj, WINDOW, (*there(4, 0), 1.6), n)
    V = walls(prj).vertices
    front = V[np.abs((V - at(prj, window)) @ n) < 1e-4].round(4)  # the corners of the side that the window is on
    move = np.subtract(there(*d), there(0, 0))
    try:
        corner(prj, (*move, 0), there(0, .2))
    except FaceError:
        return  # (its hole is ragged there from the start)
    now = {tuple(p) for p in walls(prj).vertices.round(4).tolist()}
    assert len(front) > 7 and all(tuple(p) in now for p in front.tolist()), "the hole stays with the window"


@pytest.mark.parametrize("key, x, z", [(WINDOW, 4.1, 1.2), (WINDOW, 3.65, 1.2), (DOOR, 4.6, 1.0)])
@pytest.mark.parametrize("y", [-.02, -1, .05])
def test_a_window_over_the_end_of_an_inner_wall(key, x, z, y):
    w = .15
    rooms = box(0, 0, 9, 6).difference(box(w, w, 4, 6 - w)).difference(box(4 + w, w, 9 - w, 6 - w))
    prj = house(shape=rooms, h=2.8)
    window = put(prj, key, (x, 0, z))
    was, h = at(prj, window), its_hole(prj, window)
    corner(prj, (0, y, 0))
    assert np.array_equal(at(prj, window), was) and its_hole(prj, window) == h and whole(prj).is_closed()


# ---------------------------------------------------------------------------------------------- roofs and floors
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("z, d", [(3.2, 1), (3.2, -.5), (0, .5), (3.2, .01)])
def test_a_courtyard_stays_upright_when_an_edge_of_the_roof_goes_up_or_down(z, d, window):
    prj = house(shape=COURT)
    light = lamp(prj, (6, 7, 1.6), S)
    inside = put(prj, WINDOW, (5, 7, 1.6), S) if window else None
    edge(prj, (0, 0, z), (12, 0, z), (0, 0, d))
    s = walls(prj)
    assert s.is_closed() and in_the_wall(prj, light) < 1e-6
    for x, y in ((4, 4), (8, 4), (8, 7), (4, 7)):
        assert np.sum(np.hypot(*(s.vertices[:, :2] - (x, y)).T) < 1e-9) >= 2, "the corner stands upright"
    assert inside is None or in_the_wall(prj, inside) < 1e-6 and its_hole(prj, inside)


def test_what_stands_on_a_flat_roof_does_not_lean_with_it():
    prj = house()
    b = prj.buildings[0].id
    prj.draw_on_face(b, (6, 5, 3.2), (0, 0, 1), [(5, 4, 3.2), (7, 4, 3.2), (7, 6, 3.2), (5, 6, 3.2)])
    prj.push_pull_face(b, (6, 5, 3.2), (0, 0, 1), 1.5)
    edge(prj, (0, 0, 3.2), (12, 0, 3.2), (0, 0, 1))
    s = walls(prj)
    top = s.vertices[np.isclose(s.vertices[:, 2], 4.7)]
    assert s.is_closed() and sorted(top[:, :2].tolist()) == [[5, 4], [5, 6], [7, 4], [7, 6]]


@pytest.mark.parametrize("key", [WINDOW, DOOR])
@pytest.mark.parametrize("side", [-1, 1])
def test_a_wall_that_leans_more_and_more_takes_its_door_without_a_jump(side, key):
    """The foot of the wall is dragged to where it leans past 45 degrees."""
    last = None
    for y in side * np.arange(2.8, 3.61, .1):
        prj = house()
        door = put(prj, key, (4, 0, 1.6))
        try:
            edge(prj, (0, 0, 0), (12, 0, 0), (0, y, 0))
        except FaceError:
            assert last is not None and key == DOOR, "a door can be too high for it, a window not"
            break
        now = at(prj, door)
        assert last is None or np.linalg.norm(now - last) < .25, f"it jumps at {y:.1f}"
        last = now


# ---------------------------------------------------------------------------------------------- what belongs to walls
def painted(prj, *rows):
    b = prj.buildings[0].id
    for p, n, name in rows:
        prj.set_face_texture(b, prj.face_key_at(b, p, n, roof_part=False), np.full((4, 4, 3), 90, np.uint8), 1., 1.,
                             name)


def paint(prj) -> dict:
    """{name of a picture: the ways its faces look}."""
    s, out = walls(prj), {}
    for key, tex in prj.building_face_textures.get(prj.buildings[0].id, {}).items():
        out.setdefault(tex.name, []).append(s.normal(int(key.split(":")[1])))
    return out


@pytest.mark.parametrize("move", [((0, 0, 0), (0, 0, 4), (-2, -6, 0)), ((0, 0, 0), (0, 0, 4), (-1, -1, 0)),
                                  ((0, 0, 4), (12, 0, 4), (.5, -1.5, 0))])
def test_paint_and_hidden_lines_stay_when_another_wall_folds(move):
    prj = house(h=4.0)
    put(prj, DOOR, (4, 0, 1.0))
    prj.group(put(prj, WINDOW, (0, 5, 1.6), W)).locked = True
    b = prj.buildings[0].id
    draw(prj, 7, 9, 1, 2.5)
    painted(prj, ((11, 0, 3), S, "south"), ((8, 0, 2), S, "drawn"))
    for q, way in (((8, 0, 1), (1, 0, 0)), ((8, 0, 2.5), (1, 0, 0)), ((7, 0, 2), (0, 0, 1)), ((9, 0, 2), (0, 0, 1))):
        hide_line(prj, [b], q, way)
    assert len(_solid_of(prj.buildings[0]).marks) == 4
    edge(prj, *move)
    s = walls(prj)
    lines = {mark_key(s.vertices[i], s.vertices[j]) for i, j in s.edges()}
    assert sum(k in lines for k in s.marks or {}) == 4
    a, d = np.array(move[0], float), np.array(move[2], float)
    n = np.cross(*((a + d - (12, 0, 0), (0, 0, 1)) if d[2] == a[2] == 0 else (a + d - (0, 0, 0), (1, 0, 0))))
    n, got = n / -np.linalg.norm(n) * np.sign(n[1]), paint(prj)  # the wall that turned, or leaned
    assert set(got) == {"south", "drawn"} and np.allclose(got["south"], n) and np.allclose(got["drawn"], n)


@pytest.mark.parametrize("d, folds", [((12, 0, -1), "west"), ((0, 8, -1), "south")])
def test_paint_does_not_jump_when_a_corner_is_dragged_onto_the_next(d, folds):
    prj = house()
    edge(prj, (0, 0, 3.2), (0, 0, 3.2), (0, 0, 1))
    painted(prj, ((8, 0, 1), S, "south"), ((12, 4, 1), E, "east"), ((8, 8, 1), N, "north"), ((0, 4, 1), W, "west"))
    edge(prj, (0, 0, 4.2), (0, 0, 4.2), d)
    got = paint(prj)
    for name, n in (("south", S), ("east", E), ("north", N), ("west", W)):
        assert len(got[name]) == 1 + (name == folds) and (name == folds or np.allclose(got[name], n)), name


@pytest.mark.parametrize("how", ["free roof", "one piece", "a wall folds", "locked roof"])
def test_a_dimension_goes_with_the_corner(how):
    prj = house(None if how == "a wall folds" else "gable", locked=how != "free roof")
    b = prj.buildings[0].id
    put(prj, WINDOW, (4, 0, 1.6))
    if how == "one piece":
        prj.explode_buildings([b])
    if how == "a wall folds":
        prj.group(put(prj, WINDOW, (0, 5, 1.6), W)).locked = True
    prj.add_dimension((0, 0, 0), (12, 0, 0), (0, -1, 0), owner=["b", b])
    x = 0 if how == "one piece" else -1
    corner(prj, (x, 1.5, 0), h=3.2)
    d = prj.dimensions[-1]
    assert np.allclose(d["a"], (x, 1.5, 0)) and np.allclose(d["b"], (12, 0, 0))


def openings(s, n) -> list:
    """The middle of each opening in the faces of *s* that look the way *n*."""
    return [s.vertices[r].mean(axis=0) for f in np.flatnonzero(s.normals() @ np.asarray(n, float) > .99)
            for r in s.faces[f][1:]]


def test_a_cut_right_through_keeps_its_zone_on_it():
    prj = house(shape=box(0, 0, 12, .3))
    b = prj.buildings[0].id
    prj.cut_shape(b, (3, 0, 1.5), S, frame(2, 4, 1, 2), -1, True)
    roofs = np.flatnonzero(walls(prj).roof_faces()).tolist()
    corner(prj, (0, -1.5, 0))
    s = walls(prj)
    (z,), (mid,) = s.zones, openings(s, np.array((1.5, -12, 0)) / np.hypot(1.5, 12))
    assert np.allclose(z.outline.mean(axis=0), mid) and np.flatnonzero(s.roof_faces()).tolist() == roofs


def test_a_passage_through_the_house_stays_with_what_hangs_in_it():
    prj = house()
    draw(prj, 3, 6, .3, 2.9, -8.0)
    light = lamp(prj, (3, 4, 2), E)
    was, (mouth,) = at(prj, light), openings(walls(prj), N)
    corner(prj, (0, -3, 0))
    s = walls(prj)
    assert np.array_equal(at(prj, light), was) and in_the_wall(prj, light) < 1e-6
    assert np.allclose(openings(s, N), mouth) and s.is_closed()


def test_what_hangs_in_the_side_of_a_short_opening_goes_along():
    prj = house(shape=box(0, 0, 12, .8))
    draw(prj, 3, 6, .3, 2.9, -.8)
    light = lamp(prj, (3, .4, 2), E)
    corner(prj, (0, -1.5, 0))
    assert at(prj, light)[1] < -.5 and in_the_wall(prj, light) < 1e-6


@pytest.mark.parametrize("moves", [
    [((0, 0), (0, -1.5)), ((.2, .2), (0, -1.5))], [((0, 0), (0, -3)), ((.2, .2), (0, -3))],
    [((.2, .2), (0, 1.5)), ((0, 0), (0, 1.5))], [((0, 0), (0, -1.5)), ((12, 0), (.1, 0))],
    [((0, 0), (0, -.8)), ((0, -.8), (0, -.8)), ((0, -1.6), (0, -.8))]])
@pytest.mark.parametrize("key", [WINDOW, DOOR, "window_round"])
def test_the_hole_of_a_door_is_no_passage_however_thick_the_wall_gets(key, moves):
    """One side of the wall is dragged, then the other after it: the hole is more than a metre deep in between."""
    prj = house(shape=shell(.2, 12, 8))
    door = put(prj, key, (4, 0, 1.6))
    faces, h = len(walls(prj).faces), mouth(prj, door)
    for (x, y), (dx, dy) in moves:
        edge(prj, (x, y, 0), (x, y, 3.2), (dx, dy, 0))
        s = walls(prj)
        assert s.is_closed() and edge_moves.through_itself(s) == 0 and len(s.faces) == faces, "no wall folds"
        assert mouth(prj, door) == h and in_the_wall(prj, door) < 1e-6


def test_the_window_of_a_neighbour_in_line_stays_in_its_wall():
    prj = house()
    other = prj.add_building(box(6, 0, 20, 5), 7.0, base_z=0.0).id
    window = ds.place_in_wall(prj, WINDOW, other, (8, 0, 1.6), S)[1].id
    own = put(prj, WINDOW, (3, 0, 1.6))
    was = at(prj, window)
    corner(prj, (0, -3, 0))
    assert np.array_equal(at(prj, window), was) and at(prj, own)[1] < -1
    assert edge_moves.through_itself(walls(prj)) == 0


# ---------------------------------------------------------------------------------------------- whose hole is it
def line_over(prj, z=None, y=0.0, x=(2.5, 5.5)):
    """A line drawn over the window at x = 4: level at *z*, or upright."""
    b = prj.buildings[0].id
    if z is None:
        return prj.split_face(b, (2.7, y, 2.8), S, (4, y, .5), (4, y, 3))
    return prj.split_face(b, (2.7, y, z + .1), S, (x[0], y, z), (x[1], y, z))


@pytest.mark.parametrize("a, b, d", [((0, 0, 0), (0, 0, 3.2), (0, -2, 0)), ((0, 0, 0), (0, 0, 3.2), (0, .5, 0)),
                                     ((0, 0, 0), (12, 0, 0), (0, -.5, 0))])
@pytest.mark.parametrize("z", [None, 1.6, .9])
@pytest.mark.parametrize("made, y", [(in_a_bay, -.3), (in_a_niche, .3), (framed, 0)])
def test_a_window_with_a_line_over_it_stays_in_its_hole(made, y, z, a, b, d):
    prj = house()
    window = made(prj)
    line_over(prj, z, y)
    was, h = at(prj, window), its_hole(prj, window)
    edge(prj, a, b, d)
    assert its_hole(prj, window) == h and whole(prj).is_closed() and edge_moves.through_itself(walls(prj)) == 0
    assert made is framed or np.linalg.norm(at(prj, window) - was) > .1, "the bay and all in it turns"


def test_a_locked_window_with_a_line_over_it_holds_the_wall_of_its_bay():
    prj = house()
    window = in_a_bay(prj)
    line_over(prj, None, -.3)
    prj.group(window).locked = True
    was, h = at(prj, window), its_hole(prj, window)
    corner(prj, (0, -1.5, 0), h=3.2)
    assert np.array_equal(at(prj, window), was) and its_hole(prj, window) == h and whole(prj).is_closed()


@pytest.mark.parametrize("made, y", [(in_a_bay, -.3), (in_a_niche, .3)])
def test_a_window_in_a_bay_whose_front_has_folded(made, y):
    prj = house()
    window = made(prj)
    edge(prj, (2.5, y, 3), (2.5, y, 3), (0, np.sign(y) * .1, 0))
    h = its_hole(prj, window)
    corner(prj, (0, -1.5, 0), h=3.2)
    assert its_hole(prj, window) == h and whole(prj).is_closed()


@pytest.mark.parametrize("lock", [False, True])
def test_a_window_in_an_opening_that_was_made_bigger_all_round(lock):
    """There is no corner of the wall at the window itself any more."""
    prj = house()
    window = put(prj, WINDOW, (4, 0, 1.6))
    draw(prj, 3.2, 4.8, .7, 2.5, -.2, at_=(3.3, 0, 1.6))
    was, (mid,) = at(prj, window), openings(walls(prj), S)
    prj.group(window).locked = lock
    corner(prj, (0, -1.5, 0), h=3.2)
    s, now = walls(prj), at(prj, window)
    assert s.is_closed() and edge_moves.through_itself(s) == 0
    if lock:  # the wall folds round it
        assert np.array_equal(now, was) and len(s.vertices[np.abs(s.vertices[:, 1]) < 1e-9]) >= 4
    else:
        (new,) = openings(s, np.array((1.5, -12, 0)) / np.hypot(1.5, 12))
        assert np.linalg.norm(now - was) > .9 and np.linalg.norm(new - now) == pytest.approx(np.linalg.norm(mid - was))


def shell(w, x=10, y=7):
    return box(0, 0, x, y).difference(box(w, w, x - w, y - w))


@pytest.mark.parametrize("d", [(0, -.5, 0), (0, -1.5, 0), (-1, -.2, 0), (0, .05, 0)])
@pytest.mark.parametrize("w, key, dx", [(.3, "window_sliding", 0), (.4, WINDOW, 0), (.4, WINDOW, .5), (.3, WINDOW, 0),
                                        (.2, "window_sliding", 0), (.5, WINDOW, 0)])
def test_windows_on_both_sides_of_a_wall_each_stay_on_theirs(w, key, dx, d):
    """Their recesses meet in the middle of the wall. Only its outer side turns."""
    prj = house(shape=shell(w), h=3.0)
    out, inside = put(prj, key, (5, 0, 1.5)), put(prj, key, (5 + dx, w, 1.5), N)
    was, h = at(prj, inside), [mouth(prj, g) for g in (out, inside)]
    corner(prj, d)
    assert whole(prj).is_closed() and edge_moves.through_itself(walls(prj)) == 0
    assert np.array_equal(at(prj, inside), was) and [mouth(prj, g) for g in (out, inside)] == h
    assert at(prj, out)[1] * np.sign(d[1]) > .005 and in_the_wall(prj, out) < 1e-6


def mouth(prj, gid) -> set:
    """As its_hole, only at its front."""
    return {p for p in its_hole(prj, gid) if abs(p[1]) < 1e-9}


ROOMS = box(0, 0, 9, 6).difference(box(.15, .15, 4, 5.85)).difference(box(4.15, .15, 8.85, 5.85))
UP = ((0, 0, 0), (0, 0, 3))


@pytest.mark.parametrize("shape, key, x, moves", [
    (box(0, 0, 8, .2), DOOR, 3, [((0, 0, 3), (0, 0, 3)), ((8, 0, 0), (8, 0, 3))]),
    (ROOMS, WINDOW, 3, [((0, 0, 3), (0, 0, 3)), ((9, 0, 0), (9, 0, 3))]),
    (ROOMS, WINDOW, 4.1, [UP, ((0, -1, 0), (0, -1, 3)), ((9, 0, 0), (9, 0, 3))]),
    (ROOMS, DOOR, 4.6, [UP, ((0, -1, 0), (0, -1, 3)), ((9, 0, 0), (9, 0, 3))])])
def test_a_door_in_a_thin_wall_that_has_folded_stays_in_its_hole(shape, key, x, moves):
    prj = house(shape=shape, h=3.0)
    door = put(prj, key, (x, 0, 1.4))
    h, was = mouth(prj, door), at(prj, door)
    for a, b in moves:
        edge(prj, a, b, (0, -1, 0))
        assert mouth(prj, door) == h and whole(prj).is_closed()
    assert np.array_equal(at(prj, door), was)


def test_a_lamp_goes_with_a_part_of_a_wall_that_has_folded():
    prj = house()
    put(prj, WINDOW, (6, 0, 1.6))
    edge(prj, (0, 0, 3.2), (0, 0, 3.2), (0, -1, 0))
    light = lamp(prj, (11.9, 0, .2))
    was = at(prj, light)
    edge(prj, (12, 0, 0), (12, 0, 3.2), (0, -1, 0))
    assert at(prj, light)[1] < was[1] - .5 and in_the_wall(prj, light) < 1e-6


# ---------------------------------------------------------------------------------------------- far from 0,0
FAR = (612000, 172000)


@pytest.mark.parametrize("shape", [box(0, 0, 8, .15), box(0, 0, 8, .2), ROOMS])
@pytest.mark.parametrize("key", ["window_round", "window_arched", "door_arched", WINDOW])
def test_far_from_0_0_a_window_through_a_thin_wall_does_not_stop_the_drag(key, shape):
    """Its hole has corners halfway through the wall there."""
    prj = house(shape=translate(shape, *FAR), h=3.0)
    window = put(prj, key, (FAR[0] + 2.5, FAR[1], 1.5))
    b, h = prj.buildings[0].id, len(mouth(prj, window))
    base, was = prj.building_pose([b]), at(prj, window)
    for d in [(0, -.05 * k, 0) for k in range(1, 21, 3)] + [(-.8, -.6, 0), (.05, -.3, 0), (.1, .02, 0), (-1, 0, 0)]:
        prj.move_edge(b, (*FAR, 0), (*FAR, 3), d, base=base, checkpoint=False)
        assert whole(prj).is_closed() and edge_moves.through_itself(walls(prj)) == 0
        assert len(mouth(prj, window)) == h and in_the_wall(prj, window) < 1e-6
    prj.move_edge(b, (*FAR, 0), (*FAR, 3), (0, -1, 0), base=base, checkpoint=False)
    assert at(prj, window)[1] < was[1] - .5


@pytest.mark.parametrize("turned", [35, 66, 78])
def test_far_from_0_0_the_triangles_of_one_face_do_not_stop_the_drag(turned):
    """There are splinters round the hole of a round window there, and they touch each other."""
    def there(x, y):
        c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned))
        return FAR[0] + x * c - y * s, FAR[1] + x * s + y * c

    out = np.subtract(there(0, 1), FAR)
    prj = house(shape=translate(rotate(box(0, 0, 8, .12), turned, origin=(0, 0)), *FAR))
    windows = [put(prj, WINDOW, (*there(3.7, .12), 1.6), (*out, 0)),
               put(prj, "window_round", (*there(5.8, 0), 1.6), (*-out, 0))]
    h, p = [mouth(prj, g) for g in windows], there(0, .12)
    p = min(walls(prj).vertices[:, :2], key=lambda q: np.hypot(*(q - p)))
    edge(prj, (*p, 0), (*p, 3.2), (*.5 * out, 0))
    assert walls(prj).is_closed() and edge_moves.through_itself(walls(prj)) == 0
    assert [len(mouth(prj, g)) for g in windows] == [len(m) for m in h]


# ---------------------------------------------------------------------------------------------- too far
@pytest.mark.parametrize("w, d", [(.1, (.095, .02, 0)), (.1, (.1, -.1, 0)), (.15, (.145, -.1, 0)), (.2, (.2, 0, 0))])
def test_a_house_without_doors_may_get_a_thin_wall(w, d):
    prj = house(shape=shell(w))
    corner(prj, d)
    assert walls(prj).is_closed() and edge_moves.through_itself(walls(prj)) == 0


@pytest.mark.parametrize("shape", [shell(.1), COURT])
@pytest.mark.parametrize("d", [(5, 5, 0), (4.5, 6, 0)])
def test_a_corner_that_goes_into_a_room_does_not_speak_of_doors(shape, d):
    prj = house(shape=shape)
    with pytest.raises(FaceError) as e:
        corner(prj, d)
    assert "door" not in str(e.value)


@pytest.mark.parametrize("off", [(0, 0), (-6.55e-6, -7.53e-6), (3e-6, 0), (0, 8e-6), (2e-5, -2e-5)])
def test_a_corner_that_lands_on_a_corner_of_a_recess_goes_into_the_house(off):
    """Right on it, or a hair beside it: that corner then lies on the edges of the faces that fold."""
    prj = house(h=4, shape=Polygon([(0, 0), (12, 0), (12, 5), (6, 5), (6, 9), (0, 9)]))
    door = put(prj, DOOR, (4, 0, 1.6))
    P = walls(prj).vertices
    x, y = P[(np.abs(P[:, 0] - 3.5) < 1e-6) & (P[:, 1] > .01) & (P[:, 1] < 1)][0, :2]
    was = walls(prj)
    with pytest.raises(FaceError):
        edge(prj, (12, 5, 0), (12, 5, 4), (x - 12 + off[0], y - 5 + off[1], 0))
    assert walls(prj) is was and mouth(prj, door)


# ---------------------------------------------------------------------------------------------- many windows
def test_a_wall_full_of_round_windows_is_not_slow():
    """The time of a step does not go up with the square of the number of windows (it was ten times that of the plain
    move, and more with more of them)."""
    prj = house(shape=box(0, 0, 40, 12), h=12.0)
    for z in (1.6, 4.6, 7.6):
        for x in range(3, 38, 5):
            put(prj, "window_round", (x, 0, z))
    b, s = prj.buildings[0].id, walls(prj)
    ids = np.flatnonzero(np.hypot(*s.vertices[:, :2].T) < 1e-9)
    base = prj.building_pose([b])
    steps = [(0, -.1 * k, 0) for k in range(1, 6)]

    def times(fn):
        out = []
        for d in steps:
            t = time.perf_counter()
            fn(d)
            out.append(time.perf_counter() - t)
        return min(out[1:])

    plain = times(lambda d: edge_moves.moved(s, ids, d))
    full = times(lambda d: prj.move_edge(b, (0, 0, 0), (0, 0, 12), d, base=base, checkpoint=False))
    assert full < 5 * plain + .1
