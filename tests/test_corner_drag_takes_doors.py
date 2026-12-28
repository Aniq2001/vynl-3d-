"""Move on a corner of a house turns the two walls that meet there: the doors, windows and other things on them go along
(edge_things.py), in the project, with the mouse, and back again with one Undo."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import edge_moves, opening_fit
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.room_ops import wall_designs
from postterra_sketchmapper.solid import FaceError
from test_erase_edges import aim
from test_house_takes_its_doors import lamp
from test_pushed_wall_takes_its_doors import (  # noqa: F401
    DOOR, E, S, W, WINDOW, at, build, hole, house, put, send, shared, whole, win)

SW = (0, 0)  # the corner of the house that is dragged: the south wall (y=0) and the west one (x=0) meet there


def corner(prj, d, xy=SW, base=None, h=None):
    """Move the upright edge of the house at *xy* by *d*."""
    b = prj.buildings[0]
    x, y = xy
    return prj.move_edge(b.id, (x, y, b.base_z), (x, y, b.roof_z if h is None else h), d, base=base)


def walls(prj):
    """The house without its roof piece."""
    return _solid_of(prj.buildings[0])


def in_the_wall(prj, gid) -> float:
    """How far the door is from the face that it looks out of; it must be on one that looks the same way."""
    g = prj.group(gid)
    s, n, o = walls(prj), opening_fit._out(g), g.matrix[:3, 3]
    off = [abs(float((s.vertices[s.faces[f][0][0]] - o) @ s.normal(f)))
           for f in np.flatnonzero(s.normals() @ n > 1 - 1e-9)]
    return min(off, default=np.inf)


def goes(prj, d, xy=SW, **kw):
    """The corner dragged by *d*: every door is in its hole as before, and in the wall, and that stays flat."""
    gids = [g.id for g, _k, _v in wall_designs(prj)]
    holes, faces = [hole(prj, g) for g in gids], len(walls(prj).faces)
    assert all(holes)
    corner(prj, d, xy, **kw)
    s = walls(prj)
    assert whole(prj).is_closed() and s.is_closed() and edge_moves.through_itself(s) == 0
    assert len(s.faces) == faces, "no wall is folded"
    assert [hole(prj, g) for g in gids] == holes
    assert max(in_the_wall(prj, g) for g in gids) < 1e-6
    return s


def along(prj, gid, end) -> tuple:
    """(how far the door is from the end of its wall, seen from above; how high it is)."""
    p = at(prj, gid)
    return round(float(np.hypot(*(p[:2] - end))), 5), round(float(p[2]), 5)


# ---------------------------------------------------------------------------------------------- the walls turn
@pytest.mark.parametrize("d", [(-4, -5, 0), (0, -2, 0), (1, 1.5, 0), (-2, 0, 0), (0.3, 0, 0)])
@pytest.mark.parametrize("roof, locked", [(None, True), ("gable", True), ("gable", False), ("hip", True)])
def test_the_doors_go_with_the_walls_that_turn(roof, locked, d):
    prj = house(roof, locked=locked)
    door, window = put(prj, DOOR, (4, 0, 1.6)), put(prj, WINDOW, (9, 0, 1.6))
    west, east = put(prj, WINDOW, (0, 5, 1.6), W), put(prj, WINDOW, (12, 4, 1.6), E)
    was = [along(prj, door, (12, 0)), along(prj, window, (12, 0)), along(prj, west, (0, 8)), along(prj, east, (12, 0))]
    b, steps = prj.buildings[0], len(prj._undo)
    goes(prj, d)
    assert [along(prj, door, (12, 0)), along(prj, window, (12, 0)), along(prj, west, (0, 8)),
            along(prj, east, (12, 0))] == was, "as far from the corner that stays, and as high"
    assert len(prj._undo) == steps + 1
    moved = [at(prj, g) for g in (door, window, west, east)]
    prj.undo()
    assert np.array_equal(prj.buildings[0].solid.vertices, b.solid.vertices)
    assert at(prj, door) == pytest.approx((4, 0, at(prj, door)[2])) and in_the_wall(prj, door) < 1e-9
    prj.redo()
    assert np.allclose([at(prj, g) for g in (door, window, west, east)], moved)


def test_far_from_the_middle_of_the_map():
    x, y = 612000.0, 172000.0
    prj = house("gable", shape=box(x, y, x + 12, y + 8))
    door, west = put(prj, DOOR, (x + 4, y, 1.6)), put(prj, WINDOW, (x, y + 5, 1.6), W)
    goes(prj, (-3, -2, 0), (x, y))
    assert along(prj, door, (x + 12, y))[0] == 8 and along(prj, west, (x, y + 8))[0] == 3


def test_every_step_of_a_drag_starts_from_the_same_place():
    """As the mouse goes, and a typed distance after it: the things that a step does not take stand where they were."""
    prj, once = house("gable"), house("gable")
    ids = [[put(p, DOOR, (4, 0, 1.6)), put(p, WINDOW, (0, 5, 1.6), W)] for p in (prj, once)]
    base = prj.building_pose([prj.buildings[0].id])
    for d in ((-1, -1, 0), (-4, -5, 0), (0, -3, 0)):
        corner(prj, d, base=base)
    corner(once, (0, -3, 0))
    assert np.allclose([at(prj, g) for g in ids[0]], [at(once, g) for g in ids[1]])
    assert np.allclose(whole(prj).vertices, whole(once).vertices)
    corner(prj, (0, 0, 0), base=base)
    assert at(prj, ids[0][0])[:2] == pytest.approx((4, 0)) and at(prj, ids[0][1])[:2] == pytest.approx((0, 5))


def test_what_only_hangs_on_the_wall_goes_too():
    prj = house()
    light, other = lamp(prj, (5, 0, 2)), lamp(prj, (12, 4, 2), E)
    prj.add_sticker(np.full((4, 4, 3), 90, np.uint8), (8, 0, 1.5), S, .8, .8)
    corner(prj, (0, -5, 0))
    assert in_the_wall(prj, light) < 1e-6 and along(prj, light, (12, 0)) == (7, 2)
    assert at(prj, other) == pytest.approx((12, 4, 2))
    st = prj.stickers[0]
    assert np.hypot(*(np.asarray(st.center)[:2] - (12, 0))) == pytest.approx(4)
    assert whole(prj).face_at(st.center, st.normal) is not None and len(st.decal.faces)


def test_a_niche_and_a_shape_drawn_on_the_wall_turn_with_it():
    prj = house()
    b = prj.buildings[0].id
    put(prj, DOOR, (3, 0, 1.6))
    for x in (6, 9):
        prj.draw_on_face(b, (x, 0, 2), S, [(x - 1, 0, 1), (x + 1, 0, 1), (x + 1, 0, 2.5), (x - 1, 0, 2.5)])
    prj.push_pull_face(b, (6, 0, 2), S, -0.3)
    s = goes(prj, (-2, -3, 0))
    n = np.array((-3, -14, 0)) / np.hypot(3, 14)  # square to the wall from (-2, -3) to (12, 0)
    way = np.array((14, 3, 0)) / np.hypot(3, 14)
    drawn, back = (np.array((12, 0, 2)) - far * way - deep * n for far, deep in ((3, 0), (6, 0.3)))
    assert [s.area(s.face_at(p, n)) for p in (drawn, back)] == pytest.approx([3, 3])


# ---------------------------------------------------------------------------------------------- with the mouse
def seen(w, gid) -> np.ndarray:
    """The middle of what is drawn of door *gid*."""
    mids = w.project.group_items(gid)[1]
    box_ = [a.GetBounds() for o, a in zip(w.model_objs, w.model_actors) if getattr(o, "model_id", None) in mids]
    lo, hi = np.min([b[::2] for b in box_], axis=0), np.max([b[1::2] for b in box_], axis=0)
    return (lo + hi) / 2


def grab(w, *to, start=(0.0, 0.0, 2.0)):
    """Move pressed on the upright edge of the house and dragged to each of *to*; still held."""
    aim(w, (-14, -22, 12), (4, 2, 1.5))
    w.set_mode("movebld")
    send(w, "_on_mouse_move", start)
    send(w, "_on_left_press", start)
    assert w._drag["kind"] == "edge" and not w._drag.get("point")
    for p in to:
        send(w, "_on_mouse_move", (*p, start[2]))


@pytest.mark.parametrize("roof", [None, "gable"])
def test_the_doors_are_seen_turning_with_the_wall(win, roof):
    was = build(win, roof)
    door, window, east = was
    prj, first, steps = win.project, seen(win, east), len(win.project._undo)
    n0 = len(walls(prj).faces)
    grab(win)
    for p in ((-.5, -.5), (-1, -1.5), (-2, -4), (-1, -3)):
        send(win, "_on_mouse_move", (*p, 2.0))
        go = win._drag["delta"]
        assert np.allclose(go[:2], p, atol=.12) and len(walls(prj).faces) == n0
        assert max(in_the_wall(prj, g) for g in was) < 1e-6 and all(hole(prj, g) for g in was)
        for g in (door, window):
            assert np.hypot(*(seen(win, g) - at(prj, g))[:2]) < .35, "drawn where it is"
        assert np.allclose(seen(win, east), first)
    win.escape_pressed()
    assert [tuple(at(prj, g)) for g in was] == [tuple(p) for p in was.values()] and len(prj._undo) == steps
    assert np.hypot(*(seen(win, door) - was[door])[:2]) < .35


def test_typed_after_the_drag_and_undone(win):
    was = build(win, "gable")
    prj, steps = win.project, len(win.project._undo)
    grab(win, (0, -1), (0, -2))
    send(win, "_on_left_release", (0, -2, 2.0))
    if win._drag_held():
        send(win, "_on_left_press", (0, -2, 2.0))
        send(win, "_on_left_release", (0, -2, 2.0))
    for text, y in (("3", -3), ("1", -1), ("5", -5)):
        win._cmd_submit(text)
        assert np.allclose(prj.buildings[0].polygon.bounds[1], y)
        assert max(in_the_wall(prj, g) for g in was) < 1e-6 and all(hole(prj, g) for g in was)
        assert along(prj, list(was)[0], (12, 0))[0] == 9
    assert len(prj._undo) == steps + 1
    win.undo()
    assert [tuple(at(prj, g)) for g in was] == [tuple(p) for p in was.values()]


def test_the_corner_does_not_stick_to_the_doors_that_go_with_it(win):
    build(win)
    grab(win, (-.5, -.5))
    win.osnap_on = True
    try:
        for y in (-.6, -.3, .3, .6):  # (seen from here the door is behind the mouse)
            send(win, "_on_mouse_move", (-.03, y, 2.0))
            assert "Endpoint" not in win.statusBar().currentMessage()
    finally:
        win.osnap_on = False
        win.escape_pressed()


# ---------------------------------------------------------------------------------------------- where it can't go
def test_a_wall_too_short_for_its_window_is_refused():
    prj = house()
    window = put(prj, WINDOW, (3, 0, 1.6))
    before = whole(prj)
    with pytest.raises(FaceError, match="fit on"):
        corner(prj, (2.8, 0, 0))
    with pytest.raises(FaceError):
        corner(prj, (6, 1, 0))
    assert np.array_equal(whole(prj).vertices, before.vertices) and at(prj, window)[0] == 3
    goes(prj, (1.5, 1, 0))


def test_windows_that_would_go_through_each_other_are_refused():
    """The south and the east wall close like scissors on the windows beside the corner where they meet."""
    prj = house()
    put(prj, WINDOW, (11, 0, 1.6)), put(prj, WINDOW, (12, 1, 1.6), E)
    before = whole(prj)
    with pytest.raises(FaceError, match="pass through"):
        corner(prj, (9, 7, 0))
    assert np.array_equal(whole(prj).vertices, before.vertices)
    goes(prj, (3, 3, 0))


# ---------------------------------------------------------------------------------------------- walls that fold or lean
@pytest.mark.parametrize("key, high", [(DOOR, 1.0), (WINDOW, 1.6)])
@pytest.mark.parametrize("z, y", [(0, -1), (0, 1), (3.2, -1), (3.2, 1)])
def test_the_foot_or_the_top_of_a_wall_leans_it_with_its_doors(z, y, key, high):
    prj = house()
    one, east = put(prj, key, (4, 0, high)), put(prj, WINDOW, (12, 4, 1.6), E)
    foot, holes = at(prj, one)[2], [hole(prj, one), hole(prj, east)]
    prj.move_edge(prj.buildings[0].id, (0, 0, z), (12, 0, z), (0, y, 0))
    s = whole(prj)
    assert s.is_closed() and edge_moves.through_itself(s) == 0 and [hole(prj, one), hole(prj, east)] == holes
    assert in_the_wall(prj, one) < 1e-6 and at(prj, east) == pytest.approx((12, 4, at(prj, east)[2]))
    up = np.array([0, 0, 3.2]) + ((0, -y, 0) if z == 0 else (0, y, 0))
    far = (at(prj, one) - (4, y if z == 0 else 0, 0)) @ up / np.linalg.norm(up)  # from the foot of the wall
    if key == DOOR and (z == 0) == (y < 0):  # it leans back: the door's recess would go down through the floor
        assert foot < far < foot + 0.1
    else:
        assert far == pytest.approx(foot)


def test_a_wall_that_folds_keeps_its_door_in_the_hole():
    prj = house()
    door = put(prj, DOOR, (4, 0, 1.6))
    was, h = at(prj, door), hole(prj, door)
    b = prj.buildings[0]
    prj.move_edge(b.id, (0, 0, 3.2), (0, 0, 3.2), (0, -1, 0))  # its top corner alone
    assert np.array_equal(at(prj, door), was) and whole(prj).is_closed() and h


def test_the_edge_of_the_hole_itself_moves_as_before():
    prj = house()
    window = put(prj, WINDOW, (6, 0, 1.6))
    s, was = whole(prj), at(prj, window)
    f = s.face_at((2, 0, 1), S)
    ring = s.vertices[s.faces[f][1]]
    side = ring[np.isclose(ring[:, 0], ring[:, 0].max())]
    prj.move_edge(prj.buildings[0].id, side[0], side[1], (0.2, 0, 0))
    assert np.array_equal(at(prj, window), was) and whole(prj).is_closed()


# ---------------------------------------------------------------------------------------------- thin walls, one piece
def test_a_door_right_through_a_thin_wall():
    prj = house(shape=box(0, 0, 8, 0.2))
    door = put(prj, DOOR, (4, 0, 1.0))
    corner(prj, (0, -0.6, 0))
    s = whole(prj)
    assert s.is_closed() and edge_moves.through_itself(s) == 0 and in_the_wall(prj, door) < 1e-6
    n = opening_fit._out(prj.group(door))
    mid = at(prj, door) + (0, 0, 1.0)
    assert sum(len(face) > 1 for face in s.faces) == 2, "it still goes right through"
    assert s.face_at(mid - 0.1 * n, n) is None
    with pytest.raises(FaceError):
        corner(prj, (0, 1.5, 0), (0, -0.6))


def test_a_house_whose_roof_is_part_of_it():
    """Its south wall turns with the door; the gable wall folds, as its ridge stays."""
    prj = house("gable")
    door, west = put(prj, DOOR, (4, 0, 1.6)), put(prj, WINDOW, (0, 5, 1.6), W)
    prj.explode_buildings([prj.buildings[0].id])
    was = at(prj, west)
    corner(prj, (0, 1.5, 0), h=3.2)
    assert whole(prj).is_closed() and in_the_wall(prj, door) < 1e-6 and along(prj, door, (12, 0))[0] == 8
    assert np.array_equal(at(prj, west), was)


def test_the_paint_of_a_wall_goes_with_it():
    prj = house()
    put(prj, DOOR, (4, 0, 1.6))
    b = prj.buildings[0]
    f, w = (b.solid.face_at(p, n) for p, n in (((8, 0, 1), S), ((0, 5, 1), W)))
    paint = {f"solid:{f}": "south", f"solid:{w}": "west"}
    prj.building_face_textures[b.id] = dict(paint)
    corner(prj, (-4, -6, 0))
    assert prj.building_face_textures[b.id] == paint


def test_a_locked_door_stays_and_the_wall_folds_round_it():
    prj = house()
    locked, free = put(prj, DOOR, (4, 0, 1.6)), put(prj, WINDOW, (0, 5, 1.6), W)
    prj.group(locked).locked = True
    was, s = at(prj, locked), walls(prj)
    corner(prj, (-2, -3, 0))
    assert np.array_equal(at(prj, locked), was) and whole(prj).is_closed()
    (ring,) = s.faces[s.face_at((8, 0, 1), S)][1:]
    now = {tuple(p) for p in walls(prj).vertices.round(6).tolist()}
    assert all(tuple(p) in now for p in s.vertices[ring].round(6).tolist()), "its hole is where it was"
    assert in_the_wall(prj, free) < 1e-6 and along(prj, free, (0, 8))[0] == 3


def test_a_plain_block_keeps_the_paint_and_the_lamps_on_its_walls():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12, 8), 3.2, base_z=0.0)
    light = lamp(prj, (5, 0, 2))
    picture = np.full((4, 4, 3), 90, np.uint8)
    for p, n, name in (((8, 0, 1), S, "south"), ((12, 4, 1), E, "east")):
        prj.set_face_texture(b.id, prj.face_key_at(b.id, p, n, roof_part=False), picture, 1.0, 1.0, name)
    assert prj.building(b.id).solid is None
    corner(prj, (0, -9, 0))
    s, found = walls(prj), {}
    for key, tex in prj.building_face_textures[b.id].items():
        found[tex.name] = s.normal(int(key.split(":")[1]))
    assert found["south"] == pytest.approx(np.array((9, -12, 0)) / 15) and found["east"] == pytest.approx(E)
    assert len(found) == 2 and in_the_wall(prj, light) < 1e-6
