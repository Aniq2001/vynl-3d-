"""Push/Pull on a wall takes the doors, windows and other things on it along (wall_things.py): in the project, with the
mouse, while it is drawn, and back again with one Undo."""
from __future__ import annotations

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import designs as ds, gui, wall_things
from postterra_sketchmapper.door_holes import Door, Walls
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.room_ops import wall_designs
from postterra_sketchmapper.solid import FaceError, Solid
from postterra_sketchmapper.ui.facetools import push_direction_for_angle, push_solid_face
from test_house_takes_its_doors import lamp

S, E, W, N = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
AT = (6.0, 0.0, 2.9)  # on the south wall, clear of its doors
DOOR, WINDOW = "door_panel", "window_casement"


def house(roof=None, h=3.2, shape=None, locked=True):
    p = Project()
    p.new_scene()
    b = p.add_building(box(0, 0, 12, 8) if shape is None else shape, h, base_z=0.0)
    if roof is not None:
        p.set_roof(b.id, RoofSpec(roof))
        p.set_roof_locked(b.id, locked)
    return p


def put(prj, key, point, n=S):
    return ds.place_in_wall(prj, key, prj.buildings[0].id, point, n)[1].id


def at(prj, gid):
    return prj.group(gid).matrix[:3, 3].copy()


def went(prj, was) -> list:
    """How far each door has gone since *was* {group: where it was}."""
    return [tuple((np.round(at(prj, g) - p, 5) + 0.0).tolist()) for g, p in was.items()]


def hole(prj, gid):
    """[(walls or roof, how big, how deep)] of the hole that door *gid* is set in; [] when it is in none."""
    key, vals = next((k, v) for g, k, v in wall_designs(prj) if g.id == gid)
    m = np.array(prj.group(gid).matrix, float)
    door = Door(gid, ds.opening_shape(key, vals), float(vals["depth"]), m)
    return [(part, round(p.area, 4), round(deep, 4)) for part, p, deep in Walls().blocks(prj.buildings[0], door, m)]


def whole(prj):
    return prj.view_solid(prj.buildings[0].id)


def same(a, b):
    return (a.is_closed() and b.is_closed() and len(a.faces) == len(b.faces)
            and a.volume() == pytest.approx(b.volume()) and np.allclose(a.bounds, b.bounds, atol=1e-6))


def push(prj, d, point=AT, n=S, **kw):
    """Push/Pull; what was drawn before it must be what it makes, with every door in its own hole."""
    bid, gids = prj.buildings[0].id, [g.id for g, _k, _v in wall_designs(prj)]
    holes, base = [hole(prj, g) for g in gids], prj.building_pose([bid])
    assert all(holes)
    drawn = prj.face_push_preview(bid, point, n, d, base=base, **kw)
    prj.push_pull_face(bid, point, n, d, base=base, **kw)
    assert whole(prj).is_closed() and [hole(prj, g) for g in gids] == holes
    assert drawn is None or same(drawn[3], whole(prj))


# ---------------------------------------------------------------------------------------------- the wall and its doors
@pytest.mark.parametrize("d", [1.5, -1.0])
def test_the_doors_of_a_pushed_wall_go_with_it(d):
    prj = house()
    was = {g: at(prj, g) for g in (put(prj, DOOR, (2, 0, 1.6)), put(prj, WINDOW, (9, 0, 1.6)),
                                   put(prj, WINDOW, (12, 4, 1.6), E))}
    b, steps = prj.buildings[0], len(prj._undo)
    push(prj, d)
    s = prj.buildings[0].solid
    assert went(prj, was) == [(0, -d, 0), (0, -d, 0), (0, 0, 0)], "the window in the next wall stays"
    assert np.allclose(s.normals(), b.solid.normals()), "the faces keep their numbers"
    assert s.volume() == pytest.approx(b.solid.volume() + 12 * 3.2 * d)
    assert len(prj._undo) == steps + 1
    prj.undo()
    assert went(prj, was) == [(0, 0, 0)] * 3 and np.array_equal(prj.buildings[0].solid.vertices, b.solid.vertices)
    prj.redo()
    assert went(prj, was)[0] == (0, -d, 0) and np.array_equal(prj.buildings[0].solid.vertices, s.vertices)


def roofed(roof, locked=True, **kw):
    prj = house("gable" if roof == "made by hand" else roof, locked=locked, **kw)
    if roof == "made by hand":
        prj.roof_face_edit(prj.buildings[0].id, lambda s: s)
    return prj


@pytest.mark.parametrize("roof, locked", [("gable", True), ("gable", False), ("hip", True), ("flat", False),
                                          ("made by hand", True), ("made by hand", False)])
def test_under_every_roof(roof, locked):
    """The gable's wall goes with the triangle on it and the window there, which is in the roof."""
    prj = roofed(roof, locked)
    south, east = put(prj, DOOR, (3, 0, 1.6)), [put(prj, WINDOW, (12, 4, 1.6), E)]
    if roof not in ("hip", "flat"):
        east.append(put(prj, "window_round", (12, 4, 4.3), E))
        assert hole(prj, east[1])[0][0] == "roof"
    was = {g: at(prj, g) for g in (south, *east)}
    for d in (1.0, -0.5):
        push(prj, d)
        assert went(prj, was) == [(0, -d, 0)] + [(0, 0, 0)] * len(east)
        prj.undo()
        push(prj, d, (12, 1.5, 2.9), E)
        assert went(prj, was) == [(0, 0, 0)] + [(d, 0, 0)] * len(east)
        prj.undo()
        if len(east) > 1:
            push(prj, d, (12, 2.6, 3.5), E)  # pressed on the triangle
            assert went(prj, was) == [(0, 0, 0)] + [(d, 0, 0)] * 2
            prj.undo()


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("roof, locked", [("gable", True), ("gable", False), ("hip", True), ("hip", False),
                                          ("pyramid", True), ("made by hand", True), ("made by hand", False)])
def test_the_eaves_do_not_stop_a_window_close_under_them(roof, locked, copy):
    prj = roofed(roof, locked)
    was = {g: at(prj, g) for g in (put(prj, WINDOW, (3, 0, 2.4)), put(prj, DOOR, (9, 0, 1.6)))}  # 10 cm of wall over it
    walls, eaves = prj.buildings[0].solid.volume(), prj.buildings[0].roof.solid.bounds[0][1]
    push(prj, 2.0, (6, 0, 1), copy=copy)
    b = prj.buildings[0]
    assert went(prj, was) == [(0, -2, 0)] * 2 and b.solid.volume() == pytest.approx(walls + 2 * 12 * 3.2)
    assert b.roof.solid.bounds[0][1] == pytest.approx(eaves - 2 if locked and roof != "made by hand" else eaves)
    push(prj, -2.0, (6, -2, 1))
    assert went(prj, was) == [(0, 0, 0)] * 2 and prj.buildings[0].solid.volume() == pytest.approx(walls)


@pytest.mark.parametrize("up", [0.0, 0.1])  # (up to the wall's top)
@pytest.mark.parametrize("roof", ["gable", "flat"])
def test_a_wall_pushed_up_to_the_edge_of_a_roof_that_stays(roof, up):
    """The edge of the roof lies over the window then: it is no part of the wall, and not in its hole."""
    for first in (0.4, 0.45):
        prj = house(roof, locked=False)
        eaves = -prj.buildings[0].roof.solid.bounds[0][1]
        window = put(prj, WINDOW, (3, 0, 2.4))
        prj.move_items(*prj.group_items(window), 0.0, 0.0, up)
        was, walls = {window: at(prj, window)}, prj.buildings[0].solid.volume()
        first = eaves + first - 0.4
        push(prj, first, (6, 0, 1))
        for d, copy in ((1.0, False), (1.0, True), (-0.7, False)):
            push(prj, d, (6, -first, 1), copy=copy)
            assert went(prj, was) == [(0, round(-first - d, 5), 0)]
            assert prj.buildings[0].solid.volume() == pytest.approx(walls + 12 * 3.2 * (first + d))
            prj.undo()
        prj.move_items(*prj.group_items(window), 3.0, 0.0, -1.0)
        assert hole(prj, window) and prj.buildings[0].solid.volume() == pytest.approx(walls + 12 * 3.2 * first)


def test_a_window_over_the_eaves_goes_with_its_wall():
    prj = house("gable")
    window = put(prj, WINDOW, (12, 4, 3.4), E)
    assert sorted(part for part, _a, _d in hole(prj, window)) == ["roof", "walls"]
    was = {window: at(prj, window)}
    for d in (1.0, -0.1, -1.0):
        push(prj, d, (12, 1.5, 2.0), E)
        assert went(prj, was) == [(d, 0, 0)]
        prj.undo()


def test_the_other_faces_leave_the_doors_where_they_are():
    prj = house()
    was = {g: at(prj, g) for g in (put(prj, DOOR, (3, 0, 1.6)), put(prj, WINDOW, (12, 4, 1.6), E))}
    for point, n in (((6, 4, 3.2), (0, 0, 1)), ((6, 4, 0), (0, 0, -1)), ((0, 4, 2), W), ((6, 8, 2), N)):
        push(prj, 1.0, point, n)
        assert went(prj, was) == [(0, 0, 0)] * 2
    prj = house("gable", locked=False)
    was = {g: at(prj, g) for g in (put(prj, WINDOW, (12, 4, 1.6), E), put(prj, "window_round", (12, 4, 4.3), E))}
    s = prj.buildings[0].roof.solid
    f = next(f for f in range(len(s.faces)) if s.normal(f)[2] > .5 and s.polygon2d(f)[0].area > 20)
    prj.push_pull_face(prj.buildings[0].id, s.loop_points(f).mean(axis=0), s.normal(f), 0.5)
    assert went(prj, was) == [(0, 0, 0)] * 2


@pytest.mark.parametrize("d", [1.0, -1.0])
def test_only_the_doors_of_the_pushed_part_of_a_parted_wall(d):
    prj = house()
    prj.split_face(prj.buildings[0].id, (1, 0, 1), S, (6, 0, 0), (6, 0, 3.2))
    was = {g: at(prj, g) for g in (put(prj, DOOR, (3, 0, 1.6)), put(prj, WINDOW, (9, 0, 1.6)))}
    push(prj, d, (1, 0, 2.9))
    assert went(prj, was) == [(0, -d, 0), (0, 0, 0)]


@pytest.mark.parametrize("d", [1.0, -1.0])
def test_a_window_over_the_line_goes_with_the_part_its_middle_is_on(d):
    for side, there in ((1, d), (11, 0.0)):
        prj = house()
        prj.split_face(prj.buildings[0].id, (1, 0, 1), S, (6, 0, 0), (6, 0, 3.2))
        window = put(prj, WINDOW, (3, 0, 1.6))
        prj.move_items(*prj.group_items(window), 2.8, 0.0)  # its middle left of the line
        was = {window: at(prj, window)}
        prj.push_pull_face(prj.buildings[0].id, (side, 0, 2.9), S, d)
        assert went(prj, was) == [(0, -there, 0)]
        s = prj.buildings[0].solid
        behind = was[window] + (-.3, .1 - there, .7)  # between the window's frame and the back of its hole
        assert s.is_closed() and s.volume() == pytest.approx(12 * 3.2 * 8 + 6 * 3.2 * d, abs=1.3)
        assert not _inside(s, behind) and _inside(s, behind + (0, .3, 0))


def _inside(s, p) -> bool:
    """Is the point *p* in the solid? (Faces it looks at from behind, along x.)"""
    hits = 0
    for f in range(len(s.faces)):
        n, P = s.normal(f), s.loop_points(f)
        if abs(n[0]) > 1e-6:
            t = float((P[0] - p) @ n) / n[0]
            poly, o, u, v = s.polygon2d(f)
            q = np.asarray(p, float) + (t, 0, 0) - o
            hits += t > 0 and poly.contains(Point(q @ u, q @ v))
    return hits % 2 == 1


@pytest.mark.parametrize("roof", [None, "gable"])
def test_a_surround_is_pulled_out_without_its_window_and_goes_with_the_wall(roof):
    prj = house(roof)
    window, bid = put(prj, WINDOW, (3, 0, 1.6)), prj.buildings[0].id
    was = {window: at(prj, window)}
    ring = [(2.25, 0, .75), (3.75, 0, .75), (3.75, 0, 2.45), (2.25, 0, 2.45)]  # 15 cm round the window
    prj.draw_on_face(bid, (2.3, 0, 1.5), S, ring)
    prj.push_pull_face(bid, (2.3, 0, 1.5), S, .08)
    assert went(prj, was) == [(0, 0, 0)]
    s0 = prj.buildings[0].solid
    for d in (1.0, .05, -.05, -1.0):
        prj.push_pull_face(bid, AT, S, d)
        s = prj.buildings[0].solid
        assert went(prj, was) == [(0, -d, 0)]
        assert s.is_closed() and s.volume() == pytest.approx(s0.volume() + 12 * 3.2 * d)
        assert s.face_at((2.3, -.08 - d, 1.5), S) is not None and s.face_at((3, .2 - d, 1.6), S) is not None
        prj.undo()


# ---------------------------------------------------------------------------------------------- how far
@pytest.mark.parametrize("roof", [None, "gable"])
def test_pushed_in_only_until_the_door_would_come_out_behind(roof):
    prj = house(roof)
    was = {put(prj, DOOR, (3, 0, 1.6)): None}
    was = {g: at(prj, g) for g in was}
    opposite = put(prj, DOOR, (3, 8, 1.6), N)  # (as deep a hole on the other side, just behind it)
    before, steps = whole(prj).vertices.copy(), len(prj._undo)
    with pytest.raises(FaceError, match=r"Offset limited to -7\.59 m .*needs the wall behind it"):
        prj.push_pull_face(prj.buildings[0].id, AT, S, -7.7)
    assert went(prj, was) == [(0, 0, 0)] and np.array_equal(whole(prj).vertices, before) and len(prj._undo) == steps
    push(prj, -7.59)
    assert went(prj, was) == [(0, 7.59, 0)] and hole(prj, opposite)


@pytest.mark.parametrize("roof", [None, "hip", "flat"])
def test_pulled_out_only_until_the_wall_opposite_covers_the_door(roof):
    yard = box(0, 0, 12, 8).difference(box(4, 0, 8, 5))
    prj = house(roof, shape=yard)
    was = {g: at(prj, g) for g in (put(prj, DOOR, (4, 2, 1.6), E), put(prj, WINDOW, (6, 5, 2.4), S))}
    with pytest.raises(FaceError, match=r"Offset limited to 3\.99 m .*in front"):
        prj.push_pull_face(prj.buildings[0].id, (4, 4, 1), E, 4.5)
    push(prj, 1.0, (4, 4, 1), E)
    push(prj, 2.0, (6, 5, 1), S)
    assert went(prj, was) == [(1, 0, 0), (0, -2, 0)]


LINED_UP = {  # [(what, where, the wall)]: an edge of the first is in line with one of the other's hole
    "opposite": [(WINDOW, (12, 2.85, 1.6), E), (WINDOW, (0, 4.05, 1.6), W)],
    "next to the door round the corner": [(WINDOW, (12, 7.2, 1.6), E), (DOOR, (10.45, 8, 1.6), N)],
    "next to the window nearer the corner": [(DOOR, (12, 7.3, 1.6), E), (WINDOW, (11.3, 8, 1.6), N)],
    "over each other": [(WINDOW, (12, 3, 1.0), E), (WINDOW, (0, 3, 2.4), W)]}


@pytest.mark.parametrize("roof", [None, "gable"])
@pytest.mark.parametrize("name", LINED_UP)
def test_a_window_exactly_in_line_with_another_keeps_its_own_hole(name, roof):
    into = -0.05 if "nearer" in name else -0.3  # (not past that window)
    for d, kw in ((1.0, {}), (0.05, {}), (into, {}), (1.0, {"copy": True})):
        prj = house(roof, h=3.6)
        gids = [put(prj, key, p, n) for key, p, n in LINED_UP[name]]
        was, walls = {g: at(prj, g) for g in gids}, prj.buildings[0].solid.volume()
        push(prj, d, (12, 1, .5), E, **kw)
        assert went(prj, was) == [(d, 0, 0), (0, 0, 0)]
        assert prj.buildings[0].solid.volume() == pytest.approx(walls + 8 * 3.6 * d)


def test_a_hole_right_through_a_thin_wall_stays_one():
    prj = house(shape=box(0, 0, 6, .2))
    door = put(prj, DOOR, (3, 0, 1.6))
    was, full = {door: at(prj, door)}, 6 * 3.2 - hole(prj, door)[0][1]
    for d in (1.0, -0.1):
        prj.push_pull_face(prj.buildings[0].id, (5, 0, 2), S, d)
        assert went(prj, was) == [(0, -d, 0)]
        assert whole(prj).is_closed() and whole(prj).volume() == pytest.approx(full * (.2 + d))
        prj.undo()
    with pytest.raises(FaceError, match="Offset limited to -0.19 m"):
        prj.push_pull_face(prj.buildings[0].id, (5, 0, 2), S, -.2)


def test_a_hole_made_deeper_by_hand_and_a_bigger_window():
    prj = house()
    deep, big = put(prj, WINDOW, (3, 0, 1.6)), put(prj, WINDOW, (8, 0, 1.6))
    prj.push_pull_face(prj.buildings[0].id, (3, .2, 1.6), S, -.3)
    prj.scale_items(*prj.group_items(big), 1.4, origin=(8.0, 0.0))
    assert hole(prj, deep)[0][2] == pytest.approx(.5) and hole(prj, big)[0][2] == pytest.approx(.28)
    was = {g: at(prj, g) for g in (deep, big)}
    push(prj, 1.0, (11, 0, 2.9))
    push(prj, -2.0, (11, -1, 2.9))
    assert went(prj, was) == [(0, 1, 0)] * 2
    with pytest.raises(FaceError, match=r"limited to -6\.49 m"):
        prj.push_pull_face(prj.buildings[0].id, (11, 1, 2.9), S, -6.6)


# ---------------------------------------------------------------------------------------------- ways to push
def test_a_typed_distance_starts_where_the_drag_did():
    prj = house("gable")
    door = put(prj, DOOR, (3, 0, 1.6))
    was, bid, s0 = {door: at(prj, door)}, prj.buildings[0].id, whole(prj)
    base = prj.building_pose([bid])
    prj.checkpoint()
    for d in (0.5, 2.0, -1.0, 1.0):
        prj.push_pull_face(bid, AT, S, d, checkpoint=False, base=base)
        assert went(prj, was) == [(0, -d, 0)] and hole(prj, door) == [("walls", 2.2, .2)]
    prj.undo()
    assert went(prj, was) == [(0, 0, 0)] and same(whole(prj), s0)


@pytest.mark.parametrize("roof", [None, "gable", "hip"])
def test_pushed_back_to_nothing_all_stands_where_it_was(roof):
    prj = house(roof)
    bid, picture = prj.buildings[0].id, np.full((8, 8, 3), 200, np.uint8)
    was = {g: at(prj, g) for g in (put(prj, DOOR, (2, 0, 1.6)), put(prj, WINDOW, (9, 0, 1.6)),
                                   ds.place_on_wall(prj, "ac_unit", bid, (6, 0, 1.8), S)[0].id)}
    prj.add_sticker(picture, (4, 0, 1.2), S, .8, .8)
    base, s0 = prj.building_pose([bid]), whole(prj)
    for d in (1.0, 0.0, -0.5, 0.0, 0.5):
        prj.push_pull_face(bid, AT, S, d, checkpoint=False, base=base)
        assert went(prj, was) == [(0, 0.0 - d, 0)] * 3 and np.allclose(prj.stickers[0].center, (4, -d, 1.2))
        assert all(hole(prj, g) for g in list(was)[:2]) and len(prj.stickers[0].decal.faces)
        assert d or same(whole(prj), s0)


@pytest.mark.parametrize("locked", [True, False])
def test_what_does_not_go_at_an_angle_stands_where_it_was_before_the_drag(locked):
    """An angled push moves the wall's face alone, not the gable's triangle with its window."""
    prj = house("gable", locked=locked)
    bid, spot = prj.buildings[0].id, (12, 1.5, 1.0)
    was = {g: at(prj, g) for g in (put(prj, WINDOW, (12, 4, 1.6), E), put(prj, "window_round", (12, 4, 4.3), E))}
    base, way = prj.building_pose([bid]), push_direction_for_angle(E, 60)
    b0 = base["buildings"][bid]
    for back in (spot, None):  # (None: a push that takes nothing along)
        prj.push_pull_face(bid, spot, E, 1.0, checkpoint=False, base=base)
        assert went(prj, was) == [(1, 0, 0)] * 2
        sides = [] if back is None else wall_things.hung(prj, b0, base).on([("walls", b0.solid.face_at(back, E))])
        hung = prj.hung_push(b0, sides, 1.0, direction=way, base=base)
        prj._face_edit(bid, lambda s: push_solid_face(s, spot, E, 1.0, direction=way), checkpoint=False, base=base,
                       hung=hung)
        assert went(prj, was) == [(0, 0, 0) if back is None else tuple(np.round(way, 5).tolist()), (0, 0, 0)]


@pytest.mark.parametrize("roof", [None, "gable"])
def test_with_ctrl_the_door_is_in_the_new_wall(roof):
    prj = house(roof)
    was = {g: at(prj, g) for g in (put(prj, DOOR, (3, 0, 1.6)), put(prj, WINDOW, (9, 0, 1.6)))}
    walls = prj.buildings[0].solid
    push(prj, 1.0, copy=True)
    assert went(prj, was) == [(0, -1, 0)] * 2
    s = prj.buildings[0].solid
    assert len(s.faces) == len(walls.faces) + 4, "the new sides are faces of their own"
    assert s.volume() == pytest.approx(walls.volume() + 12 * 3.2)


def test_pushed_at_an_angle_the_door_goes_the_same_way():
    prj = house()
    door, bid = put(prj, DOOR, (3, 0, 1.6)), prj.buildings[0].id
    was, b0, way = {door: at(prj, door)}, prj.buildings[0], push_direction_for_angle(S, 60)
    hung = prj.hung_push(b0, prj.hung_at(b0, AT, S), 1.0, direction=way)
    prj._face_edit(bid, lambda s: push_solid_face(s, AT, S, 1.0, direction=way), hung=hung)
    assert went(prj, was) == [tuple(np.round(way, 5))]
    assert whole(prj).is_closed() and hole(prj, door) == [("walls", 2.2, .2)]


def angled(prj, point, n, d, degrees):
    """The wall's face pushed at an angle, as a typed "1 @60" does it; the way it went."""
    bid, b0, way = prj.buildings[0].id, prj.buildings[0], push_direction_for_angle(n, degrees)
    face = _solid_of(b0).face_at(point, n)
    hung = prj.hung_push(b0, wall_things.hung(prj, b0).on([("walls", face)]), d, direction=way)
    prj._face_edit(bid, lambda s: push_solid_face(s, point, n, d, direction=way), hung=hung)
    assert whole(prj).is_closed()
    return tuple((np.round(d * np.asarray(way), 5) + 0.0).tolist())


@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("d, degrees", [(1.0, 60), (-1.0, 60), (1.0, 20), (1.0, 120), (-0.5, 120)])
def test_the_roof_does_not_stop_a_gable_wall_at_an_angle(d, degrees, locked):
    prj = house("gable", h=4.0, locked=locked)
    low, high = put(prj, WINDOW, (12, 4, 1.6), E), put(prj, "window_round", (12, 4, 5.2), E)
    over = [put(prj, WINDOW, (12, 6, 4.0), E)] if (d, degrees) != (-0.5, 120) else []  # (over the eaves: not in and up)
    was = {g: at(prj, g) for g in (low, high, *over)}
    way = angled(prj, (12, 1, 2), E, d, degrees)
    assert went(prj, was) == [way, (0, 0, 0), *[way for _g in over]] and hole(prj, low) == [("walls", 1.68, .2)]


def test_a_window_in_a_surround_does_not_stop_a_push_it_does_not_go_with():
    yard = box(0, 0, 12, 8).difference(box(4, 0, 8, 5))
    for shape, n, spot, ring in (
            (None, S, (2.3, 0, 1.5), [(2.25, 0, .75), (3.75, 0, .75), (3.75, 0, 2.45), (2.25, 0, 2.45)]),
            (yard, E, (4, 1.8, 1.5), [(4, 1.75, .75), (4, 3.25, .75), (4, 3.25, 2.45), (4, 1.75, 2.45)])):
        prj = house(shape=shape)
        middle = np.mean(ring, axis=0)
        window, bid = put(prj, WINDOW, middle, n), prj.buildings[0].id
        prj.draw_on_face(bid, spot, n, ring)
        prj.push_pull_face(bid, spot, n, .3)
        was, wall = {window: at(prj, window)}, (*middle[:2], 2.9)
        if shape is None:
            for d in (1.0, -0.5):
                angled(prj, AT, n, d, 60)
                assert went(prj, was) == [(0, 0, 0)]
                prj.undo()
        else:  # (4 m to the wall opposite, 3.7 from the surround)
            sides = prj.hung_at(prj.buildings[0], wall, n)
            assert wall_things.stop(sides, 5.0)[0] == pytest.approx(3.69)
            assert wall_things.stop(sides, 5.0, copy=True) == (5.0, None), "with Ctrl it stays"
            prj.push_pull_face(bid, wall, n, 3.8, copy=True)
            assert went(prj, was) == [(0, 0, 0)]


def test_the_windows_of_a_round_wall_go_out_with_it():
    corners = [(8 * np.cos(a), 8 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
    prj = house(shape=Polygon(corners))
    s = _solid_of(prj.buildings[0])
    sides = [(s.loop_points(f).mean(axis=0), s.normal(f)) for f in range(len(s.faces)) if abs(s.normal(f)[2]) < .1]
    gids = [put(prj, WINDOW, (*p[:2], 1.6), n) for p, n in sides[:3]]
    was, (p, n) = {g: at(prj, g) for g in gids}, sides[0]
    push(prj, .5, (*p[:2], 2.9), n, soft=50.0)
    assert np.allclose(went(prj, was), [.5 * m for _p, m in sides[:3]], atol=1e-5), "all of the round wall"
    prj.undo()
    push(prj, .5, (*p[:2], 2.9), n, soft=20.0)
    assert np.allclose(went(prj, was), [.5 * n, (0, 0, 0), (0, 0, 0)], atol=1e-5), "one side alone"


@pytest.mark.parametrize("angle, x, y", [(17.3, 0, 0), (133.0, 200000.0, -150000.0)])
def test_a_turned_house_far_away(angle, x, y):
    def there(p):
        q = affinity.translate(affinity.rotate(Point(p[:2]), angle, origin=(0, 0)), x, y)
        return (q.x, q.y, p[2])

    a = np.radians(angle)
    south, east = (np.sin(a), -np.cos(a), 0.0), (np.cos(a), np.sin(a), 0.0)
    prj = house("gable", shape=affinity.translate(affinity.rotate(box(0, 0, 12, 8), angle, origin=(0, 0)), x, y))
    was = {g: at(prj, g) for g in (put(prj, DOOR, there((3, 0, 1.6)), south),
                                   put(prj, "window_round", there((12, 4, 4.3)), east))}
    push(prj, 1.0, there(AT), south)
    push(prj, -.5, there((12, 1.5, 2.0)), east)
    assert np.allclose(went(prj, was), [south, np.multiply(east, -.5)], atol=2e-5)


# ---------------------------------------------------------------------------------------------- what else is on it
@pytest.mark.parametrize("key, angle", [("window_arched", 12.0), ("window_arched", 27.3), ("door_arched", 27.3),
                                        ("door_arched", 61.0)])
def test_a_turned_house_saved_and_opened(tmp_path, key, angle):
    """A file has its corners to a millionth of a metre: the backs of the holes still go along as they are, and holes
    that are filled and cut again leave no slit as wide as that."""
    prj = house(shape=box(0, 0, 40, 8), h=5)
    gids = [put(prj, key, (x, 0, 2.0)) for x in range(3, 38, 4)]
    prj.rotate_items([prj.buildings[0].id], [m.id for m in prj.models], angle, origin=(0, 0))
    prj.save(tmp_path / "turned.ptsm")
    prj = Project.open(tmp_path / "turned.ptsm")
    b, a = prj.buildings[0], np.radians(angle)
    n, point = np.array([np.sin(a), -np.cos(a), 0.0]), (np.cos(a), np.sin(a), 4.8)
    sides = prj.hung_at(b, point, n)
    assert len(sides[0].recesses) == len(gids) and all(r.back is not None for r in sides[0].recesses)
    was = {g: at(prj, g) for g in gids}
    for d, copy, faces in ((0.5, False, 0), (-0.1, False, 0), (0.5, True, 4)):
        push(prj, d, point, n, copy=copy)
        assert went(prj, was) == [pytest.approx(tuple(n * d), abs=1e-5)] * len(gids)
        assert len(whole(prj).faces) == len(b.solid.faces) + faces
        assert whole(prj).volume() == pytest.approx(b.solid.volume() + 40 * 5 * d, abs=1e-3)
        prj.undo()


@pytest.mark.parametrize("angle", [31.0, 122.0, 290.0])
def test_a_turned_house_with_holes_that_meet_at_the_corner_saved_and_opened(tmp_path, angle):
    """The window's hole can't simply be closed there, and what fills it is as much too small as the file rounds."""
    prj = house(shape=box(0, 0, 20, 8), h=5)
    gid = put(prj, "window_arched", (19.3, 0, 2.0))
    put(prj, "window_arched", (20, 0.7, 2.0), E)
    prj.rotate_items([prj.buildings[0].id], [m.id for m in prj.models], angle, origin=(0, 0))
    prj.save(tmp_path / "turned.ptsm")
    prj = Project.open(tmp_path / "turned.ptsm")
    b, a = prj.buildings[0], np.radians(angle)
    n, was = np.array([np.sin(a), -np.cos(a), 0.0]), {gid: at(prj, gid)}
    push(prj, 0.5, (np.cos(a), np.sin(a), 4.8), n, copy=True)
    assert went(prj, was) == [pytest.approx(tuple(n * 0.5), abs=1e-5)]
    assert whole(prj).volume() == pytest.approx(b.solid.volume() + 20 * 5 * 0.5, abs=1e-3)


@pytest.mark.parametrize("copy", [False, True])
def test_paint_and_lines_stay_on_their_faces(copy):
    prj = house()
    bid = prj.buildings[0].id
    prj.split_face(bid, (1, 0, 1), S, (6, 0, 0), (6, 0, 3.2))
    put(prj, WINDOW, (3, 0, 1.6)), put(prj, WINDOW, (9, 0, 1.6))
    spots = {"left": ((1, 0, 2.9), S), "right": ((11, 0, 2.9), S), "east": ((12, 4, 2), E)}
    if not copy:  # (Ctrl makes that hole anew)
        spots["behind the window"] = ((3, .2, 1.6), S)
    for name, (p, n) in spots.items():
        prj.set_face_texture(bid, prj.face_key_at(bid, p, n, roof_part=False), np.full((4, 4, 3), 90, np.uint8), 1.0,
                             1.0, name)
    for d in (1.0, -1.0):
        push(prj, d, (1, 0, 2.9), copy=copy)
        s, found = prj.buildings[0].solid, {}
        for key, tex in prj.building_face_textures[bid].items():
            f = int(key.split(":")[1])
            if s.polygon2d(f)[0].area > 1:  # (not the narrow sides of the hole)
                found.setdefault(tex.name, []).append((round(float(s.loop_points(f)[:, 1].min()), 6),
                                                       tuple(s.normal(f).round(6) + 0.0)))
        want = {"left": [(-d, S)], "right": [(0, S)], "east": [(0, E)], "behind the window": [(.2 - d, S)]}
        assert found == {name: want[name] for name in spots}
        prj.undo()


def test_stickers_and_balconies_go_and_locked_doors_stay():
    prj = house()
    bid, picture = prj.buildings[0].id, np.full((8, 8, 3), 200, np.uint8)
    balcony = ds.place_on_wall(prj, "balcony_glass", bid, (9, 0, 2.6), S)[0].id
    lamp = ds.place_on_wall(prj, "ac_unit", bid, (12, 4, 2.0), E)[0].id
    prj.add_sticker(picture, (6, 0, 1.2), S, .8, .8)
    prj.add_sticker(picture, (12, 6, 1.2), E, .8, .8)
    was = {balcony: at(prj, balcony), lamp: at(prj, lamp)}
    corners = np.array(prj.buildings[0].polygon.exterior.coords)
    edge = next(i for i in range(4) if np.allclose(corners[[i, i + 1], 1], 0))
    prj.push_pull_wall(bid, 0, edge, 1.0)  # a plain block, as the mouse pulls it
    assert went(prj, was) == [(0, -1, 0), (0, 0, 0)]
    assert [tuple(np.round(st.center, 6)) for st in prj.stickers] == [(6, -1, 1.2), (12, 6, 1.2)]
    prj.undo()
    door, locked = put(prj, DOOR, (2, 0, 1.6)), put(prj, DOOR, (4, 0, 1.6))
    prj.group(locked).locked = True
    was.update({door: at(prj, door), locked: at(prj, locked)})
    for d in (1.0, 0.05, -1.0):
        prj.push_pull_face(bid, AT, S, d)
        assert went(prj, was) == [(0, -d, 0), (0, 0, 0), (0, -d, 0), (0, 0, 0)]
        assert [tuple(np.round(st.center, 6)) for st in prj.stickers] == [(6, -d, 1.2), (12, 6, 1.2)]
        assert all(len(st.decal.faces) for st in prj.stickers) and whole(prj).is_closed()
        prj.undo()
        assert went(prj, was) == [(0, 0, 0)] * 4


@pytest.mark.parametrize("roof", [None, "gable", "hip"])
def test_what_belongs_at_the_top_of_a_wall_goes_with_it(roof):
    """A parapet, a cornice, a sign: its middle is over the wall, or past the corner, and it goes with the house."""
    prj = house(roof, h=4.0)
    bid, keys = prj.buildings[0].id, ["cn_art_deco_parapet", "cn_pediment", "ac_unit"]
    if roof is None:
        keys = [d.key for d in ds.DESIGNS if d.place == "facade"]
    top = [ds.place_on_wall(prj, key, bid, (6, 0, 3.8), S)[0].id for key in keys]
    side = [ds.place_on_wall(prj, "ac_unit", bid, p, S)[0].id for p in ((12, 0, 2), (0, 0, 2))]
    other = ds.place_on_wall(prj, "cn_pediment", bid, (12, 4, 3.8), E)[0].id
    was = {g: at(prj, g) for g in (*top, *side, other)}
    for d in (1.0, -1.0):
        prj.push_pull_face(bid, AT, S, d)
        assert [key for key, way in zip([*keys, "right", "left"], went(prj, was)) if way != (0, -d, 0)] == []
        assert went(prj, was)[-1] == (0, 0, 0) and whole(prj).is_closed()
        prj.undo()


def test_what_is_mostly_on_the_higher_house_next_door_stays_there():
    prj = house(h=4.0)
    bid, next_door = prj.buildings[0].id, prj.add_building(box(12, 0, 20, 8), 7.0, base_z=0.0).id
    signs = [ds.place_on_wall(prj, "cn_pediment", home, p, S)[0].id  # (3 m wide)
             for home, p in ((next_door, (12.4, 0, 3.8)), (next_door, (12.6, 0, 5)), (bid, (2, 0, 3.8)))]
    was = {g: at(prj, g) for g in signs}
    prj.push_pull_face(bid, AT, S, 1.0)
    assert went(prj, was) == [(0, 0, 0), (0, 0, 0), (0, -1, 0)]


@pytest.mark.parametrize("glue", ["none", "vertical"])
def test_a_door_in_another_component_goes_with_that_or_not_at_all(glue):
    """An entrance made of a door and a step: it is one thing, as when the house is moved."""
    prj = house()
    bid = prj.buildings[0].id
    door, window = put(prj, DOOR, (3, 0, 1.6)), put(prj, WINDOW, (8, 0, 1.6))
    parts = [*prj.group_items(door)[1], block(prj, (3, -1.0, 0.0))]
    a = np.eye(4)
    a[:3, 3] = 3.0, 0.0, 1.6
    prj.make_component([], parts, "Entrance", glue=glue)
    entrance = next(g for g in prj.groups if g.definition == "Entrance")
    if glue != "none":
        entrance.glue_axis = prj.group(door).glue_axis
    was = {g: at(prj, g) for g in (entrance.id, door, window)}
    step, y = prj.model(parts[-1]), prj.model(parts[-1]).matrix[1, 3]
    prj.push_pull_face(bid, AT, S, 1.0)
    d = 0.0 if glue == "none" else -1.0
    assert went(prj, was) == [(0, d, 0), (0, d, 0), (0, -1, 0)] and prj.model(step.id).matrix[1, 3] - y == d
    assert whole(prj).is_closed() and hole(prj, window) and bool(hole(prj, door)) == (glue != "none")


def test_an_entrance_round_a_corner_goes_with_neither_wall():
    """Its doors are in two walls and it is one thing: it can't go with one of them without leaving the hole in the
    other. (The one in the wall that is pushed is left behind, as before.)"""
    prj = house()
    bid = prj.buildings[0].id
    doors = [put(prj, DOOR, (10.8, 0, 1.6)), put(prj, DOOR, (12, 1.2, 1.6), E)]
    prj.make_component([], [i for g in doors for i in prj.group_items(g)[1]], "Corner", glue="vertical")
    corner = next(g for g in prj.groups if g.definition == "Corner")
    corner.glue_axis = prj.group(doors[0]).glue_axis
    was = {g: at(prj, g) for g in (corner.id, *doors)}
    for point, n, other in ((AT, S, doors[1]), ((12.0, 5.0, 1.6), E, doors[0])):
        for d in (1.0, -1.0):
            prj.push_pull_face(bid, point, n, d)
            assert went(prj, was) == [(0, 0, 0)] * 3 and whole(prj).is_closed() and hole(prj, other)
            prj.undo()


def inside(s, p) -> bool:
    """Is point *p* in the solid? (The angles its triangles take up, seen from there.)"""
    v, f, _ = s.triangles()
    a, b, c = np.moveaxis(np.asarray(v)[np.asarray(f)] - p, 1, 0)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    under = la * lb * lc + (a * b).sum(axis=1) * lc + (b * c).sum(axis=1) * la + (c * a).sum(axis=1) * lb
    return abs(2 * np.arctan2((a * np.cross(b, c)).sum(axis=1), under).sum()) > 2 * np.pi


def is_open(prj, gid) -> bool:
    """Is there a hole behind all of a window, and nothing over it?"""
    key, vals = next((k, v) for g, k, v in wall_designs(prj) if g.id == gid)
    (x0, z0), (x1, z1) = (f(ds.opening_shape(key, vals), axis=0) for f in (np.min, np.max))
    m, s = prj.group(gid).matrix, whole(prj)
    out = np.cross(m[:3, 0], m[:3, 2])
    return not any(inside(s, m[:3, 3] + x * m[:3, 0] + z * m[:3, 2] + d * out)
                   for x in np.linspace(x0 + 0.013, x1 - 0.017, 6) for z in np.linspace(z0 + 0.013, z1 - 0.017, 6)
                   for d in (0.002, -0.1))


@pytest.mark.parametrize("over", [None, 0.8])
@pytest.mark.parametrize("roof, pitch", [("mansard", None), ("gambrel", None), ("gable", 45.0), ("gable", None),
                                         ("hip", None)])
def test_a_window_does_not_stop_halfway_in_the_eaves_of_an_exploded_house(roof, pitch, over):
    """Its hole would be cut where the wall is free only, and never be whole again. Under them or past them."""
    prj, bare = house(h=4.0), house(h=4.0)
    bid = prj.buildings[0].id
    for p in (prj, bare):
        p.set_roof(p.buildings[0].id, RoofSpec(roof, pitch=pitch, overhang=over))
    windows, refused = [put(prj, WINDOW, (6, 0, 3.25)), put(prj, WINDOW, (9, 0, 1.2))], []
    for p in (prj, bare):
        p.explode_buildings([p.buildings[0].id])
    eaves, volume = -whole(prj).bounds[0][1], whole(prj).volume()
    was = {g: at(prj, g) for g in windows}
    assert all(is_open(prj, g) for g in windows)
    sides = prj.hung_at(prj.buildings[0], (4.0, 0.0, 0.5), S)
    for d in np.linspace(0.02, eaves + 0.1, 12):
        can, words = wall_things.stop(sides, d)
        if abs(can - d) > 1e-6:
            assert can < d < eaves + 0.011 and "overhang" in words
            with pytest.raises(FaceError, match="overhang"):
                prj.push_pull_face(bid, (4.0, 0.0, 0.5), S, d)
            assert whole(prj).volume() == volume and went(prj, was) == [(0, 0, 0)] * 2
            refused.append(d)
        else:
            prj.push_pull_face(bid, (4.0, 0.0, 0.5), S, d)
            assert all(is_open(prj, g) for g in windows)
            prj.undo()
    assert refused and max(refused) < eaves
    holes = whole(bare).volume() - volume
    for d, y in ((eaves + 0.6, 0.0), (-eaves - 0.6, -eaves - 0.6)):
        for p in (prj, bare):
            p.push_pull_face(p.buildings[0].id, (4.0, y, 0.5), S, d)
        assert all(is_open(prj, g) for g in windows) and whole(prj).is_closed()
        assert whole(bare).volume() - whole(prj).volume() == pytest.approx(holes, abs=1e-6)
    assert went(prj, was) == [(0, 0, 0)] * 2


def of_section(points):
    """A building with this section (y, z), 12 m long."""
    prj, n = house(h=4.0), len(points)
    v = [(x, y, z) for x in (0.0, 12.0) for y, z in points]
    f = [[list(range(n))], [list(range(2 * n - 1, n - 1, -1))]]
    f += [[[i, i + n, (i + 1) % n + n, (i + 1) % n]] for i in range(n)]
    s = Solid(v, f)
    prj._face_edit(prj.buildings[0].id, lambda _s: s if s.volume() > 0 else Solid(v, [[r[::-1] for r in g] for g in f]))
    assert whole(prj).is_closed() and whole(prj).volume() > 0
    return prj


@pytest.mark.parametrize("lean, d", [(0, 2.995), (10, 2.8), (20, 2.8), (30, 2.2), (40, 2.2)])
def test_a_wall_in_front_that_leans_over_stops_a_window(lean, d):
    top = -3.0 + np.tan(np.radians(lean)) * 2.5
    prj = of_section([(-6, 0), (8, 0), (8, 4), (0, 4), (0, 0.5), (-3, 0.5), (top, 3.0), (-6, 3.0)])
    window = put(prj, WINDOW, (6, 0, 1.7))
    with pytest.raises(FaceError, match="Offset limited to"):
        prj.push_pull_face(prj.buildings[0].id, (1.0, 0.0, 0.8), S, d)
    assert is_open(prj, window) and at(prj, window)[1] == pytest.approx(0.0, abs=0.03)
    push(prj, 0.5, (1.0, 0.0, 0.8))
    assert is_open(prj, window)


@pytest.mark.parametrize("angle", [30.0, 45.0, 60.0])
def test_a_push_at_an_angle_stops_under_a_slab_over_the_window(angle):
    prj = of_section([(0, 0), (8, 0), (8, 5), (0, 5), (0, 3.3), (-1.5, 3.3), (-1.5, 3.0), (0, 3.0)])
    window, b = put(prj, WINDOW, (6, 0, 2.2)), prj.buildings[0]
    way = push_direction_for_angle(S, angle)
    sides = wall_things.hung(prj, b).on([("walls", b.solid.face_at((1.0, 0.0, 0.8), S))])
    can, words = wall_things.stop(sides, 1.0, way)
    assert 0 < can < 0.3 and words
    with pytest.raises(FaceError, match="Offset limited to"):
        prj.hung_push(b, sides, 1.0, direction=way)
    for d in (0.7, 1.5, 2.0):  # straight out it goes under it, and past it
        prj.push_pull_face(b.id, (1.0, 0.0, 0.8), S, d)
        assert is_open(prj, window)
        prj.undo()


@pytest.mark.parametrize("d", [-0.5, 1.0])
def test_an_entrance_stays_when_one_of_its_windows_has_a_surround_drawn_round_it(d):
    """The hole in the surround goes only when that is pushed too, so what is one thing with the window stays."""
    prj = house()
    bid, door, window = prj.buildings[0].id, put(prj, DOOR, (3, 0, 1.6)), put(prj, WINDOW, (7, 0, 1.6))
    x0, z0, x1, z1 = 7 - 0.75, 1.6 - 0.85, 7 + 0.75, 1.6 + 0.85
    prj.draw_on_face(bid, (x0 + 0.05, 0, z0 + 0.05), S, [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)])
    prj.make_component([], [i for g in (door, window) for i in prj.group_items(g)[1]], "Two", glue="vertical")
    two = next(g for g in prj.groups if g.definition == "Two")
    two.glue_axis = prj.group(door).glue_axis
    was = {g: at(prj, g) for g in (two.id, door, window)}
    prj.push_pull_face(bid, (11.0, 0.0, 2.9), S, d)
    assert went(prj, was) == [(0, 0, 0)] * 3 and is_open(prj, window) and whole(prj).is_closed()


@pytest.mark.parametrize("roof", ["gable", "hip"])
@pytest.mark.parametrize("d", [0.6, 1.0, 2.0, -0.5])
def test_the_eaves_of_an_exploded_house_do_not_stop_a_window(roof, d):
    """Its walls and its roof are one shape: the underside of the eaves is no wall in front of the window."""
    prj, bare = house(roof, h=4.0), house(roof, h=4.0)
    window = put(prj, WINDOW, (6, 0, 3.25))  # (10 cm of wall over it)
    for p in (prj, bare):
        p.explode_buildings([p.buildings[0].id])
    was, before = {window: at(prj, window)}, [whole(p).volume() for p in (prj, bare)]
    push(prj, d, (4.0, 0.0, 0.5))
    bare.push_pull_face(bare.buildings[0].id, (4.0, 0.0, 0.5), S, d)
    assert went(prj, was) == [(0, -d, 0)]
    now = [whole(p).volume() for p in (prj, bare)]
    assert now[0] - before[0] == pytest.approx(now[1] - before[1], abs=1e-6)
    assert [(part, deep) for part, _size, deep in hole(prj, window)] == [("walls", 0.2)]


def block(prj, point, size=0.6) -> int:
    v, f, _ = Solid.from_prism(box(-size / 2, -size / 2, size / 2, size / 2), 0, 0.2).triangles()
    m = prj._add_geo_model("Step", [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name="Step")], "x")
    m.matrix[:3, 3] = point
    return m.id


@pytest.mark.parametrize("on_it", ["nothing", "a window"])
def test_walls_pushed_into_each_other_say_so(win, on_it):
    win.project = prj = house(shape=box(0, 0, 10, 6))
    bid = prj.buildings[0].id
    prj._face_edit(bid, lambda s: s)
    if on_it != "nothing":
        put(prj, WINDOW, (2.5, 0, 1.6)), put(prj, DOOR, (0, 3, 1.6), W)
    win._after_model_change(select=[])
    s, n = prj.building(bid).solid, len(prj._undo)
    win._fs_faces = {(("b", bid, "walls"), f) for f in range(len(s.faces))
                     if abs(s.normal(f)[2]) < 0.01 and np.ptp(s.loop_points(f)[:, 2]) > 3}
    assert len(win._fs_faces) == 4
    with pytest.raises(ValueError, match="run into each other"):
        win._fs_push_by(-1.5 if on_it != "nothing" else -3.5)
    win._fs_faces = set()
    assert len(prj._undo) == n and np.allclose(whole(prj).bounds, ((0, 0, 0), (10, 6, 3.2)))


@pytest.mark.parametrize("pitch", [8.0, 15.0, 30.0])
def test_what_is_on_a_slope_goes_with_it_a_flat_one_too(pitch):
    prj = house()
    bid = prj.buildings[0].id
    prj.set_roof(bid, RoofSpec("gable", pitch=pitch))
    prj.set_roof_locked(bid, True)
    s = prj.buildings[0].roof.solid
    f = next(f for f in range(len(s.faces)) if s.normal(f)[1] < -0.1 and s.normal(f)[2] > 0.5)
    n, middle = s.normal(f), s.loop_points(f).mean(axis=0)
    light = lamp(prj, tuple(middle), tuple(n))
    was = {light: at(prj, light)}
    prj.push_pull_face(bid, tuple(middle + (3.0, 0, 0)), tuple(n), 0.4)
    assert np.allclose(at(prj, light) - was[light], 0.4 * n, atol=1e-6)


# ---------------------------------------------------------------------------------------------- with the mouse
UP = (6.0, 0.0, 3.4)  # on the south wall, above its doors


@pytest.fixture(scope="module")
def shared(qapp, tmp_path_factory):
    home = pytest.MonkeyPatch()
    home.setenv("POSTTERRA_HOME", str(tmp_path_factory.mktemp("home")))
    w = gui.MainWindow()
    w.resize(1280, 800)
    w.show()
    w.plotter.ren_win.SetOffScreenRendering(1)
    w.plotter.ren_win.SetSize(1000, 700)
    c = w.plotter.renderer.GetActiveCamera()
    c.SetPosition(19, -20, 9)
    c.SetFocalPoint(6, 2, 2)
    c.SetViewUp(0, 0, 1)
    yield w
    w._may_close = lambda: True
    w.close()
    home.undo()


@pytest.fixture
def win(shared):
    shared.synchronous = True
    yield shared
    shared.escape_pressed()
    shared.set_mode("select")


def build(w, roof=None):
    """A house with a door and a window in its south wall and a window in the east one."""
    w.project = house(roof, h=4.0)
    gids = [put(w.project, DOOR, (3, 0, 1.6)), put(w.project, WINDOW, (9, 0, 1.6)),
            put(w.project, WINDOW, (12, 4, 1.6), E)]
    w._after_model_change(select=[])
    w.plotter.renderer.ResetCameraClippingRange()
    w.plotter.render()
    return {g: at(w.project, g) for g in gids}


def send(w, name, p, ctrl=0, again=0):
    x, y = (int(round(float(v))) for v in gui._world_to_display(w.plotter, p)[:2])
    iren = w.plotter.iren.interactor
    iren.SetEventInformation(x, y, ctrl, 0, "0", again, None)
    getattr(w, name)(iren, {"_on_left_press": "LeftButtonPressEvent", "_on_mouse_move": "MouseMoveEvent",
                            "_on_left_release": "LeftButtonReleaseEvent"}[name])
    if name == "_on_mouse_move" and w._drag is not None:
        w._drag_pacer.flush()


def hold(w, *ys, start=UP, **kw):
    """Push/Pull pressed on the south wall and dragged to each of *ys*; still held."""
    w.set_mode("pushpull")
    send(w, "_on_mouse_move", start)
    send(w, "_on_left_press", start, **kw)
    for y in ys:
        send(w, "_on_mouse_move", (start[0], y, start[2]), **kw)


def drawn(w, gid) -> float:
    """The y where the back of door *gid* is drawn."""
    mids = w.project.group_items(gid)[1]
    return max(a.GetBounds()[3] for o, a in zip(w.model_objs, w.model_actors) if getattr(o, "model_id", None) in mids)


def result(w, was) -> tuple:
    """(how far each door went, are they all in their holes?)"""
    return went(w.project, was), all(hole(w.project, g) for g in was) and whole(w.project).is_closed()


@pytest.mark.parametrize("roof, synchronous", [(None, True), ("gable", True), ("gable", False)])
def test_the_doors_are_seen_moving_with_the_wall(win, qapp, roof, synchronous):
    was = build(win, roof)
    win.synchronous = synchronous
    first = {g: drawn(win, g) for g in was}
    hold(win)
    for y in (-.5, -.9, -1.0, -1.1, -1.2, -1.3, -1.6, 1.0):
        send(win, "_on_mouse_move", (6, y, 3.4))
        t = win._drag["t"]
        gap = [drawn(win, g) - first[g] for g in was]
        assert np.allclose(gap, [-t, -t, 0], atol=1e-5) and went(win.project, was) == [(0, 0, 0)] * 3
        assert win._live["solid"].face_at((6, -t, 3.4), S) is not None
    win.escape_pressed()
    assert [drawn(win, g) for g in was] == pytest.approx(list(first.values())) and result(win, was)[1]
    hold(win, -.5, -1.0)
    send(win, "_on_left_release", (6, -1.0, 3.4))
    d = -went(win.project, was)[0][1]
    assert d == pytest.approx(1.0, abs=.06) and result(win, was) == ([(0, -d, 0), (0, -d, 0), (0, 0, 0)], True)
    assert np.allclose([drawn(win, g) - first[g] for g in was], [-d, -d, 0], atol=1e-5)


@pytest.mark.parametrize("roof", [None, "gable"])
def test_typed_after_the_drag_and_undone(win, roof):
    was, steps = build(win, roof), len(win.project._undo)
    hold(win, -.5, -1.4)
    send(win, "_on_left_release", (6, -1.4, 3.4))
    for text, d in (("1", 1), ("2.5", 2.5), ("0", 0), ("-1", -1), ("-9", -7.79), ("1", 1)):  # (minus: turned round)
        win._cmd_submit(text)
        assert went(win.project, was) == [(0, -d, 0), (0, -d, 0), (0, 0, 0)]
        assert len(win.project._undo) == steps + 1 and whole(win.project).is_closed()
        assert all(hole(win.project, g) for g in list(was)[:2])
        if text == "-9":
            assert "Offset limited to -7.79 m" in win.statusBar().currentMessage()
    win.undo()
    assert result(win, was) == ([(0, 0, 0)] * 3, True)
    win.redo()
    assert result(win, was) == ([(0, -1, 0), (0, -1, 0), (0, 0, 0)], True)


def test_the_mouse_stops_where_the_door_needs_the_wall(win):
    was = build(win, "gable")
    hold(win, 4.0, 7.95)
    assert win._drag["t"] == pytest.approx(-7.79) and "Offset limited" in win.statusBar().currentMessage()
    send(win, "_on_left_release", (6, 7.95, 3.4))
    assert result(win, was)[0][0] == (0, 7.79, 0) and hole(win.project, list(was)[0])


def test_the_mouse_jumps_over_the_eaves_of_an_exploded_house(win):
    w, prj = win, house("gable", h=4.0)
    window = put(prj, WINDOW, (9, 0, 3.25))
    prj.explode_buildings([prj.buildings[0].id])
    w.project = prj
    w._after_model_change(select=[])
    w.plotter.renderer.ResetCameraClippingRange()
    w.plotter.render()
    was, seen = {window: at(prj, window)}, []
    hold(w, -.6)
    for y in np.linspace(-.05, -1.2, 24):
        send(w, "_on_mouse_move", (6, y, 3.4))
        seen.append(round(w._drag["t"], 3))
    assert all(t <= 0.16 or t >= 0.399 for t in seen), seen  # (from under the eaves it snaps to the front of them)
    assert min(seen) < 0.1 and max(seen) > 1.0, seen
    send(w, "_on_left_release", (6, -1.2, 3.4))
    assert went(prj, was)[0][1] == pytest.approx(-seen[-1], abs=1e-3) and is_open(prj, window)
    w._cmd_submit("0.3")
    assert went(prj, was)[0][1] == pytest.approx(-.165, abs=1e-3) and is_open(prj, window)
    assert "it can go on from 0.40 m" in w.statusBar().currentMessage()


def test_at_an_angle_and_with_ctrl(win):
    was = build(win)
    hold(win, -.5, -1.0, ctrl=1)
    assert win._drag["pushcopy"] and drawn(win, list(was)[0]) < -.6
    send(win, "_on_left_release", (6, -1.0, 3.4), ctrl=1)
    win._cmd_submit("1")
    assert result(win, was) == ([(0, -1, 0), (0, -1, 0), (0, 0, 0)], True)
    win._cmd_submit("2 @60")
    way = tuple((np.round(2 * push_direction_for_angle(S, 60), 5) + 0.0).tolist())
    assert result(win, was) == ([way, way, (0, 0, 0)], True)


def test_a_double_click_does_the_same_to_the_next_wall(win):
    was = build(win)
    hold(win, -.5, -1.0)
    send(win, "_on_left_release", (6, -1.0, 3.4))
    win._cmd_submit("1")
    for k in (0, 1):
        send(win, "_on_mouse_move", (12, 1.5, 3.4))
        send(win, "_on_left_press", (12, 1.5, 3.4), again=k)
        send(win, "_on_left_release", (12, 1.5, 3.4))
    assert result(win, was) == ([(0, -1, 0), (0, -1, 0), (1, 0, 0)], True)


@pytest.mark.parametrize("roof", [None, "gable"])
def test_two_chosen_walls_with_the_back_of_a_hole(win, roof):
    """All that look the same way are chosen: the back of the door's hole goes once, with its wall."""
    was, bid = build(win, roof), win.project.buildings[0].id
    s, part = win.project.buildings[0].solid, ("b", bid, "walls")
    faces = [s.face_at(p, n) for p, n in ((UP, S), ((3, .2, 1.6), S), ((12, 1.5, 3.4), E))]
    for d in (1.0, -1.0):
        win._fs_set({(part, f) for f in faces})
        win._fs_push_by(d)
        assert result(win, was) == ([(0, -d, 0), (0, -d, 0), (d, 0, 0)], True)
        win.undo()
        assert result(win, was) == ([(0, 0, 0)] * 3, True)


@pytest.mark.parametrize("roof", [None, "gable"])
def test_two_chosen_walls_with_doors_opposite_each_other_do_not_meet(win, roof):
    build(win, roof)
    put(win.project, DOOR, (3, 8, 1.6), (0.0, 1.0, 0.0))
    win._after_model_change(select=[])
    s, part, s0 = win.project.buildings[0].solid, ("b", win.project.buildings[0].id, "walls"), whole(win.project)
    faces = {(part, s.face_at(p, n)) for p, n in ((UP, S), ((6, 8, 3.4), (0.0, 1.0, 0.0)))}
    for d in (-3.85, -3.95):  # (3.8 m each, and the two recesses are one)
        win._fs_set(faces)
        with pytest.raises(ValueError, match="needs the wall behind it"):
            win._fs_push_by(d)
        assert same(whole(win.project), s0)
    win._fs_set(faces)
    win._fs_push_by(-3.75)
    assert whole(win.project).is_closed()
    assert np.allclose(win.project.buildings[0].polygon.bounds, (0, 3.75, 12, 4.25))


@pytest.mark.parametrize("block", [False, True])
def test_a_balcony_stops_at_the_house_next_door(win, block):
    was = build(win)
    if block:  # (a house without doors: the drag moves the line of its plan)
        was, win.project = {}, house(h=4.0)
    prj = win.project
    balcony = ds.place_on_wall(prj, "balcony_glass", prj.buildings[0].id, (6, 0, 2.8), S)[0].id  # 1.2 m deep
    prj.add_building(box(0, -4, 12, -3), 3.0, base_z=0.0)
    was[balcony] = at(prj, balcony)
    win._after_model_change(select=[])
    hold(win, -.5, -2.6, -2.9, start=(11, 0, 3.7))  # (twice past the stop: over the wall itself)
    assert win._drag["kind"] == ("wall" if block else "face")
    assert win._drag["t"] == pytest.approx(1.8, abs=.01) and "Stopped at" in win.statusBar().currentMessage()
    send(win, "_on_left_release", (11, -2.9, 3.7))
    assert went(prj, was)[-1] == pytest.approx((0, -1.8, 0), abs=.01)
    for text, d in (("1", 1), ("2.5", 1), ("1.5", 1.5), ("-2", -2)):  # (2.5: refused)
        win._cmd_submit(text)
        assert went(prj, was)[-1] == (0, -d, 0)
        assert ("cannot overlap" in win.statusBar().currentMessage()) == (text == "2.5")
    win._cmd_submit("2")
    win._cmd_submit("0")
    win._pushpull_last = 2.5
    for k in (0, 1):  # the double click
        send(win, "_on_mouse_move", (11, 0, 3.7))
        send(win, "_on_left_press", (11, 0, 3.7), again=k)
        send(win, "_on_left_release", (11, 0, 3.7))
    assert went(prj, was)[-1] == pytest.approx((0, -1.8, 0), abs=.01)


def test_the_wall_does_not_catch_on_its_own_doors(win):
    """The magnet pulled it level with the sill of its own window, which goes along."""
    was = build(win)
    hold(win, -.5)
    d = win._drag
    names = {f.key[:2] for f in win._level_session(d, d["dir"])["faces"]}
    own = {("m", m) for g in list(was)[:2] for m in win.project.group_items(g)[1]}
    assert names and not names & own
    win.escape_pressed()
