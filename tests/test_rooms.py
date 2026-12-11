"""rooms: Room data, room_plan (new / combine / subtract, snap to touch, shared walls), labels and wall bands.

Ported and adapted from SketchCraft core/tests/room_mode.rs and core/tests/room_boolean.rs (MIT). SketchCraft's walls
are 0.2 m thick, so these tests draw with 0.2 to keep its numbers."""
import math

import pytest
import shapely

from postterra_sketchmapper import rectpoly as rp
from postterra_sketchmapper.rooms import (
    RoomError,
    from_dict,
    label_point,
    labels,
    next_name,
    room_plan,
    to_dict,
    wall_bands,
)

T = 0.2


def plan(rooms, a, b, mode="new", t=T, **kw):
    return room_plan(rooms, a, b, mode, t, **kw)


def add(rooms, a, b, mode="new", t=T, **kw):
    return list(plan(rooms, a, b, mode, t, **kw).rooms)


def refused(rooms, a, b, mode="new", t=T, **kw) -> str:
    with pytest.raises(RoomError) as e:
        room_plan(rooms, a, b, mode, t, **kw)
    return str(e.value)


def by_name(rooms, name):
    return next(r for r in rooms if r.name == name)


def seg_len(s):
    return math.dist(s[0], s[1])


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


# --- room_mode.rs ----------------------------------------------------------------------------------------------------


def test_one_room_is_a_ring_of_walls_and_a_floor():
    p = plan([], (0, 0), (4, 3))
    r = p.room
    assert p.mode == "new" and r.name == "Room 1" and r.id == 1 and p.rooms == (r,)
    # the inside is the centre-line rectangle less half a wall each side: 3.8 x 2.8
    x0, y0, x1, y1 = rp.bbox(r.world_inside())
    assert close(x1 - x0, 3.8) and close(y1 - y0, 2.8)
    assert close(r.area(), 3.8 * 2.8)
    assert r.thickness == T and r.height == 3.0 and r.floor == 0.15
    # its walls: 4.2 x 3.2 outside, less the inside
    assert close(wall_bands([r]).area, 4.2 * 3.2 - 3.8 * 2.8)
    assert labels(r) == ("Room 1", "10.64 m²", "3.80 × 2.80")


def test_the_default_wall_is_15_cm():
    r = room_plan([], (0, 0), (4, 3)).room
    assert r.thickness == 0.15
    assert close(r.area(), 3.85 * 2.85)


def test_a_second_room_against_it_shares_the_wall():
    rooms = add([], (0, 0), (4, 4))
    p = plan(rooms, (4, 0), (8, 4))
    assert p.room.name == "Room 2" and p.room.id == 2
    assert p.shared == ((1, "west"),)
    assert close(p.room.area(), 3.8 * 3.8)
    # the walls are built once: one outline round both, one hole per room, the shared wall counted once
    bands = wall_bands(p.rooms)
    assert bands.geom_type == "Polygon" and len(bands.interiors) == 2
    assert close(bands.area, 8.2 * 4.2 - 2 * 3.8 * 3.8, 1e-6)


def test_a_room_overlapping_another_is_refused():
    rooms = add([], (0, 0), (4, 4))
    snapshot = list(rooms)
    assert "overlaps Room 1" in refused(rooms, (3, 1), (7, 3))
    # a room swallowing it, and one too small to be a room, are refused too
    refused(rooms, (-2, -2), (6, 6))
    assert "too small" in refused(rooms, (10, 0), (10.3, 2))
    assert rooms == snapshot


def test_a_side_near_a_wall_snaps_onto_it():
    rooms = add([], (0, 0), (4, 4))
    p = plan(rooms, (4.1, 0), (8, 4))
    assert p.snapped
    assert close(rp.bbox(p.room.world_outline())[0], 4.0, 1e-12)
    p = plan(rooms, (3.9, 0), (8, 4))
    assert p.snapped and len(p.shared) == 1
    assert len(p.rooms) == 2


def test_a_smaller_room_against_a_long_wall_and_a_bigger_one_both_share():
    rooms = add([], (0, 0), (4, 4))
    small = plan(rooms, (4, 1), (7, 3))
    assert len(small.shared) == 1
    big = plan(small.rooms, (-4, -1), (0, 6))
    assert len(big.shared) == 1
    assert close(big.room.area(), 3.8 * 6.8)
    assert len(big.rooms) == 3


def test_rooms_in_feet():
    ft = 0.3048
    r = room_plan([], (0, 0), (12 * ft, 10 * ft), "new", 0.5 * ft).room
    assert abs(r.area() / (ft * ft) - 11.5 * 9.5) < 1e-6


def test_rooms_rename_and_names_stack_up():
    from dataclasses import replace

    rooms = add([], (0, 0), (4, 4))
    rooms = [replace(rooms[0], name="Kitchen")]
    p = plan(rooms, (5, 0), (9, 4))
    assert p.room.name == "Room 1" and p.room.id == 2
    assert plan(p.rooms, (10, 0), (14, 4)).room.name == "Room 2"
    assert next_name([]) == "Room 1"


def test_rooms_stay_off_each_other_across_a_gap_and_diagonally():
    rooms = add([], (0, 0), (4, 4))
    far = plan(rooms, (5, -6), (9, -2))
    assert far.shared == ()
    # touching only at a corner: allowed, nothing shared
    diag = plan(far.rooms, (4, 4), (8, 8))
    assert diag.shared == () and len(diag.rooms) == 3


# --- room_boolean.rs -------------------------------------------------------------------------------------------------


def test_combining_two_overlapping_rooms_makes_one_l_room():
    rooms = add([], (0, 0), (4, 4))
    p = plan(rooms, (2, 2), (6, 6), "combine")
    assert p.mode == "combine" and p.target == 1
    assert p.room.name == "Room 1", "the existing room keeps its name"
    assert len(p.rooms) == 1 and p.rooms[0] is p.room
    assert len(p.room.outline) == 8
    assert close(p.room.area(), 28.0 - 0.1 * 24.0 + 0.01 * 4.0)
    # the walls inside the overlap are gone: the old east wall from y 2..4 and north wall from x 2..4
    gone = sorted(p.removed_walls)
    assert len(gone) == 2 and close(sum(seg_len(s) for s in gone), 4.0)
    assert all(min(s[0][0], s[1][0]) >= 2 - 1e-9 and min(s[0][1], s[1][1]) >= 2 - 1e-9 for s in gone)
    # one ring of walls round the L, nothing standing in the overlap
    bands = wall_bands(p.rooms)
    assert bands.geom_type == "Polygon" and len(bands.interiors) == 1
    assert not bands.contains(shapely.Point(4.0, 3.0))
    # the label sits inside the L, not in the notch
    cx, cy = label_point(p.room)
    assert not (cx > 4.1 and cy < 1.9) and not (cx < 1.9 and cy > 4.1)
    assert labels(p.room)[2] == "", "no L x W for an L"


def test_subtracting_cuts_a_notch():
    rooms = add([], (0, 0), (4, 4))
    p = plan(rooms, (3, 1), (6, 3), "subtract")
    assert p.mode == "subtract" and len(p.rooms) == 1
    assert len(p.room.outline) == 8
    assert close(p.room.area(), 14.0 - 0.1 * 18.0 + 0.01 * 4.0)
    # the notch has a wall along x = 3, and the wall across its mouth (x = 4, y 1..3) is gone
    assert wall_bands(p.rooms).contains(shapely.Point(3.0, 2.0))
    assert not wall_bands(p.rooms).contains(shapely.Point(4.0, 2.0))
    assert len(p.removed_walls) == 1
    (a, b), = p.removed_walls
    assert sorted([a, b]) == [(4.0, 1.0), (4.0, 3.0)]


def test_a_subtract_that_trims_a_corner_leaves_an_l():
    rooms = add([], (0, 0), (6, 6))
    p = plan(rooms, (3, 3), (9, 9), "subtract")
    assert len(p.room.outline) == 6
    assert close(rp.signed_area(p.room.outline), 27.0)


def test_walls_that_survive_are_not_listed_as_removed():
    # SketchCraft: a door in the south wall stays, a door in the east wall's middle goes with its wall
    rooms = add([], (0, 0), (4, 4))
    p = plan(rooms, (3, 1), (6, 3), "subtract")
    assert all(abs(s[0][1]) > 1e-9 or abs(s[1][1]) > 1e-9 for s in p.removed_walls), "nothing on the south wall"
    assert any(close(s[0][0], 4.0) and close(s[1][0], 4.0) for s in p.removed_walls)


def test_another_rooms_walls_stay_and_a_shared_wall_is_not_built_twice():
    rooms = add(add([], (0, 0), (4, 4)), (4, 0), (8, 4))
    room2 = by_name(rooms, "Room 2")
    # Room 1 grows a bay to the north: Room 2 is untouched
    p = plan(rooms, (1, 3), (3, 6), "combine")
    assert p.target == 1
    assert by_name(p.rooms, "Room 2") is room2
    assert close(by_name(p.rooms, "Room 2").area(), room2.area())
    assert wall_bands(p.rooms).contains(shapely.Point(4.0, 2.0)), "the shared wall is still there"
    # Room 2 grows a bay too: its west side runs along Room 1's wall, which is shared, not doubled
    room1 = by_name(p.rooms, "Room 1")
    q = plan(p.rooms, (6, 3), (7, 6), "combine")
    assert q.target == 2
    assert by_name(q.rooms, "Room 1") is room1
    assert (1, "west") in q.shared
    bands = wall_bands(q.rooms)
    # outer wall area: two outlines and the shared wall once (compare with the bands drawn one by one)
    one_by_one = sum(wall_bands([r]).area for r in q.rooms)
    assert bands.area < one_by_one - 0.2 * 3.0


def test_a_cut_beside_a_neighbour_keeps_the_neighbours_wall():
    # SketchCraft refuses this cut ("would take away the wall Room 2 shares with Room 1"): there Room 2 has no wall of
    # its own on that side. Here every room has all its walls (the bands are unioned), so the cut is fine, and the
    # wall at x = 4 still stands (Room 2's), so it is not listed as removed.
    rooms = add(add([], (0, 0), (4, 4)), (4, 0), (8, 4))
    p = plan(rooms, (3, 1), (4, 3), "subtract")
    assert p.removed_walls == ()
    assert wall_bands(p.rooms).contains(shapely.Point(4.0, 2.0))


def test_refusals_say_why():
    rooms = add([], (0, 0), (6, 6))
    assert "hole" in refused(rooms, (2, 2), (4, 4), "subtract")
    assert "two" in refused(rooms, (2, -2), (3, 8), "subtract")
    assert "nothing" in refused(rooms, (-1, -1), (7, 7), "subtract")
    assert "over a room" in refused(rooms, (10, 10), (12, 12), "subtract")
    assert "overlaps Room 1" in refused(rooms, (3, 1), (9, 3))
    # a box over two rooms
    rooms = add(rooms, (6, 0), (12, 6))
    assert "one room at a time" in refused(rooms, (4, 2), (8, 4), "combine")


def test_combine_over_bare_ground_is_a_new_room_and_the_plan_is_a_preview():
    p = plan([], (0, 0), (4, 4), "combine")
    assert p.mode == "new" and p.room.name == "Room 1" and p.target is None
    rooms = list(p.rooms)
    c = plan(rooms, (2, 2), (6, 6), "combine")
    assert c.mode == "combine" and c.target == 1 and len(c.room.outline) == 8
    assert close(rp.area(c.room.inside()), c.room.area())
    lx, ly = label_point(c.room)
    assert lx > 0.1 and ly > 0.1 and not (lx > 4.1 and ly < 1.9)
    s = plan(rooms, (2, 2), (6, 6), "subtract")
    assert len(s.room.outline) == 6
    assert "hole" in refused(rooms, (1.5, 1.5), (2.5, 2.5), "subtract")
    refused(rooms, (2, 2), (6, 6))
    assert len(rooms) == 1 and len(rooms[0].outline) == 4, "plans change nothing"


def test_a_combined_room_can_be_combined_again_and_cut():
    rooms = add([], (0, 0), (4, 4))
    rooms = add(rooms, (2, 3), (4, 7), "combine")
    p = plan(rooms, (-2, 1), (1, 3), "combine")
    assert len(p.rooms) == 1
    assert len(p.room.outline) == 10
    assert close(rp.signed_area(p.room.outline), 26.0)
    c = plan(p.rooms, (3, 5), (6, 8), "subtract")
    assert c.mode == "subtract"


# --- what our model adds -------------------------------------------------------------------------------------------


def test_a_box_that_changes_nothing_is_refused():
    rooms = add([], (0, 0), (4, 4))
    assert "doesn't change Room 1" in refused(rooms, (1, 1), (3, 3), "combine")


def test_a_new_room_takes_the_thickness_of_the_wall_it_shares():
    rooms = add([], (0, 0), (4, 4), t=0.3)
    p = plan(rooms, (4, 0), (8, 4), t=0.15)
    assert p.room.thickness == 0.3 and p.shared == ((1, "west"),)
    # touching walls of two thicknesses is refused
    rooms = add(add([], (0, 0), (4, 4), t=0.3), (8, 0), (12, 4), t=0.2)
    assert "different wall thicknesses" in refused(rooms, (4, 0), (8, 4))


def test_turned_rooms():
    # a room at 30 degrees: drawn, snapped and shared in its own axes
    def w(p):
        c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
        return (c * p[0] - s * p[1] + 10, s * p[0] + c * p[1] + 5)

    p = plan([], w((0, 0)), w((4, 3)), angle=30)
    assert p.room.angle == 30 and close(p.room.area(), 3.8 * 2.8)
    assert close(world_area(p.room.world_inside()), 3.8 * 2.8)
    q = plan(p.rooms, w((4.05, 0)), w((7, 3)), angle=30)
    assert q.snapped and q.shared == ((1, "west"),)
    bands = wall_bands(q.rooms)
    assert bands.geom_type == "Polygon" and len(bands.interiors) == 2
    c = plan(q.rooms, w((1, 2)), w((3, 5)), "combine", angle=30)
    assert c.target == 1 and len(c.room.outline) == 8
    # a square box over a turned room: no combine, no overlap
    assert "turned" in refused(q.rooms, (10, 6.3), (12, 8.3), "combine")
    assert "overlaps Room 1" in refused(q.rooms, (10, 6.3), (12, 8.3))


def world_area(pts):
    return abs(rp.signed_area(pts))


def test_rooms_on_other_levels_are_ignored():
    rooms = add([], (0, 0), (4, 4))
    up = plan(rooms, (0, 0), (4, 4), base_z=3.15)
    assert up.mode == "new" and up.room.base_z == 3.15 and up.shared == ()
    assert close(wall_bands(up.rooms, base_z=3.15).area, wall_bands([up.room]).area)


def test_bad_input_is_refused():
    assert "size" in refused([], (0, 0), (float("nan"), 1))
    assert "size" in refused([], (0, 0), (4, 4), t=0)
    assert "too big" in refused([], (0, 0), (2000, 4))
    with pytest.raises(RoomError):
        room_plan([], (0, 0), (4, 4), "inner")
    assert "too small to combine" in refused([], (0, 0), (0.01, 4), "combine")


def test_dict_round_trip_and_empty_bands():
    rooms = add(add([], (0, 0), (4, 4)), (4, 0), (8, 4))
    for r in rooms:
        d = to_dict(r)
        assert from_dict(d) == r
        import json

        assert from_dict(json.loads(json.dumps(d))) == r
    assert wall_bands([]).is_empty
    r = from_dict({"id": 7, "outline": [[0, 0], [0, 3], [4, 3], [4, 0]]})
    assert r.name == "Room 7" and rp.signed_area(r.outline) > 0 and r.thickness == 0.15 and r.layer == "0"



# --- round 1: square axes at other angles, turned removed walls, numpy numbers ---------------------------------------


def test_a_room_drawn_at_90_degrees_shares_with_a_room_at_0():
    rooms = add([], (0, 0), (4, 4))
    p = plan(rooms, (4, 0), (8, 4), t=0.3, angle=90)
    assert p.room.angle == 90 and p.shared == ((1, "north"),)
    assert p.room.thickness == T, "it takes the shared wall's thickness"
    bands = wall_bands(p.rooms)
    assert bands.geom_type == "Polygon" and len(bands.interiors) == 2
    assert close(bands.area, 8.2 * 4.2 - 2 * 3.8 * 3.8, 1e-6)
    assert plan(rooms, (4.1, 0), (8, 4), angle=-90).snapped


def test_combine_and_subtract_across_a_quarter_turn():
    rooms = add([], (0, 0), (4, 4))
    for angle in (90, 180, -90, 270):
        c = plan(rooms, (2, 2), (6, 6), "combine", angle=angle)
        assert c.target == 1 and c.room.angle == 0 and len(c.room.outline) == 8
        assert close(c.room.area(), 28.0 - 0.1 * 24.0 + 0.01 * 4.0)
        assert rp.signed_area(c.room.outline) > 0
        assert close(sum(seg_len(s) for s in c.removed_walls), 4.0)
    s = plan(rooms, (3, 1), (6, 3), "subtract", angle=180)
    (a, b), = s.removed_walls
    assert sorted([a, b]) == [(4.0, 1.0), (4.0, 3.0)]


def test_removed_walls_of_a_turned_room_are_world_segments():
    c, sn = math.cos(math.radians(30)), math.sin(math.radians(30))

    def w(p):
        return (c * p[0] - sn * p[1] + 10, sn * p[0] + c * p[1] + 5)

    rooms = add([], w((0, 0)), w((4, 4)), angle=30)
    p = plan(rooms, w((3, 1)), w((6, 3)), "subtract", angle=30)
    (a, b), = p.removed_walls
    ends = sorted([a, b])
    want = sorted([w((4, 1)), w((4, 3))])
    assert all(math.dist(x, y) < 1e-9 for x, y in zip(ends, want))


def test_numpy_numbers_are_accepted():
    import numpy as np

    p = room_plan([], np.array([0.0, 0.0], np.float32), np.array([4.0, 3.0]), "new", np.float64(0.2),
                  angle=np.int64(0), base_z=np.float32(0))
    assert close(p.room.area(), 3.8 * 2.8, 1e-6)
    assert type(p.room.thickness) is float and type(p.room.angle) is float

# Skipped from SketchCraft (core/tests/room_mode.rs, room_boolean.rs):
# - Undo / redo and "refusals change nothing" snapshots: room_plan is a pure function; one Undo step is Task 4
#   (Project.add_room) and is tested there. Here "nothing changed" is checked by the input list staying as it was.
# - mesh checks (face counts, wall groups and tags, "all faces flat", vertices inside a neighbour's wall slab, the
#   2.7 m wall top, open-edge counts): our walls are one unioned shapely band, built into a mesh in Task 4; the band
#   area and holes stand in for "no double wall" here.
# - doors and windows kept / removed on a boolean, and a door in a room wall in feet: openings are design groups found
#   geometrically in Task 4; here only `removed_walls` (the segments they would go with) is checked.
# - pulling the shared wall, and "a wall in line with a neighbour's": ported to tests/test_wallpull.py.
# - "a cut that would take away a wall another room leans on is refused": adapted (test above). SketchCraft's
#   neighbour has no wall of its own on a shared side; ours does, so the cut is allowed and the wall stays.
# - the room's floor face and the "rooms" listing command, units command: SketchCraft engine plumbing, no counterpart.
