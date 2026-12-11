"""wallpull: pulling room walls (ported and adapted from SketchCraft core/tests/wall_pull.rs and the wall-pull cases
of core/tests/room_mode.rs, MIT). Walls 0.2 m thick, as in SketchCraft."""
import math

import pytest

from postterra_sketchmapper import rectpoly as rp
from postterra_sketchmapper.rooms import Room, RoomError, find, room_plan, wall_bands
from postterra_sketchmapper.wallpull import pull, pull_plan

T = 0.2
SOUTH, EAST, NORTH, WEST = 0, 1, 2, 3  # the edges of a drawn rectangle, in outline order


def add(rooms, a, b, t=T, **kw):
    return list(room_plan(rooms, a, b, "new", t, **kw).rooms)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def vclose(p, q, tol=1e-9):
    return math.dist(p, q) < tol


def refused(rooms, rid, edge, d) -> str:
    with pytest.raises(RoomError) as e:
        pull(rooms, rid, edge, d)
    return str(e.value)


def seg_eq(s, t):
    return sorted(map(tuple, s)) == sorted(map(tuple, t)) or (vclose(s[0], t[0]) and vclose(s[1], t[1])) or (
        vclose(s[0], t[1]) and vclose(s[1], t[0]))


def test_pulling_a_wall_out_grows_the_room_and_keeps_thickness():
    rooms = add([], (0, 0), (4, 4))
    r = pull(rooms, 1, WEST, 1.0)
    room = r.rooms[0]
    assert vclose(r.vector, (-1.0, 0.0))
    assert rp.bbox(room.world_outline()) == pytest.approx((-1.0, 0.0, 4.0, 4.0))
    assert room.thickness == T
    assert close(room.area(), 4.8 * 3.8)
    # the walls either side grew by the same metre: the walls' outside is now -1.1 .. 4.1
    assert wall_bands(r.rooms).bounds == pytest.approx((-1.1, -0.1, 4.1, 4.1))
    assert len(room.outline) == 4, "no corners made or lost"
    # and back from the inside: a negative pull shrinks it again
    back = pull(r.rooms, 1, WEST, -1.0)
    assert close(back.rooms[0].area(), 3.8 * 3.8)
    assert rp.bbox(back.rooms[0].world_outline()) == pytest.approx((0.0, 0.0, 4.0, 4.0))


def test_the_plan_says_what_moves_and_changes_nothing():
    rooms = add([], (0, 0), (4, 4))
    p = pull_plan(rooms, 1, NORTH)
    assert p.moves == ((1, NORTH),)
    assert vclose(p.normal, (0.0, 1.0))
    assert seg_eq(p.segment, ((0.0, 4.0), (4.0, 4.0)))
    assert len(rooms[0].outline) == 4 and rp.bbox(rooms[0].world_outline()) == (0.0, 0.0, 4.0, 4.0)


def test_pulling_the_shared_wall_resizes_both_rooms():
    rooms = add(add([], (0, 0), (4, 4)), (4, 0), (8, 4))
    r = pull(rooms, 1, EAST, 0.5)
    assert set(r.plan.moves) == {(1, EAST), (2, WEST)}
    assert close(find(r.rooms, 1).area(), 4.3 * 3.8)
    assert close(find(r.rooms, 2).area(), 3.3 * 3.8)
    assert vclose(r.vector, (0.5, 0.0))
    assert len(r.segments) == 2
    # from the other room's side, outward from Room 2 is west
    s = pull(rooms, 2, WEST, 0.5)
    assert vclose(s.vector, (-0.5, 0.0))
    assert close(find(s.rooms, 1).area(), 3.3 * 3.8) and close(find(s.rooms, 2).area(), 4.3 * 3.8)
    # still one shared wall: the bands have the same area as before
    assert close(wall_bands(s.rooms).area, wall_bands(rooms).area, 1e-6)


def test_a_wall_in_line_with_a_neighbours_moves_alone():
    # SketchCraft refuses this (its walls would shear). Here walls are bands, so Room 1's south wall just steps out
    # and Room 2 stays as it is.
    rooms = add(add([], (0, 0), (4, 4)), (4, 0), (8, 4))
    r = pull(rooms, 1, SOUTH, 0.5)
    assert r.plan.moves == ((1, SOUTH),)
    assert close(find(r.rooms, 1).area(), 3.8 * 4.3)
    assert find(r.rooms, 2) is find(rooms, 2)


def test_rooms_ending_on_the_wall_follow_it():
    # the T-junction case: two rooms against Room 1's east wall both move their west walls with it
    rooms = add(add(add([], (0, 0), (4, 4)), (4, 0), (8, 2)), (4, 2), (8, 4))
    r = pull(rooms, 1, EAST, 1.0)
    assert set(r.plan.moves) == {(1, EAST), (2, WEST), (3, WEST)}
    assert close(find(r.rooms, 1).area(), 4.8 * 3.8)
    assert close(find(r.rooms, 2).area(), 2.8 * 1.8) and close(find(r.rooms, 3).area(), 2.8 * 1.8)


def test_pulling_the_stem_of_a_t_leaves_the_walls_it_touches_alone():
    rooms = add(add(add([], (0, 0), (8, 4)), (0, 4), (4, 8)), (4, 4), (8, 8))
    r = pull(rooms, 2, EAST, 0.5)
    assert set(r.plan.moves) == {(2, EAST), (3, WEST)}
    assert find(r.rooms, 1) is find(rooms, 1), "the room the wall ends on is not dragged"


def test_a_window_rides_along_with_its_wall():
    # the caller moves the window by `vector` when it stands in `segment`
    rooms = add([], (0, 0), (4, 4))
    r = pull(rooms, 1, SOUTH, 1.0)
    assert vclose(r.vector, (0.0, -1.0))
    assert seg_eq(r.segment, ((0.0, 0.0), (4.0, 0.0)))
    assert r.segments == (r.segment,)


def test_a_window_in_a_stretched_wall_stays_put():
    # pulling the west wall stretches the south wall but does not move it: it is not among the moved segments
    rooms = add([], (0, 0), (4, 4))
    r = pull(rooms, 1, WEST, 1.0)
    assert r.segments == (r.segment,)
    assert seg_eq(r.segment, ((0.0, 0.0), (0.0, 4.0)))


def test_pulls_that_break_a_room_are_refused():
    rooms = add([], (0, 0), (4, 4))
    assert "can't pull that far" in refused(rooms, 1, WEST, -9.0)
    assert "too small" in refused(rooms, 1, WEST, -3.75)
    assert "nothing" in refused(rooms, 1, WEST, -4.0)
    # a pull into another room
    rooms = add(rooms, (5, 0), (9, 4))
    assert "run into Room 2" in refused(rooms, 1, EAST, 1.5)
    # up to it is fine: they then share the wall line
    assert close(find(pull(rooms, 1, EAST, 1.0).rooms, 1).area(), 4.8 * 3.8)


def test_a_pull_that_would_cross_the_outline_is_refused():
    spiral = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 4), (6, 4), (6, 6), (2, 6), (2, 8), (8, 8), (8, 2), (0, 2)]
    room = Room(1, "Room 1", rp.simplify(spiral), thickness=T)
    i = next(k for k, e in enumerate(rp.edges(room.outline)) if not e.horizontal and e.v == 6)
    p = pull_plan([room], 1, i)
    d = 3.0 if p.normal[0] > 0 else -3.0
    assert "cross itself" in refused([room], 1, i, d)


def test_what_it_cannot_handle_is_refused_with_a_reason():
    rooms = add([], (0, 0), (4, 4))
    assert "some distance" in refused(rooms, 1, WEST, 0.0)
    assert "isn't one" in refused(rooms, 1, WEST, float("inf"))
    assert "no such wall" in refused(rooms, 1, 7, 1.0)
    assert "gone" in refused(rooms, 5, 0, 1.0)


def test_a_turned_room_pulls_along_its_own_axes():
    def w(p):
        return (-p[1] + 3, p[0] + 1)  # turned 90 degrees, then moved

    rooms = add([], w((0, 0)), w((4, 3)), angle=90)
    rooms = add(rooms, w((4, 0)), w((8, 3)), angle=90)
    r = pull(rooms, 1, EAST, 0.5)  # its east wall (in its own axes) is shared with Room 2
    assert vclose(r.vector, (0.0, 0.5))
    assert close(find(r.rooms, 1).area(), 4.3 * 2.8) and close(find(r.rooms, 2).area(), 3.3 * 2.8)


def test_rooms_on_another_level_do_not_move():
    rooms = add([], (0, 0), (4, 4))
    rooms = add(rooms, (4, 0), (8, 4), base_z=3.15)
    r = pull(rooms, 1, EAST, 0.5)
    assert r.plan.moves == ((1, EAST),)
    assert find(r.rooms, 2) is find(rooms, 2)



# --- round 1 ----------------------------------------------------------------------------------------------------------


def test_pulling_walls_of_an_l_room():
    rooms = list(room_plan(add([], (0, 0), (4, 4)), (2, 3), (4, 7), "combine", T).rooms)
    room = rooms[0]
    assert len(room.outline) == 6
    es = rp.edges(room.outline)
    top = next(i for i, e in enumerate(es) if e.horizontal and close(e.v, 7))
    step = next(i for i, e in enumerate(es) if not e.horizontal and close(e.v, 2))
    a0 = room.area()
    r = pull(rooms, 1, top, 1.0)  # the bay's end wall out by a metre: 1.8 m more inside
    assert vclose(r.vector, (0.0, 1.0)) and close(r.rooms[0].area() - a0, 1.8)
    s = pull(rooms, 1, step, 1.0)  # the bay's inner side wall out (west) by a metre
    assert vclose(s.vector, (-1.0, 0.0))
    assert close(s.rooms[0].area() - a0, 3.0)
    assert len(s.rooms[0].outline) == 6 and rp.signed_area(s.rooms[0].outline) > 0


def test_a_pull_at_30_degrees_moves_the_corners_by_the_vector():
    c, sn = math.cos(math.radians(30)), math.sin(math.radians(30))

    def w(p):
        return (c * p[0] - sn * p[1] + 10, sn * p[0] + c * p[1] + 5)

    rooms = add([], w((0, 0)), w((4, 3)), angle=30)
    r = pull(rooms, 1, EAST, 0.5)
    assert vclose(r.vector, (0.5 * c, 0.5 * sn))
    before, after = rooms[0].world_outline(), r.rooms[0].world_outline()
    moved = [(q[0] - p[0], q[1] - p[1]) for p, q in zip(before, after)]
    assert vclose(moved[1], r.vector) and vclose(moved[2], r.vector)
    assert vclose(moved[0], (0, 0)) and vclose(moved[3], (0, 0))
    assert close(r.rooms[0].area(), 4.3 * 2.8)


def test_a_shared_wall_pulls_across_a_quarter_turn():
    rooms = add([], (0, 0), (4, 4))
    rooms = add(rooms, (4, 0), (8, 4), angle=90)
    assert find(rooms, 2).angle == 90
    r = pull(rooms, 1, EAST, 0.5)
    assert len(r.plan.moves) == 2 and r.plan.moves[1][0] == 2
    assert close(find(r.rooms, 1).area(), 4.3 * 3.8) and close(find(r.rooms, 2).area(), 3.3 * 3.8)
    assert find(r.rooms, 2).angle == 90
    # and from the 90 degree room's side
    edge2 = r.plan.moves[1][1]
    s = pull(rooms, 2, edge2, 0.5)
    assert vclose(s.vector, (-0.5, 0.0))
    assert close(find(s.rooms, 1).area(), 3.3 * 3.8) and close(find(s.rooms, 2).area(), 4.3 * 3.8)


def test_a_short_jog_elsewhere_does_not_block_a_pull():
    room = Room(1, "R", [(0, 0), (6, 0), (6, 3), (5.6, 3), (5.6, 6), (0, 6)], thickness=0.5)
    west = next(i for i, e in enumerate(rp.edges(room.outline)) if not e.horizontal and e.v == 0)
    r = pull([room], 1, west, 1.0)
    assert rp.bbox(r.rooms[0].world_outline())[0] == pytest.approx(-1.0)


def test_numpy_numbers_are_accepted():
    import numpy as np

    rooms = add([], (0, 0), (4, 4))
    r = pull(rooms, np.int64(1), np.int64(WEST), np.float32(1.0))
    assert close(r.rooms[0].area(), 4.8 * 3.8)
    assert r.plan.edge == WEST and type(r.plan.edge) is int

# Skipped from SketchCraft (core/tests/wall_pull.rs, room_mode.rs, room_openings_closed.rs):
# - Undo / redo snapshots: `pull` is a pure function; one Undo step is Task 4 (Project.pull_room_wall).
# - a window in the wall beside a pull that would no longer fit ("swallow a window"): openings are design groups
#   handled in Task 4; this module only reports the moved walls' segments and the move vector.
# - picking a wall from a mesh face, a click on a wall's top, wall_info, hand-made box walls, a floor / sloped face /
#   lone sheet that isn't a wall, two walls drawn end to end: SketchCraft pulls mesh faces; a room wall here is an
#   outline edge, so there is nothing to pick or misread.
# - "a wall in line with a neighbour's is refused": adapted (test above); band walls can step without shearing.
# - "all faces flat", face / edge counts, hole-in-face checks: mesh checks with no counterpart in an outline.
# - room_openings_closed.rs (all four tests): closed-solid checks of wall meshes with doors and windows cut in; the
#   wall mesh and the openings are built in Task 4.
