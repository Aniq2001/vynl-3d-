"""The floor plan model: walls, openings, rooms, scale and the edits that re-derive the rooms."""
from __future__ import annotations

import numpy as np
import pytest

from postterra_sketchmapper import features
from postterra_sketchmapper.planpic.model import (
    DOOR_M, Opening, Plan, Scale, Wall, rooms_from, with_length,
)

T = 10.0


def _box_walls(split: bool = True, door: bool = True, right: bool = True) -> list[Wall]:
    """Inner space 0..400 x 25..315 px; middle wall at x = 200, with a door gap at y 100..160."""
    walls = [Wall(-5, 20, 405, 20, T), Wall(-5, 320, 405, 320, T), Wall(-5, 20, -5, 320, T)]
    if right:
        walls.append(Wall(405, 20, 405, 320, T))
    if split and door:
        walls += [Wall(200, 20, 200, 100, T), Wall(200, 160, 200, 320, T)]
    elif split:
        walls.append(Wall(200, 20, 200, 320, T))
    return walls


def _split_plan(**kw) -> Plan:
    walls = _box_walls()
    openings = [Opening("door", 200, 100, 200, 160, T)]
    scale = Scale(0.01, 0.01)
    plan = Plan(walls, openings, [], scale, T, (-10.0, 330.0), **kw)
    plan.recompute_rooms()
    return plan


def test_switch_exists(monkeypatch):
    assert "floorplan" in features.NAMES
    monkeypatch.setitem(features.DEFAULTS, "floorplan", False)
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    assert features.enabled("floorplan") is False
    monkeypatch.setenv("POSTTERRA_FEATURES", "floorplan")
    assert features.enabled("floorplan") is True


def test_wall_polygon_and_length():
    w = Wall(10, 20, 110, 20, 8)
    assert w.polygon().bounds == (10, 16, 110, 24)
    assert w.length == 100
    assert w.horizontal
    assert not Wall(5, 0, 5, 30, 8).horizontal


def test_rooms_of_a_box_split_by_a_wall_with_a_door():
    rooms = rooms_from(_box_walls(), [Opening("door", 200, 100, 200, 160, T)], None, Scale(0.01, 0.01))
    assert len(rooms) == 2
    for r in rooms:
        assert r.closed
        assert r.polygon.area * 1e-4 == pytest.approx(195 * 290 * 1e-4, rel=0.01)
    assert [r.name for r in rooms] == ["Room 1", "Room 2"]


def test_room_under_min_area_dropped():
    walls = [Wall(0, 0, 50, 0, 5), Wall(0, 50, 50, 50, 5), Wall(0, 0, 0, 50, 5), Wall(50, 0, 50, 50, 5)]
    assert rooms_from(walls, [], None, Scale(0.01, 0.01)) == []


def test_scale_from_thickness_and_lengths():
    assert Scale.from_thickness(10, 0.2).sx == pytest.approx(0.02)
    assert not Scale.from_thickness(10, 0.2).guessed
    s = Scale.from_lengths([((0, 0), (200, 0), 4.0)])
    assert (s.sx, s.sy, s.guessed) == (pytest.approx(0.02), pytest.approx(0.02), False)
    s = Scale.from_lengths([((0, 0), (200, 0), 4.0), ((0, 0), (0, 100), 3.0)])
    assert s.sx == pytest.approx(0.02)
    assert s.sy == pytest.approx(0.03)
    with pytest.raises(ValueError):
        Scale.from_lengths([((0, 0), (200, 0), 0.0)])
    with pytest.raises(ValueError):
        Scale.from_lengths([])
    with pytest.raises(ValueError):
        Scale.from_lengths([((0, 0), (1, 0), 1.0)])


def test_scale_same_direction_falls_back_to_uniform():
    s = Scale.from_lengths([((0, 0), (200, 0), 4.0), ((0, 5), (100, 5), 2.0)])
    assert s.sx == pytest.approx(0.02) and s.sy == pytest.approx(0.02)


def test_to_metres_y_up():
    plan = Plan([], [], [], Scale(0.01, 0.01), T, (10.0, 310.0))
    assert plan.to_metres(10, 310) == (0, 0)
    assert plan.to_metres(110, 210) == (1.0, 1.0)


def test_edits_recompute_rooms_and_keep_names():
    plan = _split_plan()
    assert len(plan.rooms) == 2
    old_names = {r.name for r in plan.rooms}
    plan.rename(plan.rooms[0], "Kitchen")
    plan.recompute_rooms()
    assert "Kitchen" in {r.name for r in plan.rooms}
    state = plan.state()
    before = [Wall(w.x0, w.y0, w.x1, w.y1, w.thickness, w.exterior) for w in plan.walls]

    for w in [w for w in plan.walls if w.x0 == 200 and w.x1 == 200]:
        plan.remove(w)
    assert len(plan.rooms) == 1
    assert plan.rooms[0].name in old_names | {"Kitchen"}

    wall = plan.add_wall((200, 20), (203, 320))
    assert not wall.horizontal and wall.x0 == wall.x1 and 200 <= wall.x0 <= 203
    assert wall.y0 == 20 and wall.y1 == 320
    assert len(plan.rooms) == 2

    assert plan.openings == []  # the door went with the wall it was in
    door = plan.add_opening((200, 100), (200, 160), "door")
    assert door.kind == "door"
    plan.flip(door)
    assert door.kind == "window"
    plan.flip(door)
    assert door.kind == "door"

    plan.set_state(state)
    assert plan.walls == before
    assert len(plan.rooms) == 2
    assert "Kitchen" in {r.name for r in plan.rooms}


def test_removing_a_wall_removes_its_openings():
    walls = _box_walls(door=False)
    plan = Plan(walls, [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.recompute_rooms()
    op = plan.add_opening((195, 120), (205, 170), "window")
    assert op is not None
    middle = [w for w in plan.walls if w.x0 == 200][0]
    plan.remove(middle)
    assert plan.openings == []


def test_deleted_room_stays_out():
    plan = _split_plan()
    start = plan.state()
    gone = plan.rooms[0]
    plan.remove(gone)
    assert len(plan.rooms) == 1
    plan.add_wall((0, 60), (100, 60))
    assert len(plan.rooms) == 1
    plan.set_state(start)
    assert len(plan.rooms) == 2
    assert plan.excluded == []


def test_open_room_not_closed():
    walls = _box_walls(right=False)
    outside = np.ones((340, 500), dtype=bool)
    outside[20:325, 0:400] = False
    rooms = rooms_from(walls, [Opening("door", 200, 100, 200, 160, T)], outside, Scale(0.01, 0.01))
    assert len(rooms) == 2
    rooms.sort(key=lambda r: r.label_point()[0])
    assert rooms[0].closed is True
    assert rooms[1].closed is False


def test_strip_along_the_outside_is_dropped():
    # a 40 px wide ledge beside the wall (0.4 m) that lies along the picture's outside is not a room
    walls = [Wall(100, 20, 300, 20, T), Wall(100, 220, 300, 220, T), Wall(100, 20, 100, 220, T),
             Wall(300, 20, 300, 220, T)]
    outside = np.ones((300, 400), dtype=bool)
    outside[15:225, 60:305] = False  # building plus a 40 px ledge on its left
    rooms = rooms_from(walls, [], outside, Scale(0.01, 0.01))
    assert len(rooms) == 1
    assert rooms[0].closed


def test_add_opening_projects_onto_wall():
    plan = Plan(_box_walls(door=False), [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.recompute_rooms()
    op = plan.add_opening((195, 120), (205, 170), "window")
    assert op is not None
    assert (op.x0, op.x1) == (200, 200)
    assert (op.y0, op.y1) == (120, 170)
    assert op.kind == "window" and op.thickness == T
    assert op.width == 50
    assert plan.add_opening((100, 100), (120, 130), "door") is None


# ---- the first guess of the scale, from the doors
def _doors(*widths, kind: str = "door") -> list[Opening]:
    return [Opening(kind, 0.0, 50.0 * i, float(w), 50.0 * i, T) for i, w in enumerate(widths)]


def test_scale_from_three_agreeing_doors():
    s = Scale.from_doors(_doors(100, 104, 96), 20.0)
    assert s is not None and s.guessed and s.sx == s.sy
    assert s.sx == pytest.approx(DOOR_M / 100.0)


def test_scale_from_doors_needs_three_of_them():
    assert Scale.from_doors(_doors(100, 104), 20.0) is None
    assert Scale.from_doors(_doors(100, 104) + _doors(98, 101, kind="window"), 20.0) is None  # windows don't count
    assert Scale.from_doors(_doors(100, 200, 400), 20.0) is None  # three doors, no two alike
    assert Scale.from_doors([], 20.0) is None


def test_scale_from_doors_ignores_the_odd_ones():
    s = Scale.from_doors(_doors(100, 100, 102, 240, 250, 30), 20.0)
    assert s.sx == pytest.approx(DOOR_M / 100.0)
    s = Scale.from_doors(_doors(100, 100, 100, 200, 200, 200), 20.0)  # as many of each: the narrower ones
    assert s.sx == pytest.approx(DOOR_M / 100.0)


def test_scale_from_doors_refuses_absurd_walls():
    assert Scale.from_doors(_doors(100, 100, 100), 4.0) is None  # walls 0.03 m thick
    assert Scale.from_doors(_doors(100, 100, 100), 90.0) is None  # walls 0.77 m thick


# ---- known lengths
def test_a_length_measured_again_replaces_the_first():
    known = with_length([], ((0, 0), (200, 0), 50.0))
    known = with_length(known, ((0, 0), (200, 4), 4.0))
    assert [m for _, _, m in known] == [4.0]
    known = with_length(known, ((0, 0), (0, 100), 3.0))  # across: the second scale
    assert [m for _, _, m in known] == [4.0, 3.0]
    known = with_length(known, ((10, 100), (10, 0), 2.0))  # the other way round is the same direction
    assert [m for _, _, m in known] == [4.0, 2.0]
    known = with_length(known, ((0, 0), (100, 100), 5.0))  # a slanted one: never more than two
    assert len(known) == 2 and known[-1][2] == 5.0


# ---- names belong to rooms
def _names_by_x(plan: Plan) -> list[str]:
    return [r.name for r in sorted(plan.rooms, key=lambda r: r.label_point()[0])]


def _three_rooms() -> Plan:
    """Inner space 0..600 x 25..315 px with walls at x = 200 and x = 400: three rooms in a row."""
    walls = [Wall(-5, 20, 605, 20, T), Wall(-5, 320, 605, 320, T), Wall(-5, 20, -5, 320, T), Wall(605, 20, 605, 320, T),
             Wall(200, 20, 200, 320, T), Wall(400, 20, 400, 320, T)]
    plan = Plan(walls, [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.recompute_rooms()
    return plan


def test_two_rooms_may_share_a_name():
    plan = _three_rooms()
    left, middle, right = sorted(plan.rooms, key=lambda r: r.label_point()[0])
    plan.rename(left, "Bedroom")
    plan.rename(middle, "Kitchen")
    plan.rename(right, "Bedroom")
    plan.add_wall((80, 150), (120, 150))
    assert _names_by_x(plan) == ["Bedroom", "Kitchen", "Bedroom"]


@pytest.mark.parametrize("off", [0, -8])  # through the old label point, and with that point in the smaller part
def test_the_bigger_part_of_a_split_room_keeps_the_name(off):
    plan = _three_rooms()
    middle = sorted(plan.rooms, key=lambda r: r.label_point()[0])[1]
    plan.rename(middle, "Living")
    y = middle.label_point()[1]
    assert y > 190  # the room's middle is at y = 170
    plan.add_wall((200, y + off), (400, y + off))
    parts = [r for r in plan.rooms if 200 < r.label_point()[0] < 400]
    assert len(parts) == 2 and len(plan.rooms) == 4
    parts.sort(key=lambda r: -r.polygon.area)
    assert parts[0].name == "Living" and parts[1].name.startswith("Room ")
    assert len({r.name for r in plan.rooms}) == 4


def test_merged_rooms_take_the_bigger_ones_name():
    plan = _three_rooms()
    plan.walls = [w for w in plan.walls if w.x0 != 400 or w.x1 != 400] + [Wall(300, 20, 300, 320, T)]
    plan.recompute_rooms()  # 200, 95 and 295 px wide
    left, small, big = sorted(plan.rooms, key=lambda r: r.label_point()[0])
    for room, name in ((left, "Bath"), (small, "Store"), (big, "Living")):
        plan.rename(room, name)
    plan.remove(next(w for w in plan.walls if w.x0 == w.x1 == 300))
    assert _names_by_x(plan) == ["Bath", "Living"]


# ---- a new scale works the rooms out again
def test_a_new_scale_recomputes_rooms_and_keeps_names():
    plan = _three_rooms()
    plan.add_wall((0, 100), (200, 100))  # a small room at the top left: 195 x 70 px
    small = min(plan.rooms, key=lambda r: r.polygon.area)
    plan.rename(small, "WC")
    plan.remove(sorted(plan.rooms, key=lambda r: r.label_point()[0])[-1])  # the right-hand room is not a room
    assert len(plan.rooms) == 3
    plan.set_scale(Scale(0.005, 0.005, False))  # the WC is 0.34 m2 now: too small for a room
    assert len(plan.rooms) == 2 and "WC" not in [r.name for r in plan.rooms]
    plan.set_scale(Scale(0.01, 0.01, False))  # the typing mistake put right: everything is back
    assert len(plan.rooms) == 3
    assert min(plan.rooms, key=lambda r: r.polygon.area).name == "WC"


# ---- drawing walls by hand
@pytest.mark.parametrize("short", [2, 8, -6])
def test_a_wall_drawn_a_little_short_splits_the_room(short):
    plan = Plan(_box_walls(split=False), [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.recompute_rooms()
    wall = plan.add_wall((0 + short, 150), (400 - short, 152))
    assert (wall.x0, wall.x1) == (-5, 405)  # on the centre lines of the walls it meets
    assert len(plan.rooms) == 2


def test_a_wall_that_continues_another_goes_onto_its_line():
    walls = _box_walls(split=False) + [Wall(200, 20, 200, 150, T)]
    plan = Plan(walls, [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.recompute_rooms()
    wall = plan.add_wall((204, 153), (203, 311))
    assert (wall.x0, wall.y0, wall.x1, wall.y1) == (200, 150, 200, 320)
    assert len(plan.rooms) == 2


def test_a_wall_far_from_others_stays_where_it_was_drawn():
    plan = Plan(_box_walls(split=False), [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    wall = plan.add_wall((100, 150), (160, 150))
    assert (wall.x0, wall.y0, wall.x1, wall.y1) == (100, 150, 160, 150)
    wall = plan.add_wall((6, 200), (14, 200))  # both ends near the same wall: only the nearer one goes to it
    assert (wall.x0, wall.x1) == (-5, 14)


# ---- cutting openings by hand
def test_a_sliver_is_not_an_opening():
    plan = Plan(_box_walls(door=False), [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.recompute_rooms()
    assert plan.add_opening((160, 150), (240, 153), "door") is None  # a drag straight across the wall
    assert plan.add_opening((200, 120), (200, 150), "door") is None  # 0.30 m
    assert plan.add_opening((200, 290), (200, 400), "door") is None  # 0.30 m of it are on the wall
    assert plan.openings == []


def test_an_opening_goes_into_the_wall_the_drag_runs_along():
    plan = Plan(_box_walls(door=False), [], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    # Along the top wall, over the junction with the middle wall, and touching that wall's body.
    op = plan.add_opening((170, 27), (230, 27), "door")
    assert op is not None and op.horizontal and (op.x0, op.x1, op.y0) == (170, 230, 20)


# ---- openings left behind by a deleted wall
def test_deleting_a_wall_takes_the_openings_it_held():
    walls = _box_walls()
    door = Opening("door", 200, 100, 200, 160, T)
    loose = Opening("door", 100, 200, 100, 260, T)  # hung in the air before
    plan = Plan(walls, [door, loose], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.remove(next(w for w in walls if w.x0 == w.x1 == 200 and w.y0 == 160))
    assert plan.openings == [loose]


def test_deleting_a_wall_keeps_openings_held_by_others():
    # A door between the end of a wall and the side of the wall across: held by both.
    walls = _box_walls(split=False) + [Wall(-5, 150, 340, 150, T), Wall(100, 20, 100, 150, T)]
    door = Opening("door", 340, 150, 400, 150, T)
    plan = Plan(walls, [door], [], Scale(0.01, 0.01), T, (-10.0, 330.0))
    plan.remove(walls[-1])
    assert plan.openings == [door]
    plan.remove(next(w for w in plan.walls if w.x0 == w.x1 == 405))
    assert plan.openings == []
