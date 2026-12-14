"""The floor plan model: walls, openings, rooms, scale and the edits that re-derive the rooms."""
from __future__ import annotations

import numpy as np
import pytest

from postterra_sketchmapper import features
from postterra_sketchmapper.planpic.model import (
    Opening, Plan, Scale, Wall, rooms_from,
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

    door = plan.openings[0]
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
    op = plan.add_opening((195, 120), (205, 150), "window")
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
    op = plan.add_opening((195, 120), (205, 150), "window")
    assert op is not None
    assert (op.x0, op.x1) == (200, 200)
    assert (op.y0, op.y1) == (120, 150)
    assert op.kind == "window" and op.thickness == T
    assert op.width == 30
    assert plan.add_opening((100, 100), (120, 130), "door") is None
