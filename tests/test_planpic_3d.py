"""Importing a detected floor plan into the 3D model as SketchMapper rooms with doors and windows (planpic.to_model)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import rectpoly as rp
from postterra_sketchmapper import room_ops
from postterra_sketchmapper import rooms as rm
from postterra_sketchmapper.planpic import convert
from postterra_sketchmapper.planpic.model import Opening, Plan, Room, Scale, Wall, door_swing_sign_px
from postterra_sketchmapper.planpic.to_model import AddResult, add_to_project
from postterra_sketchmapper.project import Project

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")


def _prj() -> Project:
    prj = Project()
    prj.new_scene()
    return prj


def _line_plan_with_truth():
    path = os.path.join(DATA, "line_apartment.png")
    with open(os.path.join(DATA, "line_apartment.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    plan = convert(path)
    H = plan.homography / plan.homography[2, 2]
    k = math.sqrt(abs(np.linalg.det(H[:2, :2])))
    px_per_m = truth["px_per_m"]
    plan.scale = Scale(1.0 / (px_per_m * k), 1.0 / (px_per_m * k), guessed=False)
    return plan, truth, H


def _handmade_two_room_plan() -> Plan:
    """One closed 4 x 3 m room and one open 3 x 3 m balcony, at 100 px/m, wall thickness 20 px (0.20 m)."""
    scale = Scale(0.01, 0.01, guessed=False)
    walls = [
        Wall(10, 10, 410, 10, 20.0),
        Wall(10, 310, 410, 310, 20.0),
        Wall(10, 10, 10, 310, 20.0),
        Wall(410, 10, 410, 310, 20.0),
    ]
    closed_room = Room("Living", box(20, 20, 400, 300), closed=True)
    open_room = Room("Balcony", box(420, 20, 720, 300), closed=False)
    return Plan(
        walls=walls,
        openings=[],
        rooms=[closed_room, open_room],
        scale=scale,
        thickness=20.0,
        origin_px=(0.0, 320.0),
    )


def test_line_plan_into_rooms():
    plan, truth, H = _line_plan_with_truth()
    prj = _prj()
    res = add_to_project(prj, plan)
    assert isinstance(res, AddResult)
    assert len(res.rooms) == 6
    assert len(prj.rooms) == 6
    assert res.open_left_out == 0
    assert res.doors + res.windows >= 8
    assert res.skipped <= 2
    assert len(prj.groups) == res.doors + res.windows

    px_per_m = truth["px_per_m"]
    for t in truth["rooms"]:
        p = H @ np.array([t["x"] * px_per_m, t["y"] * px_per_m, 1.0])
        tx, ty = float(p[0] / p[2]), float(p[1] / p[2])
        mx, my = plan.to_metres(tx, ty)
        hits = [r for r in prj.rooms if rp.contains(r.world_inside(), (mx, my))]
        assert len(hits) == 1, (t["name"], [(r.name, r.world_inside()) for r in prj.rooms])
        area = hits[0].area()
        assert abs(area - t["area_m2"]) <= 0.10 * t["area_m2"], (t["name"], area, t["area_m2"])

    solid = prj.rooms_solid()
    assert solid is not None and solid.is_closed()
    # Every placed opening group stands in at least one imported room wall.
    placed_gids = {gid for r in prj.rooms for gid in prj.room_openings(r.id)}
    assert placed_gids == {g.id for g in prj.groups}


def test_one_undo_step():
    plan, _, _ = _line_plan_with_truth()
    prj = _prj()
    n_undo = len(prj._undo)
    res = add_to_project(prj, plan)
    assert len(res.rooms) == 6
    assert len(prj.rooms) == 6
    assert len(prj.groups) > 0
    assert len(prj._undo) == n_undo + 1

    assert prj.undo()
    assert prj.rooms == []
    assert prj.groups == []
    assert prj.models == []


def test_rooms_are_rectilinear_and_ccw():
    plan, _, _ = _line_plan_with_truth()
    prj = _prj()
    add_to_project(prj, plan)
    assert len(prj.rooms) == 6
    for r in prj.rooms:
        assert r.angle == 0.0
        assert r.base_z == 0.0
        assert r.height == pytest.approx(2.7)
        assert r.layer == prj.current_layer
        assert 0.08 <= r.thickness <= 0.5
        assert rp.is_rectilinear(r.outline), (r.name, r.outline)
        assert rp.signed_area(r.outline) > 0.0, (r.name, r.outline)
        assert Polygon(r.world_outline()).is_valid


def test_moved_clear_of_existing_rooms():
    plan, _, _ = _line_plan_with_truth()
    prj = _prj()
    first = add_to_project(prj, plan)
    second = add_to_project(prj, plan)
    assert len(first.rooms) == 6 and len(second.rooms) == 6
    assert set(first.rooms).isdisjoint(second.rooms)

    by_id = {r.id: r for r in prj.rooms}
    first_polys = [rm.wall_band(by_id[rid]) for rid in first.rooms]
    second_polys = [rm.wall_band(by_id[rid]) for rid in second.rooms]
    for a in first_polys:
        for b in second_polys:
            assert a.intersection(b).area < 1e-6

    # Second set is strictly to the right of the first set.
    first_max_x = max(p.bounds[2] for p in first_polys)
    second_min_x = min(p.bounds[0] for p in second_polys)
    assert second_min_x > first_max_x


def test_open_rooms_left_out():
    plan = _handmade_two_room_plan()
    prj = _prj()
    res = add_to_project(prj, plan)
    assert len(res.rooms) == 1
    assert res.open_left_out == 1
    assert len(prj.rooms) == 1
    assert prj.rooms[0].name == "Living"
    assert prj.rooms[0].area() == pytest.approx(3.8 * 2.8, rel=1e-3)


def test_empty_plan_raises():
    plan = Plan(walls=[], openings=[], rooms=[], scale=Scale(0.01, 0.01, False), thickness=20.0, origin_px=(0.0, 0.0))
    prj = _prj()
    n_undo = len(prj._undo)
    with pytest.raises(ValueError):
        add_to_project(prj, plan)
    assert prj.rooms == []
    assert len(prj._undo) == n_undo


def test_all_open_rooms_leaves_project_unchanged():
    plan = _handmade_two_room_plan()
    plan.rooms = [r for r in plan.rooms if not r.closed]
    prj = _prj()
    n_undo = len(prj._undo)
    res = add_to_project(prj, plan)
    assert res == AddResult(rooms=[], doors=0, windows=0, skipped=0, open_left_out=1)
    assert prj.rooms == []
    assert len(prj._undo) == n_undo


def test_door_and_window_designs_and_skipped():
    scale = Scale(0.01, 0.01, guessed=False)
    # One 6 x 4 m room (centre lines at x=10..610, y=10..410, thickness 20 px = 0.20 m).
    walls = [
        Wall(10, 10, 610, 10, 20.0),
        Wall(10, 410, 610, 410, 20.0),
        Wall(10, 10, 10, 410, 20.0),
        Wall(610, 10, 610, 410, 20.0),
    ]
    openings = [
        Opening("door", 100, 410, 190, 410, 20.0),   # 0.90 m door -> door_panel
        Opening("door", 300, 410, 480, 410, 20.0),   # 1.80 m door -> door_sliding
        Opening("window", 200, 10, 350, 10, 20.0),   # 1.50 m window -> window_sliding at sill 0.9 m
        Opening("door", 900, 900, 1000, 900, 20.0),  # far from any room wall -> skipped
    ]
    room = Room("Studio", box(20, 20, 600, 400), closed=True)
    plan = Plan(walls=walls, openings=openings, rooms=[room], scale=scale, thickness=20.0, origin_px=(0.0, 420.0))

    prj = _prj()
    prj.layers.append(type(prj.layers[0])("Imported"))
    prj.current_layer = "Imported"
    res = add_to_project(prj, plan, height=3.0)
    assert len(res.rooms) == 1
    assert res.doors == 2
    assert res.windows == 1
    assert res.skipped == 1
    assert prj.rooms[0].height == pytest.approx(3.0)
    assert prj.rooms[0].layer == "Imported"

    placed = [(key, np.asarray(g.matrix, float)[:3, 3]) for g, key, _vals in room_ops.wall_designs(prj)]
    keys = [k for k, _ in placed]
    assert keys.count("door_panel") == 1
    assert keys.count("door_sliding") == 1
    assert keys.count("window_sliding") == 1
    for k, origin in placed:
        if k == "window_sliding":
            assert origin[2] == pytest.approx(0.9)
        else:
            assert origin[2] == pytest.approx(ds.THRESHOLD)

    # Low wall height (0.5 m): rooms still added, all openings cleanly skipped.
    prj_low = _prj()
    res_low = add_to_project(prj_low, plan, height=0.5)
    assert len(res_low.rooms) == 1
    assert res_low.doors == 0 and res_low.windows == 0 and res_low.skipped == len(openings)


def test_render_plan_into_rooms():
    plan = convert(os.path.join(DATA, "render_apartment.png"))
    prj = _prj()
    res = add_to_project(prj, plan)
    assert len(res.rooms) >= 5
    assert res.open_left_out == 0  # every room is closed: small gaps between wall pieces are bridged
    for r in prj.rooms:
        assert rp.is_rectilinear(r.outline)
        assert rp.signed_area(r.outline) > 0.0
    solid = prj.rooms_solid()
    assert solid is not None and solid.is_closed()
    # Every placed opening group stands in at least one imported room wall.
    placed_gids = {gid for r in prj.rooms for gid in prj.room_openings(r.id)}
    assert placed_gids == {g.id for g in prj.groups}


@pytest.mark.parametrize("upright", (False, True))
@pytest.mark.parametrize("swing", (1, -1))
@pytest.mark.parametrize("hinge", (0, 1))
def test_a_flipped_door_is_flipped_in_the_3d_model(upright, swing, hinge):
    """The handle is at the end away from the plan's hinge, on the side the leaf does not open to; the hole goes right
    through the wall whichever way round the door is."""
    walls = [Wall(10, 10, 610, 10, 20.0), Wall(10, 410, 610, 410, 20.0),
             Wall(10, 10, 10, 410, 20.0), Wall(610, 10, 610, 410, 20.0)]
    door = Opening("door", 610, 150, 610, 240, 20.0) if upright else Opening("door", 100, 410, 190, 410, 20.0)
    plan = Plan(walls=walls, openings=[door], rooms=[Room("Studio", box(20, 20, 600, 400), closed=True)],
                scale=Scale(0.01, 0.01, guessed=False), thickness=20.0, origin_px=(0.0, 420.0))
    if swing < 0:
        plan.flip_door_swing(door)
    if hinge:
        plan.flip_door_hinge(door)
    prj = _prj()
    res = add_to_project(prj, plan)
    assert (res.doors, res.skipped) == (1, 0)
    parts = [(v, color) for _n, v, _f, _uv, _im, color in prj.models[0].world_parts()]
    whole = np.vstack([v for v, _c in parts])
    lo, hi = whole.min(axis=0), whole.max(axis=0)
    # it fills its hole in the wall: 0.9 m wide, in the plan's place
    mid = plan.to_metres((door.x0 + door.x1) / 2, (door.y0 + door.y1) / 2)
    along, across = (1, 0) if upright else (0, 1)
    assert hi[along] - lo[along] == pytest.approx(0.9, abs=1e-6)
    assert (hi[along] + lo[along]) / 2 == pytest.approx(mid[along], abs=1e-6)
    handle = min((v for v, _c in parts), key=lambda v: np.ptp(v[:, 2])).mean(axis=0)
    # the picture's y runs down: its hinge end 0 is the west end of a level door and the north end of an upright one
    hinge_end = plan.to_metres(*((door.x1, door.y1) if hinge else (door.x0, door.y0)))
    assert (handle[along] - mid[along]) * (hinge_end[along] - mid[along]) < 0
    sign = door_swing_sign_px(plan, door)
    opens_to = sign if upright else -sign
    assert (handle[across] - mid[across]) * opens_to < 0
    solid = prj.rooms_solid()
    assert solid.is_closed()
    x, y = mid
    way = np.array([1.0, 0, 0]) if upright else np.array([0, 1.0, 0])
    for side in (-1, 1):  # no wall in front of the door's middle, on either side
        assert solid.face_at(np.array([x, y, 1.0]) + side * 0.1 * way, side * way, tol=0.01) is None
