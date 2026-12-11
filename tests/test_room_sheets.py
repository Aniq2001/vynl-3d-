"""Rooms on drawing sheets (room_sheets.py): walls at real thickness cut on plans with the door's gap, red room labels
(name, area, size for a rectangle) on the cut floor, chain stops at wall corners, hidden layers and selections."""
import numpy as np
import pytest
import shapely
from shapely.geometry import Point

from postterra_sketchmapper import room_ops, room_sheets
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.sheets import RED, ViewSpec, kinds
from postterra_sketchmapper.sheets.drawing import Text


@pytest.fixture(autouse=True)
def _registered():
    room_sheets.register()
    room_sheets.register()  # twice is harmless
    yield
    room_sheets.unregister()


def _l_flat():
    """An L flat (6 x 4 plus 3 x 4 on top of its west half) with a door in the south wall, and a separate 3 x 3 room."""
    prj = Project()
    prj.new_scene()
    room, _ = prj.add_room((0, 0), (6, 4))
    prj.add_room((0, 2), (3, 8), mode="combine")
    flat = prj.rooms[0]
    assert len(flat.outline) == 6
    door, _m = room_ops.place_in_room_wall(prj, "door_panel", flat.id, 0, 2.0)
    prj.add_room((10, 0), (13, 3))
    return prj, flat, door


def _texts(drawing):
    return [p for p in drawing.prims if isinstance(p, Text)]


def test_plan_has_red_room_labels_and_cut_walls():
    prj, flat, _door = _l_flat()
    res, ctx = kinds.run_view(prj, ViewSpec("plan", 100))
    texts = {t.text: t for t in _texts(res.drawing)}
    for name in (flat.name, prj.rooms[1].name):
        assert name in texts and texts[name].rgb == RED and texts[name].bold
    assert f"{flat.area():.2f} m²" in texts and texts[f"{flat.area():.2f} m²"].rgb == RED
    assert f"{prj.rooms[1].area():.2f} m²" in texts
    assert "2.85 × 2.85" in texts  # the 3 x 3 room's inside size; the L flat has none
    assert not any("×" in t and t != "2.85 × 2.85" for t in texts)
    # the walls are cut at their real thickness: the cut regions' area is the walls' plan area less the door gap
    assert res.drawing.count("cut") > 0
    cut = shapely.union_all([r.polygon for r in ctx.cut.regions])
    o = ctx.to_view(np.zeros((1, 3)))  # view origin, to map world areas: k mm per m
    k = float(np.linalg.norm(ctx.to_view(np.array([[1.0, 0, 0]])) - o))
    wall_area = room_ops.rm.wall_bands(prj.rooms).area
    assert cut.area / k ** 2 == pytest.approx(wall_area, rel=0.1)
    assert cut.area / k ** 2 < wall_area - 0.1  # the door's gap
    # the label sits inside the room
    lab = texts[flat.name].pos
    inside = shapely.Polygon(ctx.to_view(np.array([(x, y, 0.0) for x, y in flat.world_inside()])))
    assert inside.buffer(1.0).contains(Point(lab))


def test_door_gap_in_the_cut_wall():
    prj, flat, door = _l_flat()
    _res, ctx = kinds.run_view(prj, ViewSpec("plan", 50))
    cut = shapely.union_all([r.polygon for r in ctx.cut.regions])
    o = np.asarray(door.matrix, float)[:3, 3]
    # the middle of the opening, on the wall's centre line (the south wall is at y = 0)
    mid = None
    for x in np.linspace(1.0, 4.0, 61):
        p = ctx.to_view(np.array([[x, 0.0, 0.0]]))[0]
        if not cut.contains(Point(p)):
            mid = x
            break
    assert mid is not None and abs(mid - o[0]) < 1.2
    assert cut.contains(Point(ctx.to_view(np.array([[5.0, 0.0, 0.0]]))[0]))  # the wall is there past the door


def test_chain_stops_at_room_wall_corners():
    prj, _flat, _door = _l_flat()
    _res, ctx = kinds.run_view(prj, ViewSpec("plan", 100))
    P = kinds.chain_points(ctx)
    for corner in [(-0.075, -0.075), (0.075, 0.075), (6.075, 4.075), (3.075, 8.075), (13.075, 3.075)]:
        assert np.min(np.linalg.norm(P - corner, axis=1)) < 1e-6


def test_hidden_layer_selection_and_unregister():
    prj, flat, _door = _l_flat()
    res = kinds.build_view(prj, ViewSpec("plan", 100, items={"buildings": [], "models": [], "rooms": [flat.id]}))
    names = {t.text for t in _texts(res.drawing)}
    assert flat.name in names and prj.rooms[1].name not in names
    res = kinds.build_view(prj, ViewSpec("plan", 100, items={"buildings": [], "models": []}))
    assert flat.name not in {t.text for t in _texts(res.drawing)}
    room_sheets.unregister()
    res = kinds.build_view(prj, ViewSpec("plan", 100))
    assert flat.name not in {t.text for t in _texts(res.drawing)}


def test_rooms_on_a_hidden_layer_are_left_out():
    prj, flat, _door = _l_flat()
    layer = flat.layer
    prj.set_layer_visible(layer, False)
    res = kinds.build_view(prj, ViewSpec("plan", 100))
    assert flat.name not in {t.text for t in _texts(res.drawing)}
    prj.set_layer_visible(layer, True)
    res = kinds.build_view(prj, ViewSpec("plan", 100))
    assert flat.name in {t.text for t in _texts(res.drawing)}


def test_no_rooms_adds_nothing():
    prj = Project()
    prj.new_scene()
    assert room_sheets.geometry(prj, None) == []
    res = kinds.build_view(prj, ViewSpec("plan", 100))
    assert not _texts(res.drawing) or all("m²" not in t.text for t in _texts(res.drawing))
