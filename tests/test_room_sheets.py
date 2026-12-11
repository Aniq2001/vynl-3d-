"""Rooms on drawing sheets (room_sheets.py): walls at real thickness cut on plans with the door's gap, red room labels
(name, area, size for a rectangle) on the cut floor, chain stops at wall corners, hidden layers and selections."""
import numpy as np
import pytest
import shapely
from shapely.geometry import Point

from postterra_sketchmapper import room_ops, room_sheets
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.sheets import INK, RED, ViewSpec, kinds
from postterra_sketchmapper.sheets.drawing import Line, Text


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


def test_chain_stops_at_room_wall_centre_lines():
    prj, flat, _door = _l_flat()
    _res, ctx = kinds.run_view(prj, ViewSpec("plan", 100))
    P = kinds.chain_points(ctx)
    want = np.array([p for r in prj.rooms for p in r.world_outline()])
    assert len(P) == len(want)
    for corner in want:
        assert np.min(np.linalg.norm(P - corner, axis=1)) < 1e-9
    assert np.min(np.linalg.norm(P - (-0.075, -0.075), axis=1)) > 0.05  # no wall faces


def _dim_texts(drawing, rgb=None):
    return [t.text for t in _texts(drawing) if t.cls == "dim" and (rgb is None or t.rgb == rgb)]


def _two_rooms():
    prj = Project()
    prj.new_scene()
    prj.add_room((0, 0), (4, 3))
    prj.add_room((4, 0), (7, 3))
    return prj


def test_chain_reads_room_by_room_centre_to_centre():
    """Two rooms (0,0)-(4,3) and (4,0)-(7,3): the inner chain stops at the wall centres, 4.00 | 3.00 (the total is the sheets package's rule).
    At 1:20 the 0.075 m half walls at the ends are kept as stops of their own; at 1:50 and 1:100 the sheets' own
    merge (annotate.merge_stops, 3 mm) folds each end centre into the outside face (see the report)."""
    prj = _two_rooms()
    ink = [t for t in _dim_texts(kinds.build_view(prj, ViewSpec("plan", 20)).drawing, INK)]
    assert "4.00" in ink and "3.00" in ink


def test_inside_dimensions_face_to_face_in_red():
    prj = _two_rooms()
    res, ctx = kinds.run_view(prj, ViewSpec("plan", 50))
    red = _dim_texts(res.drawing, RED)
    assert red.count("3.85") == 1 and red.count("2.85") == 3  # room 1 3.85 x 2.85, room 2 2.85 x 2.85
    # the arrowed lines are red, on "dim", and end on the inside wall faces
    k = float(np.linalg.norm(ctx.to_view(np.array([[1.0, 0, 0]])) - ctx.to_view(np.zeros((1, 3)))))
    red_lines = [p for p in res.drawing.prims if isinstance(p, Line) and p.cls == "dim" and p.rgb == RED]
    lengths = sorted(round(float(np.linalg.norm(ln.pts[-1] - ln.pts[0])) / k, 3) for ln in red_lines)
    assert lengths == [2.85, 2.85, 2.85, 3.85]


def test_door_in_a_room_wall_gets_its_width_in_red_and_swings_into_the_room():
    prj, flat, door = _l_flat()
    res, ctx = kinds.run_view(prj, ViewSpec("plan", 50))
    assert "1.00" in _dim_texts(res.drawing, RED)  # door_panel's width, by the sheets' own door swings
    wall_y = float(ctx.to_view(np.zeros((1, 3)))[0, 1])
    arcs = [p for p in res.drawing.prims if isinstance(p, Line) and p.cls == "detail" and len(p.pts) > 4]
    assert arcs and all(float(np.min(a.pts[:, 1])) > wall_y - 1.0 for a in arcs)  # into the room (north of y = 0)


def test_turned_room():
    prj = Project()
    prj.new_scene()
    room, _ = prj.add_room((0, 0), room_ops.rm.from_frame((5, 3), 30.0), angle=30.0)
    assert room.angle == pytest.approx(30.0)
    res, ctx = kinds.run_view(prj, ViewSpec("plan", 50))
    texts = {t.text: t for t in _texts(res.drawing)}
    assert room.name in texts and texts[room.name].rgb == RED
    L, W = room_sheets.room_size(room)
    assert f"{L:.2f} × {W:.2f}" in texts
    assert sorted(_dim_texts(res.drawing, RED)) == sorted([f"{L:.2f}", f"{W:.2f}"])
    inside = shapely.Polygon(ctx.to_view(np.array([(x, y, 0.0) for x, y in room.world_inside()])))
    assert inside.contains(Point(texts[room.name].pos))
    red_lines = [p for p in res.drawing.prims if isinstance(p, Line) and p.cls == "dim" and p.rgb == RED]
    assert red_lines and all(inside.buffer(0.01).contains(shapely.LineString(ln.pts)) for ln in red_lines)
    cut = shapely.union_all([r.polygon for r in ctx.cut.regions])
    k = float(np.linalg.norm(ctx.to_view(np.array([[1.0, 0, 0]])) - ctx.to_view(np.zeros((1, 3)))))
    assert cut.area / k ** 2 == pytest.approx(room_ops.rm.wall_band(room).area, rel=1e-3)
    P = kinds.chain_points(ctx)
    for corner in room.world_outline():
        assert np.min(np.linalg.norm(P - corner, axis=1)) < 1e-9


def test_dxf_layers(tmp_path):
    import ezdxf

    from postterra_sketchmapper.sheets import Sheet, dxfout

    prj, flat, _door = _l_flat()
    path = dxfout.export_dxf(prj, [Sheet(name="Plan", views=[ViewSpec("plan", 100)])], tmp_path / "rooms.dxf")
    on = {}
    for e in ezdxf.readfile(str(path)).layout("Plan"):
        on.setdefault(e.dxf.layer, []).append(e)
    words = [e for e in on.get("PT-TEXT", []) if e.dxftype() in ("TEXT", "MTEXT")]
    names = {(e.dxf.text if e.dxftype() == "TEXT" else e.text) for e in words}
    assert flat.name in names
    red = [e for e in words if (e.dxf.text if e.dxftype() == "TEXT" else e.text) == flat.name]
    assert red[0].rgb == RED
    assert on.get("PT-CUT") and on.get("PT-HATCH") and on.get("PT-DIM")
    dim_red = [e for e in on["PT-DIM"] if e.rgb == RED]
    assert dim_red  # the inside dimensions and the door width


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
