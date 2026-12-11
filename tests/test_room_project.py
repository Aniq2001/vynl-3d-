"""Rooms in the project (room_ops.py and the thin Project methods): save / open / undo, add_room, wall pull with its
doors and windows, the rooms' 3D walls with openings cut right through; and the Building fix: Push/Pull on a wall
takes the doors and windows in it along."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import room_ops
from postterra_sketchmapper.project import KNOWN_KEYS, Project
from postterra_sketchmapper.rooms import RoomError, find

T = 0.15


def _prj():
    prj = Project()
    prj.new_scene()
    return prj


def _door_area(key="door_panel"):
    v = ds.design(key).values()
    return Polygon(ds.opening_outline(key, v["width"], v["height"])).area


def _origin(prj, gid):
    return np.asarray(prj.group(gid).matrix, float)[:3, 3]


def _model_origin(prj, gid):
    g = prj.group(gid)
    return np.asarray(prj.model(g.models[0]).matrix, float)[:3, 3]


# --- saving and undo ---------------------------------------------------------------------------------------------


def test_rooms_save_open_and_only_when_there_are_some(tmp_path):
    assert "rooms" in KNOWN_KEYS
    prj = _prj()
    empty = tmp_path / "empty.ptsm"
    prj.save(str(empty))
    import json
    import zipfile

    with zipfile.ZipFile(empty) as z:
        doc = json.loads(z.read("project.json"))
    assert "rooms" not in doc
    room, removed = prj.add_room((0, 0), (4, 3))
    assert removed == ()
    prj.add_room((4, 0), (7, 3))
    path = tmp_path / "rooms.ptsm"
    prj.save(str(path))
    back = Project.open(str(path))
    assert back.rooms == prj.rooms
    assert "rooms" not in back.extra_doc


def test_unreadable_room_entries_are_left_out():
    good = {"id": 1, "name": "Room 1", "outline": [[0, 0], [4, 0], [4, 3], [0, 3]]}
    rooms = room_ops.rooms_from_doc([good, {"id": 2}, "junk", dict(good)])
    assert [r.id for r in rooms] == [1]
    assert room_ops.rooms_from_doc(None) == []


def test_add_room_is_one_undo_step_on_the_current_layer():
    prj = _prj()
    prj.layers.append(type(prj.layers[0])("Walls"))
    prj.current_layer = "Walls"
    n = len(prj._undo)
    room, _ = prj.add_room((0, 0), (4, 3))
    assert len(prj._undo) == n + 1 and room.layer == "Walls" and room.name == "Room 1"
    assert prj.has_unsaved_changes
    assert prj.undo() and prj.rooms == []
    assert prj.redo() and [r.id for r in prj.rooms] == [room.id]


def test_a_refused_room_changes_nothing():
    prj = _prj()
    prj.add_room((0, 0), (4, 3))
    n = len(prj._undo)
    with pytest.raises(RoomError):
        prj.add_room((1, 1), (3, 2))  # over Room 1
    assert len(prj._undo) == n and len(prj.rooms) == 1


def test_new_scene_forgets_rooms():
    prj = _prj()
    prj.add_room((0, 0), (4, 3))
    prj.new_scene()
    assert prj.rooms == []


# --- doors and windows in room walls --------------------------------------------------------------------------------


def test_place_in_room_wall_and_room_openings():
    prj = _prj()
    room, _ = prj.add_room((0, 0), (4, 3))
    g, _m = room_ops.place_in_room_wall(prj, "door_panel", room.id, 0, 2.0)
    assert np.allclose(_origin(prj, g.id), (2.0, -T / 2, ds.THRESHOLD))
    w, _m = room_ops.place_in_room_wall(prj, "window_casement", room.id, 1, 1.5)
    assert np.allclose(_origin(prj, w.id), (4 + T / 2, 1.5, 0.9))
    assert prj.room_openings(room.id) == [g.id, w.id]
    with pytest.raises(ValueError):
        room_ops.place_in_room_wall(prj, "door_panel", room.id, 0, 0.3)  # runs into the corner


def test_subtract_deletes_the_doors_in_walls_that_are_gone_in_the_same_undo_step():
    prj = _prj()
    room, _ = prj.add_room((0, 0), (6, 4))
    keep, _ = room_ops.place_in_room_wall(prj, "door_panel", room.id, 0, 1.5)  # south wall, west part: stays
    gone, _ = room_ops.place_in_room_wall(prj, "window_casement", room.id, 1, 1.0)  # east wall, south part: cut away
    label = prj.group_label(gone.id)
    n = len(prj._undo)
    changed, removed = prj.add_room((4, -1), (7, 2), "subtract")
    assert len(changed.outline) == 6 and removed == (label,)
    assert prj.group(gone.id) is None and prj.group(keep.id) is not None
    assert len(prj._undo) == n + 1
    assert prj.undo()
    assert prj.group(gone.id) is not None and len(find(prj.rooms, room.id).outline) == 4


def test_subtract_with_deletions_is_one_undo_step_with_a_full_undo_stack():
    from postterra_sketchmapper.project import UNDO_LIMIT

    prj = _prj()
    room, _ = prj.add_room((0, 0), (6, 4))
    gone, _ = room_ops.place_in_room_wall(prj, "window_casement", room.id, 1, 1.0)
    for _ in range(UNDO_LIMIT + 10):
        prj.checkpoint()
    _changed, removed = prj.add_room((4, -1), (7, 2), "subtract")
    assert len(removed) == 1 and prj.group(gone.id) is None
    assert prj.undo()
    assert prj.group(gone.id) is not None and len(find(prj.rooms, room.id).outline) == 4


def test_locked_doors_in_walls_that_are_gone_stay_and_are_not_listed():
    from postterra_sketchmapper.project import Layer

    prj = _prj()
    room, _ = prj.add_room((0, 0), (6, 4))
    g, m = room_ops.place_in_room_wall(prj, "window_casement", room.id, 1, 1.0)
    prj.layers.append(Layer("Locked", locked=True))
    m.layer = "Locked"
    _changed, removed = prj.add_room((4, -1), (7, 2), "subtract")
    assert removed == () and prj.group(g.id) is not None


# --- wall pull ------------------------------------------------------------------------------------------------------


def test_pull_moves_the_doors_in_the_pulled_wall_one_undo_step():
    prj = _prj()
    room, _ = prj.add_room((0, 0), (4, 3))
    east, _ = room_ops.place_in_room_wall(prj, "window_casement", room.id, 1, 1.5)
    south, _ = room_ops.place_in_room_wall(prj, "door_panel", room.id, 0, 2.0)
    e0, s0 = _origin(prj, east.id), _origin(prj, south.id)
    n = len(prj._undo)
    res = prj.pull_room_wall(room.id, 1, 1.0)
    assert np.allclose(res.vector, (1.0, 0.0))
    assert np.allclose(_origin(prj, east.id), e0 + (1, 0, 0))
    assert np.allclose(_model_origin(prj, east.id), e0 + (1, 0, 0))
    assert np.allclose(_origin(prj, south.id), s0)  # in a wall that only stretched
    assert len(prj._undo) == n + 1
    assert prj.undo() and np.allclose(_origin(prj, east.id), e0)


def test_a_door_in_a_shared_wall_moves_once():
    prj = _prj()
    a, _ = prj.add_room((0, 0), (4, 3))
    prj.add_room((4, 0), (7, 3))
    g, _ = room_ops.place_in_room_wall(prj, "door_panel", a.id, 1, 1.5)
    o = _origin(prj, g.id)
    res = prj.pull_room_wall(a.id, 1, 0.5)
    assert len(res.segments) == 2  # the shared wall is both rooms' wall
    assert np.allclose(_origin(prj, g.id), o + (0.5, 0, 0))


def test_drag_steps_do_not_add_up():
    prj = _prj()
    room, _ = prj.add_room((0, 0), (4, 3))
    g, _ = room_ops.place_in_room_wall(prj, "window_casement", room.id, 1, 1.5)
    o = _origin(prj, g.id)
    base = prj.room_pose()
    prj.checkpoint()
    for d in (0.3, 0.6, 1.0):
        prj.pull_room_wall(room.id, 1, d, checkpoint=False, base=base)
    assert np.allclose(_origin(prj, g.id), o + (1.0, 0, 0))
    r = find(prj.rooms, room.id)
    assert max(x for x, _y in r.world_outline()) == pytest.approx(5.0)


def test_pull_refused_when_a_door_of_a_shortened_wall_would_end_outside_it():
    prj = _prj()
    room, _ = prj.add_room((0, 0), (4, 3))
    g, _ = room_ops.place_in_room_wall(prj, "door_panel", room.id, 0, 3.0)  # south wall, near the east end
    before, o = list(prj.rooms), _origin(prj, g.id)
    n = len(prj._undo)
    with pytest.raises(RoomError, match="door or window"):
        prj.pull_room_wall(room.id, 1, -1.5)  # the south wall would end at x = 2.5, the door reaches 3.5
    assert prj.rooms == before and len(prj._undo) == n and np.allclose(_origin(prj, g.id), o)
    with pytest.raises(RoomError, match="door or window"):
        # ends at 3.6, but its inside face less the margin is at 3.425: the door (to 3.5) couldn't be cut
        prj.pull_room_wall(room.id, 1, -0.4)
    assert prj.rooms == before
    prj.pull_room_wall(room.id, 1, -0.2)  # ends at 3.8 (room for the door to 3.625)
    assert np.allclose(_origin(prj, g.id), o)
    bare = _prj()
    bare.rooms = list(prj.rooms)
    assert prj.rooms_solid().volume() == pytest.approx(bare.rooms_solid().volume() - _door_area() * T, abs=1e-4)


# --- 3D walls and floors ----------------------------------------------------------------------------------------------


def test_rooms_solid_walls_and_floor():
    prj = _prj()
    assert prj.rooms_solid() is None and prj.rooms_mesh() is None
    prj.add_room((0, 0), (4, 3))
    s = prj.rooms_solid()
    walls = (4 + T) * (3 + T) - (4 - T) * (3 - T)
    slab = (4 + T) * (3 + T) * 0.15
    assert s.volume() == pytest.approx(walls * 3.0 + slab, abs=1e-6)
    lo, hi = s.bounds
    assert lo[2] == pytest.approx(-0.15) and hi[2] == pytest.approx(3.0)
    mesh = prj.rooms_mesh()
    assert mesh.n_cells > 0


def test_shared_wall_is_built_once():
    prj = _prj()
    prj.add_room((0, 0), (4, 3))
    one = prj.rooms_solid().volume()
    prj.add_room((4, 0), (7, 3))
    both = prj.rooms_solid().volume()
    band = ((7 + T) * (3 + T) - (4 - T) * (3 - T) - (3 - T) * (3 - T)) * 3.0
    slab = (7 + T) * (3 + T) * 0.15
    assert both == pytest.approx(band + slab, abs=1e-6) and both > one


@pytest.mark.parametrize("key", ["door_panel", "window_casement", "window_arched"])
def test_openings_go_right_through_the_wall(key):
    prj = _prj()
    room, _ = prj.add_room((0, 0), (4, 3))
    plain = prj.rooms_solid().volume()
    room_ops.place_in_room_wall(prj, key, room.id, 0, 2.0)
    s = prj.rooms_solid()
    assert s.is_closed()
    assert s.volume() == pytest.approx(plain - _door_area(key) * T, abs=1e-4)
    # nothing left of the wall where the opening is: no face crosses the middle of the hole
    mid = np.array([2.0, 0.0, 1.0 if key == "door_panel" else 1.6])
    assert s.face_at(mid, (0, 1, 0), tol=0.1) is None and s.face_at(mid, (0, -1, 0), tol=0.1) is None


def test_opening_in_a_shared_wall_goes_through_both_rooms():
    prj = _prj()
    a, _ = prj.add_room((0, 0), (4, 3))
    prj.add_room((4, 0), (7, 3))
    plain = prj.rooms_solid().volume()
    room_ops.place_in_room_wall(prj, "door_panel", a.id, 1, 1.5)
    s = prj.rooms_solid()
    assert s.is_closed() and s.volume() == pytest.approx(plain - _door_area() * T, abs=1e-4)


# --- Building fix: doors and windows follow Push/Pull ----------------------------------------------------------------


def _south_edge(prj, bid) -> int:
    """The index of building *bid*'s wall facing -y (box() polygons start where they like)."""
    from postterra_sketchmapper.modeling import edge_geometry

    poly = prj.building(bid).polygon
    return next(e for e in range(len(poly.exterior.coords) - 1)
                if np.allclose(edge_geometry(poly, 0, e)[2], (0.0, -1.0)))


def _building_with_door():
    prj = _prj()
    b = prj.add_building(box(0, 0, 12, 8), 9.0)
    _b, door, _m = ds.place_in_wall(prj, "door_panel", b.id, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    _b, win, _m = ds.place_in_wall(prj, "window_casement", b.id, (12.0, 4.0, 4.0), (1.0, 0.0, 0.0))
    return prj, b.id, door.id, win.id


@pytest.mark.parametrize("d", [0.5, -0.5, -1.5])
def test_push_pull_wall_takes_its_doors_along(d):
    prj, bid, door, win = _building_with_door()
    b0 = prj.building(bid)
    v0 = b0.solid.volume()
    o, w = _origin(prj, door), _origin(prj, win)
    n = len(prj._undo)
    prj.push_pull_wall(bid, 0, _south_edge(prj, bid), d)  # the south wall, with the door
    b = prj.building(bid)
    assert np.allclose(_origin(prj, door), o + (0, -d, 0)) and np.allclose(_model_origin(prj, door), o + (0, -d, 0))
    assert np.allclose(_origin(prj, win), w)  # in another wall
    assert b.solid.is_closed()
    assert b.solid.volume() == pytest.approx(v0 + 12 * 9 * d, abs=1e-6)  # the recess kept its depth
    assert len(prj._undo) == n + 1
    assert prj.undo() and np.allclose(_origin(prj, door), o)


def test_push_pull_wall_drag_steps_do_not_add_up():
    prj, bid, door, _win = _building_with_door()
    o = _origin(prj, door)
    base = prj.building_pose([bid])
    prj.checkpoint()
    for d in (0.2, 0.4, 0.7):
        prj.push_pull_wall(bid, 0, _south_edge(prj, bid), d, checkpoint=False, base=base)
    assert np.allclose(_origin(prj, door), o + (0, -0.7, 0))


def test_push_pull_plain_block_moves_a_door_standing_in_it():
    prj = _prj()
    b = prj.add_building(box(0, 0, 12, 8), 9.0)
    # a design door group put on the wall of a plain block (no recess cut): it still follows the wall
    d = ds.design("door_panel")
    axes = np.eye(4)
    # its y axis (0, 1, 0) points into the wall: the wall faces -y
    axes[:3, 3] = (3.0, 0.0, 0.02)
    grp, _model = ds._add_component(prj, d, d.values(), ds.build("door_panel", d.values()), axes)
    assert prj.building(b.id).solid is None
    prj.push_pull_wall(b.id, 0, _south_edge(prj, b.id), 1.0)
    assert np.allclose(_origin(prj, grp.id), (3.0, -1.0, 0.02))
