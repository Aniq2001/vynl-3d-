"""The Room tool in the window (ui/roomtool.py): behind the "rooms" switch, drawing rooms by drag or click-click,
typed sizes, Alt subtract, the refused preview, labels following undo, Wall pull (Room tool and Push/Pull, typed
distance, Esc) and a door from the Designs panel in a room wall. Off-screen; the mouse goes through the window's own
press / move / release handlers, with a top-down view: pixel (x, y) looks straight down on (x / 10, y / 10) m."""
import numpy as np
import pytest
from PySide6 import QtGui

from postterra_sketchmapper import rooms as rm
from postterra_sketchmapper.ui import roomtool


def _window(monkeypatch, tmp_path, on=True):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    if on:
        monkeypatch.setenv("POSTTERRA_FEATURES", "rooms")
    else:
        monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
        from postterra_sketchmapper import features

        monkeypatch.setitem(features.DEFAULTS, "rooms", False)
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._display_ray = lambda x, y: (np.array([x / 10.0, y / 10.0, 100.0]), np.array([0.0, 0.0, -1.0]))
    w._snap_xy = lambda xy: np.asarray(xy, float)[:2]
    w._snap_step = lambda: 0.0
    w._in_plan = lambda x, y: False
    return w


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(roomtool, "alt_held", lambda: False)
    w = _window(monkeypatch, tmp_path)
    yield w
    w._may_close = lambda: True
    w.close()


class _Ev:
    def __init__(self, x, y):
        self.xy = (x, y)

    def GetEventPosition(self):
        return self.xy


def press(w, x, y):
    w._on_left_press(_Ev(x, y), None)


def move(w, x, y):
    w._on_mouse_move(_Ev(x, y), None)


def release(w, x, y):
    w._on_left_release(_Ev(x, y), None)


def drag(w, a, b):
    press(w, *a)
    move(w, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    move(w, *b)
    release(w, *b)


def click(w, x, y):
    press(w, x, y)
    release(w, x, y)


def _menus(w) -> dict:
    return {a.menu().title().replace("&", ""): a.menu() for a in w.main_menu.actions() if a.menu() is not None}


def _texts(menu) -> list:
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def _bbox(room):
    xs = [p[0] for p in room.world_outline()]
    ys = [p[1] for p in room.world_outline()]
    return (min(xs), min(ys), max(xs), max(ys))


def _room_tool(w):
    w.tool_actions["room"].trigger()
    assert w.click_mode == "room"


# ---------------------------------------------------------------------------------------------- the switch
def test_switched_off_there_is_no_room_tool(qapp, tmp_path, monkeypatch):
    w = _window(monkeypatch, tmp_path, on=False)
    try:
        assert "room" not in w.tool_actions
        assert "Room" not in _texts(_menus(w)["Tools"])
        seq = QtGui.QKeySequence("Shift+M")
        assert not any(seq in a.shortcuts() for a in w.findChildren(QtGui.QAction))
        assert w._room_wall_press(10, 10) is False
    finally:
        w._may_close = lambda: True
        w.close()


def test_switched_on_the_tool_is_in_tools_find_a_tool_and_on_shift_m(win):
    act = win.tool_actions["room"]
    assert act.shortcut() == QtGui.QKeySequence("Shift+M")
    assert "Room" in _texts(_menus(win)["Tools"])
    from postterra_sketchmapper.ui import toolfinder

    assert any(e.action is act for e in toolfinder.collect(win.main_menu, []))
    seq = QtGui.QKeySequence("Shift+M")
    owners = [a for a in win.findChildren(QtGui.QAction) if seq in a.shortcuts()]
    assert owners == [act]  # no other key is Shift+M
    _room_tool(win)


# ---------------------------------------------------------------------------------------------- drawing rooms
def test_a_drag_makes_a_room_in_one_undo_step(win):
    _room_tool(win)
    prj = win.project
    n0 = len(prj._undo)
    drag(win, (0, 0), (40, 35))
    assert len(prj.rooms) == 1 and len(prj._undo) == n0 + 1
    assert _bbox(prj.rooms[0]) == pytest.approx((0.0, 0.0, 4.0, 3.5))
    assert win.room_label_texts and win.room_label_texts[0].startswith("Room 1\n")
    assert "rooms_mesh" in win._room_names and win.room_preview is None


def test_typed_size_after_a_drag_makes_it_exact_still_one_undo_step(win):
    _room_tool(win)
    prj = win.project
    n0 = len(prj._undo)
    drag(win, (0, 0), (31, 22))
    win._cmd_submit("4,3.5")
    assert len(prj.rooms) == 1 and len(prj._undo) == n0 + 1
    name, area, size = rm.labels(prj.rooms[0])
    assert size == "4.00 × 3.50" and area == "14.00 m²"
    assert any("4.00 × 3.50" in t for t in win.room_label_texts)
    win.undo()
    assert prj.rooms == [] and win.room_label_texts == []


def test_click_click_and_a_typed_size_after_the_first_corner(win):
    _room_tool(win)
    prj = win.project
    click(win, 0, 0)
    assert prj.rooms == [] and win._room_first is not None
    move(win, 30, 30)  # the preview follows the mouse
    assert win.room_preview["ok"]
    win._cmd_submit("5,4")
    assert rm.labels(prj.rooms[0])[2] == "5.00 × 4.00"
    click(win, 100, 0)
    click(win, 130, 20)
    assert len(prj.rooms) == 2 and _bbox(prj.rooms[1]) == pytest.approx((10.0, 0.0, 13.0, 2.0))


def test_over_a_room_the_default_combines_and_alt_subtracts(win, monkeypatch):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 40))
    a0 = prj.rooms[0].area()
    drag(win, (60, 0), (30, 20))  # combine: an L (started off the walls: a press on a wall pulls it)
    assert len(prj.rooms) == 1 and len(prj.rooms[0].outline) == 6 and prj.rooms[0].area() > a0
    a1 = prj.rooms[0].area()
    monkeypatch.setattr(roomtool, "alt_held", lambda: True)
    drag(win, (20, 30), (50, 50))  # subtract: a notch
    assert len(prj.rooms) == 1 and prj.rooms[0].area() < a1
    assert "Cut out of Room 1" in win.statusBar().currentMessage()


def test_a_refused_box_is_red_with_the_reason_and_changes_nothing(win, monkeypatch):
    _room_tool(win)
    prj = win.project
    monkeypatch.setattr(roomtool, "alt_held", lambda: True)  # Subtract over bare ground
    n0 = len(prj._undo)
    press(win, 0, 0)
    move(win, 20, 20)
    move(win, 40, 40)
    assert win.room_preview["ok"] is False and win.room_preview["colour"] == roomtool.PREVIEW_BAD
    assert "notch" in win.room_preview["text"]
    release(win, 40, 40)
    assert prj.rooms == [] and len(prj._undo) == n0
    assert "Can't make that room" in win.statusBar().currentMessage()


def test_labels_follow_undo_and_redo(win):
    _room_tool(win)
    drag(win, (0, 0), (40, 30))
    drag(win, (60, 0), (90, 30))
    assert [t.split("\n")[0] for t in win.room_label_texts] == ["Room 1", "Room 2"]
    win.undo()
    assert [t.split("\n")[0] for t in win.room_label_texts] == ["Room 1"]
    win.redo()
    assert len(win.room_label_texts) == 2


def test_rooms_on_hidden_layers_are_not_drawn(win):
    _room_tool(win)
    drag(win, (0, 0), (40, 30))
    from postterra_sketchmapper.project import Layer

    win.project.layers.append(Layer("Hidden", visible=False))
    win.project.rooms = [rm.Room(**{**rm.to_dict(win.project.rooms[0]), "outline": win.project.rooms[0].outline,
                                    "origin": win.project.rooms[0].origin, "layer": "Hidden"})]
    win.render_rooms()
    assert win.room_label_texts == [] and "rooms_mesh" not in win._room_names


# ---------------------------------------------------------------------------------------------- Wall pull
def _width(prj):
    x0, _y0, x1, _y1 = _bbox(prj.rooms[0])
    return x1 - x0


def test_wall_pull_drag_typed_distance_and_one_undo_step(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    n0 = len(prj._undo)
    drag(win, (40, 15), (50, 15))  # the east wall, 1 m out
    assert _width(prj) == pytest.approx(5.0) and len(prj._undo) == n0 + 1
    win._cmd_submit("2")
    assert _width(prj) == pytest.approx(6.0) and len(prj._undo) == n0 + 1
    win.undo()
    assert _width(prj) == pytest.approx(4.0)


def test_esc_during_a_wall_pull_puts_it_back_with_no_undo_step(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    n0 = len(prj._undo)
    press(win, 40, 15)
    move(win, 45, 15)
    move(win, 55, 15)
    assert _width(prj) == pytest.approx(5.5)
    win.escape_pressed()
    assert win._drag is None and _width(prj) == pytest.approx(4.0) and len(prj._undo) == n0
    release(win, 55, 15)
    assert _width(prj) == pytest.approx(4.0) and len(prj.rooms) == 1


def test_push_pull_on_a_room_wall_pulls_it(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    win.set_mode("pushpull")
    drag(win, (20, 30), (20, 20))  # the north wall, 1 m in
    _x0, y0, _x1, y1 = _bbox(prj.rooms[0])
    assert y1 - y0 == pytest.approx(2.0)


# ---------------------------------------------------------------------------------------------- doors
def test_a_door_from_the_designs_panel_goes_through_a_room_wall(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    plain = prj.rooms_solid().volume()
    win._design_key = "door_panel"
    win.click_mode = "design"
    assert win.click_at(20, 0) is True  # the south wall's middle
    rid = prj.rooms[0].id
    assert len(prj.room_openings(rid)) == 1
    s = prj.rooms_solid()
    assert s.is_closed() and s.volume() < plain - 0.2  # the opening goes right through


# ---------------------------------------------------------------------------------------------- Round 0
def test_esc_with_only_the_first_corner_drops_it_and_stays_in_the_room_tool(win):
    _room_tool(win)
    click(win, 0, 0)
    move(win, 30, 30)
    assert win._room_first is not None and win.room_preview is not None
    win.escape_pressed()
    assert win.click_mode == "room" and win._room_first is None and win.room_preview is None
    click(win, 50, 0)  # a new first corner, not the opposite one
    assert win.project.rooms == [] and win._room_first is not None


def test_eraser_deletes_a_room_with_its_door_in_one_undo_step(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    win._design_key = "door_panel"
    win.click_mode = "design"
    assert win.click_at(20, 0) is True
    rid = prj.rooms[0].id
    assert len(prj.room_openings(rid)) == 1
    n_models, n0 = len(prj.models), len(prj._undo)
    win.set_mode("eraser")
    assert win.click_at(20, 15) is True  # the floor
    assert prj.rooms == [] and len(prj.models) < n_models and len(prj._undo) == n0 + 1
    assert win.room_label_texts == []
    win.undo()
    assert len(prj.rooms) == 1 and len(prj.room_openings(rid)) == 1


def test_eraser_keeps_a_door_in_a_wall_shared_with_another_room(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    drag(win, (80, 30), (40, 0))  # shares the wall x = 4 (started off the walls)
    assert len(prj.rooms) == 2
    from postterra_sketchmapper import room_ops

    left = prj.rooms[0]
    edge = next(i for i in range(4) if all(abs(p[0] - 4.0) < 1e-6 for p in left.wall_segment(i)))
    room_ops.place_in_room_wall(prj, "door_panel", left.id, edge, 1.5)
    win.render_model()
    n_models = len(prj.models)
    win.set_mode("eraser")
    assert win.click_at(20, 15) is True
    assert len(prj.rooms) == 1 and prj.rooms[0].id != left.id
    assert len(prj.models) == n_models and len(prj.room_openings(prj.rooms[0].id)) == 1


# ---------------------------------------------------------------------------------------------- Round 1
def test_a_typed_size_after_undo_and_another_edit_leaves_that_edit_alone(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (31, 22))
    win.undo()
    prj.add_annotation("Kitchen", [1.0, 1.0, 0.0])
    win._cmd_submit("4,3.5")
    assert prj.rooms == [] and [a["text"] for a in prj.annotations] == ["Kitchen"]


def test_a_typed_size_with_a_full_undo_stack_is_still_checked_by_identity(win):
    from postterra_sketchmapper.project import UNDO_LIMIT

    _room_tool(win)
    prj = win.project
    for _ in range(UNDO_LIMIT + 5):
        prj.checkpoint()
    drag(win, (0, 0), (31, 22))
    n = len(prj._undo)
    prj.add_annotation("Hall", [1.0, 1.0, 0.0])
    assert len(prj._undo) == n  # trimmed: the length alone can't tell
    win._cmd_submit("4,3.5")
    assert [a["text"] for a in prj.annotations] == ["Hall"] and rm.labels(prj.rooms[0])[2] != "4.00 × 3.50"


def _redo_ready(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    prj.add_annotation("Note", [1.0, 1.0, 0.0])
    win.undo()
    assert prj.can_redo
    return prj, prj.has_unsaved_changes, len(prj._undo)


def test_a_click_on_a_room_wall_keeps_redo_and_the_unsaved_mark(win):
    prj, unsaved, n = _redo_ready(win)
    click(win, 40, 15)
    assert prj.can_redo and prj.has_unsaved_changes == unsaved and len(prj._undo) == n
    win.redo()
    assert [a["text"] for a in prj.annotations] == ["Note"]


def test_esc_during_a_pull_keeps_redo_and_the_unsaved_mark(win):
    prj, unsaved, n = _redo_ready(win)
    press(win, 40, 15)
    move(win, 45, 15)
    move(win, 55, 15)
    assert _width(prj) == pytest.approx(5.5)
    win.escape_pressed()
    release(win, 55, 15)
    assert _width(prj) == pytest.approx(4.0)
    assert prj.can_redo and prj.has_unsaved_changes == unsaved and len(prj._undo) == n


def test_the_eraser_takes_a_text_label_over_a_room_before_the_room(win, monkeypatch):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    prj.add_annotation("Bed", [2.0, 1.5, 0.0])
    monkeypatch.setattr(win, "_annotation_at", lambda x, y: 0)
    win.set_mode("eraser")
    assert win.click_at(20, 15) is True
    assert prj.annotations == [] and len(prj.rooms) == 1


def test_a_label_that_fails_does_not_stop_the_rooms_drawing(win, monkeypatch):
    _room_tool(win)
    drag(win, (0, 0), (40, 30))

    def broken(room):
        raise ValueError("no inside")

    monkeypatch.setattr(rm, "labels", broken)
    win.render_rooms()
    assert "rooms_mesh" in win._room_names and win.room_label_texts == []


# ---------------------------------------------------------------------------------------------- final wave
def _on_layer(prj, name, **flags):
    from postterra_sketchmapper.project import Layer

    prj.layers.append(Layer(name, **flags))


@pytest.mark.parametrize("flag, word", [("visible", "hidden"), ("locked", "locked")])
def test_combine_and_subtract_refuse_a_room_on_a_hidden_or_locked_layer(win, monkeypatch, flag, word):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    _on_layer(prj, "L2")
    prj.rooms = [rm.Room(**{**rm.to_dict(prj.rooms[0]), "outline": prj.rooms[0].outline,
                            "origin": prj.rooms[0].origin, "layer": "L2"})]
    lay = prj.layers[-1]
    setattr(lay, flag, flag == "locked")
    before, n0 = list(prj.rooms), len(prj._undo)
    for mode in ("combine", "subtract"):
        with pytest.raises(rm.RoomError, match=f"Room 1 is on the {word} layer"):
            prj.add_room((3.0, 1.0), (6.0, 2.0), mode)
    assert prj.rooms == before and len(prj._undo) == n0
    press(win, 60, 10)
    move(win, 45, 15)
    move(win, 30, 20)  # the preview says so too, in red
    assert win.room_preview["ok"] is False and word in win.room_preview["text"]
    release(win, 30, 20)
    assert prj.rooms == before and len(prj._undo) == n0


def test_a_wall_pull_is_refused_when_a_sharing_neighbour_is_locked(win):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    drag(win, (80, 30), (40, 0))
    assert len(prj.rooms) == 2
    _on_layer(prj, "Locked", locked=True)
    right = prj.rooms[1]
    prj.rooms = [prj.rooms[0], rm.Room(**{**rm.to_dict(right), "outline": right.outline, "origin": right.origin,
                                          "layer": "Locked"})]
    left = prj.rooms[0]
    edge = next(i for i in range(4) if all(abs(p[0] - 4.0) < 1e-6 for p in left.wall_segment(i)))
    before, n0 = list(prj.rooms), len(prj._undo)
    with pytest.raises(rm.RoomError, match="Room 2 is on the locked layer"):
        prj.pull_room_wall(left.id, edge, 1.0)
    assert prj.rooms == before and len(prj._undo) == n0
    drag(win, (40, 15), (50, 15))  # in the window: refused, nothing changes, no undo step
    assert prj.rooms == before and len(prj._undo) == n0


def test_the_eraser_on_a_door_in_a_room_wall_takes_the_door_not_the_room(win, monkeypatch):
    _room_tool(win)
    prj = win.project
    drag(win, (0, 0), (40, 30))
    win._design_key = "door_panel"
    win.click_mode = "design"
    assert win.click_at(20, 0) is True
    rid = prj.rooms[0].id
    (gid,) = prj.room_openings(rid)
    mids = set(prj.group_items(gid)[1])
    win.set_mode("eraser")
    # from the south, level with the door: the door's face is 0.02 m behind the wall's outer face
    monkeypatch.setattr(win, "_display_ray", lambda x, y: (np.array([2.0, -10.0, 1.0]), np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(win, "_surface_hit", lambda x, y: (np.array([2.0, -0.055, 1.0]),
                                                           np.array([0.0, -1.0, 0.0]), False))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": None, "mid": next(iter(mids)),
                                                         "pos": np.array([2.0, -0.055, 1.0]),
                                                         "normal": np.array([0.0, -1.0, 0.0])})
    assert win.room_under(20, 0) is None
    monkeypatch.setattr(win, "_er_on_edge", lambda x, y, hit, outline=True: None)
    win.click_at(20, 0)  # the middle of the door: nothing goes
    assert len(prj.rooms) == 1 and prj.room_openings(rid) == [gid]
    monkeypatch.setattr(win, "_er_on_edge", lambda x, y, hit, outline=True: ("model", hit["mid"]))
    win.click_at(20, 0)  # an edge of it
    assert len(prj.rooms) == 1 and prj.room_openings(rid) == []


def test_a_failing_sheets_registration_never_stops_the_window_and_leaves_nothing_registered(qapp, tmp_path,
                                                                                            monkeypatch):
    from postterra_sketchmapper import room_sheets
    from postterra_sketchmapper.sheets import kinds, scene

    room_sheets.unregister()
    try:
        def broken(fn):
            raise AttributeError("register_chain_points was renamed")

        monkeypatch.setattr(kinds, "register_chain_points", broken)
        room_sheets.start()  # logs, doesn't raise
        assert room_sheets._UNREG == [] and room_sheets.geometry not in scene._SOURCES
        w = _window(monkeypatch, tmp_path)  # the window still opens, with its Room tool
        try:
            assert "room" in w.tool_actions
        finally:
            w._may_close = lambda: True
            w.close()
        assert room_sheets._UNREG == []
    finally:
        monkeypatch.undo()
        room_sheets.unregister()
        room_sheets.register()


def test_one_number_typed_first_sets_the_height_of_the_next_rooms(win):
    _room_tool(win)
    prj = win.project
    win._cmd_submit("3")
    assert "Rooms at 3.00 m" in win.statusBar().currentMessage()
    drag(win, (0, 0), (40, 30))
    drag(win, (60, 0), (90, 30))
    assert [r.base_z for r in prj.rooms] == [3.0, 3.0]
    win._cmd_submit("0")
    drag(win, (0, 50), (40, 80))
    assert prj.rooms[-1].base_z == 0.0


def test_wall_tops_are_darker_than_the_floor_from_above(win):
    _room_tool(win)
    drag(win, (0, 0), (40, 30))
    mesh = win.plotter.actors["rooms_mesh"].mapper.dataset
    rgb = np.asarray(mesh.cell_data["room_rgb"])
    centres = mesh.cell_centers().points
    dark = np.all(rgb == QtGui.QColor(roomtool.WALL_TOP_COLOUR).getRgb()[:3], axis=1)
    assert dark.any() and np.allclose(centres[dark, 2], 3.0)
    floor = np.isclose(centres[:, 2], 0.0)
    assert floor.any() and not dark[floor].any()


def test_the_eraser_on_a_room_on_a_building_roof_takes_the_room_not_the_building(win, monkeypatch):
    from shapely.geometry import box

    prj = win.project
    b = prj.add_building(box(-2, -2, 8, 6), 6.0)
    win._after_model_change()
    z = b.roof_z if hasattr(b, "roof_z") else 6.0
    room, _gone = prj.add_room((0.0, 0.0), (4.0, 3.0), "new", base_z=z)
    win.render_model()
    # the roof face under the mouse, level with the room's floor
    monkeypatch.setattr(win, "_surface_hit", lambda x, y: (np.array([x / 10.0, y / 10.0, z]),
                                                           np.array([0.0, 0.0, 1.0]), False))
    win.set_mode("eraser")
    assert win.room_under(20, 15) is not None
    assert win.click_at(20, 15) is True
    assert prj.rooms == [] and prj.building(b.id) is not None
