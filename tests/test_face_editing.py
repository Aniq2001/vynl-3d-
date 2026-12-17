"""Make Editable, faces and edges chosen one by one, and the tools on them in the window (ui/face_editing.py,
ui/face_select.py, ui/shape_tools.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import face_make, roofs, solid
from postterra_sketchmapper.loaders import MeshPart
from test_more_drawing import look, made, px, said, select  # noqa: F401 (made is a fixture)

RED, BLUE = (200, 30, 30), (20, 40, 210)
UP = (0, 0, 1)


@pytest.fixture
def win(made):  # noqa: F811
    from postterra_sketchmapper.project import Project

    w = made
    w._drag = None
    w.set_mode("select")
    w.project = Project()
    w.project.new_scene()
    w.hidden_ids, w.hidden_models = set(), set()
    w.edit_path = []
    w._after_model_change()
    w.selected_models = set()
    w._last_click = None
    look(w)
    return w


def box_model(prj, poly=box(0, 0, 4, 4), z0=0.0, z1=2.0, color=RED, name="Crate"):
    v, f, _ = solid.Solid.from_prism(poly, z0, z1).triangles()
    return prj._add_geo_model(name, [MeshPart(vertices=v, faces=f, color=color, name=name)], "test.obj")


def event(w, x, y):
    w.plotter.iren.interactor.SetEventInformation(int(round(x)), int(round(y)), 0, 0, "\0", 0, None)


def push(w, at, to):
    """Press Push/Pull on the point *at*, and let go at *to* (None: without moving)."""
    x, y = px(w, at)
    event(w, x, y)
    begun = w._begin_drag(x, y)
    if begun and to is not None:
        x, y = px(w, to)
        event(w, x, y)
        w._drag_update(x, y)
    if begun:
        w._end_drag()
    return begun


# ------------------------------------------------------------------------------------------------ Make Editable
def test_menu_and_commands(win):
    names = [a.text() for a in win.fe_menu.actions() if not a.isSeparator()]
    assert names[:2] == ["Make Editable", "Make into a Model"]
    assert win.fe_menu.menuAction() in win._menu_named("Tools").actions()
    win.run_command("editmodel")
    assert "Select the models" in said(win)


def test_there_and_back(win):
    prj = win.project
    m = box_model(prj)
    f = face_make.add_face(prj, face_make.Plane.of((8, 0, 0), UP), box(0, 0, 2, 2))
    win._after_model_change()
    select(win, mids=[m.id, f.id])
    win.run_command("editmodel")
    assert not prj.models and len(prj.buildings) == 2 and "2 shapes are editable" in said(win) and "1 are open" in said(win)
    assert set(win._selection()[0]) == {b.id for b in prj.buildings}
    win.run_command("editmodel")
    assert "already" in said(win)
    win.run_command("tomodel")
    assert len(prj.models) == 2 and not prj.buildings and len(win._selection()[1]) == 2
    win.undo()
    win.undo()
    assert {x.id for x in prj.models} == {m.id, f.id}


def test_push_pull_makes_a_model_editable_in_one_step(win):
    prj = win.project
    m = box_model(prj)
    win._after_model_change()
    win.set_mode("pushpull")
    steps = len(prj._undo)
    assert push(win, (2, 2, 2), (2, 2, 4))
    b = prj.buildings[0]
    assert not prj.models and b.solid.is_closed() and b.solid.bounds[1][2] == pytest.approx(4, abs=0.15)
    assert len(prj._undo) == steps + 1 and "'Crate' is an editable shape now" in said(win)
    assert win._typed_after_drag("1.5")  # exactly
    assert prj.buildings[0].solid.bounds[1][2] == pytest.approx(3.5)
    assert len(prj._undo) == steps + 1
    win.undo()
    assert [x.id for x in prj.models] == [m.id] and not prj.buildings


def test_a_press_without_a_push_changes_nothing(win):
    prj = win.project
    m = box_model(prj)
    win._after_model_change()
    win.set_mode("pushpull")
    steps = len(prj._undo)
    win._pushpull_last = None
    assert push(win, (2, 2, 2), None)
    assert [x.id for x in prj.models] == [m.id] and not prj.buildings and len(prj._undo) == steps and not prj._redo
    x, y = px(win, (2, 2, 2))
    assert win._begin_drag(x, y) and prj.buildings
    win._cancel_active_drag()
    assert [x.id for x in prj.models] == [m.id] and not prj.buildings


def test_push_pull_a_free_face_gives_a_solid(win):
    prj = win.project
    face_make.add_face(prj, face_make.Plane.of((0, 0, 0), UP), box(0, 0, 4, 4))
    win._after_model_change()
    win.set_mode("pushpull")
    assert push(win, (2, 2, 0), (2, 2, 3)) and win._typed_after_drag("2")
    b = prj.buildings[0]
    assert b.solid is None and b.area == pytest.approx(16) and b.height == pytest.approx(2)  # a plain block


def test_push_pull_says_why_not(win):
    import trimesh

    prj = win.project
    ball = trimesh.creation.icosphere(subdivisions=4, radius=2)
    m = prj._add_geo_model("Ball", [MeshPart(vertices=ball.vertices, faces=ball.faces, color=RED, name="b")], "b.obj")
    win._after_model_change()
    win.set_mode("pushpull")
    assert not push(win, (0, 0, 2), (0, 0, 4))
    assert "more than 3,000 faces" in said(win) and prj.models and not prj.buildings
    g = prj.make_group([], [m.id])
    assert g is not None
    assert not push(win, (0, 0, 2), (0, 0, 4))


# ------------------------------------------------------------------------------------------------ faces and edges
def building(prj, poly=box(0, 0, 4, 4), h=2.0):
    return prj.add_building(poly, h, base_z=0.0)


def clicks(w, p, n=1, ctrl=False, shift=False, off=(0, 0)):
    """*n* quick clicks on the point *p* (as _end_box makes them)."""
    x, y = px(w, p)
    w._fs_clicks = None
    for _ in range(n):
        w.click_at(x + off[0], y + off[1], ctrl, shift)


def faces(w):
    return sorted(w._fs_faces)


def test_one_two_and_three_clicks(win):
    prj = win.project
    b = building(prj)
    m = box_model(prj, box(8, 0, 10, 2))
    win._after_model_change()
    clicks(win, (2, 2, 2))
    assert win._selection()[0] == [b.id] and not win._fs_chosen()
    select(win)  # (its size labels are shown now, and one lies right there)
    clicks(win, (2, 2, 2), 2)
    assert len(win._fs_faces) == 1 and len(win._fs_edges) == 4 and not win._has_selection()
    assert "16.00 m²" in said(win) and {"fs_faces", "fs_rims"} <= set(win.plotter.actors)
    clicks(win, (2, 2, 2), 3)
    assert win._selection()[0] == [b.id] and not win._fs_chosen() and "fs_faces" not in win.plotter.actors
    clicks(win, (9, 1, 2), 2)
    assert faces(win)[0][0] == ("m", m.id, "model") and "4.00 m²" in said(win)
    win.escape_pressed()
    assert not win._fs_chosen()
    clicks(win, (9, 1, 2))
    assert win._selection()[1] == [m.id]


def test_a_double_click_on_a_group_still_opens_it(win):
    prj = win.project
    b, c = building(prj), building(prj, box(8, 0, 10, 2))
    g = prj.make_group([b.id, c.id], [])
    win._after_model_change()
    clicks(win, (2, 2, 2), 2)
    assert win.edit_path and not win._fs_chosen() and g is not None
    clicks(win, (2, 2, 2), 2)  # inside it: the face
    assert win.edit_path and len(win._fs_faces) == 1


@pytest.fixture
def faces_on(win):
    win._fs_act.setChecked(True)
    yield win
    win._fs_act.setChecked(False)


def test_the_switch_takes_faces_and_edges(faces_on):
    win, prj = faces_on, faces_on.project
    b = building(prj)
    win._after_model_change()
    clicks(win, (2, 2, 2))
    assert len(win._fs_faces) == 1 and not win._fs_edges
    clicks(win, (2, 0, 1), ctrl=True)
    assert len(win._fs_faces) == 2 and "2 faces · 24.00 m²" in said(win)
    clicks(win, (2, 0, 1), shift=True)
    assert len(win._fs_faces) == 1
    clicks(win, (2, 0, 2), off=(0, 2))
    assert len(win._fs_edges) == 1 and not win._fs_faces and "1 edge · 4.00 m" in said(win)
    win.run_command("growfaces")
    assert len(win._fs_edges) == 5
    clicks(win, (2, 2, 2))
    win.run_command("growfaces")
    assert len(win._fs_faces) == 5
    clicks(win, (2, 2, 2), 3)
    assert win._selection()[0] == [b.id] and not win._fs_chosen()


def test_a_box_takes_faces(faces_on):
    win, prj = faces_on, faces_on.project
    building(prj)
    box_model(prj, box(8, 0, 10, 2))
    win._after_model_change()
    ren = win.plotter.renderer
    for press, end, n in (((0, 0), (1000, 700), 12), ((1000, 700), (0, 0), 12)):
        win._drag = None
        win._end_box({"press": press, "end": end, "started": True, "ren": ren, "kind": "box"})
        assert len(win._fs_faces) == n
    x, y = px(win, (2, 2, 2))
    win._end_box({"press": (x + 3, y + 3), "end": (x - 3, y - 3), "started": True, "ren": ren, "kind": "box"})
    assert 1 <= len(win._fs_faces) <= 3 and {p[0] for p, _f in win._fs_faces} == {"b"}


def test_delete_faces(win):
    prj = win.project
    m = box_model(prj)
    win._after_model_change()
    steps = len(prj._undo)
    clicks(win, (2, 2, 2), 2)
    win.delete_selection()
    b = prj.buildings[0]
    assert not prj.models and len(b.solid.faces) == 5 and "open there now" in said(win) and len(prj._undo) == steps + 1
    select(win, bids=[b.id])
    win.run_command("closeholes")
    assert prj.buildings[0].solid.is_closed()
    win.undo()
    win.undo()
    assert [x.id for x in prj.models] == [m.id]
    # a recess whose faces are all chosen closes up
    b = building(prj, box(0, 8, 4, 12))
    prj.draw_on_face(b.id, (2, 8, 1), (0, -1, 0), [(1, 8, .5), (3, 8, .5), (3, 8, 1.5), (1, 8, 1.5)])
    prj.push_pull_face(b.id, (2, 8, 1), (0, -1, 0), -1.0)
    win._after_model_change()
    s = prj.building(b.id).solid
    part = ("b", b.id, "walls")
    inner = {(part, f) for f in range(len(s.faces)) if np.ptp(s.loop_points(f)[:, 0]) <= 2.01
             and s.loop_points(f)[:, 1].max() <= 9.01 and s.area(f) < 3}
    assert len(inner) == 5
    win._fs_set(inner)
    win.delete_selection()
    assert prj.building(b.id).solid.is_closed() and len(prj.building(b.id).solid.faces) == 6 and "closed up" in said(win)


def test_a_roof_piece_says_why_not(win):
    prj = win.project
    b = building(prj)
    prj.set_roof(b.id, roofs.RoofSpec("gable"))
    win._after_model_change()
    part = ("b", b.id, "walls")
    win._fs_set({(part, 0)})
    steps, before = len(prj._undo), prj.building(b.id)
    win.delete_selection()
    assert "has to stay closed" in said(win) and len(prj._undo) == steps and win._fs_chosen()
    assert prj.building(b.id).solid is before.solid


def drag(w, p, off):
    x, y = px(w, p)
    event(w, x, y)
    assert w._begin_drag(x, y)
    x, y = px(w, np.add(p, off))
    event(w, x, y)
    w._drag_update(x, y)
    w._end_drag()


def test_move_a_face_any_way_and_exactly(win):
    prj = win.project
    b = building(prj)
    win._after_model_change()
    clicks(win, (2, 2, 2), 2)
    win.set_mode("movebld")
    steps = len(prj._undo)
    drag(win, (2, 2, 2), (0, 0, 1.5))
    s = prj.building(b.id).solid
    assert s.bounds[1][2] == pytest.approx(3.5, abs=0.1) and len(win._fs_faces) == 1
    win._cmd_submit("2")
    assert prj.building(b.id).solid.bounds[1][2] == pytest.approx(4) and len(prj._undo) == steps + 1
    win._cmd_submit("1,0,1")
    s = prj.building(b.id).solid
    assert s.bounds[1][2] == pytest.approx(3) and s.volume() == pytest.approx(48) and s.bounds[1][0] == pytest.approx(5)
    win.run_command("movefaces 0,1,0")
    assert prj.building(b.id).solid.bounds[1][1] == pytest.approx(5) and len(prj._undo) == steps + 2
    x, y = px(win, (3, 3, 3))
    assert win._begin_drag(x, y) and win.arrow_lock("Up")
    win._drag_update(*px(win, (3, 3, 4)))
    assert np.allclose(win._drag["delta"][:2], 0) and "preview" in win.plotter.actors
    win._cancel_active_drag()
    assert len(prj._undo) == steps + 2 and win._drag is None and "preview" not in win.plotter.actors
    win.undo()
    win.undo()
    assert prj.building(b.id).solid is None


def test_push_several_at_once_and_paint_and_copy(faces_on):
    win, prj = faces_on, faces_on.project
    b = building(prj)
    m = box_model(prj, box(8, 0, 10, 2))
    win._after_model_change()
    clicks(win, (2, 2, 2))
    clicks(win, (9, 1, 2), ctrl=True)
    win.set_mode("pushpull")
    steps = len(prj._undo)
    drag(win, (2, 2, 2), (0, 0, 1))
    assert len(prj._undo) == steps + 1 and not prj.models and "2 faces pulled" in said(win)
    win._cmd_submit("1.25")
    tops = sorted(round(float(x.solid.bounds[1][2]), 4) for x in prj.buildings)
    assert tops == [3.25, 3.25] and len(win._fs_faces) == 2 and len(prj._undo) == steps + 1
    win._current_material = lambda: ("Blue", np.full((8, 8, 3), BLUE, np.uint8))
    try:
        win.set_mode("paint")
        clicks(win, (2, 2, 3.25))
    finally:
        del win._current_material
    assert "2 faces painted with Blue" in said(win)
    for x in prj.buildings:
        assert list(prj.face_texture_at(x.id, (*x.polygon.centroid.coords[0], 3.25), UP).image[0, 0]) == list(BLUE)
    win.run_command("copyfaces 0.5")
    assert len(prj.models) == 2 and sorted(x.bounds()[0][2] for x in prj.models) == pytest.approx([3.75, 3.75])
    assert len(win._selection()[1]) == 2 and b is not None and m is not None
    win.set_mode("select")
    clicks(win, (2, 0, 0), off=(0, 2))
    win.run_command("copyfaces")
    from postterra_sketchmapper import lines3d
    assert len(lines3d.line_models(prj)) == 1


# ------------------------------------------------------------------------ Push/Pull click, move, click on a model
class _At:
    def __init__(self, x, y):
        self.at = (int(round(x)), int(round(y)))

    def GetEventPosition(self):
        return self.at


def _click(w, at):
    event(w, *at)
    w._on_left_press(_At(*at), None)
    w._on_left_release(_At(*at), None)


def _move(w, at):
    event(w, *at)
    w._on_mouse_move(_At(*at), None)


def test_a_model_is_pushed_with_two_clicks(win):
    prj = win.project
    m = box_model(prj)
    win._after_model_change()
    steps = len(prj._undo)
    win.set_mode("pushpull")
    _click(win, px(win, (2, 2, 2)))
    assert win._drag_held() is not None and not prj.models
    for z in (2.5, 3.0):
        _move(win, px(win, (2, 2, z)))
    _click(win, px(win, (2, 2, 3)))
    assert win._drag is None and len(prj.buildings) == 1
    assert prj.buildings[0].solid.heights()[2] > 2.5
    assert len(prj._undo) == steps + 1
    win.undo()
    assert [x.id for x in prj.models] == [m.id] and not prj.buildings


def test_two_clicks_on_the_spot_and_esc_leave_the_model_a_model(win):
    prj = win.project
    m = box_model(prj)
    win._after_model_change()
    steps = len(prj._undo)
    win.set_mode("pushpull")
    at = px(win, (2, 2, 2))
    _click(win, at)
    win._pp_click = None  # (at once, it would be a double-click: the last distance again)
    _click(win, at)
    win._pp_click = None
    assert win._drag is None and [x.id for x in prj.models] == [m.id] and not prj.buildings
    _click(win, at)
    _move(win, px(win, (2, 2, 3)))
    win._cancel_active_drag()
    assert win._drag is None and [x.id for x in prj.models] == [m.id] and not prj.buildings
    assert len(prj._undo) == steps
