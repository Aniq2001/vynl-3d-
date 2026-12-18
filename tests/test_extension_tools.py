"""The tools from SketchUp's Tools and Extensions menus, re-made in ui/extension_tools.py: they are in the window's
☰ menu (Tools, and a new Extensions menu), each picked tool takes the mouse, and the window hooks reach them."""
import pytest


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _menus(win) -> dict:
    return {a.menu().title().replace("&", ""): a.menu() for a in win.main_menu.actions() if a.menu() is not None}


def test_window_has_extension_tools_and_menu(win):
    from postterra_sketchmapper.ui.extension_tools import EXT_LABELS

    menus = _menus(win)
    assert "Extensions" in menus
    titles = list(menus)
    assert titles.index("Extensions") == titles.index("Tools") + 1
    for mode, label in EXT_LABELS.items():
        act = win.tool_actions[mode]
        assert act.text() == label
        act.trigger()
        assert win.click_mode == mode


# ---------------------------------------------------------------------------------------------- Lasso
_KEEP = []


def _renderer(position, focal=(0.0, 0.0, 0.0), size=(800, 600)):
    """A renderer of its own to judge screen positions in (see tests/test_roof_edge_and_select_move.py)."""
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    _KEEP.append(rw)
    return ren


def test_lasso_selects_what_is_inside(win):
    import numpy as np
    from shapely.geometry import MultiPoint, box
    from shapely.geometry.polygon import orient

    from postterra_sketchmapper.ui.sketchup_extras import project_to_display

    a = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win.project.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    win._after_model_change()
    ren = _renderer((12.0, -40.0, 40.0), focal=(12.0, 2.0, 0.0))  # an offscreen window has no 3D view of its own
    win._renderer_at = lambda x, y: ren
    corners = np.array([[x, y, z] for x in (0, 4) for y in (0, 4) for z in (0, 3)], float)
    pts, _front = project_to_display(ren, corners)
    loop = orient(MultiPoint(pts).convex_hull.buffer(6, join_style="mitre"), 1.0)  # anticlockwise: what it touches
    ring = np.asarray(loop.exterior.coords)[:-1]
    win.set_mode("lasso")
    x0, y0 = ring[0]
    assert win._begin_box_select(int(x0), int(y0), lasso=True)
    for x, y in list(ring[1:]) + [ring[0]]:
        win._box_drag_to(int(x), int(y))
    win._end_box(win._drag)
    assert set(win._selected_building_ids()) == {a.id}
    # a loop over half of it (IngeTrazo's): anticlockwise takes what it touches, clockwise only what is wholly inside
    (x0, y0), (x1, y1) = pts.min(axis=0) - 6, pts.max(axis=0) + 6
    half = [(x0, y0), (x0, y1), ((x0 + x1) / 2, y1), ((x0 + x1) / 2, y0)]
    for ring, want in ((half, set()), (half[::-1], {a.id})):
        win._after_model_change(select=[])
        assert win._begin_box_select(*(int(v) for v in ring[0]), lasso=True)
        for x, y in ring[1:]:
            win._box_drag_to(int(x), int(y))
        win._end_box(win._drag)
        assert set(win._selected_building_ids()) == want


# ---------------------------------------------------------------------------------------------- Tag tool, Show only
def test_tag_tool_click_puts_a_thing_on_the_current_tag(win):
    from shapely.geometry import box

    a = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win.project.add_layer("Trees")
    win.project.set_current_layer("Trees")
    assert win.tag_hit({"bid": a.id, "mid": None})
    assert win.project.building(a.id).layer == "Trees"
    win.project.set_current_layer("0")
    assert win.tag_hit({"bid": a.id, "mid": None}, take=True)  # Alt+click: take its tag
    assert win.project.current_layer == "Trees"


def test_show_only_this_material_hides_the_rest_and_unhide_all_brings_it_back(win):
    import numpy as np
    from shapely.geometry import box

    prj = win.project
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    b = prj.add_building(box(10, 0, 14, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    prj.set_surface_texture("walls", np.full((4, 4, 3), 150, np.uint8), 1.0, name="Brick", building_ids=[a.id, b.id])
    win._after_model_change()
    assert win.show_only_material("building", a.id) == 1
    assert win.hidden_ids == {c.id}
    win.unhide_all()
    assert not win.hidden_ids


# ---------------------------------------------------------------------------------------------- Flip blue, Stretch
def test_flip_along_blue_from_the_window(win):
    import numpy as np

    from postterra_sketchmapper.loaders import MeshPart

    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2]], float)
    m = win.project._add_geo_model("Tet", [MeshPart(vertices=v, faces=np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3],
                                                                               [0, 3, 2]]), name="t")], "test")
    win._after_model_change()
    win._set_selection(set(), {m.id})
    assert win.flip_selection("z")
    assert win.project.model(m.id).mirrored


def test_stretch_typed_area_on_the_selected_building(win):
    from shapely.geometry import box

    b = win.project.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    assert win.start_stretch()
    assert win._su_typed("150")
    assert abs(win.project.building(b.id).area - 150.0) < 1e-6


# ---------------------------------------------------------------------------------------------- Dimension tool
def _dimensioned(win):
    import numpy as np
    from shapely.geometry import box

    b = win.project.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("dimension")
    assert win.dimension_click_at(np.array([0.0, 0.0, 3.0]))
    assert win.dimension_click_at(np.array([10.0, 0.0, 3.0]))
    assert win.dimension_click_at(np.array([4.0, -2.0, 3.0]))
    return b


def test_three_points_make_a_dimension(win):
    import numpy as np

    b = _dimensioned(win)
    (d,) = win.project.dimensions
    assert d["owner"] == ["b", b.id] and np.allclose(d["offset"], (0, -2, 0))
    assert {"dimensions", "dimension_labels-labels"} <= set(win.plotter.actors)
    win.project.undo()
    assert win.project.dimensions == []


def test_typed_text_replaces_label(win):
    _dimensioned(win)
    assert win._su_typed("Front <>")
    assert win.project.dimensions[0]["text"] == "Front <>"
    assert win._dimension_labels() == ["Front 10.00 m"]


def test_dimensions_hide_with_the_view_switch(win):
    _dimensioned(win)
    win.show_dims_act.setChecked(False)
    assert not [k for k in win.plotter.actors if k.startswith("dimension")]
    win.show_dims_act.setChecked(True)
    assert "dimensions" in win.plotter.actors


def test_eraser_removes_a_dimension(win):
    from postterra_sketchmapper import dimensions as dm
    from postterra_sketchmapper.gui import _world_to_display

    _dimensioned(win)
    ren = _renderer((5.0, -40.0, 30.0), focal=(5.0, 0.0, 2.0))
    win._renderer_at = lambda x, y: ren
    x, y = _world_to_display(win.plotter, dm.label_point(win.project.dimensions[0]), ren)
    assert win._ext_erase_at(x + 3, y - 2)
    assert win.project.dimensions == []


# ---------------------------------------------------------------------------------------------- Pipe, Copy Along Path
def test_pipe_from_three_points_is_one_model_and_one_undo_step(win):
    import numpy as np

    prj = win.project
    win.set_mode("pipe")
    undo = len(prj._undo)
    for p in ((0, 0, 1), (5, 0, 1), (5, 5, 1)):
        assert win.path_click_at(np.array(p, float))
    assert win._ext_finish()
    (m,) = prj.models
    assert m.source == "pipe" and len(prj._undo) == undo + 1
    lo, hi = m.bounds()
    assert np.allclose(lo, (0.0, -0.05, 0.95), atol=1e-6) and np.allclose(hi, (5.05, 5.0, 1.05), atol=1e-6)
    assert win._su_typed("20cm")  # the radius typed right after remakes it
    lo, hi = prj.models[0].bounds()
    assert np.allclose(lo[2], 0.8) and len(prj.models) == 1 and len(prj._undo) == undo + 1


def test_pipe_round_a_roof_belongs_to_the_building(win):
    from shapely.geometry import box

    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("pipe")
    assert win.pipe_round_roof(b.id)
    (m,) = prj.models
    assert prj.attached == {m.id: b.id}
    prj.move_items([b.id], [], 10.0, 0.0)
    assert prj.model(m.id).bounds()[0][0] > 9.9


def _copy_along(win, path, typed, footprint=(0, 0, 2, 2), turn=True):
    import numpy as np
    from shapely.geometry import box

    prj = win.project
    b = prj.add_building(box(*footprint), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    win.set_mode("copypath")
    if not turn:
        win.copypath_toggle_turn()
    for p in path:
        assert win.path_click_at(np.array(p, float))
    assert win._ext_finish()
    assert win._su_typed(typed)
    return [x for x in prj.buildings if x.id != b.id]


def test_copy_along_path_makes_ten_copies_ending_at_the_end(win):
    copies = _copy_along(win, [(1, 1, 0), (21, 1, 0)], "10")
    assert len(copies) == 10
    xs = sorted(c.polygon.centroid.x for c in copies)
    assert abs(xs[0] - 1) < 1e-6 and abs(xs[-1] - 21) < 1e-6
    assert len(win.project._undo) >= 1


def test_copy_along_path_spacing(win):
    copies = _copy_along(win, [(1, 1, 0), (21, 1, 0)], "5m")
    assert sorted(round(c.polygon.centroid.x, 6) for c in copies) == [1, 6, 11, 16, 21]


def test_copies_turn_with_the_path_unless_tab(win):
    path = [(2, 1, 0), (12, 1, 0), (12, 11, 0)]
    copies = _copy_along(win, path, "3", footprint=(0, 0, 4, 2))
    last = max(copies, key=lambda c: c.polygon.centroid.y)
    x0, y0, x1, y1 = last.polygon.bounds
    assert abs((x1 - x0) - 2) < 1e-6 and abs((y1 - y0) - 4) < 1e-6  # turned a quarter
    win.project.new_scene()
    copies = _copy_along(win, path, "3", footprint=(0, 0, 4, 2), turn=False)
    last = max(copies, key=lambda c: c.polygon.centroid.y)
    x0, y0, x1, y1 = last.polygon.bounds
    assert abs((x1 - x0) - 4) < 1e-6  # Tab: keeps facing the same way


# ---------------------------------------------------------------------------------------------- Curtain wall, Lattice
def _block(win):
    from shapely.geometry import box

    b = win.project.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    win._after_model_change()
    return b


def test_curtain_wall_on_a_block_wall_is_attached_and_one_undo_step(win):
    prj = win.project
    b = _block(win)
    win.set_mode("curtain")
    undo = len(prj._undo)
    mid = win.curtain_on_face(b.id, (5.0, 0.0, 1.5), (0.0, -1.0, 0.0), 4, 3)
    m = prj.model(mid)
    assert [p.name for p in m.parts] == ["Frame", "Glass"]
    assert prj.attached == {mid: b.id} and len(prj._undo) == undo + 1
    lo, hi = m.bounds()
    assert hi[1] < 0 and lo[0] >= -1e-9 and hi[0] <= 10 + 1e-9  # in front of the wall, within it


def test_curtain_refuses_a_roof(win):
    b = _block(win)
    win.set_mode("curtain")
    assert win.curtain_on_face(b.id, (5.0, 3.0, 3.0), (0.0, 0.0, 1.0), 4, 3) is None
    assert win.project.models == []
    win.set_mode("lattice")
    mid = win.curtain_on_face(b.id, (5.0, 3.0, 3.0), (0.0, 0.0, 1.0), 4, 3)
    assert [p.name for p in win.project.model(mid).parts] == ["Frame"]  # a lattice goes on a roof too


def test_typed_size_after_replaces_the_last_one(win):
    prj = win.project
    b = _block(win)
    win.set_mode("curtain")
    win.curtain_on_face(b.id, (5.0, 0.0, 1.5), (0.0, -1.0, 0.0), 4, 3)
    undo = len(prj._undo)
    assert win._su_typed("2,2")
    (m,) = prj.models
    glass = next(p for p in m.parts if p.name == "Glass")
    assert len(glass.faces) == 4 * 12  # four panes, each a 12-triangle slab
    assert len(prj._undo) == undo and prj.attached == {m.id: b.id}
    assert win._su_typed("2.5m,1.5m")  # pane sizes: 10 m / 2.5 = 4 across, 3 m / 1.5 = 2 up
    glass = next(p for p in prj.models[0].parts if p.name == "Glass")
    assert len(glass.faces) == 8 * 12


# ---------------------------------------------------------------------------------------------- Solid Tools, Check solid
def test_union_of_selection_from_the_menu(win):
    from shapely.geometry import box

    prj = win.project
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({a.id, b.id}, set())
    titles = [x.text() for x in win.solid_tools_menu.actions()]
    assert titles[:5] == ["Union", "Subtract", "Intersect", "Trim", "Split"] and "Outer Shell" in titles
    win.solid_actions["union"].trigger()
    assert [x.id for x in prj.buildings] == [a.id] and prj.building(a.id).solid is not None


def test_subtract_by_two_clicks(win):
    from shapely.geometry import box

    from postterra_sketchmapper.project import _solid_of

    prj = win.project
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(3, 3, 5, 5), 4.0, base_z=0.0)
    win._after_model_change()
    win._set_selection(set(), set())
    win.run_solid_op("subtract")
    assert win.click_mode == "solid_subtract" and win._last_hint == "Click the solid that cuts (1)."
    assert win.solid_pick(("b", c.id))
    assert win._last_hint.startswith("Click the solid to cut (2)")
    assert win.solid_pick(("b", a.id))
    assert [x.id for x in prj.buildings] == [a.id] and abs(_solid_of(prj.building(a.id)).volume() - 45.0) < 1e-6


def test_solid_op_refusal_goes_to_the_status_bar(win):
    from shapely.geometry import box

    prj = win.project
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    c = prj.add_building(box(10, 0, 12, 2), 2.0, base_z=0.0)
    win._after_model_change()
    assert not win.run_solid_op("intersect", ("b", a.id), ("b", c.id))
    assert win.statusBar().currentMessage() == "The two solids do not overlap" and len(prj.buildings) == 2


def test_check_solid_shows_problem_edges_then_fix_clears_them(win):
    import numpy as np

    from postterra_sketchmapper.loaders import MeshPart

    v = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    m = win.project._add_geo_model("Open box", [MeshPart(vertices=v, faces=f[2:], color=(90, 90, 200), name="c")],
                                   "test")
    win._after_model_change()
    win._set_selection(set(), {m.id})
    r = win.check_solid()
    assert not r["closed"] and "solid_problems" in win.plotter.actors
    r = win.fix_solid()
    assert r["left"]["closed"] and "solid_problems" not in win.plotter.actors
    assert win.check_solid()["closed"]


# ---------------------------------------------------------------------------------------------- Round Corner
def test_round_corner_on_the_selection_by_typed_radius(win):
    import math

    from PySide6 import QtCore, QtGui, QtWidgets
    from shapely.geometry import box

    from postterra_sketchmapper.project import _solid_of

    prj = win.project
    a = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    b = prj.add_building(box(20, 0, 30, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({a.id, b.id}, set())
    assert win.start_round()
    msg = win.statusBar().currentMessage()
    assert "radius" in msg and "Round · Corners" in msg
    tab = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Tab, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(win.cmd_bar.edit, tab)  # Tab works while typing the radius
    assert "Cut off · Corners" in win.statusBar().currentMessage()
    win.round_tab()
    assert "Round · Roof edge" in win.statusBar().currentMessage()
    for _ in range(4):
        win.round_tab()
    assert "Round · Corners" in win.statusBar().currentMessage()
    undo = len(prj._undo)
    assert win._su_typed("1")
    assert len(prj._undo) == undo + 1
    for bid in (a.id, b.id):
        r = prj.building(bid)
        assert r.solid is None and abs(r.polygon.area - (60 - (4 - math.pi))) < 0.15
    assert "Rounded 2 buildings" in win.statusBar().currentMessage()
    win._set_selection({a.id}, set())
    win.start_round()
    win.round_tab(), win.round_tab()  # Round · Roof edge
    assert win._su_typed("5")  # too big: said, nothing changed
    assert "too big" in win.statusBar().currentMessage() and prj.building(a.id).solid is None
    assert win._su_typed("0.25")
    assert _solid_of(prj.building(a.id)).is_closed() and prj.building(a.id).solid is not None


# ---------------------------------------------------------------------------------------------- menus, Find a tool, commands
def _menu(win, title):
    return next(a.menu() for a in win.main_menu.actions()
                if a.menu() is not None and a.menu().title().replace("&", "") == title)


def _texts(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


# tools added next to their SketchUp/IngeTrazo relatives by later window parts (Batch 5, Section Box, the IngeTrazo five)
ADDED_TOOLS = {"Scale Manager…", "Fillet", "Split with Plane", "Split at the Section Plane", "Guide Point", "North",
               "Section Box", "GeoPath"}


def test_tools_menu_follows_sketchups_order(win):
    texts = _texts(_menu(win, "Tools"))
    assert texts.index("Scale Manager…") == texts.index("Scale") + 1
    assert texts.index("Guide Point") == texts.index("Measure") + 1
    assert texts.index("Fillet") == texts.index("Offset") + 1
    texts = [t for t in texts if t not in ADDED_TOOLS]
    assert texts[:21] == [
        "Select", "Lasso", "Eraser", "Paint", "Tag", "Move", "Rotate", "Scale", "Flip Along", "Push/Pull",
        "Follow Me", "Offset", "Outer Shell", "Solid Tools", "Measure", "Protractor", "Axes", "Dimension", "Text",
        "3D Text…", "Section"]
    rest = texts[21:]
    assert rest.pop(6) == "2 Point Arc"
    assert rest[:14] == ["Rectangle", "Rotated Rectangle", "Polygon", "Equal-sided Polygon", "Circle",
                        "3 Point Arc", "Arc", "Pie", "Curve", "Line", "Freehand", "Cut", "Roof", "Room"]
    assert rest[14:17] == ["Sandbox", "Place sticker", "Move sticker"]
    from postterra_sketchmapper import features

    if features.enabled("survey"):  # Survey and site tools (ui/survey_tools.py) follow the stickers
        rest = rest[:17] + [t for t in rest[17:] if t != "Survey"]
    assert rest[17] == "Auto 3D model from the scan" and rest[-1] == "List the commands"
    flip = next(a.menu() for a in _menu(win, "Tools").actions() if a.text() == "Flip Along")
    assert _texts(flip) == ["Red Direction", "Green Direction", "Blue Direction", "Flip with Planes"]


def test_no_tool_lost_when_reordering(win):
    from postterra_sketchmapper import gui

    tools = _menu(win, "Tools")
    before = [id(a) for a in tools.actions() if not a.isSeparator()]
    win.arrange_tools_menu()  # a second time changes nothing
    after = [id(a) for a in tools.actions() if not a.isSeparator()]
    assert before == after
    shown = set(after)
    for mode, *_ in gui.TOOLS:
        assert id(win.tool_actions[mode]) in shown, mode
    texts = _texts(tools)
    for text in ("Auto 3D model from the scan", "Designs… (ready buildings, stairs, doors, windows, balconies, roofs, "
                 "walls, trees)", "Khubaib says hi in new designs", "Command line (type HELP for the list)"):
        assert text in texts


def test_extensions_menu_has_our_names(win):
    ext = _menu(win, "Extensions")
    groups, cur = [], []
    for a in ext.actions():
        if a.isSeparator():
            groups.append(cur)
            cur = []
        else:
            cur.append(a.text().replace("&", ""))
    groups.append(cur)
    assert groups[:4] == [
        ["Check solid", "Fix solid"],
        ["Pipe Along Path", "Copy Along Path", "Curtain wall", "Lattice", "Round Corner", "Stretch to area"],
        ["Purge unused", "Remove all paint", "Show only this material", "Select same material", "Select same tag"],
        ["Stairs and doors (Designs…)", "Mirror", "Tilt…", "Turn the scan…", "Rotated Rectangle", "Unhide All",
         "Units (Model Info)",
         "North angle (Location on Earth…)"]]
    import re

    inside = [b for a in ext.actions() if a.menu() for b in a.menu().actions()]  # the built-in extensions too
    said = " ".join([*sum(groups, []), *(t for a in [*ext.actions(), *inside] for t in (a.text(), a.toolTip()))]).lower()
    words = f" {re.sub(r'[^a-z0-9]+', ' ', said)} "
    for name in ("fredo", "fredo6", "artisan", "1001bit", "tig", "fullmer", "curic", "eneroth", "jhs", "s4u",
                 "roundcorner", "solid inspector", "cleanup", "profile builder", "selection toys", "joint push pull",
                 "powerbar"):
        assert f" {name} " not in words, name


def test_find_a_tool_finds_the_new_tools(win):
    from postterra_sketchmapper.ui import toolfinder

    entries = toolfinder.collect(win.main_menu, [])
    for query, act in (("pipe", win.tool_actions["pipe"]), ("curtain", win.tool_actions["curtain"]),
                       ("subtract", win.solid_actions["subtract"]), ("dimension", win.tool_actions["dimension"]),
                       ("lasso", win.tool_actions["lasso"]), ("round corner", win.round_act),
                       ("check solid", win.check_solid_act)):
        assert toolfinder.rank(entries, query)[0].action is act, query


def test_new_commands_resolve(win):
    from postterra_sketchmapper import cad

    for name, word in (("lasso", "lasso"), ("tag", "tag"), ("dimension", "dimension"), ("dimension", "dim"),
                       ("pipe", "pipe"), ("copypath", "copypath"), ("copypath", "cpath"), ("curtain", "curtain"),
                       ("curtain", "cw"), ("lattice", "lattice"), ("union", "union"), ("subtract", "subtract"),
                       ("intersect", "intersect"), ("trim", "trim"), ("split", "split"), ("shell", "shell"),
                       ("checksolid", "checksolid"), ("checksolid", "cs"), ("fixsolid", "fixsolid"),
                       ("round", "round"), ("stretch", "stretch"), ("purge", "purge"), ("nopaint", "nopaint")):
        spec = cad.resolve_command(word)
        assert spec is not None and spec.name == name, word
        assert callable(getattr(win, f"_cmd_{name}")), name
    assert win.run_command("pipe") and win.click_mode == "pipe"
    assert win.run_command("dim") and win.click_mode == "dimension"


def test_round_corner_follows_a_new_selection(win):
    from shapely.geometry import box

    prj = win.project
    a = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    b = prj.add_building(box(20, 0, 30, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({a.id}, set())
    assert win.start_round()
    assert len(win.cmd_bar.prompt.text()) <= 90 and not win.cmd_bar.prompt.text().endswith("…:")
    win._su_typed("1")
    area_a = prj.building(a.id).polygon.area
    win._set_selection({b.id}, set())  # still in Round Corner: the next radius goes to what is selected now
    win._su_typed("0.5")
    assert abs(prj.building(a.id).polygon.area - area_a) < 1e-9 and prj.building(b.id).polygon.area < 60 - 0.1


# ---------------------------------------------------------------------------------------------- review fixes 12-10
def test_a_number_typed_after_another_change_is_not_for_stretch_or_round_corner(win):
    from shapely.geometry import box

    prj = win.project
    a = prj.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    b = prj.add_building(box(20, 0, 30, 10), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({a.id}, set())
    assert win.start_stretch()
    assert win._su_typed("120")
    assert abs(prj.building(a.id).area - 120.0) < 1e-6
    prj.move_items([b.id], [], 1.0, 0.0)  # something else changed (a drag of another building)
    win._after_model_change()
    win._su_typed("5")
    assert abs(prj.building(a.id).area - 120.0) < 1e-6
    win._set_selection({a.id}, set())
    assert win.start_round()
    assert win._su_typed("0.5")
    area = prj.building(a.id).area
    assert area < 120.0
    prj.move_items([b.id], [], 1.0, 0.0)
    win._after_model_change()
    win._su_typed("2")
    assert prj.building(a.id).area == area


def test_stretch_follows_the_selection_not_the_building_it_started_on(win):
    from shapely.geometry import box

    prj = win.project
    a = prj.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    b = prj.add_building(box(20, 0, 30, 10), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({a.id}, set())
    assert win.start_stretch()
    win._set_selection({b.id}, set())
    win._su_typed("50")
    assert abs(prj.building(a.id).area - 100.0) < 1e-6
    assert abs(prj.building(b.id).area - 50.0) < 1e-6


def test_dimension_and_path_points_snap_to_corners_and_edge_middles(win):
    import numpy as np
    from shapely.geometry import box

    from postterra_sketchmapper.gui import _world_to_display

    win.project.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("dimension")
    ren = _renderer((5.0, -40.0, 30.0), focal=(5.0, 0.0, 2.0))
    win._renderer_at = lambda x, y: ren
    x, y = _world_to_display(win.plotter, (10.0, 0.0, 3.0), ren)
    assert np.allclose(win._ext_snap(np.array([9.93, 0.0, 2.96]), x + 3, y - 2), (10, 0, 3))
    x, y = _world_to_display(win.plotter, (5.0, 0.0, 3.0), ren)
    assert np.allclose(win._ext_snap(np.array([5.05, 0.0, 2.98]), x + 2, y), (5, 0, 3))
    far = np.array([7.0, 0.0, 1.0])
    x, y = _world_to_display(win.plotter, far, ren)
    assert np.allclose(win._ext_snap(far, x, y), far)
    win.set_mode("pipe")  # a path drawn on open ground closes on its first point
    for p in ((30, 0, 0), (40, 0, 0), (40, 10, 0)):
        assert win.path_click_at(np.array(p, float))
    x, y = _world_to_display(win.plotter, (30.0, 0.0, 0.0), ren)
    assert np.allclose(win._ext_snap(np.array([30.04, 0.03, 0.0]), x + 2, y + 1), (30, 0, 0))


def test_copy_along_a_closed_path_puts_one_copy_on_its_start(win):
    import numpy as np
    from shapely.geometry import box

    prj = win.project
    b = prj.add_building(box(-1, -1, 1, 1), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    win.set_mode("copypath")
    for p in ((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (0, 0, 0)):
        assert win.path_click_at(np.array(p, float))
    assert win._su_typed("4")
    copies = [x for x in prj.buildings if x.id != b.id]
    centres = sorted((round(c.polygon.centroid.x, 6), round(c.polygon.centroid.y, 6)) for c in copies)
    assert centres == [(0, 0), (0, 10), (10, 0), (10, 10)]


def test_check_and_fix_of_a_big_model_run_on_a_helper_thread(win, monkeypatch):
    from postterra_sketchmapper import csg
    from postterra_sketchmapper import solid_ops as so
    from postterra_sketchmapper.loaders import MeshPart
    from postterra_sketchmapper.ui import extension_tools as et

    monkeypatch.setattr(et, "CHECK_BIG", 10)
    V, F, _uv, _t = csg.box_mesh((0, 0, 0), (1, 1, 1))
    m = win.project._add_geo_model("Box", [MeshPart(vertices=V, faces=F[1:], name="box")], "solid")
    win._after_model_change()
    win._set_selection(set(), {m.id})
    jobs = []

    def run_task(label, work, done):  # what the helper thread would do, at once
        jobs.append(label)
        done(work())

    win.synchronous = False
    monkeypatch.setattr(win, "run_task", run_task)
    win.check_solid()
    assert len(jobs) == 1 and "open edges" in win.statusBar().currentMessage()
    win.fix_solid()
    assert len(jobs) == 2 and so.check_item(win.project, "m", m.id)["closed"]
    assert "closed solid" in win.statusBar().currentMessage()
