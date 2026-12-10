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
    loop = orient(MultiPoint(pts).convex_hull.buffer(6, join_style="mitre"), -1.0)  # clockwise: a window
    ring = np.asarray(loop.exterior.coords)[:-1]
    win.set_mode("lasso")
    x0, y0 = ring[0]
    assert win._begin_box_select(int(x0), int(y0), lasso=True)
    for x, y in list(ring[1:]) + [ring[0]]:
        win._box_drag_to(int(x), int(y))
    win._end_box(win._drag)
    assert set(win._selected_building_ids()) == {a.id}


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
