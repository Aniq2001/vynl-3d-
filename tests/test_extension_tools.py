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
def test_lasso_selects_what_is_inside(win):
    import numpy as np
    from shapely.geometry import MultiPoint, box
    from shapely.geometry.polygon import orient

    from postterra_sketchmapper.ui.sketchup_extras import project_to_display

    a = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win.project.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    win._after_model_change()
    win.plotter.reset_camera()
    win.plotter.render()
    ren = win.plotter.renderer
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
