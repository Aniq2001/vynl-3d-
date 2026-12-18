"""SketchUp's Freehand, Arc and Pie, the Outliner, Fog, Two-Point Perspective and Hidden Objects, in the window:
every button, menu item, click, typed value and key reaches them (ui/sketchup_draw_tools.py, sketchup_pro_panels.py)."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


@pytest.fixture
def ground(win, monkeypatch):
    """Clicks in a plan view: screen (x, y) is the ground point (x / 10, y / 10)."""
    monkeypatch.setattr(win, "_in_plan", lambda x, y: True)
    monkeypatch.setattr(win, "_plan_point", lambda x, y, base=None: np.array([x / 10.0, y / 10.0, 0.0]))
    return win


def _event(win, name, x, y):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(x), int(y), 0, 0)
    iren.InvokeEvent(name)


def _menu(win, *path):
    acts = win.main_menu.actions()
    for title in path:
        menu = next(a.menu() for a in acts if a.menu() and a.menu().title().replace("&", "") == title)
        acts = menu.actions()
    return [a.text().replace("&", "") for a in acts]


def _two_buildings(win):
    prj = win.project
    for x in (0, 30):
        win._create_building(box(x, 0, x + 10, 10))
    return [b.id for b in prj.buildings]


# ------------------------------------------------------------------ the drawing tools
@pytest.mark.parametrize("slug, mode", [("freehand", "freehand"), ("arc", "arc_center"), ("pie", "pie")])
def test_each_large_tool_set_button_picks_its_tool(win, slug, mode):
    from postterra_sketchmapper.ui import large_toolset as lts

    how = next(how for group in lts.LARGE_TOOL_SET for s, _label, how in group if s == slug)
    win._lts_action(slug, slug, how).trigger()
    assert win.click_mode == mode


def test_pie_by_clicks_makes_one_building_and_one_undo_takes_it_away(ground):
    win = ground
    win.set_mode("pie")
    for x, y in ((0, 0), (100, 0), (0, 100)):
        win.click_at(x, y)
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area == pytest.approx(math.pi * 100 / 4, rel=0.03)
    win.undo()
    assert not win.project.buildings


def test_pie_takes_a_typed_radius_and_angle(ground):
    win = ground
    win.set_mode("pie")
    win.click_at(0, 0)
    win._last_mouse = (50, 0)
    assert win._su_keys_typed("6")
    assert win._su_keys_typed("90")
    assert win.project.buildings[0].polygon.area == pytest.approx(math.pi * 36 / 4, rel=0.03)


def test_arc_from_its_centre_carries_on_as_an_outline(ground):
    win = ground
    win.set_mode("arc_center")
    for x, y in ((0, 0), (100, 0), (0, 100)):
        win.click_at(x, y)
    assert win.click_mode == "poly" and len(win._draw_pts) >= 5
    assert np.allclose(np.linalg.norm(np.array(win._draw_pts)[:, :2], axis=1), 10.0)


def test_freehand_is_drawn_by_a_drag(ground):
    win = ground
    win.set_mode("freehand")
    ring = [(100 + 80 * math.cos(a), 100 + 80 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)[:-1]]
    _event(win, "LeftButtonPressEvent", *ring[0])
    for p in ring[1:]:
        _event(win, "MouseMoveEvent", *p)
    _event(win, "LeftButtonReleaseEvent", *ring[-1])
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area == pytest.approx(math.pi * 64, rel=0.1)


def test_freehand_by_clicks_closes_on_enter(ground, qapp):
    win = ground
    win.set_mode("freehand")
    for x, y in ((0, 0), (100, 0), (100, 100), (0, 100)):
        _event(win, "LeftButtonPressEvent", x, y)
        _event(win, "LeftButtonReleaseEvent", x, y)
        qapp.processEvents()
    assert not win.project.buildings
    assert win.finish_polygon()
    assert win.project.buildings[0].polygon.area == pytest.approx(100.0, rel=0.02)


@pytest.mark.parametrize("mode", ["freehand", "arc_center", "pie"])
def test_esc_drops_what_is_under_way_and_stays_in_the_tool(ground, mode):
    win = ground
    win.set_mode(mode)
    if mode == "freehand":
        _event(win, "LeftButtonPressEvent", 10, 10)
    else:
        win.click_at(10, 10)
    assert win._su_state is not None
    win.escape_pressed()
    assert win._su_state is None and win._su_freehand_pts is None
    assert win.click_mode == mode and not win.project.buildings


# ------------------------------------------------------------------ hide, unhide, hidden objects
def test_hiding_from_the_outliner_and_from_the_edit_menu_share_one_history(win):
    a, b = _two_buildings(win)
    win._supro_hide_ids([a], [])
    win._set_selection({b}, set())
    win.hide_selection()
    assert win.hidden_ids == {a, b}
    win.unhide_last()
    assert win.hidden_ids == {a}
    win.unhide_last()
    assert win.hidden_ids == set()


def test_hidden_objects_menu_shows_ghosts_that_follow_hide_and_unhide(win):
    a, _b = _two_buildings(win)
    assert "Hidden Objects" in _menu(win, "View")
    win.show_hidden_act.trigger()
    assert win.show_hidden_objects() and not win._supro_ghost_actors
    win._set_selection({a}, set())
    win.hide_selection()
    win._refresh_scene_tree()
    assert win._supro_ghost_actors
    win.unhide_all()
    win._refresh_scene_tree()
    assert not win._supro_ghost_actors


# ------------------------------------------------------------------ two-point perspective
def test_two_point_perspective_levels_the_view_until_it_is_orbited(win):
    _two_buildings(win)
    assert "Two-Point Perspective" in _menu(win, "View", "Camera")
    win.two_point_act.trigger()
    cam = win._main_camera()
    assert win.is_two_point_perspective() and cam.GetFocalPoint()[2] == pytest.approx(cam.GetPosition()[2])
    win._camera_watch()
    win._camera_settled()
    assert win.is_two_point_perspective() and win.two_point_act.isChecked()
    cam.Elevation(20)
    win._camera_watch()
    win._camera_settled()
    assert not win.is_two_point_perspective() and not win.two_point_act.isChecked()


def test_parallel_projection_ends_two_point_perspective(win):
    _two_buildings(win)
    win.two_point_act.trigger()
    win.set_parallel_projection(True)
    assert not win.is_two_point_perspective() and not win.two_point_act.isChecked()


# ------------------------------------------------------------------ fog and the outliner panel
def test_fog_is_kept_with_the_project_and_goes_with_it(win, tmp_path):
    _two_buildings(win)
    win.set_fog(True, start=10, end=90)
    path = tmp_path / "fog.ptsm"
    win.project.save(path)
    win._project_opened(Project())
    assert not win.fog_settings()["enabled"]
    win._project_opened(Project.open(path))
    got = win.fog_settings()
    assert got["enabled"] and (got["start"], got["end"]) == (10, 90)


def test_the_tray_shows_the_real_outliner_and_fog_panels(win):
    from PySide6 import QtWidgets

    host = QtWidgets.QWidget()
    win._tray_outliner(QtWidgets.QVBoxLayout(host))
    _two_buildings(win)
    win._fill_outliner()
    assert win.outliner_tree.topLevelItemCount() >= 2
    host2 = QtWidgets.QWidget()
    win._tray_fog(QtWidgets.QVBoxLayout(host2))
    win._fill_fog()
    assert win.fog_enable_chk is not None


def test_the_new_tools_sit_with_the_drawing_tools_in_the_menu(win):
    names = [n for n in _menu(win, "Tools") if n != "GeoPath"]  # (GeoPath sits with the arcs: IngeTrazo's place)
    assert names.index("Freehand") == names.index("Line") + 1
    at = names.index("3 Point Arc")
    assert names[at + 1:at + 4] == ["2 Point Arc", "Arc", "Pie"]
