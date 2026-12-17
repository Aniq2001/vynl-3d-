"""SketchUp's Polygon (equal sides, ui/ngon.py) and Back Edges (dashed lines behind the faces, ui/back_edges.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.ui import back_edges as be


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    monkeypatch.setattr(w, "_in_plan", lambda x, y: True)
    monkeypatch.setattr(w, "_ground_point", lambda x, y: np.array([x / 10.0, y / 10.0, 0.0]))
    w.snap.setCurrentIndex(w.snap.findData(0.0))
    yield w
    w._may_close = lambda: True
    w.close()


def _corners(b):
    return np.asarray(b.polygon.exterior.coords)[:-1]


# ------------------------------------------------------------------ Polygon
def test_the_large_tool_set_and_the_menu_have_it(win):
    from postterra_sketchmapper.ui import large_toolset as lts

    how = next(how for group in lts.LARGE_TOOL_SET for s, _label, how in group if s == "polygon")
    win._lts_action("polygon", "Polygon", how).trigger()
    assert win.click_mode == "ngon" and win.tool_actions["ngon"].isChecked()
    tools = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title().replace("&", "") == "Tools")
    names = [a.text() for a in tools.actions()]
    assert names.index("Equal-sided Polygon") == names.index("Polygon") + 1  # ours, corner by corner, stays
    win.set_mode("select")
    win.run_command("ngon")
    assert win.click_mode == "ngon"


def test_two_clicks_draw_a_hexagon_with_a_corner_at_the_mouse(win):
    win.set_mode("ngon")
    assert win.click_at(100, 100) and win.click_at(100, 150)
    (b,) = win.project.buildings
    c = _corners(b)
    assert len(c) == 6
    assert np.allclose(np.linalg.norm(c - (10, 10), axis=1), 5)
    assert np.linalg.norm(c - (10, 15), axis=1).min() < 1e-6  # the corner is where the second click was
    sides = np.linalg.norm(c - np.roll(c, 1, 0), axis=1)
    assert np.allclose(sides, sides[0])
    win.undo()
    assert not win.project.buildings


def test_a_typed_radius_points_at_the_mouse(win):
    win.set_mode("ngon")
    win.click_at(100, 100)
    win._sketch_mouse_move(100, 130)
    win._cmd_submit("4")
    c = _corners(win.project.buildings[0])
    assert np.linalg.norm(c - (10, 14), axis=1).min() < 1e-6


@pytest.mark.parametrize("typed, sides", [("3s", 3), ("5s", 5), ("8s", 8), ("2s", 3)])
def test_typed_sides_before_and_after(win, typed, sides):
    win.set_mode("ngon")
    win._cmd_submit(typed)
    win.click_at(100, 100)
    win.click_at(150, 100)
    assert len(_corners(win.project.buildings[0])) == sides
    undo = len(win.project._undo)
    win._cmd_submit("7s")  # right after: drawn again, the same undo step and the same corner
    (b,) = win.project.buildings
    assert len(_corners(b)) == 7 and len(win.project._undo) == undo
    assert np.linalg.norm(_corners(b) - (15, 10), axis=1).min() < 1e-6


def test_typed_sides_between_the_clicks_leave_the_last_one_alone(win):
    for mode in ("circle", "ngon"):
        win.set_mode(mode)
        win.click_at(100, 100)
        win.click_at(150, 100)
        n = len(win.project.buildings)
        before = len(_corners(win.project.buildings[-1]))
        win.click_at(400, 100)  # the next one's centre
        win._cmd_submit("9s")
        assert len(win.project.buildings) == n and len(_corners(win.project.buildings[-1])) == before
        win.click_at(450, 100)
        assert len(_corners(win.project.buildings[-1])) == 9


def test_a_polygons_sides_and_a_circles_sides_are_their_own(win):
    win.set_mode("ngon")
    win._cmd_submit("5s")
    assert win.circle_sides.value() == 24 and win.ngon_sides.value() == 5
    win.set_mode("circle")
    win._cmd_submit("36s")
    assert win.circle_sides.value() == 36 and win.ngon_sides.value() == 5


def test_esc_drops_the_centre(win):
    win.set_mode("ngon")
    win.click_at(100, 100)
    win.escape_pressed()
    assert win.click_mode == "ngon" and win._circle_center is None
    assert not win.project.buildings


# ------------------------------------------------------------------ Back Edges
def test_dashes_run_from_corner_to_corner():
    a, b = be.dash_lines(np.array([[0.0, 0, 0]]), np.array([[10.0, 0, 0]]), 1.0)
    assert a[0, 0] == 0 and b[-1, 0] == pytest.approx(10)
    on = (b - a)[:, 0]
    gap = a[1:, 0] - b[:-1, 0]
    assert np.allclose(on, on[0]) and np.allclose(gap, gap[0]) and 0.3 < gap[0] / on[0] < 1.2
    assert 8 <= len(a) <= 12


def test_a_short_edge_is_one_dash_with_room_beside_it():
    a, b = be.dash_lines(np.array([[0.0, 0, 0]]), np.array([[0.5, 0, 0]]), 1.0)
    assert len(a) == 1 and 0 < a[0, 0] < b[0, 0] < 0.5


def test_there_is_a_limit_to_the_dashes():
    P = np.zeros((1000, 3))
    Q = np.tile([1000.0, 0, 0], (1000, 1))
    a, _b = be.dash_lines(P, Q, 0.001, limit=50_000)
    assert len(a) <= 50_000


def test_nothing_gives_nothing():
    a, b = be.dash_lines(np.zeros((0, 3)), np.zeros((0, 3)), 1.0)
    assert len(a) == len(b) == 0
    a, b = be.dash_lines(np.zeros((1, 3)), np.zeros((1, 3)), 1.0)  # an edge with no length
    assert len(a) == 0


def test_k_shows_dashes_and_keeps_the_face_style(win):
    win._create_building(box(0, 0, 10, 6))
    win.set_face_style("shaded")
    win.back_edges_act.trigger()
    assert win.back_edges and win.face_style == "shaded" and win.back_edges_act.isChecked()
    assert "back_edges" in win.plotter.actors
    win.set_face_style("mono")  # another style keeps them on
    assert win.back_edges and "back_edges" in win.plotter.actors
    win.back_edges_act.trigger()
    assert not win.back_edges and "back_edges" not in win.plotter.actors and win.face_style == "mono"


def test_the_dashes_follow_what_is_shown(win):
    prj = win.project
    win._create_building(box(0, 0, 10, 6))
    win._create_building(box(30, 0, 40, 6))
    win.set_back_edges(True)
    assert win.plotter.actors["back_edges"].GetBounds()[1] == pytest.approx(40)
    win._set_selection({prj.buildings[1].id}, set())
    win.hide_selection() if hasattr(win, "hide_selection") else win.hide_selected()
    assert win.plotter.actors["back_edges"].GetBounds()[1] == pytest.approx(10)


def test_a_models_edges_are_dashed_too(win):
    win._create_building(box(0, 0, 10, 6))
    win.lathe_at((20.0, 3.0, 0.0), "column", radius=0.5, height=4.0)
    win.set_back_edges(True)
    assert win.plotter.actors["back_edges"].GetBounds()[1] > 20
    assert "style_edges" in win.plotter.actors  # and its visible edges are drawn whole


def test_the_styles_panel_has_a_tick_for_it(win):
    assert not win.style_back_edges.isChecked()
    win.style_back_edges.setChecked(True)
    assert win.back_edges and win.back_edges_act.isChecked()
    win.set_back_edges(False)
    assert not win.style_back_edges.isChecked()


def test_the_dashes_are_cut_with_the_section(win):
    win._create_building(box(0, 0, 10, 6))
    win.set_back_edges(True)
    win.set_section((5, 3, 1), (1, 0, 0))
    planes = win.plotter.actors["back_edges"].GetMapper().GetClippingPlanes()
    assert planes is not None and planes.GetNumberOfItems() == 1


def test_present_shows_no_back_edges(win, monkeypatch):
    win._create_building(box(0, 0, 10, 6))
    win.set_back_edges(True)
    monkeypatch.setattr(type(win), "is_presenting", property(lambda self: True))
    win.render_model()
    assert "back_edges" not in win.plotter.actors
