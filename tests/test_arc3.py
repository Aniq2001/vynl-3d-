"""SketchUp's 3 Point Arc (ui/arc3.py): the arc through three points, on the ground and on a wall."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.ui.arc3 import arc_through


# ---------------------------------------------------------------------------------------------- the arc itself
def test_the_arc_goes_through_its_three_points():
    a, t, b = (0.0, 0.0, 0.0), (5.0, 5.0, 0.0), (10.0, 0.0, 0.0)
    pts, centre, r, arrive = arc_through(a, t, b, per_turn=24)
    assert np.allclose(centre, (5, 0, 0)) and r == pytest.approx(5.0)
    assert len(pts) == 12  # half a turn of a 24-sided circle
    assert np.allclose(pts[-1], b)
    assert np.allclose(np.linalg.norm(pts - centre, axis=1), 5.0)
    assert np.all(pts[:, 1] >= -1e-9)  # the half through t, not the other half
    assert any(np.allclose(p, t) for p in pts)  # t is right at the middle corner here
    assert np.allclose(arrive, (0, -1, 0))  # it comes down into b


def test_the_long_way_round_when_the_middle_point_says_so():
    pts, centre, r, _ = arc_through((0, 0, 0), (5, -5, 0), (5, 5, 0), per_turn=24)  # a, t, b: three quarters
    assert np.allclose(centre, (5, 0, 0))
    assert len(pts) == 18
    assert np.all(np.linalg.norm(pts - centre, axis=1) == pytest.approx(5.0))
    assert min(pts[:, 0]) >= -1e-9 and max(pts[:, 0]) == pytest.approx(10.0)


def test_pieces_and_planes():
    pts, *_ = arc_through((0, 0, 0), (0, 2, 2), (0, 4, 0), pieces=7)  # standing up, in the y-z plane
    assert len(pts) == 7 and np.allclose(pts[:, 0], 0.0) and np.allclose(pts[-1], (0, 4, 0))


@pytest.mark.parametrize("pts", [((0, 0, 0), (5, 0, 0), (10, 0, 0)), ((0, 0, 0), (12, 0, 0), (10, 0, 0)),
                                 ((0, 0, 0), (0, 0, 0), (1, 1, 0)), ((0, 0, 0), (1, 1, 0), (1, 1, 0))])
def test_no_arc_on_a_straight_line(pts):
    assert arc_through(*pts) is None


# ---------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp):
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
    win.set_mode("arc3")
    return win


def test_the_tool_has_a_menu_item_and_a_command(win):
    tools = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title().replace("&", "") == "Tools")
    acts = tools.actions()
    assert win.tool_actions["arc3"] in acts
    circle = next(a for a in acts if a.text().replace("&", "") == "Circle")
    assert acts.index(win.tool_actions["arc3"]) == acts.index(circle) + 1  # Draw tools, in SketchUp's order
    win._cmd_arc3()
    assert win.click_mode == "arc3"


def test_on_the_ground_it_leaves_an_arc(ground):
    """IngeTrazo: the 3 Point Arc leaves the arc (an open curve) in 16 pieces; Line closes it into a face
    (ui/inge_round.py, ui/inge_line.py)."""
    from postterra_sketchmapper import lines3d

    win = ground
    assert win._arc3_click(0, 0) and win._arc3_click(50, 50)
    assert win.click_mode == "arc3"
    assert win._arc3_click(100, 0)
    assert win.click_mode == "arc3" and win._su_state is None  # ready for the next arc
    runs = [r for m in lines3d.line_models(win.project) for r in lines3d.runs_of(m)]
    assert len(runs) == 1
    pts = np.asarray(runs[0][0])[:, :2]
    assert len(pts) == 17 and np.allclose(pts[0], (0, 0)) and np.allclose(pts[-1], (10, 0))
    assert np.allclose(np.linalg.norm(pts - (5, 0), axis=1), 5.0)


def test_typed_pieces_and_a_typed_first_length(ground):
    win = ground
    assert win._su_keys_typed("8s")
    assert win._arc3_click(0, 0)
    win._last_mouse = (50, 0)  # the mouse to the east
    assert win._su_keys_typed("3")
    assert np.allclose(win._su_state["pts"][1], (3, 0, 0))
    assert win._arc3_click(60, 30)
    from postterra_sketchmapper import lines3d

    runs = [r for m in lines3d.line_models(win.project) for r in lines3d.runs_of(m)]
    assert win.click_mode == "arc3" and len(runs[0][0]) == 9  # the start and 8 pieces


def test_three_points_on_a_line_are_refused(ground):
    win = ground
    win._arc3_click(0, 0)
    win._arc3_click(50, 0)
    assert not win._arc3_click(100, 0)
    assert win.click_mode == "arc3" and len(win._su_state["pts"]) == 2  # click another end
    assert win._arc3_click(100, 30)
    assert win.click_mode == "arc3" and win._su_state is None  # the arc is drawn


def test_esc_starts_again(ground):
    win = ground
    win._arc3_click(0, 0)
    win.escape_pressed()
    assert win.click_mode == "arc3" and win._su_state is None


def test_the_preview_follows_the_mouse(ground):
    win = ground
    win._arc3_click(0, 0)
    assert win._arc3_move(30, 0)
    win._arc3_click(50, 50)
    assert win._arc3_move(100, 0)
    assert win.plotter.actors.get("preview") is not None


@pytest.fixture
def wall(win, monkeypatch):
    """Looking straight at the front wall of a 4 x 4 m block 3 m high: screen (x, y) is (x / 100, 0, y / 100)."""
    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change()
    s = win.project.view_solid(b.id)
    f = s.face_at((2.0, 0.0, 1.5), (0.0, -1.0, 0.0), tol=0.1)
    fd = {"bid": b.id, "solid": s, "face": f, "pos": np.array([2.0, 0.0, 1.5]), "normal": s.normal(f)}
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_face_under", lambda x, y: fd)
    monkeypatch.setattr(win, "_on_face_plane", lambda x, y, fd: np.array([x / 100.0, 0.0, y / 100.0]))
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    win.set_mode("arc3")
    return win, b.id


def _faces(win, bid):
    return len(win.project.view_solid(bid).faces)


def test_an_arc_from_edge_to_edge_splits_the_wall(wall):
    win, bid = wall
    n = _faces(win, bid)
    undo = len(win.project._undo)
    assert win._arc3_click(100, 0) and win._arc3_click(200, 150)  # from the foot of the wall, up through the middle
    assert win._arc3_click(300, 0)  # and down to its foot again: an arched door
    assert _faces(win, bid) == n + 1
    assert len(win.project._undo) == undo + 1
    assert win._su_state is None


def test_an_arc_inside_the_wall_makes_a_shape(wall):
    win, bid = wall
    n = _faces(win, bid)
    assert win._arc3_click(100, 100) and win._arc3_click(200, 200) and win._arc3_click(300, 100)
    assert _faces(win, bid) > n


def test_one_end_on_an_edge_and_one_inside_is_refused(wall):
    win, bid = wall
    n = _faces(win, bid)
    win._arc3_click(100, 0)
    win._arc3_click(200, 150)
    assert not win._arc3_click(300, 100)
    assert _faces(win, bid) == n
