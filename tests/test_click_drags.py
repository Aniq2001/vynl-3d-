"""Move, Rotate and Push/Pull by two clicks, Ctrl copying that stays on, Rotate round a clicked centre."""
import numpy as np
import pytest
from shapely.geometry import box

from test_erase_edges import aim, box_model, px


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.osnap_on = False
    yield w
    w._may_close = lambda *a: True
    w.close()


def event(win, name, p, ctrl=0):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(round(p[0])), int(round(p[1])), ctrl, 0)
    {"LeftButtonPressEvent": win._on_left_press, "MouseMoveEvent": win._on_mouse_move,
     "LeftButtonReleaseEvent": win._on_left_release}[name](iren, name)  # past the camera: it needs a screen


def click(win, p, ctrl=0):
    event(win, "LeftButtonPressEvent", p, ctrl)
    event(win, "LeftButtonReleaseEvent", p, ctrl)
    qt_wait()


def move(win, p):
    event(win, "MouseMoveEvent", p)


def no_snap(win):
    win._snap_step = lambda: 0.0


def one(win, size=(0, 0, 10, 6), h=4.0):
    b = win.project.add_building(box(*size), h)
    win._after_model_change()
    return b


def corner(win, bid):
    return np.array(win.project.building(bid).polygon.bounds[:2])


def test_move_by_two_clicks_and_esc_puts_it_back(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -25, 30), (5, 3, 0))
    win.set_mode("movebld")
    no_snap(win)
    n, rev = len(prj._undo), prj._rev
    a, c = px(win, (5, 3, 4)), px(win, (9, 5, 4))
    click(win, a)
    assert win._drag_held() is not None and "Esc" in win.statusBar().currentMessage()
    move(win, (a[0] + 2, a[1] + 1))  # a shaky hand
    assert np.allclose(corner(win, b.id), 0)
    move(win, c)
    move(win, px(win, (8, 5, 4)))
    move(win, c)
    assert np.allclose(corner(win, b.id), (4, 2), atol=0.1)
    click(win, c)
    assert win._drag is None and len(prj._undo) == n + 1 and np.allclose(corner(win, b.id), (4, 2), atol=0.1)
    win.undo()
    assert np.allclose(corner(win, b.id), 0) and len(prj._undo) == n
    click(win, a)
    move(win, c)
    win.escape_pressed()
    assert win._drag is None and win.click_mode == "movebld" and len(prj._undo) == n and prj._rev == rev
    assert np.allclose(corner(win, b.id), 0) and len(prj._redo) == 1
    win._last_drag = None
    click(win, a)
    move(win, c)
    win.undo()  # Ctrl+Z on the way: only that
    assert np.allclose(corner(win, b.id), 0) and prj.building(b.id) is not None and len(prj._undo) == n


def test_move_typed_and_dragging_as_before(win):
    prj = win.project
    b = one(win)
    aim(win, (5, -25, 30), (5, 3, 0))
    win.set_mode("movebld")
    no_snap(win)
    n = len(prj._undo)
    a, c = px(win, (5, 3, 4)), px(win, (9, 3, 4))
    click(win, a)
    move(win, c)
    win._cmd_submit("7")
    assert win._drag is None and np.allclose(corner(win, b.id), (7, 0), atol=0.15) and len(prj._undo) == n + 1
    win._cmd_submit("3")  # another number replaces it
    assert np.allclose(corner(win, b.id), (3, 0), atol=0.1) and len(prj._undo) == n + 1
    win.undo()
    event(win, "LeftButtonPressEvent", a)
    move(win, c)
    event(win, "LeftButtonReleaseEvent", c)
    assert win._drag_held()  # IngeTrazo: letting go drops nothing (ui/inge_move.py) ...
    click(win, c)  # ... the next click does
    assert win._drag is None and np.allclose(corner(win, b.id), (4, 0), atol=0.1)
    win.undo()
    click(win, a)
    click(win, a)  # picked up and put down
    assert win._drag is None and len(prj._undo) == n and np.allclose(corner(win, b.id), 0)
    click(win, a)
    move(win, c)
    win.set_mode("select")
    assert win._drag is None and len(prj._undo) == n and np.allclose(corner(win, b.id), 0)


def test_push_pull_by_clicks_and_a_double_click_repeats(win):
    prj = win.project
    b = one(win)
    c2 = prj.add_building(box(20, 0, 30, 6), 4.0)
    win._after_model_change()
    aim(win, (15, -35, 25), (15, 3, 2))
    win.set_mode("pushpull")
    no_snap(win)
    a, t = px(win, (5, 3, 4)), px(win, (5, 3, 7))
    n = len(prj._undo)
    click(win, a)
    assert win._drag_held()
    move(win, t)
    click(win, t)
    assert win._drag is None and abs(prj.building(b.id).height - 7) < 0.1 and len(prj._undo) == n + 1
    h = prj.building(b.id).height - 4
    q = px(win, (25, 3, 4))
    win._pp_click = None
    click(win, q)
    click(win, q)  # a double click: the same again
    assert win._drag is None and abs(prj.building(c2.id).height - 4 - h) < 1e-6 and len(prj._undo) == n + 2
    click(win, px(win, (5, 3, 4 + h)))
    move(win, px(win, (5, 3, 10)))
    win._cmd_submit("9")
    assert abs(prj.building(b.id).height - 9) < 1e-6 and len(prj._undo) == n + 3


def test_copying_lasts_one_move_and_ctrl_switches_on_the_way(win):
    prj = win.project
    b = one(win, (0, 0, 2, 2))
    aim(win, (8, -20, 30), (8, 3, 0))
    win.set_mode("movebld")
    no_snap(win)
    n = len(prj._undo)
    a, c = px(win, (1, 1, 4)), px(win, (5, 1, 4))
    assert win.toggle_copy_mode()
    click(win, a)
    move(win, c)
    click(win, c)
    assert len(prj.buildings) == 2 and np.allclose(corner(win, b.id), 0) and len(prj._undo) == n + 1
    win._cmd_submit("3x")
    assert len(prj.buildings) == 4
    win.undo()
    assert not win._copy_wanted()  # IngeTrazo: Ctrl copies for one move (ui/inge_move.py)
    assert win.toggle_copy_mode() and "Move a copy: on" in win.statusBar().currentMessage()
    click(win, a)
    move(win, px(win, (1, 5, 4)))
    win._ctrl_tapped()  # off: the thing itself goes on
    assert len(prj.buildings) == 2 and win._drag_held() and corner(win, b.id)[1] > 3.5
    win._ctrl_tapped()
    assert len(prj.buildings) == 3 and np.allclose(corner(win, b.id), 0)
    move(win, px(win, (1, 6, 4)))
    win.escape_pressed()
    assert len(prj.buildings) == 2 and not win._copy_wanted() and win.click_mode == "movebld"
    win.set_mode("rotatebld")
    assert not win._copy_wanted()
    win.set_mode("movebld")
    assert not win._copy_wanted()


def test_rotate_round_a_clicked_centre(win):
    prj = win.project
    b = one(win, (0, 0, 2, 2))
    aim(win, (4, -4, 40), (4, 3, 0))
    win.set_mode("rotatebld")
    n = len(prj._undo)
    # nothing selected: it says so
    click(win, px(win, (8, 0, 0)))
    assert win._spin is None
    win._select_building(b.id)
    click(win, px(win, (6, 0, 0)))
    assert win._spin is not None and np.allclose(win._spin["pivot"], (6, 0, 0), atol=0.15)
    move(win, px(win, (9, 0, 0)))
    click(win, px(win, (9, 0, 0)))
    assert win._drag_held()
    move(win, px(win, (6, 3, 0)))
    move(win, px(win, (6, 4, 0)))
    click(win, px(win, (6, 4, 0)))
    assert win._drag is None and len(prj._undo) == n + 1
    lo = np.array(prj.building(b.id).polygon.bounds)
    assert np.allclose(lo, (4, -6, 6, -4), atol=0.3), lo  # 90 degrees round (6, 0)
    win._cmd_submit("180")
    assert np.allclose(prj.building(b.id).polygon.bounds, (10, -2, 12, 0), atol=0.3) and len(prj._undo) == n + 1
    win.undo()
    # a corner, copying, and a row of them
    win._select_building(b.id)
    win.toggle_copy_mode()
    click(win, px(win, (2, 0, 4)))
    assert win._spin is not None and np.allclose(win._spin["pivot"][:2], (2, 0), atol=1e-6)
    win._cmd_submit("90")
    assert len(prj.buildings) == 2
    win._cmd_submit("3x")
    assert len(prj.buildings) == 4
    win.undo()
    win.undo()
    assert len(prj.buildings) == 1 and len(prj._undo) == n
    win._select_building(b.id)
    click(win, px(win, (6, 0, 0)))
    win.escape_pressed()
    assert win._spin is None and win.click_mode == "rotatebld" and len(prj._undo) == n


def test_rotate_a_model_round_red_and_a_building_stays_upright(win):
    prj = win.project
    m = box_model(prj, size=(2, 2, 2))
    b = one(win, (10, 0, 12, 2))
    aim(win, (4, -20, 20), (4, 3, 0))
    from PySide6.QtCore import Qt

    win.set_mode("rotatebld")
    win._set_selection(set(), {m.id})
    win.arrow_lock(Qt.Key_Right)
    click(win, px(win, (5, 0, 0)))
    assert win._spin["axis"] == "x"
    win._cmd_submit("90")
    lo, hi = m.bounds() if prj.model(m.id) is m else prj.model(m.id).bounds()
    assert np.allclose(lo, (0, -2, 0), atol=0.3) and np.allclose(hi, (2, 0, 2), atol=0.3), (lo, hi)
    win._set_selection({b.id}, set())
    win.arrow_lock(Qt.Key_Right) if win._turn_axis_now() == "z" else None
    click(win, px(win, (5, 0, 0)))
    assert win._spin["axis"] == "z" and "upright" in win.statusBar().currentMessage()


def qt_wait():
    from PySide6 import QtWidgets

    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def test_rotate_click_on_the_thing_is_the_centre(win):
    """IngeTrazo: a click on the thing (not only on a corner) sets the centre there (ui/inge_move.py)."""
    prj = win.project
    b = one(win, (0, 0, 4, 4))
    aim(win, (2, -4, 40), (2, 3, 0))
    win.set_mode("rotatebld")
    win._select_building(b.id)
    click(win, px(win, (3.3, 1.0, 4)))  # on the roof, not a corner (nor the size label in the middle)
    assert win._spin is not None and np.allclose(win._spin["pivot"][:2], (3.3, 1.0), atol=0.2)
    win._cmd_submit("90")
    assert len(prj.buildings) == 1
