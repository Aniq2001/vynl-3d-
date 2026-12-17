"""A roof of its own in the real window (owner, 14 Dec: "make sure the roof can be edit height/width and can be pull
and push. dont make it stick with blocks unless user lock it with block"): a selected roof's width, length and height
labels are typed into with a click; Move, a Select drag, the arrow keys and Scale's grips work on a free roof alone;
Push/Pull on it changes the roof, not the walls; the right-click menu and Entity Info lock it to its walls.

Through the window's own handlers. The 3D view is mapped as in tests/test_scale_grips_window.py: world (X, Y, Z) is
drawn at screen (100 X + 30 Y, 100 Z + 30 Y); a mouse ray runs along (-0.3, 1, -0.3)."""
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import roof_alone
from postterra_sketchmapper.roofs import RoofSpec

D = np.array([-0.3, 1.0, -0.3]) / np.linalg.norm([-0.3, 1.0, -0.3])
SLOPE = np.array([0.0, -0.5, np.sqrt(3) / 2])  # the gable's south slope


def _screen(p):
    x, y, z = (float(c) for c in np.asarray(p, float)[:3])
    return 100 * x + 30 * y, 100 * z + 30 * y, y


def _ray(sx, sy):
    return np.array([sx / 100.0, 0.0, sy / 100.0]) - 100 * D, D


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._grip_ray = w._display_ray = _ray
    w._grip_screen = _screen
    w._label_display = lambda p: _screen(p)[:2]
    w._grip_keys = lambda: (False, False)
    w._view_at = lambda x, y: w.main_view
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    b = w.project.add_building(box(0, 0, 10, 6), 6.0)
    w.project.set_roof(b.id, RoofSpec("gable"))
    w._after_model_change()
    w.bid = b.id
    w.hit = {"bid": b.id, "mid": None, "pos": np.array([5.0, 1.5, 7.1]), "normal": SLOPE, "roof": True}
    w._model_hit = lambda x, y: w.hit  # the roof's south slope is under every press
    yield w
    w._may_close = lambda: True
    w.close()


def _roof(win):
    return win.project.building(win.bid).roof


def _walls(win):
    b = win.project.building(win.bid)
    return b.polygon.bounds, round(b.roof_z, 9)


def _span(piece, axis):
    v = piece.solid.vertices[:, axis]
    return round(float(v.min()), 6), round(float(v.max()), 6)


def _event(win, name, x, y, shift=False):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(x), int(y), 0, int(shift))
    iren.InvokeEvent(name)


def _click(win, x, y):
    _event(win, "LeftButtonPressEvent", x, y)
    _event(win, "LeftButtonReleaseEvent", x, y)
    QtWidgets.QApplication.processEvents()  # a click is handled on the next turn (gui._release_click)


def _drag(win, a, b):
    _event(win, "LeftButtonPressEvent", *a)
    _event(win, "MouseMoveEvent", (a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    _event(win, "MouseMoveEvent", *b)
    _event(win, "LeftButtonReleaseEvent", *b)
    QtWidgets.QApplication.processEvents()


def _box(win, kind):
    return next(bx for bx in win._size_boxes if bx.kind == kind)


def _on_text(win, bx):
    ax, ay = win._label_display(bx.point)
    return ax + 30, ay + 9  # on the label's text, right of where it hangs


def _off_labels(win):
    """Where the point under the mouse (win.hit) is on the screen: on no size label."""
    x, y = _screen(win.hit["pos"])[:2]
    assert win._size_box_at(x, y) is None
    return x, y


def _type(win, text):
    editor = win._size_edit[0]
    editor.setText(text)
    editor.returnPressed.emit()


# =========================================================================== 1. height and width typed
def test_a_selected_roof_shows_its_width_length_and_height_to_type(win):
    assert win.select_roof(win.bid)
    kinds = {bx.kind for bx in win._size_boxes}
    assert {"roof_width", "roof_length", "roof_height", "roof_pitch", "roof_eaves"} <= kinds
    assert _box(win, "roof_width").text == "width 6.80 m" and _box(win, "roof_length").text == "length 10.80 m"


@pytest.mark.parametrize("mode", ["select", "movebld", "scalebld"])
def test_a_click_on_the_roofs_width_types_it(win, mode):
    walls = _walls(win)
    win.set_mode(mode)
    win.select_roof(win.bid)
    _click(win, *_on_text(win, _box(win, "roof_width")))
    assert win._size_edit is not None and win._size_edit[1].kind == "roof_width"
    _type(win, "8")
    assert win._size_edit is None
    assert roof_alone.size_of(_roof(win))["width"] == pytest.approx(8.0) and _walls(win) == walls
    assert win.selected_roof == win.bid  # still the roof alone


def test_a_click_on_the_ridge_types_the_roofs_height(win):
    win.select_roof(win.bid)
    _click(win, *_on_text(win, _box(win, "roof_height")))
    assert win._size_edit[1].kind == "roof_height"
    _type(win, "3")
    assert _roof(win).spec.rise == pytest.approx(3.0)


def test_a_locked_roofs_width_says_to_unlock_it(win):
    win.project.set_roof_locked(win.bid, True)
    win.select_roof(win.bid)
    _click(win, *_on_text(win, _box(win, "roof_width")))
    _type(win, "8")
    assert win._size_edit is not None  # stays open to put right
    assert roof_alone.size_of(_roof(win))["width"] == pytest.approx(6.8)


# =========================================================================== 3. the roof alone: Move, Select drag, keys, Scale
def test_move_tool_moves_a_selected_free_roof_alone(win):
    walls, (x0, x1) = _walls(win), _span(_roof(win), 0)
    win.select_roof(win.bid)
    win.set_mode("movebld")
    a = _off_labels(win)
    steps = len(win.project._undo)
    _drag(win, a, (a[0] + 200, a[1]))
    assert _span(_roof(win), 0) == pytest.approx((x0 + 2, x1 + 2)) and _walls(win) == walls
    assert len(win.project._undo) == steps + 1 and win.selected_roof == win.bid


def test_a_select_drag_moves_a_selected_free_roof_alone(win):
    walls, (x0, x1) = _walls(win), _span(_roof(win), 0)
    win.set_mode("select")
    win.select_roof(win.bid)
    a = _off_labels(win)
    _drag(win, a, (a[0] + 200, a[1]))
    assert _span(_roof(win), 0) == pytest.approx((x0 + 2, x1 + 2)) and _walls(win) == walls


def test_a_selected_locked_roof_moves_the_whole_building(win):
    win.project.set_roof_locked(win.bid, True)
    win.select_roof(win.bid)
    win.set_mode("movebld")
    a = _off_labels(win)
    _drag(win, a, (a[0] + 200, a[1]))
    assert win.project.building(win.bid).polygon.bounds == pytest.approx((2, 0, 12, 6))


def test_ctrl_up_raises_a_selected_free_roof_alone(win):
    walls, eave = _walls(win), _roof(win).eave
    win.set_mode("select")
    win.select_roof(win.bid)
    assert win.nudge_selection(QtCore.Qt.Key.Key_Up, vertical=True)
    assert _roof(win).eave > eave and _walls(win) == walls


def test_scale_grips_sit_on_a_selected_free_roof_and_stretch_it_alone(win):
    walls = _walls(win)
    win.select_roof(win.bid)
    win.set_mode("scalebld")
    win._grip_refresh(force=True)
    lo, hi = win._grip_box[0], win._grip_box[1]
    assert lo[0] == pytest.approx(-0.4) and hi[0] == pytest.approx(10.4) and lo[2] < 6.0 < hi[2]
    key, p = next((k, p) for k, p in win._grip_list if tuple(k) == (1, 0, 0))
    sx, sy = _screen(p)[:2]
    _drag(win, (sx, sy), (sx + 100, sy))  # the roof's east face 1 m out
    assert _span(_roof(win), 0)[1] == pytest.approx(11.4, abs=0.05) and _walls(win) == walls
    assert _roof(win).parametric


# =========================================================================== 2. Push/Pull on the roof itself
def test_push_pull_up_on_a_free_roof_raises_its_ridge_not_the_walls(win):
    walls, rise = _walls(win), _roof(win).spec.rise
    win.select_roof(win.bid)
    win.set_mode("pushpull")
    a = _off_labels(win)
    steps = len(win.project._undo)
    _drag(win, a, (a[0], a[1] + 100))  # 1 m up
    assert _roof(win).spec.rise == pytest.approx(rise + 1.0, abs=1e-6) and _walls(win) == walls
    assert len(win.project._undo) == steps + 1


def test_push_pull_on_a_free_roofs_barge_board_lengthens_it_alone(win):
    walls = _walls(win)
    win.hit = {"bid": win.bid, "mid": None, "pos": np.array((10.4, 1.0, 6.69)),
               "normal": np.array([1.0, 0.0, 0.0]), "roof": True}
    win.select_roof(win.bid)
    win.set_mode("pushpull")
    a = _off_labels(win)
    _drag(win, a, (a[0] + 100, a[1]))
    assert _span(_roof(win), 0) == pytest.approx((-0.4, 11.4), abs=1e-6) and _walls(win) == walls


def test_push_pull_on_a_flush_gable_triangle_moves_the_wall_and_the_eaves_stay(win):
    win.hit = {"bid": win.bid, "mid": None, "pos": np.array((10.0, 3.0, 6.8)),
               "normal": np.array([1.0, 0.0, 0.0]), "roof": True}
    win.set_mode("pushpull")
    a = _off_labels(win)
    _drag(win, a, (a[0] + 100, a[1]))
    assert _span(_roof(win), 0) == pytest.approx((-0.4, 11.0), abs=1e-6)
    assert np.any(np.abs(_roof(win).solid.vertices[:, 0] - 10.4) < 1e-6)
    assert _walls(win)[0][2] == pytest.approx(11.0, abs=1e-6)
    assert _roof(win).spec.locked is False


def test_push_pull_on_selected_roofs_gable_triangle_lengthens_roof_alone(win):
    walls = _walls(win)
    win.select_roof(win.bid)
    win.hit = {"bid": win.bid, "mid": None, "pos": np.array((10.0, 3.0, 6.8)),
               "normal": np.array([1.0, 0.0, 0.0]), "roof": True}
    win.set_mode("pushpull")
    a = _off_labels(win)
    _drag(win, a, (a[0] + 100, a[1]))
    assert _span(_roof(win), 0) == pytest.approx((-0.4, 11.4), abs=1e-6) and _walls(win) == walls


# =========================================================================== the lock
def _lock_action(menu):
    return next(a for a in menu.actions() if a.text() == "Lock roof to walls")


def test_the_right_click_menu_locks_and_unlocks_the_roof(win):
    menu = win.view_menu_at(*_off_labels(win))
    act = _lock_action(menu)
    assert act.isCheckable() and not act.isChecked()
    act.trigger()
    assert _roof(win).spec.locked
    menu = win.view_menu_at(*_off_labels(win))
    assert _lock_action(menu).isChecked()
    _lock_action(menu).trigger()
    assert not _roof(win).spec.locked


def _entity_widgets(win, cls):
    win.open_panel("entity")
    win._fill_entity()
    out, stack = [], [win.ei_box]
    while stack:
        lay = stack.pop()
        for i in range(lay.count()):
            item = lay.itemAt(i)
            if item.widget() is not None:
                out.append(item.widget())
                out.extend(item.widget().findChildren(cls))
            elif item.layout() is not None:
                stack.append(item.layout())
    return [w for w in out if isinstance(w, cls)]


def test_entity_info_of_a_selected_roof_locks_it(win):
    win.select_roof(win.bid)
    labels = [w.text() for w in _entity_widgets(win, QtWidgets.QLabel)]
    assert "Roof" in labels
    check = next(w for w in _entity_widgets(win, QtWidgets.QCheckBox) if w.text() == "Locked to walls")
    assert not check.isChecked()
    check.click()
    assert _roof(win).spec.locked


def test_entity_info_of_a_building_with_a_roof_locks_its_roof(win):
    win._select_building(win.bid)
    check = next(w for w in _entity_widgets(win, QtWidgets.QCheckBox) if w.text() == "Roof locked to walls")
    check.click()
    assert _roof(win).spec.locked


def test_selecting_a_roof_says_its_sizes_can_be_typed_and_whether_it_is_free(win):
    said = []
    win._hint = said.append
    win.select_roof(win.bid)
    assert "click a size to type it" in said[-1] and "free of its walls" in said[-1]
    win.project.set_roof_locked(win.bid, True)
    win.select_roof(win.bid)
    assert "locked to its walls" in said[-1]
