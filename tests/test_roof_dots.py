"""The selected roof's dots and lines, dragged in the real window (the owner's video of 23 December: the ridge of a hip
roof could not be put where the photo on it has it)."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import roof_points as rp
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.sketchup_extras import project_to_display

FROM_ABOVE, FROM_THE_SIDE = (-18.0, -22.0, 62.0), (18.0, -45.0, 32.0)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.plotter.ren_win.SetSize(1400, 900)
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    b = w.project.add_building(box(0, 0, 24, 16), 6.0)
    w.project.set_roof(b.id, RoofSpec("hip"))
    w._after_model_change()
    w.bid = b.id
    _look(w, FROM_ABOVE)
    w.select_roof(b.id)
    yield w
    w._may_close = lambda: True
    w.close()


def _look(w, at, to=(12.0, 8.0, 7.0)):
    cam = w.plotter.camera
    cam.position, cam.focal_point, cam.up = at, to, (0, 0, 1)
    w.plotter.renderer.ResetCameraClippingRange()


def _roof(w):
    return w.project.building(w.bid).roof


def _ends(w):
    """The two ends of the ridge, west first."""
    return sorted(sorted(rp.handles(_roof(w))[0], key=lambda p: -p[2])[:2], key=lambda p: p[0])


def _px(w, p):
    return project_to_display(w.plotter.renderer, np.array([p], float))[0][0]


def _event(w, name, at, ctrl=0):
    iren = w.plotter.iren.interactor
    iren.SetEventInformation(int(round(at[0])), int(round(at[1])), int(ctrl), 0)
    iren.InvokeEvent(name)


def _drag(w, p, q, steps=4, release=True, ctrl=0):
    """Drag from the world point *p* to *q* (as seen on the screen)."""
    a, b = _px(w, p), _px(w, q)
    _event(w, "MouseMoveEvent", a)
    _event(w, "LeftButtonPressEvent", a, ctrl)
    for k in range(1, steps + 1):
        _event(w, "MouseMoveEvent", a + (b - a) * k / steps, ctrl)
    if release:
        _event(w, "LeftButtonReleaseEvent", b, ctrl)


def _has(w, p, tol=0.12):
    return float(np.linalg.norm(_roof(w).solid.vertices - np.asarray(p, float), axis=1).min()) < tol


def _dots(w):
    a = w.plotter.actors.get("roof_dots")
    return None if a is None else np.asarray(a.GetMapper().GetInput().points)


# ---------------------------------------------------------------------------- shown
def test_a_selected_roof_shows_a_dot_on_every_corner(win):
    assert _dots(win) is not None and len(_dots(win)) == 6
    win.clear_roof_selection()
    assert _dots(win) is None
    win.select_roof(win.bid)
    win.set_mode("movebld")
    assert len(_dots(win)) == 6
    win.set_mode("line")
    assert _dots(win) is None


def test_the_mouse_over_a_dot_or_a_line_says_it_can_be_dragged(win):
    a, b = _ends(win)
    _event(win, "MouseMoveEvent", _px(win, a))
    assert "roof_dot_hot" in win.plotter.actors and "corner" in win.statusBar().currentMessage()
    assert win.plotter.interactor.cursor().shape() == Qt.PointingHandCursor
    _event(win, "MouseMoveEvent", _px(win, (a + b) / 2))
    assert "line" in win.statusBar().currentMessage()
    _event(win, "MouseMoveEvent", _px(win, (12.0, 3.0, 8.0)))
    assert "roof_dot_hot" not in win.plotter.actors
    assert win.plotter.interactor.cursor().shape() != Qt.PointingHandCursor


# ---------------------------------------------------------------------------- dragged
@pytest.mark.parametrize("mode", ["select", "movebld"])
def test_a_ridges_end_is_put_where_the_photo_has_it(win, mode):
    """Seen from above, as on an aerial photo: it slides level, under the mouse."""
    win.set_mode(mode)
    a, b = _ends(win)
    undo = len(win.project._undo)
    _drag(win, a, a + (-2.0, 1.5, 0.0))
    assert _has(win, a + (-2.0, 1.5, 0.0)) and _has(win, b, 1e-6)
    assert _roof(win).spec.kind == "custom" and _roof(win).solid.is_closed()
    assert len(win.project._undo) == undo + 1 and win.selected_roof == win.bid
    assert float(np.abs(_dots(win) - _ends(win)[0]).sum(axis=1).min()) < 1e-3  # the dot went along
    win.project.undo()
    assert _roof(win).spec.kind == "hip"


def test_both_ends_of_a_ridge_slide_level_from_above(win):
    """The end further off is looked at less steeply: it went up instead."""
    away = np.array([1.5, 1.0, 0.0])  # straight up the screen
    for k in (0, 1):
        p = _ends(win)[k]
        _drag(win, p, p + away)
        assert _has(win, p + away)
        win.project.undo()
        win._after_model_change()


@pytest.fixture
def square(win):
    """A nearly square house, 35 x 36 m: its ridge is 1 m long, and the size labels are about there."""
    b = win.project.add_building(box(100, 0, 135, 36), 6.0)
    win.project.set_roof(b.id, RoofSpec("hip"))
    win._after_model_change()
    win.bid = b.id
    _look(win, (100, -16, 65), to=(117, 17, 7))
    win.select_roof(b.id)
    return win


@pytest.mark.parametrize("mode", ["select", "movebld"])
def test_both_ends_of_a_short_ridge_are_dragged_one_after_the_other(square, mode):
    """The second drag did nothing: the "height" label lay on the dot and took the press."""
    win = square
    win.set_mode(mode)
    south, north = sorted(sorted(rp.handles(_roof(win))[0], key=lambda p: -p[2])[:2], key=lambda p: p[1])
    for p, q in ((south, (108.5, 15.0, south[2])), (north, (122.5, 22.0, north[2]))):
        _drag(win, p, q)
        if mode == "movebld":  # (in Move it follows the mouse until the next click)
            _event(win, "LeftButtonPressEvent", _px(win, q))
            _event(win, "LeftButtonReleaseEvent", _px(win, q))
    assert _has(win, (108.5, 15.0, south[2])) and _has(win, (122.5, 22.0, north[2]))


def test_a_size_label_over_the_ridge_gives_way_to_a_drag_only(win):
    """Wherever the label is: a click on it is for typing the size."""
    a, b = _ends(win)
    label = next(s for s in win._size_boxes if s.kind == "roof_height")
    win._size_boxes = [label := label._replace(point=b.copy())]
    x, y = (int(round(v)) for v in _px(win, b))
    assert win._size_box_at(x, y) is label
    win.click_at(x, y)
    assert win._size_edit is not None and win._size_edit[1] is label
    win._close_size_box()
    _drag(win, b, b + (1.5, 1.0, 0.0))
    assert _has(win, b + (1.5, 1.0, 0.0))


@pytest.mark.parametrize("kind", ["hip", "gable", "pyramid", "mansard", "gambrel", "shed", "dutch_gable"])
def test_the_ridges_label_is_not_written_on_the_ridge(win, kind):
    """It hid the ridge in the photo, and the dots at its ends."""
    win.project.set_roof(win.bid, RoofSpec(kind))
    win._after_model_change()
    win.select_roof(win.bid)
    for _hand_made in range(2):
        for at in (FROM_ABOVE, FROM_THE_SIDE, (12.0, 7.0, 70.0)):
            _look(win, at)
            points, lines = rp.handles(_roof(win))
            boxes = [r for s, r in win._size_box_rects() if s.kind == "roof_height"]
            top = max(p[2] for p in points)
            on = [p for p in points if p[2] > top - .1]
            on += [a + t * (b - a) for a, b in lines for t in (.25, .5, .75) if min(a[2], b[2]) > top - .1]
            (x0, y0, x1, y1), = boxes
            assert not any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in (_px(win, p) for p in on)), at
        win.project.move_roof_line(win.bid, on[0], on[0], (0.0, 0.0, -0.3))
        win._after_model_change()


def test_the_ridge_goes_up_from_the_side(win):
    _look(win, FROM_THE_SIDE)
    a, b = _ends(win)
    mid = (a + b) / 2
    _drag(win, mid, mid + (0.0, 0.0, 1.5))
    assert _has(win, a + (0, 0, 1.5)) and _has(win, b + (0, 0, 1.5))
    assert "Line raised" in win.statusBar().currentMessage()


def test_a_number_typed_after_it_is_exact(win):
    a, _b = _ends(win)
    _drag(win, a, a + (-2.0, 0.0, 0.0))
    assert win._typed_after_drag("3")
    assert _has(win, a + (-3.0, 0.0, 0.0), 1e-6)


def test_an_arrow_key_holds_it_to_the_blue_axis(win):
    a, _b = _ends(win)
    _drag(win, a, a + (0.0, 0.0, 1.0), release=False)
    assert win.arrow_lock(Qt.Key_Up) and win._drag["lock"] == "z"
    _event(win, "LeftButtonReleaseEvent", _px(win, a + (0.0, 0.0, 1.0)))
    top = max(p[2] for p in _ends(win))
    assert top > a[2] + 0.7


def test_esc_or_undo_leaves_the_roof_as_it_was(win):
    was = _roof(win).solid.vertices.copy()
    a, _b = _ends(win)
    _drag(win, a, a + (-1.0, 1.0, 0.0))
    win.project.undo()
    assert np.allclose(_roof(win).solid.vertices, was)


def test_pressed_beside_the_dots_the_roof_moves_whole(win):
    lo = _roof(win).solid.vertices.min(axis=0)
    p = np.array([12.0, 3.0, 8.3])
    _drag(win, p, p + (2.0, 0.0, 0.0))
    now = _roof(win).solid.vertices.min(axis=0)
    assert now[0] - lo[0] > 1.0 and _roof(win).spec.kind == "hip"


def test_a_click_on_a_dot_changes_nothing(win):
    a, _b = _ends(win)
    undo = len(win.project._undo)
    _event(win, "LeftButtonPressEvent", _px(win, a))
    _event(win, "LeftButtonReleaseEvent", _px(win, a))
    assert len(win.project._undo) == undo and _roof(win).spec.kind == "hip"


def test_a_corner_behind_the_roof_is_not_taken_hold_of(win):
    _look(win, (12.0, -60.0, 9.0), (12.0, 8.0, 7.0))  # low from the south: the north eaves are behind it
    north = [p for p in rp.handles(_roof(win))[0] if p[1] > 15 and p[2] < 7]
    b = win.project.building(win.bid)
    assert len(north) == 2 and not any(win._roof_dot_seen(b, p) for p in north)
    assert all(win._roof_dot_seen(b, p) for p in rp.handles(_roof(win))[0] if p[1] < 1)


def test_a_locked_layers_roof_has_no_dots(win):
    win.project.locked_items = lambda: ({win.bid}, set())
    win.render_outlines()
    assert _dots(win) is None and win._roof_dot_at(*_px(win, _ends(win)[0])) is None


def test_a_place_it_cannot_go_to_keeps_the_last_good_one(win):
    _look(win, FROM_THE_SIDE)
    a, _b = _ends(win)
    _drag(win, a, a + (0.0, 0.0, -9.0), steps=9, release=False)
    assert "lower than the top of its walls" in win.statusBar().currentMessage()
    assert _roof(win).solid.is_closed() and _roof(win).solid.volume() > 0
    _event(win, "LeftButtonReleaseEvent", _px(win, a + (0.0, 0.0, -9.0)))
    assert _roof(win).solid.is_closed()


@pytest.mark.parametrize("kind", ["flat", "shed", "gable", "pyramid", "mansard", "gambrel", "butterfly", "sawtooth",
                                  "dutch_gable", "multi_tier"])
def test_every_type_of_roof_has_a_corner_that_is_dragged(win, kind):
    win.project.set_roof(win.bid, RoofSpec(kind))
    win._after_model_change()
    win.select_roof(win.bid)
    b = win.project.building(win.bid)
    p = next(p for p in sorted(rp.handles(b.roof)[0], key=lambda p: -p[2])
             if win._roof_dot_seen(b, p) and win._size_box_at(*_px(win, p)) is None)
    _drag(win, p, p + (0.0, 0.8, 0.0) if p[1] < 8 else p - (0.0, 0.8, 0.0), release=False)
    assert win._drag["kind"] == "edge" and win._drag["roof"]
    _event(win, "LeftButtonReleaseEvent", _px(win, p))
    assert _roof(win).spec.kind == "custom" and _roof(win).solid.is_closed()


def test_fold_and_pull_in_the_roof_tool_moves_a_mansards_ridge(win):
    """It matched corners from above only, and took the wrong one where a steep slope meets a low one."""
    win.project.set_roof(win.bid, RoofSpec("mansard"))
    win._after_model_change()
    piece = _roof(win)
    a, b = _ends(win)
    d = {"bid": win.bid, "mode": "edge", "a": a, "b": b, "anchor": (a + b) / 2, "base_piece": piece, "x0": 0.0,
         "y0": 0.0, "base": win.project.building_pose([win.bid]), "axis": "z", "dir": np.array([0.0, 0.0, 1.0]),
         "dz": 0.0, "dxy": (0.0, 0.0), "dist": 0.0, "piece": None}
    win.set_mode("roof")
    win._roof_autofold = d
    up = _px(win, d["anchor"] + (0, 0, 1.0)) - _px(win, d["anchor"])
    assert win._roof_autofold_move(*up) and d["piece"] is not None
    assert win._roof_autofold_release(*up)
    assert _has(win, a + (0, 0, d["dz"]), 1e-6) and d["dz"] > 0.5
