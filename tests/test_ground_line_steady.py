"""Drawing a building's outline on the ground (Polygon, or Line on open ground): the side under way follows the hand
steadily. It used to shake: with the 0.5 m snap the end was rounded to the grid before the straight-along-X/Y lock was
judged, so a side drawn nearly straight flipped between straight and a whole 0.5 m off; and at the lock's edge the
smallest wobble of the hand flipped it on and off.

The real window, its view mapped 40 px = 1 m on the ground."""
import numpy as np
import pytest

PX = 40.0


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._ground_point = lambda x, y: np.array([x / PX, y / PX, 0.0])
    w._in_plan = lambda x, y: False
    w._model_hit = lambda x, y: None
    yield w
    w._may_close = lambda: True
    w.close()


def _snap(win, step):
    win.snap.setCurrentIndex(win.snap.findData(step))
    assert win._snap_step() == step


def _end(win, x, y):
    """Where the side under way ends with the mouse at (x, y) px, as the preview and the click both place it."""
    return win._cad_xy(win._ground_point(x, y)[:2], np.array([*win._draw_pts[-1], 0.0]), (x, y))[0]


def _three_corners(win):
    win.set_mode("poly")
    for x, y in ((100, 540), (100, 100), (340, 100)):  # (2.5, 13.5), (2.5, 2.5), (8.5, 2.5) m
        assert win.click_at(x, y)
    assert np.allclose(win._draw_pts[-1], (8.5, 2.5))


def test_a_side_drawn_nearly_straight_stays_straight_with_the_snap_on(win):
    _snap(win, 0.5)
    _three_corners(win)
    for x in range(326, 355):  # the hand up to 0.35 m either side of straight, 10.5 m along (under 2°)
        end = _end(win, x, 520)
        assert np.allclose(end, (8.5, 13.0)), (x / PX, end)


def test_the_lock_does_not_flicker_at_its_edge(win):
    _snap(win, 0.0)
    _three_corners(win)
    assert np.allclose(_end(win, 344, 520), (8.5, 13.0))  # 0.1 m off straight: on the line
    # the hand drifts out past 15 px, where the line is pulled straight: it holds to 20 px, until it is clearly meant
    # to lean (it held to twice the angle: a long line hardly came free, tests/test_lines_go_free.py)
    for x in range(344, 360):
        assert np.isclose(_end(win, x, 520)[0], 8.5), x / PX
    leaning = _end(win, 400, 520)  # 1.5 m off (8 degrees): it leans, following the hand
    assert np.allclose(leaning, (10.0, 13.0))
    # coming back from a lean it locks only within 15 px again
    assert np.isclose(_end(win, 368, 520)[0], 9.2)
    assert np.isclose(_end(win, 357, 520)[0], 8.925)
    assert np.isclose(_end(win, 350, 520)[0], 8.5)


def test_a_thin_rectangle_is_not_flattened_onto_an_axis(win):
    """A rectangle's far corner is never locked level with its first one (as in SketchUp): a 15 x 1 m strip, drawn by
    going out along X first, stays a strip and does not collapse to a line."""
    _snap(win, 0.5)
    win.set_mode("rect")
    assert win.click_at(100, 100)  # (2.5, 2.5)
    for x, y in ((300, 104), (500, 108), (700, 112), (700, 140)):  # out along X, then up 1 m
        end = _end(win, x, y)
    assert np.allclose(end, (17.5, 3.5))
