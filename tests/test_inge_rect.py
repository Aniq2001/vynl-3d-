"""Rectangle as IngeTrazo's (ui/inge_rect.py): the square cue within 4 %, its label and diagonal, and a lone typed
number setting the side the mouse was stretching."""
from __future__ import annotations

import numpy as np
import pytest

PX = 20.0  # 20 px = 1 m on the ground


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.new_h.setValue(6.0)  # blocks, so the size is easy to read
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    w._in_plan = lambda x, y: False
    w._ground_point = lambda x, y: np.array([x / PX, y / PX, float(w.project.ground_z())])
    w._model_hit = lambda x, y: None
    w.set_mode("rect")
    yield w
    w._may_close = lambda: True
    w.close()


def _move(win, x, y):
    win._on_mouse_move(_Mouse(x, y), "MouseMoveEvent")


def _size(win):
    x0, y0, x1, y1 = win.project.buildings[-1].polygon.bounds
    return x1 - x0, y1 - y0


def test_nearly_square_snaps_to_a_square_with_label_and_diagonal(win):
    assert win.click_at(0, 0)
    _move(win, 100, 97)  # 5.00 x 4.85: within 4 %
    assert win._ig_square
    assert "Square" in win._rect_label(np.array([5.0, 4.85]))
    assert "ig_rect_diag" in win.plotter.actors
    assert win.click_at(100, 97)
    assert _size(win) == pytest.approx((5.0, 5.0), abs=1e-6)  # the longer side wins
    _move(win, 50, 50)
    assert "ig_rect_diag" not in win.plotter.actors  # nothing under way


def test_not_square_beyond_four_percent(win):
    assert win.click_at(0, 0)
    _move(win, 100, 90)  # 5.0 x 4.5: 10 %
    assert not win._ig_square
    assert "Square" not in win._rect_label(np.array([5.0, 4.5]))
    assert win.click_at(100, 90)
    assert _size(win) == pytest.approx((5.0, 4.5), abs=1e-6)


def test_square_keeps_the_mouse_side(win):
    assert win.click_at(200, 200)  # (10, 10)
    assert win.click_at(100, 101)  # back and down: 5.0 x 4.95
    x0, y0, x1, y1 = win.project.buildings[-1].polygon.bounds
    assert (x0, y0, x1, y1) == pytest.approx((5.0, 5.0, 10.0, 10.0), abs=1e-6)


def test_lone_number_sets_the_side_being_stretched(win):
    assert win.click_at(0, 0)
    _move(win, 60, 40)
    _move(win, 60, 80)  # the mouse stretched the height last (width stays 3)
    assert win._ig_rect_side == "h"
    assert win._tool_typed("7")
    assert _size(win) == pytest.approx((3.0, 7.0), abs=1e-6)


def test_lone_number_width(win):
    assert win.click_at(0, 0)
    _move(win, 40, 60)
    _move(win, 90, 60)  # the width changed last (height stays 3)
    assert win._tool_typed("6")
    assert _size(win) == pytest.approx((6.0, 3.0), abs=1e-6)


def test_typed_width_height_is_exact_not_squared(win):
    assert win.click_at(0, 0)
    _move(win, 100, 100)
    assert win._tool_typed("5,4.9")
    assert _size(win) == pytest.approx((5.0, 4.9), abs=1e-6)
