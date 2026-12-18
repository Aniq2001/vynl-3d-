"""Circle, Polygon and arcs as IngeTrazo's (ui/inge_round.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from postterra_sketchmapper import lines3d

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
    w.new_h.setValue(6.0)
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    w._in_plan = lambda x, y: False
    w._ground_point = lambda x, y: np.array([x / PX, y / PX, float(w.project.ground_z())])
    w._model_hit = lambda x, y: None
    yield w
    w._may_close = lambda: True
    w.close()


def test_circle_sides_go_down_to_three_and_arcs_use_16_pieces(win):
    assert win.circle_sides.minimum() == 3
    assert win._arc3_pieces == 16 and win._arc2_pieces == 16


def test_circle_corner_points_at_the_mouse(win):
    win.set_mode("circle")
    assert win.click_at(200, 200)  # centre (10, 10)
    win._on_mouse_move(_Mouse(200, 260), "MouseMoveEvent")  # straight up: 90 degrees
    assert win.click_at(200, 260)
    ring = np.asarray(win.project.buildings[-1].polygon.exterior.coords)[:, :2]
    angles = {round(math.degrees(math.atan2(y - 10, x - 10))) % 360 for x, y in ring}
    assert 90 in angles


def test_circle_label_is_radius_and_sides(win):
    win.set_mode("circle")
    assert win.click_at(200, 200)
    shown = {}
    orig = win._show_preview
    win._show_preview = lambda lines, at, labels, **kw: (shown.update(labels=labels), orig(lines, at, labels, **kw))
    win._on_mouse_move(_Mouse(260, 200), "MouseMoveEvent")
    assert shown["labels"] == ["R 3.00 m (24 sides)"]


def test_number_before_the_centre_is_the_sides(win):
    win.set_mode("circle")
    assert win._su_draw_typed("8")
    assert win.circle_sides.value() == 8
    win.set_mode("ngon")
    assert win._su_draw_typed("5")
    assert win.ngon_sides.value() == 5
    assert win._su_draw_typed("2")  # refused: 3 or more
    assert win.ngon_sides.value() == 5


def test_number_after_the_centre_is_still_the_radius(win):
    win.set_mode("circle")
    assert win.click_at(200, 200)
    assert win._tool_typed("4")
    x0, y0, x1, y1 = win.project.buildings[-1].polygon.bounds
    assert (x1 - x0) / 2 == pytest.approx(4.0, abs=0.05)


def test_three_point_arc_on_the_ground_leaves_an_arc(win):
    win.set_mode("arc3")
    assert win.click_at(0, 0)
    assert win.click_at(100, 100)
    assert win.click_at(200, 0)
    assert win.click_mode == "arc3"  # not handed on to the Polygon outline
    models = lines3d.line_models(win.project)
    assert len(models) == 1
    pts = lines3d.runs_of(models[0])[0][0]
    assert len(pts) == 17  # 16 pieces
    assert not win.project.buildings
