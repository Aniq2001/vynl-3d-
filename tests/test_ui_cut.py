"""The Cut tool's drawing (ui/cuttools.py): the shape chips, Tab, and drawing a square, circle, curve or free shape on
a wall with clicks, typed sizes and a pencil stroke. A stand-in window maps screen pixels onto the south wall:
(x, y) px -> (x / 100, 0, y / 100) m."""
import math

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from shapely.geometry import Polygon, box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import Solid
from postterra_sketchmapper.ui.cuttools import CUT_SHAPES, CutTools


class _Plotter:
    def __init__(self):
        self.actors = {}

    def remove_actor(self, name, render=False):
        self.actors.pop(name, None)

    def render(self):
        pass


class Host(CutTools, QtWidgets.QWidget):
    """What CutTools uses of the main window."""

    def __init__(self, prj):
        QtWidgets.QWidget.__init__(self)
        self.resize(800, 600)
        self.project = prj
        self.click_mode = "select"
        self.is_presenting = False
        self.plotter = _Plotter()
        self.hints = []
        b = prj.buildings[0]
        self.solid = Solid.from_prism(b.polygon, b.base_z, b.roof_z)
        self.bid = b.id
        self.on_wall = True
        self._init_cut_tools()

    def set_mode(self, mode):
        self.click_mode = mode
        self._cut_mode_changed(mode)

    def _hint(self, text):
        self.hints.append(text)

    def _snap_step(self):
        return 0.0

    def free_view_rect(self):
        return QtCore.QRect(0, 0, 800, 600)

    @staticmethod
    def _at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0])

    def _face_under(self, x, y):
        if not self.on_wall:
            return None
        s = self.solid
        f = s.face_at(self._at(x, y), (0.0, -1.0, 0.0))
        return {"bid": self.bid, "solid": s, "face": f, "pos": self._at(x, y), "normal": s.normal(f)}

    def _on_face_plane(self, x, y, fd):
        return self._at(x, y)

    def _show_preview(self, lines, at, labels):
        self.plotter.actors["preview"] = (lines, labels)


@pytest.fixture
def host(qapp):
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    h = Host(prj)
    h.set_mode("cut")
    yield h
    h.deleteLater()


def test_tab_cycles_the_shapes_and_is_remembered(host):
    seen = [host.cut_shape_kind]
    for _ in range(4):
        host.next_cut_shape()
        seen.append(host.cut_shape_kind)
    assert seen == ["square", "circle", "curve", "free", "square"]
    host.next_cut_shape()
    again = Host(host.project)
    assert again.cut_shape_kind == "circle"
    again.deleteLater()


def test_the_chip_row_shows_only_while_cut_is_the_tool(host):
    assert not host.cut_chips.isHidden() and host.cut_chips.lit_text() == "Square"
    host.cut_chips.choose(1)  # clicking the Circle chip
    assert host.cut_shape_kind == "circle" and host.cut_chips.lit_text() == "Circle"
    host.set_mode("select")
    assert host.cut_chips.isHidden()


def test_square_by_two_clicks_closes_with_its_outline(host):
    assert host._cut_click(400, 100)
    host._cut_move(500, 200)
    _lines, labels = host.plotter.actors["preview"]
    assert labels == ["1.00 × 1.00 m"]
    assert host._cut_click(600, 250)
    assert host._cut["stage"] == "push" and Polygon(host._cut["outline"]).area == pytest.approx(3.0)
    pts = host._cut_points3d()
    assert np.allclose(pts[:, 1], 0.0) and pts[:, 0].min() == pytest.approx(4.0) and pts[:, 2].max() == pytest.approx(2.5)


def test_square_typed_size_and_circle_typed_radius(host):
    host._cut_click(400, 100)
    assert host._cut_typed("2,1.5")
    assert host._cut["stage"] == "push" and Polygon(host._cut["outline"]).area == pytest.approx(3.0)
    host.set_mode("cut")
    host.choose_cut_shape("circle")
    host._cut_click(500, 300)
    assert host._cut_typed("0.5")
    assert len(host._cut["outline"]) == 79
    assert Polygon(host._cut["outline"]).area == pytest.approx(math.pi * 0.25, rel=0.01)


def test_curve_l_makes_the_next_side_straight(host):
    host.choose_cut_shape("curve")
    host._cut_click(300, 100)
    host._cut_click(500, 100)
    assert host._cut_key("line")  # L: the side from the second point is straight
    host._cut_click(500, 300)
    host._cut_click(300, 300)
    assert host._cut_click(301, 101)  # back on the first point: closed
    assert host._cut["stage"] == "push" and 1 in host._cut["straight"]
    assert Polygon(host._cut["outline"]).is_valid
    assert not host._cut_key("rect")  # other tool keys still change tools


def test_enter_closes_a_curve(host):
    host.choose_cut_shape("curve")
    for x, y in ((300, 100), (500, 100), (400, 300)):
        host._cut_click(x, y)
    assert host._cut_typed("") and host._cut["stage"] == "push"


def test_free_draw_stroke_closes_on_release(host):
    host.choose_cut_shape("free")
    c, r = np.array([500.0, 300.0]), 100.0
    assert host._cut_press(*(c + (r, 0)))
    for k in range(1, 201):
        a = 2 * math.pi * k / 200
        assert host._cut_drag(*(c + r * np.array([math.cos(a), math.sin(a)])))
    assert host._cut_release(*(c + (r, 0)))
    out = Polygon(host._cut["outline"])
    assert host._cut["stage"] == "push" and out.is_valid
    assert out.area == pytest.approx(math.pi, rel=0.05)


def test_free_draw_clicks_place_corners(host):
    host.choose_cut_shape("free")
    for x, y in ((300, 100), (500, 100), (500, 300), (300, 300)):
        assert host._cut_press(x, y) and host._cut_release(x, y)
    assert host._cut["stage"] == "draw" and len(host._cut["pts"]) == 4
    host._cut_press(300, 101)
    host._cut_release(300, 101)
    assert host._cut["stage"] == "push" and Polygon(host._cut["outline"]).area == pytest.approx(4.0)


def test_esc_while_drawing_drops_the_shape_and_changes_nothing(host):
    steps = len(host.project._undo)
    host._cut_click(400, 100)
    assert host._cut is not None
    host.set_mode("cut")  # Esc while busy: the tool is chosen again
    assert host._cut is None and len(host.project._undo) == steps and "preview" not in host.plotter.actors


def test_a_click_off_any_building_hints_and_starts_nothing(host):
    host.on_wall = False
    assert not host._cut_click(400, 100)
    assert host._cut is None and "wall" in host.hints[-1]
    host.choose_cut_shape("free")
    assert not host._cut_press(400, 100)  # the camera may have the drag


def test_a_tiny_square_says_so_and_keeps_drawing(host):
    host._cut_click(400, 100)
    assert not host._cut_click(400.5, 100.5)
    assert host._cut["stage"] == "draw" and "bigger" in host.hints[-1]
