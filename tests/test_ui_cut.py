"""The Cut tool's drawing (ui/cuttools.py): the shape chips, Tab, and drawing a square, circle, curve or free shape on
a wall with clicks, typed sizes and a pencil stroke. A stand-in window maps screen pixels onto the south wall:
(x, y) px -> (x / 100, 0, y / 100) m."""
import math

import numpy as np
import pytest
import shiboken6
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


MADE = []  # every stand-in window, to check none outlives its test


class Host(CutTools, QtWidgets.QWidget):
    """What CutTools uses of the main window."""

    def __init__(self, prj):
        QtWidgets.QWidget.__init__(self)
        MADE.append(self)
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
        self.ray = None
        self.status, self.changes, self.render_model_calls = [], 0, 0
        self.model_actors, self.model_objs = [], []
        self._init_cut_tools()

    def set_mode(self, mode):
        self.click_mode = mode
        self._cut_mode_changed(mode)

    def _hint(self, text):
        self.hints.append(text)

    def _held_undone(self):
        return False  # nothing follows the mouse (ui/click_drags.py)

    def _select_drawn_roof(self, b, faces_before):
        pass  # a roof made by the cut is selected (ui/roofobject.py): not part of cutting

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

    def _display_ray(self, x, y):
        return self.ray

    def _click_stamp(self, x, y):
        return QtCore.QTime.currentTime().msecsSinceStartOfDay(), float(x), float(y)

    def _clicked_again(self, stamp, x, y):
        if stamp is None:
            return False
        t, px, py = stamp
        now = QtCore.QTime.currentTime().msecsSinceStartOfDay()
        return 0 <= now - t <= QtWidgets.QApplication.doubleClickInterval() and abs(px - x) + abs(py - y) <= 6

    def statusBar(self):
        return self

    def showMessage(self, text):
        self.status.append(text)

    def _after_model_change(self, select=None):
        self.changes += 1

    def render_model(self):
        self.render_model_calls += 1

    def escape_pressed(self):
        self.set_mode(self.click_mode)

    def _live_actor(self, o, name):
        self.plotter.actors[name] = o

    def render_outlines(self):
        self.outline_calls = getattr(self, "outline_calls", 0) + 1


def dispose(w):
    """Destroy stand-in window *w* now (deleteLater waits for an event loop the tests never run)."""
    shiboken6.delete(w)


@pytest.fixture(autouse=True)
def _no_window_outlives_its_test():
    """Left to Python's garbage collector (the chips' signal holds the window in a cycle), a stand-in window was
    destroyed in the middle of a later test's painting, under the app-wide glass filter, and the suite crashed."""
    yield
    alive = [h for h in MADE if shiboken6.isValid(h)]
    MADE.clear()
    assert not alive, f"{len(alive)} stand-in window(s) outlived the test"


@pytest.fixture
def host(qapp):
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    h = Host(prj)
    h.set_mode("cut")
    yield h
    dispose(h)


def test_tab_cycles_the_shapes_and_is_remembered(host):
    seen = [host.cut_shape_kind]
    for _ in range(5):
        host.next_cut_shape()
        seen.append(host.cut_shape_kind)
    assert seen == ["square", "circle", "curve", "free", "line", "square"]
    host.next_cut_shape()
    again = Host(host.project)
    assert again.cut_shape_kind == "circle"
    dispose(again)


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


# ---------------------------------------------------------------- pushing the shape in, out or through (Task 7)
SOUTH = np.array([0.0, -1.0, 0.0])


def close_a_circle(h, centre=(500, 300), r_px=100):
    h.choose_cut_shape("circle")
    h._cut_click(*centre)
    h._cut_click(centre[0] + r_px, centre[1])  # a 1 m circle round (5, 0, 3)
    assert h._cut["stage"] == "push"


def push_to(h, depth):
    """Move the mouse to where the push is *depth* (a ray from above through that point)."""
    plan = h._cut["plan"]
    m = plan.middle3d() + depth * plan.n
    h.ray = (m + np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -1.0]))
    h._cut_move(900, 500)


def zones(h):
    return h.project.building(h.bid).solid.zones


def test_the_push_follows_the_mouse_and_only_the_cut_building_is_redrawn(host):
    close_a_circle(host)
    push_to(host, -0.3)
    assert host.project.building(1).solid is None  # nothing changed yet
    assert any(n.startswith("cut_preview_") for n in host.plotter.actors) and host.render_model_calls == 0
    assert host.status[-1] == "Pushed in 0.30 m · type a depth, or t for through"
    push_to(host, 0.4)
    assert host.status[-1].startswith("Pulled out 0.40 m")


def test_a_click_finishes_in_one_undo_step(host):
    steps = len(host.project._undo)
    close_a_circle(host)
    push_to(host, -0.3)
    assert host._cut_click(900, 500)
    assert host._cut is None and len(host.project._undo) == steps + 1 and host.changes == 1
    (z,) = zones(host)
    assert z.depth == pytest.approx(-0.3) and not z.through
    assert not any(n.startswith("cut_preview_") for n in host.plotter.actors)
    host.project.undo()
    assert host.project.building(1).solid is None


def test_typed_depth_goes_the_drag_way_and_t_goes_through(host):
    close_a_circle(host)
    push_to(host, -0.2)
    assert host._cut_typed("0.5")
    assert zones(host)[-1].depth == pytest.approx(-0.5)
    close_a_circle(host, centre=(800, 400), r_px=50)
    assert host._cut_typed("t")
    assert zones(host)[-1].through and len(zones(host)) == 2


def test_pushing_to_the_back_snaps_through(host):
    close_a_circle(host)
    push_to(host, -7.97)
    assert host.status[-1] == "Through the wall (8.00 m)"
    host._cut_click(900, 500)
    assert zones(host)[0].through


def test_too_deep_without_through_stops_2cm_short(host):
    host._cut_click(0, 100)  # a square on the west edge of the south wall
    host._cut_click(200, 300)
    push_to(host, -9.0)
    assert "Leave 2 cm of wall round a hole through" in host.hints[-1]
    host._cut_click(900, 500)
    assert zones(host)[0].depth == pytest.approx(-7.98)


def test_double_click_repeats_the_last_depth(host):
    close_a_circle(host)
    push_to(host, -0.3)
    host._cut_click(900, 500)
    host.choose_cut_shape("curve")
    for x, y in ((800, 100), (1000, 100), (900, 250)):
        host._cut_click(x, y)
    assert host._cut_click(900, 250)  # the last point again: a double click closes and pushes at once
    assert host._cut is None and len(zones(host)) == 2 and zones(host)[-1].depth == pytest.approx(-0.3)


def test_click_without_moving_keeps_the_shape_as_a_face(host):
    close_a_circle(host)
    assert host._cut_click(600, 300)
    s = host.project.building(1).solid
    assert len(s.faces) == 7 and [z.depth for z in s.zones] == [0.0]


def test_esc_during_the_push_changes_nothing_and_adds_no_undo_step(host):
    n = len(host.project._undo)
    close_a_circle(host)
    push_to(host, -0.3)
    host.escape_pressed()
    assert host._cut is None and len(host.project._undo) == n
    assert not any(k.startswith("cut_preview_") for k in host.plotter.actors)
    assert host.project.building(1).solid is None


# ---------------------------------------------------------------- Push/Pull: one building drawn while dragging
from postterra_sketchmapper.ui.facetools import FaceTools  # noqa: E402


class FaceHost(FaceTools, Host):
    pass


def test_push_pull_drag_redraws_one_building_and_commits_once(qapp, monkeypatch):
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    prj.push_pull_face(1, (6.0, 0.0, 4.0), SOUTH, 0.0)  # a shaped building (its own faces)
    h = FaceHost(prj)
    b = prj.building(1)
    hit = {"pos": np.array([6.0, 0.0, 4.0]), "normal": SOUTH}
    d = h._begin_face_drag(hit, b)
    prj.checkpoint()
    d["base"] = prj.building_pose(d["ids"])
    calls = []
    real = prj.push_pull_face
    monkeypatch.setattr(prj, "push_pull_face", lambda *a, **k: calls.append(1) or real(*a, **k))
    for t in (0.1, 0.2, 0.3, 0.4, 0.5):
        o = np.array([6.0, -t, 20.0])
        h._face_drag_update(d, o, np.array([0.0, 0.0, -1.0]), lambda v: v)
    assert calls == [] and h.render_model_calls == 0
    assert any(n.startswith("cut_preview_") for n in h.plotter.actors)
    h._face_drag_commit(d)
    assert calls == [1] and not any(n.startswith("cut_preview_") for n in h.plotter.actors)
    s0 = b.solid
    want = s0.push_pull(s0.face_at((6.0, 0.0, 4.0), SOUTH), 0.5).volume()
    assert prj.building(1).solid.volume() == pytest.approx(want)
    dispose(h)


class PickHost(FaceTools):
    """The real FaceTools._face_under, with the model hit and the mouse's ray given."""

    def __init__(self, prj, hit, eye):
        self.project = prj
        self.hit = {"bid": 1, "mid": None, "pos": np.asarray(hit[0], float), "normal": np.asarray(hit[1], float)}
        self.eye = np.asarray(eye, float)

    def _in_plan(self, x, y):
        return False

    def _model_hit(self, x, y):
        return self.hit

    def _display_ray(self, x, y):
        d = self.hit["pos"] - self.eye
        return self.eye, d / np.linalg.norm(d)


@pytest.mark.parametrize("hit, eye, want", [
    (((6.0, 0.0, 0.0), (0, 0, -1)), (6.0, -30.0, 8.0), (0, -1, 0)),  # the wall's foot from outside: the wall
    (((9.0, -0.033, 0.0), (0, 0, -1)), (6.0, -30.0, 6.0), (0, -1, 0)),  # the picker lands a little outside
    (((6.0, 0.0, 9.0), (0, 0, 1)), (6.0, -30.0, 3.0), (0, -1, 0)),  # its top edge from below: the wall
    (((6.0, 0.0, 0.0), (0, -1, 0)), (6.0, 4.0, 2.0), (0, -1, 0)),  # from inside the building: as hit
    (((6.0, 4.0, 0.0), (0, 0, -1)), (6.0, 4.0, -5.0), (0, 0, -1)),  # the floor seen from under it: the floor
])
def test_a_click_on_an_edge_picks_the_face_turned_to_the_eye(hit, eye, want):
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    fd = PickHost(prj, hit, eye)._face_under(0, 0)
    assert fd is not None and np.allclose(fd["normal"], want)


def test_undo_while_pushing_cancels_only_the_cut_under_way(host):
    close_a_circle(host)
    push_to(host, -0.3)
    assert host._cut_click(900, 500)  # cut 1
    prj = host.project
    steps, redo = len(prj._undo), list(prj._redo)
    close_a_circle(host, centre=(800, 400), r_px=50)
    push_to(host, -0.2)
    assert host._cut_interrupted()
    assert host._cut is None and not any(n.startswith("cut_preview_") for n in host.plotter.actors)
    assert len(zones(host)) == 1 and len(prj._undo) == steps and prj._redo == redo
    assert not host._cut_interrupted()  # nothing under way now


def test_the_windows_undo_and_redo_cancel_a_cut_under_way_first(host):
    from postterra_sketchmapper import gui

    host._drag = None
    close_a_circle(host)
    push_to(host, -0.2)

    def undo():
        raise AssertionError("Undo ran while a Cut was under way")

    gui.MainWindow._undo_redo(host, undo, "Undone", "Nothing to undo")
    assert host._cut is None and host.project.building(1).solid is None


def test_a_redraw_of_the_model_while_pushing_keeps_the_building_hidden(host):
    import pyvista as pv

    from postterra_sketchmapper.gui import poly_mesh

    def render_model():  # as gui.render_model: new actors, the building drawn whole
        host.model_objs = host.project._building_mesh_objects()
        host.model_actors = [pv.Actor(mapper=pv.DataSetMapper(poly_mesh(o.vertices, o.faces, None)))
                             for o in host.model_objs]

    def drawn():
        return sum(a.GetMapper().GetInput().GetNumberOfCells() for a in host.model_actors)

    render_model()
    assert drawn() > 0
    close_a_circle(host)
    push_to(host, -0.3)
    assert drawn() == 0  # the live mesh stands in for it
    render_model()  # a face style change, Undo of something else, the level of detail put back ...
    push_to(host, -0.35)
    assert drawn() == 0, "the building is drawn whole again under the live push"
    host.escape_pressed()
    assert host._cut is None


def test_push_pull_drag_draws_the_lines_of_the_live_shape(qapp):
    from postterra_sketchmapper import gui

    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    prj.push_pull_face(1, (6.0, 0.0, 4.0), SOUTH, 0.0)
    h = FaceHost(prj)
    d = h._begin_face_drag({"pos": np.array([6.0, 0.0, 4.0]), "normal": SOUTH}, prj.building(1))
    prj.checkpoint()
    d["base"] = prj.building_pose(d["ids"])
    h._face_drag_update(d, np.array([6.0, -0.5, 20.0]), np.array([0.0, 0.0, -1.0]), lambda v: v)
    lines = gui.MainWindow._outline_polylines(h, [prj.building(1)])  # the edges and the selection highlight
    assert any(np.allclose(pl[:, 1], -0.5, atol=0.02) for pl in lines), "the lines stay where the face was"
    assert getattr(h, "outline_calls", 0) == 1
    h._face_drag_commit(d)
    assert h._live_solid(prj.building(1)) is prj.building(1).solid
    dispose(h)


def test_the_push_draws_the_shape_at_the_back_too(host):
    close_a_circle(host)
    push_to(host, -0.3)
    lines, _labels = host.plotter.actors["preview"]
    assert any(np.allclose(np.asarray(pl)[:, 1], 0.3, atol=0.05) for pl in lines), "no ring at the back"
