"""Tests for Straight Line Cut / Block Slice and Separate Part / Detach After Cut
(postterra_sketchmapper/wallcut.py and postterra_sketchmapper/ui/cuttools.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import shiboken6
from PySide6 import QtCore, QtWidgets
from shapely.geometry import Polygon, box

from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.project import Project, SurfaceTexture
from postterra_sketchmapper.solid import FaceError, Solid, envelope_facets
from postterra_sketchmapper.ui.cuttools import CUT_LABELS, CUT_SHAPES, CutTools

SOUTH = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])


def _box_solid(w=10.0, d=8.0, h=6.0) -> Solid:
    return Solid.from_prism(box(0, 0, w, d), 0.0, h)


def _gable_solid(w=12.0, d=8.0, eave=5.0, ridge=8.0) -> Solid:
    """A watertight gable-roofed building Solid (ridge along X at y = d/2)."""
    fp = box(0, 0, w, d)
    slope = (ridge - eave) / (d / 2.0)
    planes = [
        (0.0, slope, eave),           # south slope: z = eave + slope * y
        (0.0, -slope, eave + slope * d),  # north slope: z = eave + slope * (d - y)
    ]
    return Solid.from_roof(fp, 0.0, envelope_facets(fp, planes))


def _hip_solid(w=16.0, d=10.0, eave=5.0, ridge=8.0) -> Solid:
    """A watertight hip-roofed building Solid (4 sloped roof faces, like Image 3)."""
    fp = box(0, 0, w, d)
    slope = (ridge - eave) / (d / 2.0)
    planes = [
        (0.0, slope, eave),
        (0.0, -slope, eave + slope * d),
        (slope, 0.0, eave),
        (-slope, 0.0, eave + slope * w),
    ]
    return Solid.from_roof(fp, 0.0, envelope_facets(fp, planes))


# =========================================================================== 1. wallcut.slice_solid
@pytest.mark.parametrize("label, p0, p1, fn", [
    ("vertical_wall", (4.0, 0.0, 0.0), (4.0, 0.0, 6.0), SOUTH),
    ("vertical_from_roof", (5.0, 0.0, 6.0), (5.0, 8.0, 6.0), UP),
    ("horizontal", (0.0, 0.0, 2.5), (10.0, 0.0, 2.5), SOUTH),
    ("diagonal_45", (1.0, 0.0, 0.0), (7.0, 0.0, 6.0), SOUTH),
    ("diagonal_roof_45", (1.0, 0.0, 6.0), (9.0, 8.0, 6.0), UP),
])
def test_slice_solid_box_vertical_horizontal_diagonal(label, p0, p1, fn):
    s = _box_solid(10.0, 8.0, 6.0)
    orig_vol = s.volume()
    sa, sb = wc.slice_solid(s, p0, p1, fn)
    assert sa.is_closed(), f"{label}: half A not closed"
    assert sb.is_closed(), f"{label}: half B not closed"
    assert sa.volume() > 0.0 and sb.volume() > 0.0
    assert sa.volume() + sb.volume() == pytest.approx(orig_vol, rel=0.01)


def test_slice_solid_across_tunnel_hole_preserves_cap_hole():
    s = _box_solid(10.0, 8.0, 6.0)
    f = s.face_at((5.0, 0.0, 3.0), SOUTH)
    pts = np.array([[4.0, 0.0, 2.0], [6.0, 0.0, 2.0], [6.0, 0.0, 4.0], [4.0, 0.0, 4.0]])
    s_hole = wc.cut(s, wc.plan_cut(s, f, pts), 0.0, through=True)
    orig_vol = s_hole.volume()
    # Slice horizontally through the middle of the tunnel (z = 3)
    sa, sb = wc.slice_solid(s_hole, (0.0, 0.0, 3.0), (10.0, 0.0, 3.0), SOUTH)
    assert sa.is_closed() and sb.is_closed()
    assert sa.volume() > 0 and sb.volume() > 0
    assert sa.volume() + sb.volume() == pytest.approx(orig_vol, rel=0.01)
    # Also slice vertically through the tunnel along x = 5
    sc, sd = wc.slice_solid(s_hole, (5.0, 0.0, 0.0), (5.0, 0.0, 6.0), SOUTH)
    assert sc.is_closed() and sd.is_closed()
    assert sc.volume() + sd.volume() == pytest.approx(orig_vol, rel=0.01)


def test_slice_solid_l_shape_on_step_plane():
    poly = Polygon([(0, 0), (10, 0), (10, 8), (5, 8), (5, 4), (0, 4)])
    s = Solid.from_prism(poly, 0.0, 6.0)
    sa, sb = wc.slice_solid(s, (5.0, 0.0, 0.0), (5.0, 0.0, 6.0), SOUTH)
    assert sa.is_closed() and sb.is_closed()
    assert sa.volume() + sb.volume() == pytest.approx(s.volume(), rel=0.01)


def test_slice_solid_missing_or_short_line_raises():
    s = _box_solid()
    with pytest.raises(FaceError):
        wc.slice_solid(s, (5.0, 0.0, 3.0), (5.001, 0.0, 3.0), SOUTH)
    with pytest.raises(FaceError):
        wc.slice_solid(s, (15.0, 0.0, 0.0), (15.0, 0.0, 6.0), SOUTH)


# =========================================================================== 2. Slicing pitched-roof buildings + undo
def test_slice_pitched_roof_building_and_single_undo():
    prj = Project()
    prj.add_layer("RoofLayer")
    prj.current_layer = "RoofLayer"
    b0 = prj.add_building(box(0, 0, 12, 8), 5.0, base_z=0.0)
    gable = _gable_solid(12.0, 8.0, 5.0, 8.0)
    prj._face_edit(b0.id, lambda _s: gable, checkpoint=False)
    tex = SurfaceTexture(np.full((4, 4, 4), 200, np.uint8), 1.0, 1.0, name="brick")
    prj.building_textures[b0.id] = {"walls": tex}

    orig_vol = prj.view_solid(b0.id).volume()
    undo_before = len(prj._undo)

    bid_a, bid_b = wc.slice_building(prj, b0.id, (6.0, 0.0, 0.0), (6.0, 0.0, 5.0), SOUTH)
    assert len(prj.buildings) == 2
    assert len(prj._undo) == undo_before + 1
    assert bid_a == b0.id and bid_b != b0.id

    ba, bb = prj.building(bid_a), prj.building(bid_b)
    assert ba.solid.is_closed() and bb.solid.is_closed()
    assert ba.solid.volume() > 0 and bb.solid.volume() > 0
    assert ba.solid.volume() + bb.solid.volume() == pytest.approx(orig_vol, rel=0.01)
    assert ba.layer == "RoofLayer" and bb.layer == "RoofLayer"
    assert prj.building_textures[bid_b]["walls"] is tex

    # Both halves are independently editable (move one without affecting the other)
    ba_x = ba.solid.vertices[:, 0].mean()
    bb_x = bb.solid.vertices[:, 0].mean()
    prj.move_buildings([bid_b], 3.0, 0.0)
    assert prj.building(bid_a).solid.vertices[:, 0].mean() == pytest.approx(ba_x)
    assert prj.building(bid_b).solid.vertices[:, 0].mean() == pytest.approx(bb_x + 3.0)

    # Undo move, then single undo of slice restores original building cleanly
    assert prj.undo()
    assert prj.undo()
    assert len(prj.buildings) == 1
    assert prj.building(b0.id).solid.volume() == pytest.approx(orig_vol, rel=1e-5)


def test_slice_building_with_separate_roof_piece():
    from postterra_sketchmapper.roofs import RoofSpec

    prj = Project()
    b0 = prj.add_building(box(0, 0, 10, 8), 5.0, base_z=0.0)
    prj.set_roof(b0.id, RoofSpec("gable", pitch=30.0))
    assert prj.building(b0.id).roof is not None
    orig_vol = prj.view_solid(b0.id).volume()
    undo_before = len(prj._undo)

    bid_a, bid_b = wc.slice_building(prj, b0.id, (5.0, 0.0, 0.0), (5.0, 0.0, 5.0), SOUTH)
    assert len(prj.buildings) == 2
    assert len(prj._undo) == undo_before + 1
    sa, sb = prj.view_solid(bid_a), prj.view_solid(bid_b)
    assert sa.is_closed() and sb.is_closed()
    assert sa.volume() + sb.volume() == pytest.approx(orig_vol, rel=0.01)

    assert prj.undo()
    assert len(prj.buildings) == 1
    assert prj.building(b0.id).roof is not None


# =========================================================================== 3. Line face cut + Detach geometry
def test_line_cut_face_extends_interior_segment_to_edges():
    s = _box_solid(10.0, 8.0, 6.0)
    f = s.face_at((5.0, 0.0, 3.0), SOUTH)
    # Interior segment not touching edges: still splits the wall into 2 faces cleanly
    out = wc.line_cut_face(s, f, (4.0, 0.0, 1.0), (4.0, 0.0, 5.0))
    assert out.is_closed()
    assert len(out.faces) == len(s.faces) + 1
    assert out.volume() == pytest.approx(s.volume(), rel=1e-6)
    f_left = out.face_at((2.0, 0.0, 3.0), SOUTH)
    f_right = out.face_at((7.0, 0.0, 3.0), SOUTH)
    assert f_left is not None and f_right is not None and f_left != f_right


def test_detach_cut_part_on_sloped_hip_roof_like_image_3():
    prj = Project()
    b0 = prj.add_building(box(0, 0, 16, 10), 5.0, base_z=0.0)
    hip = _hip_solid(16.0, 10.0, 5.0, 8.0)
    prj._face_edit(b0.id, lambda _s: hip, checkpoint=False)

    s = prj.building(b0.id).solid
    # Find the south sloped roof face (normal has y < 0 and z > 0)
    south_roof = next(f for f in range(len(s.faces)) if s.normal(f)[1] < -0.2 and s.normal(f)[2] > 0.5)
    poly, o, u, v = s.polygon2d(south_roof)
    n = s.normal(south_roof)
    c = poly.centroid
    # Draw a 4 m x 1.5 m rectangle centered on the sloped roof face (like Image 3)
    rect2d = wc.square_outline((c.x - 2.0, c.y - 0.75), (c.x + 2.0, c.y + 0.75))
    rect3d = o + rect2d[:, :1] * u + rect2d[:, 1:2] * v

    undo_before = len(prj._undo)
    orig_vol = s.volume()
    new_bid = wc.detach_cut_part(prj, b0.id, rect3d, depth=-0.3, normal=n)

    assert len(prj.buildings) == 2
    assert len(prj._undo) == undo_before + 1
    parent = prj.building(b0.id)
    part = prj.building(new_bid)
    assert parent.solid.is_closed() and part.solid.is_closed()
    assert part.solid.volume() == pytest.approx(4.0 * 1.5 * 0.3, rel=0.02)
    assert parent.solid.volume() == pytest.approx(orig_vol - part.solid.volume(), rel=0.01)

    # Move the detached roof part independently
    part_z_before = part.solid.vertices[:, 2].mean()
    prj.move_buildings([new_bid], 5.0, 0.0)
    assert prj.building(new_bid).solid.vertices[:, 0].mean() > part.solid.vertices[:, 0].mean() + 4.9
    assert prj.building(new_bid).solid.vertices[:, 2].mean() == pytest.approx(part_z_before)

    # Undo move + undo detach restores original single building cleanly
    assert prj.undo()
    assert prj.undo()
    assert len(prj.buildings) == 1
    assert prj.building(b0.id).solid.volume() == pytest.approx(orig_vol, rel=1e-5)


def test_detach_cut_part_from_existing_drawn_face_index():
    prj = Project()
    b0 = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    # Draw a rectangle face on the south wall (depth 0)
    rect3d = np.array([[4.0, 0.0, 2.0], [7.0, 0.0, 2.0], [7.0, 0.0, 4.0], [4.0, 0.0, 4.0]])
    prj.cut_shape(b0.id, (5.5, 0.0, 3.0), SOUTH, rect3d, 0.0)
    s = prj.building(b0.id).solid
    f_rect = s.face_at((5.5, 0.0, 3.0), SOUTH)
    assert f_rect is not None

    undo_before = len(prj._undo)
    new_bid = wc.detach_cut_part(prj, b0.id, f_rect, depth=0.25, separate_only=True)
    assert len(prj.buildings) == 2 and len(prj._undo) == undo_before + 1
    part = prj.building(new_bid)
    assert part.solid.is_closed()
    assert part.solid.volume() == pytest.approx(3.0 * 2.0 * 0.25, rel=1e-4)

    assert prj.undo()
    assert len(prj.buildings) == 1


# =========================================================================== 4. Offscreen UI tests (CutTools + CutChips)
class _Plotter:
    def __init__(self):
        self.actors = {}

    def remove_actor(self, name, render=False):
        self.actors.pop(name, None)

    def render(self):
        pass


MADE = []


class CutHost(CutTools, QtWidgets.QWidget):
    """Minimal stand-in window exercising CutTools on either the south wall or a sloped hip roof."""

    def __init__(self, prj, face_normal=SOUTH, face_origin=None):
        QtWidgets.QWidget.__init__(self)
        MADE.append(self)
        self.resize(800, 600)
        self.project = prj
        self.click_mode = "select"
        self.is_presenting = False
        self.plotter = _Plotter()
        self.hints = []
        self.status = []
        self.changes = 0
        self.selected = []
        self.model_actors, self.model_objs = [], []
        self.bid = prj.buildings[0].id
        self._target_normal = np.asarray(face_normal, float)
        self._face_origin = face_origin
        self._shift_override = False
        self._init_cut_tools()

    def _cut_shift(self) -> bool:
        return bool(self._shift_override) or super()._cut_shift()

    def set_mode(self, mode):
        self.click_mode = mode
        self._cut_mode_changed(mode)

    def _hint(self, text):
        self.hints.append(text)

    def _snap_step(self):
        return 0.0

    def free_view_rect(self):
        return QtCore.QRect(0, 0, 800, 600)

    def _target_face(self):
        s = self.project.view_solid(self.bid)
        if self._face_origin is not None:
            f = s.face_at(self._face_origin, self._target_normal, tol=0.2)
        else:
            f = max(range(len(s.faces)), key=lambda i: float(s.normal(i) @ self._target_normal))
        return s, f

    def _at(self, x, y):
        s, f = self._target_face()
        _poly, o, u, v = s.polygon2d(f)
        return o + (x / 100.0) * u + (y / 100.0) * v

    def _face_under(self, x, y):
        s, f = self._target_face()
        pos = self._at(x, y)
        return {"bid": self.bid, "solid": s, "face": f, "pos": pos, "normal": s.normal(f)}

    def _on_face_plane(self, x, y, fd):
        _poly, o, u, v = fd["solid"].polygon2d(fd["face"])
        return o + (x / 100.0) * u + (y / 100.0) * v

    def _show_preview(self, lines, at, labels):
        self.plotter.actors["preview"] = (lines, labels)

    def _display_ray(self, x, y):
        return None

    def _click_stamp(self, x, y):
        return 0, float(x), float(y)

    def _clicked_again(self, stamp, x, y):
        return False

    def statusBar(self):
        return self

    def showMessage(self, text):
        self.status.append(text)

    def _after_model_change(self, select=None):
        self.changes += 1
        self.selected = list(select or [])

    def _live_actor(self, o, name):
        self.plotter.actors[name] = o


@pytest.fixture(autouse=True)
def _cleanup_hosts():
    yield
    for h in list(MADE):
        if shiboken6.isValid(h):
            shiboken6.delete(h)
    MADE.clear()


@pytest.fixture
def box_host(qapp):
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    h = CutHost(prj, face_normal=SOUTH)
    h.choose_cut_shape("square")
    h.set_mode("cut")
    return h


def test_cut_chips_includes_line_slice_and_tab_cycles(box_host):
    assert "line" in CUT_SHAPES
    assert CUT_LABELS["line"] == "Line / Slice"
    seen = [box_host.cut_shape_kind]
    for _ in range(len(CUT_SHAPES)):
        box_host.next_cut_shape()
        seen.append(box_host.cut_shape_kind)
    assert seen == ["square", "circle", "curve", "free", "line", "square"]
    box_host.cut_chips.choose(CUT_SHAPES.index("line"))
    assert box_host.cut_shape_kind == "line"
    assert box_host.cut_chips.lit_text() == "Line / Slice"
    assert not box_host.cut_chips.slice_btn.isHidden()
    assert box_host.cut_chips.separate_btn.isHidden()


def test_line_cut_face_by_clicks_and_typed_length_angle(box_host):
    box_host.choose_cut_shape("line")
    box_host.set_cut_slice_block(False)
    # Click first point and type "4 @90" -> vertical line splitting wall face
    assert box_host._cut_click(400, 100)
    assert box_host._cut_typed("4 @90")
    s = box_host.project.building(1).solid
    assert s.is_closed() and len(s.faces) == 7  # 6 original + 1 from split

    # Now type an angled cut "4 @30" on the right half
    box_host.project.undo()
    assert box_host._cut_click(200, 100)
    assert box_host._cut_typed("4 @30")
    s2 = box_host.project.building(1).solid
    assert s2.is_closed() and len(s2.faces) == 7
    assert s2.volume() == pytest.approx(12.0 * 8.0 * 6.0, rel=1e-5)


def test_line_cut_shift_locks_45_deg_and_x_toggles_slice_block(box_host):
    box_host.choose_cut_shape("line")
    assert not box_host.cut_slice_block
    # X key (text tool intercept) toggles Slice block
    assert box_host._cut_key("text")
    assert box_host.cut_slice_block and box_host.cut_chips.slice_btn.isChecked()

    # Draw with Shift held at ~82° -> snaps to 90° (vertical slice!)
    box_host._shift_override = True
    assert box_host._cut_click(500, 100)
    box_host._cut_move(530, 400)
    _lines, labels = box_host.plotter.actors["preview"]
    assert labels[0].startswith("Slice") and "90°" in labels[0]
    assert box_host._cut_click(530, 400)

    assert len(box_host.project.buildings) == 2
    assert len(box_host.selected) == 2
    v_sum = sum(b.solid.volume() for b in box_host.project.buildings)
    assert v_sum == pytest.approx(12.0 * 8.0 * 6.0, rel=0.01)

    # Single undo restores the original single building
    assert box_host.project.undo()
    assert len(box_host.project.buildings) == 1


def test_ui_square_cut_on_sloped_roof_detached_as_separate_part(qapp):
    prj = Project()
    b0 = prj.add_building(box(0, 0, 16, 10), 5.0, base_z=0.0)
    hip = _hip_solid(16.0, 10.0, 5.0, 8.0)
    prj._face_edit(b0.id, lambda _s: hip, checkpoint=False)

    s = prj.building(b0.id).solid
    south_roof = next(f for f in range(len(s.faces)) if s.normal(f)[1] < -0.2 and s.normal(f)[2] > 0.5)
    poly, o, u, v = s.polygon2d(south_roof)
    n = s.normal(south_roof)
    c = poly.centroid

    h = CutHost(prj, face_normal=n, face_origin=o + c.x * u + c.y * v)
    h.choose_cut_shape("square")
    h.set_mode("cut")

    # Click two corners centered on the sloped roof face (like Image 3)
    x0, y0 = (c.x - 2.0) * 100.0, (c.y - 0.75) * 100.0
    x1, y1 = (c.x + 2.0) * 100.0, (c.y + 0.75) * 100.0
    assert h._cut_click(x0, y0)
    assert h._cut_click(x1, y1)
    assert h._cut["stage"] == "push"

    # Press S during push stage -> toggles Separate part ON
    assert h._cut_key("scalebld")
    assert h.cut_separate_part and h.cut_chips.separate_btn.isChecked()

    # Type pull-out height 0.35 m -> finishes by detaching into a second independent Building
    orig_vol = prj.building(b0.id).solid.volume()
    undo_before = len(prj._undo)
    assert h._cut_typed("-0.35")  # sign is -1, so -0.35 * -1 = +0.35 m outward
    assert len(prj.buildings) == 2
    assert len(prj._undo) == undo_before + 1
    new_bid = h.selected[0]
    assert new_bid != b0.id
    part = prj.building(new_bid)
    parent = prj.building(b0.id)
    assert part.solid.is_closed() and parent.solid.is_closed()
    assert part.solid.volume() == pytest.approx(4.0 * 1.5 * 0.35, rel=0.02)
    assert parent.solid.volume() == pytest.approx(orig_vol, rel=1e-4)

    # Single undo restores cleanly
    assert prj.undo()
    assert len(prj.buildings) == 1


def test_detach_selected_cut_face_and_context_menu_hook(box_host):
    prj = box_host.project
    rect3d = np.array([[3.0, 0.0, 1.5], [6.0, 0.0, 1.5], [6.0, 0.0, 3.5], [3.0, 0.0, 3.5]])
    prj.cut_shape(1, (4.5, 0.0, 2.5), SOUTH, rect3d, 0.0)
    s = prj.building(1).solid
    f_rect = s.face_at((4.5, 0.0, 2.5), SOUTH)
    assert f_rect is not None

    # Context menu hook adds "Detach face as separate part"
    menu = QtWidgets.QMenu()
    box_host._cut_context_items(menu, {"bid": 1, "mid": None, "pos": np.array([4.5, 0.0, 2.5]), "normal": SOUTH})
    actions = [a.text() for a in menu.actions()]
    assert "Detach face as separate part" in actions

    # Direct method detaches the cut face as a standalone Building
    new_bid = box_host.detach_selected_cut_face(1, f_rect, thickness=0.25)
    assert new_bid is not None and len(prj.buildings) == 2
    assert box_host.selected == [new_bid]
    part = prj.building(new_bid)
    assert part.solid.is_closed()
    assert part.solid.volume() == pytest.approx(3.0 * 2.0 * 0.25, rel=1e-4)
    assert prj.undo()
    assert len(prj.buildings) == 1
