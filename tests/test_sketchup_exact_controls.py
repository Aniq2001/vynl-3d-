"""Exact SketchUp controls, camera parity, Scale -1 mirroring, and Eraser modifier triad tests."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import Polygon, box

from postterra_sketchmapper import stretch as st
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.outlines import _building_block
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import Solid, mark_key
from postterra_sketchmapper.ui.facetools import solid_edge_lines


class _FakeIren:
    """Minimal VTK interactor stand-in for deterministic navigation drag tests."""

    def __init__(self, x, y, *, shift=False, ctrl=False, alt=False, repeat=0):
        self.pos = (x, y)
        self.shift = shift
        self.ctrl = ctrl
        self.alt = alt
        self.repeat = repeat

    def GetEventPosition(self):
        return self.pos

    def GetShiftKey(self):
        return int(self.shift)

    def GetControlKey(self):
        return int(self.ctrl)

    def GetAltKey(self):
        return int(self.alt)

    def GetRepeatCount(self):
        return int(self.repeat)


def _signed_volume_tris(verts: np.ndarray, tris: np.ndarray) -> float:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _solid_signed_volume(solid: Solid) -> float:
    verts, tris, _owner = solid.triangles()
    return _signed_volume_tris(verts, tris)


def _prism_box_mesh_volume(b) -> float:
    verts, faces = _building_block(b)[:2]
    return _signed_volume_tris(np.asarray(verts, float), np.asarray(faces, int))


def _drawn_edge_keys(s: Solid) -> set:
    return {mark_key(poly[i], poly[i + 1]) for poly in solid_edge_lines(s) for i in range(len(poly) - 1)}


def _camera_right(cam) -> np.ndarray:
    dop = np.subtract(cam.GetFocalPoint(), cam.GetPosition())
    return np.cross(dop, cam.GetViewUp())


def _camera_dop(cam) -> np.ndarray:
    v = np.subtract(cam.GetFocalPoint(), cam.GetPosition())
    return v / max(float(np.linalg.norm(v)), 1e-12)


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w._may_close = lambda *a: True
    yield w
    w.close()


# ------------------------------------------------------------------ 1. Free Orbit (Ctrl & Alt)
def test_ctrl_and_alt_both_enable_free_orbit_for_orbit_tool_and_mmb(win):
    win.project.add_building(box(0, 0, 6, 4), 4.0, base_z=0.0)
    win._after_model_change()
    cam = win._main_camera()

    # Normal Orbit tool drag keeps horizon level (gravity on)
    win.set_mode("orbit")
    win._nav_left_early(_FakeIren(300, 200), "LeftButtonPressEvent")
    win._nav_move(_FakeIren(420, 240), "MouseMoveEvent")
    win._nav_release_left(_FakeIren(420, 240), "LeftButtonReleaseEvent")
    assert abs(_camera_right(cam)[2]) < 1e-6

    # Ctrl + Orbit tool drag suspends gravity (SketchUp Windows)
    win._nav_left_early(_FakeIren(300, 200, ctrl=True), "LeftButtonPressEvent")
    win._nav_move(_FakeIren(420, 200, ctrl=True), "MouseMoveEvent")
    win._nav_release_left(_FakeIren(420, 200, ctrl=True), "LeftButtonReleaseEvent")
    assert abs(_camera_right(cam)[2]) > 1e-3

    # Re-level with normal MMB orbit
    win.set_mode("select")
    win._nav_middle(_FakeIren(300, 200), "MiddleButtonPressEvent")
    win._nav_move(_FakeIren(380, 220), "MouseMoveEvent")
    win._nav_release(_FakeIren(380, 220), "MiddleButtonReleaseEvent")
    assert abs(_camera_right(cam)[2]) < 1e-6

    # Ctrl + MMB drag suspends gravity
    win._nav_middle(_FakeIren(300, 200, ctrl=True), "MiddleButtonPressEvent")
    win._nav_move(_FakeIren(420, 200, ctrl=True), "MouseMoveEvent")
    win._nav_release(_FakeIren(420, 200, ctrl=True), "MiddleButtonReleaseEvent")
    assert abs(_camera_right(cam)[2]) > 1e-3

    # Re-level, then verify Alt + MMB also suspends gravity
    win._nav_middle(_FakeIren(300, 200), "MiddleButtonPressEvent")
    win._nav_move(_FakeIren(340, 210), "MouseMoveEvent")
    win._nav_release(_FakeIren(340, 210), "MiddleButtonReleaseEvent")
    assert abs(_camera_right(cam)[2]) < 1e-6

    win._nav_middle(_FakeIren(300, 200, alt=True), "MiddleButtonPressEvent")
    win._nav_move(_FakeIren(420, 200, alt=True), "MouseMoveEvent")
    win._nav_release(_FakeIren(420, 200, alt=True), "MiddleButtonReleaseEvent")
    assert abs(_camera_right(cam)[2]) > 1e-3


# ------------------------------------------------------------------ 2. Live Shift MMB Pan & MMB+LMB Chord Pan
def test_live_shift_mid_drag_switches_mmb_orbit_to_pan_and_back(win):
    win.project.add_building(box(0, 0, 6, 4), 4.0, base_z=0.0)
    win._after_model_change()
    cam = win._main_camera()

    # Begin normal MMB orbit
    win._nav_middle(_FakeIren(300, 200), "MiddleButtonPressEvent")
    dop0 = _camera_dop(cam)
    win._nav_move(_FakeIren(340, 210), "MouseMoveEvent")
    dop1 = _camera_dop(cam)
    assert not np.allclose(dop1, dop0, atol=1e-4)  # orbited

    # Hold Shift mid-drag -> seamless Pan (DOP stays fixed, position & focal shift identically)
    pos1, foc1 = np.array(cam.GetPosition(), float), np.array(cam.GetFocalPoint(), float)
    win._nav_move(_FakeIren(400, 250, shift=True), "MouseMoveEvent")
    pos2, foc2 = np.array(cam.GetPosition(), float), np.array(cam.GetFocalPoint(), float)
    assert np.allclose(_camera_dop(cam), dop1, atol=1e-6)
    assert np.linalg.norm(pos2 - pos1) > 1e-3
    assert np.allclose(pos2 - pos1, foc2 - foc1, atol=1e-6)

    # Release Shift mid-drag -> seamlessly resumes Orbit
    win._nav_move(_FakeIren(450, 260, shift=False), "MouseMoveEvent")
    assert not np.allclose(_camera_dop(cam), dop1, atol=1e-4)

    win._nav_release(_FakeIren(450, 260), "MiddleButtonReleaseEvent")
    assert win._nav is None


def test_mmb_plus_lmb_chord_pans_without_ending_mmb_drag(win):
    win.project.add_building(box(0, 0, 6, 4), 4.0, base_z=0.0)
    win._after_model_change()
    cam = win._main_camera()

    # Start MMB orbit
    win.set_mode("line")
    win._nav_middle(_FakeIren(300, 200), "MiddleButtonPressEvent")
    win._nav_move(_FakeIren(330, 210), "MouseMoveEvent")
    dop_before = _camera_dop(cam)
    pos_before = np.array(cam.GetPosition(), float)
    foc_before = np.array(cam.GetFocalPoint(), float)

    # Press LMB while holding MMB -> engages chord Pan
    win._nav_left_early(_FakeIren(330, 210), "LeftButtonPressEvent")
    assert win._nav is not None and win._nav.get("chord_left") is True
    win._nav_move(_FakeIren(390, 260), "MouseMoveEvent")
    pos_after = np.array(cam.GetPosition(), float)
    foc_after = np.array(cam.GetFocalPoint(), float)
    assert np.allclose(_camera_dop(cam), dop_before, atol=1e-6)
    assert np.linalg.norm(pos_after - pos_before) > 1e-3
    assert np.allclose(pos_after - pos_before, foc_after - foc_before, atol=1e-6)

    # Release LMB while MMB is still held -> returns to MMB orbit
    win._nav_release_left_early(_FakeIren(390, 260), "LeftButtonReleaseEvent")
    assert win._nav is not None and not win._nav.get("chord_left")
    win._nav_move(_FakeIren(440, 260), "MouseMoveEvent")
    assert not np.allclose(_camera_dop(cam), dop_before, atol=1e-4)

    # Release MMB -> cleanly ends drag
    win._nav_release(_FakeIren(440, 260), "MiddleButtonReleaseEvent")
    assert win._nav is None


# ------------------------------------------------------------------ 3. Two-Point Perspective Preservation
def test_two_point_perspective_stays_plumb_through_pan_and_zoom_and_only_orbit_exits(win):
    win.project.add_building(box(0, 0, 8, 6), 5.0, base_z=0.0)
    win._after_model_change()
    cam = win._main_camera()

    assert win.set_two_point_perspective(True)
    assert win._two_point_active is True
    assert abs(cam.GetFocalPoint()[2] - cam.GetPosition()[2]) < 1e-6
    assert np.allclose(cam.GetViewUp(), (0.0, 0.0, 1.0), atol=1e-6)

    # 1. Pan tool drag (including vertical dy) preserves 2PP and plumb verticals
    win.set_mode("pan")
    win._nav_left_early(_FakeIren(300, 200), "LeftButtonPressEvent")
    win._nav_move(_FakeIren(360, 290), "MouseMoveEvent")
    win._nav_release_left(_FakeIren(360, 290), "LeftButtonReleaseEvent")
    assert win._two_point_active is True
    assert abs(cam.GetFocalPoint()[2] - cam.GetPosition()[2]) < 1e-6
    assert np.allclose(cam.GetViewUp(), (0.0, 0.0, 1.0), atol=1e-6)

    # 2. MMB + Shift pan preserves 2PP
    win._nav_middle(_FakeIren(300, 200, shift=True), "MiddleButtonPressEvent")
    win._nav_move(_FakeIren(250, 140, shift=True), "MouseMoveEvent")
    win._nav_release(_FakeIren(250, 140, shift=True), "MiddleButtonReleaseEvent")
    assert win._two_point_active is True
    assert abs(cam.GetFocalPoint()[2] - cam.GetPosition()[2]) < 1e-6

    # 3. Wheel zoom toward off-horizon point preserves 2PP
    win.zoom_at(320, 120, 2.0)
    win.zoom_at(320, 120, -1.0)
    assert win._two_point_active is True
    assert abs(cam.GetFocalPoint()[2] - cam.GetPosition()[2]) < 1e-6
    assert np.allclose(cam.GetViewUp(), (0.0, 0.0, 1.0), atol=1e-6)

    # 4. Drag Zoom tool preserves 2PP
    win.set_mode("zoom")
    win._nav_left_early(_FakeIren(300, 200), "LeftButtonPressEvent")
    win._nav_move(_FakeIren(300, 260), "MouseMoveEvent")
    win._nav_release_left(_FakeIren(300, 260), "LeftButtonReleaseEvent")
    assert win._two_point_active is True
    assert abs(cam.GetFocalPoint()[2] - cam.GetPosition()[2]) < 1e-6

    # 5. Settled timer does NOT falsely cancel 2PP after pan/zoom
    win._camera_settled()
    assert win._two_point_active is True

    # 6. Orbit (even purely horizontal dy == 0) DOES exit 2PP
    win.set_mode("orbit")
    win._nav_left_early(_FakeIren(300, 200), "LeftButtonPressEvent")
    win._nav_move(_FakeIren(380, 200), "MouseMoveEvent")
    win._nav_release_left(_FakeIren(380, 200), "LeftButtonReleaseEvent")
    assert win._two_point_active is False


# ------------------------------------------------------------------ 4. Global Space -> Select Reflex & Shortcuts
def _send_space(widget):
    ev_ovr = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, Qt.Key_Space, Qt.NoModifier, " ")
    QtWidgets.QApplication.sendEvent(widget, ev_ovr)
    ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " ")
    QtWidgets.QApplication.sendEvent(widget, ev)


def test_global_space_returns_to_select_except_in_active_text_or_present(win):
    # From active tools on viewport
    for mode in ("line", "rect", "pushpull", "orbit", "eraser", "scalebld"):
        win.set_mode(mode)
        assert win.click_mode == mode
        _send_space(win.plotter.interactor)
        assert win.click_mode == "select"

    # From a non-text widget (e.g. a button inside MainWindow)
    btn = QtWidgets.QPushButton("Dummy", win)
    win.set_mode("rect")
    _send_space(btn)
    assert win.click_mode == "select"

    # From empty command line -> switches to Select
    win.set_mode("line")
    win.cmd_bar.edit.clear()
    _send_space(win.cmd_bar.edit)
    assert win.click_mode == "select"

    # Inside command line with active text -> does NOT switch to Select
    win.set_mode("line")
    win.cmd_bar.edit.setText("MOVE")
    _send_space(win.cmd_bar.edit)
    assert win.click_mode == "line"
    win.cmd_bar.edit.clear()

    # Inside a regular editable QLineEdit -> does NOT switch to Select
    edit = QtWidgets.QLineEdit(win)
    win.set_mode("pushpull")
    _send_space(edit)
    assert win.click_mode == "pushpull"

    # While presenting (Explore mode uses Space for Jump) -> does NOT switch to Select
    win.set_mode("line")
    win._present_state = {"test": True}
    try:
        assert win.is_presenting is True
        _send_space(win.plotter.interactor)
        assert win.click_mode == "line"
    finally:
        win._present_state = None


def test_core_sketchup_shortcuts_registered_without_conflict(win):
    # Select a building so selection-dependent actions like Make Component (G) are enabled
    b = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    win._set_selection({b.id}, set())

    expected = {
        "Space", "L", "R", "C", "A", "P", "F", "M", "Q", "S",
        "E", "B", "T", "O", "H", "Z", "Shift+Z", "G", "K",
    }
    by_key: dict[str, list[QtGui.QAction]] = {}
    for act in win.findChildren(QtGui.QAction):
        for seq in act.shortcuts():
            s = seq.toString()
            if s:
                by_key.setdefault(s, []).append(act)
    missing = expected - set(by_key)
    assert not missing, f"Missing SketchUp shortcuts: {sorted(missing)}"
    for key in expected:
        enabled = [a for a in by_key[key] if a.isEnabled()]
        assert len(enabled) == 1, f"Conflicting actions for {key}: {[a.text() for a in enabled]}"


# ------------------------------------------------------------------ 5. Scale -1 Mirror & Negative Scale
def test_negative_scale_preserves_outward_winding_on_prisms_solids_roofs_and_models():
    prj = Project()
    # 1. Plain prism building (asymmetric L-shape)
    lshape = Polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 5), (0, 5)])
    b_prism = prj.add_building(lshape, 4.0, base_z=0.0)
    # 2. Solid building (shaped)
    b_solid = prj.add_building(lshape, 4.0, base_z=0.0)
    prj.buildings = [
        b if b.id != b_solid.id else b.__class__(
            polygon=b.polygon, base_z=b.base_z, roof_z=b.roof_z, id=b.id,
            solid=Solid.from_prism(lshape, 0.0, 4.0),
        )
        for b in prj.buildings
    ]
    # 3. Building with pitched roof
    b_roof = prj.add_building(box(10, 0, 16, 4), 3.0, base_z=0.0)
    prj.set_roof(b_roof.id, RoofSpec(kind="gable", pitch=30.0))
    # 4. Imported 3D ModelObject (unit cube with outward CCW triangles)
    cube_solid = Solid.from_prism(box(0, 0, 2, 2), 0.0, 2.0)
    cv, ct, _ = cube_solid.triangles()
    m = prj._add_geo_model("Cube", [MeshPart(name="box", vertices=cv, faces=ct, color=(200, 200, 200))], "test")

    # Test single-axis mirror (-1, 1, 1), Z mirror (1, 1, -1), and uniform negative (-1, -1, -1)
    for factor in ((-1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (-1.0, -1.0, -1.0), (-0.5, 1.0, 1.0)):
        undo_before = len(prj._undo)
        st.stretch_items(prj, [b_prism.id, b_solid.id, b_roof.id], [m.id], factor, (0.0, 0.0, 0.0))
        assert len(prj._undo) == undo_before + 1

        np_prism = prj.building(b_prism.id)
        assert np_prism.polygon.exterior.is_ccw
        assert np_prism.base_z < np_prism.roof_z
        assert _prism_box_mesh_volume(np_prism) > 0.0

        np_solid = prj.building(b_solid.id)
        assert np_solid.solid is not None
        assert np_solid.base_z < np_solid.roof_z
        assert _solid_signed_volume(np_solid.solid) > 0.0

        np_roof = prj.building(b_roof.id)
        assert np_roof.roof is not None
        assert _solid_signed_volume(np_roof.roof.solid) > 0.0

        nm = prj.model(m.id)
        assert nm.mirrored == (np.prod(factor) < 0)
        parts = nm.world_parts()
        _name, mv, mf, *_rest = parts[0]
        assert _signed_volume_tris(mv, mf) > 0.0

        # Undo restores exact original state
        assert prj.undo()
        assert prj.building(b_prism.id).polygon.bounds == pytest.approx(lshape.bounds)
        assert prj.building(b_prism.id).base_z == pytest.approx(0.0)
        assert prj.building(b_prism.id).roof_z == pytest.approx(4.0)


def test_solid_scaled_z_negative_keeps_positive_volume():
    s = Solid.from_prism(box(0, 0, 4, 3), 0.0, 5.0)
    flipped = s.scaled_z(0.0, -1.0)
    assert _solid_signed_volume(flipped) == pytest.approx(60.0)
    assert flipped.vertices[:, 2].min() == pytest.approx(-5.0)
    assert flipped.vertices[:, 2].max() == pytest.approx(0.0)


def test_scale_grip_typed_minus_one_mirrors_with_undo_and_redo(win):
    lshape = Polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 5), (0, 5)])
    b = win.project.add_building(lshape, 4.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    win._set_selection({b.id}, set())
    win.set_mode("scalebld")

    # Simulate dragging the east (+X) grip slightly, releasing, then typing "-1"
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([6.0, 5.0, 4.0])
    key = (1, 0, 0)
    a = st.anchor(lo, hi, key)
    win.project.checkpoint()
    base = win.project.item_pose([b.id], [])
    win._grip_last = {
        "target": ("items", (b.id,), ()), "base": base, "lo": lo, "hi": hi,
        "frame": win._grip_box[2], "pad": 0.0, "key": key, "a": a, "uniform": False,
        "f": np.array([1.2, 1.0, 1.0]), "top": win.project._undo[-1],
    }

    assert win._grip_typed("-1")
    assert "Red scale -1.00 (Mirrored)" in win.statusBar().currentMessage()
    nb = win.project.building(b.id)
    assert nb.polygon.bounds == pytest.approx((-6.0, 0.0, 0.0, 5.0))
    assert nb.polygon.exterior.is_ccw
    assert _prism_box_mesh_volume(nb) > 0.0

    # Undo & Redo
    assert win.project.undo()
    assert win.project.building(b.id).polygon.bounds == pytest.approx((0.0, 0.0, 6.0, 5.0))
    assert win.project.redo()
    assert win.project.building(b.id).polygon.bounds == pytest.approx((-6.0, 0.0, 0.0, 5.0))


# ------------------------------------------------------------------ 6. Eraser Modifier Triad
def test_eraser_modifier_triad_erase_shift_hide_ctrl_soften_ctrl_shift_unsoften(win, monkeypatch):
    b1 = win.project.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    b2 = win.project.add_building(box(10, 0, 14, 4), 3.0, base_z=0.0)
    win._after_model_change()

    edge_a, edge_b = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.0])
    key = mark_key(edge_a, edge_b)

    hit_state = {"bid": b1.id, "edge": (edge_a, edge_b)}
    monkeypatch.setattr(
        win, "_model_hit",
        lambda x, y: None if hit_state["bid"] is None else {
            "bid": hit_state["bid"], "mid": None, "roof": False,
            "pos": np.zeros(3), "normal": np.array([0.0, -1.0, 0.0]),
        },
    )
    monkeypatch.setattr(win, "_su_edge_near", lambda x, y, bid: hit_state["edge"])
    monkeypatch.setattr(win, "_sticker_at", lambda x, y: None)
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_su_alt_held", lambda: False)

    win.set_mode("eraser")

    # 1. Ctrl+click -> Soften edge (not drawn, building preserved)
    assert win.click_at(100, 100, ctrl=True, shift=False)
    s = _solid_of(win.project.building(b1.id))
    assert s.marks == {key: "soft"}
    assert key not in _drawn_edge_keys(s)
    assert win.project.building(b1.id) is not None

    # 2. Ctrl+Shift+click -> Unsoften edge (shown again as "hard")
    assert win.click_at(100, 100, ctrl=True, shift=True)
    s = _solid_of(win.project.building(b1.id))
    assert s.marks == {key: "hard"}
    assert key in _drawn_edge_keys(s)

    # Second Ctrl+Shift+click resets the mark back to normal
    assert win.click_at(100, 100, ctrl=True, shift=True)
    assert not _solid_of(win.project.building(b1.id)).marks

    # 3. Shift+click directly on an edge -> Hide edge (not drawn, building NOT erased or hidden)
    assert win.click_at(100, 100, ctrl=False, shift=True)
    s = _solid_of(win.project.building(b1.id))
    assert s.marks == {key: "hidden"}
    assert key not in _drawn_edge_keys(s)
    assert b1.id not in win.hidden_ids
    assert win.project.building(b1.id) is not None

    # Unhide All restores hidden edge
    assert win.unhide_all() >= 1
    assert not _solid_of(win.project.building(b1.id)).marks

    # 4. Shift+click on building face (not near an edge) -> Hide building object (NOT erased)
    hit_state["edge"] = None
    assert win.click_at(100, 100, ctrl=False, shift=True)
    assert b1.id in win.hidden_ids
    assert win.project.building(b1.id) is not None
    win.unhide_all()
    assert b1.id not in win.hidden_ids

    # 5. Shift+click on empty space -> does NOT erase anything
    hit_state["bid"] = None
    assert not win.click_at(100, 100, ctrl=False, shift=True)
    assert len(win.project.buildings) == 2

    # 6. Normal click (no modifiers) on an edge of it -> the edge goes with the two faces that meet on it, as in
    #    SketchUp (the owner's video of 18 December); the building stays, open, and one undo closes it again
    faces = len(_solid_of(win.project.building(b2.id)).faces)
    monkeypatch.setattr(win, "_er_on_edge", lambda x, y, hit, outline=True: ("building", hit["bid"]))
    monkeypatch.setattr(win, "_er_segment", lambda *a, **k: (edge_a + [10, 0, 0], edge_b + [10, 0, 0], np.array([10.0, 0.0, 1.5])))
    hit_state["bid"] = b2.id
    assert win.click_at(100, 100, ctrl=False, shift=False)
    assert len(_solid_of(win.project.building(b2.id)).faces) == faces - 2
    win.undo()
    assert len(_solid_of(win.project.building(b2.id)).faces) == faces
    assert win.project.building(b1.id) is not None
