"""Tests for Bug Report 6 (Push/Pull on an extruded/cut box on a free pitched roof must NOT trigger
parametric ridge lowering or roof-side stretching that wipes out the box) AND Vertical / Custom-Angle
Push/Pull on sloped roofs (Solid.push_pull direction, Up/V toggle, VCB `3 @0`, `3 @15`, `3 @25`, `3 v`, copy)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import roofs
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import FaceError, Solid, face_axes
from postterra_sketchmapper.ui.facetools import parse_push_pull_input, push_direction_for_angle
from postterra_sketchmapper.ui.roofobject import roof_face_is_solid_push

# Simple deterministic screen <-> ray mapping (same convention as test_free_roof_window.py)
D = np.array([-0.3, 1.0, -0.3]) / np.linalg.norm([-0.3, 1.0, -0.3])


def _screen(p):
    x, y, z = (float(c) for c in np.asarray(p, float)[:3])
    return 100.0 * x + 30.0 * y, 100.0 * z + 30.0 * y, y


def _ray(sx, sy):
    return np.array([sx / 100.0, 0.0, sy / 100.0]) - 100.0 * D, D


def _event(win, name, x, y, ctrl=False):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(round(x)), int(round(y)), int(ctrl), 0)
    iren.InvokeEvent(name)


def _drag_world(win, start_world, delta_world, ctrl=False):
    """Drag from *start_world* to *start_world + delta_world* through the real window drag handlers."""
    a = _screen(start_world)[:2]
    b = _screen(np.asarray(start_world, float) + np.asarray(delta_world, float))[:2]
    _event(win, "LeftButtonPressEvent", *a, ctrl=ctrl)
    _event(win, "MouseMoveEvent", (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, ctrl=ctrl)
    _event(win, "MouseMoveEvent", *b, ctrl=ctrl)
    _event(win, "LeftButtonReleaseEvent", *b, ctrl=ctrl)
    QtWidgets.QApplication.processEvents()


def _send_key(win, key, text=""):
    """Deliver a ShortcutOverride + KeyPress pair to the 3D interactor, matching Qt's real dispatch."""
    it = win.plotter.interactor
    so = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, key, QtCore.Qt.NoModifier, text)
    QtWidgets.QApplication.sendEvent(it, so)
    kp = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier, text)
    QtWidgets.QApplication.sendEvent(it, kp)
    QtWidgets.QApplication.processEvents()


def _south_hip_slope(solid: Solid):
    """Return (face_idx, normal, centroid, u, v) for the south-facing slope of a hip roof."""
    N = solid.normals()
    sf = next(i for i in range(len(solid.faces)) if N[i][1] < -0.2 and N[i][2] > 0.5)
    n = N[sf]
    c = solid.centroid(sf)
    u, v = face_axes(n)
    return sf, n, c, u, v


def _rect_on_slope(c, u, v, hw=2.0, hh=1.5):
    return [c - hw * u - hh * v, c + hw * u - hh * v, c + hw * u + hh * v, c - hw * u + hh * v]


@pytest.fixture
def hip_win(qapp, tmp_path, monkeypatch):
    """Offscreen MainWindow with a 14.56 x 19.28 x 6 m building and a free 25 deg Hip roof (exact Bug 6 setup)."""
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
    b = w.project.add_building(box(0.0, 0.0, 14.56, 19.28), 6.0, base_z=0.0)
    w.project.set_roof(b.id, RoofSpec("hip", pitch=25.0))
    w._after_model_change()
    w.bid = b.id
    w.hit = None
    w._model_hit = lambda x, y: w.hit
    yield w
    w._may_close = lambda: True
    w.close()


# =========================================================================== 1. Solid.push_pull direction unit tests
def test_solid_push_pull_vertical_on_25_deg_hip_roof():
    """Vertical Push/Pull (direction=(0, 0, 1)) on a 25 deg hip roof produces a closed, outward-facing manifold
    solid with strictly vertical extruded walls (|n_z| < 1e-6) and exact height & volume."""
    piece = roofs.build(RoofSpec("hip", pitch=25.0), box(0.0, 0.0, 14.56, 19.28), 6.0)
    s0 = piece.solid
    sf, n, c, u, v = _south_hip_slope(s0)
    pts = _rect_on_slope(c, u, v, hw=1.5, hh=1.0)
    s1 = s0.draw_on_face(sf, pts)
    rf = s1.face_at(c, n)
    assert rf is not None

    height = 3.0
    before_verts = s1.vertices[s1.faces[rf][0]].copy()
    area = s1.area(rf)
    s2 = s1.push_pull(rf, height, direction=(0, 0, 1))

    assert s2.is_closed()
    expected_dv = area * height * math.cos(math.radians(25.0))
    assert s2.volume() - s1.volume() == pytest.approx(expected_dv, abs=1e-5)

    # All 4 newly created side walls must be strictly vertical (|n_z| < 1e-6)
    new_faces = list(range(len(s1.faces), len(s2.faces)))
    assert len(new_faces) == 4
    for f in new_faces:
        nf = s2.normal(f)
        assert abs(float(nf[2])) < 1e-6

    # Top face moved straight up by exact +3.0 m in Z, with identical X/Y coordinates
    top_f = s2.face_at(c + np.array([0.0, 0.0, height]), n)
    assert top_f is not None
    top_pts = s2.vertices[s2.faces[top_f][0]]
    assert np.allclose(np.sort(top_pts[:, 2]), np.sort(before_verts[:, 2] + height), atol=1e-6)
    assert np.allclose(np.sort(top_pts[:, 0]), np.sort(before_verts[:, 0]), atol=1e-6)
    assert np.allclose(np.sort(top_pts[:, 1]), np.sort(before_verts[:, 1]), atol=1e-6)


def test_solid_push_pull_vertical_stretch_copy_and_cut_through():
    """Subsequent vertical pull stretches vertical walls cleanly; copy=True leaves a seam; negative pull cuts
    a closed vertical shaft straight through the sloped roof slab."""
    piece = roofs.build(RoofSpec("hip", pitch=25.0), box(0.0, 0.0, 14.56, 19.28), 6.0)
    sf, n, c, u, v = _south_hip_slope(piece.solid)
    s1 = piece.solid.draw_on_face(sf, _rect_on_slope(c, u, v, hw=1.2, hh=1.0))
    rf = s1.face_at(c, n)

    s_up = s1.push_pull(rf, 2.0, direction=(0, 0, 1))
    top_f = s_up.face_at(c + np.array([0.0, 0.0, 2.0]), n)
    # Pulling straight up again stretches the 4 vertical walls (face count unchanged)
    s_stretch = s_up.push_pull(top_f, 1.5, direction=(0, 0, 1))
    assert s_stretch.is_closed() and len(s_stretch.faces) == len(s_up.faces)

    # Pulling with copy=True leaves the old seam and adds 4 new vertical walls
    s_copy = s_up.push_pull(top_f, 1.5, copy=True, direction=(0, 0, 1))
    assert s_copy.is_closed() and len(s_copy.faces) == len(s_up.faces) + 4
    for f in range(len(s_up.faces), len(s_copy.faces)):
        assert abs(float(s_copy.normal(f)[2])) < 1e-6

    # Pushing straight down through the 0.2 m thick sloped slab cuts a clean vertical hole
    s_hole = s1.push_pull(rf, -1.0, direction=(0, 0, 1))
    assert s_hole.is_closed() and s_hole.volume() < s1.volume()


def test_solid_push_pull_rejects_direction_too_flat():
    """A direction with d @ n <= 0.15 (parallel or opposite to the face) raises FaceError."""
    piece = roofs.build(RoofSpec("hip", pitch=25.0), box(0.0, 0.0, 10.0, 10.0), 6.0)
    sf, n, c, u, v = _south_hip_slope(piece.solid)
    s1 = piece.solid.draw_on_face(sf, _rect_on_slope(c, u, v, hw=1.0, hh=1.0))
    rf = s1.face_at(c, n)
    with pytest.raises(FaceError):
        s1.push_pull(rf, 2.0, direction=u)  # parallel to the face (u @ n == 0)
    with pytest.raises(FaceError):
        s1.push_pull(rf, 2.0, direction=-n)  # opposite to normal


def test_solid_push_pull_custom_angle_15_deg():
    """Extruding along push_direction_for_angle(n, 15) creates walls tilted exactly 15 deg from vertical."""
    piece = roofs.build(RoofSpec("hip", pitch=25.0), box(0.0, 0.0, 14.56, 19.28), 6.0)
    sf, n, c, u, v = _south_hip_slope(piece.solid)
    s1 = piece.solid.draw_on_face(sf, _rect_on_slope(c, u, v, hw=1.5, hh=1.0))
    rf = s1.face_at(c, n)
    d15 = push_direction_for_angle(n, 15.0)
    assert math.degrees(math.acos(float(d15[2]))) == pytest.approx(15.0, abs=1e-6)

    s2 = s1.push_pull(rf, 3.0, direction=d15)
    assert s2.is_closed()
    top_f = s2.face_at(c + d15 * 3.0, n)
    assert top_f is not None
    # Every newly added side face contains d15 in its plane (normal perpendicular to d15)
    for f in range(len(s1.faces), len(s2.faces)):
        assert abs(float(s2.normal(f) @ d15)) < 1e-6


# =========================================================================== 2. VCB parser unit tests
@pytest.mark.parametrize("text,expected", [
    ("3 @0", (3.0, "angle", 0.0, None)),
    ("3 @25", (3.0, "angle", 25.0, None)),
    ("3.5 @15°", (3.5, "angle", 15.0, None)),
    ("-2 @-10deg", (-2.0, "angle", -10.0, None)),
    ("3 v", (3.0, "vertical", 0.0, None)),
    ("3v", (3.0, "vertical", 0.0, None)),
    ("300cm v", (3.0, "vertical", 0.0, None)),
    ("2.5 vertical", (2.5, "vertical", 0.0, None)),
    ("3 n", (3.0, "normal", None, None)),
    ("3 @15 copy", (3.0, "angle", 15.0, True)),
    ("3 v copy", (3.0, "vertical", 0.0, True)),
    ("copy 3 @0", (3.0, "angle", 0.0, True)),
    ("3 copy", (3.0, None, None, True)),
    ("@15", (None, "angle", 15.0, None)),
])
def test_parse_push_pull_input_valid(text, expected):
    parsed = parse_push_pull_input(text)
    assert parsed is not None
    dist, mode, ang, cp = expected
    assert parsed["mode"] == mode and parsed["copy"] is cp
    if dist is None:
        assert parsed["distance"] is None
    else:
        assert parsed["distance"] == pytest.approx(dist)
    if ang is None:
        assert parsed["angle_deg"] is None
    else:
        assert parsed["angle_deg"] == pytest.approx(ang)


@pytest.mark.parametrize("text", ["", "3", "2.5m", "5x", "@4,3", "copy", "line", "hello"])
def test_parse_push_pull_input_ignores_plain_and_other_commands(text):
    assert parse_push_pull_input(text) is None


# =========================================================================== 3. Bug Report 6 exact repro (UI)
def test_bug6_cut_box_on_hip_roof_push_top_and_side_never_wipes_box(hip_win):
    """Exact Bug Report 6 repro: free 25 deg Hip roof + Cut-extruded rectangular box on one slope.
    1) Dragging Push/Pull on the box's TOP face pushes ONLY that top face (does NOT lower ridge or wipe box!).
    2) Dragging Push/Pull on the box's SIDE face pushes ONLY that side face (does NOT stretch roof!).
    3) Dragging Push/Pull on the unedited opposite slope NEVER silently erases the box!"""
    w = hip_win
    b0 = w.project.building(w.bid)
    sf, n, c, u, v = _south_hip_slope(b0.roof.solid)
    pts = _rect_on_slope(c, u, v, hw=2.0, hh=1.5)  # 4 m x 3 m rectangle (area 12 m^2)

    # Create extruded box via Cut tool (keeps spec.kind == "hip", parametric == True, adds CutZone!)
    nb = w.project.cut_shape(w.bid, c, n, pts, 4.0)
    w._after_model_change()
    w.select_roof(w.bid)
    assert nb.roof.parametric and len(nb.roof.solid.zones) == 1
    assert roof_face_is_solid_push(nb.roof, nb.roof.solid.face_at(c + n * 4.0, n))

    # --- 1) Push/Pull the TOP face of the extruded box down by -0.5 m ---
    top_c = c + n * 4.0
    vol_before = nb.roof.solid.volume()
    eaves_before = (float(nb.roof.solid.vertices[:, 0].min()), float(nb.roof.solid.vertices[:, 0].max()))
    w.hit = {"bid": w.bid, "mid": None, "pos": top_c, "normal": n, "roof": True}
    w.set_mode("pushpull")
    steps = len(w.project._undo)
    _drag_world(w, top_c, -0.5 * n)

    b1 = w.project.building(w.bid)
    assert len(w.project._undo) == steps + 1
    assert b1.roof.solid.is_closed()
    # Box top moved ~-0.5 m along n (within 1-pixel drag rounding) -> volume decreased by ~6.0 m^3 (NOT wiped out!)
    assert b1.roof.solid.volume() - vol_before == pytest.approx(-6.0, abs=0.25)
    assert b1.roof.solid.face_at(c + n * 3.5, n, tol=0.05) is not None
    assert "ridge" not in w.statusBar().currentMessage().lower()

    # --- 2) Push/Pull a SIDE face of the extruded box in by -1.0 m ---
    side_c = c + 2.0 * u + n * 1.75
    vol_before_side = b1.roof.solid.volume()
    w.hit = {"bid": w.bid, "mid": None, "pos": side_c, "normal": u, "roof": True}
    _drag_world(w, side_c, -1.0 * u)

    b2 = w.project.building(w.bid)
    assert b2.roof.solid.is_closed()
    # Side face area ~ 3.0 * 3.5 = 10.5 m^2 -> pushed in ~1.0 m decreases volume by ~10.5 m^3
    assert b2.roof.solid.volume() - vol_before_side == pytest.approx(-10.5, abs=0.35)
    # Roof outer X eaves did NOT shrink (it pushed the box side, NOT the roof's side!)
    eaves_after = (float(b2.roof.solid.vertices[:, 0].min()), float(b2.roof.solid.vertices[:, 0].max()))
    assert eaves_after == pytest.approx(eaves_before, abs=1e-5)
    assert "roof's side" not in w.statusBar().currentMessage().lower()

    # Undo restores cleanly step by step
    w.project.undo()
    assert w.project.building(w.bid).roof.solid.volume() == pytest.approx(vol_before_side, abs=1e-4)
    w.project.undo()
    assert w.project.building(w.bid).roof.solid.volume() == pytest.approx(vol_before, abs=1e-4)

    # --- 3) Dragging the UNEDITED opposite roof slope still preserves the box ---
    b_cut = w.project.building(w.bid)
    N_all = b_cut.roof.solid.normals()
    nf = next(i for i in range(len(b_cut.roof.solid.faces)) if N_all[i][1] > 0.2 and N_all[i][2] > 0.5)
    nc = b_cut.roof.solid.centroid(nf)
    nn = N_all[nf]
    w.hit = {"bid": w.bid, "mid": None, "pos": nc, "normal": nn, "roof": True}
    _drag_world(w, nc, 0.3 * nn)
    b3 = w.project.building(w.bid)
    assert b3.roof.solid.is_closed()
    # The extruded box's top face is STILL present and intact!
    assert b3.roof.solid.face_at(top_c, n, tol=0.02) is not None


def test_bug6_drawn_rect_and_push_pull_box_on_free_hip_roof(hip_win):
    """Drawing a rectangle on a free Hip roof -> Push/Pull out into a box -> Push/Pull top face AND side face
    pushes each face cleanly without stretching the whole roof."""
    w = hip_win
    b0 = w.project.building(w.bid)
    sf, n, c, u, v = _south_hip_slope(b0.roof.solid)
    pts = _rect_on_slope(c, u, v, hw=1.5, hh=1.0)  # 3 m x 2 m = 6 m^2

    w.project.draw_on_face(w.bid, c, n, pts)
    w._after_model_change()
    w.select_roof(w.bid)
    vol0 = w.project.building(w.bid).roof.solid.volume()

    # Pull drawn rectangle out 3.0 m
    w.hit = {"bid": w.bid, "mid": None, "pos": c, "normal": n, "roof": True}
    w.set_mode("pushpull")
    _drag_world(w, c, 3.0 * n)
    b1 = w.project.building(w.bid)
    assert b1.roof.solid.is_closed()
    assert b1.roof.solid.volume() - vol0 == pytest.approx(6.0 * 3.0, abs=0.25)

    # Push top face down ~0.8 m
    top_c = c + 3.0 * n
    w.hit = {"bid": w.bid, "mid": None, "pos": top_c, "normal": n, "roof": True}
    _drag_world(w, top_c, -0.8 * n)
    b2 = w.project.building(w.bid)
    assert b2.roof.solid.is_closed()
    assert b2.roof.solid.volume() - vol0 == pytest.approx(6.0 * 2.2, abs=0.3)

    # Push side face out ~0.5 m (side area ~ 2.0 * 2.2 = 4.4 m^2)
    side_c = c + 1.5 * u + 1.1 * n
    w.hit = {"bid": w.bid, "mid": None, "pos": side_c, "normal": u, "roof": True}
    _drag_world(w, side_c, 0.5 * u)
    b3 = w.project.building(w.bid)
    assert b3.roof.solid.is_closed()
    assert b3.roof.solid.volume() - b2.roof.solid.volume() == pytest.approx(4.4 * 0.5, abs=0.25)


# =========================================================================== 4. Vertical (Up / V) & Custom-Angle UI
def test_up_arrow_and_v_key_toggle_vertical_extrusion_on_sloped_roof(hip_win):
    """Pressing Up arrow or V during (or before) Push/Pull toggles Straight Up (+Z) vs Perpendicular with
    clear hints, does not trigger Plan view on V, and produces strictly vertical walls."""
    w = hip_win
    b0 = w.project.building(w.bid)
    sf, n, c, u, v = _south_hip_slope(b0.roof.solid)
    pts = _rect_on_slope(c, u, v, hw=1.5, hh=1.0)
    w.project.draw_on_face(w.bid, c, n, pts)
    w._after_model_change()
    w.select_roof(w.bid)
    vol0 = w.project.building(w.bid).roof.solid.volume()
    faces_before = len(w.project.building(w.bid).roof.solid.faces)

    hints = []
    w._hint = hints.append
    w.set_mode("pushpull")

    # Arm Straight Up with V key (must NOT switch view to Top!)
    _send_key(w, QtCore.Qt.Key_V, "v")
    assert w._push_vertical is True
    assert "Straight Up" in hints[-1]
    assert w.main_view.kind != "Top"

    # Toggle back OFF with Up arrow, then start a drag and toggle ON mid-drag with Up arrow
    _send_key(w, QtCore.Qt.Key_Up)
    assert w._push_vertical is False
    assert "Perpendicular" in hints[-1]

    w.hit = {"bid": w.bid, "mid": None, "pos": c, "normal": n, "roof": True}
    a = _screen(c)[:2]
    b_up = _screen(c + np.array([0.0, 0.0, 3.0]))[:2]
    _event(w, "LeftButtonPressEvent", *a)
    assert w._drag is not None and w._drag.get("push_dir") is None
    _event(w, "MouseMoveEvent", *b_up)
    # Toggle Straight Up mid-drag with Up arrow
    _send_key(w, QtCore.Qt.Key_Up)
    assert w._drag.get("push_vertical") is True
    assert np.allclose(w._drag.get("push_dir"), [0.0, 0.0, 1.0])
    assert "Straight Up" in hints[-1]
    # Re-move at +3 m straight up and release
    _event(w, "MouseMoveEvent", *b_up)
    _event(w, "LeftButtonReleaseEvent", *b_up)
    QtWidgets.QApplication.processEvents()

    rs = w.project.building(w.bid).roof.solid
    assert rs.is_closed()
    assert len(rs.faces) == faces_before + 4
    for f in range(faces_before, len(rs.faces)):
        assert abs(float(rs.normal(f)[2])) < 1e-6
    expected_dv = 6.0 * 3.0 * math.cos(math.radians(25.0))
    assert rs.volume() - vol0 == pytest.approx(expected_dv, abs=0.25)


def test_vcb_custom_angle_and_vertical_push_pull_on_sloped_roof(hip_win):
    """Typing `3 @15`, `3 @0`, `3 v`, `3 @25`, `3 @15 copy`, and plain `4` after a sloped roof drag produces
    exact geometry and stays a single undo step."""
    w = hip_win
    b0 = w.project.building(w.bid)
    sf, n, c, u, v = _south_hip_slope(b0.roof.solid)
    pts = _rect_on_slope(c, u, v, hw=1.5, hh=1.0)
    w.project.draw_on_face(w.bid, c, n, pts)
    w._after_model_change()
    w.select_roof(w.bid)
    rs0 = w.project.building(w.bid).roof.solid
    vol0, faces0 = rs0.volume(), len(rs0.faces)

    w.hit = {"bid": w.bid, "mid": None, "pos": c, "normal": n, "roof": True}
    w.set_mode("pushpull")
    steps = len(w.project._undo)
    _drag_world(w, c, 2.0 * n)
    assert len(w.project._undo) == steps + 1

    # 1) Type `3 @0`: 3 m straight up, 0 deg from vertical
    w._cmd_submit("3 @0")
    rs_0 = w.project.building(w.bid).roof.solid
    assert rs_0.is_closed() and len(w.project._undo) == steps + 1
    assert rs_0.face_at(c + np.array([0.0, 0.0, 3.0]), n, tol=1e-3) is not None
    for f in range(faces0, len(rs_0.faces)):
        assert abs(float(rs_0.normal(f)[2])) < 1e-6

    # 2) Type `3 @15`: 3 m tilted 15 deg from vertical
    w._cmd_submit("3 @15")
    rs_15 = w.project.building(w.bid).roof.solid
    d15 = push_direction_for_angle(n, 15.0)
    assert rs_15.is_closed() and len(w.project._undo) == steps + 1
    assert rs_15.face_at(c + d15 * 3.0, n, tol=1e-3) is not None
    expected_dv15 = 6.0 * 3.0 * float(d15 @ n)
    assert rs_15.volume() - vol0 == pytest.approx(expected_dv15, abs=1e-4)
    for f in range(faces0, len(rs_15.faces)):
        assert abs(float(rs_15.normal(f) @ d15)) < 1e-6

    # 3) Type `3 @25`: matches exact perpendicular to the 25 deg roof slope
    w._cmd_submit("3 @25")
    rs_25 = w.project.building(w.bid).roof.solid
    assert rs_25.is_closed()
    assert rs_25.face_at(c + n * 3.0, n, tol=1e-3) is not None
    assert rs_25.volume() - vol0 == pytest.approx(6.0 * 3.0, abs=1e-4)

    # 4) Type `3 v`: 3 m vertical
    w._cmd_submit("3 v")
    rs_v = w.project.building(w.bid).roof.solid
    assert rs_v.is_closed()
    assert rs_v.face_at(c + np.array([0.0, 0.0, 3.0]), n, tol=1e-3) is not None
    for f in range(faces0, len(rs_v.faces)):
        assert abs(float(rs_v.normal(f)[2])) < 1e-6

    # 5) Plain number `4` keeps the vertical direction from `3 v`!
    w._cmd_submit("4")
    rs_4 = w.project.building(w.bid).roof.solid
    assert rs_4.is_closed()
    assert rs_4.face_at(c + np.array([0.0, 0.0, 4.0]), n, tol=1e-3) is not None
    for f in range(faces0, len(rs_4.faces)):
        assert abs(float(rs_4.normal(f)[2])) < 1e-6

    # 6) Pull the top of that vertical chimney again with `2 @15 copy` (copy + angled!)
    top_c = c + np.array([0.0, 0.0, 4.0])
    faces_top = len(rs_4.faces)
    w.hit = {"bid": w.bid, "mid": None, "pos": top_c, "normal": n, "roof": True}
    _drag_world(w, top_c, 1.0 * n)
    w._cmd_submit("2 @15 copy")
    rs_cp = w.project.building(w.bid).roof.solid
    assert rs_cp.is_closed()
    assert rs_cp.face_at(top_c + d15 * 2.0, n, tol=1e-3) is not None
    # With copy=True all 4 edges create new side faces tilted at 15 deg
    assert len(rs_cp.faces) == faces_top + 4
    for f in range(faces_top, len(rs_cp.faces)):
        assert abs(float(rs_cp.normal(f) @ d15)) < 1e-6
