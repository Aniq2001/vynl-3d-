"""Tests for Free 3D Move (X/Y/Z + 3D surface snapping), 3D Tilt/Rotate (Pitch/Roll/Yaw + Elevation),
enhanced SelectMove vertical drag & fine Z nudging, VCB 3D coordinate parsing, and the floating FreeMoveBar widget."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.appearance import preset as theme_preset
from postterra_sketchmapper.ui.freemove_tools import (
    FreeMoveBar,
    FreeMoveTools,
    align_model_to_slope,
    free_move_delta,
    model_euler_angles,
    parse_3d_move_text,
    parse_elevation_text,
    rotate_models_3d,
    rotation_matrix_3d,
    set_model_angles,
    set_model_elevation,
)
from postterra_sketchmapper.ui.selectmove import SelectMove


# =========================================================================== 1. free_move_delta
def test_free_move_delta_snaps_3d_onto_target_surface():
    start = np.array([1.0, 2.0, 0.05])
    rafter_hit = np.array([4.25, 2.0, 3.85])  # hit on an A-frame truss rafter 3.85 m high
    delta = free_move_delta(
        start,
        ray_origin=(0.0, -10.0, 5.0),
        ray_dir=(0.3, 1.0, -0.1),
        view_dir=(0.0, 1.0, -0.3),
        snap_pos=rafter_hit,
        free_3d=True,
        step=0.25,  # object snap must NOT be quantized off the rafter!
    )
    assert np.allclose(start + delta, rafter_hit)
    assert delta[2] == pytest.approx(3.80)


def test_free_move_delta_camera_parallel_plane_in_open_space():
    start = np.array([0.0, 0.0, 1.0])
    cam_pos = np.array([0.0, -10.0, 1.0])
    view_dir = np.array([0.0, 1.0, 0.0])  # looking straight +Y
    # Mouse ray angled upward and to the right -> should lift in +Z and move +X, keeping Y = 0
    ray_dir = np.array([2.0, 10.0, 3.0])
    delta = free_move_delta(start, cam_pos, ray_dir, view_dir, free_3d=True, step=0.0)
    assert np.allclose(delta, [2.0, 0.0, 3.0], atol=1e-9)
    # Must lie strictly on the camera-parallel plane through start_pos
    assert float(np.dot(delta, view_dir)) == pytest.approx(0.0, abs=1e-9)

    # With step quantization
    delta_q = free_move_delta(start, cam_pos, np.array([2.13, 10.0, 2.88]), view_dir, free_3d=True, step=0.25)
    assert np.allclose(delta_q, [2.25, 0.0, 3.0], atol=1e-9)


def test_free_move_delta_horizontal_mode_preserves_current_elevation():
    start = np.array([2.0, 3.0, 2.45])  # already elevated at z = 2.45 m
    cam_pos = np.array([2.0, -7.0, 12.45])
    # Ray hitting (5.0, 8.0, 2.45)
    target = np.array([5.0, 8.0, 2.45])
    ray_dir = target - cam_pos
    delta = free_move_delta(start, cam_pos, ray_dir, (0.0, 1.0, -1.0), free_3d=False, step=0.0)
    assert np.allclose(delta, [3.0, 5.0, 0.0], atol=1e-9)
    assert (start + delta)[2] == pytest.approx(2.45)  # never drops back to z=0!

    # Even with a snap_pos at different Z, free_3d=False preserves current elevation
    delta_snap = free_move_delta(
        start, cam_pos, ray_dir, (0.0, 1.0, -1.0),
        snap_pos=(6.0, 9.0, 7.5), free_3d=False,
    )
    assert np.allclose(delta_snap, [4.0, 6.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("axis, expected_idx, target_offset", [
    ("x", 0, np.array([3.5, 0.0, 0.0])),
    ("y", 1, np.array([0.0, -2.25, 0.0])),
    ("z", 2, np.array([0.0, 0.0, 4.0])),
    ("red", 0, np.array([1.5, 0.0, 0.0])),
    ("green", 1, np.array([0.0, 2.0, 0.0])),
    ("blue", 2, np.array([0.0, 0.0, -1.25])),
])
def test_free_move_delta_axis_locks(axis, expected_idx, target_offset):
    start = np.array([1.0, 2.0, 1.5])
    cam_pos = np.array([-8.0, -9.0, 6.0])
    ray_dir = (start + target_offset) - cam_pos
    delta = free_move_delta(start, cam_pos, ray_dir, (1.0, 1.0, -0.4), axis_lock=axis, free_3d=True, step=0.25)
    assert np.allclose(delta, target_offset, atol=1e-6)
    for k in range(3):
        if k != expected_idx:
            assert delta[k] == pytest.approx(0.0, abs=1e-12)


def test_free_move_delta_handles_degenerate_rays_safely():
    # Ray parallel to camera plane / zero ray
    assert np.allclose(free_move_delta((0, 0, 0), (0, -5, 0), (0, 0, 0), (0, 1, 0)), [0, 0, 0])
    # Ray pointing away from start plane (behind camera)
    assert np.allclose(free_move_delta((0, 0, 0), (0, -5, 0), (0, -1, 0), (0, 1, 0), free_3d=True), [0, 0, 0])


# =========================================================================== 2. parse_3d_move_text
@pytest.mark.parametrize("text, expected", [
    ("0,0,2.5", (0.0, 0.0, 2.5)),
    ("0, 0, 2.5", (0.0, 0.0, 2.5)),
    ("1.2, -0.5, 3.0", (1.2, -0.5, 3.0)),
    ("[1, 2, 3]", (1.0, 2.0, 3.0)),
    ("<0, 50cm, 2500mm>", (0.0, 0.5, 2.5)),
    ("z=3.0", (0.0, 0.0, 3.0)),
    ("Z = 3.2", (0.0, 0.0, 3.2)),
    ("z = 450mm", (0.0, 0.0, 0.45)),
    ("z=-0.5", (0.0, 0.0, -0.5)),
])
def test_parse_3d_move_text_valid(text, expected):
    res = parse_3d_move_text(text)
    assert res is not None
    assert np.allclose(res, expected, atol=1e-9)


@pytest.mark.parametrize("text", [
    "",
    "   ",
    "abc",
    "3.5",          # plain single number belongs to existing drag-along-direction VCB
    "1.0, 2.0",     # 2D point, not 3D
    "1, 2, 3, 4",
    "z=",
    "z=abc",
    "1, 2, nan",
    "1, inf, 0",
])
def test_parse_3d_move_text_invalid(text):
    assert parse_3d_move_text(text) is None


def test_parse_elevation_text_distinguishes_exact_z():
    assert parse_elevation_text("z=3.2") == pytest.approx(3.2)
    assert parse_elevation_text("Z = 0") == pytest.approx(0.0)
    assert parse_elevation_text("z=45cm") == pytest.approx(0.45)
    assert parse_elevation_text("0, 0, 3.2") is None
    assert parse_elevation_text("bad") is None


# =========================================================================== 3. 3D Rotate / Tilt on instanced steel
def test_rotate_models_3d_independent_instanced_cpurlin_and_hollow_steel_with_undo():
    prj = Project()
    prj.new_scene()
    # Place TWO instanced copies of Galvanized C-Purlin and TWO of Hollow Steel Section
    _g1, c1 = ds.place_model(prj, "steel_cpurlin", (0.0, 0.0, 0.0))
    _g2, c2 = ds.place_model(prj, "steel_cpurlin", (5.0, 0.0, 0.0))
    _g3, h1 = ds.place_model(prj, "steel_hollow", (10.0, 0.0, 0.0))
    _g4, h2 = ds.place_model(prj, "steel_hollow", (15.0, 0.0, 0.0))

    # Confirm component instancing shares local MeshPart vertex arrays
    assert c1.parts[0].vertices is c2.parts[0].vertices
    assert h1.parts[0].vertices is h2.parts[0].vertices
    local_verts_snapshot = c1.parts[0].vertices.copy()

    c1_lo0, c1_hi0 = c1.bounds()
    c1_ctr0 = (c1_lo0 + c1_hi0) * 0.5
    c2_mat0 = c2.matrix.copy()
    h1_lo0, h1_hi0 = h1.bounds()
    h1_ctr0 = (h1_lo0 + h1_hi0) * 0.5
    h2_mat0 = h2.matrix.copy()

    # 1. Pitch X = 90° on c1 only (6 m length along Y stands straight up along Z!)
    undo_before = len(prj._undo)
    rotate_models_3d(prj, [c1.id], "x", 90.0)
    assert len(prj._undo) == undo_before + 1

    c1_lo, c1_hi = c1.bounds()
    assert (c1_hi[2] - c1_lo[2]) == pytest.approx(6.0, abs=1e-4)  # length now vertical!
    assert (c1_hi[1] - c1_lo[1]) == pytest.approx(0.10, abs=1e-4)  # web depth now along Y
    assert np.allclose((c1_lo + c1_hi) * 0.5, c1_ctr0, atol=1e-6)  # rotated about bbox centre
    # c2 MUST be completely untouched and local MeshPart vertices unmutated!
    assert np.allclose(c2.matrix, c2_mat0)
    assert np.allclose(c1.parts[0].vertices, local_verts_snapshot)

    # 2. Roll Y = 67° on c2 (different angle on second instanced copy!)
    rotate_models_3d(prj, [c2.id], "y", 67.0)
    p1, r1, y1 = model_euler_angles(c1)
    p2, r2, y2 = model_euler_angles(c2)
    assert p1 == pytest.approx(90.0, abs=1e-4) and r1 == pytest.approx(0.0, abs=1e-4)
    assert p2 == pytest.approx(0.0, abs=1e-4) and r2 == pytest.approx(67.0, abs=1e-4)

    # 3. Yaw Z = 90° on h1 (6 m length along Y turns along X), arbitrary 3D axis on h2
    rotate_models_3d(prj, [h1.id], "z", 90.0)
    h1_lo, h1_hi = h1.bounds()
    assert (h1_hi[0] - h1_lo[0]) == pytest.approx(6.0, abs=1e-4)
    assert np.allclose((h1_lo + h1_hi) * 0.5, h1_ctr0, atol=1e-6)
    assert np.allclose(h2.matrix, h2_mat0)

    rotate_models_3d(prj, [h2.id], (1.0, 1.0, 0.0), 45.0)
    assert not np.allclose(h2.matrix, h2_mat0)
    # Determinant of rotation part remains +1 (rigid transform, no shear/scale distortion)
    assert float(np.linalg.det(h2.matrix[:3, :3])) == pytest.approx(1.0, abs=1e-9)

    # 4. Single-step Undo rolls back each rotation cleanly without corrupting other copies
    assert prj.undo()  # undoes h2
    assert np.allclose(prj.model(h2.id).matrix, h2_mat0)
    assert prj.undo()  # undoes h1
    assert np.allclose(prj.model(h1.id).bounds()[0], h1_lo0, atol=1e-6)
    assert prj.undo()  # undoes c2
    assert np.allclose(prj.model(c2.id).matrix, c2_mat0)
    assert prj.undo()  # undoes c1
    assert np.allclose(prj.model(c1.id).bounds()[0], c1_lo0, atol=1e-6)
    assert np.allclose(prj.model(c1.id).bounds()[1], c1_hi0, atol=1e-6)


def test_align_model_to_slope_and_set_angles():
    prj = Project()
    prj.new_scene()
    _g, m = ds.place_model(prj, "steel_cpurlin", (2.0, 3.0, 1.0))

    align_model_to_slope(prj, [m.id], 25.0, axis="x")
    assert model_euler_angles(m)[0] == pytest.approx(25.0, abs=1e-4)

    # Switching slope preset sets exact 67° (does NOT add 25 + 67 = 92°!)
    align_model_to_slope(prj, [m.id], 67.0, axis="x")
    assert model_euler_angles(m)[0] == pytest.approx(67.0, abs=1e-4)

    # Combining Roll Y and Yaw Z preserves Pitch X
    set_model_angles(prj, [m.id], roll=15.0, yaw=30.0)
    p, r, y = model_euler_angles(m)
    assert (p, r, y) == pytest.approx((67.0, 15.0, 30.0), abs=1e-4)

    # Level Pitch & Roll back to 0° while keeping Yaw = 30°
    set_model_angles(prj, [m.id], pitch=0.0, roll=0.0)
    p, r, y = model_euler_angles(m)
    assert (p, r, y) == pytest.approx((0.0, 0.0, 30.0), abs=1e-4)


# =========================================================================== 4. set_model_elevation
def test_set_model_elevation_lift_and_drop_to_ground():
    prj = Project()
    prj.new_scene()
    _g, m = ds.place_model(prj, "steel_cpurlin", (1.0, 2.0, 0.0))
    assert m.bounds()[0][2] == pytest.approx(0.0, abs=1e-6)

    # Lift to z = 3.0 m
    undo_n = len(prj._undo)
    set_model_elevation(prj, [m.id], 3.0)
    assert len(prj._undo) == undo_n + 1
    assert m.bounds()[0][2] == pytest.approx(3.0, abs=1e-6)
    assert m.bounds()[1][2] == pytest.approx(3.10, abs=1e-4)

    # Drop back to ground z = 0.0 m
    set_model_elevation(prj, [m.id], 0.0)
    assert m.bounds()[0][2] == pytest.approx(0.0, abs=1e-6)

    # Tilt to 45° (dips below ground), then Drop to Ground puts lowest corner cleanly on Z = 0.0
    rotate_models_3d(prj, [m.id], "x", 45.0)
    assert m.bounds()[0][2] < -1.0
    set_model_elevation(prj, [m.id], 0.0)
    assert m.bounds()[0][2] == pytest.approx(0.0, abs=1e-6)

    # Undo restores tilted underground pose
    assert prj.undo()
    assert prj.model(m.id).bounds()[0][2] < -1.0


# =========================================================================== 5. SelectMove + FreeMoveTools integration
def test_select_move_alt_vertical_drag_and_fine_z_nudge():
    prj = Project()
    prj.new_scene()
    _g, m = ds.place_model(prj, "steel_cpurlin", (0.0, 0.0, 0.0))
    updates = []
    alt_state = {"held": True}

    host = SimpleNamespace(
        click_mode="select",
        project=prj,
        _drag=None,
        _draw_pts=[],
        _nudge_undo=None,
        _free_3d=True,
        hint=None,
        plotter=SimpleNamespace(
            camera=SimpleNamespace(focal_point=(0.0, 5.0, 0.0), position=(0.0, -5.0, 5.0)),
            iren=SimpleNamespace(interactor=SimpleNamespace(
                GetAltKey=lambda: 1 if alt_state["held"] else 0,
                GetEventPosition=lambda: (60, 50),
            )),
        ),
    )
    host._selection = lambda: ([], [m.id])
    host._model_hit = lambda x, y: {"bid": None, "mid": m.id, "pos": np.array([0.0, 3.0, 0.05])}
    host._hint = lambda msg: setattr(host, "hint", msg)
    host._drag_update = lambda x, y: updates.append((x, y))
    host._snap_step = lambda: 0.1
    host._after_model_change = lambda: None
    host._set_selection = lambda b, ms: None
    host.statusBar = lambda: SimpleNamespace(showMessage=lambda msg: setattr(host, "status", msg))

    # Press with Alt held -> becomes vertical Z-locked move drag with free_3d=True
    assert SelectMove._begin_select_move(host, 50, 50)
    SelectMove._select_move_to(host, 60, 50)
    assert host._drag["kind"] == "move"
    assert host._drag["free_3d"] is True
    assert host._drag["lock"] == "z"
    assert host._drag["alt_vertical"] is True

    # Release Alt mid-drag -> releases temporary vertical Z lock
    assert SelectMove._select_move_alt_lock(host, False)
    assert host._drag["lock"] is None
    assert "alt_vertical" not in host._drag

    # Press Alt again mid-drag -> engages Z lock again
    assert SelectMove._select_move_alt_lock(host, True)
    assert host._drag["lock"] == "z"

    # End drag, then test smooth vertical Z nudging & fine Z nudging (coalesced into one undo step)
    host._drag = None
    undo_before = len(prj._undo)
    assert SelectMove.nudge_selection(host, Qt.Key_Up, times=1, vertical=True, fine=False)
    assert SelectMove.nudge_selection(host, Qt.Key_Up, times=1, vertical=True, fine=True)
    assert len(prj._undo) == undo_before + 1  # consecutive nudges share 1 undo step
    assert m.bounds()[0][2] == pytest.approx(0.11, abs=1e-6)
    assert "Z = 0.11 m" in host.status


def test_freemove_tools_vcb_typed_and_zero_mainwindow_clashes():
    import importlib.util

    from postterra_sketchmapper import gui

    spec = importlib.util.spec_from_file_location("_test_window_parts", Path(__file__).with_name("test_window_parts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Verify mixing FreeMoveTools into MainWindow introduces ZERO method clashes!
    if FreeMoveTools in gui.MainWindow.__mro__:
        assert mod._clashes(gui.MainWindow) == {}
    else:
        class _PreviewMainWindow(FreeMoveTools, gui.MainWindow):
            __module__ = "postterra_sketchmapper.gui"

        assert mod._clashes(_PreviewMainWindow) == {}

    # Test VCB typed 3D delta ("0, 0, 2.5") and exact elevation ("z=4.2") via FreeMoveTools._freemove_typed
    prj = Project()
    prj.new_scene()
    _g, m = ds.place_model(prj, "steel_cpurlin", (1.0, 2.0, 0.0))

    class _Host(FreeMoveTools):
        def __init__(self):
            self.project = prj
            self.click_mode = "movebld"
            self.selected_models = {m.id}
            self._last_drag = None
            self._last_drag_undo = -1
            self.logs = []
            self.cmd_bar = SimpleNamespace(log=lambda s: self.logs.append(s))

        def _selection(self):
            return [], [m.id]

        def _after_model_change(self):
            pass

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda s: None)

    host = _Host()
    assert host._freemove_typed("1.0, -0.5, 2.5") is True
    assert m.bounds()[0][2] == pytest.approx(2.5, abs=1e-6)
    assert host._freemove_typed("z=4.2") is True
    assert m.bounds()[0][2] == pytest.approx(4.2, abs=1e-6)
    assert host._freemove_typed("not_a_3d_move") is False


def test_freemove_drag_update_snaps_cpurlin_onto_aframe_truss_excluding_self():
    prj = Project()
    prj.new_scene()
    _gt, truss = ds.place_model(prj, "aframe_truss", (0.0, 0.0, 0.0))
    _gp, purlin = ds.place_model(prj, "steel_cpurlin", (4.0, 0.0, 0.0))

    picked_actors = []
    truss_actor = object()
    purlin_actor = object()
    rafter_pt = np.array([1.2, 0.0, 3.6])

    class _DragHost(FreeMoveTools):
        def __init__(self):
            self.project = prj
            self._free_3d = True
            self.ortho_on = False
            self.model_actors = [truss_actor, purlin_actor]
            self.model_objs = [
                SimpleNamespace(model_id=truss.id, building_ids=None),
                SimpleNamespace(model_id=purlin.id, building_ids=None),
            ]
            self.plotter = SimpleNamespace(
                camera=SimpleNamespace(focal_point=(0.0, 0.0, 2.0), position=(0.0, -12.0, 5.0)),
                iren=SimpleNamespace(interactor=SimpleNamespace(GetAltKey=lambda: 0)),
            )

        def _snap_step(self):
            return 0.1

        def _move_lock(self, d):
            return d.get("lock")

        def _pick(self, x, y, actors):
            picked_actors.clear()
            picked_actors.extend(actors)
            return (truss_actor, 0, rafter_pt, np.array([0.0, 0.0, 1.0]))

    host = _DragHost()
    start_pos = np.array([4.0, 0.0, 0.05])
    d = {
        "kind": "move",
        "ids": [],
        "mids": [purlin.id],
        "pos": start_pos,
        "base": prj.item_pose([], [purlin.id]),
        "lock": None,
        "copy": None,
    }
    msg = host._freemove_drag_update(
        d, 200, 150,
        np.array([0.0, -12.0, 5.0]),
        np.array([0.1, 1.0, -0.1]),
        lambda v: v,
    )
    # Must have excluded the dragged purlin actor so it only snaps to the truss!
    assert picked_actors == [truss_actor]
    assert "Snapped 3D" in msg
    assert purlin.bounds()[0][2] == pytest.approx(3.55, abs=1e-5)  # lifted onto rafter!


# =========================================================================== 6. Offscreen FreeMoveBar widget + shot
def test_freemove_bar_widget_signals_and_offscreen_screenshot(qapp):
    # Ensure crisp TrueType font rendering under Windows offscreen Qt
    for font_file in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
                      r"C:\Windows\Fonts\arial.ttf"):
        if Path(font_file).exists():
            QtGui.QFontDatabase.addApplicationFont(font_file)
    qapp.setFont(QtGui.QFont("Segoe UI", 9))

    # Render in dark theme matching the app's dark workspace
    th.set_active(theme_preset("dark"))
    container = QtWidgets.QWidget()
    container.setObjectName("ShotCanvas")
    container.setStyleSheet(th.stylesheet("dark") + "\nQWidget#ShotCanvas { background: #232833; }")

    bar = FreeMoveBar(container)
    bar.set_free_3d(True)
    bar.set_active_axis("y")
    bar.set_values(z_bottom=3.00, pitch=0.0, roll=67.0, yaw=0.0, enabled=True)
    bar.adjustSize()
    sz = bar.sizeHint()
    container.setFixedSize(max(640, sz.width() + 48), max(124, sz.height() + 40))
    bar.move((container.width() - bar.width()) // 2, (container.height() - bar.height()) // 2)
    bar.show()
    container.show()
    qapp.processEvents()

    # Verify signals fire cleanly
    events: list[tuple] = []
    bar.free3dToggled.connect(lambda on: events.append(("free3d", on)))
    bar.elevationChanged.connect(lambda z: events.append(("z", z)))
    bar.dropToGroundRequested.connect(lambda: events.append(("ground",)))
    bar.angleChanged.connect(lambda ax, deg: events.append(("angle", ax, deg)))
    bar.angleStepped.connect(lambda ax, d: events.append(("step", ax, d)))
    bar.presetSlopeClicked.connect(lambda ax, deg: events.append(("preset", ax, deg)))
    bar.resetAnglesRequested.connect(lambda: events.append(("reset",)))

    bar.free_3d_btn.click()
    bar.free_3d_btn.click()
    bar.z_spin.setValue(3.45)
    bar.ground_btn.click()
    bar.step_plus_btn.click()
    bar.preset_buttons[67.0].click()
    bar.pitch_spin.setValue(25.0)
    bar.reset_btn.click()
    qapp.processEvents()

    assert ("free3d", False) in events
    assert ("free3d", True) in events
    assert ("z", 3.45) in events
    assert ("ground",) in events
    assert ("step", "y", 15.0) in events
    assert ("preset", "y", 67.0) in events
    assert ("angle", "x", 25.0) in events
    assert ("reset",) in events

    # Restore clean presentation state and capture offscreen screenshot
    bar.set_free_3d(True)
    bar.set_active_axis("y")
    bar.set_values(z_bottom=3.00, pitch=0.0, roll=67.0, yaw=0.0, enabled=True)
    bar.adjustSize()
    bar.move((container.width() - bar.width()) // 2, (container.height() - bar.height()) // 2)
    qapp.processEvents()

    shot_dir = Path(r"C:/Users/User/.gemini/antigravity/brain/41bf612b-bbde-45ca-a817-3873078bcb4d")
    shot_dir.mkdir(parents=True, exist_ok=True)
    shot_path = shot_dir / "freemove_bar.png"
    pix = container.grab()
    assert not pix.isNull() and pix.width() >= 640 and pix.height() >= 124
    assert pix.save(str(shot_path))
    assert shot_path.exists() and shot_path.stat().st_size > 1000
    container.close()
