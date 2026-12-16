"""Tests for SketchUp-grade smoothness: 60 FPS input coalescing, GPU fast-drag transforms,
zero-depth-peel ground shadows, and smooth camera view glides."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import vtk
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest
from shapely.geometry import box

from postterra_sketchmapper.gui import MainWindow
from postterra_sketchmapper.ui import graphics, motion
from postterra_sketchmapper.ui.smooth_drag import (
    GpuDragSession,
    InputPacer,
    can_use_gpu_proxy,
    compose_vtk_matrix,
    rotation_axis_matrix,
    rotation_z_matrix,
    scaling_matrix,
    translation_matrix,
)


def _wait_until(pred, timeout: float = 1.5) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        if pred():
            return
        QTest.qWait(10)
    assert pred(), "condition did not settle within timeout"


def _make_window(qapp, n_buildings: int = 12):
    win = MainWindow()
    prj = win.project
    for i in range(n_buildings):
        x = (i % 4) * 14.0
        y = (i // 4) * 14.0
        prj.add_building(box(x, y, x + 8.0, y + 8.0), height=6.0 + (i % 3) * 3.0)
    win._after_model_change()
    win.resize(1100, 750)
    win.show()
    qapp.processEvents()
    win.reset_view()
    return win


# ------------------------------------------------------------------ pure math & matrix tests
def test_affine_transform_matrices_match_geometry():
    pt = np.array([3.0, 4.0, 2.0, 1.0])

    # Translation
    t = translation_matrix(5.0, -2.0, 1.5)
    assert np.allclose((t @ pt)[:3], [8.0, 2.0, 3.5])

    # Rotation about Z around (1, 2) by +90 deg: (3,4) -> offset (2,2) -> (-2,2) -> (-1,4)
    rz = rotation_z_matrix(90.0, (1.0, 2.0))
    assert np.allclose((rz @ pt)[:3], [-1.0, 4.0, 2.0], atol=1e-9)

    # 3D tilt around X through (0, 0, 2) by +90 deg: (3, 4, 2) -> (3, 0, 6)
    rx = rotation_axis_matrix(90.0, "x", (0.0, 0.0, 2.0))
    assert np.allclose((rx @ pt)[:3], [3.0, 0.0, 6.0], atol=1e-9)

    # Uniform scaling x2 around (1, 2, 0): (3, 4, 2) -> (5, 6, 4)
    sc = scaling_matrix(2.0, (1.0, 2.0, 0.0))
    assert np.allclose((sc @ pt)[:3], [5.0, 6.0, 4.0], atol=1e-9)


def test_compose_vtk_matrix_preserves_existing_instanced_transform():
    base = vtk.vtkMatrix4x4()
    base.Identity()
    base.SetElement(0, 3, 10.0)
    base.SetElement(1, 3, 5.0)

    delta = translation_matrix(3.0, -2.0, 4.0)
    composed = compose_vtk_matrix(delta, base)
    assert composed.GetElement(0, 3) == pytest.approx(13.0)
    assert composed.GetElement(1, 3) == pytest.approx(3.0)
    assert composed.GetElement(2, 3) == pytest.approx(4.0)

    # Without base matrix, equals delta directly
    direct = compose_vtk_matrix(delta, None)
    assert direct.GetElement(0, 3) == pytest.approx(3.0)
    assert direct.GetElement(1, 3) == pytest.approx(-2.0)


# ------------------------------------------------------------------ InputPacer coalescing tests
def test_input_pacer_fires_first_move_immediately_and_coalesces_burst(qapp):
    seen = []
    pacer = InputPacer(None, lambda x, y: seen.append((x, y)), fps=30.0)

    # First move runs immediately (zero input lag)
    pacer.push(10, 20)
    assert seen == [(10, 20)]
    assert not pacer.has_pending()

    # Rapid burst inside one 33 ms frame collapses to only the newest coordinate
    pacer.push(11, 21)
    pacer.push(12, 22)
    pacer.push(13, 23)
    pacer.push(99, 88)
    assert seen == [(10, 20)]
    assert pacer.has_pending()

    # Synchronous flush delivers the exact latest coordinate immediately (e.g. before mouse release)
    assert pacer.flush() is True
    assert seen == [(10, 20), (99, 88)]
    assert not pacer.has_pending()
    assert pacer.flush() is False

    # Cancel discards any pending move cleanly
    pacer.push(55, 66)
    assert pacer.has_pending()
    pacer.cancel()
    assert not pacer.has_pending()
    QTest.qWait(45)
    assert seen == [(10, 20), (99, 88)]


# ------------------------------------------------------------------ GPU fast-drag & shadow tests
def test_gpu_fast_drag_move_rotate_scale_and_clean_teardown(qapp):
    win = _make_window(qapp, n_buildings=12)
    prj = win.project
    bid = prj.buildings[0].id
    win._select_building(bid)

    # Enable shadows and verify ForceOpaqueOn prevents depth-peel stalls
    win._shadows_on = True
    win._sun_vec = np.array([0.4, 0.5, 0.75])
    win.render_shadows(render=True)
    assert win._shadow_actor is not None
    assert bool(win._shadow_actor.GetForceOpaque()) is True

    # 1. Move drag via GPU proxy session
    b0_bounds = prj.building(bid).polygon.bounds
    cx, cy = prj.building(bid).polygon.centroid.x, prj.building(bid).polygon.centroid.y
    win.click_mode = "movebld"
    assert win._begin_item_drag({"bid": bid, "mid": None, "pos": np.array([cx, cy, 0.0])})
    win._drag_update(520, 410)
    sess = win._drag.get("_gpu_session")
    assert sess is not None and sess.active
    assert bid in win._drag_hidden_bids
    assert len(sess._proxy_actors) > 0

    win._drag_update(560, 430)
    # Project geometry stays live & synchronized during drag
    mid_bounds = prj.building(bid).polygon.bounds
    assert mid_bounds != b0_bounds

    win._end_drag()
    assert win._drag is None
    assert win._active_gpu_drag is None
    assert not win._drag_hidden_bids
    assert prj._defer_rebuild is None
    assert prj.building_mesh is not None and len(prj.building_mesh.faces) > 0
    assert not any(name.startswith("_drag_proxy_") for name in win.plotter.actors)
    # Final geometry matches mid-drag final step
    assert prj.building(bid).polygon.bounds == pytest.approx(mid_bounds)

    # 2. Rotate drag via GPU proxy session
    win.click_mode = "rotatebld"
    cx, cy = prj.building(bid).polygon.centroid.x, prj.building(bid).polygon.centroid.y
    assert win._begin_item_drag({"bid": bid, "mid": None, "pos": np.array([cx + 3.0, cy, 0.0])})
    win._drag_update(540, 380)
    win._drag_update(570, 350)
    assert win._drag["_gpu_session"].active
    win._end_drag()
    assert not win._drag_hidden_bids
    assert win._active_gpu_drag is None

    # 3. Scale drag via GPU proxy session
    win.click_mode = "scalebld"
    cx, cy = prj.building(bid).polygon.centroid.x, prj.building(bid).polygon.centroid.y
    assert win._begin_item_drag({"bid": bid, "mid": None, "pos": np.array([cx + 4.0, cy + 4.0, 0.0])})
    win._drag_update(550, 420)
    win._drag_update(590, 440)
    assert win._drag["_gpu_session"].active
    assert win._drag.get("scale_factor") is not None
    win._end_drag()
    assert not win._drag_hidden_bids
    assert win._active_gpu_drag is None


def test_gpu_fast_drag_escape_mid_drag_cleans_up_without_leaks(qapp):
    win = _make_window(qapp, n_buildings=6)
    prj = win.project
    bid = prj.buildings[0].id
    win._select_building(bid)
    win.click_mode = "movebld"
    cx, cy = prj.building(bid).polygon.centroid.x, prj.building(bid).polygon.centroid.y
    assert win._begin_item_drag({"bid": bid, "mid": None, "pos": np.array([cx, cy, 0.0])})
    win._drag_update(520, 410)
    assert win._active_gpu_drag is not None and win._active_gpu_drag.active
    assert bid in win._drag_hidden_bids

    # Pressing Esc / switching mode mid-drag cleans up proxies, restores hidden bids, and rebuilds cleanly
    win.set_mode("select")
    assert win._drag is None
    assert win._active_gpu_drag is None
    assert not win._drag_hidden_bids
    assert prj._defer_rebuild is None
    assert not any(name.startswith("_drag_proxy_") for name in win.plotter.actors)


def test_gpu_fast_drag_3d_model_restores_original_user_matrix(qapp):
    from postterra_sketchmapper import designs as ds

    win = _make_window(qapp, n_buildings=2)
    prj = win.project
    # Place two identical 3D steel models so Instancer gives them real GPU UserMatrices
    _g1, m1 = ds.place_model(prj, "steel_cpurlin", (1.0, 1.0, 0.0))
    _g2, _m2 = ds.place_model(prj, "steel_cpurlin", (6.0, 1.0, 0.0))
    win._after_model_change()
    win._select_model(m1.id)
    win.click_mode = "movebld"

    model_actor = next(a for o, a in zip(win.model_objs, win.model_actors) if getattr(o, "model_id", None) == m1.id)
    orig = vtk.vtkMatrix4x4()
    orig.Identity()
    orig.SetElement(2, 3, 0.25)
    model_actor.SetUserMatrix(orig)

    assert win._begin_item_drag({"bid": None, "mid": m1.id, "pos": np.array([1.0, 1.0, 0.0])})
    win._drag["free_3d"] = False
    win._drag_update(540, 420)
    sess = win._drag.get("_gpu_session")
    assert sess is not None and sess.active
    live_mat = model_actor.GetUserMatrix()
    assert live_mat is not None
    # Z offset from orig (0.25) is preserved during horizontal move
    assert live_mat.GetElement(2, 3) == pytest.approx(0.25, abs=1e-5)

    win._end_drag()
    assert win._active_gpu_drag is None
    assert prj._defer_rebuild is None


# ------------------------------------------------------------------ Smooth SketchUp camera glides
def test_camera_views_glide_smoothly_when_animated_and_stay_instant_by_default(qapp, monkeypatch):
    win = _make_window(qapp, n_buildings=4)
    monkeypatch.setattr(motion, "enabled", lambda: True)
    monkeypatch.setattr(graphics, "current", lambda: graphics.PROFILES["high"])

    # Default programmatic call is synchronous / instant (no background timer)
    win.standard_view("Iso")
    assert not win._nav_anim.is_active()
    iso_pos = np.array(win.main_view.renderer.GetActiveCamera().GetPosition(), float)

    # Interactive animated Standard View glides smoothly via CameraAnimator
    win.standard_view("Top", animate=True)
    assert win._nav_anim.is_active()
    _wait_until(lambda: not win._nav_anim.is_active())
    top_pos = np.array(win.main_view.renderer.GetActiveCamera().GetPosition(), float)
    assert not np.allclose(iso_pos, top_pos)
    # Looking from Top means camera Z is well above focal Z
    focal = np.array(win.main_view.renderer.GetActiveCamera().GetFocalPoint(), float)
    assert top_pos[2] > focal[2] + 5.0

    # Animated Zoom Selection glides smoothly toward the selected building
    win._select_building(win.project.buildings[0].id)
    assert win.zoom_selection(animate=True) is True
    assert win._nav_anim.is_active()
    _wait_until(lambda: not win._nav_anim.is_active())

    # Animated Reset View (Zoom Extents) glides back smoothly
    win.reset_view(animate=True)
    assert win._nav_anim.is_active()
    # Interruptible immediately on user input
    win._nav_anim.cancel()
    assert not win._nav_anim.is_active()


# ------------------------------------------------------------------ Performance regression guard
def test_move_drag_on_30_buildings_with_shadows_meets_60fps_budget(qapp):
    win = _make_window(qapp, n_buildings=30)
    prj = win.project
    win._shadows_on = True
    win._sun_vec = np.array([0.4, 0.5, 0.75])
    win.render_shadows(render=True)

    bid = prj.buildings[0].id
    win._select_building(bid)
    win.click_mode = "movebld"
    cx, cy = prj.building(bid).polygon.centroid.x, prj.building(bid).polygon.centroid.y
    assert win._begin_item_drag({"bid": bid, "mid": None, "pos": np.array([cx, cy, 0.0])})
    # Warmup frame 1 (one-time proxy split)
    win._drag_update(505, 403)
    assert win._drag["_gpu_session"].active

    # Steady-state 15 drag frames must stay well below the 16.6 ms (60 FPS) budget
    t0 = time.perf_counter()
    for k in range(2, 17):
        win._drag_update(500 + k * 5, 400 + k * 3)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
    win._end_drag()
    assert avg_ms < 10.0, f"Move drag with shadows took {avg_ms:.2f} ms/frame (budget < 10 ms)"


def test_release_after_pacer_flush_clears_drag_does_not_crash(qapp):
    """If flushing the drag pacer on mouse release cancels _drag (e.g. locked SelectMove), release stays safe."""
    win = _make_window(qapp, n_buildings=2)
    prj = win.project
    bid = prj.buildings[0].id
    prj.add_layer("LockedLayer")
    prj.move_to_layer([bid], [], "LockedLayer")
    prj.set_layer_locked("LockedLayer", True)

    win.set_mode("select")
    win._select_building(bid)
    cx, cy = prj.building(bid).polygon.centroid.x, prj.building(bid).polygon.centroid.y
    win._drag = {
        "kind": "selmove",
        "press": (400, 400),
        "pos": np.array([cx, cy, 0.0]),
        "alt": False,
    }
    # Force the move into the pacer queue so flush() runs synchronously during left release
    win._drag_pacer._last = time.perf_counter()
    win._drag_pacer.push(430, 430)
    assert win._drag_pacer.has_pending()

    class _FakeIren:
        def GetEventPosition(self):
            return (430, 430)

    win._on_left_release(_FakeIren(), "LeftButtonReleaseEvent")
    assert win._drag is None
    assert win._active_gpu_drag is None
    assert not win._drag_hidden_bids


def test_gpu_proxy_edge_cases_free_roof_section_hidden_and_model_highlight(qapp):
    """GPU proxy skips free-roof-alone and active section planes, hides hidden buildings, and moves model highlight."""
    win = _make_window(qapp, n_buildings=2)
    prj = win.project
    b0, b1 = prj.buildings[0], prj.buildings[1]

    # Free roof alone must not move the whole building via GPU proxy
    drag_roof = {"kind": "move", "ids": [b0.id], "mids": [], "roof_alone": True, "base": {"roofs": {b0.id: b0}}}
    assert not can_use_gpu_proxy(win, drag_roof)
    drag_roof_base_only = {"kind": "move", "ids": [b0.id], "mids": [], "base": {"roofs": {b0.id: b0}}}
    assert not can_use_gpu_proxy(win, drag_roof_base_only)

    # Active section plane falls back so the clipping cut tracks the move live
    win.section = {"origin": np.array([0.0, 0.0, 2.0]), "normal": np.array([0.0, 0.0, -1.0])}
    win.section_on = True
    assert not can_use_gpu_proxy(win, {"kind": "move", "ids": [b0.id], "mids": []})
    win.section = None
    win.section_on = False

    # Dragging a group with a hidden building must not materialize the hidden building as a proxy
    win.hidden_ids = {b1.id}
    win.render_model()
    drag_mix = {"kind": "move", "ids": [b0.id, b1.id], "mids": [], "base": prj.item_pose([b0.id, b1.id], [])}
    sess = GpuDragSession(win, drag_mix)
    assert sess.activate()
    assert sess._hidden_bids == {b0.id}
    assert win._drag_hidden_bids == {b0.id}
    sess.cleanup()
    win.hidden_ids = set()

    # Dragging a selected 3D model tracks its model_highlight box in lockstep on the GPU
    from postterra_sketchmapper import designs as ds

    _grp, m1 = ds.place_model(prj, "steel_cpurlin", (1.0, 1.0, 0.0))
    win._after_model_change()
    win._select_model(m1.id)
    mh = win.plotter.actors.get("model_highlight")
    assert mh is not None

    win.click_mode = "movebld"
    assert win._begin_item_drag({"bid": None, "mid": m1.id, "pos": np.array([1.0, 1.0, 0.0])})
    win._drag["free_3d"] = False
    win._drag_update(540, 425)
    assert win._drag["_gpu_session"].active
    dx = float(win._drag["last"][0])
    assert abs(dx) > 1e-3
    assert mh.GetUserMatrix().GetElement(0, 3) == pytest.approx(dx, abs=1e-4)
    win._end_drag()
    assert mh.GetUserMatrix() is None or mh.GetUserMatrix().GetElement(0, 3) == pytest.approx(0.0, abs=1e-6)


def test_escape_in_select_mode_inside_group_cleans_up_active_gpu_drag(qapp):
    """Pressing Esc mid-drag in Select mode while editing a group cancels the drag instead of leaking proxies."""
    win = _make_window(qapp, n_buildings=2)
    prj = win.project
    b0, b1 = prj.buildings[0], prj.buildings[1]
    gid = prj.make_group([b0.id, b1.id], [], name="BlockGroup").id
    win.edit_path = [gid]
    win.click_mode = "select"
    win._select_building(b0.id)

    cx, cy = b0.polygon.centroid.x, b0.polygon.centroid.y
    prj.checkpoint()
    win._drag = {
        "kind": "move",
        "ids": [b0.id],
        "mids": [],
        "pos": np.array([cx, cy, 0.0]),
        "origin": np.array([cx, cy]),
        "copy": None,
        "a0": 0.0,
        "axis": "z",
        "r0": 1.0,
        "free_3d": False,
        "base": prj.item_pose([b0.id], []),
    }
    win._drag_update(520, 415)
    assert win._active_gpu_drag is not None and win._active_gpu_drag.active

    win.escape_pressed()
    assert win._drag is None
    assert win._active_gpu_drag is None
    assert not win._drag_hidden_bids
    assert not any(k.startswith("_drag_proxy_") for k in win.plotter.actors)
    # Still inside the open group (Esc cancelled the drag first, second Esc closes the group)
    assert win.edit_path == [gid]


def test_opposite_standard_views_orbit_cleanly_and_stop_on_present_or_split(qapp, monkeypatch):
    """Front <-> Back glides orbit around the focal point without collapsing to zero distance, and stop cleanly."""
    from postterra_sketchmapper.ui.navigation import camera_state, interpolate_camera

    win = _make_window(qapp, n_buildings=2)
    monkeypatch.setattr(motion, "enabled", lambda: True)
    monkeypatch.setattr(graphics, "current", lambda: graphics.PROFILES["high"])

    cam = win.main_view.renderer.GetActiveCamera()
    cam.SetFocalPoint(0.0, 0.0, 5.0)
    cam.SetPosition(0.0, -30.0, 5.0)
    cam.SetViewUp(0.0, 0.0, 1.0)
    s_front = camera_state(cam)
    cam.SetPosition(0.0, 30.0, 5.0)
    s_back = camera_state(cam)

    interpolate_camera(cam, s_front, s_back, 0.5, ease=False)
    mid_dist = float(np.linalg.norm(np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())))
    assert mid_dist == pytest.approx(30.0, rel=1e-3)
    interpolate_camera(cam, s_front, s_back, 1.0, ease=False)
    assert np.allclose(cam.GetPosition(), s_back["pos"], atol=1e-5)

    # Starting an animated view then switching to 2 views cancels the running animation timer
    win.standard_view("Front")
    win.standard_view("Back", animate=True)
    assert win._nav_anim.is_active()
    win.set_view_count(2)
    assert not win._nav_anim.is_active()
    win.set_view_count(1)


def test_turn_restart_syncs_gpu_proxy_matrix_back_to_identity(qapp):
    """Switching tilt axis mid-Rotate resets an active GPU drag session back to identity."""
    from postterra_sketchmapper import designs as ds

    win = _make_window(qapp, n_buildings=1)
    prj = win.project
    _grp, m1 = ds.place_model(prj, "steel_cpurlin", (1.0, 1.0, 0.0))
    win._after_model_change()
    win._select_model(m1.id)
    win.click_mode = "rotatebld"
    assert win._begin_item_drag({"bid": None, "mid": m1.id, "pos": np.array([2.0, 1.0, 0.0])})
    win._drag_update(530, 440)
    sess = win._drag.get("_gpu_session")
    assert sess is not None and sess.active
    sess.apply(rotation_z_matrix(45.0, (1.0, 1.0)))

    # Simulate _plane_point returning None during _turn_restart so _drag_update exits early
    orig_plane = win._plane_point
    win._plane_point = lambda *_a, **_kw: None
    try:
        win._turn_restart(win._drag, "x")
    finally:
        win._plane_point = orig_plane
    assert np.allclose(sess._last_mat, np.eye(4), atol=1e-6)
    win._end_drag()


def test_attached_model_moves_in_lockstep_during_gpu_building_drag(qapp):
    """3D models attached to a dragged building via prj.attached glide on the GPU with the building."""
    from postterra_sketchmapper import designs as ds

    win = _make_window(qapp, n_buildings=2)
    prj = win.project
    b0 = prj.buildings[0]
    _grp, m1 = ds.place_model(prj, "steel_cpurlin", (b0.polygon.centroid.x, b0.polygon.centroid.y, b0.roof_z))
    prj.attached[m1.id] = b0.id
    win._after_model_change()

    model_actor = next(a for o, a in zip(win.model_objs, win.model_actors) if getattr(o, "model_id", None) == m1.id)
    orig_x = model_actor.GetUserMatrix().GetElement(0, 3) if model_actor.GetUserMatrix() is not None else 0.0

    win._select_building(b0.id)
    win.click_mode = "movebld"
    cx, cy = b0.polygon.centroid.x, b0.polygon.centroid.y
    assert win._begin_item_drag({"bid": b0.id, "mid": None, "pos": np.array([cx, cy, 0.0])})
    win._drag["free_3d"] = False
    win._drag_update(560, 440)
    sess = win._drag.get("_gpu_session")
    assert sess is not None and sess.active

    dx = float(win._drag["last"][0])
    assert abs(dx) > 1e-3
    live_mat = model_actor.GetUserMatrix()
    assert live_mat is not None
    assert live_mat.GetElement(0, 3) == pytest.approx(orig_x + dx, abs=1e-4)
    win._end_drag()


def test_cancel_box_select_hides_rubber_band_widget(qapp):
    """Esc / set_mode / enter_present during a box or lasso drag hides and discards the rubber-band overlay."""
    win = _make_window(qapp, n_buildings=1)
    win.set_mode("select")
    assert win._begin_box_select(100, 100)
    win._box_drag_to(260, 240)
    band = win._drag.get("band")
    assert band is not None and band.isVisible()

    win.escape_pressed()
    assert win._drag is None
    assert not band.isVisible()


def test_partially_locked_selection_falls_back_from_gpu_proxy(qapp):
    """Mixed locked + unlocked selections fall back to live redraw so selection outlines stay accurate."""
    win = _make_window(qapp, n_buildings=2)
    prj = win.project
    b0, b1 = prj.buildings[0], prj.buildings[1]
    prj.add_layer("LockedMix")
    prj.move_to_layer([b1.id], [], "LockedMix")
    prj.set_layer_locked("LockedMix", True)

    drag = {"kind": "move", "ids": [b0.id, b1.id], "mids": [], "base": prj.item_pose([b0.id, b1.id], [])}
    assert not can_use_gpu_proxy(win, drag)


