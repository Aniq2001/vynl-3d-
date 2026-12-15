"""Unit and offscreen Qt tests for Present Mode Game-Style Walk & Fly Exploration."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs, escalator_anim
from postterra_sketchmapper.escalator_anim import EscalatorAnimConfig
from postterra_sketchmapper.present_explore import (
    EYE_HEIGHT_M,
    MODES,
    SPEED_MAX,
    SPEED_MIN,
    SPEED_PRESETS,
    ExploreCamera,
    ExploreInput,
    SceneCollider,
    escalator_carry_velocity,
    from_camera_vectors,
    sample_ground_z,
    scene_spawn,
)
from postterra_sketchmapper.project import Project


def test_walk_mode_movement_strafe_jump_and_ground_follow():
    assert "walk" in MODES and "fly" in MODES
    assert 1.0 < EYE_HEIGHT_M < 2.5
    assert SPEED_MIN < SPEED_MAX
    assert len(SPEED_PRESETS) >= 3

    flat_ground = lambda x, y, z: 0.0  # noqa: E731

    cam = ExploreCamera(
        pos=np.array([0.0, 0.0, EYE_HEIGHT_M], dtype=float),
        yaw_deg=0.0,
        pitch_deg=-35.0,
        mode="walk",
    )
    h_fwd = cam.horizontal_forward()
    r_vec = cam.right_vector()
    assert np.linalg.norm(h_fwd) == pytest.approx(1.0, abs=1e-6)
    assert h_fwd[2] == pytest.approx(0.0, abs=1e-6)
    assert np.linalg.norm(r_vec) == pytest.approx(1.0, abs=1e-6)
    assert float(np.dot(h_fwd, r_vec)) == pytest.approx(0.0, abs=1e-6)

    # Forward stride while looking down (-35°): horizontal movement only, eye height stays locked.
    start_pos = cam.pos.copy()
    moved_any = False
    for _ in range(10):
        moved_any |= bool(cam.step(ExploreInput(forward=1.0), 0.05, ground_z_fn=flat_ground))
    assert moved_any is True

    delta = cam.pos - start_pos
    horiz_dist = float(np.linalg.norm(delta[:2]))
    assert horiz_dist > 1.0
    assert float(np.dot(delta[:2], h_fwd[:2])) == pytest.approx(horiz_dist, rel=1e-3)
    assert cam.pos[2] == pytest.approx(EYE_HEIGHT_M, abs=1e-3)
    assert cam.on_ground is True

    # Pure lateral strafe: perpendicular to horizontal_forward, eye height still locked.
    cam.vel[:] = 0.0
    strafe_start = cam.pos.copy()
    for _ in range(10):
        cam.step(ExploreInput(right=1.0), 0.05, ground_z_fn=flat_ground)

    sdelta = cam.pos - strafe_start
    sdist = float(np.linalg.norm(sdelta[:2]))
    assert sdist > 1.0
    assert float(np.dot(sdelta[:2], r_vec[:2])) == pytest.approx(sdist, rel=1e-3)
    assert abs(float(np.dot(sdelta[:2], h_fwd[:2]))) < 1e-4
    assert cam.pos[2] == pytest.approx(EYE_HEIGHT_M, abs=1e-3)

    # Jump: eye Z rises above EYE_HEIGHT_M, then gravity brings it back to ground_z + EYE_HEIGHT_M.
    cam.vel[:] = 0.0
    cam.step(ExploreInput(jump=True), 0.04, ground_z_fn=flat_ground)
    peak_z = float(cam.pos[2])
    assert peak_z > EYE_HEIGHT_M

    for _ in range(45):
        cam.step(ExploreInput(), 0.04, ground_z_fn=flat_ground)
        peak_z = max(peak_z, float(cam.pos[2]))

    assert peak_z > EYE_HEIGHT_M + 0.4
    assert cam.on_ground is True
    assert cam.pos[2] == pytest.approx(EYE_HEIGHT_M, abs=0.02)

    # Walking onto an elevated ground/floor surface (z = 2.0 for y > 5.0).
    elevated_ground = lambda x, y, z: 2.0 if y > 5.0 else 0.0  # noqa: E731
    cam_climb = from_camera_vectors(
        [0.0, 0.0, EYE_HEIGHT_M],
        [0.0, 10.0, EYE_HEIGHT_M],
        mode="walk",
    )
    for _ in range(60):
        cam_climb.step(ExploreInput(forward=1.0), 0.05, ground_z_fn=elevated_ground)

    assert cam_climb.pos[1] > 5.0
    assert cam_climb.pos[2] == pytest.approx(2.0 + EYE_HEIGHT_M, abs=0.15)
    assert cam_climb.on_ground is True


def test_fly_mode_3d_flight_mouse_look_and_sprint():
    cam = ExploreCamera(
        pos=np.array([0.0, 0.0, 5.0], dtype=float),
        yaw_deg=0.0,
        pitch_deg=30.0,
        mode="fly",
    )

    # Pitch up +30° and move forward -> climbs in BOTH horizontal plane and +Z.
    for _ in range(10):
        cam.step(ExploreInput(forward=1.0), 0.05)

    assert float(np.linalg.norm(cam.pos[:2])) > 0.5
    assert cam.pos[2] > 5.5

    # Vertical flight up (+1.0) and down (-1.0).
    cam.vel[:] = 0.0
    z_start = float(cam.pos[2])
    for _ in range(10):
        cam.step(ExploreInput(up=1.0), 0.05)
    z_after_up = float(cam.pos[2])
    assert z_after_up > z_start + 1.0

    cam.vel[:] = 0.0
    for _ in range(10):
        cam.step(ExploreInput(up=-1.0), 0.05)
    assert cam.pos[2] < z_after_up - 1.0

    # Sprint moves significantly faster than normal speed.
    cam_normal = ExploreCamera(
        pos=np.array([0.0, 0.0, 5.0], dtype=float),
        yaw_deg=0.0,
        pitch_deg=0.0,
        mode="fly",
        speed=5.5,
    )
    cam_sprint = ExploreCamera(
        pos=np.array([0.0, 0.0, 5.0], dtype=float),
        yaw_deg=0.0,
        pitch_deg=0.0,
        mode="fly",
        speed=5.5,
    )
    for _ in range(15):
        cam_normal.step(ExploreInput(forward=1.0, sprint=False), 0.05)
        cam_sprint.step(ExploreInput(forward=1.0, sprint=True), 0.05)

    dist_normal = float(np.linalg.norm(cam_normal.pos - np.array([0.0, 0.0, 5.0])))
    dist_sprint = float(np.linalg.norm(cam_sprint.pos - np.array([0.0, 0.0, 5.0])))
    assert dist_normal > 1.0
    assert dist_sprint > dist_normal * 1.8

    # Mouse-look rotates yaw and clamps pitch strictly to [-85°, +85°].
    yaw_before = cam.yaw_deg
    cam.look_delta(120.0, 0.0)
    assert cam.yaw_deg != pytest.approx(yaw_before)

    cam.look_delta(0.0, 10000.0)
    p1 = float(cam.pitch_deg)
    cam.look_delta(0.0, -20000.0)
    p2 = float(cam.pitch_deg)
    assert -85.0 <= p1 <= 85.0
    assert -85.0 <= p2 <= 85.0
    assert {round(p1, 4), round(p2, 4)} == {-85.0, 85.0}

    # Speed clamping via adjust_speed.
    assert cam.adjust_speed(1000.0) == pytest.approx(SPEED_MAX)
    assert cam.adjust_speed(1e-6) == pytest.approx(SPEED_MIN)

    # from_camera_vectors reproduces exact forward direction for arbitrary 3D vectors.
    for pos, focal in (
        (np.array([3.0, -4.0, 12.0]), np.array([11.0, 8.0, 6.0])),
        (np.array([0.0, 0.0, 2.0]), np.array([-5.0, 7.0, 9.0])),
        (np.array([10.0, 10.0, 5.0]), np.array([10.0, 20.0, 5.0])),
        (np.array([-2.0, 4.0, 8.0]), np.array([6.0, 4.0, 1.0])),
    ):
        rebuilt = from_camera_vectors(pos, focal, mode="fly")
        expected_vec = focal - pos
        expected_dist = float(np.linalg.norm(expected_vec))
        expected_dir = expected_vec / expected_dist

        assert np.allclose(rebuilt.pos, pos, atol=1e-6)
        assert np.allclose(rebuilt.forward_vector(), expected_dir, atol=1e-5)
        assert np.allclose(rebuilt.focal_point(dist=expected_dist), focal, atol=1e-4)


def test_scene_spawn_faces_buildings_and_models():
    prj = Project()
    prj.add_building(
        Polygon([(7.0, 7.0), (13.0, 7.0), (13.0, 13.0), (7.0, 13.0)]),
        height=8.0,
        base_z=0.0,
    )

    cam = scene_spawn(prj, mode="walk")
    assert cam.mode == "walk"
    assert np.all(np.isfinite(cam.pos))
    assert cam.pos[2] == pytest.approx(prj.ground_z() + EYE_HEIGHT_M, abs=0.05)

    building_center = np.array([10.0, 10.0], dtype=float)
    to_building = building_center - cam.pos[:2]
    dist = float(np.linalg.norm(to_building))
    assert dist > 2.0
    to_building_unit = to_building / dist
    fwd_xy = cam.horizontal_forward()[:2]
    assert float(np.dot(fwd_xy, to_building_unit)) > 0.95

    # sample_ground_z returns finite ground height cleanly.
    gz = sample_ground_z(prj, 10.0, 10.0, float(cam.pos[2]))
    assert np.isfinite(gz)
    assert gz == pytest.approx(prj.ground_z(), abs=0.1)

    # Fly spawn with current camera vectors preserves camera pose seamlessly.
    cur_pos = np.array([1.0, -5.0, 14.0])
    cur_focal = np.array([10.0, 10.0, 4.0])
    fly_cam = scene_spawn(prj, mode="fly", current_pos=cur_pos, current_focal=cur_focal)
    assert fly_cam.mode == "fly"
    assert np.allclose(fly_cam.pos, cur_pos, atol=1e-5)
    expected_dir = (cur_focal - cur_pos) / np.linalg.norm(cur_focal - cur_pos)
    assert np.allclose(fly_cam.forward_vector(), expected_dir, atol=1e-5)

    # Empty project fallback does not crash.
    empty = Project()
    cam_empty = scene_spawn(empty, mode="walk")
    assert cam_empty.mode == "walk"
    assert np.all(np.isfinite(cam_empty.pos))
    assert cam_empty.pos[2] == pytest.approx(empty.ground_z() + EYE_HEIGHT_M, abs=0.05)
    assert np.linalg.norm(cam_empty.forward_vector()) == pytest.approx(1.0, abs=1e-6)

    cam_empty_fly = scene_spawn(empty, mode="fly")
    assert cam_empty_fly.mode == "fly"
    assert np.all(np.isfinite(cam_empty_fly.pos))
    assert np.linalg.norm(cam_empty_fly.forward_vector()) == pytest.approx(1.0, abs=1e-6)


def test_present_explore_ui_walk_fly_and_escape_flow():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win._may_close = lambda: True
    win.synchronous = True
    try:
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        win.project.add_building(
            Polygon([(6.0, 6.0), (14.0, 6.0), (14.0, 14.0), (6.0, 14.0)]),
            height=6.0,
            base_z=0.0,
        )
        win.render_model()

        win.enter_present()
        app.processEvents()
        assert win.is_presenting is True

        explore_btn = win.present_overlay.bar.explore_btn
        assert explore_btn is not None
        assert not explore_btn.isChecked()
        assert not win.is_exploring

        # Start walk exploration.
        started = win.start_present_explore("walk")
        app.processEvents()
        assert started is True
        assert win.is_exploring is True
        assert win.explore_hud.isVisible()
        assert win.present_overlay.bar.explore_btn.isChecked()

        # Deterministic forward step updates VTK camera smoothly forward.
        vtk_cam = win.main_view.renderer.GetActiveCamera()
        pos_before = np.array(vtk_cam.GetPosition(), dtype=float)
        focal_before = np.array(vtk_cam.GetFocalPoint(), dtype=float)
        fwd_horiz = focal_before[:2] - pos_before[:2]
        fwd_horiz /= np.linalg.norm(fwd_horiz)

        changed = win.step_present_explore(0.10, ExploreInput(forward=1.0))
        app.processEvents()
        assert changed is True

        pos_after = np.array(vtk_cam.GetPosition(), dtype=float)
        delta_xy = pos_after[:2] - pos_before[:2]
        assert float(np.linalg.norm(delta_xy)) > 0.05
        assert float(np.dot(delta_xy / np.linalg.norm(delta_xy), fwd_horiz)) > 0.95

        # Switch to fly mode and step upward -> VTK camera Z increases.
        win.set_explore_mode("fly")
        app.processEvents()
        assert win._explore_cam is not None
        assert win._explore_cam.mode == "fly"

        z_before = float(vtk_cam.GetPosition()[2])
        for _ in range(3):
            win.step_present_explore(0.10, ExploreInput(up=1.0))
        app.processEvents()
        assert float(vtk_cam.GetPosition()[2]) > z_before + 0.3

        # Speed adjustment updates explorer speed.
        win.set_explore_speed(14.0)
        app.processEvents()
        assert win._explore_cam.speed == pytest.approx(14.0, abs=1e-6)

        # Pressing Escape in Present mode exits Explore FIRST while staying in Present mode.
        win._present_escape()
        app.processEvents()
        assert not win.is_exploring
        assert win.is_presenting is True
        assert not win.explore_hud.isVisible()
        assert not win.present_overlay.bar.explore_btn.isChecked()

        # Re-entering Explore and leaving Present cleanly stops Explore too.
        assert win.start_present_explore("walk") is True
        app.processEvents()
        assert win.is_exploring is True

        win.leave_present()
        app.processEvents()
        assert not win.is_exploring
        assert not win.is_presenting
        assert not win.explore_hud.isVisible()
        assert not win.present_overlay.bar.explore_btn.isChecked()
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()


def test_walk_up_solid_escalator_and_ride_when_animated():
    prj = Project()
    g, _m = designs.place_model(
        prj,
        "escalator",
        (0.0, 0.0, 0.0),
        {"width": 1.0, "height": 4.0, "angle": 30.0},
    )

    collider = SceneCollider(prj)
    cam = ExploreCamera(
        pos=np.array([0.0, -0.8, EYE_HEIGHT_M], dtype=float),
        yaw_deg=0.0,
        pitch_deg=0.0,
        mode="walk",
        speed=3.3,
    )
    assert cam.horizontal_forward()[1] > 0.99

    # Walk forward up the solid escalator from bottom landing to the 4.0 m top landing.
    peak_foot_z = 0.0
    for _ in range(60):
        cam.step(ExploreInput(forward=1.0), 0.05, collider=collider)
        foot_z = float(cam.pos[2]) - cam.eye_height
        if peak_foot_z > 0.4:
            assert foot_z >= peak_foot_z - 0.35, (
                f"Walker fell through escalator steps: foot_z={foot_z:.3f}, peak={peak_foot_z:.3f}"
            )
        peak_foot_z = max(peak_foot_z, foot_z)
        if cam.pos[1] >= 9.0:
            break

    # Let vertical step smoothing settle cleanly on the top landing.
    for _ in range(6):
        cam.step(ExploreInput(), 0.05, collider=collider)

    final_foot_z = float(cam.pos[2]) - cam.eye_height
    assert final_foot_z >= 3.5
    assert final_foot_z == pytest.approx(4.0, abs=0.25)
    assert cam.on_ground is True

    # Enable escalator animation and verify standing STILL mid-escalator rides smoothly UP.
    assert escalator_anim.set_anim_config(
        prj,
        g,
        EscalatorAnimConfig(enabled=True, direction="up", speed=0.75),
    ) is True

    mid_y = 4.8
    mid_z = collider.surface_below(0.0, mid_y, 3.5)
    assert 1.5 <= mid_z <= 2.6

    ride_cam = ExploreCamera(
        pos=np.array([0.0, mid_y, mid_z + EYE_HEIGHT_M], dtype=float),
        yaw_deg=0.0,
        pitch_deg=0.0,
        mode="walk",
        on_ground=True,
    )
    start_y = float(ride_cam.pos[1])
    start_z = float(ride_cam.pos[2])

    carry_vel, riding = escalator_carry_velocity(
        prj,
        float(ride_cam.pos[0]),
        float(ride_cam.pos[1]),
        float(ride_cam.pos[2]) - ride_cam.eye_height,
    )
    assert riding is True
    assert float(carry_vel[1]) > 0.0
    assert float(carry_vel[2]) > 0.0

    for _ in range(20):
        cur_foot_z = float(ride_cam.pos[2]) - ride_cam.eye_height
        carry_vel, riding = escalator_carry_velocity(
            prj,
            float(ride_cam.pos[0]),
            float(ride_cam.pos[1]),
            cur_foot_z,
        )
        assert riding is True
        moved = ride_cam.step(ExploreInput(), 0.05, collider=collider, carry_vel=carry_vel)
        assert moved is True

    assert float(ride_cam.pos[1]) > start_y + 0.35
    assert float(ride_cam.pos[2]) > start_z + 0.15
    assert ride_cam.on_ground is True


def test_solid_building_wall_collision_and_roof_standing():
    prj = Project()
    prj.add_building(box(5.0, 5.0, 15.0, 15.0), height=6.0, base_z=0.0)

    collider = SceneCollider(prj)

    # Wall collision: walker outside at x=2.5 walking +X toward wall at x=5.0 stops cleanly outside.
    cam = ExploreCamera(
        pos=np.array([2.5, 10.0, EYE_HEIGHT_M], dtype=float),
        yaw_deg=90.0,
        pitch_deg=0.0,
        mode="walk",
    )
    assert cam.forward_vector()[0] > 0.9

    for _ in range(40):
        cam.step(ExploreInput(forward=1.0), 0.05, collider=collider)

    assert float(cam.pos[0]) > 3.5
    assert float(cam.pos[0]) < 5.0 - 0.2
    assert abs((float(cam.pos[2]) - EYE_HEIGHT_M) - 0.0) < 0.15

    # Standing on roof: surface_below reports ~6.0 m and walking on the roof stays solidly at 6.0 m.
    roof_z = collider.surface_below(10.0, 10.0, 10.0)
    assert roof_z == pytest.approx(6.0, abs=0.15)

    roof_cam = ExploreCamera(
        pos=np.array([10.0, 10.0, 6.0 + EYE_HEIGHT_M], dtype=float),
        yaw_deg=0.0,
        pitch_deg=0.0,
        mode="walk",
        on_ground=True,
    )
    for _ in range(10):
        roof_cam.step(ExploreInput(forward=1.0), 0.05, collider=collider)

    assert float(roof_cam.pos[1]) > 11.0
    assert abs((float(roof_cam.pos[2]) - EYE_HEIGHT_M) - 6.0) < 0.15
    assert roof_cam.on_ground is True


def test_mainwindow_fly_to_walk_lands_on_building_roof_and_solid_toggle():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win._may_close = lambda: True
    win.synchronous = True
    try:
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        win.project.add_building(box(0.0, 0.0, 10.0, 10.0), height=6.0, base_z=0.0)
        win.render_model()

        win.enter_present()
        app.processEvents()
        assert win.is_presenting is True

        started = win.start_present_explore("fly")
        app.processEvents()
        assert started is True
        assert win.is_exploring is True
        assert win._explore_cam is not None
        assert win._explore_cam.mode == "fly"

        # Hover in Fly mode above the 6.0 m building roof.
        win._explore_cam.pos[:] = [5.0, 5.0, 10.0]
        win._explore_cam.vel[:] = 0.0
        win._explore_apply_camera(render=True)
        app.processEvents()

        # Verify ExploreSolidBtn is present and checked by default.
        solid_btn = win.explore_hud.findChild(QtWidgets.QAbstractButton, "ExploreSolidBtn")
        assert solid_btn is not None
        assert solid_btn.isCheckable()
        assert solid_btn.isChecked() is True
        assert win._explore_solid is True

        # Switch Fly -> Walk and step: character lands and stands solidly ON TOP of the 6.0 m roof.
        win.set_explore_mode("walk")
        app.processEvents()
        assert win._explore_cam.mode == "walk"

        for _ in range(16):
            win.step_present_explore(0.05, ExploreInput())
        app.processEvents()

        assert float(win._explore_cam.pos[2]) >= 6.0 + 1.0
        assert abs((float(win._explore_cam.pos[2]) - EYE_HEIGHT_M) - 6.0) < 0.25
        vtk_cam = win.main_view.renderer.GetActiveCamera()
        assert float(vtk_cam.GetPosition()[2]) >= 6.0 + 1.0

        # Solid toggle updates state and button cleanly.
        win.set_explore_solid(False)
        app.processEvents()
        assert win._explore_solid is False
        assert solid_btn.isChecked() is False

        solid_btn.click()
        app.processEvents()
        assert win._explore_solid is True
        assert solid_btn.isChecked() is True
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()
