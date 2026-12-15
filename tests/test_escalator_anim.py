"""End-to-end tests for Live 3D Escalator Animation (escalator_anim.py + ui/escalator_anim_tools.py)."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import escalator_anim as ea
from postterra_sketchmapper.project import Project


def _parts_by_name(parts: list) -> dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]]:
    return {name: (np.asarray(V, float), np.asarray(F, np.int64), tuple(rgb)) for name, V, F, rgb in parts}


def test_moving_parts_fixed_topology_and_motion():
    phases = (0.0, 0.2, 0.5, 0.8)
    directions = ("up", "down")

    for key in ("escalator", "escalator_pair", "travelator"):
        assert ea.is_escalator_key(key)
        vals = ds.design(key).values()

        pitch = ea.step_pitch_m(key, vals)
        assert np.isfinite(pitch) and pitch > 0.0

        ref_parts = ea.moving_parts(key, vals, 0.0, "up")
        assert len(ref_parts) == 3
        ref_map = _parts_by_name(ref_parts)
        assert set(ref_map.keys()) == {"steps", "safety", "handrail"}

        ref_shapes = {}
        for name, (V, F, rgb) in ref_map.items():
            assert V.ndim == 2 and V.shape[1] == 3 and len(V) > 0
            assert F.ndim == 2 and F.shape[1] == 3 and len(F) > 0
            assert np.all(np.isfinite(V))
            assert F.min() >= 0 and F.max() < len(V)
            assert len(rgb) == 3
            ref_shapes[name] = (V.shape, F.shape)

        # Fixed topology across all phases and both directions (required for in-place VTK updates)
        for direction in directions:
            for phase in phases:
                parts = ea.moving_parts(key, vals, phase, direction)
                assert len(parts) == 3
                pmap = _parts_by_name(parts)
                assert set(pmap.keys()) == {"steps", "safety", "handrail"}
                for name, (V, F, _rgb) in pmap.items():
                    assert (V.shape, F.shape) == ref_shapes[name]
                    assert np.all(np.isfinite(V))

        # Measurable directional motion between two non-wrapping interior phases
        phase_a, phase_b = 0.15, 0.40
        up_a = _parts_by_name(ea.moving_parts(key, vals, phase_a, "up"))["steps"][0]
        up_b = _parts_by_name(ea.moving_parts(key, vals, phase_b, "up"))["steps"][0]
        dn_a = _parts_by_name(ea.moving_parts(key, vals, phase_a, "down"))["steps"][0]
        dn_b = _parts_by_name(ea.moving_parts(key, vals, phase_b, "down"))["steps"][0]

        if key == "escalator":
            assert float(up_b[:, 1].mean() - up_a[:, 1].mean()) > 1e-3
            assert float(up_b[:, 2].mean() - up_a[:, 2].mean()) > 1e-3
            assert float(dn_b[:, 1].mean() - dn_a[:, 1].mean()) < -1e-3
            assert float(dn_b[:, 2].mean() - dn_a[:, 2].mean()) < -1e-3
        elif key == "travelator":
            assert float(up_b[:, 1].mean() - up_a[:, 1].mean()) > 1e-3
            assert float(dn_b[:, 1].mean() - dn_a[:, 1].mean()) < -1e-3
        else:
            # escalator_pair: left lane (x < 0) and right lane (x > 0) run in opposite directions
            left_up = up_a[:, 0] < 0.0
            right_up = up_a[:, 0] > 0.0
            assert left_up.any() and right_up.any()
            assert float(up_b[left_up, 1].mean() - up_a[left_up, 1].mean()) > 1e-3
            assert float(up_b[left_up, 2].mean() - up_a[left_up, 2].mean()) > 1e-3
            assert float(up_b[right_up, 1].mean() - up_a[right_up, 1].mean()) < -1e-3
            assert float(up_b[right_up, 2].mean() - up_a[right_up, 2].mean()) < -1e-3

            left_dn = dn_a[:, 0] < 0.0
            right_dn = dn_a[:, 0] > 0.0
            assert left_dn.any() and right_dn.any()
            assert float(dn_b[left_dn, 1].mean() - dn_a[left_dn, 1].mean()) < -1e-3
            assert float(dn_b[left_dn, 2].mean() - dn_a[left_dn, 2].mean()) < -1e-3
            assert float(dn_b[right_dn, 1].mean() - dn_a[right_dn, 1].mean()) > 1e-3
            assert float(dn_b[right_dn, 2].mean() - dn_a[right_dn, 2].mean()) > 1e-3

    # Non-escalator keys must be rejected cleanly
    assert not ea.is_escalator_key("stairs_straight")
    assert not ea.is_escalator_key(None)

    # Verify transform_points handles 3D rotation + translation accurately
    M = np.eye(4, dtype=float)
    M[0, 0], M[0, 1] = 0.0, -1.0  # +90 deg rotation around Z
    M[1, 0], M[1, 1] = 1.0, 0.0
    M[:3, 3] = [10.0, -5.0, 2.5]
    pts = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=float)
    expected = np.array([[8.0, -4.0, 5.5], [10.0, -5.0, 2.5]], dtype=float)
    transformed = ea.transform_points(pts, M)
    assert np.allclose(transformed, expected, atol=1e-9)


def test_anim_config_serialization_and_project_roundtrip(tmp_path):
    # Config serialization + speed clamping + invalid fallback
    cfg = ea.EscalatorAnimConfig(enabled=True, direction="down", speed=0.85)
    parsed = ea.EscalatorAnimConfig.from_text(cfg.to_text())
    assert parsed.enabled is True
    assert parsed.direction == "down"
    assert parsed.speed == pytest.approx(0.85)

    assert ea.EscalatorAnimConfig(speed=0.01).speed == pytest.approx(0.10)
    assert ea.EscalatorAnimConfig(speed=5.00).speed == pytest.approx(1.50)
    assert ea.EscalatorAnimConfig.from_text("on=1;dir=up;speed=9.9").speed == pytest.approx(1.50)
    assert ea.EscalatorAnimConfig.from_text("on=1;dir=down;speed=-1.0").speed == pytest.approx(0.10)

    for bad in (None, "", "garbage", "on=maybe;dir=sideways;speed=nan"):
        fallback = ea.EscalatorAnimConfig.from_text(bad)
        assert fallback.enabled is False
        assert fallback.direction in ("up", "down")
        assert 0.10 <= fallback.speed <= 1.50

    # Place an escalator and a non-escalator in a Project, configure, save, and reload
    prj = Project()
    g_esc, m_esc = ds.place_model(prj, "escalator", (2.0, 3.0, 0.0), turn_deg=30.0)
    g_stair, m_stair = ds.place_model(prj, "stairs_straight", (-4.0, 0.0, 0.0))

    assert ea.is_escalator_model(prj, m_esc)
    assert ea.escalator_design_key(prj, m_esc) == "escalator"
    assert not ea.is_escalator_model(prj, m_stair)
    assert ea.resolve_escalator(prj, g_stair) == (None, None)

    assert ea.set_anim_config(prj, g_esc, cfg) is True
    assert ea.get_anim_config(prj, g_esc) == cfg
    assert ea.get_anim_config(prj, m_esc) == cfg

    save_path = tmp_path / "escalator_anim_roundtrip.ptsm"
    prj.save(save_path)
    reloaded = Project.open(save_path)

    escs = ea.all_escalators(reloaded)
    assert len(escs) == 1
    g2, m2, key2, vals2, cfg2 = escs[0]
    assert key2 == "escalator"
    assert g2 is not None and m2 is not None
    assert vals2["height"] == pytest.approx(ds.design("escalator").values()["height"])
    assert cfg2.enabled is True
    assert cfg2.direction == "down"
    assert cfg2.speed == pytest.approx(0.85)
    assert ea.get_anim_config(reloaded, g2) == cfg2
    assert ea.get_anim_config(reloaded, m2) == cfg2


def test_mainwindow_escalator_animation_live_step_and_entity_info():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        g_esc, m_esc = ds.place_model(win.project, "escalator", (0.0, 0.0, 0.0))
        g_pair, m_pair = ds.place_model(win.project, "escalator_pair", (6.0, 0.0, 0.0))
        g_trav, m_trav = ds.place_model(win.project, "travelator", (14.0, 0.0, 0.0))
        win._render_model_now()

        assert len(ea.all_escalators(win.project)) == 3

        # Select the escalator group and verify Entity Info displays EscalatorAnimPanel
        win.select_group(g_esc.id)
        win._fill_entity()
        app.processEvents()

        panel = win.findChild(QtWidgets.QFrame, "EscalatorAnimPanel")
        assert panel is not None
        toggle = panel.findChild(QtWidgets.QCheckBox, "EscalatorAnimToggle")
        dir_combo = panel.findChild(QtWidgets.QComboBox, "EscalatorAnimDir")
        speed_box = panel.findChild(QtWidgets.QDoubleSpinBox, "EscalatorAnimSpeed")
        rev_btn = panel.findChild(QtWidgets.QPushButton, "EscalatorAnimReverse")
        assert toggle is not None and not toggle.isChecked()
        assert dir_combo is not None and dir_combo.count() == 2
        assert speed_box is not None and speed_box.value() == pytest.approx(ea.SPEED_DEFAULT)
        assert rev_btn is not None

        # Enable live animation on the escalator
        updated = win.set_escalator_animation(g_esc, enabled=True, direction="up", speed=0.75)
        assert updated is not None and updated.enabled is True and updated.speed == pytest.approx(0.75)
        assert win.sync_escalator_animations() >= 1
        assert win._esc_timer.isActive()
        assert m_esc.id in win._esc_actors

        # Snapshot VTK actor IDs and mesh vertex arrays, step deterministically, verify in-place update
        entry_before = win._esc_actors[m_esc.id]
        assert len(entry_before["actors"]) == 3
        before_actor_ids = [id(actor) for actor, _mesh, _name in entry_before["actors"]]
        before_points = [np.asarray(mesh.points, float).copy() for _actor, mesh, _name in entry_before["actors"]]

        active_after_step = win.step_escalator_animation(0.25)
        assert active_after_step >= 1

        entry_after = win._esc_actors[m_esc.id]
        after_actor_ids = [id(actor) for actor, _mesh, _name in entry_after["actors"]]
        after_points = [np.asarray(mesh.points, float).copy() for _actor, mesh, _name in entry_after["actors"]]

        assert after_actor_ids == before_actor_ids  # exact same VTK actor objects reused in-place
        for pts_before, pts_after in zip(before_points, after_points):
            assert pts_before.shape == pts_after.shape
            assert np.all(np.isfinite(pts_after))
            assert not np.allclose(pts_before, pts_after)

        # Also verify pair & travelator animate smoothly together
        win.set_escalator_animation(g_pair, enabled=True, direction="up", speed=0.60)
        win.set_escalator_animation(g_trav, enabled=True, direction="up", speed=0.60)
        assert win.sync_escalator_animations() == 3
        assert m_pair.id in win._esc_actors and m_trav.id in win._esc_actors
        assert win.step_escalator_animation(0.10) == 3

        # Reverse direction on the first escalator
        assert win.reverse_escalator_direction(g_esc) >= 1
        assert ea.get_anim_config(win.project, g_esc).direction == "down"

        # Disable all animations -> overlay actors removed and timer stopped
        win.toggle_escalator_animation(g_pair, enabled=False)
        win.toggle_escalator_animation(g_trav, enabled=False)
        win.toggle_escalator_animation(g_esc, enabled=False)
        assert ea.get_anim_config(win.project, g_esc).enabled is False
        assert not win._esc_actors
        assert not win._esc_timer.isActive()
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()


def test_cad_escanim_commands_and_designs_panel_options():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # DesignsPanel shows escalator_anim_opts only for escalator / escalator_pair / travelator
        for key in ("escalator", "escalator_pair", "travelator"):
            win.designs_panel.select(key)
            assert not win.designs_panel.escalator_anim_opts.isHidden()

        win.designs_panel.select("stairs_straight")
        assert win.designs_panel.escalator_anim_opts.isHidden()

        # Verify DesignsPanel exposes escalator_anim_config()
        win.designs_panel.select("escalator")
        place_toggle = win.designs_panel.escalator_anim_opts.findChild(QtWidgets.QCheckBox, "EscalatorPlaceToggle")
        assert place_toggle is not None
        place_toggle.setChecked(True)
        place_cfg = win.designs_panel.escalator_anim_config()
        assert isinstance(place_cfg, ea.EscalatorAnimConfig)
        assert place_cfg.enabled is True

        # Typed CAD command ESCANIM on a placed escalator
        g, m = ds.place_model(win.project, "escalator", (0.0, 0.0, 0.0))
        win._render_model_now()
        win.select_group(g.id)

        win._cmd_submit("ESCANIM on")
        cfg = ea.get_anim_config(win.project, g)
        assert cfg.enabled is True
        assert m.id in win._esc_actors
        assert win._esc_timer.isActive()

        win._cmd_submit("ESCANIM 0.9")
        cfg = ea.get_anim_config(win.project, g)
        assert cfg.speed == pytest.approx(0.9)

        win._cmd_submit("ESCANIM reverse")
        cfg = ea.get_anim_config(win.project, g)
        assert cfg.direction == "down"

        win._cmd_submit("ESCANIM off")
        cfg = ea.get_anim_config(win.project, g)
        assert cfg.enabled is False
        assert m.id not in win._esc_actors
        assert not win._esc_timer.isActive()
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()
