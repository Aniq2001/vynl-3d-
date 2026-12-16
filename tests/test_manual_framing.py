"""Tests for Manual 3D Framing Builder (engine, arrays, studio dialog & MainWindow E2E)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper import manual_framing as mf
from postterra_sketchmapper.project import Project


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_all_profiles_build_valid_closed_geometry():
    for key in mf.PROFILE_ORDER:
        parts = mf.build_profile_parts(key, length=3.0)
        assert parts, key
        total_v = sum(len(p.vertices) for p in parts)
        total_f = sum(len(p.faces) for p in parts)
        assert total_v >= 8 and total_f >= 12, key
        xs = np.concatenate([p.vertices[:, 0] for p in parts])
        assert xs.min() == pytest.approx(0.0, abs=1e-4)
        assert xs.max() == pytest.approx(3.0, abs=1e-4)


def test_member_matrix_horizontal_vertical_and_sloped():
    # Horizontal along +X
    M, L, pitch, yaw = mf.member_matrix_between((0, 0, 1), (4, 0, 1))
    assert L == pytest.approx(4.0)
    assert pitch == pytest.approx(0.0)
    assert yaw == pytest.approx(0.0)
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3), atol=1e-6)

    # Vertical post up +Z
    Mv, Lv, pv, _ = mf.member_matrix_between((1, 2, 0), (1, 2, 3))
    assert Lv == pytest.approx(3.0)
    assert pv == pytest.approx(90.0)
    assert np.allclose(Mv[:3, :3] @ Mv[:3, :3].T, np.eye(3), atol=1e-6)

    # Sloped A-frame rafter (~66 deg)
    Ms, Ls, ps, _ = mf.member_matrix_between((0, 0, 0.6), (3.05, 0, 7.4))
    assert Ls == pytest.approx(math.hypot(3.05, 6.8), rel=1e-4)
    assert ps == pytest.approx(math.degrees(math.atan2(6.8, 3.05)), abs=1e-3)
    assert np.allclose(Ms[:3, :3] @ Ms[:3, :3].T, np.eye(3), atol=1e-6)


def test_place_single_members_and_pier_with_undo():
    prj = Project()
    m1 = mf.place_member_between(prj, (0, 0, 0.5), (6.1, 0, 0.5), profile="cpurlin_2x4")
    m2 = mf.place_member_polar(prj, (0, 0, 0.6), length=5.0, pitch_deg=45.0, yaw_deg=0.0, profile="timber_beam")
    m3 = mf.place_pier(prj, 1.5, 2.0, z0=0.0, height=0.45)

    assert len(prj.models) == 3
    assert m1.source == "manual_frame:cpurlin_2x4"
    assert m2.source == "manual_frame:timber_beam"
    assert m3.source == "manual_frame:concrete_pier"
    assert mf.frame_summary(prj)["count"] == 3

    lo, hi = m3.bounds()
    assert lo[2] == pytest.approx(0.0, abs=1e-3)
    assert hi[2] == pytest.approx(0.45, abs=1e-3)

    assert prj.undo()
    assert len(prj.models) == 2


def test_pier_joist_subframe_layers_instancing_and_undo():
    prj = Project()
    spec = mf.PierJoistSpec(
        width=6.0, length=6.0, pier_height=0.45,
        pier_spacing_x=2.0, pier_spacing_y=2.0, joist_spacing=0.60,
        include_piers=True, include_bearers=True, include_rim=True,
        include_joists=True, include_deck=True, separate_parts=True,
    )
    preview = mf.preview_pier_joist_counts(spec)
    res = mf.build_pier_joist_frame(prj, spec)

    assert res["total"] == preview["total"]
    assert res["counts"]["piers"] == 16
    assert res["counts"]["rim"] == 4
    assert res["counts"]["joists"] >= 10
    assert res["counts"]["planks"] >= 30
    assert len(prj.models) == res["total"]

    # Identical piers share MeshPart list for fast instancing
    piers = [m for m in prj.models if m.source == "manual_frame:concrete_pier"]
    assert len(piers) == 16
    assert piers[0].parts is piers[-1].parts

    # Single-step undo removes the whole sub-frame cleanly
    assert prj.undo()
    assert len(prj.models) == 0


def test_aframe_skeleton_layers_and_undo():
    prj = Project()
    spec = mf.AFrameSkeletonSpec(
        origin_x=0.0, origin_y=0.0, base_z=0.65,
        span_width=6.1, run_length=6.1, peak_height=6.8,
        rafter_spacing=0.80, collar_height=2.65, purlin_rows=5,
        separate_parts=True,
    )
    preview = mf.preview_aframe_counts(spec)
    res = mf.build_aframe_skeleton(prj, spec)

    assert res["total"] == preview["total"]
    assert res["counts"]["sole_plates"] == 2
    assert res["counts"]["ridge"] == 1
    assert res["counts"]["purlins"] == 10
    assert res["counts"]["rafters"] >= 16
    assert 60.0 < res["pitch_deg"] < 72.0
    assert len(prj.models) == res["total"]

    assert prj.undo()
    assert len(prj.models) == 0


def test_linear_and_grid_array_spacing_and_span():
    prj = Project()
    pier = mf.place_pier(prj, 0.0, 0.0, z0=0.0, height=0.45)

    # 2D 4x3 grid array (creates 11 new copies -> 12 piers total)
    res = mf.array_selection(
        prj, [], [pier.id],
        count1=4, step1=(1.5, 0.0, 0.0),
        count2=3, step2=(0.0, 2.0, 0.0),
        mode="spacing",
    )
    assert res["created"] == 11
    assert len(prj.models) == 12
    xs = sorted({round(float(m.matrix[0, 3]), 2) for m in prj.models})
    ys = sorted({round(float(m.matrix[1, 3]), 2) for m in prj.models})
    assert xs == [0.0, 1.5, 3.0, 4.5]
    assert ys == [0.0, 2.0, 4.0]

    # Single undo removes all 11 arrayed copies
    assert prj.undo()
    assert len(prj.models) == 1

    # Total span mode: 5 copies across 6.0 m -> 0.0, 1.5, 3.0, 4.5, 6.0
    res2 = mf.array_selection(
        prj, [], [pier.id],
        count1=5, step1=(6.0, 0.0, 0.0),
        mode="span",
    )
    assert res2["created"] == 4
    xs2 = sorted(round(float(m.matrix[0, 3]), 2) for m in prj.models)
    assert xs2 == [0.0, 1.5, 3.0, 4.5, 6.0]


def test_mainwindow_manual_framing_e2e(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win._may_close = lambda: True  # unsaved work: the question would wait for an answer for ever
    try:
        win.new_scene()
        assert hasattr(win.top_bar, "frame_btn")
        assert win.top_bar.frame_btn.text() == "Frame"

        dlg = win.open_manual_framing()
        assert dlg.isVisible()

        # 1. Build Pier & Joist Sub-Frame via dialog button
        dlg.pj_inc_deck.setChecked(True)
        dlg.build_pier_btn.click()
        n_after_pier = len(win.project.models)
        assert n_after_pier > 30

        # 2. Match A-Frame deck top and build A-Frame Skeleton on top!
        dlg._match_pier_deck()
        dlg.build_af_btn.click()
        n_after_af = len(win.project.models)
        assert n_after_af > n_after_pier + 20

        # 3. Exact single stick placement
        dlg.place_stick_btn.click()
        assert len(win.project.models) == n_after_af + 1

        # 4. Array the selected stick 3x along Y
        dlg.ar_c1.setValue(3)
        dlg.ar_dy1.setValue(1.0)
        dlg.run_array_btn.click()
        assert len(win.project.models) == n_after_af + 3

        # 5. Interactive 3D stick draw mode toggle + exit cleanly
        dlg.draw_toggle_btn.setChecked(True)
        assert win.click_mode == "frame_draw"
        win.set_mode("select")
        assert win.click_mode == "select"
        assert not dlg.draw_toggle_btn.isChecked()

        dlg.close()
    finally:
        win._may_close = lambda: True  # never ask to save: the question would wait for ever
        win.close()
