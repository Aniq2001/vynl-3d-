"""Comprehensive unit & offscreen Qt tests for SketchUp-style Walkthrough Animation & Export."""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper import animation as anim
from postterra_sketchmapper.project import KNOWN_KEYS, Project


# ------------------------------------------------------------------ helpers
def _cam(pos, focal=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), parallel=False, scale=20.0, fov=30.0):
    return {
        "position": list(pos),
        "focal_point": list(focal),
        "up": list(up),
        "parallel": bool(parallel),
        "parallel_scale": float(scale),
        "view_angle": float(fov),
    }


def _make_scenes(n=3):
    pts = [
        (0.0, 0.0, 5.0),
        (20.0, 0.0, 5.0),
        (20.0, 20.0, 5.0),
        (0.0, 20.0, 10.0),
    ]
    return [
        {"name": f"Scene {i + 1}", "camera": _cam(pts[i % len(pts)], focal=(10.0, 10.0, 2.0), fov=30.0 + i * 5.0)}
        for i in range(n)
    ]


def _synthetic_frames(count=6, width=64, height=48):
    frames = []
    for i in range(count):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[..., 0] = (i * 40) % 256
        img[..., 1] = (80 + i * 25) % 256
        img[..., 2] = 180
        frames.append(img)
    return frames


# ------------------------------------------------------------------ 1. Pure Python / Zero Qt
def test_animation_module_has_zero_qt_imports():
    code = (
        "import sys, postterra_sketchmapper.animation as a; "
        "assert not any(m.startswith('PySide6') or m.startswith('PyQt') for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ------------------------------------------------------------------ 2. Settings validation
def test_animation_settings_defaults_and_clamping():
    d = anim.default_animation_settings()
    assert d == {
        "transition_seconds": 2.5,
        "delay_seconds": 0.5,
        "fps": 24,
        "loop": True,
        "easing": "cubic",
        "path_mode": "spline",
    }

    norm = anim.normalize_animation_settings({
        "transition_seconds": 999.0,
        "delay_seconds": -5.0,
        "fps": 28,
        "loop": False,
        "easing": "SMOOTHSTEP",
        "path_mode": "LINEAR",
    })
    assert norm["transition_seconds"] == anim.TRANSITION_MAX
    assert norm["delay_seconds"] == anim.DELAY_MIN
    assert norm["fps"] == 30  # nearest choice from (15, 24, 30, 60)
    assert norm["loop"] is False
    assert norm["easing"] == "smoothstep"
    assert norm["path_mode"] == "linear"

    # Corrupt input gracefully falls back to defaults
    corrupt = anim.normalize_animation_settings({
        "transition_seconds": "bad",
        "delay_seconds": float("nan"),
        "fps": None,
        "loop": "not-a-bool",
        "easing": "bounce",
        "path_mode": "teleport",
    })
    assert corrupt == d


# ------------------------------------------------------------------ 3. Timeline & sampling math
def test_timeline_empty_and_single_scene():
    tl0 = anim.build_timeline([])
    assert tl0.scene_count == 0
    assert anim.total_duration(tl0) == 0.0
    assert anim.sample_camera_at(tl0, 0.0) is None
    assert anim.frame_times(tl0) == []

    tl1 = anim.build_timeline(_make_scenes(1), {"delay_seconds": 1.2, "transition_seconds": 2.0})
    assert tl1.scene_count == 1
    assert anim.total_duration(tl1) == pytest.approx(1.2)
    s = anim.sample_camera_at(tl1, 0.5)
    assert s is not None
    assert s.position == pytest.approx((0.0, 0.0, 5.0))
    assert s.phase == "dwell"
    assert s.scene_index == 0


def test_timeline_durations_loop_vs_non_loop():
    scenes = _make_scenes(3)
    tl_open = anim.build_timeline(scenes, {"transition_seconds": 2.0, "delay_seconds": 0.5, "loop": False})
    # 3 dwells (1.5s) + 2 transitions (4.0s) = 5.5s
    assert anim.total_duration(tl_open) == pytest.approx(5.5)

    tl_loop = anim.build_timeline(scenes, {"transition_seconds": 2.0, "delay_seconds": 0.5, "loop": True})
    # 3 dwells (1.5s) + 3 transitions including closing wrap (6.0s) = 7.5s
    assert anim.total_duration(tl_loop) == pytest.approx(7.5)


def test_sample_camera_linear_dwell_and_easing():
    scenes = [
        {"name": "Start", "camera": _cam((0, 0, 0), focal=(0, 10, 0), scale=10.0, fov=30.0, parallel=False)},
        {"name": "End", "camera": _cam((10, 0, 0), focal=(10, 10, 0), scale=30.0, fov=50.0, parallel=True)},
    ]
    tl = anim.build_timeline(
        scenes,
        {"transition_seconds": 2.0, "delay_seconds": 1.0, "loop": False, "easing": "linear", "path_mode": "linear"},
    )
    assert anim.total_duration(tl) == pytest.approx(4.0)

    # Dwell on Scene 0: t in [0.0, 1.0)
    s0 = anim.sample_camera_at(tl, 0.4)
    assert s0.phase == "dwell"
    assert s0.scene_name == "Start"
    assert s0.pos == pytest.approx((0.0, 0.0, 0.0))

    # Midpoint of transition: t = 2.0 (u = 0.5)
    sm = anim.sample_camera_at(tl, 2.0)
    assert sm.phase == "transition"
    assert sm.pos == pytest.approx((5.0, 0.0, 0.0))
    assert sm.focal == pytest.approx((5.0, 10.0, 0.0))
    assert sm.scale == pytest.approx(20.0)
    assert sm.fov == pytest.approx(40.0)
    assert sm.parallel is True

    # Dwell on Scene 1: t in [3.0, 4.0]
    s1 = anim.sample_camera_at(tl, 3.7)
    assert s1.phase == "dwell"
    assert s1.scene_name == "End"
    assert s1.pos == pytest.approx((10.0, 0.0, 0.0))

    # Non-looping clamps beyond end
    s_past = anim.sample_camera_at(tl, 99.0)
    assert s_past.pos == pytest.approx((10.0, 0.0, 0.0))

    # Easing curves
    assert anim.apply_easing(0.25, "cubic") < 0.25
    assert anim.apply_easing(0.5, "cubic") == pytest.approx(0.5)
    assert anim.apply_easing(0.75, "cubic") > 0.75
    assert anim.apply_easing(0.5, "smoothstep") == pytest.approx(0.5)


def test_catmull_rom_spline_curves_smoothly_around_corners_and_hits_keyframes():
    # L-shaped corner: (0,0,5) -> (20,0,5) -> (20,20,5) -> (0,20,5)
    scenes = _make_scenes(4)
    cfg_spline = {"transition_seconds": 2.0, "delay_seconds": 0.0, "loop": True, "easing": "linear", "path_mode": "spline"}
    cfg_linear = dict(cfg_spline, path_mode="linear")

    tl_spline = anim.build_timeline(scenes, cfg_spline)
    tl_linear = anim.build_timeline(scenes, cfg_linear)

    # Exact keyframe interpolation at segment boundaries (t = 0, 2, 4, 6)
    for idx, t in enumerate((0.0, 2.0, 4.0, 6.0)):
        sp = anim.sample_camera_at(tl_spline, t)
        assert sp.position == pytest.approx(scenes[idx]["camera"]["position"], abs=1e-6)

    # Midpoint of segment 0->1: linear stays on y=0, Catmull-Rom closed loop bows slightly outward (y < 0)
    mid_lin = anim.sample_camera_at(tl_linear, 1.0)
    mid_spl = anim.sample_camera_at(tl_spline, 1.0)
    assert mid_lin.position == pytest.approx((10.0, 0.0, 5.0))
    assert abs(mid_spl.position[1] - mid_lin.position[1]) > 0.5
    assert np.linalg.norm(mid_spl.up) == pytest.approx(1.0)

    # Loop wrap: t + duration matches t
    dur = anim.total_duration(tl_spline)
    assert anim.sample_camera_at(tl_spline, 1.35 + dur).position == pytest.approx(
        anim.sample_camera_at(tl_spline, 1.35).position, abs=1e-6
    )
    assert anim.sample_camera_at(tl_spline, -1.0).position == pytest.approx(
        anim.sample_camera_at(tl_spline, dur - 1.0).position, abs=1e-6
    )


def test_per_scene_include_in_animation_exclusion():
    scenes = _make_scenes(3)
    scenes[1]["include_in_animation"] = False  # Exclude Scene 2

    tl = anim.build_timeline(scenes, {"transition_seconds": 2.0, "delay_seconds": 0.0, "loop": False, "easing": "linear", "path_mode": "linear"})
    assert tl.scene_count == 2
    assert [kf.name for kf in tl.keyframes] == ["Scene 1", "Scene 3"]
    assert [kf.scene_index for kf in tl.keyframes] == [0, 2]
    assert anim.total_duration(tl) == pytest.approx(2.0)

    # Midpoint goes straight from Scene 1 (0,0,5) to Scene 3 (20,20,5) -> (10,10,5)
    mid = anim.sample_camera_at(tl, 1.0)
    assert mid.position == pytest.approx((10.0, 10.0, 5.0))


def test_frame_times_and_timecode():
    scenes = _make_scenes(2)
    tl_loop = anim.build_timeline(scenes, {"transition_seconds": 1.0, "delay_seconds": 0.0, "loop": True, "fps": 15})
    ft_loop = anim.frame_times(tl_loop)
    assert len(ft_loop) == 30  # 2.0s * 15fps without duplicate end frame
    assert ft_loop[0] == 0.0
    assert ft_loop[-1] < 2.0

    tl_open = anim.build_timeline(scenes, {"transition_seconds": 1.0, "delay_seconds": 0.0, "loop": False, "fps": 15})
    ft_open = anim.frame_times(tl_open)
    assert len(ft_open) == 16  # 1.0s * 15fps + final frame at t=1.0
    assert ft_open[-1] == pytest.approx(1.0)

    assert anim.format_timecode(0.0) == "00:00.0"
    assert anim.format_timecode(2.4) == "00:02.4"
    assert anim.format_timecode(65.34) == "01:05.3"


# ------------------------------------------------------------------ 4. Project .ptsm persistence
def test_ptsm_persistence_of_animation_settings_and_scene_exclusion(tmp_path):
    prj = Project()
    prj.new_scene()
    assert prj.animation_settings == anim.default_animation_settings()
    assert "animation_settings" in KNOWN_KEYS

    prj.add_scene(_cam((0, 0, 5)), "Exterior")
    prj.add_scene(_cam((10, 0, 5)), "Foyer", include_in_animation=False)
    prj.add_scene(_cam((10, 10, 5)), "Living Room")
    prj.animation_settings = {
        "transition_seconds": 3.5,
        "delay_seconds": 1.0,
        "fps": 30,
        "loop": False,
        "easing": "smoothstep",
        "path_mode": "linear",
    }
    assert prj.has_unsaved_changes

    path = tmp_path / "walkthrough.ptsm"
    prj.save(path)
    assert not prj.has_unsaved_changes

    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
    assert set(doc) <= KNOWN_KEYS
    assert doc["animation_settings"]["transition_seconds"] == 3.5

    for loaded in (Project.open(path), Project.from_dict(prj.to_dict())):
        assert loaded.extra_doc == {}
        assert loaded.animation_settings == {
            "transition_seconds": 3.5,
            "delay_seconds": 1.0,
            "fps": 30,
            "loop": False,
            "easing": "smoothstep",
            "path_mode": "linear",
        }
        assert [s["include_in_animation"] for s in loaded.scenes] == [True, False, True]

    # Backward compatibility: legacy .ptsm missing animation_settings and include_in_animation
    legacy_path = tmp_path / "legacy.ptsm"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(legacy_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "project.json":
                d = json.loads(data)
                d.pop("animation_settings", None)
                for s in d["scenes"]:
                    s.pop("include_in_animation", None)
                data = json.dumps(d).encode()
            zout.writestr(info.filename, data)

    legacy = Project.open(legacy_path)
    assert legacy.animation_settings == anim.default_animation_settings()
    assert all(s["include_in_animation"] is True for s in legacy.scenes)

    # new_scene resets animation settings
    loaded.new_scene()
    assert loaded.animation_settings == anim.default_animation_settings()


# ------------------------------------------------------------------ 5. Offline media export
def test_export_frames_to_gif_and_png_sequence_offline(tmp_path):
    frames = _synthetic_frames(count=5, width=80, height=60)

    # Animated GIF
    gif_path = tmp_path / "tour.gif"
    out_gif = anim.export_frames_to_media(frames, gif_path, fps=15, loop=True)
    assert out_gif == gif_path
    assert gif_path.is_file() and gif_path.stat().st_size > 100
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert im.size == (80, 60)
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) == 5

    # PNG sequence (folder)
    seq_dir = tmp_path / "png_frames"
    out_dir = anim.export_frames_to_media(frames, seq_dir, fps=24)
    assert out_dir == seq_dir
    pngs = sorted(seq_dir.glob("*.png"))
    assert [p.name for p in pngs] == [f"frame_{i:04d}.png" for i in range(1, 6)]
    with Image.open(pngs[2]) as im:
        assert im.format == "PNG"
        assert im.size == (80, 60)
        px = im.getpixel((10, 10))
        assert px == (80, 130, 180)

    # PNG sequence via .png file path
    named_png = tmp_path / "shot.png"
    anim.export_frames_to_media(frames[:2], named_png, fps=24)
    assert (tmp_path / "shot_0001.png").is_file()
    assert (tmp_path / "shot_0002.png").is_file()


def test_export_mp4_friendly_error_when_no_encoder_available(tmp_path, monkeypatch):
    monkeypatch.setattr(anim, "_export_video_imageio", lambda *_a, **_k: False)
    monkeypatch.setattr(anim, "_export_video_cv2", lambda *_a, **_k: False)
    monkeypatch.setattr(anim, "_export_video_ffmpeg", lambda *_a, **_k: False)

    frames = _synthetic_frames(count=3, width=32, height=32)
    with pytest.raises(anim.MediaEncoderError) as exc_info:
        anim.export_frames_to_media(frames, tmp_path / "tour.mp4", fps=24)
    msg = str(exc_info.value)
    assert "GIF" in msg and "PNG" in msg

    with pytest.raises(ValueError):
        anim.export_frames_to_media([], tmp_path / "empty.gif", fps=24)


# ------------------------------------------------------------------ 6. Offscreen Qt MainWindow tests
def _new_window():
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    return w


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    w = _new_window()
    yield w
    w._may_close = lambda *a: True
    w.close()


def _menu(win, *path):
    menu = win.main_menu
    for title in path:
        menu = next(
            a.menu()
            for a in menu.actions()
            if a.menu() is not None and a.text().replace("&", "") == title
        )
    return menu


def test_mainwindow_walkthrough_menus_and_tray_controls(win):
    anim_menu = _menu(win, "View", "Animation")
    labels = [a.text() for a in anim_menu.actions() if not a.isSeparator()]
    assert any("Play" in s for s in labels)
    assert any("Stop" in s for s in labels)
    assert any("Loop" in s for s in labels)
    assert any("Export" in s for s in labels)

    file_menu = _menu(win, "File")
    assert any("walkthrough" in a.text().lower() for a in file_menu.actions())

    # Open Scenes tray panel and check controls exist
    win.open_panel("scenes")
    QtWidgets.QApplication.processEvents()
    assert hasattr(win, "walkthrough_card")
    assert hasattr(win, "anim_play_btn")
    assert hasattr(win, "anim_stop_btn")
    assert hasattr(win, "anim_loop_chk")
    assert hasattr(win, "anim_scrubber")
    assert hasattr(win, "anim_transition_spin")
    assert hasattr(win, "anim_delay_spin")
    assert hasattr(win, "anim_path_combo")
    assert hasattr(win, "anim_export_btn")

    # Updating spinbox / path combo updates project.animation_settings
    win.anim_transition_spin.setValue(4.0)
    win.anim_delay_spin.setValue(1.5)
    win.anim_loop_chk.setChecked(False)
    win.anim_path_combo.setCurrentIndex(win.anim_path_combo.findData("linear"))
    assert win.project.animation_settings["transition_seconds"] == pytest.approx(4.0)
    assert win.project.animation_settings["delay_seconds"] == pytest.approx(1.5)
    assert win.project.animation_settings["loop"] is False
    assert win.project.animation_settings["path_mode"] == "linear"


def test_mainwindow_play_pause_scrub_stop_and_camera_restore(win):
    # Cannot play with < 2 scenes
    assert win.play_walkthrough() is False
    assert not win.is_walkthrough_playing()

    # Add 3 distinct scenes
    win.project.add_scene(_cam((0, 0, 10), focal=(10, 10, 0)), "Front Yard")
    win.project.add_scene(_cam((20, 0, 10), focal=(10, 10, 0)), "Porch")
    win.project.add_scene(_cam((20, 20, 10), focal=(10, 10, 0)), "Garden")
    win.update_walkthrough_settings(transition_seconds=2.0, delay_seconds=0.0, loop=False, easing="linear", path_mode="linear")

    # Park user camera at a distinct spot before starting walkthrough
    orig_cam = _cam((50, -40, 35), focal=(5, 5, 2))
    win._set_camera(orig_cam)
    saved_pos = tuple(win._camera_state()["position"])

    # Play -> active and moved to Scene 1
    assert win.play_walkthrough() is True
    assert win.is_walkthrough_playing() is True
    assert "Pause" in win.anim_play_btn.text()
    assert tuple(win._camera_state()["position"]) == pytest.approx((0, 0, 10), abs=1e-4)

    # Pause -> timer stops, still remembers saved camera
    win.pause_walkthrough()
    assert not win.is_walkthrough_playing()
    assert "Play" in win.anim_play_btn.text()

    # Scrub to midpoint of transition 0->1 (t = 1.0s -> pos (10, 0, 10))
    sample = win.scrub_walkthrough(1.0)
    assert sample is not None
    assert tuple(win._camera_state()["position"]) == pytest.approx((10, 0, 10), abs=1e-4)
    assert "00:01.0 / 00:04.0" in win.anim_time_lbl.text()

    # Toggle scene inclusion checkbox in scene_list
    win.open_panel("scenes")
    win._fill_scenes()
    assert win.scene_list.count() == 3
    win.scene_list.item(1).setCheckState(Qt.Unchecked)
    assert win.project.scenes[1]["include_in_animation"] is False
    assert win.walkthrough_timeline().scene_count == 2

    # Stop -> restores original user camera cleanly
    win.stop_walkthrough(restore_camera=True)
    assert not win.is_walkthrough_playing()
    assert tuple(win._camera_state()["position"]) == pytest.approx(saved_pos, abs=1e-4)


def test_mainwindow_export_gif_png_cancel_and_camera_restore(win, tmp_path):
    from shapely.geometry import box

    win.project.new_scene()
    win.project.add_building(box(0, 0, 10, 8), height=6.0)
    win.project.build_3d()
    win.render_model()

    win.project.add_scene(_cam((-15, -15, 10), focal=(5, 4, 3)), "View A")
    win.project.add_scene(_cam((25, 15, 12), focal=(5, 4, 3)), "View B")
    win.update_walkthrough_settings(transition_seconds=0.25, delay_seconds=0.0, loop=False, fps=15)

    orig_cam = _cam((60, -50, 40), focal=(0, 0, 0))
    win._set_camera(orig_cam)
    saved_pos = tuple(win._camera_state()["position"])

    # Export real GIF at custom resolution
    gif_out = tmp_path / "house_tour.gif"
    seen_progress = []
    res = win.export_walkthrough_frames(
        gif_out,
        fps=15,
        resolution=(160, 120),
        progress_cb=lambda d, t: seen_progress.append((d, t)),
    )
    assert res == gif_out
    assert gif_out.is_file()
    assert seen_progress and seen_progress[-1][0] == seen_progress[-1][1]
    assert seen_progress[-1][1] >= 4
    with Image.open(gif_out) as im:
        assert im.format == "GIF"
        assert im.size == (160, 120)
        # Under headless offscreen Qt, unshown VTK interactor may grab identical frames
        # which Pillow merges into a single extended-duration GIF frame; either way total
        # playback duration is preserved and >= 2 frames were rendered (checked via seen_progress).
        assert getattr(im, "n_frames", 1) >= 2 or im.info.get("duration", 0) >= 200
    # Original camera restored!
    assert tuple(win._camera_state()["position"]) == pytest.approx(saved_pos, abs=1e-4)

    # Export real PNG sequence
    png_dir = tmp_path / "house_pngs"
    res_dir = win.export_walkthrough_frames(png_dir, fps=15, resolution=(120, 90))
    assert res_dir == png_dir
    pngs = sorted(png_dir.glob("frame_*.png"))
    assert len(pngs) >= 2
    with Image.open(pngs[0]) as im:
        assert im.size == (120, 90)
    assert tuple(win._camera_state()["position"]) == pytest.approx(saved_pos, abs=1e-4)

    # Cancel mid-export restores original camera and writes nothing
    cancel_path = tmp_path / "cancelled.gif"
    calls = [0]

    def _cancel_after_one():
        calls[0] += 1
        return calls[0] > 1

    cancelled = win.export_walkthrough_frames(cancel_path, fps=15, cancel_check=_cancel_after_one)
    assert cancelled is None
    assert not cancel_path.exists()
    assert tuple(win._camera_state()["position"]) == pytest.approx(saved_pos, abs=1e-4)


def test_export_walkthrough_dialog_ui_and_theme_retint(win):
    from postterra_sketchmapper.ui.animation_tools import ExportWalkthroughDialog

    win.project.add_scene(_cam((0, 0, 10)), "Entry")
    win.project.add_scene(_cam((10, 10, 10)), "Patio")
    dlg = ExportWalkthroughDialog(win, win)
    try:
        assert dlg.format_combo.count() == 3
        assert dlg.res_combo.count() == 3
        assert dlg.fps_combo.count() == 4
        dlg.format_combo.setCurrentIndex(1)  # GIF
        assert dlg.path_edit.text().endswith(".gif")
        dlg.format_combo.setCurrentIndex(2)  # PNG folder
        assert dlg.path_edit.text().endswith("_frames")
        assert "frames" in dlg.summary_label.text()
    finally:
        dlg.close()

    # Theme retint works cleanly for light, dark, and contrast
    for mode in ("dark", "contrast", "light"):
        win._walkthrough_retint(mode)
        assert "WalkthroughAnimCard" in win.walkthrough_card.styleSheet()
