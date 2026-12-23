"""Regression tests for User Feedback #2: pure neutral white default model color & lighting.

Verifies that:
- Default LightKit lighting in the main viewport, after toggling sun/shadows off,
  after resetting lighting presets to Daylight, and in offscreen preview plotters
  uses pure neutral white ``(1.0, 1.0, 1.0)`` lights with zero warm/creamy cast.
- Default plain-model colors (buildings, newly drawn flat faces, Monochrome face
  style, build-stages fallback, and block color settings) are pure white
  ``(255, 255, 255)`` while preserving intentional warm presets (Golden Hour)
  and user-chosen colors.
- Offscreen VTK renders of both a white building and a drawn flat face produce
  crisp pure white lit pixels (``R, G, B >= 235``, ``|R-G| <= 2``, ``|R-B| <= 2``)
  and neutral shaded vertical side walls (``|R-B| <= 2``).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import box

from postterra_sketchmapper import build_stages as bs
from postterra_sketchmapper import face_make as fm
from postterra_sketchmapper.lighting import LIGHTING_PRESETS
from postterra_sketchmapper.outlines import Building, ROOF, WALL
from postterra_sketchmapper.project import DEFAULT_COLORS, Project
from postterra_sketchmapper.sky_lighting import (
    NEUTRAL_LIGHTKIT_SCALE,
    apply_neutral_lightkit,
    sky_and_sun_for_time,
)
from postterra_sketchmapper.ui import store
from postterra_sketchmapper.ui.sketchtools import SketchTools


def _iter_lights(plotter) -> list:
    ren = plotter.renderer
    lights = ren.GetLights()
    out = []
    lights.InitTraversal()
    while True:
        lt = lights.GetNextItem()
        if lt is None:
            break
        out.append(lt)
    return out


def _assert_all_lights_pure_white(plotter) -> None:
    lights = _iter_lights(plotter)
    assert len(lights) >= 4, f"Expected LightKit lights, got {len(lights)}"
    for idx, lt in enumerate(lights):
        for kind, rgb in (
            ("diffuse", lt.GetDiffuseColor()),
            ("specular", lt.GetSpecularColor()),
            ("ambient", lt.GetAmbientColor()),
        ):
            assert rgb == pytest.approx((1.0, 1.0, 1.0), abs=1e-6), (
                f"Light {idx} {kind} color {rgb} is not pure neutral white (1, 1, 1)"
            )


def _dominant_surface_rgbs(img: np.ndarray, bg_rgb: tuple[int, int, int], top_k: int = 3) -> list[tuple[int, int, int]]:
    bg = np.asarray(bg_rgb, dtype=int)
    mask = np.any(np.abs(img.astype(int) - bg) > 10, axis=-1)
    assert mask.any(), "No model pixels found in offscreen render"
    uniq, cnt = np.unique(img[mask], axis=0, return_counts=True)
    order = np.argsort(-cnt)[:top_k]
    return [tuple(int(c) for c in uniq[i]) for i in order]


# ------------------------------------------------------------------ Default color constants
def test_default_plain_model_colors_are_pure_white():
    assert fm.COLOUR == (255, 255, 255)
    assert DEFAULT_COLORS[WALL] == (255, 255, 255)
    assert DEFAULT_COLORS[ROOF] == (255, 255, 255)

    # Newly drawn flat face inherits pure white color
    prj = Project()
    sq = np.array([[0.0, 0.0, 2.0], [6.0, 0.0, 2.0], [6.0, 4.0, 2.0], [0.0, 4.0, 2.0]])
    got = fm.auto_face(prj, sq, closed=True)
    assert got is not None and got["what"] == "face"
    face_model = prj.model(got["faces"][0])
    assert tuple(face_model.parts[0].color) == (255, 255, 255)

    # Monochrome face style returns pure neutral white (1.0, 1.0, 1.0)
    fake_win = SimpleNamespace(face_style="mono")
    fake_obj = SimpleNamespace(image=None, uv=None, color=(180, 120, 90))
    assert SketchTools._style_colour(fake_win, fake_obj) == (1.0, 1.0, 1.0)


def test_build_stages_fallback_colors_are_pure_white():
    b = Building(polygon=box(0, 0, 6, 4), base_z=0.0, roof_z=3.0, id=1, name="White Box")
    bare_prj = SimpleNamespace(buildings=[b], models=[], stickers=[])
    meshes = bs._collect_stage_meshes(bare_prj, max_stage=None)
    colors = {rgb for _v, _f, rgb in meshes}
    assert (255, 255, 255) in colors
    assert (222, 214, 200) not in colors


def test_store_block_colours_default_pure_white_and_preserve_user_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    assert store.block_colours() == {"walls": (255, 255, 255), "roof": (255, 255, 255)}

    # Intentional user-chosen colors are preserved untouched
    store.set_block_colours(walls=(180, 200, 220), roof=(120, 40, 30))
    assert store.block_colours() == {"walls": (180, 200, 220), "roof": (120, 40, 30)}


def test_daylight_is_neutral_while_golden_hour_stays_warm():
    day = LIGHTING_PRESETS["Daylight"]
    golden = LIGHTING_PRESETS["Golden Hour"]
    assert day.key_color == (1.0, 1.0, 1.0)
    assert golden.key_color[0] > golden.key_color[1] > golden.key_color[2]

    midday_sky = sky_and_sun_for_time(13.0)
    sunset_sky = sky_and_sun_for_time(18.0)
    assert midday_sky.sun_color == (1.0, 1.0, 1.0)
    assert sunset_sky.sun_color[0] > sunset_sky.sun_color[1] > sunset_sky.sun_color[2]


# ------------------------------------------------------------------ Offscreen pixel verification
def test_apply_neutral_lightkit_none_and_idempotency():
    assert apply_neutral_lightkit(None) == []

    p = pv.Plotter(off_screen=True, window_size=(160, 160))
    try:
        lights_first = apply_neutral_lightkit(p)
        ints_first = [round(lt.GetIntensity(), 6) for lt in lights_first]
        lights_second = apply_neutral_lightkit(p)
        ints_second = [round(lt.GetIntensity(), 6) for lt in lights_second]
        assert ints_first == ints_second
        assert max(ints_first) == pytest.approx(0.75 * NEUTRAL_LIGHTKIT_SCALE, abs=1e-4)
        _assert_all_lights_pure_white(p)
    finally:
        p.close()


def test_offscreen_white_building_and_flat_face_render_crisp_pure_white():
    bg_rgb = (0, 128, 255)
    p = pv.Plotter(off_screen=True, window_size=(300, 300))
    try:
        p.set_background(tuple(c / 255.0 for c in bg_rgb))

        # 1. Plain white building with neutral LightKit
        apply_neutral_lightkit(p)
        _assert_all_lights_pure_white(p)

        p.add_mesh(
            pv.Box((-5, 5, -5, 5, 0, 6)),
            color=(1.0, 1.0, 1.0),
            ambient=0.25,
            diffuse=0.85,
            smooth_shading=False,
        )
        p.camera_position = [(18, -22, 16), (0, 0, 3), (0, 0, 1)]
        p.reset_camera_clipping_range()
        p.render()
        img_box = np.asarray(p.screenshot(return_img=True))[..., :3]
        faces_rgb = _dominant_surface_rgbs(img_box, bg_rgb, top_k=3)
        assert len(faces_rgb) == 3

        # Brightest face is the lit roof: crisp pure white, zero cream/yellow tint
        lit_roof = max(faces_rgb, key=sum)
        shaded_walls = [c for c in faces_rgb if c != lit_roof]
        assert min(lit_roof) >= 235, f"Lit roof RGB {lit_roof} is too dim"
        assert abs(lit_roof[0] - lit_roof[1]) <= 2 and abs(lit_roof[0] - lit_roof[2]) <= 2, (
            f"Lit roof RGB {lit_roof} has color cast"
        )

        # Shaded vertical walls remain strictly neutral grey with clear 3D depth contrast
        for wall_rgb in shaded_walls:
            assert abs(wall_rgb[0] - wall_rgb[1]) <= 2 and abs(wall_rgb[0] - wall_rgb[2]) <= 2, (
                f"Shaded wall RGB {wall_rgb} has color cast"
            )
            assert 120 <= wall_rgb[0] <= lit_roof[0] - 35, (
                f"Shaded wall RGB {wall_rgb} lacks clean 3D depth separation from roof {lit_roof}"
            )

        # 2. Drawn flat face using face_make.face_parts (default COLOUR)
        p.clear_actors()
        plane = fm.Plane.of((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        part = fm.face_parts(plane, box(-5, -5, 5, 5))[0]
        mesh = pv.PolyData.from_regular_faces(np.asarray(part.vertices, float), np.asarray(part.faces, np.int64))
        p.add_mesh(
            mesh,
            color=tuple(c / 255.0 for c in part.color),
            ambient=0.25,
            diffuse=0.85,
            smooth_shading=False,
        )
        p.camera_position = [(18, -22, 16), (0, 0, 0), (0, 0, 1)]
        p.reset_camera_clipping_range()
        p.render()
        img_face = np.asarray(p.screenshot(return_img=True))[..., :3]
        face_rgb = _dominant_surface_rgbs(img_face, bg_rgb, top_k=1)[0]
        assert min(face_rgb) >= 235, f"Drawn flat face RGB {face_rgb} is too dim"
        assert abs(face_rgb[0] - face_rgb[1]) <= 2 and abs(face_rgb[0] - face_rgb[2]) <= 2, (
            f"Drawn flat face RGB {face_rgb} has color cast"
        )
    finally:
        p.close()


# ------------------------------------------------------------------ MainWindow & PreviewRenderer integration
def test_main_window_viewport_lights_stay_pure_white(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    win = gui.MainWindow()
    win._may_close = lambda *a: True
    win.synchronous = True
    try:
        # Initial viewport lights after QtInteractor creation must be pure neutral white
        _assert_all_lights_pure_white(win.plotter)

        # Toggling sun ON then back OFF restores pure neutral white LightKit
        win.sun_on.setChecked(True)
        win.sun_on.setChecked(False)
        _assert_all_lights_pure_white(win.plotter)

        # Switching to warm Golden Hour then back to default Daylight restores pure neutral white LightKit
        win.project.set_lighting_preset("Golden Hour")
        win.sync_scene_lighting(render=False)
        golden_colors = [lt.GetDiffuseColor() for lt in _iter_lights(win.plotter)]
        assert any(c[0] > c[2] + 0.1 for c in golden_colors), "Golden Hour preset should remain warm"

        win.project.set_lighting_preset("Daylight")
        win.sync_scene_lighting(render=False)
        _assert_all_lights_pure_white(win.plotter)
    finally:
        win.close()


def test_design_preview_plotter_uses_neutral_white_lights(qapp):
    from postterra_sketchmapper.ui.design_preview import PreviewRenderer

    pr = PreviewRenderer()
    try:
        pl = pr._plotter(160, 160)
        if pl is not None:
            _assert_all_lights_pure_white(pl)
    finally:
        pr.close()
