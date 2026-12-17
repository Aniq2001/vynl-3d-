"""Comprehensive tests for PBR realistic materials, self-illumination, and architectural 3D lighting."""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import _vtk as vtk
from postterra_sketchmapper.lighting import (
    DEFAULT_LIGHTING_PRESET,
    LIGHTING_PRESET_NAMES,
    LIGHTING_PRESETS,
    SceneLight,
    build_vtk_lights_for_fixture,
    configure_vtk_light,
    kelvin_to_hex,
    kelvin_to_rgb,
    kelvin_to_rgb255,
    normalize_lighting_preset,
)
from postterra_sketchmapper.pbr_materials import (
    PBR_PRESET_NAMES,
    PBR_PRESETS,
    PBRProperties,
    apply_pbr_to_vtk_property,
    get_pbr_preset,
    pbr_key_building,
    pbr_key_model,
    pbr_key_surface,
    reset_vtk_property_default,
)
from postterra_sketchmapper.project import KNOWN_KEYS, Project


# ------------------------------------------------------------------ Pure-Python Kelvin & Lighting unit tests
def test_pure_python_modules_have_no_qt_dependency():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "postterra_sketchmapper"
    for fname in ("pbr_materials.py", "lighting.py"):
        tree = ast.parse((root / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "PySide6" not in alias.name and "PyQt" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "PySide6" not in mod and "PyQt" not in mod


def test_kelvin_to_rgb_warm_neutral_cool_accuracy():
    # Warm incandescent / architectural 2700K: strong red, medium green, low blue
    r27, g27, b27 = kelvin_to_rgb(2700)
    assert r27 == pytest.approx(1.0, abs=0.01)
    assert 0.58 <= g27 <= 0.72
    assert 0.25 <= b27 <= 0.45
    assert r27 > g27 > b27

    # Neutral daylight 5000K: balanced warm-white
    r50, g50, b50 = kelvin_to_rgb(5000)
    assert r50 == pytest.approx(1.0, abs=0.01)
    assert 0.85 <= g50 <= 0.96
    assert 0.75 <= b50 <= 0.88

    # Daylight / cool 6500K & 8500K: high blue; above 6600K blue exceeds red
    r65, g65, b65 = kelvin_to_rgb(6500)
    assert r65 >= 0.98 and g65 >= 0.95 and b65 >= 0.95
    r85, g85, b85 = kelvin_to_rgb(8500)
    assert b85 == pytest.approx(1.0, abs=0.01)
    assert b85 > r85

    # Clamping & invalid values never raise
    assert kelvin_to_rgb255(100) == kelvin_to_rgb255(1000)
    assert kelvin_to_rgb255(99999) == kelvin_to_rgb255(40000)
    assert kelvin_to_hex(float("nan")).startswith("#") and len(kelvin_to_hex(3000)) == 7


def test_pbr_properties_clamping_and_presets():
    expected_presets = {
        "Default Matte",
        "Plaster / Stucco",
        "Polished Tile",
        "Glossy Wood",
        "Brushed Metal",
        "Chrome / Mirror",
        "Clear Glass",
        "Frosted Glass",
        "Warm LED Glow (3000K)",
        "Cool LED Glow (6000K)",
    }
    assert set(PBR_PRESETS.keys()) == expected_presets
    assert set(PBR_PRESET_NAMES) == expected_presets

    # Clamping out-of-range values
    p = PBRProperties(
        roughness=-5.0,
        metallic=3.2,
        specular=2.0,
        bump_strength=-1.0,
        emissive_strength=9.0,
        emissive_color="#fff2d6",
        opacity=0.0,
    )
    assert p.roughness == 0.0
    assert p.metallic == 1.0
    assert p.specular == 1.0
    assert p.bump_strength == 0.0
    assert p.emissive_strength == 2.0
    assert p.emissive_color == (255, 242, 214)
    assert p.emissive_hex == "#fff2d6"
    assert p.opacity == pytest.approx(0.05)

    # NaN falls back cleanly to defaults
    nan_p = PBRProperties(roughness=float("nan"), opacity=float("inf"))
    assert nan_p.roughness == pytest.approx(0.55)
    assert nan_p.opacity == pytest.approx(1.0)

    # Dict round-trip
    rt = PBRProperties.from_dict(p.to_dict())
    assert rt.key_tuple() == p.key_tuple()

    # Preset sanity checks
    assert get_pbr_preset("Chrome / Mirror").metallic > 0.9
    assert get_pbr_preset("Clear Glass").opacity < 0.4
    assert get_pbr_preset("Warm LED Glow (3000K)").emissive_strength >= 1.0
    assert get_pbr_preset("Cool LED Glow (6000K)").emissive_color[2] > get_pbr_preset("Warm LED Glow (3000K)").emissive_color[2]


def test_apply_pbr_to_real_vtk_property():
    prop = vtk.vtkProperty()

    # Brushed Metal (PBR mode on VTK 9.x)
    res_metal = apply_pbr_to_vtk_property(prop, PBR_PRESETS["Brushed Metal"])
    assert res_metal["mode"] == "pbr"
    assert prop.GetMetallic() == pytest.approx(0.88, abs=1e-3)
    assert prop.GetRoughness() >= 0.35
    assert prop.GetLighting() is True

    # Clear Glass (transparency)
    apply_pbr_to_vtk_property(prop, PBR_PRESETS["Clear Glass"])
    assert prop.GetOpacity() == pytest.approx(0.28, abs=1e-3)

    # Warm LED Glow (self-illumination)
    res_led = apply_pbr_to_vtk_property(prop, PBR_PRESETS["Warm LED Glow (3000K)"])
    assert res_led["mode"] == "emissive_unlit"
    assert prop.GetLighting() is False
    assert prop.GetAmbient() >= 0.95

    # Reset restores standard lit opaque state
    reset_vtk_property_default(prop)
    assert prop.GetLighting() is True
    assert prop.GetOpacity() == pytest.approx(1.0)


def test_apply_pbr_to_mock_phong_fallback():
    class _MockPhongProp:
        def __init__(self):
            self.calls = {}

        def SetInterpolationToPhong(self):
            self.calls["interp"] = "phong"

        def SetOpacity(self, v):
            self.calls["opacity"] = v

        def SetAmbient(self, v):
            self.calls["ambient"] = v

        def SetAmbientColor(self, r, g, b):
            self.calls["ambient_color"] = (r, g, b)

        def SetDiffuse(self, v):
            self.calls["diffuse"] = v

        def SetSpecular(self, v):
            self.calls["specular"] = v

        def SetSpecularPower(self, v):
            self.calls["specular_power"] = v

        def SetLighting(self, on):
            self.calls["lighting"] = on

        def SetColor(self, r, g, b):
            self.calls["color"] = (r, g, b)

    mock = _MockPhongProp()
    res = apply_pbr_to_vtk_property(mock, PBR_PRESETS["Polished Tile"])
    assert res["mode"] == "phong"
    assert mock.calls["interp"] == "phong"
    assert mock.calls["specular"] >= 0.70
    assert mock.calls["specular_power"] > 80.0
    assert mock.calls["lighting"] is True

    # Mild self-illumination stays lit with ambient glow boost
    res_soft = apply_pbr_to_vtk_property(mock, PBRProperties(emissive_strength=0.45, emissive_color=(255, 220, 160)))
    assert res_soft["mode"] == "emissive_lit"
    assert mock.calls["lighting"] is True
    assert mock.calls["ambient"] > 0.65


def test_scene_light_and_vtk_light_configuration():
    lt = SceneLight(
        id="spot_1",
        name="Living Spot",
        kind="spot",
        position=[2.0, 3.0, 2.8],
        target=[2.0, 3.0, 0.0],
        kelvin=2700,
        intensity=2.4,
        cone_angle=35.0,
        range_m=12.0,
        enabled=True,
    )
    vl = vtk.vtkLight()
    configure_vtk_light(vl, lt, intensity_scale=1.25)
    assert vl.GetPositional() == 1
    assert tuple(vl.GetPosition()) == pytest.approx((2.0, 3.0, 2.8))
    assert tuple(vl.GetFocalPoint()) == pytest.approx((2.0, 3.0, 0.0))
    assert vl.GetConeAngle() == pytest.approx(35.0)
    assert vl.GetIntensity() == pytest.approx(3.0)
    assert vl.GetSwitch() == 1
    c = vl.GetDiffuseColor()
    assert c[0] > c[1] > c[2]  # warm 2700K
    assert vl.GetAttenuationValues()[0] == pytest.approx(1.0)
    assert vl.GetAttenuationValues()[1] > 0.0

    # LED strip produces 3 linear sub-lights along its span
    strip = SceneLight(id="strip_1", name="Cove LED", kind="strip", position=[0, 0, 2.8], target=[4, 0, 2.8], kelvin=3000)
    built = build_vtk_lights_for_fixture(strip, vtk.vtkLight, intensity_scale=1.0)
    assert len(built) == 3
    xs = [l.GetPosition()[0] for l in built]
    assert xs[0] < xs[1] < xs[2]

    # Disabled light produces zero active VTK lights
    strip.enabled = False
    assert build_vtk_lights_for_fixture(strip, vtk.vtkLight) == []


def test_lighting_presets_progression():
    assert list(LIGHTING_PRESET_NAMES) == ["Daylight", "Golden Hour", "Evening Dusk", "Night Interior"]
    brights = [LIGHTING_PRESETS[n].ambient_brightness for n in LIGHTING_PRESET_NAMES]
    assert brights[0] > brights[1] > brights[2] > brights[3]
    scales = [LIGHTING_PRESETS[n].fixture_scale for n in LIGHTING_PRESET_NAMES]
    assert scales[0] < scales[1] < scales[2] < scales[3]
    assert normalize_lighting_preset("night interior") == "Night Interior"
    assert normalize_lighting_preset("unknown") == DEFAULT_LIGHTING_PRESET


# ------------------------------------------------------------------ Project persistence & undo/redo tests
def test_project_pbr_overrides_crud_undo_redo_and_ptsm_roundtrip(tmp_path):
    prj = Project()
    b1 = prj.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    b2 = prj.add_building(box(8, 0, 14, 4), 3.0, base_z=0.0)

    k_surf = pbr_key_surface("walls")
    k_b1 = pbr_key_building(b1.id, kind="walls")
    k_face = pbr_key_building(b1.id, face_key="wall:0")

    prj.set_pbr_override(k_surf, PBR_PRESETS["Plaster / Stucco"])
    prj.set_pbr_override(k_b1, PBR_PRESETS["Clear Glass"])
    prj.set_pbr_override(k_face, PBR_PRESETS["Warm LED Glow (3000K)"])

    # Specificity: face > building:kind > surface
    assert prj.resolve_pbr(building_id=b1.id, kind="walls", face_key="wall:0").emissive_strength >= 1.4
    assert prj.resolve_pbr(building_id=b1.id, kind="walls", face_key="wall:1").opacity == pytest.approx(0.28)
    assert prj.resolve_pbr(building_id=b2.id, kind="walls").roughness == pytest.approx(0.88)

    # _mesh_objects splits buildings cleanly so b1 and b2 carry distinct PBRProperties
    objs = [o for o in prj.model_objects() if o.name == "walls"]
    assert len(objs) >= 2
    pbr_opacities = sorted(round(o.pbr.opacity, 2) for o in objs if o.pbr is not None)
    assert 0.28 in pbr_opacities and 1.0 in pbr_opacities

    # Undo & redo
    assert prj.undo()
    assert k_face not in prj.pbr_overrides
    assert prj.redo()
    assert k_face in prj.pbr_overrides

    # .ptsm save & open round-trip + KNOWN_KEYS hygiene
    path = tmp_path / "pbr_scene.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
    assert set(doc.keys()) <= KNOWN_KEYS
    reopened = Project.open(path)
    assert reopened.extra_doc == {}
    assert reopened.get_pbr(k_b1).opacity == pytest.approx(0.28)
    assert reopened.get_pbr(k_face).emissive_strength == pytest.approx(1.5)

    # Clear override & undo
    assert reopened.clear_pbr_override(k_b1) is True
    assert k_b1 not in reopened.pbr_overrides
    assert reopened.undo()
    assert k_b1 in reopened.pbr_overrides


def test_project_scene_lights_crud_undo_redo_and_ptsm_roundtrip(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 8, 6), 3.2, base_z=0.0)

    l1 = prj.add_scene_light("point", [4, 3, 2.8], [4, 3, 0], kelvin=2700, intensity=1.8)
    l2 = prj.add_scene_light("spot", [2, 2, 2.8], [2, 2, 0], kelvin=4000, intensity=2.5, cone_angle=32.0)
    l3 = prj.add_scene_light("strip", [1, 5, 2.9], [7, 5, 2.9], kelvin=3000, intensity=1.4)
    assert len(prj.scene_lights) == 3

    # Update, toggle, lighting preset
    prj.update_scene_light(l2.id, kelvin=6000, intensity=3.2, cone_angle=50.0)
    assert prj.scene_light(l2.id).kelvin == pytest.approx(6000.0)
    assert prj.scene_light(l2.id).intensity == pytest.approx(3.2)
    assert prj.scene_light(l2.id).cone_angle == pytest.approx(50.0)

    prj.toggle_scene_light(l1.id, False)
    assert prj.scene_light(l1.id).enabled is False

    prj.set_lighting_preset("Night Interior")
    assert prj.lighting_preset == "Night Interior"

    # Undo preset & toggle, then redo
    assert prj.undo()
    assert prj.lighting_preset == "Daylight"
    assert prj.undo()
    assert prj.scene_light(l1.id).enabled is True
    assert prj.redo()
    assert prj.redo()
    assert prj.lighting_preset == "Night Interior"
    assert prj.scene_light(l1.id).enabled is False

    # .ptsm save & open round-trip
    path = tmp_path / "lights_scene.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
    assert set(doc.keys()) <= KNOWN_KEYS
    reopened = Project.open(path)
    assert reopened.extra_doc == {}
    assert reopened.lighting_preset == "Night Interior"
    assert len(reopened.scene_lights) == 3
    assert reopened.scene_light(l1.id).enabled is False
    assert reopened.scene_light(l2.id).kelvin == pytest.approx(6000.0)
    assert reopened.scene_light(l3.id).kind == "strip"

    # Delete light & undo
    assert reopened.remove_scene_light(l3.id) is True
    assert len(reopened.scene_lights) == 2
    assert reopened.undo()
    assert len(reopened.scene_lights) == 3

    # New scene clears lights, preset, and PBR overrides
    reopened.set_pbr_override(pbr_key_model(99), PBR_PRESETS["Chrome / Mirror"])
    reopened.new_scene()
    assert reopened.scene_lights == []
    assert reopened.lighting_preset == "Daylight"
    assert reopened.pbr_overrides == {}


# ------------------------------------------------------------------ Offscreen MainWindow UI & VTK integration tests
def _settle():
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_mainwindow_pbr_controls_apply_to_vtk_actors_and_undo(win):
    b = win.project.add_building(box(0, 0, 8, 6), 3.5, base_z=0.0)
    win._refresh_building_list()
    win.render_model()
    win.open_panel("materials")
    _settle()

    # Preset dropdown contains all 10 presets
    items = [win.pbr_preset_combo.itemText(i) for i in range(win.pbr_preset_combo.count())]
    assert items == list(PBR_PRESET_NAMES)

    # Select building and apply Clear Glass
    win._select_building(b.id)
    win._sync_pbr_panel()
    assert f"#{b.id}" in win.pbr_target_label.text()

    win.apply_pbr_preset("Clear Glass")
    _settle()
    wall_actors = [a for a, o in zip(win.model_actors, win.model_objs) if o.name == "walls"]
    assert wall_actors
    assert wall_actors[0].GetProperty().GetOpacity() == pytest.approx(0.28, abs=0.02)

    # Switch to Warm LED Glow (3000K): self-illuminated unlit glow
    win.apply_pbr_preset("Warm LED Glow (3000K)")
    _settle()
    wall_actors = [a for a, o in zip(win.model_actors, win.model_objs) if o.name == "walls"]
    assert wall_actors[0].GetProperty().GetLighting() is False
    assert wall_actors[0].GetProperty().GetAmbient() >= 0.95

    # Undo reverts back to Clear Glass
    win.undo()
    _settle()
    wall_actors = [a for a, o in zip(win.model_actors, win.model_objs) if o.name == "walls"]
    assert wall_actors[0].GetProperty().GetLighting() is True
    assert wall_actors[0].GetProperty().GetOpacity() == pytest.approx(0.28, abs=0.02)


def test_mainwindow_lighting_tray_fixtures_presets_gizmos_and_roundtrip(win, tmp_path):
    win.project.add_building(box(0, 0, 10, 8), 3.6, base_z=0.0)
    win.render_model()
    win.open_panel("display")
    _settle()

    # All 4 preset buttons exist
    assert set(win.lighting_preset_buttons.keys()) == set(LIGHTING_PRESET_NAMES)
    assert win.lighting_preset_buttons["Daylight"].isChecked()

    # Add Point, Spot, and LED Strip via UI buttons
    win.add_point_light_btn.click()
    win.add_spot_light_btn.click()
    win.add_strip_light_btn.click()
    _settle()

    assert len(win.project.scene_lights) == 3
    assert win.scene_lights_list.count() == 3
    # Point (1) + Spot (1) + LED Strip (3) = 5 active VTK scene lights
    assert len(win._vtk_scene_lights) == 5
    # Gizmos drawn (point bulb + spot bulb & cone + strip tube = 4 actors)
    assert len(win._light_gizmo_actors) == 4

    # Toggle gizmos off & on
    win.show_light_gizmos_cb.setChecked(False)
    _settle()
    assert win.show_light_gizmos is False
    assert len(win._light_gizmo_actors) == 0

    win.show_light_gizmos_cb.setChecked(True)
    _settle()
    assert len(win._light_gizmo_actors) == 4

    # Switch atmosphere preset to Night Interior: sky darkens & fixture intensities scale up
    day_intensities = [vl.GetIntensity() for vl in win._vtk_scene_lights]
    win.lighting_preset_buttons["Night Interior"].click()
    _settle()
    assert win.project.lighting_preset == "Night Interior"
    assert win.lighting_preset_buttons["Night Interior"].isChecked()
    assert not win.lighting_preset_buttons["Daylight"].isChecked()
    night_bg = win.plotter.renderer.GetBackground()
    assert sum(night_bg) < 0.5  # dark night sky
    night_intensities = [vl.GetIntensity() for vl in win._vtk_scene_lights]
    assert all(n > d for n, d in zip(night_intensities, day_intensities))

    # Toggle selected light (LED Strip) Off via UI checkbox
    win.light_enabled_cb.setChecked(False)
    _settle()
    assert len(win._vtk_scene_lights) == 2  # only point + spot active

    # Adjust Kelvin & Intensity on Point light via UI sliders
    win.scene_lights_list.setCurrentRow(0)
    _settle()
    win.light_kelvin_slider.setValue(6500)
    win.light_intensity_slider.setValue(300)
    win._ui_light_commit_sliders()
    _settle()
    assert win.project.scene_lights[0].kelvin == pytest.approx(6500.0)
    assert win.project.scene_lights[0].intensity == pytest.approx(3.0)

    # Delete light via button, then undo restores it
    win.delete_light_btn.click()
    _settle()
    assert len(win.project.scene_lights) == 2
    win.undo()
    _settle()
    assert len(win.project.scene_lights) == 3

    # Save & reopen in MainWindow preserves lighting preset, lights, and VTK lights
    out = tmp_path / "full_lighting.ptsm"
    win.project.save(out)
    win.open_project(str(out))
    _settle()
    assert win.project.lighting_preset == "Night Interior"
    assert len(win.project.scene_lights) == 3
    assert len(win._vtk_scene_lights) == 2
