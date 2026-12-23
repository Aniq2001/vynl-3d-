"""MainWindow mixin for PBR material finishes and architectural 3D light fixtures.

Provides:
- Real-time VTK ``vtkLight`` synchronization for placed ``SceneLight`` fixtures
  (Point, Spot, Area Panel, LED Strip) and Day/Golden Hour/Dusk/Night presets.
- Toggleable lightweight 3D lamp/cone/strip viewport gizmos.
- Compact **PBR & Finish** controls for the Materials tray panel.
- Compact **Lighting & Fixtures** controls for the Display tray panel.
"""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import _vtk as vtk
from ..lighting import (
    DEFAULT_LIGHTING_PRESET,
    LIGHT_KIND_LABELS,
    LIGHTING_PRESET_NAMES,
    LIGHTING_PRESETS,
    build_vtk_lights_for_fixture,
    kelvin_to_hex,
    normalize_lighting_preset,
)
from ..pbr_materials import (
    DEFAULT_EMISSIVE_RGB,
    PBR_PRESET_NAMES,
    PBR_PRESETS,
    PBRProperties,
    get_pbr_preset,
    pbr_key_building,
    pbr_key_model,
    pbr_key_surface,
    rgb255_to_hex,
)
from ..sky_lighting import apply_neutral_lightkit
from . import motion


def _swatch_qss(hex_color: str) -> str:
    return (
        f"background-color: {hex_color}; "
        "border: 1px solid rgba(128, 128, 128, 150); "
        "border-radius: 4px;"
    )


class LightingTools:
    """Mixed into MainWindow for PBR finishes and architectural 3D lighting."""

    def _init_lighting_tools(self) -> None:
        self.show_light_gizmos: bool = True
        self._vtk_scene_lights: list = []
        self._lighting_preset_lights: list = []
        self._light_gizmo_actors: list = []
        self._lighting_preset_active: str = DEFAULT_LIGHTING_PRESET
        self._pbr_emissive_rgb: tuple[int, int, int] = DEFAULT_EMISSIVE_RGB
        self._selected_light_id: str | None = None
        self._pbr_ui_syncing: bool = False
        self._lighting_ui_syncing: bool = False

    # ------------------------------------------------------------------ PBR & Finish UI (Materials tray)
    def _build_pbr_materials_section(self, lay: QtWidgets.QVBoxLayout) -> None:
        sec = motion.CollapsibleSection("PBR & Finish", open_=True)
        sec.setObjectName("PbrFinishSection")
        body = sec.body_layout

        self.pbr_target_label = QtWidgets.QLabel("Target: Walls (all buildings)")
        self.pbr_target_label.setWordWrap(True)
        self.pbr_target_label.setProperty("muted", True)
        body.addWidget(self.pbr_target_label)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(5)

        self.pbr_surface_combo = QtWidgets.QComboBox()
        self.pbr_surface_combo.setObjectName("PbrSurfaceCombo")
        self.pbr_surface_combo.addItem("Walls", "walls")
        self.pbr_surface_combo.addItem("Roof", "roof")
        self.pbr_surface_combo.addItem("Whole building", "all")
        self.pbr_surface_combo.currentIndexChanged.connect(lambda *_: self._sync_pbr_panel())
        form.addRow("Surface", self.pbr_surface_combo)

        self.pbr_preset_combo = QtWidgets.QComboBox()
        self.pbr_preset_combo.setObjectName("PbrPresetCombo")
        self.pbr_preset_combo.addItems(list(PBR_PRESET_NAMES))
        self.pbr_preset_combo.setToolTip("Architectural PBR finish preset (matte, gloss, metal, glass, LED glow)")
        self.pbr_preset_combo.activated.connect(lambda *_: self.apply_pbr_preset(self.pbr_preset_combo.currentText()))
        form.addRow("Preset", self.pbr_preset_combo)

        self.pbr_roughness_slider, self.pbr_roughness_val = self._make_pbr_slider(0, 100, 55, lambda v: f"{v / 100:.2f}")
        form.addRow("Roughness", self._slider_row(self.pbr_roughness_slider, self.pbr_roughness_val))

        self.pbr_metallic_slider, self.pbr_metallic_val = self._make_pbr_slider(0, 100, 0, lambda v: f"{v / 100:.2f}")
        form.addRow("Metallic", self._slider_row(self.pbr_metallic_slider, self.pbr_metallic_val))

        self.pbr_opacity_slider, self.pbr_opacity_val = self._make_pbr_slider(5, 100, 100, lambda v: f"{v}%")
        form.addRow("Opacity", self._slider_row(self.pbr_opacity_slider, self.pbr_opacity_val))

        self.pbr_emissive_slider, self.pbr_emissive_val = self._make_pbr_slider(0, 200, 0, lambda v: f"{v / 100:.2f}")
        self.pbr_emissive_color_btn = QtWidgets.QPushButton()
        self.pbr_emissive_color_btn.setObjectName("PbrEmissiveColorBtn")
        self.pbr_emissive_color_btn.setFixedSize(24, 22)
        self.pbr_emissive_color_btn.setCursor(Qt.PointingHandCursor)
        self.pbr_emissive_color_btn.setToolTip("Self-illumination / LED glow colour")
        self.pbr_emissive_color_btn.setStyleSheet(_swatch_qss(rgb255_to_hex(self._pbr_emissive_rgb)))
        self.pbr_emissive_color_btn.clicked.connect(self._pick_pbr_emissive_color)
        em_row = QtWidgets.QHBoxLayout()
        em_row.setContentsMargins(0, 0, 0, 0)
        em_row.setSpacing(4)
        em_row.addWidget(self.pbr_emissive_slider, 1)
        em_row.addWidget(self.pbr_emissive_val)
        em_row.addWidget(self.pbr_emissive_color_btn)
        form.addRow("Glow", em_row)

        body.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.pbr_apply_btn = QtWidgets.QPushButton("Apply finish")
        self.pbr_apply_btn.setObjectName("PbrApplyBtn")
        self.pbr_apply_btn.setToolTip("Apply these PBR & self-illumination settings to the active selection")
        self.pbr_apply_btn.clicked.connect(lambda: self.apply_pbr_from_ui())
        self.pbr_reset_btn = QtWidgets.QPushButton("Reset")
        self.pbr_reset_btn.setObjectName("PbrResetBtn")
        self.pbr_reset_btn.setToolTip("Reset PBR finish back to Default Matte")
        self.pbr_reset_btn.clicked.connect(lambda: self.reset_pbr_selection())
        btn_row.addWidget(self.pbr_apply_btn, 1)
        btn_row.addWidget(self.pbr_reset_btn)
        body.addLayout(btn_row)

        self.pbr_section = sec
        lay.addWidget(sec)

    def _make_pbr_slider(self, lo: int, hi: int, val: int, fmt):
        sl = QtWidgets.QSlider(Qt.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        lbl = QtWidgets.QLabel(fmt(val))
        lbl.setMinimumWidth(34)
        lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        sl.valueChanged.connect(lambda v, f=fmt, lab=lbl: lab.setText(f(v)))
        sl.sliderReleased.connect(lambda: self.apply_pbr_from_ui() if not self._pbr_ui_syncing else None)
        return sl, lbl

    @staticmethod
    def _slider_row(slider: QtWidgets.QSlider, label: QtWidgets.QLabel) -> QtWidgets.QHBoxLayout:
        h = QtWidgets.QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        h.addWidget(slider, 1)
        h.addWidget(label)
        return h

    def _pbr_target_keys_and_label(self) -> tuple[list[str], str]:
        mids = sorted(getattr(self, "selected_models", set()))
        if mids:
            keys = [pbr_key_model(mid) for mid in mids]
            if len(mids) == 1:
                m = self.project.model(mids[0])
                mname = m.name if m is not None else f"#{mids[0]}"
                return keys, f"Target: Model '{mname}'"
            return keys, f"Target: {len(mids)} selected models"
        surf = self.pbr_surface_combo.currentData() if hasattr(self, "pbr_surface_combo") else "walls"
        bids = sorted(self._selected_building_ids()) if hasattr(self, "_selected_building_ids") else []
        if bids:
            if surf == "all":
                keys = [pbr_key_building(bid) for bid in bids]
                label = f"Target: Building #{bids[0]} (all)" if len(bids) == 1 else f"Target: {len(bids)} buildings (all)"
            else:
                keys = [pbr_key_building(bid, kind=surf) for bid in bids]
                label = f"Target: Building #{bids[0]} ({surf})" if len(bids) == 1 else f"Target: {len(bids)} buildings ({surf})"
            return keys, label
        if surf == "all":
            return [pbr_key_surface("walls"), pbr_key_surface("roof")], "Target: All buildings (walls & roof)"
        return [pbr_key_surface(surf)], f"Target: All buildings ({surf})"

    def _current_pbr_from_ui(self) -> PBRProperties:
        preset_name = self.pbr_preset_combo.currentText() if hasattr(self, "pbr_preset_combo") else ""
        base = get_pbr_preset(preset_name) if preset_name in PBR_PRESETS else PBRProperties()
        roughness = self.pbr_roughness_slider.value() / 100.0
        metallic = self.pbr_metallic_slider.value() / 100.0
        opacity = self.pbr_opacity_slider.value() / 100.0
        emissive = self.pbr_emissive_slider.value() / 100.0
        specular = max(0.05, min(1.0, (1.0 - roughness) * 0.85 + 0.15 * metallic))
        return PBRProperties(
            roughness=roughness,
            metallic=metallic,
            specular=specular,
            bump_strength=base.bump_strength,
            emissive_strength=emissive,
            emissive_color=self._pbr_emissive_rgb,
            opacity=opacity,
            preset=preset_name,
        )

    def _set_pbr_ui_values(self, pbr: PBRProperties) -> None:
        if not hasattr(self, "pbr_roughness_slider"):
            return
        self._pbr_ui_syncing = True
        try:
            self.pbr_roughness_slider.setValue(int(round(pbr.roughness * 100)))
            self.pbr_metallic_slider.setValue(int(round(pbr.metallic * 100)))
            self.pbr_opacity_slider.setValue(int(round(pbr.opacity * 100)))
            self.pbr_emissive_slider.setValue(int(round(pbr.emissive_strength * 100)))
            self._pbr_emissive_rgb = tuple(pbr.emissive_color)
            self.pbr_emissive_color_btn.setStyleSheet(_swatch_qss(pbr.emissive_hex))
            if pbr.preset and pbr.preset in PBR_PRESETS:
                idx = self.pbr_preset_combo.findText(pbr.preset)
                if idx >= 0:
                    self.pbr_preset_combo.setCurrentIndex(idx)
        finally:
            self._pbr_ui_syncing = False

    def _sync_pbr_panel(self) -> None:
        if not hasattr(self, "pbr_target_label"):
            return
        keys, label = self._pbr_target_keys_and_label()
        self.pbr_target_label.setText(label)
        if keys:
            pbr = self.project.get_pbr(keys[0])
            self._set_pbr_ui_values(pbr)

    def _pick_pbr_emissive_color(self) -> None:
        r, g, b = self._pbr_emissive_rgb
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(r, g, b), self, "Self-Illumination Glow Colour")
        if not c.isValid():
            return
        self._pbr_emissive_rgb = (c.red(), c.green(), c.blue())
        self.pbr_emissive_color_btn.setStyleSheet(_swatch_qss(rgb255_to_hex(self._pbr_emissive_rgb)))
        if self.pbr_emissive_slider.value() == 0:
            self.pbr_emissive_slider.setValue(120)
        self.apply_pbr_from_ui()

    def apply_pbr_preset(self, preset_name: str, keys: list[str] | None = None) -> PBRProperties:
        """Load a named PBR preset into the controls and apply it to the target selection."""
        pbr = get_pbr_preset(preset_name)
        self._set_pbr_ui_values(pbr)
        return self.apply_pbr_to_target(pbr, keys=keys)

    def apply_pbr_from_ui(self) -> PBRProperties:
        pbr = self._current_pbr_from_ui()
        return self.apply_pbr_to_target(pbr)

    def apply_pbr_to_target(self, pbr: PBRProperties, keys: list[str] | None = None) -> PBRProperties:
        target_keys, label = (keys, "") if keys is not None else self._pbr_target_keys_and_label()
        for k in target_keys:
            self.project.set_pbr_override(k, pbr)
        self.render_model()
        if hasattr(self, "statusBar"):
            what = pbr.preset or f"rough {pbr.roughness:.2f}, metal {pbr.metallic:.2f}"
            self.statusBar().showMessage(f"Applied PBR finish ({what}) · {label or ', '.join(target_keys)} (Ctrl+Z to undo)")
        return pbr

    def reset_pbr_selection(self) -> None:
        target_keys, _ = self._pbr_target_keys_and_label()
        changed = False
        for k in target_keys:
            changed = self.project.clear_pbr_override(k) or changed
        self._set_pbr_ui_values(PBR_PRESETS["Default Matte"])
        if changed:
            self.render_model()
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("Reset PBR finish to Default Matte (Ctrl+Z to undo)")

    # ------------------------------------------------------------------ Lighting & Fixtures UI (Display tray)
    def _build_lighting_display_section(self, lay: QtWidgets.QVBoxLayout) -> None:
        sec = motion.CollapsibleSection("Lighting & Fixtures", open_=True)
        sec.setObjectName("LightingFixturesSection")
        body = sec.body_layout

        atm_lbl = QtWidgets.QLabel("Atmosphere")
        atm_lbl.setProperty("muted", True)
        body.addWidget(atm_lbl)

        preset_grid = QtWidgets.QGridLayout()
        preset_grid.setContentsMargins(0, 0, 0, 0)
        preset_grid.setSpacing(4)
        self.lighting_preset_buttons: dict[str, QtWidgets.QPushButton] = {}
        for idx, pname in enumerate(LIGHTING_PRESET_NAMES):
            btn = QtWidgets.QPushButton(pname)
            btn.setObjectName(f"LightPreset_{pname.replace(' ', '')}")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(LIGHTING_PRESETS[pname].description)
            btn.clicked.connect(lambda _c=False, n=pname: self.apply_lighting_preset(n))
            preset_grid.addWidget(btn, idx // 2, idx % 2)
            self.lighting_preset_buttons[pname] = btn
        body.addLayout(preset_grid)

        add_lbl = QtWidgets.QLabel("Add 3D Light Fixture")
        add_lbl.setProperty("muted", True)
        body.addWidget(add_lbl)

        add_grid = QtWidgets.QGridLayout()
        add_grid.setContentsMargins(0, 0, 0, 0)
        add_grid.setSpacing(4)
        self.add_point_light_btn = QtWidgets.QPushButton("+ Point Light")
        self.add_spot_light_btn = QtWidgets.QPushButton("+ Spot Light")
        self.add_area_light_btn = QtWidgets.QPushButton("+ Area Panel")
        self.add_strip_light_btn = QtWidgets.QPushButton("+ LED Strip")
        for idx, (btn, kind) in enumerate((
            (self.add_point_light_btn, "point"),
            (self.add_spot_light_btn, "spot"),
            (self.add_area_light_btn, "area"),
            (self.add_strip_light_btn, "strip"),
        )):
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"Place a {LIGHT_KIND_LABELS[kind]} fixture in the scene")
            btn.clicked.connect(lambda _c=False, k=kind: self.add_scene_light_from_ui(k))
            add_grid.addWidget(btn, idx // 2, idx % 2)
        body.addLayout(add_grid)

        self.show_light_gizmos_cb = QtWidgets.QCheckBox("Show light gizmos")
        self.show_light_gizmos_cb.setChecked(bool(self.show_light_gizmos))
        self.show_light_gizmos_cb.setToolTip("Display 3D bulb, spotlight cone, and LED strip markers in the viewport")
        self.show_light_gizmos_cb.toggled.connect(lambda on: self.set_show_light_gizmos(on))
        body.addWidget(self.show_light_gizmos_cb)

        self.scene_lights_list = QtWidgets.QListWidget()
        self.scene_lights_list.setObjectName("SceneLightsList")
        self.scene_lights_list.setMinimumHeight(88)
        self.scene_lights_list.setMaximumHeight(135)
        self.scene_lights_list.currentRowChanged.connect(lambda *_: self._scene_light_selection_changed())
        body.addWidget(self.scene_lights_list)

        # Selected fixture inspector
        insp = QtWidgets.QWidget()
        insp.setObjectName("LightInspector")
        ifm = QtWidgets.QFormLayout(insp)
        ifm.setContentsMargins(0, 2, 0, 0)
        ifm.setSpacing(4)

        self.light_enabled_cb = QtWidgets.QCheckBox("Light enabled")
        self.light_enabled_cb.toggled.connect(lambda on: self._ui_light_enabled_toggled(on))
        ifm.addRow("", self.light_enabled_cb)

        self.light_kelvin_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.light_kelvin_slider.setRange(1800, 10000)
        self.light_kelvin_slider.setSingleStep(100)
        self.light_kelvin_slider.setValue(3000)
        self.light_kelvin_label = QtWidgets.QLabel("3000K")
        self.light_kelvin_label.setMinimumWidth(44)
        self.light_kelvin_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.light_kelvin_swatch = QtWidgets.QLabel()
        self.light_kelvin_swatch.setFixedSize(16, 16)
        self.light_kelvin_swatch.setStyleSheet(_swatch_qss(kelvin_to_hex(3000)))
        self.light_kelvin_slider.valueChanged.connect(self._ui_light_kelvin_preview)
        self.light_kelvin_slider.sliderReleased.connect(self._ui_light_commit_sliders)
        krow = QtWidgets.QHBoxLayout()
        krow.setContentsMargins(0, 0, 0, 0)
        krow.setSpacing(4)
        krow.addWidget(self.light_kelvin_slider, 1)
        krow.addWidget(self.light_kelvin_label)
        krow.addWidget(self.light_kelvin_swatch)
        ifm.addRow("Temp", krow)

        self.light_intensity_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.light_intensity_slider.setRange(0, 500)
        self.light_intensity_slider.setValue(150)
        self.light_intensity_label = QtWidgets.QLabel("1.50")
        self.light_intensity_label.setMinimumWidth(34)
        self.light_intensity_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.light_intensity_slider.valueChanged.connect(lambda v: self.light_intensity_label.setText(f"{v / 100:.2f}"))
        self.light_intensity_slider.sliderReleased.connect(self._ui_light_commit_sliders)
        ifm.addRow("Intensity", self._slider_row(self.light_intensity_slider, self.light_intensity_label))

        self.light_cone_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.light_cone_slider.setRange(5, 120)
        self.light_cone_slider.setValue(45)
        self.light_cone_label = QtWidgets.QLabel("45°")
        self.light_cone_label.setMinimumWidth(34)
        self.light_cone_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.light_cone_slider.valueChanged.connect(lambda v: self.light_cone_label.setText(f"{v}°"))
        self.light_cone_slider.sliderReleased.connect(self._ui_light_commit_sliders)
        ifm.addRow("Cone", self._slider_row(self.light_cone_slider, self.light_cone_label))

        self.delete_light_btn = QtWidgets.QPushButton("Delete light")
        self.delete_light_btn.setObjectName("DeleteLightBtn")
        self.delete_light_btn.clicked.connect(lambda: self.delete_selected_scene_light())
        ifm.addRow("", self.delete_light_btn)

        self.light_inspector = insp
        body.addWidget(insp)

        self.lighting_section = sec
        lay.addWidget(sec)
        self._sync_lighting_panel()

    def _default_light_placement(self, kind: str) -> tuple[list[float], list[float]]:
        """Choose a smart 3D placement near the selected object or scene centre."""
        cx, cy, base_z, top_z = 0.0, 0.0, 0.0, 3.2
        prj = self.project
        mids = sorted(getattr(self, "selected_models", set()))
        bids = sorted(self._selected_building_ids()) if hasattr(self, "_selected_building_ids") else []
        pts = []
        if bids:
            for bid in bids:
                b = prj.building(bid)
                if b is not None:
                    x0, y0, x1, y1 = b.polygon.bounds
                    pts.append((x0, y0, b.base_z))
                    pts.append((x1, y1, b.roof_z))
        elif mids:
            for mid in mids:
                m = prj.model(mid)
                if m is not None:
                    lo, hi = m.bounds()
                    pts.append(tuple(float(c) for c in lo))
                    pts.append(tuple(float(c) for c in hi))
        else:
            for b in prj.buildings:
                x0, y0, x1, y1 = b.polygon.bounds
                pts.append((x0, y0, b.base_z))
                pts.append((x1, y1, b.roof_z))
            for m in prj.models:
                lo, hi = m.bounds()
                pts.append(tuple(float(c) for c in lo))
                pts.append(tuple(float(c) for c in hi))
        if pts:
            arr = np.asarray(pts, float)
            lo = arr.min(axis=0)
            hi = arr.max(axis=0)
            cx = float(0.5 * (lo[0] + hi[0]))
            cy = float(0.5 * (lo[1] + hi[1]))
            base_z = float(lo[2])
            top_z = float(hi[2])
        # Slight horizontal offset so multiple newly added lights don't stack identically
        n = len(prj.scene_lights)
        if n > 0:
            ang = n * 1.15
            rad = 0.9 * min(4, n)
            cx += math.cos(ang) * rad
            cy += math.sin(ang) * rad
        height = max(2.4, top_z - base_z)
        z_lamp = base_z + min(height - 0.35 if height > 2.8 else height + 0.5, 4.5)
        if kind == "strip":
            return ([cx - 1.5, cy, z_lamp], [cx + 1.5, cy, z_lamp])
        return ([cx, cy, z_lamp], [cx, cy, base_z])

    def add_scene_light_from_ui(self, kind: str = "point"):
        pos, tgt = self._default_light_placement(kind)
        defaults = {
            "point": dict(kelvin=3000.0, intensity=1.5, cone_angle=90.0, range_m=15.0),
            "spot": dict(kelvin=3200.0, intensity=2.0, cone_angle=42.0, range_m=18.0),
            "area": dict(kelvin=4000.0, intensity=1.6, cone_angle=82.0, range_m=16.0),
            "strip": dict(kelvin=3000.0, intensity=1.8, cone_angle=88.0, range_m=12.0),
        }
        lt = self.project.add_scene_light(kind=kind, position=pos, target=tgt, **defaults.get(kind, {}))
        self._selected_light_id = lt.id
        self.sync_scene_lighting(render=True)
        self._sync_lighting_panel()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(f"Added {lt.name} ({int(lt.kelvin)}K) (Ctrl+Z to undo)")
        return lt

    def delete_selected_scene_light(self) -> bool:
        lid = self._selected_light_id
        if not lid:
            return False
        ok = self.project.remove_scene_light(lid)
        if ok:
            self._selected_light_id = self.project.scene_lights[0].id if self.project.scene_lights else None
            self.sync_scene_lighting(render=True)
            self._sync_lighting_panel()
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("Deleted light fixture (Ctrl+Z to undo)")
        return ok

    def apply_lighting_preset(self, preset_name: str, *, render: bool = True) -> str:
        canonical = self.project.set_lighting_preset(preset_name)
        self.sync_scene_lighting(render=render)
        self._sync_lighting_panel()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(f"Lighting preset: {canonical}")
        return canonical

    def set_show_light_gizmos(self, on: bool) -> None:
        self.show_light_gizmos = bool(on)
        if hasattr(self, "show_light_gizmos_cb") and self.show_light_gizmos_cb.isChecked() != self.show_light_gizmos:
            self.show_light_gizmos_cb.blockSignals(True)
            self.show_light_gizmos_cb.setChecked(self.show_light_gizmos)
            self.show_light_gizmos_cb.blockSignals(False)
        self.render_light_gizmos(render=True)

    def _sync_lighting_panel(self) -> None:
        if not hasattr(self, "lighting_preset_buttons"):
            return
        self._lighting_ui_syncing = True
        try:
            active_preset = normalize_lighting_preset(self.project.lighting_preset)
            for pname, btn in self.lighting_preset_buttons.items():
                btn.setChecked(pname == active_preset)
            if hasattr(self, "show_light_gizmos_cb"):
                self.show_light_gizmos_cb.setChecked(bool(self.show_light_gizmos))
            self.scene_lights_list.blockSignals(True)
            self.scene_lights_list.clear()
            sel_row = -1
            for idx, lt in enumerate(self.project.scene_lights):
                state = "ON" if lt.enabled else "OFF"
                it = QtWidgets.QListWidgetItem(f"[{state}] {lt.name} · {int(round(lt.kelvin))}K · {lt.intensity:.1f}x")
                it.setData(Qt.UserRole, lt.id)
                self.scene_lights_list.addItem(it)
                if lt.id == self._selected_light_id:
                    sel_row = idx
            if sel_row < 0 and self.project.scene_lights:
                sel_row = 0
                self._selected_light_id = self.project.scene_lights[0].id
            if sel_row >= 0:
                self.scene_lights_list.setCurrentRow(sel_row)
            else:
                self._selected_light_id = None
            self.scene_lights_list.blockSignals(False)
            self._sync_light_inspector()
        finally:
            self._lighting_ui_syncing = False

    def _scene_light_selection_changed(self) -> None:
        if self._lighting_ui_syncing:
            return
        it = self.scene_lights_list.currentItem()
        self._selected_light_id = it.data(Qt.UserRole) if it is not None else None
        self._sync_light_inspector()

    def _sync_light_inspector(self) -> None:
        if not hasattr(self, "light_inspector"):
            return
        lt = self.project.scene_light(self._selected_light_id) if self._selected_light_id else None
        has_sel = lt is not None
        self.light_inspector.setEnabled(has_sel)
        if not has_sel:
            return
        prev = self._lighting_ui_syncing
        self._lighting_ui_syncing = True
        try:
            self.light_enabled_cb.setChecked(lt.enabled)
            self.light_kelvin_slider.setValue(int(round(lt.kelvin)))
            self.light_kelvin_label.setText(f"{int(round(lt.kelvin))}K")
            self.light_kelvin_swatch.setStyleSheet(_swatch_qss(lt.hex_color))
            self.light_intensity_slider.setValue(int(round(lt.intensity * 100)))
            self.light_intensity_label.setText(f"{lt.intensity:.2f}")
            self.light_cone_slider.setValue(int(round(lt.cone_angle)))
            self.light_cone_label.setText(f"{int(round(lt.cone_angle))}°")
            self.light_cone_slider.setEnabled(lt.kind == "spot")
        finally:
            self._lighting_ui_syncing = prev

    def _ui_light_kelvin_preview(self, value: int) -> None:
        self.light_kelvin_label.setText(f"{int(value)}K")
        self.light_kelvin_swatch.setStyleSheet(_swatch_qss(kelvin_to_hex(value)))

    def _ui_light_enabled_toggled(self, on: bool) -> None:
        if self._lighting_ui_syncing or not self._selected_light_id:
            return
        lt = self.project.scene_light(self._selected_light_id)
        if lt is None or lt.enabled == bool(on):
            return
        self.project.toggle_scene_light(self._selected_light_id, enabled=bool(on))
        self.sync_scene_lighting(render=True)
        self._sync_lighting_panel()

    def _ui_light_commit_sliders(self) -> None:
        if self._lighting_ui_syncing or not self._selected_light_id:
            return
        lt = self.project.scene_light(self._selected_light_id)
        if lt is None:
            return
        kelvin = float(self.light_kelvin_slider.value())
        intensity = self.light_intensity_slider.value() / 100.0
        cone = float(self.light_cone_slider.value())
        if (
            abs(lt.kelvin - kelvin) < 1e-3
            and abs(lt.intensity - intensity) < 1e-3
            and abs(lt.cone_angle - cone) < 1e-3
        ):
            return
        self.project.update_scene_light(
            self._selected_light_id,
            kelvin=kelvin,
            intensity=intensity,
            cone_angle=cone,
        )
        self.sync_scene_lighting(render=True)
        self._sync_lighting_panel()

    # ------------------------------------------------------------------ VTK real-time lights & 3D gizmos
    def sync_scene_lighting(self, render: bool = True) -> None:
        """Synchronize VTK lights, atmosphere preset sky/ambient, and 3D light gizmos with the project."""
        plotter = getattr(self, "plotter", None)
        ren = getattr(plotter, "renderer", None) if plotter is not None else None
        if ren is None:
            return

        # 1. Remove previously managed scene fixture lights & preset atmosphere lights
        for vl in self._vtk_scene_lights:
            try:
                ren.RemoveLight(vl)
            except Exception:
                pass
        self._vtk_scene_lights = []

        for vl in self._lighting_preset_lights:
            try:
                ren.RemoveLight(vl)
            except Exception:
                pass
        self._lighting_preset_lights = []

        preset_name = normalize_lighting_preset(getattr(self.project, "lighting_preset", DEFAULT_LIGHTING_PRESET))
        preset = LIGHTING_PRESETS[preset_name]
        prev_preset = getattr(self, "_lighting_preset_active", DEFAULT_LIGHTING_PRESET)
        shadows_on = bool(getattr(self, "_shadows_on", False))
        presenting = bool(getattr(self, "is_presenting", False))

        # 2. Atmosphere sky + ambient/key/fill lighting
        if preset_name != DEFAULT_LIGHTING_PRESET:
            if not presenting:
                ren.SetGradientBackground(True)
                ren.SetBackground(*preset.sky_bottom)
                ren.SetBackground2(*preset.sky_top)
            if not shadows_on:
                plotter.remove_all_lights()
                dx, dy, dz = preset.key_direction
                key_l = vtk.vtkLight()
                key_l.SetLightTypeToSceneLight()
                key_l.SetPositional(False)
                key_l.SetPosition(dx * 100.0, dy * 100.0, dz * 100.0)
                key_l.SetFocalPoint(0.0, 0.0, 0.0)
                key_l.SetColor(*preset.key_color)
                key_l.SetIntensity(preset.key_intensity)
                ren.AddLight(key_l)

                fill_l = vtk.vtkLight()
                fill_l.SetLightTypeToHeadlight()
                fill_l.SetColor(*preset.fill_color)
                fill_l.SetIntensity(preset.fill_intensity)
                ren.AddLight(fill_l)
                self._lighting_preset_lights = [key_l, fill_l]
        elif prev_preset != DEFAULT_LIGHTING_PRESET:
            if not presenting and hasattr(self, "view_style"):
                vs = self.view_style
                plotter.set_background(vs.bg, top=vs.bg_top)
            if not shadows_on:
                apply_neutral_lightkit(plotter)

        self._lighting_preset_active = preset_name

        # 3. Attach active VTK positional/spot lights for every enabled SceneLight
        if preset.enables_fixtures:
            for sl in getattr(self.project, "scene_lights", ()):
                if not sl.enabled:
                    continue
                for vl in build_vtk_lights_for_fixture(sl, vtk.vtkLight, intensity_scale=preset.fixture_scale):
                    ren.AddLight(vl)
                    self._vtk_scene_lights.append(vl)

        # 4. Update lightweight 3D gizmos
        self.render_light_gizmos(render=False)

        if render:
            plotter.render()

    def render_light_gizmos(self, render: bool = True) -> None:
        """Draw or hide lightweight 3D viewport gizmos (bulbs, spot cones, panels, LED bars) for placed lights."""
        plotter = getattr(self, "plotter", None)
        ren = getattr(plotter, "renderer", None) if plotter is not None else None
        if ren is None:
            return
        for actor in self._light_gizmo_actors:
            try:
                ren.RemoveActor(actor)
            except Exception:
                pass
        self._light_gizmo_actors = []

        if not self.show_light_gizmos or bool(getattr(self, "is_presenting", False)):
            if render:
                plotter.render()
            return

        lights = getattr(self.project, "scene_lights", ())
        for idx, sl in enumerate(lights):
            color = sl.rgb if sl.enabled else (0.45, 0.45, 0.48)
            opacity = 0.92 if sl.enabled else 0.45
            if sl.kind == "strip":
                p0, p1 = sl.strip_endpoints()
                line = pv.Line(p0, p1, resolution=1)
                mesh = line.tube(radius=0.055, n_sides=8)
                actor = plotter.add_mesh(
                    mesh,
                    color=color,
                    opacity=opacity,
                    lighting=False,
                    pickable=False,
                    reset_camera=False,
                    remove_existing_actor=False,
                    name=f"_light_gizmo_{idx}_{sl.id}",
                )
                self._light_gizmo_actors.append(actor)
                continue

            # Bulb marker for point, spot, and area fixtures
            bulb = pv.Sphere(radius=0.16, center=sl.position, theta_resolution=10, phi_resolution=8)
            actor = plotter.add_mesh(
                bulb,
                color=color,
                opacity=opacity,
                lighting=False,
                pickable=False,
                reset_camera=False,
                remove_existing_actor=False,
                name=f"_light_gizmo_bulb_{idx}_{sl.id}",
            )
            self._light_gizmo_actors.append(actor)

            if sl.kind == "spot":
                pos = np.asarray(sl.position, float)
                tgt = np.asarray(sl.target, float)
                vec = tgt - pos
                dist = float(np.linalg.norm(vec))
                if dist < 0.05:
                    vec = np.array([0.0, 0.0, -1.0])
                    dist = 1.0
                direction = vec / dist
                cone_h = min(max(0.7, dist * 0.45), 1.6)
                half_rad = math.radians(max(5.0, min(80.0, sl.cone_angle * 0.5)))
                cone_r = max(0.12, math.tan(half_rad) * cone_h)
                # pv.Cone points along `direction` from base to apex; invert direction so apex sits at lamp position
                cone_center = pos + direction * (cone_h * 0.5)
                cone = pv.Cone(
                    center=tuple(cone_center),
                    direction=tuple(-direction),
                    height=cone_h,
                    radius=cone_r,
                    resolution=14,
                    capping=False,
                )
                cone_actor = plotter.add_mesh(
                    cone,
                    color=color,
                    style="wireframe",
                    line_width=1.2,
                    opacity=0.65 if sl.enabled else 0.25,
                    lighting=False,
                    pickable=False,
                    reset_camera=False,
                    remove_existing_actor=False,
                    name=f"_light_gizmo_cone_{idx}_{sl.id}",
                )
                self._light_gizmo_actors.append(cone_actor)
            elif sl.kind == "area":
                pos = np.asarray(sl.position, float)
                tgt = np.asarray(sl.target, float)
                vec = tgt - pos
                dist = float(np.linalg.norm(vec))
                normal = (vec / dist) if dist >= 0.05 else np.array([0.0, 0.0, -1.0])
                panel = pv.Plane(center=tuple(pos), direction=tuple(normal), i_size=0.65, j_size=0.45)
                panel_actor = plotter.add_mesh(
                    panel,
                    color=color,
                    opacity=0.72 if sl.enabled else 0.30,
                    lighting=False,
                    pickable=False,
                    reset_camera=False,
                    remove_existing_actor=False,
                    name=f"_light_gizmo_panel_{idx}_{sl.id}",
                )
                self._light_gizmo_actors.append(panel_actor)

        if render:
            plotter.render()
