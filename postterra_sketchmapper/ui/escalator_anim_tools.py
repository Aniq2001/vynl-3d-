"""Live 3D escalator animation controller mixin and UI controls.

Provides:
- ``EscalatorAnimTools``: MainWindow mixin managing a single shared 30 fps
  QTimer and in-place PyVista/VTK moving overlay actors for active escalators,
  escalator pairs, and travelators.
- ``escalator_anim_widget_for(win, target)``: Entity Info live controls panel
  for a selected escalator component or standalone escalator model.
- ``EscalatorPlaceOptions``: Compact pre-placement animation options widget
  for the Designs panel, shown automatically only for escalator/travelator
  designs.
"""
from __future__ import annotations

import time

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import designs as ds
from ..escalator_anim import (
    ESCALATOR_KEYS,
    SPEED_DEFAULT,
    SPEED_MAX,
    SPEED_MIN,
    EscalatorAnimConfig,
    all_escalators,
    escalator_design_key,
    escalator_values,
    get_anim_config,
    is_escalator_key,
    is_escalator_model,
    moving_parts,
    resolve_escalator,
    set_anim_config,
    step_pitch_m,
    transform_points,
)

_TIMER_INTERVAL_MS = 33  # ~30 fps, active only when >= 1 escalator is enabled & visible
_MAX_DT_S = 0.15

_DESIGN_NAMES: dict[str, str] = {
    "escalator": "Escalator",
    "escalator_pair": "Escalator pair",
    "travelator": "Travelator",
}

_DIR_LABELS: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "escalator": (("Up", "up"), ("Down", "down")),
    "escalator_pair": (("Up / Down", "up"), ("Down / Up", "down")),
    "travelator": (("Forward", "up"), ("Reverse", "down")),
}


def _design_display_name(key: str | None) -> str:
    if key:
        try:
            return ds.design(key).name
        except Exception:
            pass
    return _DESIGN_NAMES.get(key or "", "Escalator")


def _dir_labels_for(key: str | None) -> tuple[tuple[str, str], tuple[str, str]]:
    return _DIR_LABELS.get(key or "", _DIR_LABELS["escalator"])


def _dir_display_name(key: str | None, direction: str) -> str:
    norm = "down" if str(direction).strip().lower() == "down" else "up"
    for label, value in _dir_labels_for(key):
        if value == norm:
            return label
    return "Down" if norm == "down" else "Up"


def _normalize_direction(direction: str) -> str:
    s = str(direction).strip().lower()
    if s in ("down", "reverse", "rev", "back", "backward"):
        return "down"
    return "up"


def _norm_rgb(rgb) -> tuple[float, float, float]:
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    if any(isinstance(c, (int, np.integer)) for c in rgb[:3]) or max(r, g, b) > 1.0:
        return (r / 255.0, g / 255.0, b / 255.0)
    return (r, g, b)


def _poly_mesh(vertices: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    return pv.PolyData.from_regular_faces(
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
    )


def _matrix_bytes(matrix) -> bytes:
    return np.ascontiguousarray(matrix, dtype=np.float64).tobytes()


def _populate_dir_combo(
    combo: QtWidgets.QComboBox,
    key: str | None,
    current_dir: str | None = None,
) -> None:
    chosen = current_dir if current_dir is not None else (combo.currentData() or "up")
    chosen = _normalize_direction(chosen)
    combo.blockSignals(True)
    combo.clear()
    for label, value in _dir_labels_for(key):
        combo.addItem(label, value)
    idx = combo.findData(chosen)
    combo.setCurrentIndex(idx if idx >= 0 else 0)
    combo.blockSignals(False)


class _SpeedSpinBox(QtWidgets.QDoubleSpinBox):
    """QDoubleSpinBox for escalator speed (m/s) that ignores accidental scroll wheel
    events when unfocused and keeps Return/Enter from triggering window shortcuts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setDecimals(2)
        self.setRange(SPEED_MIN, SPEED_MAX)
        self.setSingleStep(0.05)
        self.setSuffix(" m/s")
        self.setKeyboardTracking(False)

    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()

    def event(self, e):
        if e.type() == QtCore.QEvent.ShortcutOverride and e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        super().keyPressEvent(e)
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()


class EscalatorAnimTools:
    """MainWindow mixin driving live 3D escalator & travelator step animations."""

    def _esc_ensure(self) -> None:
        if not hasattr(self, "_esc_actors") or self._esc_actors is None:
            self._esc_actors: dict[int, dict] = {}
        if not hasattr(self, "_esc_last_t"):
            self._esc_last_t: float | None = None
        if not hasattr(self, "_esc_timer") or self._esc_timer is None:
            parent = self if isinstance(self, QtCore.QObject) else None
            self._esc_timer = QtCore.QTimer(parent)
            self._esc_timer.setInterval(_TIMER_INTERVAL_MS)
            self._esc_timer.timeout.connect(self._esc_anim_tick)

    def _esc_is_visible(self, model) -> bool:
        hidden_models = getattr(self, "hidden_models", None)
        if hidden_models and model.id in hidden_models:
            return False
        prj = getattr(self, "project", None)
        if prj is not None:
            layer_name = getattr(model, "layer", None)
            if hasattr(prj, "layer_visible"):
                try:
                    if not prj.layer_visible(layer_name):
                        return False
                except Exception:
                    pass
            elif hasattr(prj, "layer"):
                try:
                    lay = prj.layer(layer_name)
                    if lay is not None and not getattr(lay, "visible", True):
                        return False
                except Exception:
                    pass
            hidden_layers = getattr(prj, "hidden_layers", None)
            if hidden_layers and layer_name in hidden_layers:
                return False
        return True

    def _esc_remove_entry(self, entry: dict, mid: int | None = None) -> None:
        plotter = getattr(self, "plotter", None)
        ren = getattr(plotter, "renderer", None) if plotter is not None else None
        actors_map = getattr(ren, "_actors", None) if ren is not None else None
        for actor, _pv_mesh, part_name in entry.get("actors", ()):
            if ren is not None and actor is not None:
                try:
                    ren.RemoveActor(actor)
                except Exception:
                    pass
            if isinstance(actors_map, dict) and mid is not None:
                actors_map.pop(f"esc_anim_{mid}_{part_name}", None)

    def _esc_render(self) -> None:
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        try:
            vis = bool(getattr(plotter, "_off_screen", False))
            if not vis and hasattr(plotter, "isVisible"):
                vis = bool(plotter.isVisible())
            if vis:
                plotter.render()
        except Exception:
            pass

    def _esc_notify(self, text: str) -> None:
        if hasattr(self, "_hint"):
            try:
                self._hint(text)
            except Exception:
                pass
        if hasattr(self, "statusBar"):
            try:
                sb = self.statusBar()
                if sb is not None:
                    sb.showMessage(text, 6000)
            except Exception:
                pass

    def _esc_resolve(self, target):
        prj = getattr(self, "project", None)
        if prj is None or target is None:
            return None, None
        if isinstance(target, (int, np.integer)):
            mid = int(target)
            m = prj.model(mid) if hasattr(prj, "model") else None
            if m is not None:
                g, m2 = resolve_escalator(prj, m)
                if m2 is not None:
                    return g, m2
            g = prj.group(mid) if hasattr(prj, "group") else None
            if g is not None:
                return resolve_escalator(prj, g)
            return None, None
        return resolve_escalator(prj, target)

    def _esc_selected_targets(self) -> list[tuple]:
        """Return (group_or_none, model) for selected escalators, or all escalators
        in the project when none are selected."""
        prj = getattr(self, "project", None)
        if prj is None:
            return []

        found: dict[int, tuple] = {}

        raw_groups: list = []
        sel_groups = getattr(self, "selected_groups", None)
        if callable(sel_groups):
            try:
                raw_groups.extend(sel_groups())
            except Exception:
                pass
        elif sel_groups:
            raw_groups.extend(sel_groups)
        if hasattr(self, "selected_group_ids"):
            try:
                raw_groups.extend(self.selected_group_ids())
            except Exception:
                pass

        for item in raw_groups:
            g_obj = prj.group(int(item)) if isinstance(item, (int, np.integer)) else item
            if g_obj is not None:
                g, m = resolve_escalator(prj, g_obj)
                if m is not None:
                    found[m.id] = (g, m)

        for item in getattr(self, "selected_models", ()) or ():
            m_obj = prj.model(int(item)) if isinstance(item, (int, np.integer)) else item
            if m_obj is not None:
                g, m = resolve_escalator(prj, m_obj)
                if m is not None:
                    found[m.id] = (g, m)

        if found:
            return list(found.values())

        return [(g, m) for g, m, _key, _values, _cfg in all_escalators(prj)]

    def _esc_update_entry_points(
        self,
        entry: dict,
        model,
        key: str,
        values: dict,
        direction: str,
    ) -> bool:
        parts = moving_parts(key, values, entry["phase"], direction)
        by_name = {pname: V_local for pname, V_local, _F, _rgb in parts}
        for _actor, pv_mesh, part_name in entry["actors"]:
            V_local = by_name.get(part_name)
            if V_local is None:
                return False
            V_world = transform_points(V_local, model.matrix)
            if pv_mesh.points.shape != V_world.shape:
                return False
            pv_mesh.points[:] = np.asarray(V_world, dtype=pv_mesh.points.dtype)
            pts = pv_mesh.GetPoints()
            if pts is not None:
                pts.Modified()
            pv_mesh.Modified()
        return True

    def sync_escalator_animations(self, *, _render: bool = True) -> int:
        """Synchronize VTK overlay actors and timer state with active escalators.

        Returns the number of currently active (enabled and visible) escalators.
        """
        self._esc_ensure()
        prj = getattr(self, "project", None)
        plotter = getattr(self, "plotter", None)
        ren = getattr(plotter, "renderer", None) if plotter is not None else None

        if prj is None:
            self.stop_escalator_animations()
            return 0

        active: dict[int, tuple] = {}
        for group, model, key, values, cfg in all_escalators(prj):
            if cfg.enabled and self._esc_is_visible(model):
                active[model.id] = (group, model, key, dict(values), cfg)

        changed = False

        # Remove actors for deleted, disabled, or hidden escalators
        for mid in list(self._esc_actors.keys()):
            if mid not in active:
                entry = self._esc_actors.pop(mid)
                self._esc_remove_entry(entry, mid)
                changed = True

        # Create or update actors for active escalators
        for mid, (_group, model, key, values, cfg) in active.items():
            m_bytes = _matrix_bytes(model.matrix)
            existing = self._esc_actors.get(mid)

            if existing is not None and existing["key"] == key and existing["values"] == values:
                if existing["matrix_bytes"] != m_bytes or existing.get("direction") != cfg.direction:
                    if self._esc_update_entry_points(existing, model, key, values, cfg.direction):
                        existing["matrix_bytes"] = m_bytes
                        existing["direction"] = cfg.direction
                        changed = True
                        continue
                else:
                    continue

            # Build (or rebuild) lightweight PyVista/VTK actors for this escalator
            phase = float(existing["phase"]) if existing is not None else 0.0
            if existing is not None:
                self._esc_remove_entry(existing, mid)

            if plotter is None:
                continue

            actors_list: list[tuple] = []
            for part_name, V_local, F, rgb in moving_parts(key, values, phase, cfg.direction):
                if len(V_local) == 0 or len(F) == 0:
                    continue
                V_world = transform_points(V_local, model.matrix)
                pv_mesh = _poly_mesh(V_world, F)
                actor_name = f"esc_anim_{mid}_{part_name}"
                actor = plotter.add_mesh(
                    pv_mesh,
                    color=_norm_rgb(rgb),
                    name=actor_name,
                    pickable=False,
                    reset_camera=False,
                    ambient=0.30,
                    diffuse=0.80,
                    smooth_shading=False,
                    render=False,
                )
                actors_list.append((actor, pv_mesh, part_name))

            self._esc_actors[mid] = {
                "key": key,
                "values": values,
                "matrix_bytes": m_bytes,
                "actors": actors_list,
                "phase": phase,
                "direction": cfg.direction,
            }
            changed = True

        if changed and ren is not None:
            try:
                ren.Modified()
            except Exception:
                pass

        if active:
            if not self._esc_timer.isActive():
                self._esc_last_t = time.perf_counter()
                self._esc_timer.start()
        else:
            if self._esc_timer.isActive():
                self._esc_timer.stop()
            self._esc_last_t = None

        if changed and _render:
            self._esc_render()

        return len(active)

    def step_escalator_animation(self, dt: float = 0.05) -> int:
        """Advance all active animated escalators deterministically by *dt* seconds.

        Updates VTK mesh points in-place (zero actor rebuild) and returns the
        active animated escalator count.
        """
        self._esc_ensure()
        dt = max(0.0, min(float(dt), _MAX_DT_S))

        count = self.sync_escalator_animations(_render=False)
        if count == 0:
            return 0

        prj = getattr(self, "project", None)
        if prj is None:
            return 0

        updated = 0
        for _group, model, key, values, cfg in all_escalators(prj):
            if not (cfg.enabled and self._esc_is_visible(model)):
                continue
            entry = self._esc_actors.get(model.id)
            if entry is None:
                continue
            pitch = max(float(step_pitch_m(key, values)), 1e-3)
            entry["phase"] = (float(entry["phase"]) + dt * float(cfg.speed) / pitch) % 1.0
            entry["direction"] = cfg.direction
            entry["matrix_bytes"] = _matrix_bytes(model.matrix)
            self._esc_update_entry_points(entry, model, key, values, cfg.direction)
            updated += 1

        if updated > 0:
            self._esc_render()

        return updated

    def _esc_anim_tick(self) -> None:
        self._esc_ensure()
        now = time.perf_counter()
        dt = (_TIMER_INTERVAL_MS / 1000.0) if self._esc_last_t is None else (now - self._esc_last_t)
        self._esc_last_t = now
        self.step_escalator_animation(dt)

    def stop_escalator_animations(self) -> None:
        """Stop the animation timer and remove all escalator overlay actors."""
        timer = getattr(self, "_esc_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        self._esc_last_t = None

        actors = getattr(self, "_esc_actors", None)
        if actors:
            for mid, entry in list(actors.items()):
                self._esc_remove_entry(entry, mid)
            actors.clear()
            plotter = getattr(self, "plotter", None)
            ren = getattr(plotter, "renderer", None) if plotter is not None else None
            if ren is not None:
                try:
                    ren.Modified()
                except Exception:
                    pass

    def set_escalator_animation(
        self,
        target=None,
        *,
        enabled: bool | None = None,
        direction: str | None = None,
        speed: float | None = None,
    ) -> EscalatorAnimConfig | None:
        """Update animation settings on *target* (or selected/all escalators if None),
        sync live actors immediately, and return the updated EscalatorAnimConfig."""
        prj = getattr(self, "project", None)
        if prj is None:
            return None

        if target is not None:
            group, model = self._esc_resolve(target)
            if model is None:
                return None
            targets = [(group, model)]
        else:
            targets = self._esc_selected_targets()
            if not targets:
                return None

        last_cfg: EscalatorAnimConfig | None = None
        last_key: str | None = None
        for group, model in targets:
            ref = group if group is not None else model
            cur = get_anim_config(prj, ref)
            new_enabled = cur.enabled if enabled is None else bool(enabled)
            new_dir = cur.direction if direction is None else _normalize_direction(direction)
            new_speed = cur.speed if speed is None else float(speed)
            cfg = EscalatorAnimConfig(enabled=new_enabled, direction=new_dir, speed=new_speed)
            set_anim_config(prj, ref, cfg)
            last_cfg = cfg
            last_key = escalator_design_key(prj, model)

        self.sync_escalator_animations()

        if last_cfg is not None:
            state = "on" if last_cfg.enabled else "off"
            if len(targets) == 1:
                name = _design_display_name(last_key)
                dir_label = _dir_display_name(last_key, last_cfg.direction)
                self._esc_notify(f"{name} animation {state} ({dir_label}, {last_cfg.speed:.2f} m/s)")
            else:
                self._esc_notify(
                    f"Escalator animation {state} on {len(targets)} escalators ({last_cfg.speed:.2f} m/s)"
                )

        return last_cfg

    def toggle_escalator_animation(self, target=None, enabled: bool | None = None) -> bool:
        """Toggle (or explicitly enable/disable) animation on *target*, selected
        escalators, or all escalators in the project. Returns the new enabled state."""
        prj = getattr(self, "project", None)
        if prj is None:
            return False

        if target is not None:
            group, model = self._esc_resolve(target)
            if model is None:
                self._esc_notify("Select an escalator or travelator first.")
                return False
            targets = [(group, model)]
        else:
            targets = self._esc_selected_targets()
            if not targets:
                self._esc_notify("No escalator or travelator in this project.")
                return False

        if enabled is None:
            configs = [get_anim_config(prj, g if g is not None else m) for g, m in targets]
            new_state = not any(c.enabled for c in configs)
        else:
            new_state = bool(enabled)

        for group, model in targets:
            ref = group if group is not None else model
            cur = get_anim_config(prj, ref)
            cfg = EscalatorAnimConfig(enabled=new_state, direction=cur.direction, speed=cur.speed)
            set_anim_config(prj, ref, cfg)

        self.sync_escalator_animations()

        n = len(targets)
        noun = "escalator" if n == 1 else "escalators"
        verb = "started" if new_state else "stopped"
        self._esc_notify(f"Escalator animation {verb} ({n} {noun})")
        return new_state

    def reverse_escalator_direction(self, target=None) -> int:
        """Flip travel direction ('up' <-> 'down') on *target*, selected escalators,
        or all escalators in the project. Returns the number updated."""
        prj = getattr(self, "project", None)
        if prj is None:
            return 0

        if target is not None:
            group, model = self._esc_resolve(target)
            targets = [(group, model)] if model is not None else []
        else:
            targets = self._esc_selected_targets()

        if not targets:
            self._esc_notify("No escalator or travelator to reverse.")
            return 0

        for group, model in targets:
            ref = group if group is not None else model
            cur = get_anim_config(prj, ref)
            new_dir = "down" if cur.direction == "up" else "up"
            cfg = EscalatorAnimConfig(enabled=cur.enabled, direction=new_dir, speed=cur.speed)
            set_anim_config(prj, ref, cfg)

        self.sync_escalator_animations()

        n = len(targets)
        noun = "escalator" if n == 1 else "escalators"
        self._esc_notify(f"Reversed escalator direction ({n} {noun})")
        return n


def escalator_anim_widget_for(win, target) -> QtWidgets.QFrame | None:
    """Build the Entity Info live animation control panel for *target*, or return
    None when *target* is not an escalator or travelator."""
    prj = getattr(win, "project", None)
    if prj is None or target is None:
        return None
    group, model = resolve_escalator(prj, target)
    if model is None:
        return None

    key = escalator_design_key(prj, model)
    ref = group if group is not None else model
    cfg = get_anim_config(prj, ref)

    panel = QtWidgets.QFrame()
    panel.setObjectName("EscalatorAnimPanel")
    lay = QtWidgets.QVBoxLayout(panel)
    lay.setContentsMargins(0, 2, 0, 6)
    lay.setSpacing(4)

    title = QtWidgets.QLabel(f"Animation · {_design_display_name(key)}")
    title.setObjectName("EscalatorAnimTitle")
    font = title.font()
    font.setBold(True)
    title.setFont(font)
    lay.addWidget(title)

    toggle = QtWidgets.QCheckBox("Animate steps")
    toggle.setObjectName("EscalatorAnimToggle")
    toggle.setChecked(cfg.enabled)
    toggle.setToolTip("Run live 3D step and handrail motion on this escalator")
    lay.addWidget(toggle)

    form = QtWidgets.QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setSpacing(4)

    dir_combo = QtWidgets.QComboBox()
    dir_combo.setObjectName("EscalatorAnimDir")
    _populate_dir_combo(dir_combo, key, cfg.direction)
    dir_combo.setToolTip("Travel direction of the steps and handrails")
    form.addRow("Direction", dir_combo)

    speed_spin = _SpeedSpinBox()
    speed_spin.setObjectName("EscalatorAnimSpeed")
    speed_spin.setValue(cfg.speed)
    speed_spin.setToolTip("Step speed along the incline (0.10 – 1.50 m/s)")
    form.addRow("Speed", speed_spin)

    lay.addLayout(form)

    btn_row = QtWidgets.QHBoxLayout()
    btn_row.setContentsMargins(0, 0, 0, 0)
    rev_btn = QtWidgets.QPushButton("Reverse")
    rev_btn.setObjectName("EscalatorAnimReverse")
    rev_btn.setToolTip("Flip travel direction immediately")
    btn_row.addWidget(rev_btn)
    btn_row.addStretch(1)
    lay.addLayout(btn_row)

    def _apply(**kwargs) -> None:
        if hasattr(win, "set_escalator_animation"):
            win.set_escalator_animation(model, **kwargs)
        else:
            cur = get_anim_config(prj, model)
            updated = EscalatorAnimConfig(
                enabled=cur.enabled if "enabled" not in kwargs else bool(kwargs["enabled"]),
                direction=cur.direction if "direction" not in kwargs else _normalize_direction(kwargs["direction"]),
                speed=cur.speed if "speed" not in kwargs else float(kwargs["speed"]),
            )
            set_anim_config(prj, model, updated)

    toggle.toggled.connect(lambda checked: _apply(enabled=bool(checked)))
    dir_combo.currentIndexChanged.connect(
        lambda _idx: _apply(direction=dir_combo.currentData() or "up")
    )
    speed_spin.valueChanged.connect(lambda val: _apply(speed=float(val)))

    def _on_reverse() -> None:
        cur_data = dir_combo.currentData() or "up"
        nxt = "down" if cur_data == "up" else "up"
        idx = dir_combo.findData(nxt)
        if idx >= 0:
            dir_combo.setCurrentIndex(idx)  # triggers currentIndexChanged -> _apply

    rev_btn.clicked.connect(_on_reverse)

    # Expose widgets for convenient direct inspection
    panel.toggle = toggle
    panel.direction = dir_combo
    panel.speed = speed_spin
    panel.reverse_btn = rev_btn
    return panel


class EscalatorPlaceOptions(QtWidgets.QFrame):
    """Compact pre-placement animation options for the Designs panel.

    Automatically hidden unless ``set_design_key(key)`` is called with a key
    in ``ESCALATOR_KEYS``.
    """

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("EscalatorPlaceOptions")
        self._design_key: str | None = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 4)
        lay.setSpacing(4)

        self.toggle = QtWidgets.QCheckBox("Animate when placed")
        self.toggle.setObjectName("EscalatorPlaceToggle")
        self.toggle.setChecked(False)
        self.toggle.setToolTip("Start live 3D step animation automatically as soon as this escalator is placed")
        self.toggle.toggled.connect(lambda *_: self.changed.emit())
        lay.addWidget(self.toggle)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)

        self.direction = QtWidgets.QComboBox()
        self.direction.setObjectName("EscalatorPlaceDir")
        _populate_dir_combo(self.direction, "escalator", "up")
        self.direction.currentIndexChanged.connect(lambda *_: self.changed.emit())
        form.addRow("Direction", self.direction)

        self.speed = _SpeedSpinBox()
        self.speed.setObjectName("EscalatorPlaceSpeed")
        self.speed.setValue(SPEED_DEFAULT)
        self.speed.valueChanged.connect(lambda *_: self.changed.emit())
        form.addRow("Speed", self.speed)

        lay.addLayout(form)
        self.hide()

    def set_design_key(self, key: str | None) -> None:
        self._design_key = key
        if is_escalator_key(key):
            _populate_dir_combo(self.direction, key)
            self.show()
        else:
            self.hide()

    def config(self) -> EscalatorAnimConfig:
        return EscalatorAnimConfig(
            enabled=self.toggle.isChecked(),
            direction=self.direction.currentData() or "up",
            speed=float(self.speed.value()),
        )
