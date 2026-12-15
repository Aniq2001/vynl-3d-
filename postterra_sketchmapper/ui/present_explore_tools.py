"""Game-style first-person Walk & Fly exploration HUD and MainWindow mixin for Present mode.

Provides:
- :class:`ExploreHud`: sleek frosted-glass floating HUD card registered under ``PresentOverlay``
  at ``top_left`` (directly below the title card) with Walk/Fly switch, speed presets, live
  telemetry readout, compact game controls legend, and Exit button.
- :class:`PresentExploreTools`: ``MainWindow`` mixin managing 60 fps WASD + mouse-look
  exploration, VTK camera sync, ground-following in Walk mode, and VTK key-shortcut isolation.
"""
from __future__ import annotations

import math
import time
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..present_explore import (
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
from . import theme as th
from .widgets import Segmented

_EMERALD = "#10b981"
_EMERALD_HOVER = "#059669"
_EMERALD_TEXT = "#ffffff"
_SKY = "#0284c7"
_SKY_HOVER = "#0369a1"
_SKY_TEXT = "#ffffff"
_ROSE_BG_DARK = "rgba(239, 68, 68, 38)"
_ROSE_BD_DARK = "rgba(248, 113, 113, 120)"
_ROSE_FG_DARK = "#fca5a5"
_ROSE_BG_LIGHT = "rgba(239, 68, 68, 22)"
_ROSE_BD_LIGHT = "rgba(220, 38, 38, 90)"
_ROSE_FG_LIGHT = "#b91c1c"

_EXPLORE_MOVEMENT_KEYS = frozenset({
    Qt.Key_W,
    Qt.Key_A,
    Qt.Key_S,
    Qt.Key_D,
    Qt.Key_Up,
    Qt.Key_Down,
    Qt.Key_Left,
    Qt.Key_Right,
    Qt.Key_Space,
    Qt.Key_E,
    Qt.Key_Q,
    Qt.Key_C,
    Qt.Key_Shift,
    Qt.Key_Control,
})
_EXPLORE_ACTION_KEYS = frozenset({Qt.Key_F})
# VTK's interactor style binds W (wireframe), S (surface), E/Q (exit/quit),
# F (fly-to), R (reset camera), C/A (camera/actor), P (pick), L (light).
# Swallowing these while exploring stops VTK from switching models to wireframe or quitting.
_VTK_BLOCKED_KEYS = frozenset({
    Qt.Key_W,
    Qt.Key_S,
    Qt.Key_E,
    Qt.Key_Q,
    Qt.Key_F,
    Qt.Key_R,
    Qt.Key_C,
    Qt.Key_A,
    Qt.Key_P,
    Qt.Key_L,
})
_EXPLORE_SWALLOWED_KEYS = _EXPLORE_MOVEMENT_KEYS | _EXPLORE_ACTION_KEYS | _VTK_BLOCKED_KEYS


def _is_dark(p: dict) -> bool:
    return th.qcolor(p["backdrop"]).lightness() <= 128


def _nearest_speed_preset(speed: float) -> str:
    spd = float(speed)
    return min(SPEED_PRESETS, key=lambda item: abs(spd - float(item[1])))[0]


def _is_text_input_focused(win: Any, target: Any = None) -> bool:
    """Return True when the user is typing in the Present title editor or any text input."""
    ov = getattr(win, "present_overlay", None)
    tc = getattr(ov, "title_card", None) if ov is not None else None
    if tc is not None and hasattr(tc, "is_editing") and tc.is_editing():
        return True
    text_types = (
        QtWidgets.QLineEdit,
        QtWidgets.QTextEdit,
        QtWidgets.QPlainTextEdit,
        QtWidgets.QAbstractSpinBox,
    )
    if isinstance(target, text_types):
        return True
    focus = QtWidgets.QApplication.focusWidget()
    return isinstance(focus, text_types)


def _event_pos(e: Any) -> QtCore.QPointF:
    if hasattr(e, "position"):
        return QtCore.QPointF(e.position())
    if hasattr(e, "localPos"):
        return QtCore.QPointF(e.localPos())
    return QtCore.QPointF(e.pos())


class ExploreHud(QtWidgets.QFrame):
    """Frosted-glass floating HUD shown during Present Explore mode (Walk / Fly)."""

    modeChanged = QtCore.Signal(str)
    speedChanged = QtCore.Signal(float)
    solidToggled = QtCore.Signal(bool)
    exitClicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("ExploreHud")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._palette: dict = th.palette("light")
        self._mode: str = "walk"
        self._speed: float = float(SPEED_PRESETS[1][1]) if len(SPEED_PRESETS) > 1 else 5.5
        self._altitude: float = float(EYE_HEIGHT_M)
        self._ground_z: float | None = 0.0
        self._solid: bool = True
        self._riding: bool = False
        self._active_preset: str = _nearest_speed_preset(self._speed)
        self._last_stats_text: str = ""

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 9, 12, 9)
        root.setSpacing(6)

        row_top = QtWidgets.QHBoxLayout()
        row_top.setContentsMargins(0, 0, 0, 0)
        row_top.setSpacing(6)

        self.mode_switch = Segmented(["Walk", "Fly"], self)
        self.mode_switch.setObjectName("ExploreModeSwitch")
        self.mode_switch.setToolTip("Switch between eye-level Walk mode and free 3D Fly mode (F)")
        self.mode_switch.changed.connect(self._on_mode_index)
        row_top.addWidget(self.mode_switch)

        self.solid_btn = QtWidgets.QToolButton(self)
        self.solid_btn.setText("Solid")
        self.solid_btn.setObjectName("ExploreSolidBtn")
        self.solid_btn.setCheckable(True)
        self.solid_btn.setChecked(True)
        self.solid_btn.setCursor(Qt.PointingHandCursor)
        self.solid_btn.setToolTip(
            "Stand and walk on buildings, stairs, escalators and roofs; collide with walls"
        )
        self.solid_btn.toggled.connect(self._on_solid_toggled)
        row_top.addWidget(self.solid_btn)

        self.speed_btns: dict[str, QtWidgets.QToolButton] = {}
        for name, spd in SPEED_PRESETS:
            btn = QtWidgets.QToolButton(self)
            btn.setText(name)
            btn.setObjectName(f"ExploreSpeed_{name}")
            btn.setProperty("exploreSpeedPill", True)
            btn.setProperty("activePreset", False)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"{name} speed ({float(spd):.1f} m/s)")
            btn.clicked.connect(lambda _checked=False, s=float(spd): self._on_speed_clicked(s))
            self.speed_btns[name] = btn
            row_top.addWidget(btn)

        row_top.addStretch(1)

        self.exit_btn = QtWidgets.QToolButton(self)
        self.exit_btn.setText("Exit")
        self.exit_btn.setObjectName("ExploreExitBtn")
        self.exit_btn.setCursor(Qt.PointingHandCursor)
        self.exit_btn.setToolTip("Exit Explore mode (Esc)")
        self.exit_btn.clicked.connect(self.exitClicked.emit)
        row_top.addWidget(self.exit_btn)

        root.addLayout(row_top)

        self.stats_label = QtWidgets.QLabel(self)
        self.stats_label.setObjectName("ExploreStats")
        self.stats_label.setTextFormat(Qt.PlainText)
        root.addWidget(self.stats_label)

        self.keys_label = QtWidgets.QLabel(
            "WASD / Arrows: Move · Drag: Look · Shift: Sprint · Space/E & Q/C: Up/Down · "
            "F: Walk/Fly · Scroll: Speed · Esc: Exit",
            self,
        )
        self.keys_label.setObjectName("ExploreKeys")
        self.keys_label.setTextFormat(Qt.PlainText)
        self.keys_label.setWordWrap(True)
        self.keys_label.setMaximumWidth(480)
        root.addWidget(self.keys_label)

        self.set_stats(
            self._mode,
            self._speed,
            self._altitude,
            floor_z=self._ground_z,
            solid=self._solid,
            riding=self._riding,
        )
        self.apply_palette(self._palette)

    def _on_mode_index(self, idx: int) -> None:
        if 0 <= idx < len(MODES):
            self.modeChanged.emit(MODES[idx])

    def _on_speed_clicked(self, speed: float) -> None:
        self.speedChanged.emit(float(speed))

    def _on_solid_toggled(self, on: bool) -> None:
        self._solid = bool(on)
        self.solidToggled.emit(self._solid)

    def set_solid(self, on: bool) -> None:
        """Update the Solid collision toggle button without emitting ``solidToggled``."""
        val = bool(on)
        self._solid = val
        if self.solid_btn.isChecked() != val:
            self.solid_btn.blockSignals(True)
            self.solid_btn.setChecked(val)
            self.solid_btn.blockSignals(False)

    def set_stats(
        self,
        mode: str,
        speed: float,
        eye_z: float,
        *,
        floor_z: float | None = None,
        solid: bool = True,
        riding: bool = False,
    ) -> None:
        """Update mode switch, Solid toggle, active speed pill, and live telemetry readout."""
        m = mode if mode in MODES else "walk"
        spd = max(float(SPEED_MIN), min(float(SPEED_MAX), float(speed)))
        alt = float(eye_z)
        fz = (alt - float(EYE_HEIGHT_M)) if floor_z is None else float(floor_z)
        if abs(alt) < 0.05:
            alt = 0.0
        if abs(fz) < 0.05:
            fz = 0.0
        sol = bool(solid)
        ride = bool(riding) and m == "walk" and sol

        self._mode = m
        self._speed = spd
        self._altitude = alt
        self._ground_z = fz
        self._solid = sol
        self._riding = ride

        target_idx = MODES.index(m)
        if self.mode_switch.index() != target_idx:
            self.mode_switch.blockSignals(True)
            self.mode_switch.set_index(target_idx)
            self.mode_switch.blockSignals(False)

        if self.solid_btn.isChecked() != sol:
            self.solid_btn.blockSignals(True)
            self.solid_btn.setChecked(sol)
            self.solid_btn.blockSignals(False)

        if m == "walk":
            if ride:
                text = f"Walk · Riding Escalator · Floor {fz:.1f} m"
            elif sol:
                text = f"Walk · Solid · {spd:.1f} m/s · Floor {fz:.1f} m"
            else:
                text = f"Walk · Noclip · {spd:.1f} m/s · Floor {fz:.1f} m"
        else:
            text = f"Fly · {spd:.1f} m/s · Alt {alt:.1f} m"
        if text != self._last_stats_text:
            self._last_stats_text = text
            self.stats_label.setText(text)

        nearest = _nearest_speed_preset(spd)
        if nearest != self._active_preset:
            self._active_preset = nearest
            self._refresh_speed_styles()

    def set_state(
        self,
        mode: str,
        speed: float,
        altitude_m: float,
        *,
        ground_z: float | None = None,
        solid: bool | None = None,
        riding: bool = False,
    ) -> None:
        """Backwards-compatible alias for :meth:`set_stats`."""
        self.set_stats(
            mode,
            speed,
            altitude_m,
            floor_z=ground_z,
            solid=self._solid if solid is None else bool(solid),
            riding=riding,
        )

    def retint(self, theme_name: str) -> None:
        self.apply_palette(th.palette(theme_name))

    def _refresh_speed_styles(self) -> None:
        p = self._palette
        dark = _is_dark(p)
        idle_bg = "rgba(255, 255, 255, 16)" if dark else "rgba(15, 23, 42, 10)"
        idle_bd = "rgba(255, 255, 255, 26)" if dark else "rgba(15, 23, 42, 22)"
        hover_bg = "rgba(255, 255, 255, 30)" if dark else p["glass_hover"]

        for name, btn in self.speed_btns.items():
            active = name == self._active_preset
            btn.setProperty("activePreset", active)
            if active:
                btn.setStyleSheet(
                    f"QToolButton {{"
                    f" color: {_EMERALD_TEXT}; background: {_EMERALD}; border: 1px solid {_EMERALD_HOVER};"
                    f" border-radius: 8px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
                    f"}}"
                    f"QToolButton:hover {{ background: {_EMERALD_HOVER}; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QToolButton {{"
                    f" color: {p['text']}; background: {idle_bg}; border: 1px solid {idle_bd};"
                    f" border-radius: 8px; padding: 3px 9px; font-size: 11px; font-weight: 500;"
                    f"}}"
                    f"QToolButton:hover {{ background: {hover_bg}; border-color: {p['accent']}; }}"
                )

    def apply_palette(self, p: dict) -> None:
        """Tint the floating HUD card to match PresentBar in light, dark, and high-contrast themes."""
        self._palette = p
        dark = _is_dark(p)
        card_bg = "rgba(16, 22, 34, 214)" if dark else "rgba(255, 255, 255, 218)"
        card_bd = "rgba(255, 255, 255, 36)" if dark else "rgba(15, 23, 42, 24)"
        exit_bg = _ROSE_BG_DARK if dark else _ROSE_BG_LIGHT
        exit_bd = _ROSE_BD_DARK if dark else _ROSE_BD_LIGHT
        exit_fg = _ROSE_FG_DARK if dark else _ROSE_FG_LIGHT
        exit_hover = "rgba(239, 68, 68, 72)" if dark else "rgba(239, 68, 68, 42)"
        stats_col = "#6ee7b7" if dark else "#047857"
        idle_bg = "rgba(255, 255, 255, 16)" if dark else "rgba(15, 23, 42, 10)"
        idle_bd = "rgba(255, 255, 255, 26)" if dark else "rgba(15, 23, 42, 22)"
        hover_bg = "rgba(255, 255, 255, 30)" if dark else p["glass_hover"]

        self.setStyleSheet(
            f"QFrame#ExploreHud {{"
            f" background: {card_bg}; border: 1px solid {card_bd}; border-radius: 16px;"
            f"}}"
            f"QLabel#ExploreStats {{"
            f" color: {stats_col}; font-size: 12px; font-weight: 700;"
            f"}}"
            f"QLabel#ExploreKeys {{"
            f" color: {p['muted']}; font-size: 10.5px; font-weight: 500;"
            f"}}"
            f"QToolButton#ExploreSolidBtn {{"
            f" color: {p['text']}; background: {idle_bg}; border: 1px solid {idle_bd};"
            f" border-radius: 8px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            f"}}"
            f"QToolButton#ExploreSolidBtn:hover {{ background: {hover_bg}; border-color: {p['accent']}; }}"
            f"QToolButton#ExploreSolidBtn:checked {{"
            f" color: {_SKY_TEXT}; background: {_SKY}; border: 1px solid {_SKY_HOVER};"
            f" font-weight: 700;"
            f"}}"
            f"QToolButton#ExploreSolidBtn:checked:hover {{ background: {_SKY_HOVER}; }}"
            f"QToolButton#ExploreExitBtn {{"
            f" color: {exit_fg}; background: {exit_bg}; border: 1px solid {exit_bd};"
            f" border-radius: 8px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            f"}}"
            f"QToolButton#ExploreExitBtn:hover {{ background: {exit_hover}; }}"
        )
        self._refresh_speed_styles()


class _ExploreEventFilter(QtCore.QObject):
    """Event filter driving WASD / Arrow movement, mouse-drag look, wheel speed, and VTK key isolation."""

    def __init__(self, win: Any):
        super().__init__(win)
        self._win = win

    def eventFilter(self, obj: QtCore.QObject, e: QtCore.QEvent) -> bool:
        win = self._win
        if not getattr(win, "_explore_active", False):
            return False

        etype = e.type()
        interactor = getattr(getattr(win, "plotter", None), "interactor", None)

        # Clear held keys on window deactivation or focus loss so movement never sticks
        if etype in (QtCore.QEvent.FocusOut, QtCore.QEvent.WindowDeactivate):
            if obj is win or obj is interactor:
                win._explore_clear_inputs()
            return False

        # Mouse drag-to-look & scroll-to-speed on the 3D interactor only (HUD/bar clicks work normally)
        if obj is interactor:
            if etype == QtCore.QEvent.MouseButtonPress:
                btn = e.button()
                if btn in (Qt.LeftButton, Qt.RightButton):
                    win._explore_dragging = True
                    win._explore_last_pos = _event_pos(e)
                    try:
                        interactor.setFocus()
                        interactor.setCursor(Qt.ClosedHandCursor)
                    except Exception:
                        pass
                    e.accept()
                    return True
                return False

            if etype == QtCore.QEvent.MouseButtonDblClick:
                if e.button() in (Qt.LeftButton, Qt.RightButton):
                    e.accept()
                    return True
                return False

            if etype == QtCore.QEvent.MouseMove:
                if win._explore_dragging and win._explore_cam is not None:
                    pos = _event_pos(e)
                    last = win._explore_last_pos
                    win._explore_last_pos = pos
                    if last is not None:
                        dx = float(pos.x() - last.x())
                        dy = float(pos.y() - last.y())
                        if dx != 0.0 or dy != 0.0:
                            win._explore_cam.look_delta(dx, dy)
                            win._explore_apply_camera(render=True)
                    e.accept()
                    return True
                return False

            if etype == QtCore.QEvent.MouseButtonRelease:
                if win._explore_dragging and e.button() in (Qt.LeftButton, Qt.RightButton):
                    win._explore_dragging = False
                    win._explore_last_pos = None
                    try:
                        interactor.unsetCursor()
                    except Exception:
                        pass
                    e.accept()
                    return True
                return False

            if etype == QtCore.QEvent.Wheel:
                if win._explore_cam is not None:
                    delta = e.angleDelta().y()
                    if delta == 0:
                        delta = e.pixelDelta().y()
                    if delta != 0:
                        factor = 1.18 if delta > 0 else (1.0 / 1.18)
                        win._explore_cam.adjust_speed(factor)
                        win._explore_sync_hud()
                e.accept()
                return True

        # Clear drag state if button released outside the interactor
        if etype == QtCore.QEvent.MouseButtonRelease and win._explore_dragging:
            if e.button() in (Qt.LeftButton, Qt.RightButton):
                win._explore_dragging = False
                win._explore_last_pos = None
                if interactor is not None:
                    try:
                        interactor.unsetCursor()
                    except Exception:
                        pass
            return False

        # Keyboard events: scoped to our MainWindow and disabled while editing title/text
        if etype in (
            QtCore.QEvent.ShortcutOverride,
            QtCore.QEvent.KeyPress,
            QtCore.QEvent.KeyRelease,
        ):
            if not isinstance(obj, QtWidgets.QWidget) or obj.window() is not win:
                return False
            if _is_text_input_focused(win, obj):
                win._explore_keys.clear()
                return False

            key = int(e.key())

            # Let MainWindow's Esc shortcut (present_esc_act) run via ShortcutOverride,
            # but handle raw KeyPress Escape on the interactor as a safe fallback.
            if key == Qt.Key_Escape:
                if etype == QtCore.QEvent.KeyPress and not e.isAutoRepeat():
                    win.stop_present_explore()
                    e.accept()
                    return True
                return False

            if key not in _EXPLORE_SWALLOWED_KEYS:
                return False

            # Consume ShortcutOverride so neither Qt actions nor VTK intercept W/S/E/Q/F/R/etc.
            if etype == QtCore.QEvent.ShortcutOverride:
                e.accept()
                return True

            if etype == QtCore.QEvent.KeyPress:
                if key == Qt.Key_F:
                    if not e.isAutoRepeat() and win._explore_cam is not None:
                        next_mode = "fly" if win._explore_cam.mode == "walk" else "walk"
                        win.set_explore_mode(next_mode)
                    e.accept()
                    return True

                if key in _EXPLORE_MOVEMENT_KEYS:
                    win._explore_keys.add(key)
                    if key == Qt.Key_Space and not e.isAutoRepeat():
                        win._explore_jump_queued = True
                # Always accept & consume all movement + VTK-blocked keys (W, S, E, Q, R, ...)
                e.accept()
                return True

            if etype == QtCore.QEvent.KeyRelease:
                if not e.isAutoRepeat():
                    win._explore_keys.discard(key)
                e.accept()
                return True

        return False


class PresentExploreTools:
    """MainWindow mixin powering game-style first-person Walk & Fly exploration in Present mode."""

    def _explore_init(self) -> None:
        """Create the floating ExploreHud, 60 fps movement timer, and signal wiring."""
        self._explore_active: bool = False
        self._explore_cam: ExploreCamera | None = None
        self._explore_solid: bool = True
        self._explore_collider: SceneCollider | None = None
        self._explore_riding: bool = False
        self._explore_keys: set[int] = set()
        self._explore_jump_queued: bool = False
        self._explore_dragging: bool = False
        self._explore_last_pos: QtCore.QPointF | None = None
        self._explore_last_t: float | None = None
        self._explore_prev_cam: tuple | None = None
        self._explore_filter: _ExploreEventFilter | None = None

        self._explore_timer = QtCore.QTimer(self)
        self._explore_timer.setInterval(16)  # ~60 fps
        self._explore_timer.timeout.connect(self._explore_tick)

        ov = getattr(self, "present_overlay", None)
        self.explore_hud = ExploreHud(ov)
        self.explore_hud.hide()
        self.explore_hud.retint(getattr(self, "theme_name", "light"))

        if ov is not None:
            if hasattr(ov, "register_floating_widget"):
                ov.register_floating_widget(self.explore_hud, "top_left")
            if hasattr(ov, "exploreToggled"):
                ov.exploreToggled.connect(self._on_explore_toggled)

        if hasattr(self, "glass") and self.glass is not None:
            try:
                self.glass.attach(self.explore_hud, 16)
            except Exception:
                pass

        self.explore_hud.modeChanged.connect(self.set_explore_mode)
        self.explore_hud.speedChanged.connect(self.set_explore_speed)
        self.explore_hud.solidToggled.connect(self.set_explore_solid)
        self.explore_hud.exitClicked.connect(self.stop_present_explore)

    def _on_explore_toggled(self, on: bool) -> None:
        if on:
            if not self.is_exploring:
                self.start_present_explore()
        else:
            if self.is_exploring:
                self.stop_present_explore()

    @property
    def is_exploring(self) -> bool:
        return bool(getattr(self, "_explore_active", False))

    def _explore_clear_inputs(self) -> None:
        self._explore_keys.clear()
        self._explore_jump_queued = False
        self._explore_dragging = False
        self._explore_last_pos = None
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            try:
                interactor.unsetCursor()
            except Exception:
                pass

    def _install_explore_filter(self) -> None:
        if self._explore_filter is None:
            self._explore_filter = _ExploreEventFilter(self)
        flt = self._explore_filter
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(flt)
            app.installEventFilter(flt)
        self.removeEventFilter(flt)
        self.installEventFilter(flt)
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            interactor.removeEventFilter(flt)
            interactor.installEventFilter(flt)

    def _remove_explore_filter(self) -> None:
        flt = getattr(self, "_explore_filter", None)
        if flt is None:
            return
        app = QtWidgets.QApplication.instance()
        if app is not None:
            try:
                app.removeEventFilter(flt)
            except RuntimeError:
                pass
        try:
            self.removeEventFilter(flt)
        except RuntimeError:
            pass
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            try:
                interactor.removeEventFilter(flt)
            except RuntimeError:
                pass

    def rebuild_explore_collider(self) -> SceneCollider:
        """Build and cache a solid :class:`SceneCollider` for visible buildings and 3D models."""
        self._explore_collider = SceneCollider(
            self.project,
            hidden_buildings=getattr(self, "hidden_ids", ()),
            hidden_models=getattr(self, "hidden_models", ()),
        )
        return self._explore_collider

    def set_explore_solid(self, on: bool) -> None:
        """Enable or disable solid surface/wall collision and escalator riding in Walk mode."""
        val = bool(on)
        self._explore_solid = val
        if not val:
            self._explore_riding = False
        elif self.is_exploring and getattr(self, "_explore_collider", None) is None:
            self.rebuild_explore_collider()
        hud = getattr(self, "explore_hud", None)
        if hud is not None:
            hud.set_solid(val)
        self._explore_sync_hud()
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            try:
                interactor.setFocus()
            except Exception:
                pass

    def _explore_ground_z(self, x: float, y: float, cur_eye_z: float) -> float:
        try:
            return float(sample_ground_z(self.project, float(x), float(y), float(cur_eye_z)))
        except Exception:
            return 0.0

    def _explore_sync_hud(self) -> None:
        hud = getattr(self, "explore_hud", None)
        cam = getattr(self, "_explore_cam", None)
        if hud is None or cam is None:
            return
        z = float(cam.pos[2])
        floor_z = z - float(cam.eye_height)
        solid = bool(getattr(self, "_explore_solid", True))
        riding = bool(getattr(self, "_explore_riding", False)) if (cam.mode == "walk" and solid) else False
        hud.set_stats(
            cam.mode,
            cam.speed,
            z,
            floor_z=floor_z,
            solid=solid,
            riding=riding,
        )

    def _explore_apply_camera(self, *, render: bool = True) -> None:
        cam_state = getattr(self, "_explore_cam", None)
        if cam_state is None:
            return
        try:
            ren = self.main_view.renderer
            cam = ren.GetActiveCamera()
            pos = cam_state.pos
            focal = cam_state.focal_point(10.0)
            cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
            cam.SetFocalPoint(float(focal[0]), float(focal[1]), float(focal[2]))
            cam.SetViewUp(0.0, 0.0, 1.0)
            ren.ResetCameraClippingRange()
            near, far = cam.GetClippingRange()
            safe_near = max(0.05, min(float(near), 0.15))
            safe_far = max(float(far), safe_near + 200.0)
            cam.SetClippingRange(safe_near, safe_far)
            if render and getattr(self, "plotter", None) is not None:
                self.plotter.render()
        except Exception:
            pass

    def start_present_explore(self, mode: str = "walk") -> bool:
        """Enter first-person Walk or Fly exploration in Present mode."""
        m = str(mode or "walk").strip().lower()
        if m not in MODES:
            m = "walk"

        if not getattr(self, "is_presenting", False):
            if hasattr(self, "enter_present"):
                self.enter_present()
        if not getattr(self, "is_presenting", False):
            return False

        # Stop Turn around and showcase fly-to animations so nothing fights the explorer camera
        if hasattr(self, "_set_turning"):
            self._set_turning(False)
        ov = getattr(self, "present_overlay", None)
        if ov is not None and hasattr(ov, "set_turning"):
            ov.set_turning(False)
        fly_timer = getattr(self, "_sc_fly_timer", None)
        if fly_timer is not None and fly_timer.isActive():
            fly_timer.stop()
        if hasattr(self, "_sc_fly_state"):
            self._sc_fly_state = None

        cur_pos = None
        cur_focal = None
        try:
            ren = self.main_view.renderer
            cam = ren.GetActiveCamera()
            cur_pos = tuple(float(v) for v in cam.GetPosition())
            cur_focal = tuple(float(v) for v in cam.GetFocalPoint())
            if not self._explore_active:
                self._explore_prev_cam = (
                    cur_pos,
                    cur_focal,
                    tuple(float(v) for v in cam.GetViewUp()),
                    float(cam.GetViewAngle()),
                    bool(cam.GetParallelProjection()),
                    float(cam.GetParallelScale()),
                )
            cam.SetParallelProjection(False)
            cam.SetViewAngle(62.0)
        except Exception:
            pass

        collider = self.rebuild_explore_collider()
        self._explore_riding = False

        self._explore_cam = scene_spawn(
            self.project,
            mode=m,
            current_pos=cur_pos,
            current_focal=cur_focal,
        )
        if m == "walk" and getattr(self, "_explore_solid", True) and collider is not None:
            try:
                px = float(self._explore_cam.pos[0])
                py = float(self._explore_cam.pos[1])
                foot_z = float(self._explore_cam.pos[2]) - float(self._explore_cam.eye_height)
                gz = float(collider.ground_z(px, py, foot_z))
                if math.isfinite(gz):
                    self._explore_cam.pos[2] = gz + float(self._explore_cam.eye_height)
                    self._explore_cam.on_ground = True
                    self._explore_cam.vz_jump = 0.0
            except Exception:
                pass

        self._explore_clear_inputs()
        self._explore_last_t = time.monotonic()
        self._explore_active = True

        self._install_explore_filter()
        self._explore_sync_hud()

        if getattr(self, "explore_hud", None) is not None:
            self.explore_hud.show()
            self.explore_hud.raise_()
        if ov is not None:
            if hasattr(ov, "set_exploring"):
                ov.set_exploring(True)
            if hasattr(ov, "relayout"):
                ov.relayout()

        self._explore_apply_camera(render=True)
        self._explore_timer.start()

        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            try:
                interactor.setFocus()
            except Exception:
                pass
        return True

    def stop_present_explore(self, *, restore_camera: bool = False) -> None:
        """Exit Explore mode cleanly, restoring VTK orbit interaction and hiding the Explore HUD."""
        timer = getattr(self, "_explore_timer", None)
        if timer is not None:
            timer.stop()
        self._remove_explore_filter()
        self._explore_clear_inputs()
        self._explore_last_t = None
        self._explore_active = False
        self._explore_collider = None
        self._explore_riding = False

        hud = getattr(self, "explore_hud", None)
        if hud is not None:
            hud.hide()

        ov = getattr(self, "present_overlay", None)
        if ov is not None:
            if hasattr(ov, "set_exploring"):
                ov.set_exploring(False)
            if hasattr(ov, "relayout"):
                ov.relayout()

        prev = getattr(self, "_explore_prev_cam", None)
        self._explore_prev_cam = None
        if restore_camera and prev is not None:
            try:
                ren = self.main_view.renderer
                cam = ren.GetActiveCamera()
                pos, focal, up, angle, parallel, scale = prev
                cam.SetPosition(*pos)
                cam.SetFocalPoint(*focal)
                cam.SetViewUp(*up)
                cam.SetViewAngle(angle)
                cam.SetParallelProjection(parallel)
                cam.SetParallelScale(scale)
                ren.ResetCameraClippingRange()
                if getattr(self, "plotter", None) is not None:
                    self.plotter.render()
            except Exception:
                pass

    def set_explore_mode(self, mode: str) -> None:
        """Switch seamlessly between ``"walk"`` and ``"fly"`` exploration modes."""
        m = str(mode or "walk").strip().lower()
        if m not in MODES:
            return
        if self._explore_cam is None:
            if not self.is_exploring:
                self.start_present_explore(mode=m)
            return
        gz = None
        self._explore_riding = False
        if m == "walk":
            x, y, z = (
                float(self._explore_cam.pos[0]),
                float(self._explore_cam.pos[1]),
                float(self._explore_cam.pos[2]),
            )
            if getattr(self, "_explore_solid", True):
                collider = getattr(self, "_explore_collider", None)
                if collider is None:
                    collider = self.rebuild_explore_collider()
                try:
                    sampled = float(collider.surface_below(x, y, z - 0.2))
                    if math.isfinite(sampled):
                        gz = sampled
                except Exception:
                    gz = self._explore_ground_z(x, y, z)
            else:
                gz = self._explore_ground_z(x, y, z)
        self._explore_cam.set_mode(m, ground_z=gz)
        self._explore_apply_camera(render=True)
        self._explore_sync_hud()
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            try:
                interactor.setFocus()
            except Exception:
                pass

    def set_explore_speed(self, speed: float) -> None:
        """Set exploration movement speed in m/s (clamped to ``[SPEED_MIN, SPEED_MAX]``)."""
        val = max(float(SPEED_MIN), min(float(SPEED_MAX), float(speed)))
        if self._explore_cam is not None:
            self._explore_cam.speed = val
        self._explore_sync_hud()
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            try:
                interactor.setFocus()
            except Exception:
                pass

    def step_present_explore(self, dt: float = 0.05, inp: ExploreInput | None = None) -> bool:
        """Advance exploration physics by *dt* seconds, updating the VTK camera and HUD."""
        if not self.is_exploring or self._explore_cam is None:
            return False

        if inp is None:
            keys = self._explore_keys
            fwd = (1.0 if (Qt.Key_W in keys or Qt.Key_Up in keys) else 0.0) - (
                1.0 if (Qt.Key_S in keys or Qt.Key_Down in keys) else 0.0
            )
            right = (1.0 if (Qt.Key_D in keys or Qt.Key_Right in keys) else 0.0) - (
                1.0 if (Qt.Key_A in keys or Qt.Key_Left in keys) else 0.0
            )
            up = (1.0 if (Qt.Key_Space in keys or Qt.Key_E in keys) else 0.0) - (
                1.0 if (Qt.Key_Q in keys or Qt.Key_C in keys or Qt.Key_Control in keys) else 0.0
            )
            sprint = Qt.Key_Shift in keys
            jump = bool(self._explore_jump_queued or (Qt.Key_Space in keys))
            self._explore_jump_queued = False
            eff_inp = ExploreInput(forward=fwd, right=right, up=up, sprint=sprint, jump=jump)
        else:
            eff_inp = inp

        if getattr(self, "_explore_collider", None) is None:
            self.rebuild_explore_collider()

        cam = self._explore_cam
        prev_riding = bool(getattr(self, "_explore_riding", False))
        riding = False
        if cam.mode == "walk" and getattr(self, "_explore_solid", True):
            pos = cam.pos
            foot_z = float(pos[2]) - float(cam.eye_height)
            carry_vel = None
            try:
                carry_vel, riding = escalator_carry_velocity(
                    self.project, float(pos[0]), float(pos[1]), foot_z
                )
            except Exception:
                carry_vel, riding = None, False
            moved = bool(
                cam.step(
                    eff_inp,
                    dt,
                    collider=self._explore_collider,
                    carry_vel=carry_vel,
                )
            )
        else:
            moved = bool(cam.step(eff_inp, dt, ground_z_fn=self._explore_ground_z))

        self._explore_riding = bool(riding)
        if moved:
            self._explore_apply_camera(render=True)
            self._explore_sync_hud()
        elif self._explore_riding != prev_riding:
            self._explore_sync_hud()
        return moved

    def _explore_tick(self) -> None:
        if not self.is_exploring or not getattr(self, "is_presenting", False):
            self.stop_present_explore()
            return
        now = time.monotonic()
        dt = 0.016 if self._explore_last_t is None else max(0.001, min(0.05, now - self._explore_last_t))
        self._explore_last_t = now
        self.step_present_explore(dt=dt)

    def _explore_retint(self, theme_name: str) -> None:
        hud = getattr(self, "explore_hud", None)
        if hud is not None:
            hud.retint(theme_name)
