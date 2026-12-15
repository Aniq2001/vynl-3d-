"""Present mode's floating controls over the 3D view, for showing a design to a customer: the title card (top left),
the full-screen button (top right) and the bar (bottom centre) with Turn around, Before | Compare | After, the sun
time and Save picture. Everywhere else the mouse goes straight to the 3D view, so orbit and zoom work as usual."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..sky_lighting import TIME_PRESETS, sky_and_sun_for_time
from . import motion
from . import theme as th
from .widgets import Segmented, elide

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
MARGIN = 18  # px between the floating controls and the edge of the view

# Accent colours for the bar, sun pill, and time presets
_AMBER = "#f59e0b"
_AMBER_HOVER = "#fbbf24"
_AMBER_DARK_TEXT = "#0f172a"
_AMBER_LIGHT_TEXT = "#b45309"
_AMBER_DARK_LABEL = "#fcd34d"
_BLUE = "#2563eb"
_BLUE_TOP = "#3b82f6"
_BLUE_HOVER = "#1d4ed8"
_INDIGO = "#6366f1"
_INDIGO_LIGHT_TEXT = "#4338ca"
_INDIGO_DARK_LABEL = "#a5b4fc"
_EMERALD = "#10b981"
_EMERALD_HOVER = "#059669"
_EMERALD_BORDER = "#047857"
_EMERALD_TEXT = "#ffffff"

# 24h sky gradient: night -> dawn -> day -> golden hour -> dusk -> night
_SUN_GROOVE_GRAD = (
    "qlineargradient(x1:0, y1:0, x2:1, y2:0,"
    " stop:0.00 #1e293b,"
    " stop:0.22 #c96a42,"
    " stop:0.36 #38bdf8,"
    " stop:0.55 #bae6fd,"
    " stop:0.74 #fbbf24,"
    " stop:0.84 #ea580c,"
    " stop:0.93 #312e81,"
    " stop:1.00 #1e293b)"
)


_OFFSCREEN_FONTS_LOADED = False


def _ensure_offscreen_font(widget: QtWidgets.QWidget) -> None:
    """Load a crisp TrueType UI font when Qt runs offscreen without platform fonts."""
    global _OFFSCREEN_FONTS_LOADED
    app = QtWidgets.QApplication.instance()
    if app is None or app.platformName().lower() != "offscreen":
        return
    if not _OFFSCREEN_FONTS_LOADED:
        _OFFSCREEN_FONTS_LOADED = True
        for fpath in (
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(fpath).exists():
                QtGui.QFontDatabase.addApplicationFont(fpath)
    fams = QtGui.QFontDatabase.families()
    for preferred in ("Segoe UI", "Arial", "DejaVu Sans"):
        if preferred in fams:
            font = QtGui.QFont(preferred, 9)
            app.setFont(font)
            widget.setFont(font)
            break


def present_subtitle(day: _dt.date) -> str:
    """"Vinyl design · 3 December 2026" (English month names whatever the system language)."""
    return f"Vinyl design · {day.day} {MONTHS[day.month - 1]} {day.year}"


def quarter_time(q: int) -> str:
    """The sun slider counts quarter hours: 60 → "15:00"."""
    return f"{q // 4:02d}:{q % 4 * 15:02d}"


def _is_dark(p: dict) -> bool:
    return th.qcolor(p["backdrop"]).lightness() <= 128


def _nearest_time_preset(quarter: int) -> str:
    """Return the TIME_PRESETS label closest to *quarter* on the 24-hour clock."""
    q = int(quarter) % 96

    def _dist(preset_q: int) -> int:
        d = abs(q - (preset_q % 96))
        return min(d, 96 - d)

    return min(TIME_PRESETS, key=lambda item: _dist(item[1]))[0]


def _phase_accent(phase: str, dark: bool) -> tuple[str, str, str, str]:
    """Return (fill, border, text, handle_border) colours for a sky phase."""
    if phase in ("golden", "dawn"):
        if dark:
            return "rgba(245, 158, 11, 36)", "rgba(251, 191, 36, 130)", _AMBER_DARK_LABEL, _AMBER
        return "rgba(245, 158, 11, 28)", "rgba(217, 119, 6, 115)", _AMBER_LIGHT_TEXT, _AMBER
    if phase in ("dusk", "night"):
        if dark:
            return "rgba(99, 102, 241, 40)", "rgba(129, 140, 248, 120)", _INDIGO_DARK_LABEL, "#818cf8"
        return "rgba(99, 102, 241, 22)", "rgba(99, 102, 241, 95)", _INDIGO_LIGHT_TEXT, _INDIGO
    if dark:
        return "rgba(56, 189, 248, 32)", "rgba(56, 189, 248, 110)", "#7dd3fc", "#38bdf8"
    return "rgba(37, 99, 235, 20)", "rgba(37, 99, 235, 90)", "#1d4ed8", _BLUE


class TitleEditor(QtWidgets.QLineEdit):
    """The title's editor. Return and Esc are window shortcuts too (Finish polygon, Select tool): the editor takes
    them first, so Return keeps the new title and Esc cancels."""
    cancelled = QtCore.Signal()

    def event(self, e):
        if e.type() == QtCore.QEvent.ShortcutOverride and e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.cancelled.emit()
            return
        super().keyPressEvent(e)


class TitleCard(QtWidgets.QFrame):
    """The design's title in large type and the date line; double-click the title to change it."""
    titleEdited = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PresentTitle")
        self.setAttribute(Qt.WA_StyledBackground, True)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(16, 10, 18, 11)
        v.setSpacing(2)
        self.title = QtWidgets.QLabel()
        self.title.setObjectName("PresentTitleText")
        self.title.setToolTip("Double-click to change the title")
        self.editor = TitleEditor()
        self.editor.setObjectName("PresentTitleEdit")
        self.editor.setPlaceholderText("Title of the design")
        self.editor.editingFinished.connect(self._finish)
        self.editor.cancelled.connect(self.cancel_editing)
        self.editor.hide()
        self.subtitle = QtWidgets.QLabel()
        self.subtitle.setObjectName("PresentSubtitle")
        for w in (self.title, self.editor, self.subtitle):
            v.addWidget(w)
        self._editing = False
        self._full = ""  # the whole title (the label may show it shortened)
        self.apply_palette(th.palette("light"))

    def set_title(self, text: str) -> None:
        self._full = str(text)
        shown = elide(self._full, 40)
        self.title.setText(shown)
        tip = "Double-click to change the title"
        self.title.setToolTip(tip if shown == self._full else f"{self._full}\n{tip}")

    def set_subtitle(self, text: str) -> None:
        self.subtitle.setText(text)

    def is_editing(self) -> bool:
        return self._editing

    def start_editing(self) -> None:
        self._editing = True
        self.editor.setText(self._full)
        self.editor.setMinimumWidth(max(220, self.title.sizeHint().width() + 24))
        self.title.hide()
        self.editor.show()
        self.editor.setFocus()
        self.editor.selectAll()

    def cancel_editing(self) -> None:
        self._editing = False
        self.editor.hide()
        self.title.show()

    def _finish(self) -> None:
        if not self._editing:
            return
        text = self.editor.text().strip()
        self.cancel_editing()
        self.titleEdited.emit(text)  # empty: the window falls back to the file name

    def apply_palette(self, p: dict) -> None:
        dark = _is_dark(p)
        bg = "rgba(18, 24, 38, 206)" if dark else "rgba(255, 255, 255, 212)"
        border = "rgba(255, 255, 255, 36)" if dark else "rgba(15, 23, 42, 24)"
        edit_bg = "rgba(12, 16, 26, 220)" if dark else "rgba(248, 250, 252, 240)"
        self.setStyleSheet(
            f"QFrame#PresentTitle {{"
            f" background: {bg}; border: 1px solid {border}; border-radius: 16px;"
            f"}}"
            f"QLabel#PresentTitleText {{ color: {p['text']}; font-size: 18px; font-weight: 700; }}"
            f"QLabel#PresentSubtitle {{ color: {p['muted']}; font-size: 11px; font-weight: 500; }}"
            f"QLineEdit#PresentTitleEdit {{"
            f" color: {p['text']}; background: {edit_bg}; border: 1px solid {p['accent']};"
            f" border-radius: 8px; padding: 3px 8px; font-size: 16px; font-weight: 600;"
            f"}}"
        )

    def mouseDoubleClickEvent(self, e):
        if not self._editing:
            self.start_editing()
        e.accept()


LOOKS = ("before", "compare", "after")
LOOK_LABELS = ("Before", "Compare", "After")


class PresentBar(QtWidgets.QFrame):
    """Two-row floating bar: Turn around · Before | Compare | After · Tour · Save picture on top,
    and Play/Pause · 24h sun timeline · time/phase pill · Morning / Noon / Sunset / Night presets below."""

    def __init__(self, sun_range=(16, 80), parent=None):
        super().__init__(parent)
        self.setObjectName("PresentBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        _ensure_offscreen_font(self)
        self._palette: dict = th.palette("light")
        self._active_preset: str = ""
        self._phase: str = "day"

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(6)

        row_top = QtWidgets.QHBoxLayout()
        row_top.setContentsMargins(0, 0, 0, 0)
        row_top.setSpacing(6)

        self.turn_btn = QtWidgets.QToolButton(text="Turn around", checkable=True)
        self.turn_btn.setObjectName("PresentTurn")
        self.turn_btn.setToolTip("Slowly turn around the buildings")
        self.turn_btn.toggled.connect(self._sync_turn_icon)

        self.before_after = Segmented(list(LOOK_LABELS))
        self.before_after.setToolTip("Before: the buildings as they are, without stickers and materials · "
                                     "Compare: before on the left of a line you can drag, after on the right")
        self.before_after.set_index(LOOKS.index("after"))

        self.tour_btn = QtWidgets.QToolButton(text="Tour")
        self.tour_btn.setObjectName("PresentTour")
        self.tour_btn.setToolTip("Fly to the next building and open its property card")

        self.explore_btn = QtWidgets.QToolButton(text="Explore", checkable=True)
        self.explore_btn.setObjectName("PresentExplore")
        self.explore_btn.setToolTip("Walk or fly around the map and models like a game (WASD + Mouse drag)")
        self.explore_btn.toggled.connect(self._sync_explore_icon)

        self.save_btn = QtWidgets.QToolButton(text="Save picture")
        self.save_btn.setObjectName("PresentSave")
        self.save_btn.setToolTip("Save the 3D view as a PNG picture (without these controls)")

        for b in (self.turn_btn, self.tour_btn, self.explore_btn, self.save_btn):
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setCursor(Qt.PointingHandCursor)
            b.setIconSize(QtCore.QSize(15, 15))

        row_top.addWidget(self.turn_btn)
        row_top.addWidget(self.before_after)
        row_top.addWidget(self.tour_btn)
        row_top.addWidget(self.explore_btn)
        row_top.addStretch(1)
        row_top.addWidget(self.save_btn)
        root.addLayout(row_top)

        self._divider = QtWidgets.QFrame(self)
        self._divider.setObjectName("PresentDivider")
        self._divider.setFixedHeight(1)
        root.addWidget(self._divider)

        row_sun = QtWidgets.QHBoxLayout()
        row_sun.setContentsMargins(0, 0, 0, 0)
        row_sun.setSpacing(7)

        self.sun_play_btn = QtWidgets.QToolButton(text="▶", checkable=True)
        self.sun_play_btn.setObjectName("PresentSunPlay")
        self.sun_play_btn.setToolTip("Play or pause the day–night sun timeline")
        self.sun_play_btn.setCursor(Qt.PointingHandCursor)
        self.sun_play_btn.setFixedSize(26, 26)
        self.sun_play_btn.toggled.connect(self._update_sun_play_glyph)

        self.sun_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.sun_slider.setObjectName("PresentSunSlider")
        self.sun_slider.setRange(*sun_range)
        self.sun_slider.setFixedWidth(156)
        self.sun_slider.setCursor(Qt.PointingHandCursor)
        self.sun_slider.setToolTip("Time of day: moves the sun, shadows and sky")

        self.sun_pill = QtWidgets.QFrame(self)
        self.sun_pill.setObjectName("PresentSunPill")
        pill_lay = QtWidgets.QHBoxLayout(self.sun_pill)
        pill_lay.setContentsMargins(8, 3, 9, 3)
        pill_lay.setSpacing(4)
        self.sun_icon = QtWidgets.QLabel(self.sun_pill)
        self.sun_icon.setFixedSize(15, 15)
        self.sun_label = QtWidgets.QLabel(self.sun_pill)
        self.sun_label.setObjectName("PresentSunTime")
        self.sun_label.setMinimumWidth(32)
        self.sun_label.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self._sun_dot = QtWidgets.QLabel("·", self.sun_pill)
        self._sun_dot.setObjectName("PresentSunDot")
        self.sun_phase_label = QtWidgets.QLabel(self.sun_pill)
        self.sun_phase_label.setObjectName("PresentSunPhase")
        self.sun_phase_label.setMinimumWidth(64)
        self.sun_phase_label.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        for w in (self.sun_icon, self.sun_label, self._sun_dot, self.sun_phase_label):
            pill_lay.addWidget(w)

        self.sun_slider.valueChanged.connect(self._sync_sun_labels)

        row_sun.addWidget(self.sun_play_btn)
        row_sun.addWidget(self.sun_slider)
        row_sun.addWidget(self.sun_pill)
        row_sun.addStretch(1)

        self.time_presets: dict[str, QtWidgets.QToolButton] = {}
        for name, q in TIME_PRESETS:
            chip = QtWidgets.QToolButton(text=name)
            chip.setObjectName(f"PresentTimePreset_{name}")
            chip.setProperty("presentPreset", True)
            chip.setProperty("activePreset", False)
            chip.setCursor(Qt.PointingHandCursor)
            chip.setToolTip(f"Jump to {name} ({quarter_time(q)})")
            chip.clicked.connect(lambda _checked=False, target_q=q: self._jump_to_preset(target_q))
            self.time_presets[name] = chip
            row_sun.addWidget(chip)

        root.addLayout(row_sun)
        self._sync_sun_labels(self.sun_slider.value())
        self.apply_palette(self._palette)

    def active_preset(self) -> str:
        """Name of the currently highlighted time preset (nearest to the sun slider)."""
        return self._active_preset

    def _update_sun_play_glyph(self, playing: bool) -> None:
        self.sun_play_btn.setText("⏸" if playing else "▶")

    def _sync_turn_icon(self, turning: bool) -> None:
        fg = _AMBER_DARK_TEXT if turning else self._palette["text"]
        self.turn_btn.setIcon(th.icon("rotate-360", fg, 16))

    def _sync_explore_icon(self, exploring: bool) -> None:
        fg = _EMERALD_TEXT if exploring else self._palette["text"]
        ic = QtGui.QIcon()
        for name in ("compass", "su-walk", "walk", "navigation", "eye"):
            ic = th.icon(name, fg, 16)
            if not ic.isNull():
                break
        self.explore_btn.setIcon(ic)

    def _sync_sun_labels(self, value: int) -> None:
        sky = sky_and_sun_for_time(value / 4.0)
        self.sun_label.setText(quarter_time(value))
        self.sun_phase_label.setText(sky.label)
        phase_changed = sky.phase != self._phase
        self._phase = sky.phase
        nearest = _nearest_time_preset(value)
        preset_changed = nearest != self._active_preset
        self._active_preset = nearest
        if phase_changed or preset_changed:
            self._refresh_sun_styles()

    def _jump_to_preset(self, quarter: int) -> None:
        lo, hi = self.sun_slider.minimum(), self.sun_slider.maximum()
        self.sun_slider.setValue(max(lo, min(hi, int(quarter))))

    def _refresh_sun_styles(self) -> None:
        p = self._palette
        dark = _is_dark(p)
        fill, border, fg, handle_border = _phase_accent(self._phase, dark)

        self.sun_icon.setPixmap(th.icon("sun", fg, 15).pixmap(15, 15))
        self.sun_pill.setStyleSheet(
            f"QFrame#PresentSunPill {{"
            f" background: {fill}; border: 1px solid {border}; border-radius: 9px;"
            f"}}"
            f"QLabel#PresentSunTime {{ color: {p['text']}; font-size: 11px; font-weight: 700; }}"
            f"QLabel#PresentSunDot {{ color: {fg}; font-size: 11px; font-weight: 700; }}"
            f"QLabel#PresentSunPhase {{ color: {fg}; font-size: 11px; font-weight: 600; }}"
        )

        self.sun_slider.setStyleSheet(
            f"QSlider#PresentSunSlider::groove:horizontal {{"
            f" height: 6px; border-radius: 3px; background: {_SUN_GROOVE_GRAD};"
            f"}}"
            f"QSlider#PresentSunSlider::sub-page:horizontal {{ background: transparent; }}"
            f"QSlider#PresentSunSlider::add-page:horizontal {{ background: transparent; }}"
            f"QSlider#PresentSunSlider::handle:horizontal {{"
            f" background: #ffffff; border: 2px solid {handle_border};"
            f" width: 12px; height: 12px; margin: -5px 0; border-radius: 8px;"
            f"}}"
            f"QSlider#PresentSunSlider::handle:horizontal:hover {{"
            f" border-color: {_AMBER_HOVER if self._phase in ('golden', 'dawn') else p['accent']};"
            f"}}"
        )

        idle_bg = "rgba(255, 255, 255, 16)" if dark else "rgba(15, 23, 42, 10)"
        idle_border = "rgba(255, 255, 255, 26)" if dark else "rgba(15, 23, 42, 22)"
        hover_bg = "rgba(255, 255, 255, 28)" if dark else p["glass_hover"]

        for name, chip in self.time_presets.items():
            active = name == self._active_preset
            chip.setProperty("activePreset", active)
            if active:
                if name == "Sunset":
                    a_bg, a_fg, a_bd = _AMBER, _AMBER_DARK_TEXT, _AMBER_HOVER
                elif name == "Night":
                    a_bg, a_fg, a_bd = _INDIGO, "#ffffff", "#818cf8"
                else:
                    a_bg, a_fg, a_bd = _BLUE, "#ffffff", _BLUE_TOP
                chip.setStyleSheet(
                    f"QToolButton {{"
                    f" color: {a_fg}; background: {a_bg}; border: 1px solid {a_bd};"
                    f" border-radius: 8px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
                    f"}}"
                )
            else:
                chip.setStyleSheet(
                    f"QToolButton {{"
                    f" color: {p['text']}; background: {idle_bg}; border: 1px solid {idle_border};"
                    f" border-radius: 8px; padding: 3px 9px; font-size: 11px; font-weight: 500;"
                    f"}}"
                    f"QToolButton:hover {{ background: {hover_bg}; border-color: {p['accent']}; }}"
                )

    def apply_palette(self, p: dict) -> None:
        """Tint the floating bar, action pills, sun slider and time presets for the active theme."""
        self._palette = p
        dark = _is_dark(p)
        bar_bg = "rgba(16, 22, 34, 214)" if dark else "rgba(255, 255, 255, 218)"
        bar_bd = "rgba(255, 255, 255, 36)" if dark else "rgba(15, 23, 42, 24)"
        div_col = "rgba(255, 255, 255, 22)" if dark else "rgba(15, 23, 42, 18)"
        btn_bg = "rgba(255, 255, 255, 16)" if dark else "rgba(15, 23, 42, 10)"
        btn_bd = "rgba(255, 255, 255, 26)" if dark else "rgba(15, 23, 42, 22)"
        btn_hover = "rgba(255, 255, 255, 30)" if dark else p["glass_hover"]

        self.setStyleSheet(
            f"QFrame#PresentBar {{"
            f" background: {bar_bg}; border: 1px solid {bar_bd}; border-radius: 18px;"
            f"}}"
            f"QFrame#PresentDivider {{ background: {div_col}; border: none; }}"
            f"QToolButton#PresentTurn, QToolButton#PresentTour, QToolButton#PresentExplore {{"
            f" color: {p['text']}; background: {btn_bg}; border: 1px solid {btn_bd};"
            f" border-radius: 9px; padding: 4px 8px; font-size: 11.5px; font-weight: 600;"
            f"}}"
            f"QToolButton#PresentTurn:hover, QToolButton#PresentTour:hover, QToolButton#PresentExplore:hover {{"
            f" background: {btn_hover}; border-color: {p['accent']};"
            f"}}"
            f"QToolButton#PresentTurn:checked {{"
            f" background: {_AMBER}; color: {_AMBER_DARK_TEXT}; border-color: {_AMBER_HOVER};"
            f"}}"
            f"QToolButton#PresentExplore:checked {{"
            f" background: {_EMERALD}; color: {_EMERALD_TEXT}; border-color: {_EMERALD_HOVER};"
            f"}}"
            f"QToolButton#PresentExplore:checked:hover {{"
            f" background: {_EMERALD_HOVER}; border-color: {_EMERALD_BORDER};"
            f"}}"
            f"QWidget#Segmented QToolButton {{"
            f" padding: 3px 7px; font-size: 11.5px;"
            f"}}"
            f"QToolButton#PresentSave {{"
            f" color: #ffffff;"
            f" background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {_BLUE_TOP}, stop:1 {_BLUE});"
            f" border: 1px solid {_BLUE}; border-radius: 9px; padding: 4px 10px;"
            f" font-size: 11.5px; font-weight: 600;"
            f"}}"
            f"QToolButton#PresentSave:hover {{"
            f" background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #60a5fa, stop:1 {_BLUE_HOVER});"
            f" border-color: {_BLUE_HOVER};"
            f"}}"
            f"QToolButton#PresentSave:pressed {{ background: {_BLUE_HOVER}; }}"
        )

        self.sun_play_btn.setStyleSheet(
            f"QToolButton#PresentSunPlay {{"
            f" color: {p['text']}; background: {btn_bg}; border: 1px solid {btn_bd};"
            f" border-radius: 8px; padding: 0px; font-size: 11px; font-weight: 600;"
            f"}}"
            f"QToolButton#PresentSunPlay:hover {{ background: {btn_hover}; border-color: {p['accent']}; }}"
            f"QToolButton#PresentSunPlay:checked {{"
            f" background: {_AMBER}; color: {_AMBER_DARK_TEXT}; border-color: {_AMBER_HOVER};"
            f"}}"
        )

        self._sync_turn_icon(self.turn_btn.isChecked())
        self._sync_explore_icon(self.explore_btn.isChecked())
        self._refresh_sun_styles()


class PresentOverlay(QtWidgets.QWidget):
    """Lies over *view* (a child of *host*) and keeps its controls at the view's corners. Its mask covers only the
    controls, so clicks and drags anywhere else reach the 3D view."""
    titleEdited = QtCore.Signal(str)
    turnToggled = QtCore.Signal(bool)
    lookChanged = QtCore.Signal(str)  # "before", "compare" or "after"
    sunChanged = QtCore.Signal(int)
    sunPlayToggled = QtCore.Signal(bool)
    tourNextClicked = QtCore.Signal()
    exploreToggled = QtCore.Signal(bool)
    saveClicked = QtCore.Signal()
    fullClicked = QtCore.Signal()

    def __init__(self, host: QtWidgets.QWidget, view: QtWidgets.QWidget, sun_range=(16, 80)):
        super().__init__(host)
        self.setObjectName("PresentOverlay")
        self._view = view
        self._laying_out = False
        self._floating: list[tuple[QtWidgets.QWidget, str]] = []
        self.title_card = TitleCard(self)
        self.bar = PresentBar(sun_range, self)
        self.full_btn = QtWidgets.QToolButton(self)
        self.full_btn.setObjectName("PresentFull")
        self.full_btn.setCursor(Qt.PointingHandCursor)
        self.full_btn.setIconSize(QtCore.QSize(18, 18))
        self.set_full_screen(False)
        self.title_card.titleEdited.connect(self.titleEdited.emit)
        self.bar.turn_btn.toggled.connect(self.turnToggled.emit)
        self.bar.before_after.changed.connect(lambda i: self.lookChanged.emit(LOOKS[i]))
        self.bar.sun_slider.valueChanged.connect(self.sunChanged.emit)
        self.bar.sun_play_btn.toggled.connect(self.sunPlayToggled.emit)
        self.bar.tour_btn.clicked.connect(self.tourNextClicked.emit)
        self.bar.explore_btn.toggled.connect(self.exploreToggled.emit)
        self.bar.save_btn.clicked.connect(self.saveClicked.emit)
        self.full_btn.clicked.connect(self.fullClicked.emit)
        view.installEventFilter(self)
        for w in (self.title_card, self.bar, self.full_btn):
            w.installEventFilter(self)  # a longer title or the title editor changes the card's size
        self.retint("light")
        self.hide()

    def set_title(self, text: str) -> None:
        self.title_card.set_title(text)
        self.relayout()

    def set_subtitle(self, text: str) -> None:
        self.title_card.set_subtitle(text)
        self.relayout()

    def set_sun(self, value: int) -> None:
        """Move the sun slider without sending sunChanged (the window already knows)."""
        self.bar.sun_slider.blockSignals(True)
        self.bar.sun_slider.setValue(int(value))
        self.bar.sun_slider.blockSignals(False)
        self.bar._sync_sun_labels(self.bar.sun_slider.value())

    def set_sun_playing(self, on: bool) -> None:
        """Update the sun timeline play/pause button without emitting sunPlayToggled."""
        playing = bool(on)
        self.bar.sun_play_btn.blockSignals(True)
        self.bar.sun_play_btn.setChecked(playing)
        self.bar.sun_play_btn.blockSignals(False)
        self.bar._update_sun_play_glyph(playing)

    def set_look(self, look: str) -> None:
        """Show *look* chosen, without sending lookChanged (the window already knows)."""
        self.bar.before_after.set_index(LOOKS.index(look) if look in LOOKS else LOOKS.index("after"))

    def set_turning(self, on: bool) -> None:
        turning = bool(on)
        self.bar.turn_btn.blockSignals(True)
        self.bar.turn_btn.setChecked(turning)
        self.bar.turn_btn.blockSignals(False)
        self.bar._sync_turn_icon(turning)

    def set_exploring(self, on: bool) -> None:
        exploring = bool(on)
        self.bar.explore_btn.blockSignals(True)
        self.bar.explore_btn.setChecked(exploring)
        self.bar.explore_btn.blockSignals(False)
        self.bar._sync_explore_icon(exploring)

    def set_full_screen(self, on: bool) -> None:
        self.full_btn.setToolTip("Leave full screen (Esc)" if on else "Full screen")

    def register_floating_widget(self, widget: QtWidgets.QWidget, anchor: str = "top_right") -> None:
        """Register an auxiliary floating card (e.g. a showcase property card) so it is positioned cleanly and
        included in the overlay's interactive mask only while visible."""
        if widget.parentWidget() is not self:
            was_visible = widget.isVisible()
            widget.setParent(self)
            if was_visible:
                widget.show()
        self._floating = [(w, a) for (w, a) in self._floating if w is not widget]
        self._floating.append((widget, str(anchor)))
        widget.installEventFilter(self)
        widget.destroyed.connect(lambda *_a, target=widget: self._unregister_floating(target))
        self.relayout()

    def _unregister_floating(self, widget: QtWidgets.QWidget) -> None:
        self._floating = [(w, a) for (w, a) in self._floating if w is not widget]
        try:
            self.relayout()
        except RuntimeError:
            pass

    def retint(self, theme_name: str) -> None:
        p = th.palette(theme_name)
        dark = _is_dark(p)
        self.title_card.apply_palette(p)
        self.bar.apply_palette(p)
        self.bar.tour_btn.setIcon(th.icon("focus-2", p["text"], 16))
        self.bar.save_btn.setIcon(th.icon("camera", "#ffffff", 16))
        self.full_btn.setIcon(th.icon("maximize", p["text"], 18))
        if self.full_btn.icon().isNull():
            self.full_btn.setText("⛶")
        bg = "rgba(18, 24, 38, 206)" if dark else "rgba(255, 255, 255, 212)"
        bd = "rgba(255, 255, 255, 36)" if dark else "rgba(15, 23, 42, 24)"
        hover = "rgba(32, 42, 64, 224)" if dark else p["glass_hover"]
        self.full_btn.setStyleSheet(
            f"QToolButton#PresentFull {{"
            f" color: {p['text']}; background: {bg}; border: 1px solid {bd};"
            f" border-radius: 12px; padding: 8px;"
            f"}}"
            f"QToolButton#PresentFull:hover {{ background: {hover}; border-color: {p['accent']}; }}"
        )

    def relayout(self) -> None:
        if self._laying_out:
            return
        self._laying_out = True
        try:
            try:
                r = self._view.geometry()
            except RuntimeError:
                return
            self.setGeometry(r)
            for w in (self.title_card, self.bar, self.full_btn):
                w.adjustSize()
            self.title_card.move(MARGIN, MARGIN)
            self.full_btn.move(r.width() - self.full_btn.width() - MARGIN, MARGIN)
            self.bar.move((r.width() - self.bar.width()) // 2, r.height() - self.bar.height() - MARGIN)

            bar_top = self.bar.geometry().top()
            top_right_y = self.full_btn.geometry().bottom() + 12
            top_left_y = self.title_card.geometry().bottom() + 12
            max_w = max(0, r.width() - 2 * MARGIN)
            visible_floating: list[QtWidgets.QWidget] = []
            for w, anchor in list(self._floating):
                if not w.isVisibleTo(self):
                    continue
                sh = w.sizeHint()
                if w.layout() is not None and sh.isValid():
                    w.adjustSize()
                elif (w.width() <= 0 or w.height() <= 0) and sh.isValid():
                    w.adjustSize()
                if anchor == "top_left":
                    y = top_left_y
                    max_h = max(0, bar_top - 12 - y)
                    if max_w > 0 and max_h > 0:
                        w.resize(min(w.width(), max_w), min(w.height(), max_h))
                    w.move(MARGIN, y)
                    top_left_y = w.geometry().bottom() + 10
                elif anchor == "bottom_left":
                    max_h = max(0, bar_top - 12 - top_left_y)
                    if max_w > 0 and max_h > 0:
                        w.resize(min(w.width(), max_w), min(w.height(), max_h))
                    w.move(MARGIN, max(MARGIN, bar_top - w.height() - 12))
                elif anchor == "bottom_right":
                    max_h = max(0, bar_top - 12 - top_right_y)
                    if max_w > 0 and max_h > 0:
                        w.resize(min(w.width(), max_w), min(w.height(), max_h))
                    w.move(max(MARGIN, r.width() - w.width() - MARGIN), max(MARGIN, bar_top - w.height() - 12))
                else:  # "top_right"
                    y = top_right_y
                    max_h = max(0, bar_top - 12 - y)
                    if max_w > 0 and max_h > 0:
                        w.resize(min(w.width(), max_w), min(w.height(), max_h))
                    w.move(max(MARGIN, r.width() - w.width() - MARGIN), y)
                    top_right_y = w.geometry().bottom() + 10
                visible_floating.append(w)

            region = QtGui.QRegion()
            for w in (self.title_card, self.bar, self.full_btn, *visible_floating):
                region = region.united(QtGui.QRegion(w.geometry()))
            self.setMask(region)
        finally:
            self._laying_out = False

    def showEvent(self, e):
        super().showEvent(e)
        self.relayout()
        self.raise_()
        if motion.enabled():
            for w in (self.title_card, self.full_btn, self.bar):
                motion.fade_in(w, ms=220)

    def float_in(self, done=None) -> None:
        """The controls drift into place with a spring and fade in as Present starts; *done* runs when the bar has
        arrived (the window then re-reads the glass behind them)."""
        self.relayout()
        for w, dy in ((self.title_card, -16), (self.full_btn, -16), (self.bar, 26)):
            motion.fade_in(w, ms=300)
            at = w.pos()
            motion.animate(w, b"pos", at, ms=520, start=at + QtCore.QPoint(0, dy),
                           done=done if w is self.bar else None)

    def eventFilter(self, obj, e):
        # the view moving or resizing, or a control changing size (a longer title, the title editor), lays them out
        # again; a control merely moving is the float-in glide, which must not be put straight back
        if (obj is self._view and e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move)) or (
                obj in (self.title_card, self.bar, self.full_btn)
                and e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.LayoutRequest)) or (
                any(obj is w for w, _ in self._floating)
                and e.type() in (QtCore.QEvent.Show, QtCore.QEvent.Hide,
                                 QtCore.QEvent.Resize, QtCore.QEvent.LayoutRequest)):
            self.relayout()
        return False
