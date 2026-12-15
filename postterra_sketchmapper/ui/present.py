"""Present mode's floating controls over the 3D view, for showing a design to a customer: the title card (top left),
the full-screen button (top right) and the bar (bottom centre) with Turn around, Before | Compare | After, the sun
time and Save picture. Everywhere else the mouse goes straight to the 3D view, so orbit and zoom work as usual."""
from __future__ import annotations

import datetime as _dt

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..sky_lighting import TIME_PRESETS, sky_and_sun_for_time
from . import motion
from . import theme as th
from .widgets import Segmented, elide

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
MARGIN = 18  # px between the floating controls and the edge of the view


def present_subtitle(day: _dt.date) -> str:
    """"Vinyl design · 3 December 2026" (English month names whatever the system language)."""
    return f"Vinyl design · {day.day} {MONTHS[day.month - 1]} {day.year}"


def quarter_time(q: int) -> str:
    """The sun slider counts quarter hours: 60 → "15:00"."""
    return f"{q // 4:02d}:{q % 4 * 15:02d}"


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
        v.setContentsMargins(16, 10, 18, 12)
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

    def mouseDoubleClickEvent(self, e):
        if not self._editing:
            self.start_editing()
        e.accept()


LOOKS = ("before", "compare", "after")
LOOK_LABELS = ("Before", "Compare", "After")


class PresentBar(QtWidgets.QFrame):
    """Two-row floating presentation bar: Turn around · Before | Compare | After · Tour · Save picture on top,
    and Play/Pause · 24h sun timeline · sky phase · Morning / Noon / Sunset / Night presets underneath."""

    def __init__(self, sun_range=(16, 80), parent=None):
        super().__init__(parent)
        self.setObjectName("PresentBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 7, 12, 7)
        root.setSpacing(5)

        row_top = QtWidgets.QHBoxLayout()
        row_top.setContentsMargins(0, 0, 0, 0)
        row_top.setSpacing(8)

        self.turn_btn = QtWidgets.QToolButton(text="Turn around", checkable=True)
        self.turn_btn.setToolTip("Slowly turn around the buildings")
        self.before_after = Segmented(list(LOOK_LABELS))
        self.before_after.setToolTip("Before: the buildings as they are, without stickers and materials · "
                                     "Compare: before on the left of a line you can drag, after on the right")
        self.before_after.set_index(LOOKS.index("after"))
        self.tour_btn = QtWidgets.QToolButton(text="Tour")
        self.tour_btn.setObjectName("PresentTour")
        self.tour_btn.setToolTip("Fly to the next building and open its property card")
        self.save_btn = QtWidgets.QToolButton(text="Save picture")
        self.save_btn.setToolTip("Save the 3D view as a PNG picture (without these controls)")
        for b in (self.turn_btn, self.tour_btn, self.save_btn):
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setCursor(Qt.PointingHandCursor)
            b.setIconSize(QtCore.QSize(16, 16))

        row_top.addWidget(self.turn_btn)
        row_top.addWidget(self.before_after)
        row_top.addWidget(self.tour_btn)
        row_top.addStretch(1)
        row_top.addWidget(self.save_btn)
        root.addLayout(row_top)

        row_sun = QtWidgets.QHBoxLayout()
        row_sun.setContentsMargins(0, 0, 0, 0)
        row_sun.setSpacing(6)

        self.sun_play_btn = QtWidgets.QToolButton(text="▶", checkable=True)
        self.sun_play_btn.setObjectName("PresentSunPlay")
        self.sun_play_btn.setToolTip("Play or pause the day–night sun timeline")
        self.sun_play_btn.setCursor(Qt.PointingHandCursor)
        self.sun_play_btn.setFixedSize(26, 24)
        self.sun_play_btn.toggled.connect(self._update_sun_play_glyph)

        self.sun_icon = QtWidgets.QLabel()
        self.sun_icon.setFixedSize(16, 16)
        self.sun_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.sun_slider.setRange(*sun_range)
        self.sun_slider.setFixedWidth(136)
        self.sun_slider.setToolTip("Time of day: moves the sun, shadows and sky")
        self.sun_label = QtWidgets.QLabel()
        self.sun_label.setMinimumWidth(38)
        self.sun_label.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.sun_phase_label = QtWidgets.QLabel()
        self.sun_phase_label.setObjectName("PresentSunPhase")
        self.sun_phase_label.setMinimumWidth(72)
        self.sun_phase_label.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.sun_slider.valueChanged.connect(self._sync_sun_labels)

        row_sun.addWidget(self.sun_play_btn)
        row_sun.addWidget(self.sun_icon)
        row_sun.addWidget(self.sun_slider)
        row_sun.addWidget(self.sun_label)
        row_sun.addWidget(self.sun_phase_label)
        row_sun.addStretch(1)

        self.time_presets: dict[str, QtWidgets.QToolButton] = {}
        for name, q in TIME_PRESETS:
            chip = QtWidgets.QToolButton(text=name)
            chip.setObjectName(f"PresentTimePreset_{name}")
            chip.setProperty("presentPreset", True)
            chip.setCursor(Qt.PointingHandCursor)
            chip.setToolTip(f"Jump to {name} ({quarter_time(q)})")
            chip.clicked.connect(lambda _checked=False, target_q=q: self._jump_to_preset(target_q))
            self.time_presets[name] = chip
            row_sun.addWidget(chip)

        root.addLayout(row_sun)
        self._sync_sun_labels(self.sun_slider.value())
        self.apply_palette(th.palette("light"))

    def _update_sun_play_glyph(self, playing: bool) -> None:
        self.sun_play_btn.setText("⏸" if playing else "▶")

    def _sync_sun_labels(self, value: int) -> None:
        self.sun_label.setText(quarter_time(value))
        self.sun_phase_label.setText(sky_and_sun_for_time(value / 4.0).label)

    def _jump_to_preset(self, quarter: int) -> None:
        lo, hi = self.sun_slider.minimum(), self.sun_slider.maximum()
        self.sun_slider.setValue(max(lo, min(hi, int(quarter))))

    def apply_palette(self, p: dict) -> None:
        """Tint the sky phase caption, play toggle and time preset chips for the active theme."""
        self.sun_phase_label.setStyleSheet(
            f"color: {p['muted']}; font-size: 11px; font-weight: 500;"
        )
        self.sun_play_btn.setStyleSheet(
            f"QToolButton#PresentSunPlay {{"
            f" color: {p['text']}; background: transparent; border: 1px solid {p['glass_line']};"
            f" border-radius: 8px; padding: 0px; font-size: 11px;"
            f"}}"
            f"QToolButton#PresentSunPlay:hover {{ background: {p['glass_hover']}; }}"
            f"QToolButton#PresentSunPlay:checked {{"
            f" background: {p['accent_soft']}; color: {p['accent_text']}; border-color: {p['accent']};"
            f"}}"
        )
        chip_qss = (
            f"QToolButton {{"
            f" color: {p['text']}; background: transparent; border: 1px solid {p['glass_line']};"
            f" border-radius: 8px; padding: 2px 7px; font-size: 11px;"
            f"}}"
            f"QToolButton:hover {{ background: {p['glass_hover']}; border-color: {p['accent']}; }}"
        )
        for chip in self.time_presets.values():
            chip.setStyleSheet(chip_qss)


class PresentOverlay(QtWidgets.QWidget):
    """Lies over *view* (a child of *host*) and keeps its controls at the view's corners. Its mask covers only the
    controls, so clicks and drags anywhere else reach the 3D view."""
    titleEdited = QtCore.Signal(str)
    turnToggled = QtCore.Signal(bool)
    lookChanged = QtCore.Signal(str)  # "before", "compare" or "after"
    sunChanged = QtCore.Signal(int)
    sunPlayToggled = QtCore.Signal(bool)
    tourNextClicked = QtCore.Signal()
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
        self.bar.turn_btn.blockSignals(True)
        self.bar.turn_btn.setChecked(bool(on))
        self.bar.turn_btn.blockSignals(False)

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
        self.bar.turn_btn.setIcon(th.icon("rotate-360", p["text"], 16))
        self.bar.tour_btn.setIcon(th.icon("focus-2", p["text"], 16))
        self.bar.save_btn.setIcon(th.icon("camera", p["text"], 16))
        self.bar.sun_icon.setPixmap(th.icon("sun", p["muted"], 16).pixmap(16, 16))
        self.bar.apply_palette(p)
        self.full_btn.setIcon(th.icon("maximize", p["text"], 18))
        if self.full_btn.icon().isNull():
            self.full_btn.setText("⛶")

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

    def float_in(self, done=None) -> None:
        """The controls drift into place with a spring and fade in as Present starts; *done* runs when the bar has
        arrived (the window then re-reads the glass behind them)."""
        self.relayout()
        for w, dy in ((self.title_card, -16), (self.full_btn, -16), (self.bar, 26)):
            motion.fade_in(w, ms=320)
            at = w.pos()
            motion.animate(w, b"pos", at, ms=560, start=at + QtCore.QPoint(0, dy),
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
