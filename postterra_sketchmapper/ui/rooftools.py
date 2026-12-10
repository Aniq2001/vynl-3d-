"""The Roof tool (Shift+R), for the main window (a mixin like CutTools): put a roof piece (roofs.py) on a building and
change it, apart from its walls.

* A row of glass chips over the top of the view picks the type: Flat, Shed, Gable, Hip, Pyramid, Mansard, Gambrel,
  Butterfly, Saw-tooth, or Draw (click the ridge yourself). Tab: the next one; the choice is remembered.
* Click a building and it gets the lit type (one undo step). That building's roof is then "the roof being edited":
  the value bar under the chips shows its pitch, ridge height, eaves overhang, thickness (and a flat roof's parapet)
  and a Turn button; each change there is one undo step. A chip or Tab changes the type of the roof being edited.
* A value typed then makes it exact: ``30°`` or ``30d`` is the pitch, a plain number the ridge height (or what was
  last dragged). Delete takes the roof off; Esc stops editing (Esc again: back to Select).
* A hand-made roof (edited face by face) keeps its shape: its bar says so, and picking a type starts it again from
  settings.
* In Select, the bar shows for a roof selected on its own (ui/roofsel.py), so its settings can be typed there too.
"""
from __future__ import annotations

from dataclasses import replace

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import roofs
from ..roofs import RoofSpec
from ..solid import FaceError
from . import store
from .widgets import Segmented

ROOF_CHIPS = roofs.KINDS + ("drawn",)
CHIP_TEXT = {**{k: roofs.LABELS[k] for k in roofs.KINDS}, "drawn": "Draw"}
SHAPE_KEY = "roof/kind"
CHIP_TOP = 12  # the chip row's gap from the top of the view (as the Cut tool's)
BAR_GAP = 6  # between the chips and the value bar
KIND_HINTS = {
    "flat": "a flat roof slab", "shed": "one slope", "gable": "two slopes and gable ends", "hip": "slopes on every side",
    "pyramid": "slopes up to one peak", "mansard": "steep lower slopes and a low top", "gambrel": "a barn roof",
    "butterfly": "two slopes down to a middle valley", "sawtooth": "a row of saw-tooth ridges",
    "drawn": "click the ridge points on top of the walls, then Enter",
}
# value bar box -> RoofSpec field it sets
FIELDS = {"pitch": "pitch", "ridge": "rise", "overhang": "overhang", "thickness": "thickness", "parapet": "parapet"}


class RoofChips(Segmented):
    """The Roof tool's types, a row of glass chips over the top of the 3D view."""

    def __init__(self, parent=None):
        super().__init__([CHIP_TEXT[k] for k in ROOF_CHIPS], parent)
        self.setToolTip("The roof type the Roof tool puts on · Tab: the next one")
        self.hide()

    def texts(self) -> list:
        return [b.text() for b in self._buttons]

    def lit_text(self) -> str:
        i = self.index()
        return self._buttons[i].text() if i >= 0 else ""


class RoofBar(QtWidgets.QWidget):
    """The roof being edited's settings: Pitch °, Ridge m, Eaves m, Thick m, Parapet m (flat roofs) and Turn ridge.
    *edited(name, value)* says a box was changed ("turn" for the button)."""

    edited = QtCore.Signal(str, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("RoofBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(6)
        self._labels = {}

        def box(name, label, lo, hi, step, decimals, suffix, tip):
            sb = QtWidgets.QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setDecimals(decimals)
            sb.setSuffix(suffix)
            sb.setKeyboardTracking(False)  # one change (and one undo step) when the value is entered, not per key
            sb.setToolTip(tip)
            sb.valueChanged.connect(lambda v, n=name: self.edited.emit(n, float(v)))
            lab = QtWidgets.QLabel(label)
            lay.addWidget(lab)
            lay.addWidget(sb)
            self._labels[name] = lab
            setattr(self, name, sb)
            return sb

        box("pitch", "Pitch", 1.0, 75.0, 1.0, 1, "°", "The slope of the roof · typed: 30° or 30d")
        box("ridge", "Ridge", 0.05, 40.0, 0.1, 2, " m", "How high the ridge is above the eaves")
        box("overhang", "Eaves", 0.0, 5.0, 0.05, 2, " m", "How far the roof hangs out past the walls")
        box("thickness", "Thick", 0.02, 2.0, 0.02, 2, " m", "How thick the roof is")
        box("parapet", "Parapet", 0.0, 5.0, 0.1, 2, " m", "A low wall round a flat roof's edge")
        self.turn_btn = QtWidgets.QToolButton(text="Turn ridge")
        self.turn_btn.setToolTip("Run the ridge the other way")
        self.turn_btn.setCursor(Qt.PointingHandCursor)
        self.turn_btn.clicked.connect(lambda: self.edited.emit("turn", 1.0))
        lay.addWidget(self.turn_btn)
        self.note = QtWidgets.QLabel(roofs.HAND_MADE)
        lay.addWidget(self.note)
        self.hide()

    def boxes(self) -> list:
        return [getattr(self, n) for n in FIELDS]

    def show_piece(self, piece) -> None:
        """Fill the boxes from roof *piece*, showing those its type has; a hand-made roof: the sentence instead."""
        spec = piece.spec
        hand = not piece.parametric
        flat = spec.kind == "flat"
        shown = {"pitch": not flat, "ridge": not flat, "overhang": True, "thickness": True, "parapet": flat}
        pitch = piece.pitch_deg()
        rise = spec.rise if spec.rise is not None else piece.top() - piece.eave
        values = {"pitch": pitch or 0.0, "ridge": rise, "overhang": spec.overhang, "thickness": spec.thickness,
                  "parapet": spec.parapet}
        for name in FIELDS:
            sb = getattr(self, name)
            sb.blockSignals(True)
            sb.setValue(float(values[name] or 0.0))
            sb.blockSignals(False)
            sb.setEnabled(not hand)
            sb.setVisible(shown[name] and not hand)
            self._labels[name].setVisible(shown[name] and not hand)
        self.turn_btn.setVisible(not hand and spec.kind not in ("flat", "pyramid"))
        self.note.setVisible(hand)
        self.adjustSize()


class _RoofKeys(QtCore.QObject):
    """Tab in the 3D view while Roof is the tool: the next type."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if (e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Tab and self.win.click_mode == "roof"
                and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
            self.win.next_roof_kind()
            return True
        return False


class RoofTools:
    def _init_roof_tools(self):
        kind = str(store.settings().value(SHAPE_KEY, "gable") or "gable")
        self.roof_kind = kind if kind in ROOF_CHIPS else "gable"
        self.roof_editing = None  # the building whose roof the tool is editing
        self._roof_typed_as = "rise"  # what a plain typed number sets (what was last dragged)
        host = self.plotter.interactor.parentWidget() if hasattr(self.plotter, "interactor") else self
        self.roof_chips = RoofChips(host)
        self.roof_chips.set_index(ROOF_CHIPS.index(self.roof_kind))
        self.roof_chips.changed.connect(lambda i: self.choose_roof_kind(ROOF_CHIPS[i]))
        self.roof_bar = RoofBar(host)
        self.roof_bar.edited.connect(self._roof_bar_edited)
        glass = getattr(self, "glass", None)
        if glass is not None:
            glass.attach(self.roof_chips, 12, blur_radius=10)
            glass.attach(self.roof_bar, 12, blur_radius=10)
        self._roof_keys = _RoofKeys(self)
        if hasattr(self.plotter, "interactor"):
            self.plotter.interactor.installEventFilter(self._roof_keys)

    # ------------------------------------------------------------------ the type chosen
    def choose_roof_kind(self, kind: str) -> None:
        """Put *kind* on from now on; the roof being edited changes to it (one undo step)."""
        if kind not in ROOF_CHIPS:
            return
        self.roof_kind = kind
        store.settings().setValue(SHAPE_KEY, kind)
        if self.roof_chips.index() != ROOF_CHIPS.index(kind):
            self.roof_chips.set_index(ROOF_CHIPS.index(kind))
        if self.click_mode == "roof":
            self._hint(f"Roof · {CHIP_TEXT[kind]}: {KIND_HINTS[kind]} · click a building · Tab: the next type")
        b = self._roof_edited_building()
        if b is not None and kind != "drawn" and (b.roof is None or b.roof.spec.kind != kind):
            self._roof_put(b, kind)

    def next_roof_kind(self) -> None:
        i = ROOF_CHIPS.index(self.roof_kind)
        self.choose_roof_kind(ROOF_CHIPS[(i + 1) % len(ROOF_CHIPS)])

    # ------------------------------------------------------------------ hooks from gui.py
    def _roof_mode_changed(self, mode):
        """set_mode: editing stops; the chips show while Roof is the tool."""
        self.roof_editing = None
        chips = getattr(self, "roof_chips", None)
        if chips is None:
            return
        if mode == "roof":
            chips.show()
            chips.raise_()
            if self.project.target_mesh() is not None:  # else set_mode said what to make first
                self._hint(f"Roof · {CHIP_TEXT[self.roof_kind]}: {KIND_HINTS[self.roof_kind]} · click a building · "
                           "Tab: the next type")
        else:
            chips.hide()
        self._roof_bar_update()

    def _place_roof_chips(self):
        chips, bar = getattr(self, "roof_chips", None), getattr(self, "roof_bar", None)
        if chips is None:
            return
        free = self.free_view_rect()
        top = free.top() + CHIP_TOP
        if self.click_mode == "roof":
            size = chips.sizeHint()
            chips.setGeometry(free.left() + max(0, (free.width() - size.width()) // 2), top, size.width(),
                              size.height())
            top += size.height() + BAR_GAP
        if bar is not None and bar.isVisible():
            size = bar.sizeHint()
            bar.setGeometry(free.left() + max(0, (free.width() - size.width()) // 2), top, size.width(),
                            size.height())

    def _roof_busy(self) -> bool:
        """Esc stops editing first (navigation._tool_busy)."""
        return self.click_mode == "roof" and self.roof_editing is not None

    def escape_roof(self) -> None:
        """Esc: stop editing the roof (the tool stays)."""
        self.roof_editing = None
        self._roof_bar_update()

    # ------------------------------------------------------------------ the roof being edited
    def _roof_edited_building(self):
        """The building whose roof the value bar edits: the Roof tool's, or a roof selected in Select."""
        if self.click_mode == "roof":
            bid = self.roof_editing
            b = None if bid is None else self.project.building(bid)
            if b is None:
                self.roof_editing = None
            return b
        if self.click_mode == "select" and hasattr(self, "selected_roof_building"):
            return self.selected_roof_building()
        return None

    def _roof_bar_update(self) -> None:
        """Show the value bar for the roof being edited (or selected), filled from it; else hide it."""
        bar = getattr(self, "roof_bar", None)
        if bar is None:
            return
        b = self._roof_edited_building()
        if b is None or b.roof is None:
            bar.hide()
            return
        bar.show_piece(b.roof)
        bar.show()
        bar.raise_()
        self._place_roof_chips()

    def _roof_say(self, msg: str) -> None:
        self.statusBar().showMessage(msg)
        self._hint(msg)

    def _roof_put(self, b, kind: str) -> bool:
        """Put a *kind* roof on building *b* (one undo step), keeping the old roof's eaves, thickness and turn."""
        spec = RoofSpec(kind)
        if b.roof is not None and b.roof.parametric:
            old = b.roof.spec
            spec = replace(spec, overhang=old.overhang, thickness=old.thickness, turn=old.turn)
        try:
            nb = self.project.set_roof(b.id, spec)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False
        self.roof_editing = nb.id if self.click_mode == "roof" else self.roof_editing
        self._after_model_change(select=[nb.id])
        note = getattr(self.project, "last_roof_note", "")
        self.statusBar().showMessage(note or f"{roofs.LABELS[kind]} roof on building #{nb.id} · Ctrl+Z to undo")
        self._roof_bar_update()
        return True

    def _roof_click(self, x, y, ctrl=False) -> bool:
        """A click in the Roof tool: the building under the mouse gets the lit type and becomes the one edited."""
        hit = self._model_hit(x, y)
        bid = None if hit is None else hit.get("bid")
        if bid is None:
            self._hint("Click a building to put a roof on it")
            return False
        b = self.project.building(int(bid))
        if b is None:
            return False
        if self.roof_kind == "drawn":
            draw = getattr(self, "_roof_draw_click", None)
            return bool(draw(x, y, hit)) if draw is not None else False
        self.roof_editing = b.id
        if b.roof is not None and (b.roof.spec.kind == self.roof_kind or not b.roof.parametric):
            self._after_model_change(select=[b.id])  # its own type, or hand-made: just edit it
            if not b.roof.parametric:
                self._hint(roofs.HAND_MADE)
            self._roof_bar_update()
            return True
        return self._roof_put(b, self.roof_kind)

    def _roof_change(self, b, **settings) -> bool:
        try:
            self.project.change_roof(b.id, **settings)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            self._roof_bar_update()
            return False
        self._after_model_change(select=[b.id])
        self._roof_bar_update()
        return True

    def _roof_bar_edited(self, name: str, value: float) -> None:
        b = self._roof_edited_building()
        if b is None or b.roof is None:
            return
        if name == "turn":
            self._roof_change(b, turn=not b.roof.spec.turn)
        else:
            self._roof_change(b, **{FIELDS[name]: float(value)})

    def _roof_typed(self, text) -> bool:
        """A value typed while a roof is edited: 30° / 30d the pitch, a plain number the ridge height (or what was
        last dragged)."""
        b = self._roof_edited_building()
        if b is None or b.roof is None:
            return False
        from .. import cad

        text = text.strip()
        if not text:
            return False
        try:
            if text[-1] in "°dD":
                return self._roof_change(b, pitch=float(text[:-1].strip())) or True
            value = cad.parse_length(text)
        except ValueError:
            self._hint("Type a pitch (30° or 30d) or a number of metres")
            return True
        return self._roof_change(b, **{self._roof_typed_as: float(value)}) or True

    def delete_edited_roof(self) -> bool:
        """Delete in the Roof tool: take the roof being edited off (one undo step)."""
        if self.click_mode != "roof" or self.roof_editing is None:
            return False
        b = self.project.building(self.roof_editing)
        self.roof_editing = None
        if b is None or b.roof is None:
            self._roof_bar_update()
            return False
        try:
            self.project.delete_roof(b.id)
        except ValueError as e:
            self._roof_say(str(e))
            return False
        self._after_model_change(select=[b.id])
        self.statusBar().showMessage(f"The roof of building #{b.id} is off; its walls stay (Ctrl+Z to undo)")
        self._roof_bar_update()
        return True

    def edit_roof_with_tool(self, bid) -> None:
        """The right-click menu's "Roof tool…": the Roof tool, editing building *bid*'s roof."""
        self.set_mode("roof")
        b = self.project.building(int(bid))
        if b is not None and b.roof is not None:
            self.roof_editing = b.id
            if b.roof.spec.kind in ROOF_CHIPS and b.roof.spec.kind != self.roof_kind:
                self.roof_kind = b.roof.spec.kind  # its own type lit, without changing it
                self.roof_chips.set_index(ROOF_CHIPS.index(b.roof.spec.kind))
            self._roof_bar_update()
