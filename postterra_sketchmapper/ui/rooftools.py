"""The Roof tool (Shift+R), for the main window (a mixin like CutTools): put a roof piece (roofs.py) on a building and
change it, apart from its walls.

* A row of glass chips over the top of the view picks the type: Flat, Shed, Gable, Hip, Pyramid, Mansard, Gambrel,
  Butterfly, Saw-tooth, or Draw (click the ridge yourself). Tab: the next one; the choice is remembered.
* Click a building and it gets the lit type (one undo step). That building's roof is then "the roof being edited":
  the value bar under the chips shows its pitch, ridge height, eaves overhang, thickness (and a flat roof's parapet)
  and a Turn button; each change there is one undo step. A chip lights the type the next click puts on (a click on
  the roof being edited changes it); Tab changes the type of the roof being edited at once.
* Handles on the roof being edited: its ridge (or peak) and its eaves edges, drawn as lines. Drag the ridge up or
  down for its height, or across to move it over (the first few pixels decide which); drag an eaves edge out or in
  for the overhang. The roof is drawn live and changes once, at the release (one undo step).
* A value typed then makes it exact: ``30°`` or ``30d`` is the pitch, a plain number the ridge height (right after a
  drag: what was dragged, in place of the drag's value). Delete takes the roof off; Esc stops editing (Esc again:
  back to Select). Ctrl+Z during a drag cancels the drag only.
* Draw: click the ridge's points on top of the walls (a point near a wall goes onto it: a gable end there; one
  near the walls' middle line goes onto it; a side nearly square to the walls is made square), then Enter or a
  second click on the last point; one point is a peak. Then move the mouse up for the height and click,
  or type it (metres above the eaves). Esc drops the drawing.
* A hand-made roof (edited face by face) keeps its shape: a click on it edits it and its bar says so; with a type
  picked, a second click on it starts it again from settings.
* In Select, the bar shows for a roof selected on its own (ui/roofsel.py), so its settings can be typed there too.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import roof_complex, roof_manual, roofs
from ..roofs import RoofSpec
from ..solid import FaceError
from . import motion, store
from .cuttools import LiveBuilding
from .roof_manual_tools import (
    MANUAL_BAR_MODES,
    MANUAL_CHIP_TEXT,
    MANUAL_KIND_HINTS,
    MANUAL_MODES,
    RoofManualTools,
)
from .widgets import Segmented

ADDON_MODES = ("dormer", "hip_dormer", "cupola")
ADDON_MODE_TO_KIND = {
    "dormer": "gable_dormer",
    "hip_dormer": "hip_dormer",
    "cupola": "cupola",
}
ADDON_DEFAULTS = {
    "dormer": (2.4, 2.6, 1.6),
    "hip_dormer": (2.4, 2.6, 1.6),
    "cupola": (2.0, 2.0, 1.8),
}
INTERACTIVE_MODES = ("drawn", "dormer", "hip_dormer", "cupola", "autofold") + MANUAL_MODES
ROOF_CHIPS = roofs.KINDS + INTERACTIVE_MODES
CHIP_TEXT = {
    **{k: roofs.LABELS[k] for k in roofs.KINDS},
    "drawn": "Draw",
    "dormer": "Dormer",
    "hip_dormer": "Hip Dormer",
    "cupola": "Cupola",
    "autofold": "Fold / Pull",
    **MANUAL_CHIP_TEXT,
}
SHAPE_KEY = "roof/kind"
CHIP_TOP = 12  # the chip row's gap from the top of the view (as the Cut tool's)
BAR_GAP = 6  # between the chips and the value bar
GRAB_PX = 8  # how near (screen pixels) the mouse must be to grab a handle
AUTOFOLD_GRAB_PX = 12  # comfortable screen radius (pixels) to grab a top vertex or ridge edge in Autofold
MIDDLE_SNAP = 0.15  # Draw: a ridge point this near (metres) the walls' middle line goes onto it
SQUARE_SNAP = 3.0  # Draw: a ridge side this near square to the walls (degrees) is made square
DECIDE_PX = 6  # the first pixels of a ridge drag decide: up or down (its height) or across (moved over)
HANDLE_COLOUR = "#ff8c1a"
DRAG_WORDS = {"rise": "ridge {:.2f} m above the eaves", "shift": "ridge moved {:+.2f} m",
              "overhang": "eaves {:.2f} m out"}
KIND_HINTS = {
    "flat": "a flat roof slab", "shed": "one slope", "gable": "two slopes and gable ends",
    "hip": "slopes on every side (straight-skeleton on L/T/U/H buildings)",
    "pyramid": "slopes up to one peak", "mansard": "steep lower slopes and a low top", "gambrel": "a barn roof",
    "butterfly": "two slopes down to a middle valley", "sawtooth": "a row of saw-tooth ridges",
    "dutch_gable": "hipped lower skirt with an upper gablet",
    "multi_tier": "two-tier hipped roof with recessed clerestory band",
    "drawn": "click the ridge points on top of the walls, then Enter",
    "dormer": "click a roof slope to place a gable dormer (type width,height or width,depth,height)",
    "hip_dormer": "click a roof slope to place a hipped dormer (type width,height or width,depth,height)",
    "cupola": "click a roof ridge or peak to place a cupola (type width,height or width,depth,height)",
    "autofold": "drag any roof vertex or ridge (or flat roof) up or sideways to auto-fold",
    **MANUAL_KIND_HINTS,
}
# value bar box -> RoofSpec field it sets
FIELDS = {"pitch": "pitch", "ridge": "rise", "overhang": "overhang", "thickness": "thickness", "parapet": "parapet"}


class RoofChips(Segmented):
    """The Roof tool's types and interactive sculpting/add-on chips, arranged in compact centered rows
    over the top of the 3D view that automatically wrap to fit the viewport width without clipping."""

    def __init__(self, parent=None):
        QtWidgets.QWidget.__init__(self, parent)
        self.setObjectName("Segmented")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)
        self.setStyleSheet("QToolButton { padding: 3px 7px; }")
        self._outer = QtWidgets.QVBoxLayout(self)
        self._outer.setContentsMargins(4, 3, 4, 3)
        self._outer.setSpacing(2)
        self._row_layouts: list[QtWidgets.QHBoxLayout] = []
        self._last_max_w: int | None = None

        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons = []
        for i, key in enumerate(ROOF_CHIPS):
            b = QtWidgets.QToolButton(self, text=CHIP_TEXT[key], checkable=True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(f"{CHIP_TEXT[key]}: {KIND_HINTS.get(key, '')}")
            self._group.addButton(b, i)
            self._buttons.append(b)
        self._apply_rows([self._buttons[:len(roofs.KINDS)], self._buttons[len(roofs.KINDS):]])
        self.pill = motion.SlidingPill(self, self._buttons)
        if self._buttons:
            self._buttons[0].setChecked(True)
        self._group.idClicked.connect(self.changed.emit)
        self.setToolTip("The roof type or sculpting tool · Tab: the next one")
        self.hide()

    def _apply_rows(self, rows: list[list[QtWidgets.QToolButton]]) -> None:
        for rl in self._row_layouts:
            while rl.count():
                rl.takeAt(0)
            self._outer.removeItem(rl)
        self._row_layouts = []
        for row_btns in rows:
            if not row_btns:
                continue
            rl = QtWidgets.QHBoxLayout()
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(2)
            rl.addStretch(1)
            for b in row_btns:
                rl.addWidget(b)
            rl.addStretch(1)
            self._outer.addLayout(rl)
            self._row_layouts.append(rl)

    def reflow(self, max_width: int) -> None:
        """Pack chips into centered rows that fit within *max_width* px so no button clips off-screen."""
        max_w = max(240, int(max_width) - 10)
        if self._last_max_w == max_w:
            return
        self._last_max_w = max_w
        # Keep semantic split (roof kinds first, interactive tools below), wrapping each group cleanly within max_w
        r1 = self._buttons[:len(roofs.KINDS)]
        r2 = self._buttons[len(roofs.KINDS):]

        def _pack(group):
            packed, cur, cur_w = [], [], 0
            for b in group:
                bw = b.sizeHint().width()
                if cur and cur_w + 2 + bw > max_w:
                    packed.append(cur)
                    cur, cur_w = [b], bw
                else:
                    cur.append(b)
                    cur_w = bw if not cur_w else cur_w + 2 + bw
            if cur:
                packed.append(cur)
            return packed

        rows = _pack(r1) + _pack(r2)
        self._apply_rows(rows)
        self._outer.activate()
        self.adjustSize()
        if hasattr(self, "pill"):
            self.pill.snap()

    def texts(self) -> list:
        return [b.text() for b in self._buttons]

    def lit_text(self) -> str:
        i = self.index()
        return self._buttons[i].text() if i >= 0 else ""


class RoofBar(QtWidgets.QWidget):
    """The roof being edited's settings: Pitch °, Ridge m, Eaves m, Thick m, Parapet m (flat roofs), Turn ridge,
    contextual Dormer/Cupola Width/Depth/Height controls, and Clear Dormers.
    *edited(name, value)* says a box was changed ("turn" / "clear_addons" for buttons)."""

    edited = QtCore.Signal(str, float)
    addon_changed = QtCore.Signal()
    manual_changed = QtCore.Signal()
    manual_flip_clicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("RoofBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(6)
        self._labels = {}
        self._addon_labels = {}
        self._manual_labels = {}
        self._manual_mode_key: str | None = None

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

        def addon_box(name, label, lo, hi, step, val, tip):
            sb = QtWidgets.QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setDecimals(2)
            sb.setSuffix(" m")
            sb.setValue(val)
            sb.setKeyboardTracking(False)
            sb.setToolTip(tip)
            sb.valueChanged.connect(lambda _v: self.addon_changed.emit())
            lab = QtWidgets.QLabel(label)
            lay.addWidget(lab)
            lay.addWidget(sb)
            self._addon_labels[name] = lab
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

        self.addon_title = QtWidgets.QLabel("")
        lay.addWidget(self.addon_title)
        addon_box("addon_width", "Width", 0.4, 20.0, 0.2, 2.4, "Add-on width (or type width,height)")
        addon_box("addon_depth", "Depth", 0.4, 20.0, 0.2, 2.6, "Add-on depth (or type width,depth,height)")
        addon_box("addon_height", "Height", 0.5, 15.0, 0.1, 1.6, "Add-on height (or type width,height)")

        self.clear_addons_btn = QtWidgets.QToolButton(text="Clear Dormers")
        self.clear_addons_btn.setObjectName("ClearAddonsBtn")
        self.clear_addons_btn.setToolTip("Remove all dormers and cupolas from this roof (one undo step)")
        self.clear_addons_btn.setCursor(Qt.PointingHandCursor)
        self.clear_addons_btn.clicked.connect(lambda: self.edited.emit("clear_addons", 1.0))
        lay.addWidget(self.clear_addons_btn)

        # Compact Manual Roof controls (shown ONLY in "wing" or "extrude" mode)
        self.manual_title = QtWidgets.QLabel("")
        self.manual_title.setObjectName("ManualRoofTitle")
        lay.addWidget(self.manual_title)

        kind_lab = QtWidgets.QLabel("Type")
        self.wing_kind = QtWidgets.QComboBox()
        self.wing_kind.setObjectName("ManualRoofKindCombo")
        self.wing_kind.setToolTip("Manual roof wing / profile type")
        self.wing_kind.currentIndexChanged.connect(lambda _i: self.manual_changed.emit())
        lay.addWidget(kind_lab)
        lay.addWidget(self.wing_kind)
        self._manual_labels["wing_kind"] = kind_lab

        def manual_box(name, obj_name, label, lo, hi, step, decimals, suffix, val, tip):
            sb = QtWidgets.QDoubleSpinBox()
            sb.setObjectName(obj_name)
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setDecimals(decimals)
            sb.setSuffix(suffix)
            sb.setValue(val)
            sb.setKeyboardTracking(False)
            sb.setToolTip(tip)
            sb.valueChanged.connect(lambda _v: self.manual_changed.emit())
            lab = QtWidgets.QLabel(label)
            lay.addWidget(lab)
            lay.addWidget(sb)
            self._manual_labels[name] = lab
            setattr(self, name, sb)
            return sb

        manual_box("wing_pitch", "ManualRoofPitchSpin", "Pitch", 1.0, 75.0, 1.0, 1, "°", 28.0,
                   "Manual roof pitch (degrees · typed: 30° or 30d)")
        manual_box("wing_overhang", "ManualRoofOverhangSpin", "Eaves", 0.0, 5.0, 0.05, 2, " m", 0.45,
                   "Overhang / cantilevered eaves distance (m)")
        manual_box("wing_eave_z", "ManualRoofEaveZSpin", "Eave Z", -100.0, 500.0, 0.1, 2, " m", 3.0,
                   "Eave elevation Z (auto-filled from first clicked surface; typed: z=4.5)")

        self.wing_flip_btn = QtWidgets.QToolButton(text="Flip / Turn")
        self.wing_flip_btn.setObjectName("ManualRoofFlipBtn")
        self.wing_flip_btn.setToolTip("Cycle slope edge (Shed), turn ridge 90° (Gable/Half-Hip), or flip profile slope")
        self.wing_flip_btn.setCursor(Qt.PointingHandCursor)
        self.wing_flip_btn.clicked.connect(self.manual_flip_clicked.emit)
        lay.addWidget(self.wing_flip_btn)

        self.note = QtWidgets.QLabel(roofs.HAND_MADE)
        lay.addWidget(self.note)
        self.hide()

    def boxes(self) -> list:
        return [getattr(self, n) for n in FIELDS]

    def addon_values(self) -> tuple[float, float, float]:
        return (float(self.addon_width.value()), float(self.addon_depth.value()), float(self.addon_height.value()))

    def set_addon_values(self, width: float, depth: float, height: float) -> None:
        for sb, val in ((self.addon_width, width), (self.addon_depth, depth), (self.addon_height, height)):
            sb.blockSignals(True)
            sb.setValue(float(val))
            sb.blockSignals(False)

    def set_manual_mode(
        self,
        mode: str,
        *,
        kind: str,
        pitch: float,
        overhang: float,
        eave_z: float,
    ) -> None:
        """Populate manual roof wing/profile controls without firing change signals."""
        items = (
            [(k, roof_manual.WING_LABELS[k]) for k in roof_manual.WING_KINDS]
            if mode == "wing"
            else [(k, roof_manual.PROFILE_LABELS[k]) for k in roof_manual.PROFILE_KINDS]
        )
        self.wing_kind.blockSignals(True)
        if self._manual_mode_key != mode or self.wing_kind.count() != len(items):
            self.wing_kind.clear()
            for key, label in items:
                self.wing_kind.addItem(label, key)
            self._manual_mode_key = mode
        idx = self.wing_kind.findData(kind)
        if idx >= 0:
            self.wing_kind.setCurrentIndex(idx)
        self.wing_kind.blockSignals(False)

        for sb, val in (
            (self.wing_pitch, pitch),
            (self.wing_overhang, overhang),
            (self.wing_eave_z, eave_z),
        ):
            sb.blockSignals(True)
            sb.setValue(float(val))
            sb.blockSignals(False)
        self.wing_pitch.setEnabled(not (mode == "wing" and kind == "flat"))

    def manual_values(self) -> dict:
        return {
            "kind": str(self.wing_kind.currentData() or "gable"),
            "pitch": float(self.wing_pitch.value()),
            "overhang": float(self.wing_overhang.value()),
            "eave_z": float(self.wing_eave_z.value()),
        }

    def show_piece(self, piece, addon_mode: str | None = None, manual_mode: str | None = None) -> None:
        """Fill the boxes from roof *piece*, showing those its type has; in *addon_mode* (dormer/hip_dormer/cupola)
        show compact Width/Depth/Height controls; in *manual_mode* (wing/extrude) show compact manual roof controls."""
        has_addons = piece is not None and bool(piece.spec.extra.get("addons"))
        in_manual = manual_mode in MANUAL_BAR_MODES
        in_addon = (not in_manual) and (addon_mode in ADDON_MODES)

        self.manual_title.setText(f"{CHIP_TEXT[manual_mode]}:" if in_manual else "")
        self.manual_title.setVisible(in_manual)
        for name in ("wing_kind", "wing_pitch", "wing_overhang", "wing_eave_z"):
            getattr(self, name).setVisible(in_manual)
            self._manual_labels[name].setVisible(in_manual)
        self.wing_flip_btn.setVisible(in_manual)

        self.addon_title.setText(f"{CHIP_TEXT[addon_mode]}:" if in_addon else "")
        self.addon_title.setVisible(in_addon)
        for name in ("addon_width", "addon_depth", "addon_height"):
            getattr(self, name).setVisible(in_addon)
            self._addon_labels[name].setVisible(in_addon)

        if in_manual or in_addon or piece is None:
            for name in FIELDS:
                getattr(self, name).setVisible(False)
                self._labels[name].setVisible(False)
            self.turn_btn.setVisible(False)
            self.note.setVisible(False)
            self.clear_addons_btn.setVisible((not in_manual) and has_addons)
            self.adjustSize()
            return

        spec = piece.spec
        hand = not piece.parametric
        flat = spec.kind == "flat"
        sloped = not flat and spec.kind != "drawn"  # a drawn roof's ridge is drawn again, not typed
        shown = {"pitch": sloped, "ridge": sloped, "overhang": True, "thickness": True, "parapet": flat}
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
        self.turn_btn.setVisible(not hand and spec.kind not in ("flat", "pyramid", "drawn"))
        self.clear_addons_btn.setVisible(has_addons)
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


def _segment_px(p, a, b) -> float:
    """Screen distance from point *p* to the segment a-b (pixels)."""
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


class RoofTools(LiveBuilding, RoofManualTools):
    def _init_roof_tools(self):
        kind = str(store.settings().value(SHAPE_KEY, "gable") or "gable")
        self.roof_kind = kind if kind in ROOF_CHIPS else "gable"
        self.roof_editing = None  # the building whose roof the tool is editing
        self._roof_drag = None  # a handle being dragged: {"h", "x0", "y0", "base", "field", "dir", "v0", "value"}
        self._roof_last = None  # the drag just made, which a typed value replaces: {"bid", "field", "base"}
        self._roof_draw = None  # Draw under way: {"bid", "pts": [xy], "stage": "points" | "lift", "F", "eave", "z"}
        self._roof_addon_dims = {k: list(v) for k, v in ADDON_DEFAULTS.items()}
        self._roof_addon_cache = None  # hover preview cache key so unchanged positions don't rebuild geometry
        self._roof_addon_hover_pos = None  # last (x, y) screen position hovered in add-on mode
        self._roof_autofold = None  # Autofold drag under way
        self._roof_autofold_last = None  # last Autofold drag, amendable by typing an exact distance in VCB
        self._init_manual_roof_tools()
        host = self.plotter.interactor.parentWidget() if hasattr(self.plotter, "interactor") else self
        self.roof_chips = RoofChips(host)
        self.roof_chips.set_index(ROOF_CHIPS.index(self.roof_kind))
        self.roof_chips.changed.connect(lambda i: self.choose_roof_kind(ROOF_CHIPS[i]))
        self.roof_bar = RoofBar(host)
        self.roof_bar.edited.connect(self._roof_bar_edited)
        self.roof_bar.addon_changed.connect(self._roof_addon_bar_changed)
        self.roof_bar.manual_changed.connect(self._manual_roof_bar_changed)
        self.roof_bar.manual_flip_clicked.connect(self._manual_roof_flip)
        if self.roof_kind in ADDON_MODES:
            self.roof_bar.set_addon_values(*self._roof_addon_dims[self.roof_kind])
        elif self.roof_kind in MANUAL_BAR_MODES:
            self._manual_roof_sync_bar()
        glass = getattr(self, "glass", None)
        if glass is not None:
            glass.attach(self.roof_chips, 12, blur_radius=10)
            glass.attach(self.roof_bar, 12, blur_radius=10)
        self._roof_keys = _RoofKeys(self)
        if hasattr(self.plotter, "interactor"):
            self.plotter.interactor.installEventFilter(self._roof_keys)
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        self._roof_obs = {}
        if iren is not None:  # handle drags: before the camera tools (20) and Walk (25), as the Cut tool's pencil
            self._roof_obs = {
                "press": iren.AddObserver("LeftButtonPressEvent", self._roof_vtk_press, 26.0),
                "move": iren.AddObserver("MouseMoveEvent", self._roof_vtk_move, 26.0),
                "release": iren.AddObserver("LeftButtonReleaseEvent", self._roof_vtk_release, 26.0),
            }

    # ------------------------------------------------------------------ the type chosen
    def choose_roof_kind(self, kind: str, apply: bool = False) -> None:
        """Put *kind* on with the next click; with *apply* (Tab) the roof being edited changes to it now (one undo
        step)."""
        if kind not in ROOF_CHIPS:
            return
        if kind != "drawn":
            self._roof_draw_drop()
        if kind not in ADDON_MODES:
            self._roof_addon_preview_clear()
        if kind != "autofold":
            self._roof_autofold_drop()
        if kind != self.roof_kind:
            self._manual_roof_drop()
        self.roof_kind = kind
        store.settings().setValue(SHAPE_KEY, kind)
        if self.roof_chips.index() != ROOF_CHIPS.index(kind):
            self.roof_chips.set_index(ROOF_CHIPS.index(kind))
        if kind in ADDON_MODES:
            self.roof_bar.set_addon_values(*self._roof_addon_dims[kind])
        elif kind in MANUAL_BAR_MODES:
            self._manual_roof_sync_bar()
        if self.click_mode == "roof":
            self._hint(f"Roof · {CHIP_TEXT[kind]}: {KIND_HINTS[kind]} · click a building · Tab: the next type")
        b = self._roof_edited_building() if apply and self.click_mode == "roof" else None
        if b is not None and kind in roofs.KINDS and (b.roof is None or b.roof.spec.kind != kind):
            self._roof_put(b, kind)
        else:
            self._roof_bar_update()

    def next_roof_kind(self) -> None:
        """Tab: the next type, put on the roof being edited."""
        i = ROOF_CHIPS.index(self.roof_kind)
        self.choose_roof_kind(ROOF_CHIPS[(i + 1) % len(ROOF_CHIPS)], apply=True)

    # ------------------------------------------------------------------ hooks from gui.py
    def _roof_mode_changed(self, mode):
        """set_mode: editing stops; the chips show while Roof is the tool."""
        self._roof_drop()
        self._roof_draw_drop()
        self._roof_addon_preview_clear()
        self._roof_autofold_drop()
        self._manual_roof_drop()
        self._roof_last = None
        self._roof_autofold_last = None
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
            if hasattr(chips, "reflow"):
                chips.reflow(max(240, free.width() - 16))
            size = chips.sizeHint()
            w = min(size.width(), max(1, free.width() - 8))
            chips.setGeometry(free.left() + max(0, (free.width() - w) // 2), top, w, size.height())
            top += size.height() + BAR_GAP
        if bar is not None and bar.isVisible():
            size = bar.sizeHint()
            w = min(size.width(), max(1, free.width() - 8))
            bar.setGeometry(free.left() + max(0, (free.width() - w) // 2), top, w, size.height())

    def _roof_busy(self) -> bool:
        """Esc stops editing (or drawing/autofolding/manual sculpting) first (navigation._tool_busy)."""
        return self.click_mode == "roof" and (
            self.roof_editing is not None
            or self._roof_draw is not None
            or getattr(self, "_roof_autofold", None) is not None
            or self._manual_roof_busy()
        )

    def escape_roof(self) -> None:
        """Esc: stop editing the roof (the tool stays); a drag, autofold, preview or drawing under way is dropped."""
        self._roof_drop()
        self._roof_draw_drop()
        self._roof_addon_preview_clear()
        self._roof_autofold_drop()
        self._manual_roof_drop()
        self._roof_last = None
        self._roof_autofold_last = None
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
        """Show the value bar for the roof being edited (or selected), manual wing/extrude controls, or add-on size controls."""
        bar = getattr(self, "roof_bar", None)
        if bar is None:
            return
        b = self._roof_edited_building()
        self._roof_handles_draw(b if self.click_mode == "roof" else None)
        manual_mode = self.roof_kind if (self.click_mode == "roof" and self.roof_kind in MANUAL_BAR_MODES) else None
        if manual_mode is not None:
            self._manual_roof_sync_bar()
            bar.show_piece(None, addon_mode=None, manual_mode=manual_mode)
            bar.show()
            bar.raise_()
            self._place_roof_chips()
            return
        addon_mode = self.roof_kind if (self.click_mode == "roof" and self.roof_kind in ADDON_MODES) else None
        if addon_mode is not None:
            bar.set_addon_values(*self._roof_addon_dims[addon_mode])
            bar.show_piece(b.roof if b is not None else None, addon_mode=addon_mode, manual_mode=None)
            bar.show()
            bar.raise_()
            self._place_roof_chips()
            return
        if b is None or b.roof is None:
            bar.hide()
            return
        bar.show_piece(b.roof, addon_mode=None, manual_mode=None)
        bar.show()
        bar.raise_()
        self._place_roof_chips()

    def _roof_say(self, msg: str) -> None:
        self.statusBar().showMessage(msg)
        self._hint(msg)

    def _roof_put(self, b, kind: str, hit=None) -> bool:
        """Put a *kind* roof on building *b* (one undo step), keeping the old roof's eaves, thickness and turn; with
        *hit* (a click on another block of it than the roof's) on that block, which then has a roof of its own."""
        spec = RoofSpec(kind)
        if b.roof is not None and b.roof.parametric:
            old = b.roof.spec
            spec = replace(spec, overhang=old.overhang, thickness=old.thickness,
                           turn=old.turn if hit is None else False)
        self._roof_last = None
        count = len(self.project.buildings)
        try:
            nb = (self.project.set_roof(b.id, spec) if hit is None else
                  self.project.put_roof_at(b.id, spec, hit["pos"], hit["normal"]))
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False
        self.roof_editing = nb.id if self.click_mode == "roof" else self.roof_editing
        self._after_model_change(select=[nb.id])
        note = getattr(self.project, "last_roof_note", "")
        apart = len(self.project.buildings) > count
        self.statusBar().showMessage(note or f"{roofs.LABELS[kind]} roof on " + (
            f"this block, now building #{nb.id}; the other roof stays" if apart and nb.id != b.id else
            f"building #{nb.id}; the block with the other roof is now building #{max(x.id for x in self.project.buildings)}"
            if apart else f"building #{nb.id}") + " · Ctrl+Z to undo")
        self._roof_bar_update()
        if hasattr(self, "_pet_react"):
            self._pet_react("roof")
        return True

    def _roof_click(self, x, y, ctrl=False) -> bool:
        """A click in the Roof tool: the building under the mouse gets the lit type and becomes the one edited."""
        if self._roof_draw is not None:  # the next point of a drawn ridge, or its height
            return self._roof_draw_click(x, y, None)
        if self.roof_kind in MANUAL_MODES or self._manual_roof_busy():
            return self._manual_roof_click(x, y, ctrl)
        hit = self._model_hit(x, y)
        bid = None if hit is None else hit.get("bid")
        if bid is None:
            self._hint("Click a building to put a roof on it")
            return False
        b = self.project.building(int(bid))
        if b is None:
            return False
        editable = getattr(self, "_editable", None)  # shut inside a closed group: refused, with a hint (as Push/Pull)
        if editable is not None and not editable(b.id):
            return True
        if self.roof_kind == "drawn":
            draw = getattr(self, "_roof_draw_click", None)
            return bool(draw(x, y, hit)) if draw is not None else False
        if self.roof_kind in ADDON_MODES:
            return self._roof_addon_click(b, x, y, hit)
        if self.roof_kind == "autofold":
            self.roof_editing = b.id
            self._after_model_change(select=[b.id])
            self._roof_bar_update()
            self._hint("Fold / Pull · drag any roof vertex or ridge up/sideways to auto-fold")
            return True
        from .. import roof_blocks

        if not hit.get("roof") and roof_blocks.other_block(b, hit["pos"], hit["normal"]) is not None:
            return self._roof_put(b, self.roof_kind, hit)  # another block of it than the one with the roof
        was = self.roof_editing
        if was != b.id:
            self._roof_last = None
        self.roof_editing = b.id
        hand = b.roof is not None and not b.roof.parametric
        if b.roof is not None and (b.roof.spec.kind == self.roof_kind or (hand and was != b.id)):
            self._after_model_change(select=[b.id])  # its own type, or a first click on a hand-made one: edit it
            if hand:
                self._hint(roofs.HAND_MADE + f" · click it again to put a {CHIP_TEXT[self.roof_kind]} roof on")
            self._roof_bar_update()
            return True
        return self._roof_put(b, self.roof_kind)

    def _roof_change(self, b, amend=None, **settings) -> bool:
        """change_roof(**settings) as one undo step; with *amend* (a drag just made) in place of that drag's value,
        in its step."""
        if amend is None:
            self._roof_last = None
        try:
            if amend is not None:
                self.project.change_roof(b.id, checkpoint=False, base=amend["base"], **settings)
            else:
                self.project.change_roof(b.id, **settings)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            self._roof_bar_update()
            return False
        self._after_model_change(select=[b.id])
        self._roof_bar_update()
        if hasattr(self, "_pet_react"):
            self._pet_react("roof")
        return True

    def _roof_bar_edited(self, name: str, value: float) -> None:
        b = self._roof_edited_building()
        if b is None or b.roof is None:
            return
        if name == "clear_addons":
            self.clear_edited_roof_addons()
        elif name == "turn":
            self._roof_change(b, turn=not b.roof.spec.turn)
        else:
            self._roof_change(b, **{FIELDS[name]: float(value)})

    def _roof_typed(self, text) -> bool:
        """A value typed while a roof is edited: 30° / 30d the pitch, a plain number the ridge height (or what was
        last dragged); in Dormer/Hip Dormer/Cupola mode: width,height or width,depth,height; after Autofold: dz."""
        if self._roof_draw is not None:  # Enter ends the points; a number is the height
            return self._roof_draw_typed(text)
        if self.click_mode == "roof" and (self.roof_kind in MANUAL_MODES or self._manual_roof_busy()):
            return self._manual_roof_typed(text)
        text = text.strip()
        if self.click_mode == "roof" and self.roof_kind in ADDON_MODES:
            return self._roof_addon_typed(text)
        if (self.click_mode == "roof" and self.roof_kind == "autofold"
                and getattr(self, "_roof_autofold_last", None) is not None and text):
            return self._roof_autofold_typed(text)
        b = self._roof_edited_building()
        if b is None or b.roof is None:
            return False
        from .. import cad

        if not text:
            return False
        last = self._roof_last if self._roof_last is not None and self._roof_last["bid"] == b.id else None
        try:
            if text[-1] in "°dD":
                pitch = float(text[:-1].strip())
                amend = last if last is not None and last["field"] == "rise" else None  # the ridge just dragged
                return self._roof_change(b, amend=amend, pitch=pitch) or True
            value = cad.parse_length(text)
        except ValueError:
            self._hint("Type a pitch (30° or 30d) or a number of metres")
            return True
        if last is not None:  # in place of the drag's value, in its undo step
            return self._roof_change(b, amend=last, **{last["field"]: float(value)}) or True
        return self._roof_change(b, rise=float(value)) or True

    def delete_edited_roof(self) -> bool:
        """Delete in the Roof tool: take the roof being edited off (one undo step)."""
        if self.click_mode != "roof" or self.roof_editing is None:
            return False
        b = self.project.building(self.roof_editing)
        self.roof_editing = None
        self._roof_last = None
        if b is None or b.roof is None:
            self._roof_bar_update()
            return False
        try:
            self.project.delete_roof(b.id)
        except ValueError as e:
            self._roof_say(str(e))
            return False
        self._after_model_change(select=[b.id])
        self._roof_say(f"The roof of building #{b.id} is off; its walls stay (Ctrl+Z to undo)")
        self._roof_bar_update()
        return True

    def edit_roof_with_tool(self, bid) -> None:
        """The right-click menu's "Roof tool…": the Roof tool, editing building *bid*'s roof."""
        self.set_mode("roof")
        b = self.project.building(int(bid))
        editable = getattr(self, "_editable", None)
        if b is not None and b.roof is not None and (editable is None or editable(b.id)):
            self.roof_editing = b.id
            if b.roof.spec.kind in ROOF_CHIPS and b.roof.spec.kind != self.roof_kind:
                self.roof_kind = b.roof.spec.kind  # its own type lit, without changing it
                self.roof_chips.set_index(ROOF_CHIPS.index(b.roof.spec.kind))
            self._roof_bar_update()

    # ------------------------------------------------------------------ handles: the ridge and the eaves
    def _roof_screen(self, p) -> tuple:
        """World point *p* on the screen (display pixels, y up as VTK has it)."""
        from ..gui import _world_to_display

        return _world_to_display(self.plotter, np.asarray(p, float))

    def _roof_handle_lines(self, piece) -> list:
        """[(kind, points (n, 3), extra)] of *piece*: its ridge (or peak) and each eaves edge (extra: (p, q, out))."""
        out = []
        ridge = piece.ridge_line() if piece.spec.kind != "drawn" else None  # a drawn ridge: draw it again
        if ridge is not None and len(ridge):
            out.append(("ridge", np.asarray(ridge, float), None))
        for e in piece.eave_edges():
            out.append(("eave", np.array([e[0], e[1]], float), e))
        return out

    def _roof_handles_draw(self, b) -> None:
        """The handles of building *b*'s roof (lines; the ridge's ends and a peak as dots), or none.
        In Autofold mode, shows top vertices and edges (plus flat-roof center apex) even on custom roofs."""
        plotter = self.plotter
        plotter.remove_actor("roof_handles", render=False)
        plotter.remove_actor("roof_handle_dots", render=False)
        if b is None or b.roof is None or getattr(self, "is_presenting", False):
            return
        if self.roof_kind == "autofold":
            self._roof_autofold_handles_draw(b.roof)
            return
        if not b.roof.parametric:
            return
        import pyvista as pv

        from ..gui import lines_mesh

        lines, dots = [], []
        for kind, pts, _e in self._roof_handle_lines(b.roof):
            if len(pts) >= 2:
                lines.append(pts)
            if kind == "ridge":
                dots += list(pts)
        colour = getattr(getattr(self, "view_style", None), "highlight", HANDLE_COLOUR)
        if lines:
            plotter.add_mesh(lines_mesh(lines), color=colour, line_width=4, name="roof_handles", pickable=False,
                             reset_camera=False, lighting=False)
        if dots:
            plotter.add_mesh(pv.PolyData(np.asarray(dots, float)), color=colour, point_size=11,
                             render_points_as_spheres=True, name="roof_handle_dots", pickable=False,
                             reset_camera=False, lighting=False)

    def _roof_handle_at(self, x, y):
        """{"kind": "ridge" | "eave", "bid", "point", "edge"} for the handle within GRAB_PX of (x, y) on the roof
        being edited (the ridge first), else None. A hand-made roof has none."""
        if self.click_mode != "roof" or self.roof_editing is None:
            return None
        b = self.project.building(self.roof_editing)
        if b is None or b.roof is None or not b.roof.parametric:
            return None
        best = None
        for kind, pts, e in self._roof_handle_lines(b.roof):
            px = [np.asarray(self._roof_screen(p), float) for p in pts]
            if len(px) == 1:
                dist = float(np.linalg.norm(px[0] - (x, y)))
            else:
                dist = min(_segment_px((x, y), a, c) for a, c in zip(px, px[1:]))
            if dist <= GRAB_PX and (best is None or (kind, dist) < (best[0], best[1])):
                best = (kind, dist, pts, e)
        if best is None:
            return None
        kind, _dist, pts, e = best
        return {"kind": kind, "bid": b.id, "point": pts.mean(axis=0), "edge": e}

    # ------------------------------------------------------------------ dragging a handle
    def _roof_press(self, x, y) -> bool:
        """A press on a handle of the roof being edited starts a drag (nothing changes until the mouse moves)."""
        if self.roof_kind == "autofold":
            return self._roof_autofold_press(x, y)
        if self.roof_kind in ADDON_MODES or self.roof_kind in MANUAL_MODES:
            return False
        h = self._roof_handle_at(x, y)
        if h is None:
            return False
        b = self.project.building(h["bid"])
        spec = b.roof.spec
        d = {"h": h, "x0": float(x), "y0": float(y), "base": self.project.building_pose([b.id]), "field": None,
             "dir": None, "v0": None, "value": None}
        if h["kind"] == "eave":
            d.update(field="overhang", dir=np.asarray(h["edge"][2], float), v0=float(spec.overhang))
        self._roof_drag = d
        return True

    def _roof_drag_move(self, x, y) -> bool:
        d = self._roof_drag
        if d is None:
            return False
        move = np.array([x - d["x0"], y - d["y0"]], float)
        b0 = d["base"]["buildings"][d["h"]["bid"]]
        spec = b0.roof.spec
        point = np.asarray(d["h"]["point"], float)
        if d["field"] is None:  # a ridge: the first pixels decide up / down or across
            if np.linalg.norm(move) < DECIDE_PX:
                return True
            up = np.array([0.0, 0.0, 1.0])
            _c, _a, across2, _l, _w = b0.roof.axes()
            across = np.array([across2[0], across2[1], 0.0])
            can_move = spec.kind not in ("shed", "drawn")

            def lean(w):
                s = np.subtract(self._roof_screen(point + w), self._roof_screen(point))
                n = np.linalg.norm(s) * np.linalg.norm(move)
                return abs(float(np.dot(s, move))) / n if n > 1e-9 else 0.0

            if can_move and lean(across) > lean(up):
                d.update(field="shift", dir=across, v0=float(spec.shift))
            else:
                rise = spec.rise if spec.rise is not None else b0.roof.top() - b0.roof.eave
                d.update(field="rise", dir=up, v0=float(rise))
        s = np.subtract(self._roof_screen(point + d["dir"]), self._roof_screen(point))
        if float(np.dot(s, s)) < 1e-9:
            return True
        value = d["v0"] + float(np.dot(move, s) / np.dot(s, s))
        if d["field"] == "rise":
            value = max(value, 0.05)
        elif d["field"] == "overhang":
            value = max(value, 0.0)
        value = round(value, 3)
        try:
            nb = self.project.roof_preview(b0.id, base=d["base"], **{d["field"]: value})
        except (FaceError, ValueError) as e:
            self._hint(str(e))
            return True
        d["value"] = value
        self._roof_live(nb)
        self._hint(DRAG_WORDS[d["field"]].format(value) + " · let go to keep it, then type an exact value")
        return True

    def _roof_live(self, nb) -> None:
        """Draw building *nb* (its walls and a roof not yet put on) in place of the building, and its handles."""
        from ..outlines import extrude_buildings

        bm = extrude_buildings([nb])
        self._live_show(nb.id, bm.vertices, bm.faces, bm.kinds, solid=roofs.whole(nb))
        self._roof_handles_draw(nb)

    def _roof_release(self, x, y) -> bool:
        d = self._roof_drag
        if d is None:
            return False
        self._roof_drag = None
        self._live_clear()
        bid = d["h"]["bid"]
        if d["field"] is None or d["value"] is None:  # no drag: nothing changes
            self._roof_bar_update()
            self.plotter.render()
            return True
        try:
            self.project.change_roof(bid, **{d["field"]: d["value"]})
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            self._roof_bar_update()
            self.plotter.render()
            return True
        self._roof_last = {"bid": bid, "field": d["field"], "base": d["base"]}
        self._after_model_change(select=[bid])
        self._roof_bar_update()
        self.statusBar().showMessage(DRAG_WORDS[d["field"]].format(d["value"]).capitalize()
                                     + " · type a value to make it exact · Ctrl+Z to undo")
        if hasattr(self, "_pet_react"):
            self._pet_react("roof")
        return True

    def _roof_drop(self) -> None:
        """Forget a drag under way: the building is drawn as it is again."""
        if getattr(self, "_roof_drag", None) is None:
            return
        self._roof_drag = None
        self._live_clear()

    def _roof_project_changed(self) -> None:
        """New, or another project opened: a drag or drawing under way is dropped and no roof is being edited (the
        building ids start again, so the old one would be another building)."""
        self._roof_interrupted()
        self._roof_addon_preview_clear()
        self._manual_roof_drop()
        self.roof_editing = None
        self._roof_last = None
        self._roof_autofold_last = None
        self._roof_bar_update()

    def _roof_interrupted(self) -> bool:
        """Undo, Redo or another project: a drag, autofold, manual sculpting or drawing under way is dropped (nothing
        is undone then), and a typed value no longer replaces the last drag. Whether one was dropped."""
        self._roof_last = None
        self._roof_autofold_last = None
        if self._manual_roof_interrupted():
            return True
        if getattr(self, "_roof_autofold", None) is not None:
            self._roof_autofold_drop()
            self._roof_bar_update()
            self.plotter.render()
            self._hint("The roof autofold was cancelled")
            return True
        if getattr(self, "_roof_draw", None) is not None:
            self._roof_draw_drop()
            self.plotter.render()
            self._hint("The roof drawing was cancelled")
            return True
        if getattr(self, "_roof_drag", None) is None:
            return False
        self._roof_drop()
        self._roof_bar_update()
        self.plotter.render()
        self._hint("The roof drag was cancelled")
        return True

    # ---- the VTK side (gui.py's interactor)
    def _roof_abort(self, name):
        self.plotter.iren.interactor.GetCommand(self._roof_obs[name]).SetAbortFlag(1)

    def _roof_in_view(self, x, y) -> bool:
        view_at = getattr(self, "_view_at", None)
        return not getattr(self, "is_presenting", False) and (view_at is None or view_at(x, y) is self.main_view)

    def _roof_vtk_press(self, obj, _event):
        if self.click_mode != "roof":
            return
        x, y = obj.GetEventPosition()
        if self._roof_in_view(x, y) and self._roof_press(x, y):
            self._roof_abort("press")

    def _roof_vtk_move(self, obj, _event):
        if self._roof_draw is not None and self.click_mode == "roof":  # the line follows the mouse; the view still can
            self._roof_draw_move(*obj.GetEventPosition())
            return
        if self.click_mode == "roof" and self._manual_roof_busy():
            self._manual_roof_move(*obj.GetEventPosition())
            return
        if getattr(self, "_roof_autofold", None) is not None:
            if self._roof_autofold_move(*obj.GetEventPosition()):
                self._roof_abort("move")
            return
        if self._roof_drag is not None:
            if self._roof_drag_move(*obj.GetEventPosition()):
                self._roof_abort("move")
            return
        if self.click_mode == "roof" and self.roof_kind in ADDON_MODES:
            x, y = obj.GetEventPosition()
            if self._roof_in_view(x, y):
                self._roof_addon_hover(x, y)

    def _roof_vtk_release(self, obj, _event):
        if getattr(self, "_roof_autofold", None) is not None:
            if self._roof_autofold_release(*obj.GetEventPosition()):
                self._roof_abort("release")
            return
        if self._roof_drag is None:
            return
        if self._roof_release(*obj.GetEventPosition()):
            self._roof_abort("release")

    # ------------------------------------------------------------------ Draw: the ridge clicked, then lifted
    def _roof_plane_point(self, x, y, z):
        """Where the mouse at (x, y) meets the level plane at height *z* (plan x, y), or None."""
        from ..modeling import ray_plane_z

        o, d = self._display_ray(x, y)
        p = ray_plane_z(o, d, z)
        return None if p is None else np.asarray(p, float)[:2]

    def _roof_draw_click(self, x, y, hit) -> bool:
        """Draw: a click starts the ridge on the building clicked, adds a point, ends the points (a second click on
        the last one), or, once lifted, puts the roof on."""
        d = self._roof_draw
        if d is None:
            bid = None if hit is None else hit.get("bid")
            b = None if bid is None else self.project.building(int(bid))
            if b is None:
                return False
            from .. import roof_blocks

            other = None if hit.get("roof") else roof_blocks.other_block(b, hit["pos"], hit["normal"])
            near = None if b.roof is None else (b.roof.outline, b.roof.eave)
            F, eave = (roof_blocks.seat(b, other) if other is not None else
                       roofs.walls_top(b.solid, b.polygon, b.roof_z, near=near))
            d = {"bid": b.id, "pts": [], "stage": "points", "F": F, "eave": float(eave), "z": None,
                 "at": None if other is None else (hit["pos"], hit["normal"])}
            if not self._roof_draw_add(d, x, y):
                return True
            self._roof_draw = d
            self._roof_draw_show()
            self._hint("Draw · click the next ridge point, or Enter (one point: a peak)")
            return True
        if d["stage"] == "lift":
            if d["z"] is None:
                self._roof_draw_move(x, y)
            return self._roof_draw_finish(d["z"]) or True
        xy = self._roof_plane_point(x, y, d["eave"])
        if xy is not None and d["pts"] and np.hypot(*(self._roof_draw_snap(d, xy) - d["pts"][-1])) < 0.05:
            return self._roof_draw_lift() or True  # the last point again: a double click ends the points
        if self._roof_draw_add(d, x, y):
            self._roof_draw_show()
        return True

    def _roof_draw_add(self, d, x, y) -> bool:
        """The point under the mouse on the walls' top, snapped onto a wall near it; refused outside the walls."""
        xy = self._roof_plane_point(x, y, d["eave"])
        if xy is None:
            return False
        xy = self._roof_draw_snap(d, xy)
        inside = d["F"].buffer(1e-6)
        from shapely.geometry import LineString, Point

        path = LineString([*d["pts"], xy]) if d["pts"] else Point(*xy)
        if not inside.covers(path) or (d["pts"] and not path.is_simple):
            self._hint(roofs._DRAW_REFUSED)
            return False
        d["pts"].append(np.asarray(xy, float))
        return True

    @staticmethod
    def _roof_draw_snap(d, xy) -> np.ndarray:
        """A ridge point as clicked, tidied: onto a wall near it (a gable end), else onto the walls' middle line near
        it, and in line with the last point when the side between them is nearly square to the walls (a clean
        hip from rough clicks)."""
        xy = np.asarray(xy, float)
        on_wall = roofs.snap_ridge_point(d["F"], xy)
        if np.hypot(*(on_wall - xy)) > 1e-9:
            return on_wall
        c, a, b, _l, _w = roofs._axes(d["F"], False)
        c, a, b = (np.asarray(v, float) for v in (c, a, b))
        for along, off in ((a, b), (b, a)):  # the middle lines, along each way of the walls
            t = float(np.dot(xy - c, off))
            if abs(t) <= MIDDLE_SNAP:
                xy = xy - t * off
        if d["pts"]:
            prev = np.asarray(d["pts"][-1], float)
            v = xy - prev
            n = float(np.hypot(*v))
            for axis in (a, b):
                if n > 1e-6 and abs(float(np.dot(v, axis))) / n >= np.cos(np.radians(SQUARE_SNAP)):
                    xy = prev + float(np.dot(v, axis)) * axis
                    break
        return xy

    def _roof_draw_show(self, extra=None) -> None:
        """The ridge drawn so far, a line just above the walls' top (and on to the mouse)."""
        from ..gui import lines_mesh

        d = self._roof_draw
        self.plotter.remove_actor("roof_draw", render=False)
        if d is None:
            return
        pts = [*d["pts"], *([extra] if extra is not None else [])]
        z = d["eave"] + 0.05
        ring = np.array([[p[0], p[1], z] for p in pts], float)
        if len(ring) == 1:  # a peak: a small cross
            c = ring[0]
            lines = [np.array([c - (0.3, 0, 0), c + (0.3, 0, 0)]), np.array([c - (0, 0.3, 0), c + (0, 0.3, 0)])]
        else:
            lines = [ring]
        colour = getattr(getattr(self, "view_style", None), "highlight", HANDLE_COLOUR)
        self.plotter.add_mesh(lines_mesh(lines), color=colour, line_width=4, name="roof_draw", pickable=False,
                              reset_camera=False, lighting=False)
        self.plotter.render()

    def _roof_draw_move(self, x, y) -> None:
        """The mouse moved while drawing: the line runs on to it; once lifted, the roof follows its height."""
        d = self._roof_draw
        if d is None:
            return
        if d["stage"] == "points":
            xy = self._roof_plane_point(x, y, d["eave"])
            if xy is not None:
                self._roof_draw_show(self._roof_draw_snap(d, xy))
            return
        p0 = np.array([*d["pts"][0], d["eave"]])
        s0 = np.asarray(self._roof_screen(p0), float)
        up = np.asarray(self._roof_screen(p0 + (0.0, 0.0, 1.0)), float) - s0
        if float(np.dot(up, up)) < 1e-9:
            return
        h = round(float(np.dot(np.array([x, y], float) - s0, up) / np.dot(up, up)), 2)
        if h <= 0.05:
            self._hint("Move up for the ridge's height above the eaves")
            return
        b = self.project.building(d["bid"])
        try:
            piece = roofs.build(self._roof_draw_spec(d, h), d["F"], d["eave"])
        except (FaceError, ValueError) as e:
            self._hint(str(e))
            return
        d["z"] = h
        self._roof_live(replace(b, roof=piece, top_z=max(b.top_z or 0.0, piece.top())))
        self._hint(f"Ridge {h:.2f} m above the eaves · click, or type the height")

    def _roof_draw_spec(self, d, h: float):
        old = self.project.building(d["bid"]).roof
        spec = RoofSpec("drawn", ridge=tuple((float(p[0]), float(p[1]), d["eave"] + float(h)) for p in d["pts"]))
        if old is not None and old.parametric:
            spec = replace(spec, overhang=old.spec.overhang, thickness=old.spec.thickness)
        return spec

    def _roof_draw_lift(self) -> bool:
        """Enter (or the last point clicked again): the points are done; now the height."""
        d = self._roof_draw
        if d is None or d["stage"] != "points" or not d["pts"]:
            return False
        d["stage"] = "lift"
        self._hint("Draw · move the mouse up for the ridge's height and click, or type it (metres above the eaves)")
        return True

    def _roof_draw_typed(self, text) -> bool:
        d = self._roof_draw
        text = text.strip()
        if d["stage"] == "points":
            if text:
                self._hint("Click the ridge points first, then Enter")
                return True
            return self._roof_draw_lift() or True
        if not text:
            return self._roof_draw_finish(d["z"]) or True
        from .. import cad

        try:
            h = cad.parse_length(text)
        except ValueError:
            self._hint("Type the ridge's height above the eaves, e.g. 2.5")
            return True
        return self._roof_draw_finish(h) or True

    def _roof_draw_finish(self, h) -> bool:
        """Put the drawn roof on at *h* above the eaves (one undo step); the drawing ends."""
        d = self._roof_draw
        if h is None:
            self._hint("Move the mouse up for the ridge's height, or type it")
            return False
        try:
            spec = self._roof_draw_spec(d, float(h))
            nb = (self.project.set_roof(d["bid"], spec) if d.get("at") is None else
                  self.project.put_roof_at(d["bid"], spec, *d["at"]))
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False
        self._roof_draw_drop()
        self._roof_last = None
        self.roof_editing = nb.id
        self._after_model_change(select=[nb.id])
        note = getattr(self.project, "last_roof_note", "")
        self.statusBar().showMessage(note or f"Drawn roof on building #{nb.id} · Ctrl+Z to undo")
        self._roof_bar_update()
        if hasattr(self, "_pet_react"):
            self._pet_react("roof")
        return True

    def _roof_draw_drop(self) -> None:
        """Forget a drawing under way: its line and live roof go."""
        if getattr(self, "_roof_draw", None) is None:
            return
        self._roof_draw = None
        self._live_clear()
        self.plotter.remove_actor("roof_draw", render=False)

    # ------------------------------------------------------------------ Architectural add-ons (Dormer / Hip Dormer / Cupola)
    def _roof_addon_size(self, mode: str | None = None) -> tuple[float, float, float]:
        mode = mode or self.roof_kind
        dims = self._roof_addon_dims.get(mode, list(ADDON_DEFAULTS["dormer"]))
        return float(dims[0]), float(dims[1]), float(dims[2])

    def _roof_addon_bar_changed(self) -> None:
        if self.roof_kind not in ADDON_MODES:
            return
        w, d, h = self.roof_bar.addon_values()
        self._roof_addon_dims[self.roof_kind] = [w, d, h]
        self._roof_addon_cache = None
        if self._roof_addon_hover_pos is not None and self.click_mode == "roof":
            self._roof_addon_hover(*self._roof_addon_hover_pos)

    def _roof_addon_typed(self, text: str) -> bool:
        """VCB input in Dormer / Hip Dormer / Cupola mode: ``width, height``, ``width, depth, height``, or ``width``."""
        if not text:
            return False
        from .. import cad

        parts = [p.strip() for p in text.replace("×", ",").replace("x", ",").replace("X", ",").split(",") if p.strip()]
        try:
            vals = [float(cad.parse_length(p)) for p in parts]
        except ValueError:
            self._hint(f"{CHIP_TEXT[self.roof_kind]}: type width,height (e.g. 2.4,1.6) or width,depth,height")
            return True
        if not vals or any(v <= 0 for v in vals):
            self._hint(f"{CHIP_TEXT[self.roof_kind]}: enter positive dimensions (e.g. 2.4,1.6)")
            return True
        w, d, h = self._roof_addon_size(self.roof_kind)
        if len(vals) == 1:
            w = max(0.4, vals[0])
            if self.roof_kind == "cupola":
                d = w
        elif len(vals) == 2:
            w = max(0.4, vals[0])
            h = max(0.5, vals[1])
            if self.roof_kind == "cupola":
                d = w
        else:
            w = max(0.4, vals[0])
            d = max(0.4, vals[1])
            h = max(0.5, vals[2])
        self._roof_addon_dims[self.roof_kind] = [w, d, h]
        self.roof_bar.set_addon_values(w, d, h)
        self._roof_addon_cache = None
        if self._roof_addon_hover_pos is not None:
            self._roof_addon_hover(*self._roof_addon_hover_pos)
        self._hint(f"{CHIP_TEXT[self.roof_kind]} size {w:.2f} × {d:.2f} × {h:.2f} m · click a roof to place")
        return True

    def _roof_addon_preview_clear(self) -> None:
        self._roof_addon_cache = None
        self._roof_addon_hover_pos = None
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        plotter.remove_actor("roof_addon_preview", render=False)
        plotter.remove_actor("roof_addon_preview_edges", render=False)

    def _roof_addon_hover(self, x, y) -> None:
        """Live hover ghost preview of the active dormer or cupola snapped onto the roof under the cursor."""
        self._roof_addon_hover_pos = (x, y)
        try:
            hit = self._model_hit(x, y)
        except Exception:
            hit = None
        bid = None if hit is None else hit.get("bid")
        if bid is None:
            if self._roof_addon_cache is not None:
                self._roof_addon_preview_clear()
                self.plotter.render()
            return
        b = self.project.building(int(bid))
        if b is None or b.roof is None:
            if self._roof_addon_cache is not None:
                self._roof_addon_preview_clear()
                self.plotter.render()
            return
        pos = hit.get("pos")
        if pos is None:
            rp = b.roof.outline.representative_point()
            xy = (float(rp.x), float(rp.y))
        else:
            xy = (float(pos[0]), float(pos[1]))
        addon_kind = ADDON_MODE_TO_KIND[self.roof_kind]
        snapped_xy, heading = roof_complex.snap_addon_to_roof(b.roof, xy, addon_kind)
        w, d, h = self._roof_addon_size(self.roof_kind)
        key = (b.id, addon_kind, round(snapped_xy[0], 2), round(snapped_xy[1], 2), round(heading, 3),
               round(w, 2), round(d, 2), round(h, 2))
        if key == self._roof_addon_cache:
            return
        entry = {
            "kind": addon_kind,
            "xy": [float(snapped_xy[0]), float(snapped_xy[1])],
            "heading": float(heading),
            "width": w,
            "depth": d,
            "height": h,
            "overhang": 0.25,
        }
        try:
            solid = roof_complex.build_addon_solid(b.roof, entry)
        except (FaceError, ValueError):
            self._roof_addon_preview_clear()
            return
        self._roof_addon_cache = key
        self._roof_addon_draw_ghost(solid)

    def _roof_addon_draw_ghost(self, solid) -> None:
        import pyvista as pv

        from ..gui import lines_mesh

        plotter = self.plotter
        plotter.remove_actor("roof_addon_preview", render=False)
        plotter.remove_actor("roof_addon_preview_edges", render=False)
        colour = getattr(getattr(self, "view_style", None), "highlight", HANDLE_COLOUR)
        V, F, _owner = solid.triangles()
        if len(F):
            faces_pv = np.hstack([np.full((len(F), 1), 3, dtype=np.int64), F.astype(np.int64)]).ravel()
            mesh = pv.PolyData(np.asarray(V, float), faces_pv)
            plotter.add_mesh(mesh, color=colour, opacity=0.42, name="roof_addon_preview",
                             pickable=False, reset_camera=False)
        edge_lines = [np.array([solid.vertices[a], solid.vertices[b]], float) for a, b in solid.edges()]
        if edge_lines:
            plotter.add_mesh(lines_mesh(edge_lines), color=colour, line_width=2.5, name="roof_addon_preview_edges",
                             pickable=False, reset_camera=False, lighting=False)
        plotter.render()

    def _roof_commit_piece(self, b0, b1, piece, message: str, *, checkpoint: bool = True):
        """Commit an updated RoofPiece *piece* on building *b0*/*b1* in one undo step (or amend when checkpoint=False)."""
        if b1.roof is not None and b1.roof.solid.zones and not piece.solid.zones:
            from .. import wallcut
            import math
            s, _kept, _lost = wallcut.recut(piece.solid, b1.roof.solid.zones, floor=-math.inf)
            piece = replace(piece, solid=s)
        nb = self.project._put_roof(b0, self.project._with_roof(b1, piece), checkpoint)
        self.roof_editing = nb.id if self.click_mode == "roof" else self.roof_editing
        self._after_model_change(select=[nb.id])
        self._roof_bar_update()
        self._roof_say(message)
        if hasattr(self, "_pet_react"):
            self._pet_react("roof")
        return nb

    def _roof_addon_click(self, b, x, y, hit) -> bool:
        """Place the active dormer or cupola snapped to building *b*'s roof in one clean undo step."""
        addon_kind = ADDON_MODE_TO_KIND[self.roof_kind]
        try:
            b0 = self.project._roof_target(b.id)
            b1 = self.project.lifted(b0)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return True
        base_piece = b1.roof
        if base_piece is None:
            try:
                base_piece = roofs.build(RoofSpec("flat", overhang=0.0),
                                         *roofs.walls_top(b1.solid, b1.polygon, b1.roof_z))
            except (FaceError, ValueError) as e:
                self._roof_say(str(e))
                return True
        pos = None if hit is None else hit.get("pos")
        if pos is not None:
            xy = (float(pos[0]), float(pos[1]))
        else:
            p2 = self._roof_plane_point(x, y, base_piece.eave)
            if p2 is not None:
                xy = (float(p2[0]), float(p2[1]))
            else:
                rp = base_piece.outline.representative_point()
                xy = (float(rp.x), float(rp.y))
        snapped_xy, heading = roof_complex.snap_addon_to_roof(base_piece, xy, addon_kind)
        w, d, h = self._roof_addon_size(self.roof_kind)
        try:
            piece = roof_complex.add_roof_addon(
                base_piece, addon_kind, snapped_xy, heading=heading, width=w, depth=d, height=h, overhang=0.25
            )
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return True
        self._roof_addon_preview_clear()
        self._roof_last = None
        self._roof_autofold_last = None
        label = roof_complex.ADDON_LABELS.get(addon_kind, CHIP_TEXT[self.roof_kind])
        self._roof_commit_piece(b0, b1, piece, f"{label} added to building #{b0.id} · Ctrl+Z to undo")
        return True

    def clear_edited_roof_addons(self) -> bool:
        """Remove all dormers and cupolas from the currently edited/selected roof in one undo step."""
        b = self._roof_edited_building()
        if b is None or b.roof is None or not b.roof.spec.extra.get("addons"):
            return False
        try:
            b0 = self.project._roof_target(b.id)
            piece = roof_complex.clear_roof_addons(b0.roof)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False
        self._roof_addon_preview_clear()
        self._roof_last = None
        self._roof_autofold_last = None
        self._roof_commit_piece(b0, b0, piece, f"Cleared dormers and cupolas on building #{b0.id} · Ctrl+Z to undo")
        return True

    # ------------------------------------------------------------------ SketchUp-style Autofold (Fold / Pull)
    @staticmethod
    def _roof_top_geometry(piece):
        """Return ``(top_vertices (k, 3), top_edges [(p, q)])`` for *piece*'s upward-facing roof surfaces."""
        solid = piece.solid
        N = solid.normals()
        V = np.asarray(solid.vertices, float)
        top_faces = [f for f in range(len(solid.faces)) if N[f][2] > 0.05]
        vid_set = set()
        edge_set = set()
        for f in top_faces:
            for loop in solid.faces[f]:
                m = len(loop)
                for i in range(m):
                    a, b = loop[i], loop[(i + 1) % m]
                    vid_set.add(a)
                    edge_set.add((min(a, b), max(a, b)))
        # Keep highest vertex per XY column so fascia undersides don't duplicate top dots
        by_xy = {}
        for i in sorted(vid_set):
            key = (round(float(V[i, 0]), 4), round(float(V[i, 1]), 4))
            if key not in by_xy or V[i, 2] > V[by_xy[key], 2]:
                by_xy[key] = i
        verts = [V[i] for i in by_xy.values()]
        edges = [(V[a], V[b]) for a, b in sorted(edge_set)]
        # On a flat roof (all top vertices at one Z), add a center apex dot to invite pulling up a peak
        if verts:
            zs = [float(p[2]) for p in verts]
            if max(zs) - min(zs) < 1e-3:
                rp = piece.outline.representative_point()
                verts.append(np.array([float(rp.x), float(rp.y), max(zs)], float))
        return verts, edges

    def _roof_autofold_handles_draw(self, piece) -> None:
        import pyvista as pv

        from ..gui import lines_mesh

        plotter = self.plotter
        verts, edges = self._roof_top_geometry(piece)
        colour = getattr(getattr(self, "view_style", None), "highlight", HANDLE_COLOUR)
        if edges:
            lines = [np.array([p, q], float) for p, q in edges]
            plotter.add_mesh(lines_mesh(lines), color=colour, line_width=3, name="roof_handles",
                             pickable=False, reset_camera=False, lighting=False)
        if verts:
            plotter.add_mesh(pv.PolyData(np.asarray(verts, float)), color=colour, point_size=11,
                             render_points_as_spheres=True, name="roof_handle_dots",
                             pickable=False, reset_camera=False, lighting=False)

    def _roof_autofold_target(self, x, y):
        """Find the Autofold vertex or ridge/edge target at screen (x, y) on the edited or clicked building."""
        editable = getattr(self, "_editable", None)

        def pick_on_piece(b, piece, hit_pos=None):
            # 1. Check parametric ridge line first (higher priority for clean ridge pulling)
            ridge = piece.ridge_line() if piece.parametric and piece.spec.kind != "drawn" else None
            if ridge is not None and len(ridge) >= 1:
                rpts = np.asarray(ridge, float)
                rpx = [np.asarray(self._roof_screen(p), float) for p in rpts]
                # Check ridge endpoints first
                best_rv = None
                for p, sp in zip(rpts, rpx):
                    dist = float(np.linalg.norm(sp - (x, y)))
                    if dist <= AUTOFOLD_GRAB_PX and (best_rv is None or dist < best_rv[0]):
                        best_rv = (dist, p)
                if best_rv is not None:
                    p = best_rv[1]
                    return {"bid": b.id, "mode": "vertex", "xy": p[:2].copy(), "anchor": p.copy(), "base_piece": piece}
                # Then ridge segments
                if len(rpts) >= 2:
                    best_re = None
                    for i in range(len(rpts) - 1):
                        dist = _segment_px((x, y), rpx[i], rpx[i + 1])
                        if dist <= AUTOFOLD_GRAB_PX and (best_re is None or dist < best_re[0]):
                            best_re = (dist, rpts[i], rpts[i + 1])
                    if best_re is not None:
                        _, p, q = best_re
                        return {"bid": b.id, "mode": "edge", "p_xy": p[:2].copy(), "q_xy": q[:2].copy(),
                                "anchor": 0.5 * (p + q), "base_piece": piece}

            # 2. Check top vertices and edges of the solid (works on custom/autofolded and complex hip roofs too)
            verts, edges = self._roof_top_geometry(piece)
            best_v = None
            for p in verts:
                sp = np.asarray(self._roof_screen(p), float)
                dist = float(np.linalg.norm(sp - (x, y)))
                if dist <= AUTOFOLD_GRAB_PX and (best_v is None or (dist - 0.1 * p[2]) < best_v[0]):
                    best_v = (dist - 0.1 * p[2], p)
            if best_v is not None:
                p = best_v[1]
                return {"bid": b.id, "mode": "vertex", "xy": p[:2].copy(), "anchor": p.copy(), "base_piece": piece}

            best_e = None
            for p, q in edges:
                sp = np.asarray(self._roof_screen(p), float)
                sq = np.asarray(self._roof_screen(q), float)
                dist = _segment_px((x, y), sp, sq)
                if dist <= AUTOFOLD_GRAB_PX and (best_e is None or dist < best_e[0]):
                    best_e = (dist, p, q)
            if best_e is not None:
                _, p, q = best_e
                return {"bid": b.id, "mode": "edge", "p_xy": p[:2].copy(), "q_xy": q[:2].copy(),
                        "anchor": 0.5 * (p + q), "base_piece": piece}

            # 3. Clicked on an open roof surface (e.g. flat roof): insert & pull up a new apex at the click point!
            if hit_pos is not None:
                p = np.asarray(hit_pos, float)
                return {"bid": b.id, "mode": "vertex", "xy": p[:2].copy(), "anchor": p.copy(), "base_piece": piece}
            return None

        # First try grabbing handles directly on the currently edited building
        b_ed = self._roof_edited_building()
        if b_ed is not None and b_ed.roof is not None and (editable is None or editable(b_ed.id)):
            t = pick_on_piece(b_ed, b_ed.roof, hit_pos=None)
            if t is not None:
                return t

        # Otherwise raycast the building under the cursor
        try:
            hit = self._model_hit(x, y)
        except Exception:
            hit = None
        bid = None if hit is None else hit.get("bid")
        if bid is None:
            return None
        b = self.project.building(int(bid))
        if b is None or (editable is not None and not editable(b.id)):
            return None
        piece = b.roof
        if piece is None:
            try:
                b1 = self.project.lifted(b)
                piece = b1.roof
                if piece is None:
                    piece = roofs.build(RoofSpec("flat", overhang=0.0),
                                        *roofs.walls_top(b1.solid, b1.polygon, b1.roof_z))
            except (FaceError, ValueError):
                return None
        pos = hit.get("pos")
        if pos is None:
            rp = piece.outline.representative_point()
            pos = np.array([float(rp.x), float(rp.y), piece.top()], float)
        return pick_on_piece(b, piece, hit_pos=pos)

    def _roof_autofold_press(self, x, y) -> bool:
        target = self._roof_autofold_target(x, y)
        if target is None:
            return False
        bid = target["bid"]
        try:
            self.project._roof_target(bid)
        except ValueError as e:
            self._roof_say(str(e))
            return True
        self.roof_editing = bid
        self._roof_autofold = {
            **target,
            "x0": float(x),
            "y0": float(y),
            "base": self.project.building_pose([bid]),
            "axis": None,
            "dir": None,
            "dz": 0.0,
            "dxy": (0.0, 0.0),
            "dist": 0.0,
            "piece": None,
        }
        return True

    def _roof_autofold_move(self, x, y) -> bool:
        d = self._roof_autofold
        if d is None:
            return False
        move = np.array([x - d["x0"], y - d["y0"]], float)
        if d["axis"] is None and np.linalg.norm(move) < DECIDE_PX:
            return True
        anchor = np.asarray(d["anchor"], float)
        base_piece = d["base_piece"]

        if d["axis"] is None:
            up = np.array([0.0, 0.0, 1.0], float)
            _c, along2, across2, _l, _w = base_piece.axes()
            across = np.array([float(across2[0]), float(across2[1]), 0.0], float)
            along = np.array([float(along2[0]), float(along2[1]), 0.0], float)

            def lean(w):
                s = np.subtract(self._roof_screen(anchor + w), self._roof_screen(anchor))
                n = float(np.linalg.norm(s) * np.linalg.norm(move))
                return abs(float(np.dot(s, move))) / n if n > 1e-9 else 0.0

            score_z = lean(up)
            score_ac = lean(across)
            score_al = lean(along)
            # Bias gently toward vertical +Z pull so dragging upward feels natural like SketchUp Autofold
            if score_z >= 0.55 * max(score_ac, score_al, 1e-6):
                d["axis"] = "z"
                d["dir"] = up
            elif score_ac >= score_al:
                d["axis"] = "xy"
                d["dir"] = across
            else:
                d["axis"] = "xy"
                d["dir"] = along

        s = np.subtract(self._roof_screen(anchor + d["dir"]), self._roof_screen(anchor))
        if float(np.dot(s, s)) < 1e-9:
            return True
        dist = round(float(np.dot(move, s) / np.dot(s, s)), 3)
        if abs(dist) < 1e-3:
            return True
        if d["axis"] == "z":
            dz, dxy = dist, (0.0, 0.0)
        else:
            dz, dxy = 0.0, (float(d["dir"][0] * dist), float(d["dir"][1] * dist))

        try:
            if d["mode"] == "edge":
                piece = roof_complex.autofold_lift_edge(base_piece, d["p_xy"], d["q_xy"], dz, dxy)
            else:
                piece = roof_complex.autofold_lift_vertex(base_piece, d["xy"], dz, dxy)
        except (FaceError, ValueError) as e:
            self._hint(str(e))
            return True

        d["dz"], d["dxy"], d["dist"], d["piece"] = dz, dxy, dist, piece
        b0 = d["base"]["buildings"][d["bid"]]
        nb = self.project._with_roof(b0, piece)
        self._roof_live(nb)
        verb = f"lifted {dz:+.2f} m" if d["axis"] == "z" else f"shifted {dist:+.2f} m"
        self._hint(f"Fold / Pull {verb} · let go to keep, then type an exact distance")
        return True

    def _roof_autofold_release(self, x, y) -> bool:
        d = self._roof_autofold
        if d is None:
            return False
        self._roof_autofold = None
        self._live_clear()
        bid = d["bid"]
        if d["piece"] is None:
            self.roof_editing = bid
            self._roof_bar_update()
            self.plotter.render()
            self._hint("Fold / Pull · drag any highlighted roof vertex or ridge up/sideways")
            return True
        try:
            b0 = self.project._roof_target(bid)
            b1 = self.project.lifted(b0)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            self._roof_bar_update()
            self.plotter.render()
            return True
        self._roof_last = None
        self._roof_autofold_last = {
            "bid": bid, "mode": d["mode"], "xy": d.get("xy"), "p_xy": d.get("p_xy"), "q_xy": d.get("q_xy"),
            "axis": d["axis"], "dir": d["dir"], "base": d["base"], "base_piece": d["base_piece"],
        }
        verb = f"{d['dz']:+.2f} m" if d["axis"] == "z" else f"shifted {d['dist']:+.2f} m"
        self._roof_commit_piece(b0, b1, d["piece"],
                                f"Autofold roof on building #{bid} ({verb}) · type an exact value or Ctrl+Z to undo")
        return True

    def _roof_autofold_typed(self, text: str) -> bool:
        """Replace the last Autofold drag distance with an exact typed VCB length (in the same undo step)."""
        last = self._roof_autofold_last
        b = self._roof_edited_building()
        if last is None or b is None or b.id != last["bid"]:
            return False
        from .. import cad

        try:
            val = float(cad.parse_length(text))
        except ValueError:
            self._hint("Fold / Pull: type a distance in metres (e.g. 2.0 or -0.5)")
            return True
        if last["axis"] == "z":
            dz, dxy = val, (0.0, 0.0)
        else:
            dz, dxy = 0.0, (float(last["dir"][0] * val), float(last["dir"][1] * val))
        try:
            if last["mode"] == "edge":
                piece = roof_complex.autofold_lift_edge(last["base_piece"], last["p_xy"], last["q_xy"], dz, dxy)
            else:
                piece = roof_complex.autofold_lift_vertex(last["base_piece"], last["xy"], dz, dxy)
            b0 = self.project._roof_target(b.id, base=last["base"])
            b1 = self.project.lifted(b0)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return True
        verb = f"{val:+.2f} m" if last["axis"] == "z" else f"shifted {val:+.2f} m"
        self._roof_commit_piece(b0, b1, piece,
                                f"Autofold roof on building #{b.id} ({verb}) · Ctrl+Z to undo", checkpoint=False)
        return True

    def _roof_autofold_drop(self) -> None:
        if getattr(self, "_roof_autofold", None) is None:
            return
        self._roof_autofold = None
        self._live_clear()
