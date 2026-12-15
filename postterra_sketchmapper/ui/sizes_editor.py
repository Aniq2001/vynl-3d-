"""Sizes of stairs, a ladder and the other placed designs: the Designs panel's size boxes kept consistent, and
Entity Info's Sizes, which give a design that is already placed new sizes.

A stair's sizes hang together (design_sizes.settle): typing the climb, the steps, the riser or the overall width
makes the others follow, in the Designs panel before placing and in Entity Info afterwards. Entity Info shows the
selected copy's sizes as drawn (its Scale included) and what they come to (design_sizes.summary); Apply, or Enter
in a box, draws it again at them in one undo step: this copy on its own, or every copy of its component."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .. import design_sizes as dz
from .. import designs as ds

TIPS = {  # what each size is, for the boxes' tooltips
    "height": "How high it climbs, floor to floor: the number of steps follows (the riser stays as near as whole "
              "steps allow)",
    "steps": "How many steps (rungs) share the climb: the riser (rung spacing) follows",
    "riser": "The height of one step (the spacing of the rungs): the climb stays and the number of steps follows",
    "going": "How deep each tread (rung) is, front to back",
    "width": "The width of the steps (rungs) between the sides",
    "side": "How thick the stringers, side walls or stiles are, each side: the overall width follows",
    "overall": "The whole width, sides included: the step width follows",
    "radius": "From the middle of the centre post to the outer end of the treads",
    "post": "The centre post's diameter",
    "turn": "How far round the stairs go from bottom to top (360° = one full turn)",
    "tread": "How thick each tread (rung) is",
    "string_d": "How deep the stringers are, measured square to their slope",
    "rail_h": "The handrail's height over the treads (0: no handrail); for a ladder, how far its stiles go on "
              "above the top rung",
    "rail": "The handrail's thickness (its posts are a little thinner)",
    "angle": "How steep it stands: 90° upright, 75° leaning on a wall",
    "landing": "How deep the landing at the top is",
}


def settle_boxes(d, boxes: dict, changed: str, scale: float = 1.0) -> dict:
    """After box *changed* was set: the sizes that hang on it follow (design_sizes.settle) and the boxes show them
    (drawn *scale* times). Returns the design's own sizes."""
    now = {k: float(b.value()) for k, b in boxes.items()}
    own = dz.settle(d, dz.unshown(d, now, scale), changed)
    out = dz.shown(d, own, scale)
    for k, b in boxes.items():
        if k in out and abs(b.value() - out[k]) > 0.5 * 10 ** -b.decimals():
            b.blockSignals(True)
            b.setValue(out[k])
            b.blockSignals(False)
    return own


class SizesEditor(QtWidgets.QFrame):
    """Entity Info's Sizes for a placed design copy (design_sizes.Sized)."""

    applied = QtCore.Signal(dict, bool)  # the sizes that changed (as drawn), every copy

    def __init__(self, info, parent=None):
        super().__init__(parent)
        from .designs_panel import _SizeBox

        self.info = info
        d = info.design
        self.setObjectName("DesignSizes")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 6)
        lay.setSpacing(4)
        title = QtWidgets.QLabel(f"Sizes · {d.name}")
        title.setObjectName("DesignSizesTitle")
        f = title.font()
        f.setBold(True)
        title.setFont(f)
        lay.addWidget(title)
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        self.boxes = {}
        s = info.scale
        for p in d.params:
            k = s if p.unit == "m" else 1.0
            box = _SizeBox()
            box.setObjectName(f"DesignSize_{p.key}")
            box.setDecimals(p.decimals)
            box.setRange(p.lo * k, p.hi * k)
            box.setSingleStep(p.step)
            box.setValue(info.values[p.key])
            if p.unit:
                box.setSuffix(p.unit if p.unit == "°" else f" {p.unit}")
            box.setKeyboardTracking(False)  # a typed size settles the others once, not at each digit
            box.setToolTip(TIPS.get(p.key, ""))
            box.valueChanged.connect(lambda _v=0.0, key=p.key: self._typed(key))
            box.lineEdit().returnPressed.connect(self._enter)
            form.addRow(p.label, box)
            self.boxes[p.key] = box
        self._start = {k: round(float(b.value()), b.decimals()) for k, b in self.boxes.items()}
        lay.addLayout(form)
        self.note = QtWidgets.QLabel()
        self.note.setObjectName("DesignSizesNote")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        lay.addWidget(self.note)
        if not info.even or abs(s - 1.0) > 1e-6:
            drawn = QtWidgets.QLabel("Stretched with Scale: these are its sizes before the stretch." if not info.even
                                     else f"Drawn at {s * 100:.0f} %: these are its sizes as drawn.")
            drawn.setWordWrap(True)
            drawn.setProperty("muted", True)
            lay.addWidget(drawn)
        self.every = None
        if info.copies > 1:
            self.every = QtWidgets.QCheckBox(f"All {info.copies} copies")
            self.every.setObjectName("DesignSizesEvery")
            self.every.setToolTip("On: every copy of this component takes the new sizes. Off: only this copy does "
                                  "(it gets a component of its own)")
            lay.addWidget(self.every)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.apply_btn = QtWidgets.QPushButton("Apply sizes")
        self.apply_btn.setObjectName("DesignSizesApply")
        self.apply_btn.setToolTip("Draw it again at these sizes, where it is (Enter in a box does it too; Ctrl+Z "
                                  "undoes it)")
        self.apply_btn.clicked.connect(self.apply)
        self.reset_btn = QtWidgets.QPushButton("Reset")
        self.reset_btn.setObjectName("DesignSizesReset")
        self.reset_btn.setToolTip("Back to its sizes now")
        self.reset_btn.clicked.connect(self.reset)
        row.addWidget(self.apply_btn)
        row.addWidget(self.reset_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self._update()

    def values(self) -> dict:
        """The sizes in the boxes (as drawn)."""
        return {k: float(b.value()) for k, b in self.boxes.items()}

    def changed(self) -> dict:
        """The sizes that are not what the copy has now (as drawn)."""
        return {k: float(b.value()) for k, b in self.boxes.items()
                if abs(b.value() - self._start[k]) > 0.5 * 10 ** -b.decimals()}

    def _typed(self, key: str):
        settle_boxes(self.info.design, self.boxes, key, self.info.scale)
        self._update()

    def _update(self):
        d, s = self.info.design, self.info.scale
        own = d.values(dz.unshown(d, {**self.info.values, **self.changed()}, s))
        self.note.setText(dz.summary(d.key, own, s) if d.key in ds.LINKED else "")
        self.note.setVisible(bool(self.note.text()))
        busy = bool(self.changed())
        self.apply_btn.setEnabled(busy)
        self.reset_btn.setEnabled(busy)

    def reset(self):
        for k, b in self.boxes.items():
            b.blockSignals(True)
            b.setValue(self.info.values[k])
            b.blockSignals(False)
        self._update()

    def apply(self):
        sizes = self.changed()
        if sizes:
            self.applied.emit(sizes, self.every is not None and self.every.isChecked())

    def _enter(self):
        QtCore.QTimer.singleShot(0, self, self.apply)  # (after the box has taken what was typed)


def sizes_editor_for(win, g):
    """Entity Info's Sizes for component copy *g*, or None when it is not a placed design whose sizes can change."""
    info = dz.sized_copy(win.project, g.id)
    if info is None:
        return None
    editor = SizesEditor(info)
    gid = g.id
    # later: Entity Info is filled again by the change, which takes this editor away
    def _on_apply(sizes, every):
        if isinstance(win, QtCore.QObject):
            QtCore.QTimer.singleShot(0, win, lambda: apply_sizes(win, gid, sizes, every))
        else:
            QtCore.QTimer.singleShot(0, lambda: apply_sizes(win, gid, sizes, every))

    editor.applied.connect(_on_apply)
    return editor


def apply_sizes(win, gid, sizes, every: bool = False, scale=None, own: bool = False) -> bool:
    """Give placed design copy *gid* the *sizes* (as drawn; *own*: the design's own, before its Scale) and *scale*
    (None: it keeps its own) and show it, still selected. One undo step."""
    prj = win.project
    try:
        g = dz.resize(prj, gid, sizes, every, scale=scale, own=own)
    except ValueError as e:
        win._hint(str(e))
        return False
    win._after_model_change()
    win.select_group(g.id)
    info = dz.sized_copy(prj, g.id)
    if info is not None:
        what = dz.summary(info.design.key, info.own, info.scale) if info.design.key in ds.LINKED else ""
        win.statusBar().showMessage(f"{info.design.name}: new sizes" + (f" · {what}" if what else "")
                                    + " · Ctrl+Z undoes it", 10000)
    return True
