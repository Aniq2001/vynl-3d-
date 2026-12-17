"""Change Axes of a component that is already made (component_axes.py). A part of PanelExtras."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from .. import component_axes as ca


class AxesBox(QtWidgets.QDialog):
    """Origin and directions, by numbers or by two clicks in the view (*win* does the clicks)."""

    def __init__(self, win, g):
        super().__init__(win)
        self.setWindowTitle(f"Change axes of {g.definition}")
        self._win, self._g = win, g
        self._lo, self._hi = (np.asarray(c, float) for c in ca.box_of(win.project, g.definition))
        form = QtWidgets.QFormLayout(self)
        note = QtWidgets.QLabel("The copies stay where they are. The origin and the directions are measured from the "
                                "axes it has now.")
        note.setWordWrap(True)
        form.addRow(note)
        self.spot = QtWidgets.QComboBox()
        mid = (self._lo + self._hi) / 2
        for label, p in (("As it is", (0, 0, 0)), ("Lowest corner", self._lo),
                         ("Middle of the bottom", (mid[0], mid[1], self._lo[2])), ("Middle", mid),
                         ("Typed or clicked", None)):
            self.spot.addItem(label, None if p is None else [float(c) for c in p])
        form.addRow("Origin", self.spot)

        def number(lo, hi, decimals, suffix):
            w = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, decimals=decimals, suffix=suffix)
            return w

        self.at = [number(-1e6, 1e6, 3, " m") for _ in range(3)]
        for label, w in zip(("Red (X)", "Green (Y)", "Blue (Z)"), self.at):
            form.addRow(label, w)
        self.turn, self.tilt, self.roll = (number(-360, 360, 2, "°") for _ in range(3))
        form.addRow("Turn round blue", self.turn)
        form.addRow("Tilt round red", self.tilt)
        form.addRow("Tilt round green", self.roll)
        if win.project.definition(g.definition).content.get("buildings"):
            for w in (self.tilt, self.roll):
                w.setEnabled(False)
                w.setToolTip("It has buildings in it, so it stays upright")
        pick = QtWidgets.QPushButton("Click them in the view…")
        pick.setToolTip("Click the origin, then a point along the red axis, on the selected copy")
        pick.clicked.connect(lambda *_: win._start_axes_pick(self))
        form.addRow(pick)
        box = QtWidgets.QDialogButtonBox()
        ok = box.addButton("OK", QtWidgets.QDialogButtonBox.AcceptRole)
        box.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        ok.clicked.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)
        self.spot.activated.connect(self._spot_chosen)
        for w in self.at:
            w.valueChanged.connect(lambda *_: self.spot.setCurrentIndex(self.spot.count() - 1))

    def _spot_chosen(self, *_):
        p = self.spot.currentData()
        if p is None:
            return
        i = self.spot.currentIndex()
        for w, v in zip(self.at, p):
            w.setValue(v)
        self.spot.setCurrentIndex(i)

    def set_axes(self, world):
        """From the clicks: world axes, put into those of the copy."""
        a = ca.in_own_axes(self._g, world)
        for w, v in zip(self.at, a[:3, 3]):
            w.setValue(float(v))
        self.turn.setValue(float(np.degrees(np.arctan2(a[1, 0], a[0, 0]))))
        self.tilt.setValue(0.0)
        self.roll.setValue(0.0)

    def axes(self) -> np.ndarray:
        return ca.frame([w.value() for w in self.at], self.turn.value(), self.tilt.value(), self.roll.value())


class ComponentPart:
    _px_axes_box = None

    def change_component_axes_dialog(self, *_args) -> bool:
        g = self._single_group()
        if g is None or not g.is_component:
            self._hint("Select one copy of a component first")
            return False
        why = ca.refusal(self.project, g.definition)
        if why:
            self._hint(why)
            return False
        box = AxesBox(self, g)
        rev = self.project._rev
        self._px_axes_box = box
        box.finished.connect(lambda _r: self._end_axes_pick())
        box.accepted.connect(lambda: self._px_axes_given(g.id, box.axes(), rev))
        box.show()  # (not exec: the view has to take the clicks)
        return True

    def _px_axes_given(self, gid, axes, rev=None):
        g = self.project.group(gid)
        if g is None or (rev is not None and rev != self.project._rev):
            self._hint("The design changed in the meantime: open Change Axes again")
            return
        self.change_component_axes(g.definition, axes)

    def change_component_axes(self, name, axes) -> bool:
        from ..component_axes import change

        g = self._single_group()
        try:
            n = change(self.project, name, axes)
        except ValueError as e:
            self._hint(str(e))
            return False
        if not n and self.project.instances(name):
            self._hint("The axes are as they were")
            return True
        self._after_model_change()
        if g is not None and self.project.group(g.id) is not None:
            self.select_group(g.id)
        self._hint(f"Axes of '{name}' changed, {n} cop{'y stays' if n == 1 else 'ies stay'} in place · Ctrl+Z to undo")
        return True

    def _px_axes_typed(self, text="") -> bool:
        """COMPONENTAXES, or COMPONENTAXES x y z [turn in degrees], measured from the axes it has."""
        words = str(text).replace(",", " ").split()
        if not words:
            return self.change_component_axes_dialog()
        g = self._single_group()
        if g is None or not g.is_component:
            self._hint("Select one copy of a component first")
            return False
        try:
            v = [float(w) for w in words]
            if len(v) not in (3, 4) or not np.isfinite(v).all():
                raise ValueError
        except ValueError:
            self._hint("Type three lengths in metres and, if you want, a turn: COMPONENTAXES 0.5 0 0 90")
            return False
        return self.change_component_axes(g.definition, ca.frame(v[:3], v[3] if len(v) > 3 else 0.0))

    def _px_component_rows(self, form):
        """Entity Info of a component copy: the button."""
        g = self._single_group()
        if g is None or not g.is_component or self.project.definition(g.definition) is None:
            return
        b = QtWidgets.QPushButton("Change axes…")
        b.setObjectName("EntityAxes")
        why = ca.refusal(self.project, g.definition)
        b.setEnabled(not why)
        b.setToolTip(why or "Another origin or other directions for this component; its copies stay where they are")
        b.clicked.connect(lambda *_: self.change_component_axes_dialog())
        form.addRow("Axes", b)
