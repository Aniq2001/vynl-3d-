"""The window for raising the walls of an AutoCAD plan: what each layer and block is, the heights, and what is found."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from .. import plan_walls as pw

UNITS = (("metres", 1.0), ("centimetres", 0.01), ("millimetres", 0.001), ("feet", 0.3048), ("inches", 0.0254))
ROLES = (("Not used", ""), ("Walls", "wall"), ("Doors", "door"), ("Windows", "window"))


def suggested_unit(drawing) -> float:
    """What the drawing says; else by its size: a plan 8,000 wide is in millimetres."""
    if drawing.unit_scale:
        return float(drawing.unit_scale)
    xy = [p for segs in drawing.segments.values() for a, b, _z in segs for p in (a, b)]
    xy += [tuple(p) for s in drawing.shapes for p in s.ring]
    if not xy:
        return 1.0
    size = max(max(p[k] for p in xy) - min(p[k] for p in xy) for k in (0, 1))
    return 1.0 if size < 500 else 0.001


class PlanWallsDialog(QtWidgets.QDialog):
    def __init__(self, drawing, height: float = 3.0, parent=None):
        super().__init__(parent)
        self.drawing = drawing
        self.plan = None  # plan_walls.Plan of the choices now shown
        self.setWindowTitle("Walls from a plan drawing")
        self.setMinimumSize(520, 560)
        intro = QtWidgets.QLabel(f"Say what the layers and blocks of {Path(drawing.path).name} are. Each wall has to be "
                                 "drawn with two lines; doors and windows are cut out of them.")
        intro.setWordWrap(True)

        rows = [("layer", n, sum((lay.shapes, lay.lines)), pw.guess_role(n))
                for n, lay in sorted(drawing.layers.items(), key=lambda r: r[0].lower()) if lay.shapes or lay.lines]
        rows += [("block", n, k, r if (r := pw.guess_role(n)) in ("door", "window") else "")
                 for n, k in pw.blocks_used(drawing)]
        self.table = QtWidgets.QTableWidget(len(rows), 3)
        self.table.setHorizontalHeaderLabels(["Layer or block", "What is on it", "Use it as"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.boxes = []  # (what, name, combo)
        for i, (what, name, count, role) in enumerate(rows):
            self.table.setItem(i, 0, QtWidgets.QTableWidgetItem(name if what == "layer" else f"Block {name}"))
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(
                f"{count:,} line{'' if count == 1 else 's'}" if what == "layer" else f"used {count:,}×"))
            box = QtWidgets.QComboBox()
            for text, key in ROLES:
                if what == "layer" or key != "wall":
                    box.addItem(text, key)
            box.setCurrentIndex(max(0, box.findData(role)))
            box.currentIndexChanged.connect(lambda _i: self._later())
            self.table.setCellWidget(i, 2, box)
            self.boxes.append((what, name, box))
        self.table.resizeColumnToContents(1)

        def metres(value, low=0.01, high=100.0):
            box = QtWidgets.QDoubleSpinBox(suffix=" m", decimals=2, singleStep=0.1)
            box.setRange(low, high)
            box.setValue(value)
            box.valueChanged.connect(lambda _v: self._later())
            return box

        self.unit = QtWidgets.QComboBox()
        scale = suggested_unit(drawing)
        for name, v in UNITS:
            self.unit.addItem(name, v)
        at = next((i for i, (_n, v) in enumerate(UNITS) if abs(v - scale) < 1e-6 * v), None)
        if at is None:
            self.unit.addItem(f"{drawing.unit_name or 'drawing units'}", scale)
            at = self.unit.count() - 1
        self.unit.setCurrentIndex(at)
        self.unit.currentIndexChanged.connect(lambda _i: self._later())
        self.height_m = metres(height)
        self.door_head = metres(2.1)
        self.sill = metres(0.9, 0.0)
        self.window_head = metres(2.1)
        self.thickest = metres(0.4, 0.05, 3.0)
        self.thickest.setToolTip("Two lines further apart than this are a room, not a wall")
        form = QtWidgets.QFormLayout()
        for label, w in (("Drawing unit", self.unit), ("Wall height", self.height_m), ("Top of doors", self.door_head),
                         ("Window sill", self.sill), ("Top of windows", self.window_head),
                         ("Thickest wall", self.thickest)):
            form.addRow(label, w)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(self.summary.fontMetrics().lineSpacing() * 2)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok_button = btns.button(QtWidgets.QDialogButtonBox.Ok)
        self.ok_button.setText("Make walls")
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(self.table, 1)
        lay.addLayout(form)
        lay.addWidget(self.summary)
        lay.addWidget(btns)
        self._timer = QtCore.QTimer(self, singleShot=True, interval=300)
        self._timer.timeout.connect(self.refresh)
        self.refresh()

    def set_role(self, name: str, role: str) -> None:
        for _what, n, box in self.boxes:
            if n == name and box.findData(role) >= 0:
                box.setCurrentIndex(box.findData(role))

    def settings(self) -> pw.Settings:
        chosen = {"layer": {}, "block": {}}
        for what, name, box in self.boxes:
            if box.currentData():
                chosen[what][name] = box.currentData()
        return pw.Settings(chosen["layer"], chosen["block"], float(self.unit.currentData()), self.height_m.value(),
                           self.door_head.value(), self.sill.value(), self.window_head.value(), self.thickest.value())

    def _later(self):
        self.plan = None
        self._timer.start()

    def refresh(self):
        self._timer.stop()
        self.plan = None
        try:
            self.plan = pw.find(self.drawing, self.settings())
            self.summary.setText(self.plan.said() + ".")
        except ValueError as e:
            self.summary.setText(str(e))
        self.ok_button.setEnabled(self.plan is not None)

    def _accept(self):
        if self.plan is None:
            self.refresh()
        if self.plan is not None:
            self.accept()
