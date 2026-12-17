"""More small windows of the Drawing sheets window: the look of drawn lines, the coordinate grid of a plan, the grid on the
paper, hatches by material, tag or group, and hatch pattern files. Each gives back plain values."""
from __future__ import annotations

import numpy as np
import shapely
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..sheets import hatches, hatchrules, patfile, shapes
from .sheet_dialogs import _buttons, _combo, _muted, _number

PAT_FILTER = "Hatch patterns (*.pat);;All files (*)"


class ColourButton(QtWidgets.QPushButton):
    """A button that shows a colour and asks for another one."""

    def __init__(self, rgb, parent=None):
        super().__init__(parent)
        self.rgb = tuple(rgb)
        self.clicked.connect(lambda *_: self._ask())
        self._show()

    def _ask(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self.rgb), self, "Colour")
        if c.isValid():
            self.set_rgb((c.red(), c.green(), c.blue()))

    def set_rgb(self, rgb):
        self.rgb = tuple(int(v) for v in rgb)
        self._show()

    def _show(self):
        pm = QtGui.QPixmap(36, 14)
        pm.fill(QtGui.QColor(*self.rgb))
        self.setIcon(QtGui.QIcon(pm))
        self.setIconSize(pm.size())


class LookDialog(QtWidgets.QDialog):
    """Line weight, colour, dashes and filling of what is drawn on the paper; for a text its size and box too."""

    def __init__(self, s: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Look of lines and shapes")
        p, self._s = shapes.pen(s), s
        weights = sorted({*shapes.WEIGHTS, round(p["weight"], 2)})
        self.weight = _combo([(w, f"{w:g} mm") for w in weights], round(p["weight"], 2))
        self.colour = ColourButton(p["rgb"])
        self.dash = _combo([(k, v[0]) for k, v in shapes.DASHES.items()],
                           s.get("dash") if s.get("dash") in shapes.DASHES else "solid")
        self.filled = QtWidgets.QCheckBox("Filled with")
        self.filled.setChecked(bool(s.get("fill")))
        self.fill = ColourButton(shapes.colour(s.get("fill") or (235, 235, 235)))
        self.fill.setEnabled(self.filled.isChecked())
        self.filled.toggled.connect(self.fill.setEnabled)
        form = QtWidgets.QFormLayout()
        for label, w in (("Line", self.weight), ("Colour", self.colour), ("Dashes", self.dash), (self.filled, self.fill)):
            form.addRow(label, w)
        self.arrow = self.size_box = self.box = None
        if s.get("t") == "line" and not s.get("closed"):
            self.arrow = _combo((("", "None"), ("end", "At the end"), ("both", "At both ends")), s.get("arrow") or "")
            form.addRow("Arrow", self.arrow)
        if s.get("t") == "text":
            size = s.get("size")
            self.size_box = _number(size if shapes.finite(size) else shapes.TEXT, 1.0, 50.0, 1, step=0.5)
            self.box = QtWidgets.QCheckBox("A box round it")
            self.box.setChecked(s.get("box", True) is not False)
            form.addRow("Height of the letters", self.size_box)
            form.addRow("", self.box)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(_buttons(self))

    def values(self) -> dict:
        out = {"weight": float(self.weight.currentData()), "rgb": list(self.colour.rgb), "dash": self.dash.currentData(),
               "fill": list(self.fill.rgb) if self.filled.isChecked() else None}
        if self.arrow is not None:
            out["arrow"] = self.arrow.currentData()
        if self.size_box is not None:
            out.update(size=round(self.size_box.value(), 2), box=self.box.isChecked())
        return out


class CoordinateGridDialog(QtWidgets.QDialog):
    """The coordinate grid of a plan."""

    def __init__(self, now, real: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Coordinate grid")
        o = now if isinstance(now, dict) else {}
        self.on = QtWidgets.QCheckBox("Draw a coordinate grid on this plan")
        self.on.setChecked(isinstance(now, dict) or now is None)
        step = o.get("step")
        self.step = _number(step if shapes.finite(step) and step > 0 else 0, 0, 10000, 2, " m")
        self.step.setSpecialValueText("Automatic")
        self.look = _combo((("lines", "Lines"), ("crosses", "Crosses")), o.get("look", "lines"))
        form = QtWidgets.QFormLayout()
        form.addRow(self.on)
        form.addRow("A line every", self.step)
        form.addRow("Drawn as", self.look)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(_muted(real))
        lay.addWidget(_buttons(self))

    def value(self):
        return {"step": round(self.step.value(), 3), "look": self.look.currentData()} if self.on.isChecked() else None


class PaperGridDialog(QtWidgets.QDialog):
    """The help grid on the paper; it is never printed."""

    def __init__(self, step: float, snap: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Grid on the paper")
        self.on = QtWidgets.QCheckBox("Show a grid")
        self.on.setChecked(True)
        self.step = _number(step or 10.0, 0.5, 1000, 1)
        self.snap = QtWidgets.QCheckBox("Things jump onto it when they are near")
        self.snap.setChecked(snap or not step)
        form = QtWidgets.QFormLayout()
        form.addRow(self.on)
        form.addRow("A line every", self.step)
        form.addRow("", self.snap)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(_muted("The grid and the guides are only a help: they are not printed."))
        lay.addWidget(_buttons(self))

    def value(self) -> tuple:
        return (round(self.step.value(), 1) if self.on.isChecked() else 0.0), self.snap.isChecked()


class PatternDialog(QtWidgets.QDialog):
    """One pattern of a hatch file and how big it is drawn, with a picture of it at true size on paper."""

    W, H = 60.0, 34.0  # mm shown

    def __init__(self, patterns: list, size: float = 1.0, note: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hatch pattern")
        self.setMinimumWidth(420)
        self.patterns = patterns
        self.which = QtWidgets.QComboBox()
        for p in patterns:
            self.which.addItem(p["name"] + (f" – {p['about']}" if p.get("about") else ""))
        self.size_box = _number(size, 0.01, 100.0, 2, " times", 0.1)
        self.picture = QtWidgets.QLabel()
        self.picture.setAlignment(Qt.AlignCenter)
        self.picture.setMinimumHeight(150)
        self.which.currentIndexChanged.connect(lambda *_: self._show())
        self.size_box.valueChanged.connect(lambda *_: self._show())
        form = QtWidgets.QFormLayout()
        form.addRow("Pattern", self.which)
        form.addRow("Size", self.size_box)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.picture)
        if note:
            lay.addWidget(_muted(note))
        lay.addWidget(_buttons(self))
        self._show()

    def value(self) -> tuple:
        """(the pattern, its size)."""
        return self.patterns[max(0, self.which.currentIndex())], round(self.size_box.value(), 3)

    def _show(self):
        p, size = self.value()
        k = 4.0
        pm = QtGui.QPixmap(int(self.W * k), int(self.H * k))
        pm.fill(Qt.white)
        q = QtGui.QPainter(pm)
        q.setRenderHint(QtGui.QPainter.Antialiasing, True)
        q.setPen(QtGui.QPen(Qt.black, 1))
        try:
            for line in patfile.lines(p, [shapely.box(0, 0, self.W, self.H)], size):
                q.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x * k, (self.H - y) * k) for x, y in np.asarray(line)]))
        except Exception:  # noqa: BLE001 - only the little picture
            pass
        finally:
            q.end()
        self.picture.setPixmap(pm)


def ask_pattern(parent, path: str = ""):
    """(pattern, size) from a .pat file the user chooses; None when cancelled. patfile.PatError for a bad file."""
    if not path:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(parent, "Read a hatch file", "", PAT_FILTER)
    if not path:
        return None
    patterns, notes = patfile.read(path)
    d = PatternDialog(patterns, 1.0, " ".join(notes), parent)
    return d.value() if d.exec() == QtWidgets.QDialog.Accepted else None


class HatchRulesDialog(QtWidgets.QDialog):
    """What is cut looks like: by its material, its tag or its group. The first row that fits counts."""

    def __init__(self, hs: hatchrules.HatchSet, targets: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hatches by material, tag or group")
        self.resize(620, 360)
        self.patterns = dict(hs.patterns)
        self.targets = targets
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["By", "Which", "Cut looks like"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        for i in range(3):
            self.table.horizontalHeader().setSectionResizeMode(i, QtWidgets.QHeaderView.Stretch)
        self.say = _muted("The first row that fits counts. Cuts that no row fits look as the view's own options say.")
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add", lambda: self.add()), ("Remove", self.remove), ("Up", lambda: self.shift(-1)),
                         ("Down", lambda: self.shift(1)), ("Read a hatch file…", lambda: self.read()),
                         ("Size of the pattern…", self.resize_pattern)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda *_a, f=fn: f())
            row.addWidget(b)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.table, 1)
        lay.addLayout(row)
        lay.addWidget(self.say)
        lay.addWidget(_buttons(self))
        for r in hs.rules:
            self.add(r)

    def _names(self) -> dict:
        return hatchrules.HatchSet([], self.patterns).names()

    def _fill_which(self, combo, by: str, rule=None):
        combo.clear()
        for of, name in self.targets.get(by, []):
            combo.addItem(name, of)
        if rule is not None and combo.findData(rule["of"]) < 0:
            combo.addItem(f"{rule['name']} (not in this design now)", rule["of"])
        if rule is not None:
            combo.setCurrentIndex(combo.findData(rule["of"]))

    def add(self, rule: dict | None = None, at: int | None = None) -> None:
        if rule is None and not any(self.targets.values()):
            return
        by = rule["by"] if rule else next((k for k in hatchrules.BY if self.targets.get(k)), "all")
        n = self.table.rowCount() if at is None else at
        self.table.insertRow(n)
        kind = _combo([(k, v) for k, v in hatchrules.BY.items() if self.targets.get(k) or k == by], by)
        which, hatch = QtWidgets.QComboBox(), _combo(self._names().items(), rule["hatch"] if rule else "lines")
        self._fill_which(which, by, rule)
        kind.currentIndexChanged.connect(lambda *_a, k=kind, w=which: self._fill_which(w, k.currentData()))
        for i, w in enumerate((kind, which, hatch)):
            self.table.setCellWidget(n, i, w)
        self.table.setCurrentCell(n, 0)

    def rule(self, i: int) -> dict | None:
        kind, which, hatch = (self.table.cellWidget(i, c) for c in range(3))
        if which.currentData() is None:
            return None
        return {"by": kind.currentData(), "of": str(which.currentData()),
                "name": which.currentText().removesuffix(" (not in this design now)"), "hatch": hatch.currentData()}

    def remove(self) -> None:
        if self.table.currentRow() >= 0:
            self.table.removeRow(self.table.currentRow())

    def shift(self, by: int) -> None:
        i = self.table.currentRow()
        j = i + by
        if i < 0 or not 0 <= j < self.table.rowCount():
            return
        rule = self.rule(i)
        self.table.removeRow(i)
        if rule is not None:
            self.add(rule, j)

    def read(self, path: str = "") -> bool:
        """A pattern from a file: every row can use it; the row that is chosen gets it."""
        try:
            got = ask_pattern(self, path)
        except patfile.PatError as e:
            self.say.setText(str(e))
            return False
        if not got:
            return False
        hs = hatchrules.HatchSet([], self.patterns)
        name = hs.add(*got)
        for i in range(self.table.rowCount()):
            c = self.table.cellWidget(i, 2)
            if c.findData(name) < 0:
                c.addItem(hs.names()[name], name)
        if self.table.rowCount() == 0:
            self.add()
        if self.table.rowCount():
            c = self.table.cellWidget(max(0, self.table.currentRow()), 2)
            c.setCurrentIndex(c.findData(name))
            self.say.setText("The chosen row has the pattern now. It is kept in the project while a row or a view uses it.")
        return True

    def resize_pattern(self) -> None:
        i = self.table.currentRow()
        name = self.table.cellWidget(i, 2).currentData() if i >= 0 else ""
        p = self.patterns.get(str(name).removeprefix(hatchrules.PAT)) if str(name).startswith(hatchrules.PAT) else None
        if p is None:
            self.say.setText("Choose a row with a pattern from a file first. The others have a fixed size.")
            return
        d = PatternDialog([p], p.get("size", 1.0), "", self)
        if d.exec() == QtWidgets.QDialog.Accepted:
            p["size"] = d.value()[1]

    def value(self) -> hatchrules.HatchSet:
        rules = [r for r in (self.rule(i) for i in range(self.table.rowCount())) if r is not None]
        return hatchrules.HatchSet(rules, dict(self.patterns))


def hatch_row(dialog, combo, sheets) -> None:
    """The hatch choice of a view's options with the project's own patterns and a button that reads a file."""
    hs = hatchrules.of_project(sheets)
    dialog.new_patterns = {}
    now = dialog.spec.options.get("hatch")
    for key, label in hs.names().items():
        if key not in hatches.NAMES:
            combo.addItem(label, key)
    combo.setCurrentIndex(max(0, combo.findData(now if now is not None else "lines")))
    b = QtWidgets.QPushButton("Read a hatch file…")
    b.setAutoDefault(False)

    def read():
        try:
            got = ask_pattern(dialog)
        except patfile.PatError as e:
            QtWidgets.QMessageBox.information(dialog, "Hatch file", str(e))
            return
        if got:
            name = hs.add(*got)
            dialog.new_patterns[got[0]["name"]] = hs.patterns[got[0]["name"]]
            if combo.findData(name) < 0:
                combo.addItem(hs.names()[name], name)
            combo.setCurrentIndex(combo.findData(name))

    b.clicked.connect(lambda *_: read())
    dialog.form.addRow("", b)
