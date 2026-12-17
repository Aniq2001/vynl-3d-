"""The windows of the scan tools (ui/scan_tools.py): the list of scans, the scan box, the slice, the check."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt


def number(value, low, high, places=2, suffix=" m", tip="", step=None):
    box = QtWidgets.QDoubleSpinBox()
    box.setDecimals(places)
    box.setRange(low, high)
    box.setSuffix(suffix)
    box.setValue(value)
    if step:
        box.setSingleStep(step)
    if tip:
        box.setToolTip(tip)
    return box


def words(text):
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    return lab


def ok_cancel(dlg, text):
    b = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    b.button(QtWidgets.QDialogButtonBox.Ok).setText(text)
    b.accepted.connect(dlg.accept)
    b.rejected.connect(dlg.reject)
    return b


class ScansDialog(QtWidgets.QDialog):
    """The scans of the design: which is the main one, which show, their colours. Each change is made at once."""

    HEAD = ("Main", "Show", "Scan", "Points", "Colour", "")

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Scans")
        self.setMinimumSize(620, 300)
        self.table = QtWidgets.QTableWidget(0, len(self.HEAD))
        self.table.setHorizontalHeaderLabels(self.HEAD)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.add_button = QtWidgets.QPushButton("Add a scan…")
        self.add_button.clicked.connect(lambda *_: self.win.scantool_add_dialog())
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.add_button)
        row.addStretch(1)
        row.addWidget(close)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(words("Outlines and the one-click model are made from the main scan. The design keeps where each "
                            "scan file is, not its points, so keep the files. Ctrl+Z does not undo changes made here."))
        lay.addWidget(self.table, 1)
        lay.addLayout(row)
        self.refresh()

    def rows(self) -> list:
        """[(id (0: the main one), name, path, points or None, visible, colour)]"""
        prj = self.win.project
        out = []
        if prj.source and (prj.points_data is not None or prj.data is None):
            n = None if prj.points_data is None else len(prj.points_data.points)
            out.append((0, Path(prj.source).stem, prj.source, n, prj.scan_main["visible"], prj.scan_main["color"]))
        for e in prj.more_scans:
            pc = prj.scan_clouds.get(e["id"])
            out.append((e["id"], e["name"], e["path"], None if pc is None else len(pc.points), e["visible"], e["color"]))
        return out

    def refresh(self):
        rows = self.rows()
        self.table.setRowCount(len(rows))
        self.boxes = {}
        for r, (sid, name, path, n, visible, colour) in enumerate(rows):
            main = QtWidgets.QRadioButton()
            main.setAutoExclusive(False)
            main.setChecked(sid == 0)
            main.setEnabled(n is not None)
            main.setToolTip("The main scan" if sid == 0 else "Make this the main scan")
            main.clicked.connect(lambda _=False, i=sid: self.win.scantool_make_main(i))
            show = QtWidgets.QCheckBox()
            show.setChecked(visible)
            show.setEnabled(n is not None)
            show.toggled.connect(lambda on, i=sid: self.win.scantool_show_scan(i, on))
            paint = QtWidgets.QPushButton("Its own" if colour is None else "")
            paint.setToolTip("Click for one colour for the whole scan")
            if colour is not None:
                pix = QtGui.QPixmap(28, 14)
                pix.fill(QtGui.QColor(*colour))
                paint.setIcon(QtGui.QIcon(pix))
            menu = QtWidgets.QMenu(paint)
            menu.addAction("Its own colours", lambda i=sid: self.win.scantool_colour(i, None))
            menu.addAction("One colour…", lambda i=sid, c=colour: self.pick_colour(i, c))
            paint.setMenu(menu)
            if n is None:
                last = QtWidgets.QPushButton("Find file…")
                last.clicked.connect(lambda _=False, i=sid: self.win.scantool_find_dialog(i))
            else:
                last = QtWidgets.QPushButton("Remove")
                last.setEnabled(sid != 0)
                last.setToolTip("Takes the scan out of the design (its file stays)" if sid else
                                "The main scan stays: make another one the main scan first")
                last.clicked.connect(lambda _=False, i=sid: self.win.scantool_remove(i))
            item = QtWidgets.QTableWidgetItem(name if n is not None else f"{name} (file not found)")
            item.setToolTip(str(path))
            count = QtWidgets.QTableWidgetItem("" if n is None else f"{n:,}")
            count.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            for c, w in ((0, main), (1, show), (4, paint), (5, last)):
                self.table.setCellWidget(r, c, w)
            self.table.setItem(r, 2, item)
            self.table.setItem(r, 3, count)
            self.boxes[sid] = {"main": main, "show": show, "colour": paint, "last": last}

    def pick_colour(self, sid, now):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*(now or (230, 120, 40))), self, "Colour of the scan")
        if c.isValid():
            self.win.scantool_colour(sid, (c.red(), c.green(), c.blue()))


class ScanBoxDialog(QtWidgets.QDialog):
    """Show the scan inside a box only."""

    def __init__(self, size=(10.0, 10.0, 6.0), selected=True, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Scan box")
        self.around = QtWidgets.QRadioButton("Round what is selected, with this much more on each side")
        self.margin = number(0.5, 0.0, 1000.0)
        self.sized = QtWidgets.QRadioButton("This size, round the middle of " + ("the selection" if selected else
                                                                                  "the view"))
        self.size_boxes = [number(v, 0.01, 100_000.0) for v in size]
        self.turn = number(0.0, -360.0, 360.0, 1, "°", "Counter-clockwise, seen from above")
        self.around.setEnabled(selected)
        self.margin.setEnabled(selected)
        (self.around if selected else self.sized).setChecked(True)
        form = QtWidgets.QFormLayout()
        form.addRow(self.around, self.margin)
        form.addRow(self.sized)
        for name, b in zip(("Width (X)", "Depth (Y)", "Height"), self.size_boxes):
            form.addRow(name, b)
        form.addRow("Turned", self.turn)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(words("Only the scan points inside the box show. The scan itself does not change: "
                            "Tools › Scan › Show all points brings them back."))
        lay.addLayout(form)
        lay.addWidget(ok_cancel(self, "Show"))

    def choice(self) -> dict:
        if self.around.isChecked():
            return {"margin": self.margin.value()}
        return {"size": tuple(b.value() for b in self.size_boxes), "angle": self.turn.value()}


class ScanSliceDialog(QtWidgets.QDialog):
    """Show a thin slice of the scan, for tracing over."""

    def __init__(self, height=1.2, thickness=0.1, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Scan slice")
        self.level = QtWidgets.QRadioButton("Level, for a plan. Its middle is this high above the ground")
        self.upright = QtWidgets.QRadioButton("Upright, through two points you click next")
        self.level.setChecked(True)
        self.height_m = number(height, -10_000.0, 10_000.0)
        self.thick = number(thickness, 0.005, 1000.0, 3, step=0.05)
        self.upright.toggled.connect(lambda on: self.height_m.setEnabled(not on))
        form = QtWidgets.QFormLayout()
        form.addRow(self.level, self.height_m)
        form.addRow(self.upright)
        form.addRow("Thickness", self.thick)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(words("Only a thin slice of the scan shows, to draw over. Tools › Scan › Show all points brings "
                            "the rest back."))
        lay.addLayout(form)
        lay.addWidget(ok_cancel(self, "Show"))


class CheckDialog(QtWidgets.QDialog):
    """Check the model against the scan: how near, and the colours' limit."""

    def __init__(self, what: str, reach=0.5, limit=0.05, skip=0.2, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check the model against the scan")
        self.reach = number(reach, 0.001, 100.0, 3, tip="Points further away belong to something else (trees, cars)")
        self.limit = number(limit, 0.001, 100.0, 3, tip="Full red and full blue start here", step=0.01)
        self.skip = number(skip, 0.0, 100.0, 2,
                           tip="So that the ground round a building does not count. 0: keep all the points")
        form = QtWidgets.QFormLayout()
        form.addRow("Look at points within", self.reach)
        form.addRow("Colours up to ±", self.limit)
        form.addRow("Leave out the points at the foot, up to", self.skip)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(words(f"Checked: {what}. The points get colours: green on the surface, red in front of it, blue "
                            "behind it."))
        lay.addLayout(form)
        lay.addWidget(ok_cancel(self, "Check"))


class ReportDialog(QtWidgets.QDialog):
    """Figures to read, with buttons to save them. It stays open beside the work."""

    def __init__(self, title, text, buttons, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.text = QtWidgets.QPlainTextEdit(text, readOnly=True)
        self.text.setMinimumSize(460, 380)
        row = QtWidgets.QHBoxLayout()
        for name, fn in buttons:
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(lambda _=False, f=fn: f())
            row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(close)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.text, 1)
        lay.addLayout(row)


class CutFillDialog(QtWidgets.QDialog):
    """Cut and fill: the ground as it is, the ground as it is wanted (a surface or a level), and where."""

    def __init__(self, surfaces, level: float, where: str, parent=None):
        """*surfaces*: [(key, name)]; *level*: a height to start from; *where*: the chosen outline, in words."""
        super().__init__(parent)
        self.setWindowTitle("Cut and fill")
        self.now, self.want = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for key, name in surfaces:
            self.now.addItem(name, key)
            self.want.addItem(name, key)
        self.flat = QtWidgets.QRadioButton("A level at this height")
        self.other = QtWidgets.QRadioButton("Another surface")
        self.level = number(level, -100_000.0, 100_000.0, 3, step=0.1)
        self.flat.setChecked(True)
        self.other.setEnabled(len(surfaces) > 1)
        self.want.setCurrentIndex(min(1, len(surfaces) - 1))
        self.want.setEnabled(False)
        self.flat.toggled.connect(lambda on: (self.level.setEnabled(on), self.want.setEnabled(not on)))
        form = QtWidgets.QFormLayout()
        form.addRow("The ground now", self.now)
        form.addRow(self.flat, self.level)
        form.addRow(self.other, self.want)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(words(f"Where: {where}. Cut is the earth to take away, fill the earth to bring, to get from the "
                            "ground now to the one you want."))
        lay.addLayout(form)
        lay.addWidget(ok_cancel(self, "Work it out"))

    def choice(self) -> tuple:
        """(key of the ground now, key of the wanted one or None, the level)"""
        return (self.now.currentData(), self.want.currentData() if self.other.isChecked() else None, self.level.value())


class BreakLinesDialog(QtWidgets.QDialog):
    """A ground through the survey points whose triangles never cross the break lines."""

    def __init__(self, codes, outlines: int, parent=None):
        """*codes*: [(code, points with it)]; *outlines*: how many drawn outlines are selected."""
        super().__init__(parent)
        self.setWindowTitle("Ground with break lines")
        self.codes = QtWidgets.QListWidget()
        for code, n in codes:
            it = QtWidgets.QListWidgetItem(f"{code}  ·  {n:,} points")
            it.setData(Qt.UserRole, code)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.codes.addItem(it)
        self.codes.setEnabled(bool(codes))
        self.outlines = QtWidgets.QCheckBox(f"The selected outlines too ({outlines})")
        self.outlines.setChecked(outlines > 0)
        self.outlines.setEnabled(outlines > 0)
        self.longest = number(0.0, 0.0, 100_000.0)
        self.longest.setSpecialValueText("no limit")
        form = QtWidgets.QFormLayout()
        form.addRow(self.outlines)
        form.addRow("Longest triangle side", self.longest)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(words("Break lines are the edges the ground bends at: kerbs, the top and foot of a bank, a drain. "
                            "Tick the codes whose points follow such a line, in the order they were measured."
                            if codes else "These survey points have no codes. Select drawn outlines to use as break "
                                          "lines."))
        lay.addWidget(self.codes, 1)
        lay.addLayout(form)
        lay.addWidget(ok_cancel(self, "Make the ground"))

    def choice(self) -> tuple:
        """(codes, use the outlines, longest side or None)"""
        rows = [self.codes.item(i) for i in range(self.codes.count())]
        return ([r.data(Qt.UserRole) for r in rows if r.checkState() == Qt.Checked], self.outlines.isChecked(),
                self.longest.value() or None)
