"""The windows of ☰ Tools › Measure and make (measure_make.py opens them): Generate Report, Measure Selection, Cut
List with its cutting plan, and 3D Print Check. They stay open beside the 3D view; nothing in them changes the design
except Mend, which is one undo step."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cut_list as cl, model_report as mr, print_check as pc, solid_ops as so, units

PRINT_BIG = 20000  # triangles: checked on a helper thread above this
THIN_COLOUR, OVER_COLOUR = "#e53935", "#fb8c00"
PRICE_COLUMN = 8
SHEET_SIZES = (("8 × 4 ft board, 2440 × 1220", 2440.0, 1220.0), ("Half board, 1220 × 1220", 1220.0, 1220.0),
               ("3050 × 1525", 3050.0, 1525.0), ("2500 × 1250", 2500.0, 1250.0), ("Laser bed, 600 × 400", 600.0, 400.0))


def _shown(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):,.2f}"
    return str(v)


def _fill(table: QtWidgets.QTableWidget, head, lines, editable=(), total=False) -> None:
    """The lines of cells into the table; *total*: the last line is a total (bold, not editable)."""
    table.blockSignals(True)
    table.clear()
    table.setColumnCount(len(head))
    table.setRowCount(len(lines))
    table.setHorizontalHeaderLabels([str(h) for h in head])
    for r, line in enumerate(lines):
        last = total and r == len(lines) - 1
        for c, v in enumerate(line):
            item = QtWidgets.QTableWidgetItem(_shown(v))
            number = isinstance(v, (int, float, np.number))
            item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignRight if number or c in editable else Qt.AlignLeft))
            if last or c not in editable:
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            if last:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            table.setItem(r, c, item)
    table.resizeColumnsToContents()
    table.blockSignals(False)


def _table() -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget()
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.setAlternatingRowColors(True)
    return t


def _row(*things) -> QtWidgets.QHBoxLayout:
    """A row of widgets; a text is a label, None a gap that grows."""
    box = QtWidgets.QHBoxLayout()
    for w in things:
        if w is None:
            box.addStretch(1)
        else:
            box.addWidget(QtWidgets.QLabel(w) if isinstance(w, str) else w)
    return box


def _boxed(layout) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    w.setLayout(layout)
    return w


def _button(text, fn, tip="") -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    b.setToolTip(tip)
    b.setAutoDefault(False)
    b.clicked.connect(lambda *_: fn())
    return b


def _spin(low, high, value, suffix="", decimals=1, step=1.0) -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(low, high)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


def _quietly(widget, fn) -> None:
    """Change a setting without its signal."""
    was = widget.blockSignals(True)
    try:
        fn()
    finally:
        widget.blockSignals(was)


def _few(names, most: int = 4) -> str:
    names = list(dict.fromkeys(names))
    return ", ".join(names[:most]) + (" and more" if len(names) > most else "")


class _Window(QtWidgets.QDialog):
    """A window beside the 3D view with a line for what was done or what went wrong."""

    def __init__(self, win, title):
        super().__init__(win)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.win = win
        self.setWindowTitle(title)
        self.said = QtWidgets.QLabel("")
        self.said.setWordWrap(True)
        self.said.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def say(self, text):
        self.said.setText(text)

    @property
    def prj(self):
        return self.win.project

    @property
    def unit(self) -> str:
        return getattr(self.prj, "display_unit", "m")

    def _save(self, path, title, name, kinds, write):
        """Ask where (unless *path* is given) and write(path) there. Returns the path, or None."""
        if path is None:
            design = getattr(self.prj, "file_path", None)
            start = str(Path(design).with_name(f"{Path(design).stem} {name}")) if design else name
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, start, kinds)
            if not path:
                return None
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(Path(name).suffix)
        try:
            write(path)
        except OSError:
            self.say(f"Could not write {path.name}. Is it open in another program, or is the folder locked?")
            return None
        except ValueError as e:
            self.say(str(e))
            return None
        self.say(f"Saved {path}")
        return path


# =========================================================================== Measure Selection
class MeasureDialog(_Window):
    def __init__(self, win, items):
        super().__init__(win, "Measure Selection")
        self.items, self.total = items, mr.add_up(items)
        form = QtWidgets.QFormLayout()
        for label, text in self.lines():
            w = QtWidgets.QLabel(text)
            w.setTextInteractionFlags(Qt.TextSelectableByMouse)
            w.setWordWrap(True)
            form.addRow(label, w)
        box = QtWidgets.QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(self.said)
        box.addLayout(_row(_button("Copy", self.copy), None, _button("Close", self.close)))

    def lines(self) -> list:
        t, u = self.total, self.unit
        n = t["count"]
        out = [("Selected", f"{n} thing{'s' if n != 1 else ''}")]
        for key, label in (("floor", "Floor area"), ("wall", "Wall area"), ("roof", "Roof area"),
                           ("surface", "Whole surface")):
            if t[key] is not None:
                out.append((label, units.format_area(t[key], u)))
        if t["closed"]:
            _area, (factor, name) = mr.unit_factors(u)
            out += [("Closed", "Yes"), ("Volume", f"{t['volume'] * factor:,.3f} {name}")]
        else:
            out.append(("Closed", f"No, so there is no volume. With gaps: {_few(t['open'])}. Fix solid in the "
                                  "Extensions menu can mend a model"))
        if n == 1:
            out.append(("Size (L × W × H)", mr.size_text(self.items[0].size, u)))
        return out

    def summary(self) -> str:
        numbers = ("Floor area", "Wall area", "Roof area", "Whole surface", "Volume")
        return " · ".join(f"{a} {b}" for a, b in self.lines() if a in numbers)

    def copy(self):
        QtWidgets.QApplication.clipboard().setText("\n".join(f"{a}\t{b}" for a, b in self.lines()))
        self.say("Copied")


# =========================================================================== Generate Report
class ReportDialog(_Window):
    def __init__(self, win):
        super().__init__(win, "Generate Report")
        self.resize(1000, 520)
        self.by = QtWidgets.QComboBox()
        for key, label in mr.GROUPINGS:
            self.by.addItem(label, key)
        self.scope = QtWidgets.QComboBox()
        self.scope.addItem("Everything shown", "all")
        self.scope.addItem("The selection", "selection")
        self.scope.setCurrentIndex(1 if win._has_selection() else 0)
        self.per = QtWidgets.QComboBox()
        for key, label in mr.PRICE_PER:
            self.per.addItem(label, key)
        self.currency = QtWidgets.QLineEdit("RM")
        self.currency.setMaximumWidth(60)
        self.table = _table()
        self.table.itemChanged.connect(self._typed)
        self.rows, self.cells = [], []  # the report, and the table as it is shown (headings first, the total last)
        note = QtWidgets.QLabel("Type prices in the Price column. The volume is blank where a shape isn't closed.")
        note.setWordWrap(True)
        box = QtWidgets.QVBoxLayout(self)
        box.addLayout(_row("Group by", self.by, "List", self.scope, None, "Price per", self.per, "in", self.currency))
        box.addWidget(self.table, 1)
        box.addWidget(note)
        box.addWidget(self.said)
        box.addLayout(_row(_button("Refresh", self.refresh, "Read the model again"),
                           _button("Select in the model", self.show_rows, "Select what the marked lines are about"),
                           None, _button("Copy", self.copy, "Copy the table, to paste in a spreadsheet"),
                           _button("Save as CSV…", self.save_csv), _button("Close", self.close)))
        for c in (self.by, self.scope):
            c.currentIndexChanged.connect(lambda *_: self.refresh())
        self.per.currentIndexChanged.connect(lambda *_: self.draw())
        self.currency.editingFinished.connect(self.draw)
        self.refresh()

    def _prices(self) -> dict:
        """The prices typed so far, kept with the open design: {(grouping, name): price}."""
        if not isinstance(getattr(self.prj, "report_prices", None), dict):
            self.prj.report_prices = {}
        return self.prj.report_prices

    def refresh(self):
        by = self.by.currentData()
        chosen = self.scope.currentData() == "selection"
        bids, mids = self.win._selection() if chosen else mr.shown_items(self.prj)
        self.rows = mr.build_report(self.prj, by, bids, mids)
        for r in self.rows:
            r.price = self._prices().get((by, r.name), r.price)
        if self.rows:
            self.say("")
        else:
            self.say("Nothing is selected. Select something, or choose \"Everything shown\"." if chosen else
                     "There is nothing in the model yet.")
        self.draw()

    def draw(self):
        head, body, total = mr.report_table(self.rows, self.per.currentData(), self.unit,
                                            self.currency.text().strip() or "RM")
        self.cells = [head, *body, total]
        _fill(self.table, head, [*body, total], editable=(PRICE_COLUMN,), total=True)

    def _typed(self, item):
        if item.column() != PRICE_COLUMN or item.row() >= len(self.rows):
            return
        row, text = self.rows[item.row()], item.text().strip()
        price = mr.parse_price(text)
        if text and price is None:
            self.say(f"\"{text}\" isn't a price. Type a number like 12.50")
        else:
            row.price = price
            key = (self.by.currentData(), row.name)
            if price is None:
                self._prices().pop(key, None)
            else:
                self._prices()[key] = price
            self.say("")
        QtCore.QTimer.singleShot(0, self, self.draw)  # not from inside the table's own change

    def show_rows(self):
        marked = {i.row() for i in self.table.selectedIndexes() if i.row() < len(self.rows)}
        if not marked:
            self.say("Mark one or more lines first.")
            return
        bids = set().union(*(self.rows[r].buildings for r in marked)) & {b.id for b in self.prj.buildings}
        mids = set().union(*(self.rows[r].models for r in marked)) & {m.id for m in self.prj.models}
        self.win._set_selection(bids, mids)
        self.win.plotter.render()

    def copy(self):
        QtWidgets.QApplication.clipboard().setText(mr.table_text(self.cells))
        self.say("Copied: paste it in a spreadsheet")

    def save_csv(self, path=None):
        return self._save(path, "Save the report", "report.csv", "CSV table (*.csv)",
                          lambda p: p.write_bytes(mr.table_csv(self.cells)))


# =========================================================================== Cut List
PAPER, STOCK_FILL, PART_FILL, PART_LINE, INK = "#ffffff", "#f3f1ec", "#dbe9f6", "#41719c", "#1f2933"
TITLE_SHARE = 0.026  # the title line's height, as a share of the drawing's width


def draw_sheet(p: QtGui.QPainter, plan: cl.Plan, n: int, box: QtCore.QRectF) -> None:
    """Sheet *n* of the plan inside *box*, with its title line: the parts to scale, each with its letter and size."""
    s = plan.sheets[n]
    line = box.width() * TITLE_SHARE
    font = QtGui.QFont("Segoe UI")
    font.setPixelSize(max(1, int(line * 0.72)))

    def pen(colour):
        q = QtGui.QPen(QtGui.QColor(colour))
        q.setWidthF(max(line * 0.05, 0.5))
        return q

    p.save()
    p.setFont(font)
    p.setPen(pen(INK))
    title = (f"Sheet {n + 1} of {len(plan.sheets)}: {cl.mm_text(s.length)} × {cl.mm_text(s.width)} mm, "
             f"{cl.mm_text(s.thickness)} mm thick, {s.material}. Waste {100 * s.waste:.1f} %")
    p.drawText(QtCore.QRectF(box.left(), box.top(), box.width(), line), Qt.AlignLeft | Qt.AlignVCenter, title)
    top = box.top() + 1.2 * line
    k = min(box.width() / s.length, max(box.bottom() - top, 1.0) / s.width)
    p.setBrush(QtGui.QColor(STOCK_FILL))
    p.drawRect(QtCore.QRectF(box.left(), top, s.length * k, s.width * k))
    for q in s.placed:
        r = QtCore.QRectF(box.left() + q.x * k, top + (s.width - q.y - q.width) * k, q.length * k, q.width * k)
        p.setPen(pen(PART_LINE))
        p.setBrush(QtGui.QColor(PART_FILL))
        p.drawRect(r)
        p.setPen(pen(INK))
        upright = r.height() > 1.5 * r.width()
        long, short = (r.height(), r.width()) if upright else (r.width(), r.height())
        letter = cl.part_label(q.part)
        px = min(line * 0.7, short * 0.7)
        for text in (f"{letter}  {cl.mm_text(q.length)} × {cl.mm_text(q.width)}", letter):  # the size if it fits
            f = QtGui.QFont(font)
            f.setPixelSize(max(1, int(px)))
            if px < line * 0.3 or QtGui.QFontMetricsF(f).horizontalAdvance(text) > long * 0.95:
                continue
            p.save()
            p.setFont(f)
            p.translate(r.center())
            if upright:
                p.rotate(-90)
            p.drawText(QtCore.QRectF(-long / 2, -short / 2, long, short), Qt.AlignCenter, text)
            p.restore()
            break
    p.restore()


def sheet_height(s: cl.Sheet, width: float) -> float:
    """How tall draw_sheet's box is for the drawing to fill this width."""
    return width * s.width / s.length + 1.2 * TITLE_SHARE * width + 0.5


class PlanView(QtWidgets.QWidget):
    """Every sheet of the plan, under each other, on white paper."""

    WIDEST = 680.0  # a whole sheet stays in sight

    def __init__(self):
        super().__init__()
        self.plan = None
        self.setMinimumWidth(320)

    def set_plan(self, plan):
        self.plan = plan
        self._fit()
        self.update()

    def boxes(self, width) -> list:
        out, y, w = [], 10.0, min(width - 20.0, self.WIDEST)
        for s in (self.plan.sheets if self.plan else []):
            h = sheet_height(s, w)
            out.append(QtCore.QRectF(10, y, w, h))
            y += h + 14
        return out

    def _fit(self):
        b = self.boxes(max(self.width(), 320))
        self.setMinimumHeight(int(b[-1].bottom() + 10) if b else 40)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(e.rect(), QtGui.QColor(PAPER))
        for n, box in enumerate(self.boxes(self.width())):
            if box.intersects(QtCore.QRectF(e.rect())):
                draw_sheet(p, self.plan, n, box)
        p.end()


def write_cut_pdf(path, parts, plan: cl.Plan, title="Cut list") -> int:
    """The cut list, then every sheet's drawing, on A4 pages. Returns the number of pages."""
    writer = QtGui.QPdfWriter(str(path))
    writer.setResolution(300)
    writer.setCreator("PostTerra SketchMapper")
    writer.setTitle(title)
    writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.A4))
    writer.setPageMargins(QtCore.QMarginsF(12, 12, 12, 12), QtGui.QPageLayout.Unit.Millimeter)
    p = QtGui.QPainter()
    if not p.begin(writer):
        raise OSError(f"Could not write {Path(path).name}")
    try:
        W, H, mm = float(writer.width()), float(writer.height()), 300 / 25.4
        pages, y = 1, 0.0

        def room(h):  # on this page, else a new one
            nonlocal pages, y
            if y + h <= H:
                return False
            if not writer.newPage():
                raise OSError(f"Could not write {Path(path).name}")
            pages, y = pages + 1, 0.0
            return True

        def text(x, w, h, t, size_mm=3.0, bold=False, right=False):
            f = QtGui.QFont("Segoe UI")
            f.setPixelSize(int(size_mm * mm))
            f.setBold(bold)
            p.setFont(f)
            p.setPen(QtGui.QColor(INK))
            t = QtGui.QFontMetricsF(f, writer).elidedText(str(t), Qt.ElideRight, w)
            p.drawText(QtCore.QRectF(x, y, w, h), (Qt.AlignRight if right else Qt.AlignLeft) | Qt.AlignVCenter, t)

        text(0, W, 8 * mm, title, 5.0, True)
        y = 9 * mm
        text(0, W, 5 * mm, f"{sum(q.count for q in parts)} pieces, {len(plan.sheets)} sheets or lengths, "
             f"{100 * plan.waste:.1f} % waste, saw cut {cl.mm_text(plan.kerf)} mm")
        y += 7 * mm
        table = cl.list_table(parts)
        share = np.array([0.06, 0.2, 0.07, 0.11, 0.11, 0.13, 0.17, 0.15])
        left = np.concatenate([[0.0], np.cumsum(share)]) * W

        def line(cells, bold=False):
            nonlocal y
            for c, v in enumerate(cells):
                number = isinstance(v, (int, float))
                text(left[c], left[c + 1] - left[c] - 2 * mm, 5 * mm, cl.mm_text(v) if number else v, 2.5, bold,
                     number or 2 <= c <= 5)
            y += 5.5 * mm

        line(table[0], True)
        for cells in table[1:]:
            if room(5.5 * mm):
                line(table[0], True)
            line(cells)
        for i, n in plan.too_big:
            room(6 * mm)
            q = parts[i]
            text(0, W, 5 * mm, f"Too big, not in the plan: part {cl.part_label(i)}, {n} pieces of "
                 f"{cl.mm_text(q.length)} × {cl.mm_text(q.width)} mm", 3.0, True)
            y += 6 * mm
        y += 5 * mm
        for n, s in enumerate(plan.sheets):
            h = min(sheet_height(s, W), H)
            room(h)
            draw_sheet(p, plan, n, QtCore.QRectF(0, y, W, h))
            y += h + 6 * mm
        return pages
    finally:
        p.end()


class CutListDialog(_Window):
    def __init__(self, win, bids, mids):
        super().__init__(win, "Cut List")
        self.resize(1040, 720)
        self.bids, self.mids = set(bids), set(mids)
        self.parts, self.plan = [], None
        self.split = QtWidgets.QCheckBox("Separate pieces")
        self.split.setChecked(True)
        self.split.setToolTip("A model made of several pieces, like a frame: each piece is a part")
        self.stock = QtWidgets.QComboBox()
        self.stock.addItem("Sheets", "sheets")
        self.stock.addItem("Lengths (timber, steel)", "lengths")
        self.stock.setToolTip("Lengths: each part is cut from stock as wide and thick as itself")
        self.sheet_size = QtWidgets.QComboBox()
        for label, a, b in SHEET_SIZES:
            self.sheet_size.addItem(label, (a, b))
        self.sheet_size.addItem("My own size", None)
        self.sheet_l = _spin(10, 100000, 2440, " mm")
        self.sheet_w = _spin(10, 100000, 1220, " mm")
        self.kerf = _spin(0, 50, 3, " mm")
        self.turn = QtWidgets.QCheckBox("Parts may turn")
        self.turn.setChecked(True)
        self.turn.setToolTip("Untick to keep every part's length along the sheet's length (the grain)")
        self.table = _table()
        self.view = PlanView()
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(self.view)
        halves = QtWidgets.QSplitter(Qt.Vertical)
        halves.addWidget(self.table)
        halves.addWidget(area)
        halves.setStretchFactor(0, 2)
        halves.setStretchFactor(1, 3)
        self.outcome = QtWidgets.QLabel("")
        self.outcome.setWordWrap(True)
        box = QtWidgets.QVBoxLayout(self)
        box.addLayout(_row(self.split, self.stock, self.sheet_size, None))
        box.addLayout(_row("Length", self.sheet_l, "Width", self.sheet_w, "Saw cut", self.kerf, self.turn, None))
        box.addWidget(halves, 1)
        box.addWidget(self.outcome)
        box.addWidget(self.said)
        box.addLayout(_row(_button("Use the selection", self.take_selection, "List what is selected now"), None,
                           _button("Copy the list", self.copy), _button("Save the list (CSV)…", self.save_list),
                           _button("Save the plan (CSV)…", self.save_plan), _button("Save as PDF…", self.save_pdf),
                           _button("Close", self.close)))
        self.split.toggled.connect(lambda *_: self.read())
        self.sheet_size.currentIndexChanged.connect(lambda *_: self._size_picked())
        self.stock.currentIndexChanged.connect(lambda *_: self._stock_picked())
        for s in (self.sheet_l, self.sheet_w, self.kerf):
            s.valueChanged.connect(lambda *_: self._size_typed())
        self.turn.toggled.connect(lambda *_: self.lay_out())
        self.read()

    @property
    def sheets(self) -> bool:
        return self.stock.currentData() == "sheets"

    def take_selection(self):
        bids, mids = self.win._selection()
        if not bids and not mids:
            self.say("Select the boards first.")
            return
        self.bids, self.mids = set(bids), set(mids)
        self.read()

    def read(self):
        self.say("")
        try:
            self.parts = cl.parts_of(self.prj, self.bids, self.mids, self.split.isChecked())
        except ValueError as e:
            self.parts = []
            self.say(str(e))
        t = cl.list_table(self.parts)
        _fill(self.table, t[0], t[1:])
        self.lay_out()

    def _size_picked(self):
        size = self.sheet_size.currentData()
        if size is not None:
            _quietly(self.sheet_l, lambda: self.sheet_l.setValue(size[0]))
            _quietly(self.sheet_w, lambda: self.sheet_w.setValue(size[1]))
            self.lay_out()

    def _stock_picked(self):
        for w in (self.sheet_w, self.sheet_size, self.turn):
            w.setEnabled(self.sheets)
        size = self.sheet_size.currentData()
        if not self.sheets:
            _quietly(self.sheet_l, lambda: self.sheet_l.setValue(6000))
        elif size is not None:
            _quietly(self.sheet_l, lambda: self.sheet_l.setValue(size[0]))
        self.lay_out()

    def _size_typed(self):
        size = self.sheet_size.currentData()
        if self.sheets and size is not None and (self.sheet_l.value(), self.sheet_w.value()) != tuple(size):
            _quietly(self.sheet_size, lambda: self.sheet_size.setCurrentIndex(self.sheet_size.count() - 1))  # My own size
        self.lay_out()

    def lay_out(self):
        try:
            self.plan = cl.cutting_plan(self.parts, self.sheet_l.value(), self.sheet_w.value() if self.sheets else None,
                                        self.kerf.value(), self.turn.isChecked() and self.sheets)
        except ValueError as e:
            self.plan = cl.Plan(self.parts, [], [], self.kerf.value(), False)
            self.say(str(e))
        self.view.set_plan(self.plan)
        n = len(self.plan.sheets)
        text = (f"{sum(p.count for p in self.parts):,} pieces, {len(self.parts)} different · {n} "
                f"{'sheet' if self.sheets else 'length'}{'s' if n != 1 else ''}")
        if n:
            text += f" · waste {100 * self.plan.waste:.1f} %"
        if self.plan.too_big:
            text += " · Too big, not in the plan: " + ", ".join(
                f"{cl.part_label(i)} ({k})" for i, k in self.plan.too_big)
        self.outcome.setText(text)

    def copy(self):
        QtWidgets.QApplication.clipboard().setText(mr.table_text(cl.list_table(self.parts)))
        self.say("Copied: paste it in a spreadsheet")

    def save_list(self, path=None):
        return self._save(path, "Save the cut list", "cut list.csv", "CSV table (*.csv)",
                          lambda p: p.write_bytes(mr.table_csv(cl.list_table(self.parts))))

    def save_plan(self, path=None):
        return self._save(path, "Save the cutting plan", "cutting plan.csv", "CSV table (*.csv)",
                          lambda p: p.write_bytes(mr.table_csv(cl.plan_table(self.plan))))

    def save_pdf(self, path=None):
        if not self.parts:
            self.say("There are no parts to save. Select the boards first.")
            return None
        return self._save(path, "Save the cut list and plan", "cut list.pdf", "PDF (*.pdf)",
                          lambda p: write_cut_pdf(p, self.parts, self.plan))


# =========================================================================== 3D Print Check
class PrintDialog(_Window):
    ACTORS = ("mm_print_thin", "mm_print_over")
    AGAIN = "Press Check to look again."

    def __init__(self, win, bids, mids):
        super().__init__(win, "3D Print Check")
        self.bids, self.mids = set(bids), set(mids)
        self.found: pc.Check | None = None
        self._seen = None  # the design as it was checked
        self._watch = QtCore.QTimer(self, interval=500, timeout=self._still_the_same)
        self.scale = _spin(0.001, 100000, 100, "", 3, 10)
        self.scale.setPrefix("1 : ")
        self.bed = QtWidgets.QComboBox()
        for label, size in pc.BEDS:
            self.bed.addItem(label, size)
        self.bed.addItem("My own size", None)
        self.bed_size = [_spin(1, 10000, v, " mm", 0, 10) for v in pc.BEDS[0][1]]
        self.thin = _spin(0.05, 50, 1.0, " mm", 2, 0.1)
        self.angle = _spin(5, 89, 45, "°", 0, 5)
        form = QtWidgets.QFormLayout()
        form.addRow("Print scale", self.scale)
        form.addRow("Printer bed", self.bed)
        form.addRow("", _boxed(_row(*self.bed_size)))
        form.addRow("Walls thinner than", self.thin)
        form.addRow("Undersides leaning out over", self.angle)
        self.rows = {}
        out = QtWidgets.QFormLayout()
        for key, label in (("closed", "Closed"), ("size", "Size of the print"), ("thin", "Thin walls"),
                           ("over", "Needs supports")):
            w = self.rows[key] = QtWidgets.QLabel("")
            w.setWordWrap(True)
            out.addRow(label, w)
        self.mend_button = _button("Mend", self.mend, "Fill holes and turn faces round, so the models are closed")
        box = QtWidgets.QVBoxLayout(self)
        box.addLayout(form)
        box.addLayout(_row(_button("Check", self.check),
                           _button("Scale to fit", self.scale_to_fit, "The biggest print that fits the bed"),
                           self.mend_button, _button("Use the selection", self.take_selection), None))
        box.addLayout(out)
        box.addWidget(self.said)
        box.addLayout(_row(_button("Save as STL…", lambda: self.save(None, ".stl")),
                           _button("Save as 3MF…", lambda: self.save(None, ".3mf")), None,
                           _button("Close", self.close)))
        self.bed.currentIndexChanged.connect(lambda *_: self._bed_picked())
        for s in self.bed_size:
            s.valueChanged.connect(lambda *_: self._bed_typed())
        for s in (self.scale, self.thin, self.angle):
            s.valueChanged.connect(lambda *_: self.stale(self.AGAIN))
        self.check()

    # ---- the settings
    def bed_now(self) -> tuple:
        return tuple(s.value() for s in self.bed_size)

    def _bed_picked(self):
        for s, v in zip(self.bed_size, self.bed.currentData() or ()):
            _quietly(s, lambda s=s, v=v: s.setValue(v))
        self.stale(self.AGAIN)

    def _bed_typed(self):
        if self.bed.currentData() is not None and self.bed_now() != tuple(self.bed.currentData()):
            _quietly(self.bed, lambda: self.bed.setCurrentIndex(self.bed.count() - 1))  # My own size
        self.stale(self.AGAIN)

    def take_selection(self):
        bids, mids = self.win._selection()
        if not bids and not mids:
            self.say("Select a building or a model first.")
            return
        self.bids, self.mids = set(bids), set(mids)
        self.check()

    def _bodies(self) -> list:
        bodies = pc.bodies_of(self.prj, self.bids, self.mids)
        if not bodies:
            raise ValueError("What was checked is gone. Select something and press \"Use the selection\".")
        return bodies

    def _stamp(self) -> tuple:
        return id(self.prj), self.prj._rev

    # ---- the check
    def check(self):
        self.stale("")
        scale, bed, thin, angle = self.scale.value(), self.bed_now(), self.thin.value(), self.angle.value()
        stamp = self._stamp()
        try:
            bodies = self._bodies()
        except ValueError as e:
            self.say(str(e))
            return None

        def work():
            try:
                return pc.check_bodies(bodies, scale, bed, thin, angle)
            except ValueError as e:
                return e

        def done(r):
            if isinstance(r, Exception):
                self.say(str(r))
                return None
            if stamp != self._stamp():
                self.say("The design changed meanwhile. " + self.AGAIN)
                return None
            self.found, self._seen = r, stamp
            self._show()
            return r

        if sum(len(b.F) for b in bodies) > PRINT_BIG and not self.win.synchronous:
            self.win.run_task("Checking…", work, done)
            return None
        return done(work())

    def _show(self):
        r = self.found
        self.rows["closed"].setText("Yes" if not r.open else f"No. With gaps: {_few(r.open)}. Press Mend")
        self.rows["size"].setText(" × ".join(f"{v:.1f}" for v in r.size) + " mm: " + (
            "fits the bed" if r.fits else "too big for the bed. Press Scale to fit"))
        self.rows["thin"].setText("None" if r.thinnest is None else
                                  f"{r.thin_area / 100:,.1f} cm², the thinnest {r.thinnest:.2f} mm (in red)")
        self.rows["over"].setText("No" if r.over_area <= 0 else f"{r.over_area / 100:,.1f} cm², "
                                  f"{100 * r.over_share:.1f} % of the surface (in orange)")
        self.say("Ready to print" if r.ready else "")
        for name, tri, colour in zip(self.ACTORS, (r.thin_triangles, r.over_triangles), (THIN_COLOUR, OVER_COLOUR)):
            if len(tri):
                self._paint(name, tri, colour)
        self.win.plotter.render()
        self._watch.start()

    def _paint(self, name, tri, colour):
        import pyvista as pv

        faces = np.column_stack([np.full(len(tri), 3), np.arange(3 * len(tri)).reshape(-1, 3)]).ravel()
        actor = self.win.plotter.add_mesh(pv.PolyData(np.asarray(tri, float).reshape(-1, 3), faces), color=colour,
                                          pickable=False, name=name, reset_camera=False, lighting=False, opacity=0.85)
        mapper = actor.GetMapper()  # drawn over the face it lies on
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)

    def clear_colours(self):
        shown = [n for n in self.ACTORS if n in self.win.plotter.actors]
        for n in shown:
            self.win.plotter.remove_actor(n, render=False)
        if shown:
            self.win.plotter.render()

    def stale(self, text):
        """What is shown no longer holds (a setting or the design changed)."""
        self._watch.stop()
        self.found = self._seen = None
        for w in self.rows.values():
            w.setText("")
        self.clear_colours()
        self.say(text)

    def _still_the_same(self):
        if self._seen is not None and self._seen != self._stamp():
            self.stale("The design changed. " + self.AGAIN)

    # ---- the buttons
    def scale_to_fit(self):
        try:
            n = pc.scale_to_fit(self._bodies(), self.bed_now())
        except ValueError as e:
            self.say(str(e))
            return None
        self.scale.setValue(n)
        self.check()
        self.say(f"1:{n} is the biggest whole scale that fits. The design itself stays as it is.")
        return n

    def mend(self):
        """Extensions › Fix solid on each model that isn't closed (one undo step for all of them)."""
        prj = self.prj
        mids = [b.id for b in pc.bodies_of(prj, (), self.mids) if not b.closed]
        if not mids:
            self.say("Nothing to mend.")
            return None
        rev = prj._rev

        def work():
            out = []
            for mid in mids:
                try:
                    out.append((mid, so.mend_model(prj, mid)))
                except ValueError as e:
                    out.append((mid, e))
            return out

        def done(results):
            if prj is not self.prj or prj._rev != rev:
                self.say("The design changed while that was worked out. Try again.")
                return None
            good = [(mid, r) for mid, r in results if not isinstance(r, Exception)]
            said = [str(r) for _mid, r in results if isinstance(r, Exception)]
            if good:
                with so._OneStep(prj):
                    for mid, r in good:
                        so.put_mended(prj, mid, *r)
                self.win._after_model_change()
                self.win._set_selection(self.bids, self.mids)
            self.check()
            left = [b.name for b in pc.bodies_of(prj, (), {mid for mid, _r in good}) if not b.closed]
            if left:
                said.append(f"Still not closed: {_few(left)}. Faces cross or are missing there: draw it again")
            self.say(". ".join(said) or "Mended (Ctrl+Z to undo)")
            return good

        if sum(prj.model(m).triangles for m in mids) > PRINT_BIG and not self.win.synchronous:
            self.win.run_task("Mending…", work, done)
            return None
        return done(work())

    def save(self, path=None, suffix=".stl"):
        n = self.scale.value()
        out = self._save(path, "Save for 3D printing", f"print{suffix}", f"3D printing (*{suffix})",
                         lambda p: pc.save_print(self._bodies(), p, n))
        if out is not None:
            size = " × ".join(f"{v:.1f}" for v in pc.size_mm(self._bodies(), n))
            self.say(f"Saved {out} in millimetres at 1:{n:g} ({size} mm)")
        return out

    def hideEvent(self, e):
        self.stale(self.AGAIN)  # the colours go with the window
        super().hideEvent(e)
