"""The Drawing sheets window (File > Drawing sheets...): sheets, their views, a live preview, PDF / DXF / PNG export.

Every change goes through sheets.store.set_sheets (one undo step each); the window reloads itself when the project
changed behind its back (Undo in the main window), and an edit that would land on a project changed since the window
last loaded it (a spin box saved 600 ms after an Undo) is dropped for the reload instead of undoing the Undo. Drawing,
painting and DXF code is imported only when used, and a sheet that cannot be drawn shows its error in the warnings
area instead of crashing the window. Preview and export run with a wait cursor.

The title block's project name is the open project file's (the main window's top bar shows its name: opening a
project and Save as set it, New clears it), else the design's title, else its source file's name.
"""
from __future__ import annotations

import contextlib
import datetime
import math
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import features
from ..sheets import model, store
from . import theme

SIDE_NAMES = {"N": "North", "E": "East", "S": "South", "W": "West"}  # tooltips of the side boxes
SPIN_DELAY_MS = 600
FOLDER_KEY = "sheets/folder"
PREVIEW_DPI = 60
PREVIEW_DELAY_MS = 400
NOT_AVAILABLE = "{kind} (not available in this copy)"
PROJECT_EXTS = (".ptsm", ".vynl")  # gui.PROJECT_EXTS: what the top bar may show as the open project file


def add_menu_entry(menu, win):
    """"Drawing sheets..." in *menu*, only while the "sheets" feature is switched on."""
    if not features.enabled("sheets"):
        return None
    act = menu.addAction("Drawing sheets…")
    act.triggered.connect(lambda *_: open_sheets_window(win))
    return act


def open_sheets_window(win) -> "SheetsWindow":
    """The one Drawing sheets window of *win*: created on first use, then shown, raised and refreshed."""
    w = getattr(win, "_sheets_window", None)
    if w is None:
        w = SheetsWindow(win)
        win._sheets_window = w
    else:
        w.reload_if_changed()
    w.show()
    w.raise_()
    w.activateWindow()
    return w


@contextlib.contextmanager
def _waiting():
    """A wait cursor while a sheet is drawn or written (it runs on the GUI thread)."""
    QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()


def _items_count(items) -> int:
    if not items:
        return 0
    return sum(len(v) for v in items.values() if isinstance(v, list))


class SheetsWindow(QtWidgets.QDialog):
    def __init__(self, win, parent=None):
        super().__init__(parent or (win if isinstance(win, QtWidgets.QWidget) else None))
        self.win = win
        self.setWindowTitle("Drawing sheets")
        self.setModal(False)
        self.resize(1180, 700)
        self._busy = False
        self._prj = win.project  # the project this window loaded; edits only ever go here
        self._sheets: list = []
        self._rev = None
        self._preview_img = None
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(PREVIEW_DELAY_MS)
        self._timer.timeout.connect(self.refresh_preview)
        self._build()
        self._load(first=True)

    # ---- project access --------------------------------------------------------------------------------------
    @property
    def prj(self):
        return self._prj

    def _project_name(self) -> str:
        """The open project file's name (without .ptsm), else the design's title, else its source file's; "" for
        none (the title block then says "Untitled design")."""
        label = getattr(getattr(self.win, "top_bar", None), "file_label", None)
        try:
            shown = Path(str(label.toolTip())) if label is not None else None
        except Exception:
            shown = None
        if shown is not None and shown.suffix.lower() in PROJECT_EXTS and shown.stem:
            return shown.stem
        title = str(getattr(self.prj, "title", "") or "").strip()
        if title:
            return title
        src = str(getattr(self.prj, "source", "") or "")
        return Path(src).stem if src else ""

    def _selection_items(self):
        try:
            bids = sorted(int(i) for i in self.win._selected_building_ids())
        except Exception:
            bids = []
        mids = sorted(int(i) for i in getattr(self.win, "selected_models", ()) or ())
        rids = sorted(int(i) for i in getattr(self.win, "selected_rooms", None) or ())
        if bids or mids or rids:
            return {"buildings": bids, "models": mids, "rooms": rids}
        return None

    # ---- building the window ---------------------------------------------------------------------------------
    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)
        cols = QtWidgets.QHBoxLayout()
        outer.addLayout(cols, 1)

        # left: sheets
        left = QtWidgets.QVBoxLayout()
        left.addWidget(QtWidgets.QLabel("Sheets"))
        self.sheet_list = QtWidgets.QListWidget()
        self.sheet_list.setMinimumWidth(170)
        left.addWidget(self.sheet_list, 1)
        row = QtWidgets.QHBoxLayout()
        self.add_sheet_btn = QtWidgets.QPushButton("Add sheet")
        self.remove_sheet_btn = QtWidgets.QPushButton("Remove")
        row.addWidget(self.add_sheet_btn)
        row.addWidget(self.remove_sheet_btn)
        left.addLayout(row)
        self.sheet_form = QtWidgets.QFormLayout()
        self.paper = QtWidgets.QComboBox()
        self.paper.addItems(list(model.PAPERS))
        self.orient = QtWidgets.QComboBox()
        self.orient.addItems(["Landscape", "Portrait"])
        self.title_edit = QtWidgets.QLineEdit()
        self.number_edit = QtWidgets.QLineEdit()
        self.revision_edit = QtWidgets.QLineEdit()
        self.drawn_by_edit = QtWidgets.QLineEdit()
        self.date_edit = QtWidgets.QLineEdit()
        self.date_edit.setPlaceholderText("Today")
        self.note_edit = QtWidgets.QLineEdit()
        for label, w in (("Paper", self.paper), ("", self.orient), ("Drawing title", self.title_edit),
                         ("Sheet number", self.number_edit), ("Revision", self.revision_edit),
                         ("Drawn by", self.drawn_by_edit), ("Date", self.date_edit), ("Note", self.note_edit)):
            self.sheet_form.addRow(label, w)
        left.addLayout(self.sheet_form)
        cols.addLayout(left, 2)

        # middle: views
        mid = QtWidgets.QVBoxLayout()
        mid.addWidget(QtWidgets.QLabel("Views on this sheet"))
        self.view_list = QtWidgets.QListWidget()
        self.view_list.setMinimumWidth(190)
        mid.addWidget(self.view_list, 1)
        row = QtWidgets.QHBoxLayout()
        self.add_view_btn = QtWidgets.QToolButton()
        self.add_view_btn.setText("Add view")
        self.add_view_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.add_view_menu = QtWidgets.QMenu(self.add_view_btn)
        self.add_view_btn.setMenu(self.add_view_menu)
        self.add_view_menu.aboutToShow.connect(self._fill_add_menu)
        self.remove_view_btn = QtWidgets.QPushButton("Remove")
        row.addWidget(self.add_view_btn)
        row.addWidget(self.remove_view_btn)
        mid.addLayout(row)
        self.view_form = QtWidgets.QFormLayout()
        self.scale = QtWidgets.QComboBox()
        for s in model.SCALES:
            self.scale.addItem(f"1:{s}", s)
        self.fit_btn = QtWidgets.QPushButton("Fit")
        srow = QtWidgets.QHBoxLayout()
        srow.setContentsMargins(0, 0, 0, 0)
        srow.addWidget(self.scale, 1)
        srow.addWidget(self.fit_btn)
        self.scale_row = QtWidgets.QWidget()
        self.scale_row.setLayout(srow)
        self.view_title = QtWidgets.QLineEdit()
        self.view_title.setPlaceholderText("Automatic")
        self.shows = QtWidgets.QLabel("")
        self.cut_height = QtWidgets.QDoubleSpinBox()
        self.cut_height.setRange(0.1, 20.0)
        self.cut_height.setSingleStep(0.1)
        self.cut_height.setDecimals(2)
        self.cut_height.setKeyboardTracking(False)
        self.cut_height.setValue(1.2)
        self.looking = QtWidgets.QComboBox()
        for s in model.SIDES:
            self.looking.addItem(s, s)
        self.offset = QtWidgets.QDoubleSpinBox()
        self.offset.setRange(-1000.0, 1000.0)
        self.offset.setDecimals(2)
        self.offset.setSingleStep(0.5)
        self.offset.setKeyboardTracking(False)
        self.plane_btn = QtWidgets.QPushButton("Use the Section tool's plane")
        self.side = QtWidgets.QComboBox()
        for s in model.SIDES:
            self.side.addItem(s, s)
        self.hidden = QtWidgets.QCheckBox("Show hidden lines dashed")
        self._rows = {
            "scale": (self.scale_row, "Scale"),
            "title": (self.view_title, "Title"),
            "shows": (self.shows, "What it shows"),
            "cut": (self.cut_height, "Cut height above the lowest floor (m)"),
            "looking": (self.looking, "Looking"),
            "offset": (self.offset, "Offset (m)"),
            "plane": (self.plane_btn, ""),
            "side": (self.side, "Side"),
            "hidden": (self.hidden, ""),
        }
        for w, label in self._rows.values():
            self.view_form.addRow(label, w)
        mid.addLayout(self.view_form)
        mid_w = QtWidgets.QWidget()
        mid_w.setLayout(mid)
        mid_w.setMaximumWidth(340)
        mid.setContentsMargins(0, 0, 0, 0)
        cols.addWidget(mid_w, 2)

        # right: preview + warnings
        right = QtWidgets.QVBoxLayout()
        self.preview = QtWidgets.QLabel("")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(380, 320)
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.preview.setFrameShape(QtWidgets.QFrame.StyledPanel)
        try:  # paper stays white; the frame around it follows the theme
            self.preview.setStyleSheet(f"background: {theme.palette().get('panel', '#fafaf8')};")
        except Exception:
            pass
        right.addWidget(self.preview, 1)
        self.warnings = QtWidgets.QLabel("")
        self.warnings.setWordWrap(True)
        self.warnings.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.warnings.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.warnings.setMinimumHeight(60)
        right.addWidget(self.warnings)
        cols.addLayout(right, 6)

        # bottom
        bottom = QtWidgets.QHBoxLayout()
        self.pdf_btn = QtWidgets.QPushButton("Export PDF…")
        self.dxf_btn = QtWidgets.QPushButton("Export DXF…")
        self.dwg_btn = QtWidgets.QPushButton("Export DWG…")
        self.dwg_btn.setToolTip(
            "Export as binary AutoCAD DWG (uses installed ODA File Converter, LibreDWG, or QCAD)"
        )
        self.png_btn = QtWidgets.QPushButton("Save picture (PNG)…")
        self.close_btn = QtWidgets.QPushButton("Close")
        for b in (self.pdf_btn, self.dxf_btn, self.dwg_btn, self.png_btn):
            bottom.addWidget(b)
        bottom.addStretch(1)
        bottom.addWidget(self.close_btn)
        outer.addLayout(bottom)

        # wiring
        self.sheet_list.currentRowChanged.connect(self._sheet_picked)
        self.view_list.currentRowChanged.connect(self._view_picked)
        self.add_sheet_btn.clicked.connect(lambda *_: self.add_sheet())
        self.remove_sheet_btn.clicked.connect(lambda *_: self.remove_sheet())
        self.remove_view_btn.clicked.connect(lambda *_: self.remove_view())
        self.paper.activated.connect(lambda *_: self._set_sheet("paper", self.paper.currentText()))
        self.orient.activated.connect(lambda *_: self._set_sheet("landscape", self.orient.currentIndex() == 0))
        for attr, ed in (("title", self.title_edit), ("number", self.number_edit),
                         ("revision", self.revision_edit), ("drawn_by", self.drawn_by_edit),
                         ("date", self.date_edit), ("note", self.note_edit)):
            ed.editingFinished.connect(lambda a=attr, e=ed: self._set_sheet(a, e.text().strip()))
        self.scale.activated.connect(lambda *_: self._set_view("scale", self.scale.currentData()))
        self.fit_btn.clicked.connect(lambda *_: self.fit_scale())
        self.view_title.editingFinished.connect(lambda: self._set_view("title", self.view_title.text().strip()))
        self._spin_timer = QtCore.QTimer(self)
        self._spin_timer.setSingleShot(True)
        self._spin_timer.setInterval(SPIN_DELAY_MS)
        self._spin_timer.timeout.connect(self.flush_spin)
        self._spin_pending = None
        self.cut_height.valueChanged.connect(lambda v: self._spin_changed("cut_above"))
        self.cut_height.editingFinished.connect(self.flush_spin)
        self.offset.editingFinished.connect(self.flush_spin)
        self.looking.activated.connect(lambda *_: self._set_side_option("side", self.looking.currentData()))
        self.offset.valueChanged.connect(lambda v: self._spin_changed("offset"))
        for combo in (self.looking, self.side):
            for i, sd in enumerate(model.SIDES):
                combo.setItemData(i, SIDE_NAMES[sd], Qt.ToolTipRole)
        self.plane_btn.clicked.connect(lambda *_: self.use_section_plane())
        self.side.activated.connect(lambda *_: self._set_option("side", self.side.currentData()))
        self.hidden.clicked.connect(lambda checked=False: self._set_option("hidden", bool(checked)))
        self.pdf_btn.clicked.connect(lambda *_: self.export_pdf())
        self.dxf_btn.clicked.connect(lambda *_: self.export_dxf())
        self.dwg_btn.clicked.connect(lambda *_: self.export_dwg())
        self.png_btn.clicked.connect(lambda *_: self.save_png())
        self.close_btn.clicked.connect(self.close)
        self._fill_add_menu()

    # ---- state <-> project -----------------------------------------------------------------------------------
    def _project_switched(self) -> bool:
        """The main window opened another project: forget pending edits and load that one instead."""
        if self.win.project is self._prj:
            return False
        self._spin_pending = None
        self._spin_timer.stop()
        self._load(first=True)
        self.schedule_preview()
        return True

    def _load(self, first: bool = False):
        self._prj = self.win.project
        prj = self._prj
        self._sheets = store.sheets_of(prj)
        self._rev = getattr(prj, "_rev", None)
        if first and not self._sheets:
            self._sheets = [self._new_sheet(first_view=True)]
            self._commit(preview=False)
        self._fill_sheets(0)

    def reload_if_changed(self) -> bool:
        """Reload sheets when the project moved on without this window (Undo/Redo in the main window)."""
        if self._project_switched():
            return True
        if getattr(self.prj, "_rev", None) == self._rev:
            return False
        keep_s, keep_v = self.sheet_list.currentRow(), self.view_list.currentRow()
        self._sheets = store.sheets_of(self.prj)
        self._rev = getattr(self.prj, "_rev", None)
        self._fill_sheets(keep_s, keep_v)
        self.schedule_preview()
        return True

    def event(self, e):
        if e.type() == QtCore.QEvent.WindowActivate:
            try:
                self.reload_if_changed()
            except Exception as ex:  # never let a stale project crash the window
                self._warn([f"Could not reload the sheets: {ex}"])
        return super().event(e)

    def _commit(self, preview: bool = True) -> bool:
        if self._project_switched():
            return False  # the edit was made on the old project's sheets: never written into the new one
        if getattr(self.prj, "_rev", None) != self._rev:
            self.reload_if_changed()  # changed behind the window (an Undo): the edit is dropped, the Undo stands
            return False
        changed = store.set_sheets(self.prj, self._sheets)
        self._rev = getattr(self.prj, "_rev", None)
        if preview:
            self.schedule_preview()
        return changed

    def _new_sheet(self, first_view: bool = False) -> model.Sheet:
        sh = model.Sheet(name=model.next_sheet_name(self._sheets), drawn_by=store.last_drawn_by(),
                         number=str(len(self._sheets) + 1))
        if first_view:
            sh.views.append(self._new_view(self._first_kind(), sh))
        return sh

    def _first_kind(self) -> str:
        """A plan; a site plan for a project with only terrain or survey data (nothing a plan could cut)."""
        from ..sheets import kinds, scene

        if "site" not in kinds.VIEW_KINDS:
            return "plan"
        items = self._selection_items()
        try:
            sc = scene.gather(self.prj, items)
        except Exception:
            return "plan"
        if sc.items:
            return "plan"
        survey = any(getattr(self.prj, k, None) for k in ("survey_points", "contours"))
        if sc.ground or survey or kinds.view_extent(self.prj, model.ViewSpec("site", 100, items=items)):
            return "site"
        return "plan"

    def _new_view(self, kind: str, sheet: model.Sheet) -> model.ViewSpec:
        from ..sheets import kinds

        items = self._selection_items()
        spec = model.ViewSpec(kind=kind, scale=100, items=items)
        spec.options = kinds.new_options(self.prj, kind, items)  # the kind's own (e.g. which profile)
        spec.scale = self._fit_for(sheet, spec) or 100
        return spec

    # ---- current sheet / view --------------------------------------------------------------------------------
    def _cur_sheet(self):
        i = self.sheet_list.currentRow()
        return self._sheets[i] if 0 <= i < len(self._sheets) else None

    def _cur_view(self):
        sh = self._cur_sheet()
        i = self.view_list.currentRow()
        return sh.views[i] if sh is not None and 0 <= i < len(sh.views) else None

    def _fill_sheets(self, select: int = 0, select_view: int = 0):
        self._busy = True
        try:
            self.sheet_list.clear()
            for s in self._sheets:
                self.sheet_list.addItem(s.name)
            if self._sheets:
                self.sheet_list.setCurrentRow(max(0, min(select, len(self._sheets) - 1)))
        finally:
            self._busy = False
        self._show_sheet(select_view)

    def _sheet_picked(self, _row):
        if not self._busy:
            self.flush_spin()
            self._show_sheet(0)
            self.schedule_preview()

    def _show_sheet(self, select_view: int = 0):
        self._busy = True
        try:
            sh = self._cur_sheet()
            for w in (self.paper, self.orient, self.title_edit, self.number_edit, self.revision_edit,
                      self.drawn_by_edit, self.date_edit, self.note_edit):
                w.setEnabled(sh is not None)
            self.remove_sheet_btn.setEnabled(sh is not None)
            self.add_view_btn.setEnabled(sh is not None)
            if sh is not None:
                self.paper.setCurrentText(sh.paper)
                self.orient.setCurrentIndex(0 if sh.landscape else 1)
                self.title_edit.setText(sh.title)
                self.number_edit.setText(sh.number)
                self.revision_edit.setText(sh.revision)
                self.drawn_by_edit.setText(sh.drawn_by)
                self.date_edit.setText(sh.date)
                self.note_edit.setText(sh.note)
            self.view_list.clear()
            if sh is not None:
                for v in sh.views:
                    self.view_list.addItem(self._view_text(v))
                if sh.views:
                    self.view_list.setCurrentRow(max(0, min(select_view, len(sh.views) - 1)))
        finally:
            self._busy = False
        self._show_view()

    def _view_text(self, v: model.ViewSpec) -> str:
        from ..sheets import kinds

        k = kinds.VIEW_KINDS.get(v.kind)
        if k is None:
            return NOT_AVAILABLE.format(kind=v.kind)
        return f"{k.label}: {v.title}" if v.title else k.label

    def _view_picked(self, _row):
        if not self._busy:
            self.flush_spin()
            self._show_view()
            self.schedule_preview()

    def _show_view(self):
        from ..sheets import kinds

        self._busy = True
        try:
            v = self._cur_view()
            self.remove_view_btn.setEnabled(v is not None)
            known = v is not None and v.kind in kinds.VIEW_KINDS
            for w, _ in self._rows.values():
                w.setEnabled(known)
            show = {k: False for k in self._rows}
            if v is not None:
                show.update(scale=True, title=True, shows=True, hidden=True)
                if v.kind == "plan":
                    show["cut"] = True
                elif v.kind == "section":
                    show.update(looking=True, offset=True, plane=True)
                elif v.kind == "elevation":
                    show["side"] = True
            for k, (w, _label) in self._rows.items():
                self.view_form.setRowVisible(w, show[k])
            if v is not None:
                o = v.options
                self.scale.setCurrentIndex(max(0, self.scale.findData(int(v.scale))))
                self.view_title.setText(v.title)
                n = _items_count(v.items)
                self.shows.setText("Whole design" if v.items is None
                                   else f"The selection when added ({n} item{'' if n == 1 else 's'})")
                self.cut_height.setValue(float(o.get("cut_above", 1.2)) if _isnum(o.get("cut_above", 1.2)) else 1.2)
                self.looking.setCurrentIndex(max(0, self.looking.findData(o.get("side", "N"))))
                self.offset.setValue(float(o.get("offset", 0.0)) if _isnum(o.get("offset", 0.0)) else 0.0)
                self.side.setCurrentIndex(max(0, self.side.findData(o.get("side", "S"))))
                self.hidden.setChecked(bool(o.get("hidden", False)))
                using = "origin" in o and "normal" in o
                self.plane_btn.setText("Using the Section tool's plane" if using else "Use the Section tool's plane")
                self.plane_btn.setEnabled(known and self._section_plane() is not None)
        finally:
            self._busy = False

    # ---- edits -----------------------------------------------------------------------------------------------
    def _set_sheet(self, attr: str, value):
        sh = self._cur_sheet()
        if self._busy or sh is None:
            return
        if getattr(sh, attr) == value:
            return
        setattr(sh, attr, value)
        if attr == "drawn_by":
            store.remember_drawn_by(value)
        self._commit()

    def _set_view(self, attr: str, value):
        v = self._cur_view()
        if self._busy or v is None or getattr(v, attr) == value:
            return
        setattr(v, attr, value)
        if attr == "title":
            self._relabel_view()
        self._commit()

    def _set_option(self, key: str, value):
        v = self._cur_view()
        if self._busy or v is None or v.options.get(key) == value:
            return
        v.options[key] = value
        self._commit()

    def _set_side_option(self, key: str, value):
        """Looking / Offset of a section: picking either drops the Section tool's plane."""
        v = self._cur_view()
        if self._busy or v is None:
            return
        before = dict(v.options)
        v.options.pop("origin", None)
        v.options.pop("normal", None)
        v.options[key] = value
        if v.options == before:
            return
        self._commit()
        self._show_view()

    def _relabel_view(self):
        sh, i = self._cur_sheet(), self.view_list.currentRow()
        if sh is not None and 0 <= i < len(sh.views):
            self.view_list.item(i).setText(self._view_text(sh.views[i]))

    def add_sheet(self):
        self._sheets.append(self._new_sheet())
        self._commit()
        self._fill_sheets(len(self._sheets) - 1)

    def remove_sheet(self):
        i = self.sheet_list.currentRow()
        if not 0 <= i < len(self._sheets):
            return
        del self._sheets[i]
        self._commit()
        self._fill_sheets(i)

    def _fill_add_menu(self):
        from ..sheets import kinds

        self.add_view_menu.clear()
        for name, k in list(kinds.VIEW_KINDS.items()):
            try:
                ok = bool(k.available(self.prj))
            except Exception:
                ok = False
            if not ok:
                continue
            act = self.add_view_menu.addAction(k.label)
            act.setData(name)
            act.triggered.connect(lambda *_a, n=name: self.add_view(n))

    def add_view(self, kind: str):
        sh = self._cur_sheet()
        if sh is None:
            return
        sh.views.append(self._new_view(kind, sh))
        self._commit()
        self._show_sheet(len(sh.views) - 1)

    def remove_view(self):
        sh, i = self._cur_sheet(), self.view_list.currentRow()
        if sh is None or not 0 <= i < len(sh.views):
            return
        del sh.views[i]
        self._commit()
        self._show_sheet(i)

    # ---- section tool plane ----------------------------------------------------------------------------------
    def _section_plane(self):
        sec = getattr(self.win, "section", None)
        if not sec:
            return None
        try:
            origin = [float(x) for x in sec["origin"]][:3]
            n = np.asarray(sec["normal"], float).reshape(-1)[:3]
        except Exception:
            return None
        h = math.hypot(n[0], n[1])
        if len(origin) < 3 or not np.isfinite(h) or h < 1e-6:
            return None  # a flat (horizontal) plane cannot make a section drawing
        return origin, [float(n[0] / h), float(n[1] / h), 0.0]

    def use_section_plane(self):
        v = self._cur_view()
        plane = self._section_plane()
        if self._busy or v is None or plane is None:
            return
        v.options["origin"], v.options["normal"] = plane
        self._commit()
        self._show_view()

    # ---- scale -----------------------------------------------------------------------------------------------
    def _view_area(self, sheet: model.Sheet):
        """(width, height) in paper mm of the area a view may use."""
        from ..sheets import layout

        x0, y0, x1, y1 = layout.view_area(sheet)
        return x1 - x0, y1 - y0

    def _fit_for(self, sheet: model.Sheet, v: model.ViewSpec):
        """The suggested scale of *v* on *sheet*'s paper, or None when there is nothing to measure: what the view's
        kind says it covers (its extent hook; a site plan: the design, the ground and its contributors), else the
        gathered design's size."""
        from ..sheets import kinds, scene

        size = kinds.view_extent(self.prj, v)
        if size is not None:
            w, h = size
        else:
            try:
                b = scene.gather(self.prj, v.items).bounds()
            except Exception:
                return None
            if b is None:
                return None
            lo, hi = b
            dx, dy, dz = (float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2]))
            w, h = (dx, dy) if v.kind in ("plan", "site") else (max(dx, dy), dz)
        try:
            aw, ah = self._view_area(sheet)
        except Exception:
            pw, ph = model.paper_size(sheet.paper, sheet.landscape)
            aw, ah = pw - 40.0, ph - 82.0
        margin = 50.0 if v.kind in ("plan", "site") else 45.0  # room for dimension chains / level marks
        return model.suggest_scale(w, h, aw, ah, margin)

    def fit_scale(self):
        sh, v = self._cur_sheet(), self._cur_view()
        if sh is None or v is None:
            return
        s = self._fit_for(sh, v)
        if s is None:
            return
        self._set_view("scale", s)
        self._show_view()

    # ---- preview ---------------------------------------------------------------------------------------------
    def _spin_changed(self, key: str):
        """A spin box changed (typing, arrows, wheel): saved when editing finishes or 600 ms after the last change."""
        if self._busy:
            return
        self._spin_pending = (key, self._cur_view(), self.cut_height.value(), self.offset.value())
        self._spin_timer.start()

    def flush_spin(self):
        """Save a pending spin-box change now, into the view it was made on."""
        pend, self._spin_pending = self._spin_pending, None
        self._spin_timer.stop()
        if pend is None:
            return
        key, v, cut, off = pend
        if v is None or self._busy:
            return
        if key == "cut_above":
            if v.options.get("cut_above") != round(cut, 3):
                v.options["cut_above"] = round(cut, 3)
                self._commit()
        elif key == "offset":
            before = dict(v.options)
            v.options.pop("origin", None)
            v.options.pop("normal", None)
            v.options["offset"] = round(off, 3)
            if v.options != before:
                self._commit()
                self._show_view()

    def hideEvent(self, e):
        self.flush_spin()
        super().hideEvent(e)

    def showEvent(self, e):
        super().showEvent(e)
        try:
            self.reload_if_changed()
        except Exception as ex:
            self._warn([f"Could not reload the sheets: {ex}"])
        self.refresh_preview()

    def schedule_preview(self):
        self._timer.start()

    def _warn(self, lines):
        self.warnings.setText("\n".join(str(x) for x in lines))

    def refresh_preview(self):
        self._timer.stop()
        if not self.isVisible():
            return  # drawn when the window is shown
        sh = self._cur_sheet()
        if sh is None:
            self._preview_img = None
            self.preview.clear()
            self._warn([])
            return
        try:
            from ..sheets import layout, paint

            with _waiting():
                sd = layout.compose(self.prj, sh, self._project_name(), datetime.date.today(),
                                    first_section=layout.sections_before(self._sheets, self.sheet_list.currentRow()))
                img = paint.render_drawing(sd, PREVIEW_DPI)
            self._preview_img = img
            self._warn(getattr(sd, "warnings", []) or [])
            self._show_image()
        except Exception as ex:
            self._preview_img = None
            self.preview.clear()
            self._warn([f"This sheet could not be drawn: {type(ex).__name__}: {ex}"])

    def _show_image(self):
        if self._preview_img is None or self._preview_img.isNull():
            return
        pm = QtGui.QPixmap.fromImage(self._preview_img)
        self.preview.setPixmap(pm.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._show_image()

    # ---- export ----------------------------------------------------------------------------------------------
    def _folder(self) -> str:
        from . import store as ui_store

        v = ui_store.settings().value(FOLDER_KEY, "")
        return v if isinstance(v, str) else ""

    def _ask_path(self, title: str, suffix: str, filter: str) -> str:
        sh = self._cur_sheet()
        base = (self._project_name() or "drawing") + ("" if suffix != ".png" or sh is None else f" {sh.name}")
        start = str(Path(self._folder() or str(Path.home())) / (base + suffix))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, start, filter)
        return path or ""

    def _remember_folder(self, path: str):
        from . import store as ui_store

        s = ui_store.settings()
        s.setValue(FOLDER_KEY, str(Path(path).parent))
        s.sync()

    def _export(self, title: str, suffix: str, filter: str, what: str, run, sheets_needed=True):
        self.flush_spin()
        if sheets_needed and not self._sheets:
            self._warn(["There is no sheet to export."])
            return None
        path = self._ask_path(title, suffix, filter)
        if not path:
            return None
        if not path.lower().endswith(suffix):
            path += suffix
        warnings: list = []
        try:
            with _waiting():
                run(path, warnings)
        except Exception as ex:
            self._warn([f"Could not write the {what}: {type(ex).__name__}: {ex}"])
            return None
        self._remember_folder(path)
        self._warn([f"Wrote {path}"] + warnings)  # every sheet's warnings, each after its sheet's name
        return path

    def export_pdf(self):
        def run(path, warnings):
            from ..sheets import paint

            paint.export_pdf(self.prj, self._sheets, path, self._project_name(), warnings=warnings)

        return self._export("Export PDF", ".pdf", "PDF (*.pdf)", "PDF", run)

    def export_dxf(self):
        def run(path, warnings):
            from ..sheets import dxfout

            dxfout.export_dxf(self.prj, self._sheets, path, self._project_name(), warnings=warnings)

        return self._export("Export DXF", ".dxf", "DXF (*.dxf)", "DXF", run)

    def export_dwg(self):
        self.flush_spin()
        if not self._sheets:
            self._warn(["There is no sheet to export."])
            return None

        from .dwg_dialog import configured_converter, ensure_dwg_converter

        choice = ensure_dwg_converter(self, offer_dxf_fallback=True, mode="write")
        if choice == "dxf":
            return self.export_dxf()
        if choice != "ready":
            return None

        conv = configured_converter()

        def run(path, warnings):
            from ..sheets import dxfout

            dxfout.export_dwg(
                self.prj,
                self._sheets,
                path,
                self._project_name(),
                warnings=warnings,
                converter=conv,
            )

        return self._export("Export DWG", ".dwg", "AutoCAD DWG (*.dwg)", "DWG", run)

    def save_png(self):
        sh = self._cur_sheet()

        def run(path, warnings):
            from ..sheets import layout, paint

            first = layout.sections_before(self._sheets, self.sheet_list.currentRow())
            paint.render_png(self.prj, sh, path, 150, self._project_name(), warnings=warnings, first_section=first)

        if sh is None:
            self._warn(["There is no sheet to save."])
            return None
        return self._export("Save picture", ".png", "PNG (*.png)", "picture", run)


def _isnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
