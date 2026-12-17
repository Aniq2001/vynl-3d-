"""The small windows of the Drawing sheets window: options of a view, title block, units, paper, ready-made set,
saved set-ups, DXF options. Each shows what is set now and gives back plain values; sheets_window puts them in."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..sheets import block, details, hatches, model, notes, pictures, sets, settings, store, tables, view3d

PICTURE_FILTER = "Pictures (" + " ".join(f"*{e}" for e in pictures.EXTS) + ")"


def _buttons(dlg, ok="OK"):
    b = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    b.button(QtWidgets.QDialogButtonBox.Ok).setText(ok)
    b.accepted.connect(dlg.accept)
    b.rejected.connect(dlg.reject)
    return b


def _number(value, low, high, places=1, suffix=" mm", step=1.0):
    s = QtWidgets.QDoubleSpinBox()
    s.setDecimals(places)
    s.setRange(low, high)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(float(value))
    return s


def _combo(pairs, now):
    c = QtWidgets.QComboBox()
    for key, label in pairs:
        c.addItem(label, key)
    c.setCurrentIndex(max(0, c.findData(now)))
    return c


def _muted(text):
    lb = QtWidgets.QLabel(text)
    lb.setWordWrap(True)
    lb.setProperty("muted", True)
    return lb


def ask_picture(parent, title="Choose a picture", max_px=pictures.MAX_PHOTO):
    """(text to keep, file name) of a picture the user chooses; None when cancelled. ValueError for a bad file."""
    path, _ = QtWidgets.QFileDialog.getOpenFileName(parent, title, "", PICTURE_FILTER)
    return (pictures.encode(path, max_px), Path(path).name) if path else None


class ViewOptions(QtWidgets.QDialog):
    """What one view on a sheet can have besides its scale and title; its place on the paper."""

    def __init__(self, win, spec: model.ViewSpec, parent=None):
        super().__init__(parent)
        self.win, self.spec = win, spec
        self.setWindowTitle("Options of the view")
        self.setMinimumWidth(400)
        self._gets: list = []  # (option, widget's value, the value that needs no entry)
        self._data = None
        self.form = QtWidgets.QFormLayout()
        getattr(self, f"_{spec.kind}", self._plain)()
        placed = spec.x is not None and spec.y is not None
        self.placed = QtWidgets.QCheckBox("Put it at this place on the paper")
        self.placed.setChecked(placed)
        self.x_box = _number(spec.x if placed else 60.0, -5000, 5000)
        self.y_box = _number(spec.y if placed else 200.0, -5000, 5000)
        row = QtWidgets.QHBoxLayout()
        for text, w in (("from the left", self.x_box), ("from the bottom", self.y_box)):
            row.addWidget(QtWidgets.QLabel(text))
            row.addWidget(w, 1)
        self.form.addRow(self.placed)
        self.form.addRow("", self._box(row))
        for w in (self.x_box, self.y_box):
            w.setEnabled(placed)
            self.placed.toggled.connect(w.setEnabled)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(self.form)
        lay.addWidget(_buttons(self))

    @staticmethod
    def _box(layout):
        w = QtWidgets.QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)
        return w

    # ---- rows
    def _keep(self, key, value, default=None):
        self._gets.append((key, value, default))

    def _check(self, key, text, tip="", default=False):
        c = QtWidgets.QCheckBox(text)
        c.setChecked(bool(self.spec.options.get(key, default)))
        c.setToolTip(tip)
        self.form.addRow("", c)
        self._keep(key, c.isChecked, default)
        return c

    def _choice(self, key, label, pairs, default):
        c = _combo(pairs, self.spec.options.get(key, default))
        self.form.addRow(label, c)
        self._keep(key, c.currentData, default)
        return c

    def _size(self, key, label, default, low, high, places=1, suffix=" mm"):
        v = self.spec.options.get(key)
        s = _number(v if settings.finite(v) else default, low, high, places, suffix)
        self.form.addRow(label, s)
        self._keep(key, lambda: round(s.value(), 3), None)
        return s

    def _labels(self):
        self._check("labels", "Show the text labels of the 3D model")

    # ---- kinds
    def _plain(self):
        pass

    def _site(self):
        self._labels()

    def _elevation(self):
        self._check("earth", "Draw the earth under the ground line")
        self._labels()

    def _cut(self):
        from . import sheet_more_dialogs

        c = self._choice("hatch", "What is cut looks like", hatches.NAMES.items(), "lines")
        sheet_more_dialogs.hatch_row(self, c, store.sheets_of(self.win.project))
        self._check("hatch_walls", "Thin walls too (they are solid grey otherwise)")

    def _plan(self):
        self._cut()
        self._labels()

    def _section(self):
        self._cut()
        self._elevation()

    def _detail(self):
        if self.spec.options.get("shape") == "circle":
            self._size("r", "Shows this far round its middle", 1.0, details.MIN_M, details.MAX_M, 2, " m")
        else:
            self._size("w", "Shows this much across", 2.0, details.MIN_M, details.MAX_M, 2, " m")
            self._size("h", "Shows this much up", 2.0, details.MIN_M, details.MAX_M, 2, " m")
        self._check("mark", "Mark it on the view it comes from", default=True)

    def _view3d(self):
        o = self.spec.options
        scenes = [(str(s.get("id")), str(s.get("name") or "Saved view")) for s in
                  getattr(self.win.project, "scenes", None) or [] if isinstance(s, dict) and s.get("id")]
        rows = [("keep", "As it is on the sheet")] if o.get("camera") or o.get("scene") is None else []
        rows += [("now", "As the 3D window looks now")] + [(f"s:{i}", f"Saved view: {n}") for i, n in scenes]
        self.camera = _combo(rows, f"s:{o['scene']}" if o.get("scene") is not None else "keep")
        self.form.addRow("Seen from", self.camera)
        cam = (view3d.saved_view(self.win.project, self.spec) or {}).get("camera") or o.get("camera") or {"parallel": True}
        self._choice("projection", "Kind", (("parallel", "Parallel, to scale"), ("perspective", "Perspective, as the eye "
                                                                                 "sees it (not to scale)")),
                     "perspective" if view3d.is_perspective(self.spec, cam) else "parallel")
        self._choice("draw", "Drawn with", (("lines", "Lines"), ("picture", "Colours (a picture)"),
                                            ("both", "Colours and lines")), "lines")
        self._size("width_mm", "Width of a perspective", view3d.WIDTH_MM, 10, 2000)
        self._check("map", "With the map photo on the ground (in colours only)")
        self._labels()

    def _picture(self):
        btn = QtWidgets.QPushButton("Choose another picture…")
        btn.clicked.connect(lambda *_: self._another())
        self.form.addRow("Picture", btn)
        self._size("width_mm", "Width on the paper", pictures.WIDTH_MM, pictures.MIN_MM, pictures.MAX_MM)
        self._check("border", "A thin line round it")

    def _another(self):
        try:
            got = ask_picture(self)
        except ValueError as e:
            QtWidgets.QMessageBox.information(self, "Picture", str(e))
            return
        if got:
            self._data = got

    def _note(self):
        o = self.spec.options
        self.text = QtWidgets.QPlainTextEdit(str(o.get("text") or ""))
        self.text.setFixedHeight(90)
        self.form.addRow("Text", self.text)
        self._keep("text", self.text.toPlainText, None)
        self._size("size", "Height of the letters", notes.SIZE, notes.MIN_SIZE, notes.MAX_SIZE)
        self._check("box", "A box round it")
        to = notes.point_of(o.get("to"))
        self.arrow = QtWidgets.QCheckBox("An arrow to this point")
        self.arrow.setChecked(to is not None)
        self.to_x = _number(100.0 if to is None else to[0], -5000, 5000)
        self.to_y = _number(150.0 if to is None else to[1], -5000, 5000)
        row = QtWidgets.QHBoxLayout()
        for text, w in (("from the left", self.to_x), ("from the bottom", self.to_y)):
            row.addWidget(QtWidgets.QLabel(text))
            row.addWidget(w, 1)
            w.setEnabled(to is not None)
            self.arrow.toggled.connect(w.setEnabled)
        self.form.addRow(self.arrow)
        self.form.addRow("", self._box(row))
        self._keep("to", lambda: [self.to_x.value(), self.to_y.value()] if self.arrow.isChecked() else None, None)

    def _table(self):
        o = self.spec.options
        what = self._choice("what", "List", tables.WHAT.items(), "areas")
        by = self._choice("by", "Areas of", tables.BY.items(), "building")
        what.currentIndexChanged.connect(lambda *_: by.setEnabled(what.currentData() == "areas"))
        by.setEnabled(what.currentData() == "areas")
        self._size("size", "Height of the letters", tables.SIZE, tables.MIN_SIZE, tables.MAX_SIZE)
        for key, label, default, low in (("rows", "Rows before it goes on beside", tables.ROWS, 1),
                                         ("first", "First row", 1, 1), ("count", "At most this many rows", 0, 0)):
            s = QtWidgets.QSpinBox()
            s.setRange(low, 1_000_000)
            if key == "count":
                s.setSpecialValueText("All")
            v = o.get(key)
            s.setValue(int(v) if settings.finite(v) else default)
            self.form.addRow(label, s)
            self._keep(key, s.value, default)

    # ---- what was chosen
    def apply(self, spec: model.ViewSpec) -> None:
        """Put it into *spec* (the view itself)."""
        o = spec.options
        for key, get, default in self._gets:
            v = get()
            if v == default and key not in o or v is None:
                o.pop(key, None)
            else:
                o[key] = v
        if spec.kind == "view3d":
            cam = self.camera.currentData()
            if cam == "now":
                o.pop("scene", None)
                o["camera"] = self.win._camera_state()
            elif cam and cam.startswith("s:"):
                o.pop("camera", None)
                o["scene"] = next((s.get("id") for s in self.win.project.scenes if str(s.get("id")) == cam[2:]), None)
        if self._data:
            o["data"], o["name"] = self._data
        spec.x, spec.y = (round(self.x_box.value(), 2), round(self.y_box.value(), 2)) if self.placed.isChecked() else (None, None)


class TitleBlockDialog(QtWidgets.QDialog):
    """The company's own words and logo in the title block of every sheet of the project."""

    def __init__(self, values: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Title block")
        self.setMinimumWidth(460)
        self._logo = values.get("logo")
        form = QtWidgets.QFormLayout()
        self.company = QtWidgets.QLineEdit(values.get("company", ""))
        self.address = QtWidgets.QPlainTextEdit(values.get("address", ""))
        self.address.setFixedHeight(64)
        self.client = QtWidgets.QLineEdit(values.get("client", ""))
        self.checked_by = QtWidgets.QLineEdit(values.get("checked_by", ""))
        self.logo_label = QtWidgets.QLabel()
        self.logo_label.setFixedSize(120, 60)
        self.logo_label.setAlignment(QtCore.Qt.AlignCenter)
        self.logo_label.setFrameShape(QtWidgets.QFrame.StyledPanel)
        choose, none = QtWidgets.QPushButton("Choose…"), QtWidgets.QPushButton("No logo")
        choose.clicked.connect(lambda *_: self._choose())
        none.clicked.connect(lambda *_: self.set_logo(None))
        row = QtWidgets.QHBoxLayout()
        for w in (self.logo_label, choose, none):
            row.addWidget(w)
        row.addStretch(1)
        for label, w in (("Company", self.company), ("Address", self.address), ("Client", self.client),
                         ("Checked by", self.checked_by)):
            form.addRow(label, w)
        form.addRow("Logo", row)
        self.product = QtWidgets.QCheckBox("Write “PostTerra” under it")
        self.product.setChecked(values.get("product", True))
        self.keep = QtWidgets.QCheckBox("Use this in new projects too (without the client)")
        self.keep.setChecked(True)
        form.addRow("", self.product)
        form.addRow("", self.keep)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(_muted("It is used on all sheets of this project. Leave everything empty for the plain title "
                             "block."))
        lay.addWidget(_buttons(self))
        self.set_logo(self._logo)

    def _choose(self):
        try:
            got = ask_picture(self, "Choose the logo", pictures.MAX_LOGO)
        except ValueError as e:
            QtWidgets.QMessageBox.information(self, "Logo", str(e))
            return
        if got:
            self.set_logo(got[0])

    def set_logo(self, data):
        from ..sheets.paint import _qimage

        self._logo = data
        a = pictures.decode(data)
        if a is None:
            self.logo_label.setPixmap(QtGui.QPixmap())
            self.logo_label.setText("No logo")
            return
        self.logo_label.setPixmap(QtGui.QPixmap.fromImage(_qimage(a)).scaled(
            112, 52, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def values(self) -> dict:
        got = block.clean({"company": self.company.text(), "address": self.address.toPlainText(),
                           "client": self.client.text(), "checked_by": self.checked_by.text(), "logo": self._logo})
        if got and not self.product.isChecked():
            got["product"] = False
        return got


class UnitsDialog(QtWidgets.QDialog):
    def __init__(self, style: settings.DimStyle, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dimensions and units")
        self.unit = _combo(settings.UNITS.items(), style.unit)
        self.decimals = QtWidgets.QComboBox()
        self.suffix = QtWidgets.QCheckBox("Write the unit behind each size")
        self.suffix.setChecked(style.suffix)
        self.example = QtWidgets.QLabel()
        self._fill(style.decimals)
        self.unit.currentIndexChanged.connect(lambda *_: self._fill(settings.DECIMALS[self.unit.currentData()]))
        self.decimals.currentIndexChanged.connect(lambda *_: self._show())
        self.suffix.toggled.connect(lambda *_: self._show())
        form = QtWidgets.QFormLayout()
        for label, w in (("Sizes in", self.unit), ("Exactness", self.decimals), ("", self.suffix),
                         ("Looks like", self.example)):
            form.addRow(label, w)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(_muted("It is used on all sheets of this project."))
        lay.addWidget(_buttons(self))
        self._show()

    def _fill(self, now):
        unit = self.unit.currentData()
        self.decimals.blockSignals(True)
        self.decimals.clear()
        for n in range(settings.MAX_DECIMALS[unit] + 1):
            text = (f"1/{2 ** n} inch" if n else "Whole inches") if unit == "ft_in" else \
                f"{n} decimal{'' if n == 1 else 's'}" if n else "Whole numbers"
            self.decimals.addItem(text, n)
        self.decimals.setCurrentIndex(max(0, self.decimals.findData(now)))
        self.decimals.blockSignals(False)
        self.suffix.setEnabled(unit != "ft_in")
        self._show()

    def _show(self):
        self.example.setText(self.style_chosen().text(3.2512))

    def style_chosen(self) -> settings.DimStyle:
        unit = self.unit.currentData()
        return settings.DimStyle(unit, int(self.decimals.currentData() or 0), self.suffix.isChecked() and unit != "ft_in")


class PaperDialog(QtWidgets.QDialog):
    def __init__(self, size, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Paper size")
        low = min(model.MIN_PAPER)
        self.w = _number(size[0], low, model.MAX_PAPER)
        self.h = _number(size[1], low, model.MAX_PAPER)
        form = QtWidgets.QFormLayout()
        form.addRow("Width", self.w)
        form.addRow("Height", self.h)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(_muted(f"One side must be at least {model.MIN_PAPER[0]:g} mm, so the title block fits."))
        lay.addWidget(_buttons(self))

    def size_mm(self):
        return self.w.value(), self.h.value()


class ReadySetDialog(QtWidgets.QDialog):
    """Which sheets to make in one go."""

    def __init__(self, prj, have_sheets: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Make a set of sheets")
        self.setMinimumWidth(380)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Make these sheets, numbered, each at a scale that fits:"))
        self.boxes = {}
        for key, label in sets.PARTS.items():
            c = self.boxes[key] = QtWidgets.QCheckBox(label)
            c.setChecked(key in sets.USUAL)
            if key == "points" and not getattr(prj, "survey_points", None):
                c.setVisible(False)
            lay.addWidget(c)
        self.together = QtWidgets.QCheckBox("The elevations on one sheet, and the sections on one")
        self.replace = QtWidgets.QCheckBox("Instead of the sheets there are now")
        self.replace.setVisible(have_sheets)
        lay.addSpacing(8)
        lay.addWidget(self.together)
        lay.addWidget(self.replace)
        self.paper = _combo([(p, p) for p in model.PAPERS], "A3")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Paper"))
        row.addWidget(self.paper)
        row.addStretch(1)
        lay.addLayout(row)
        btns = _buttons(self, "Make the sheets")
        lay.addWidget(btns)
        ok = btns.button(QtWidgets.QDialogButtonBox.Ok)
        for c in self.boxes.values():
            c.toggled.connect(lambda *_: ok.setEnabled(bool(self.parts())))

    def parts(self) -> tuple:
        return tuple(k for k, c in self.boxes.items() if c.isChecked() and not c.isHidden())


class UseSetupDialog(QtWidgets.QDialog):
    """The saved set-ups: use one, or delete it."""

    def __init__(self, have_sheets: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Use a saved set-up")
        self.setMinimumWidth(360)
        self.list = QtWidgets.QListWidget()
        self.list.addItems(sets.setup_names())
        self.list.setCurrentRow(0)
        self.fit = QtWidgets.QCheckBox("Choose the scales that fit this design")
        self.fit.setChecked(True)
        self.replace = QtWidgets.QCheckBox("Instead of the sheets there are now")
        self.replace.setVisible(have_sheets)
        delete = QtWidgets.QPushButton("Delete this set-up")
        delete.clicked.connect(lambda *_: self._delete())
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())
        lay = QtWidgets.QVBoxLayout(self)
        for w in (self.list, delete, self.fit, self.replace, _buttons(self, "Use it")):
            lay.addWidget(w)

    def name(self) -> str:
        it = self.list.currentItem()
        return it.text() if it is not None else ""

    def _delete(self):
        name = self.name()
        if name and QtWidgets.QMessageBox.question(
                self, "Delete the set-up", f"Delete “{name}”? The sheets in your projects stay.") \
                == QtWidgets.QMessageBox.Yes:
            sets.delete_setup(name)
            self.list.takeItem(self.list.currentRow())


class DxfDialog(QtWidgets.QDialog):
    """How DXF and DWG files are written."""

    def __init__(self, real_dims: bool, unit, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DXF and DWG options")
        self.dims = QtWidgets.QCheckBox("Dimensions you can change in CAD (not loose lines)")
        self.dims.setChecked(real_dims)
        self.model = _combo(((None, "Only the sheets"), ("m", "The sheets, and the model space at true size in metres"),
                             ("mm", "The sheets, and the model space at true size in millimetres")), unit)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.dims)
        lay.addWidget(self.model)
        lay.addWidget(_muted("At true size the plans, sections and elevations lie beside each other, each thing on the "
                             "layer of its tag. Pictures and logos are only in a PDF."))
        lay.addWidget(_buttons(self))
