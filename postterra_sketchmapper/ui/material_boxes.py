"""The windows of the material tools (ui/material_tools.py opens them): the design's materials, changing one, and
picking a colour by RAL number or by typing it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import materials as mats
from .. import ral_colours as ral

Qt = QtCore.Qt
PICTURES = "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*)"
MAX_SIDE = 4096  # a picked picture is made this small at most (the graphics card has to hold it)


def swatch(image, side: int = 36) -> QtGui.QIcon:
    """A square icon of *image* (H, W, 3|4)."""
    a = np.asarray(image)
    step = max(1, min(a.shape[:2]) // (side * 2))
    a = np.ascontiguousarray(a[::step, ::step, :4])
    h, w, c = a.shape
    fmt = QtGui.QImage.Format_RGBA8888 if c == 4 else QtGui.QImage.Format_RGB888
    pix = QtGui.QPixmap.fromImage(QtGui.QImage(a.data, w, h, w * c, fmt).copy())
    pix = pix.scaled(side, side, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    return QtGui.QIcon(pix.copy((pix.width() - side) // 2, (pix.height() - side) // 2, side, side))


def load_picture(path) -> np.ndarray:
    """A picture file as RGB (RGBA when it has see-through parts), at most MAX_SIDE across. ValueError in plain words."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            if im.width * im.height > mats.MAX_PIXELS:
                raise ValueError(f"{Path(path).name} is too big: make it {MAX_SIDE:,} pixels wide or less.")
            im = im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB")
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            a = np.asarray(im).copy()
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError(f"{Path(path).name} could not be read as a picture.") from e
    return a[..., :3].copy() if a.shape[2] == 4 and np.all(a[..., 3] == 255) else a


def size_text(tile) -> str:
    return "" if tile is None else f"{tile[0]:g} × {tile[1]:g} m"


class ColourBox(QtWidgets.QDialog):
    """Pick a RAL Classic colour by number or name, or type one as hex or red, green, blue."""

    def __init__(self, parent=None, title: str = "RAL and typed colours"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(400, 460)
        self.find = QtWidgets.QLineEdit(placeholderText="RAL number, name, #A1B2C3 or 161, 178, 195")
        self.find.setClearButtonEnabled(True)
        self.list = QtWidgets.QListWidget()
        self.list.setUniformItemSizes(True)
        for n, (_name, rgb) in ral.COLOURS.items():
            it = QtWidgets.QListWidgetItem(swatch(mats.colour_picture(rgb), 22), ral.label(n))
            it.setData(Qt.UserRole, n)
            it.setToolTip(f"{mats.hex_of(rgb).upper()} · {rgb[0]}, {rgb[1]}, {rgb[2]}")
            self.list.addItem(it)
        self.shown = QtWidgets.QLabel()
        self.shown.setMinimumHeight(34)
        self.shown.setAlignment(Qt.AlignCenter)
        note = QtWidgets.QLabel(ral.NOTE)
        note.setWordWrap(True)
        note.setProperty("muted", True)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok = btns.button(QtWidgets.QDialogButtonBox.Ok)
        self.ok.setText("Use this colour")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        for w in (self.find, self.list, self.shown, note, btns):
            lay.addWidget(w)
        self.find.textChanged.connect(self._typed)
        self.list.currentItemChanged.connect(lambda *_: self._show())
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())
        self._show()

    def _typed(self, text):
        show = set(ral.search(text))
        typed = mats.rgb_of(text)
        first = None
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(typed is not None or it.data(Qt.UserRole) not in show)
            first = it if first is None and not it.isHidden() else first
        self.list.setCurrentItem(first if text.strip() else None)
        self._show()

    def choice(self) -> tuple | None:
        """(name, (r, g, b)) of what is picked or typed."""
        rgb = mats.rgb_of(self.find.text())
        if rgb is not None:
            return mats.default_name(mats.hex_of(rgb)), rgb
        it = self.list.currentItem()
        if it is None or it.isHidden():
            return None
        n = it.data(Qt.UserRole)
        return ral.label(n), ral.COLOURS[n][1]

    def _show(self):
        c = self.choice()
        self.ok.setEnabled(c is not None)
        if c is None:
            self.shown.setText("Pick a colour from the list, or type one above" if not self.find.text().strip()
                               else "No RAL Classic colour like that")
            self.shown.setStyleSheet("")
            return
        name, rgb = c
        ink = "#000000" if 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2] > 140 else "#ffffff"
        self.shown.setText(name)
        self.shown.setStyleSheet(f"background: {mats.hex_of(rgb)}; color: {ink}; border-radius: 6px;")


class EditMaterialBox(QtWidgets.QDialog):
    """Name, colour or picture, and size of one material."""

    def __init__(self, parent, mat=None, title: str = "Edit material"):
        super().__init__(parent)
        self.mat = mat
        self.image = mat.image if mat is not None else mats.colour_picture((200, 200, 200))
        self.changed = mat is None
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.name = QtWidgets.QLineEdit(mat.name if mat is not None else "")
        self.name.setPlaceholderText("Name")
        self.picture = QtWidgets.QLabel()
        self.typed = QtWidgets.QLineEdit(placeholderText="#A1B2C3 or 161, 178, 195")
        colour = QtWidgets.QPushButton("Colour…", clicked=self._pick_colour)
        ral_btn = QtWidgets.QPushButton("RAL…", clicked=self._pick_ral)
        image = QtWidgets.QPushButton("Picture…", clicked=lambda: self.pick_picture())
        row = QtWidgets.QHBoxLayout()
        for b in (colour, ral_btn, image):
            b.setAutoDefault(False)
            row.addWidget(b)
        has_size = mat is None or mat.tile is not None
        w, h = mat.tile if mat is not None and mat.tile else (1.0, 1.0)
        self.w = QtWidgets.QDoubleSpinBox(suffix=" m", decimals=3, minimum=0.001, maximum=10_000, value=w, singleStep=0.1)
        self.h = QtWidgets.QDoubleSpinBox(suffix=" m", decimals=3, minimum=0.001, maximum=10_000, value=h, singleStep=0.1)
        size = QtWidgets.QHBoxLayout()
        for x in (self.w, QtWidgets.QLabel("×"), self.h):
            size.addWidget(x)
        self.size_note = QtWidgets.QLabel("The size of this picture is in the model it came with.")
        self.size_note.setProperty("muted", True)
        self.size_note.setVisible(not has_size)
        self._has_size = has_size
        self.note = QtWidgets.QLabel("" if mat is None or not mat.from_map else mats.MAP_NOTE)
        self.note.setWordWrap(True)
        form = QtWidgets.QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Look", self.picture)
        form.addRow("", row)
        form.addRow("Typed colour", self.typed)
        form.addRow("Width × height", size)
        form.addRow("", self.size_note)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(btns)
        self.typed.textEdited.connect(self._colour_typed)
        if mat is not None and mat.from_map:
            for x in (self.name, self.typed, colour, ral_btn, image):
                x.setEnabled(False)
        self._show()

    def _show(self):
        self.picture.setPixmap(swatch(self.image, 72).pixmap(72, 72))
        plain = mats.look_of(self.image)[0] == "#"
        for x in (self.w, self.h):
            x.setEnabled(self._has_size and not plain)

    def set_image(self, image, name: str = ""):
        old = mats.look_of(self.image)
        self.image, self.changed = image, True
        if name and (not self.name.text().strip() or self.name.text().strip() == mats.default_name(old)):
            self.name.setText(name)
        self._show()

    def set_colour(self, rgb, name: str = ""):
        self.set_image(mats.colour_picture(rgb), name or mats.default_name(mats.hex_of(rgb)))

    def _colour_typed(self, text):
        rgb = mats.rgb_of(text)
        hit = ral.colour(text) if rgb is None else None
        if rgb is not None:
            self.set_colour(rgb)
        elif hit is not None:
            self.set_colour(hit[1], ral.label(hit[0]))

    def _pick_colour(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*(int(v) for v in self.image[0, 0, :3])), self, "Colour")
        if c.isValid():
            self.set_colour((c.red(), c.green(), c.blue()))

    def _pick_ral(self):
        dlg = ColourBox(self)
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.choice() is not None:
            self.set_colour(dlg.choice()[1], dlg.choice()[0])

    def pick_picture(self, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Picture for the material", "", PICTURES)
        if not path:
            return
        try:
            self.set_image(load_picture(path), Path(path).stem)
        except ValueError as e:
            self.note.setText(str(e))

    def values(self) -> dict:
        """What to give materials.edit or materials.add."""
        out = {"name": self.name.text().strip() or mats.default_name(mats.look_of(self.image))}
        if self.changed:
            out["image"] = self.image
        if self._has_size and mats.look_of(self.image)[0] != "#":
            out["tile"] = (self.w.value(), self.h.value())
        return out


class MaterialsWindow(QtWidgets.QDialog):
    """The list of the design's materials, and what can be done with them. *tools*: the main window (its mt_* part)."""

    def __init__(self, tools):
        super().__init__(tools)
        self.tools = tools
        self.setWindowTitle("Materials in the model")
        self.resize(640, 460)
        self.find = QtWidgets.QLineEdit(placeholderText="Find a material")
        self.find.setClearButtonEnabled(True)
        self.tree = QtWidgets.QTreeWidget(rootIsDecorated=False, uniformRowHeights=True, sortingEnabled=True)
        self.tree.setHeaderLabels(["Material", "Size", "Faces", "Area"])
        self.tree.setIconSize(QtCore.QSize(36, 36))
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.tree.sortByColumn(0, Qt.AscendingOrder)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        col = QtWidgets.QVBoxLayout()
        self.buttons = {}

        def button(key, text, fn, tip):
            b = QtWidgets.QPushButton(text, toolTip=tip)
            b.setAutoDefault(False)
            b.clicked.connect(lambda *_: fn())
            self.buttons[key] = b
            col.addWidget(b)

        button("edit", "Edit…", tools.mt_edit, "Change its name, colour, picture or size everywhere it is used")
        button("paint", "Paint with it", tools.mt_paint_with, "Take it in the Paint tool (B)")
        button("select", "Select", tools.mt_select, "Select everything that has it and show its faces")
        button("replace", "Replace with…", tools.mt_replace, "Put another material everywhere this one is")
        col.addSpacing(10)
        button("new", "New…", tools.mt_new, "Add a colour or a picture to the list")
        button("ral", "RAL colour…", tools.mt_new_ral, "Add a RAL Classic or a typed colour to the list")
        button("unused", "Delete unused", tools.mt_delete_unused, "Take out the materials nothing uses")
        col.addSpacing(10)
        button("load", "Load collection…", tools.mt_load, "Add the materials of a collection file")
        button("save", "Save collection…", tools.mt_save, "Save the picked materials (or all) as a file")
        col.addStretch(1)
        left = QtWidgets.QVBoxLayout()
        for w in (self.find, self.tree, self.note):
            left.addWidget(w)
        lay = QtWidgets.QHBoxLayout(self)
        lay.addLayout(left, 1)
        lay.addLayout(col)
        self.find.textChanged.connect(lambda *_: self._filter())
        self.tree.itemSelectionChanged.connect(self._sync)
        self.tree.itemDoubleClicked.connect(lambda *_: tools.mt_edit())
        self.refresh()

    def refresh(self, select=None):
        prj = self.tools.project
        keep = set(select if select is not None else self.picked())
        unit = getattr(prj, "display_unit", "m")
        from .. import units

        rows = mats.materials_in(prj, areas=True)
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        for m in rows:
            it = _Row([m.name, size_text(m.tile) if m.rgb is None else "", f"{m.faces:,}" if m.used else "not used",
                       units.format_area(m.area, unit) if m.area else ""])
            it.numbers = (None, (m.tile or (0, 0))[0], m.faces, m.area or 0.0)
            it.setData(0, Qt.UserRole, m.key)
            it.setIcon(0, swatch(m.image))
            for c in (1, 2, 3):
                it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
            self.tree.addTopLevelItem(it)
            it.setSelected(m.key in keep)
        self.tree.setSortingEnabled(True)
        for c in (1, 2, 3):
            self.tree.resizeColumnToContents(c)
        self.note.setText("Faces in the plain wall and roof colours have no material and are not in the list." if rows
                          else "Nothing is painted yet. Use the Paint tool (B), or add a colour or a picture here.")
        self._filter()
        self._sync()

    def _filter(self):
        words = self.find.text().lower().split()
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            it.setHidden(not all(w in it.text(0).lower() for w in words))

    def picked(self) -> list:
        return [it.data(0, Qt.UserRole) for it in self.tree.selectedItems() if not it.isHidden()]

    def _sync(self):
        n = len(self.picked())
        for key in ("edit", "paint", "replace"):
            self.buttons[key].setEnabled(n == 1)
        self.buttons["select"].setEnabled(n > 0)
        self.buttons["unused"].setEnabled(any(self.tree.topLevelItem(i).text(2) == "not used"
                                              for i in range(self.tree.topLevelItemCount())))
        self.buttons["save"].setEnabled(self.tree.topLevelItemCount() > 0)


class _Row(QtWidgets.QTreeWidgetItem):
    numbers = (None, 0, 0, 0)

    def __lt__(self, other):
        c = self.treeWidget().sortColumn() if self.treeWidget() is not None else 0
        if c == 0:
            return self.text(0).lower() < other.text(0).lower()
        return self.numbers[c] < other.numbers[c]


class PickMaterialBox(QtWidgets.QDialog):
    """Choose one of *rows* (Material)."""

    def __init__(self, parent, title, text, rows):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(340, 380)
        self.list = QtWidgets.QListWidget()
        self.list.setIconSize(QtCore.QSize(30, 30))
        for m in rows:
            it = QtWidgets.QListWidgetItem(swatch(m.image, 30), m.name)
            it.setData(Qt.UserRole, m.key)
            self.list.addItem(it)
        self.list.setCurrentRow(0)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        lay = QtWidgets.QVBoxLayout(self)
        for w in (label, self.list, btns):
            lay.addWidget(w)

    def choice(self) -> str | None:
        it = self.list.currentItem()
        return None if it is None else it.data(Qt.UserRole)
