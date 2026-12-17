"""The boxes of View > Looks: the watermark's settings and the list of saved looks (see ui/looks_part.py)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import saved_looks, view_mark


class ColourButton(QtWidgets.QPushButton):
    """A button that shows a colour and lets you pick another (None: the theme's)."""

    changed = QtCore.Signal()

    def __init__(self, title, colour=None, parent=None):
        super().__init__(parent)
        self._title, self.colour = title, None
        self.setAutoDefault(False)
        self.clicked.connect(self._pick)
        self.put(colour)

    def put(self, colour):
        self.colour = colour or None
        pix = QtGui.QPixmap(16, 16)
        pix.fill(QtGui.QColor(self.colour or "#00000000"))
        self.setIcon(QtGui.QIcon(pix) if self.colour else QtGui.QIcon())
        self.setText(self.colour or "Theme's")

    def _pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.colour or "#ffffff"), self, self._title)
        if c.isValid():
            self.put(c.name())
            self.changed.emit()


class MarkBox(QtWidgets.QDialog):
    """The watermark's settings; the view shows every change at once, Cancel puts back what was there."""

    def __init__(self, win, mark):
        super().__init__(win)
        self.win, self._was = win, mark
        self.setWindowTitle("Watermark")
        mark = view_mark.clean_mark(mark) or {"kind": "text", "text": "", "path": "", "corner": "bottom right",
                                             "size": 18, "opacity": 50, "color": (128, 128, 128)}
        form = QtWidgets.QFormLayout(self)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("Text", "text")
        self.kind.addItem("Picture (logo)", "picture")
        self.kind.setCurrentIndex(0 if mark["kind"] == "text" else 1)
        self.text = QtWidgets.QLineEdit(mark.get("text") or "", maxLength=200)
        self.text.setPlaceholderText("For example: Draft, or your company's name")
        self.path = QtWidgets.QLineEdit(mark.get("path") or "", readOnly=True)
        browse = QtWidgets.QPushButton("Choose…", autoDefault=False)
        browse.clicked.connect(self._browse)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        self.corner = QtWidgets.QComboBox()
        for c in dict(view_mark.CORNERS):
            self.corner.addItem(c[:1].upper() + c[1:], c)
        self.corner.setCurrentIndex(max(0, self.corner.findData(mark["corner"])))
        self.wide = QtWidgets.QSpinBox(minimum=3, maximum=100, value=round(mark["size"]), suffix=" % of the width")
        self.see = QtWidgets.QSpinBox(minimum=5, maximum=100, value=round(mark["opacity"]), suffix=" %")
        self.colour = ColourButton("Colour of the text", "#%02x%02x%02x" % tuple(mark["color"]), parent=self)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        form.addRow("Show", self.kind)
        form.addRow("Text", self.text)
        form.addRow("Picture", row)
        form.addRow("Corner", self.corner)
        form.addRow("Size", self.wide)
        form.addRow("Strength", self.see)
        form.addRow("Text colour", self.colour)
        form.addRow(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.off = buttons.addButton("Take it off", QtWidgets.QDialogButtonBox.ResetRole)
        self.off.clicked.connect(self._take_off)
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._wait = QtCore.QTimer(self, singleShot=True, interval=120)
        self._wait.timeout.connect(self.show_now)
        for sig in (self.kind.currentIndexChanged, self.text.textChanged, self.path.textChanged,
                    self.corner.currentIndexChanged, self.wide.valueChanged, self.see.valueChanged,
                    self.colour.changed):
            sig.connect(lambda *_: self._wait.start())

    def mark(self) -> dict:
        return {"kind": self.kind.currentData(), "text": self.text.text(), "path": self.path.text(),
                "corner": self.corner.currentData(), "size": self.wide.value(), "opacity": self.see.value(),
                "color": self.colour.colour or "#808080"}

    def show_now(self) -> bool:
        m = self.mark()
        if not (m["text"].strip() if m["kind"] == "text" else m["path"]):
            self.note.setText("Type a text." if m["kind"] == "text" else "Choose a picture.")
            return False
        try:
            self.win.show_watermark(m)
        except view_mark.MarkError as e:
            self.note.setText(str(e))
            return False
        self.note.setText("")
        return True

    def _browse(self):
        path, _f = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a picture", "",
                                                         "Pictures (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)")
        if path:
            self.path.setText(path)
            self.kind.setCurrentIndex(1)

    def _ok(self):
        self._wait.stop()
        if self.show_now():
            self.accept()

    def _take_off(self):
        self._wait.stop()
        self.win.show_watermark(None)
        self.accept()

    def reject(self):
        self._wait.stop()
        try:
            self.win.show_watermark(self._was)
        except view_mark.MarkError:
            self.win.show_watermark(None)
        super().reject()


class LooksBox(QtWidgets.QDialog):
    """Manage looks: use, save, update, rename, delete, and the colours of the view now."""

    COLOURS = (("bottom", "Background, below"), ("top", "Background, above"), ("ground", "Ground"), ("grid", "Grid"),
               ("edges", "Edges"), ("faces", "Faces (Hidden line, Monochrome)"))

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Looks")
        self.resize(480, 460)
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        lay.addLayout(row, 1)
        self.list = QtWidgets.QListWidget()
        self.list.itemDoubleClicked.connect(lambda *_: self.use())
        self.list.currentRowChanged.connect(lambda *_: self._sync())
        row.addWidget(self.list, 1)
        col = QtWidgets.QVBoxLayout()
        row.addLayout(col)

        def button(text, tip, fn):
            b = QtWidgets.QPushButton(text, toolTip=tip, autoDefault=False)
            b.clicked.connect(lambda *_: fn())
            col.addWidget(b)
            return b

        self.use_btn = button("Use", "Draw the view this way", self.use)
        self.save_btn = button("Save as new…", "Keep how the view looks now under a new name", self.save)
        self.update_btn = button("Update", "Make the chosen look the way the view looks now", self.update_look)
        self.rename_btn = button("Rename…", "Give the chosen look another name", self.rename)
        self.delete_btn = button("Delete", "Delete the chosen look", self.delete)
        self.back_btn = button("Look before", "Take back the last look used", self.back)
        col.addStretch(1)
        own = QtWidgets.QGroupBox("Colours of the view now")
        grid = QtWidgets.QGridLayout(own)
        self.colours = {}
        for i, (key, text) in enumerate(self.COLOURS):
            b = self.colours[key] = ColourButton(text, parent=own)
            b.changed.connect(self._recolour)
            grid.addWidget(QtWidgets.QLabel(text), i // 2 * 2, i % 2)
            grid.addWidget(b, i // 2 * 2 + 1, i % 2)
        plain = QtWidgets.QPushButton("Use the theme's colours", autoDefault=False)
        plain.clicked.connect(lambda *_: self._put_colours({}))
        grid.addWidget(plain, 6, 0, 1, 2)
        lay.addWidget(own)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.accept)
        lay.addWidget(buttons)
        self._fill()

    @property
    def name(self) -> str:
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item is not None else ""

    def _fill(self, chosen=""):
        self.list.clear()
        for n in self.win._ml_book.names():
            item = QtWidgets.QListWidgetItem(n + (" (ready)" if n in saved_looks.READY else ""))
            item.setData(Qt.UserRole, n)
            self.list.addItem(item)
            if n == chosen:
                self.list.setCurrentItem(item)
        if self.list.currentRow() < 0:
            self.list.setCurrentRow(0)
        self._sync()

    def _sync(self):
        own = bool(self.name) and self.name not in saved_looks.READY
        for b in (self.update_btn, self.rename_btn, self.delete_btn):
            b.setEnabled(own)
        self.use_btn.setEnabled(bool(self.name))
        self.back_btn.setEnabled(bool(self.win._ml_back))
        now = self.win._ml_colours or {}
        for key, b in self.colours.items():
            b.put(now.get(key))

    def _do(self, fn, *args):
        try:
            out = fn(*args)
        except saved_looks.LookError as e:
            self.note.setText(str(e))
            return None
        self.note.setText("")
        return out

    def use(self):
        self._do(self.win.use_look, self.name)
        self._sync()

    def back(self):
        self.win.look_back()
        self._sync()

    def _ask(self, title, text=""):
        name, ok = QtWidgets.QInputDialog.getText(self, title, "Name of the look", text=text)
        return name if ok else None

    def save(self):
        name = self._ask("Save as new")
        got = None if name is None else self._do(self.win.save_look, name)
        if got:
            self._fill(got)

    def update_look(self):
        got = self._do(self.win._ml_book.update, self.name, self.win.look_now())
        if got:
            self.note.setText(f"“{got}” is now how the view looks.")

    def rename(self):
        name = self._ask("Rename", self.name)
        got = None if name is None else self._do(self.win._ml_book.rename, self.name, name)
        if got:
            self.win._ml_fill_saved()
            self._fill(got)

    def delete(self):
        sure = QtWidgets.QMessageBox.question(self, "Delete a look", f"Delete the look “{self.name}”?")
        if sure == QtWidgets.QMessageBox.Yes and self._do(self.win._ml_book.delete, self.name):
            self.win._ml_fill_saved()
            self._fill()

    def _recolour(self):
        self._put_colours({k: b.colour for k, b in self.colours.items()})

    def _put_colours(self, colours):
        look = self.win.look_now()
        if colours.get("top") and not colours.get("bottom"):
            colours["bottom"] = colours["top"]
        if colours.get("bottom"):
            look["lighting"] = "Daylight"  # another lighting brings its own sky
        look["colours"] = colours
        self.win._ml_remember()
        self.win.put_look(look)
        self._sync()
