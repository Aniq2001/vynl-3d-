"""The Share window: name, category, description, tags and the author's name for a preset shared with the
community, its picture, and the CC0 tick box. Send for review sends it to the relay (Anthony or Aniq looks at it
first); Save as file… writes the same .ptpreset to pass by hand. Both stay off until the box is ticked and the
preset has a name."""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import presets as pr

CC0_TEXT = ("This is my own work and I share it under CC0: anyone may use, change and share it, for anything, "
            "without asking or crediting me")
KIND_TEXT = {"design": "a design: a built-in design with your paint, placed with its own sizes",
             "component": "a component: everything selected, still editable (walls push and pull, doors stay "
                          "openings), with its textures",
             "material": "a material: its picture and tile size",
             "theme": "a theme: its colours, glass, font and festive touches"}


class ShareDialog(QtWidgets.QDialog):
    """*kind*: "design", "component", "material" or "theme"; *categories*: the categories it may go in;
    *thumb*: its picture; *author*: the name shared under last time; *name*: a first name for it."""

    def __init__(self, parent, kind: str, categories, thumb: QtGui.QPixmap, author: str = "", name: str = "",
                 category: str = "", online_ready: bool = True):
        super().__init__(parent)
        self.kind = kind
        self.choice = None  # "send" or "file" once a button was pressed
        self.setWindowTitle("Share to the community")
        self.setObjectName("ShareDialog")
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.picture = QtWidgets.QLabel()
        self.picture.setObjectName("SharePicture")
        self.picture.setPixmap(thumb)
        self.picture.setFixedSize(132, 132)
        self.picture.setScaledContents(True)
        top.addWidget(self.picture, 0, Qt.AlignTop)
        form = QtWidgets.QFormLayout()
        self.name_edit = QtWidgets.QLineEdit(str(name)[:pr.MAX_NAME])
        self.name_edit.setMaxLength(pr.MAX_NAME)
        self.name_edit.setPlaceholderText("What is it? (Teak door, Corner shophouse …)")
        form.addRow("Name", self.name_edit)
        self.category = QtWidgets.QComboBox()
        self.category.addItems(list(categories))
        if category and self.category.findText(category) >= 0:
            self.category.setCurrentText(category)
        form.addRow("Category", self.category)
        self.desc_edit = QtWidgets.QPlainTextEdit()
        self.desc_edit.setPlaceholderText("A line or two: what it is, where it fits")
        self.desc_edit.setFixedHeight(64)
        form.addRow("Description", self.desc_edit)
        self.tags_edit = QtWidgets.QLineEdit()
        self.tags_edit.setPlaceholderText("wood, teak, shophouse (commas between)")
        form.addRow("Tags", self.tags_edit)
        self.author_edit = QtWidgets.QLineEdit(str(author)[:pr.MAX_AUTHOR])
        self.author_edit.setMaxLength(pr.MAX_AUTHOR)
        self.author_edit.setPlaceholderText("Your name, as others will see it (no e-mail)")
        form.addRow("Your name", self.author_edit)
        top.addLayout(form, 1)
        lay.addLayout(top)
        what = QtWidgets.QLabel(f"Shares as {KIND_TEXT.get(kind, kind)}.")
        what.setWordWrap(True)
        what.setProperty("muted", True)
        lay.addWidget(what)
        self.cc0 = QtWidgets.QCheckBox(CC0_TEXT)
        self.cc0.setObjectName("ShareCC0")
        lay.addWidget(self.cc0)
        note = QtWidgets.QLabel(
            "Anthony or Aniq looks at every preset before it shows for everyone — it appears in your Community "
            "tab right away as waiting for review." if online_ready else
            "Online sharing isn't set up yet: this saves the preset to your Community tab on this PC (use Save "
            "as file… to send it to someone else).")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox()
        self.send_btn = buttons.addButton("Send for review" if online_ready else "Save to Community",
                                          QtWidgets.QDialogButtonBox.AcceptRole)
        self.file_btn = buttons.addButton("Save as file…", QtWidgets.QDialogButtonBox.ActionRole)
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        self.send_btn.clicked.connect(lambda: self._done("send"))
        self.file_btn.clicked.connect(lambda: self._done("file"))
        cancel.clicked.connect(self.reject)
        lay.addWidget(buttons)
        self.send_btn.setDefault(True)
        self.cc0.toggled.connect(self._enable)
        self.name_edit.textChanged.connect(self._enable)
        self._enable()

    def _enable(self, *_):
        ok = self.cc0.isChecked() and bool(self.name_edit.text().strip())
        self.send_btn.setEnabled(ok)
        self.file_btn.setEnabled(ok)

    def _done(self, choice: str):
        if not self.send_btn.isEnabled():
            return
        self.choice = choice
        self.accept()

    def values(self) -> dict:
        """The preset's name, category, description, tags (a list) and author, as typed."""
        tags = [t.strip()[:pr.MAX_TAG] for t in self.tags_edit.text().split(",") if t.strip()][:pr.MAX_TAGS]
        return {"name": self.name_edit.text().strip(), "category": self.category.currentText(),
                "description": self.desc_edit.toPlainText().strip()[:pr.MAX_DESCRIPTION], "tags": tags,
                "author": self.author_edit.text().strip()}
