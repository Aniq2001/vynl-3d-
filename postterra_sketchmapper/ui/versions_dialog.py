"""The Earlier versions window: the copies kept at each save, with their date and size."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import versions
from . import store


def folder() -> Path:
    return store.app_data_dir() / "versions"


def keep(path) -> None:
    """Before a save over *path* (ui/save_as.py). Never stops the save."""
    try:
        versions.keep(folder(), path)
    except OSError:  # no data folder
        pass


def size_text(n: int) -> str:
    return f"{n / 1e6:,.1f} MB" if n >= 1e5 else f"{max(1, round(n / 1e3)):,} kB"


class VersionsDialog(QtWidgets.QDialog):
    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Earlier versions")
        self.setMinimumSize(460, 380)
        intro = QtWidgets.QLabel(f"Each time you save, the version before is kept on this computer: up to "
                                 f"{versions.KEEP} for a project. Opening one leaves your project file as it is.")
        intro.setWordWrap(True)
        self.project_box = QtWidgets.QComboBox()
        known = [p for p, _v in versions.projects(folder())]
        if path and not any(os.path.normcase(p) == os.path.normcase(str(path)) for p in known):
            known.insert(0, str(path))
        for p in known:
            self.project_box.addItem(Path(p).stem, p)
            self.project_box.setItemData(self.project_box.count() - 1, p, Qt.ToolTipRole)
        at = next((i for i, p in enumerate(known) if path and os.path.normcase(p) == os.path.normcase(str(path))), 0)
        self.project_box.setCurrentIndex(at if known else -1)
        self.project_box.currentIndexChanged.connect(lambda _i: self.fill())
        self.list = QtWidgets.QTreeWidget()
        self.list.setHeaderLabels(["Saved", "Size"])
        self.list.setRootIsDecorated(False)
        self.list.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.list.header().setStretchLastSection(False)
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())
        self.list.currentItemChanged.connect(lambda *_: self._sync())
        self.empty = QtWidgets.QLabel("There are no earlier versions yet. The first one is kept when you save this "
                                      "project again.")
        self.empty.setWordWrap(True)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.open_btn = btns.addButton("Open as a copy", QtWidgets.QDialogButtonBox.AcceptRole)
        self.open_btn.setDefault(True)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form = QtWidgets.QFormLayout()
        form.addRow("Project", self.project_box)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(form)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.empty)
        lay.addWidget(btns)
        self.fill()

    def fill(self):
        self.list.clear()
        path = self.project_box.currentData()
        rows = versions.versions(folder(), path) if path else []
        for v in rows:
            when = QtCore.QLocale().toString(QtCore.QDateTime.fromSecsSinceEpoch(int(v.when)), "d MMMM yyyy, h:mm ap")
            item = QtWidgets.QTreeWidgetItem([when, size_text(v.size)])
            item.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
            item.setData(0, Qt.UserRole, v)
            self.list.addTopLevelItem(item)
        if rows:
            self.list.setCurrentItem(self.list.topLevelItem(0))
        self.empty.setVisible(not rows)
        self._sync()

    def _sync(self):
        self.open_btn.setEnabled(self.list.currentItem() is not None)

    def chosen(self):
        """(the version, the project's path), or None."""
        item = self.list.currentItem()
        return (item.data(0, Qt.UserRole), self.project_box.currentData()) if item is not None else None
