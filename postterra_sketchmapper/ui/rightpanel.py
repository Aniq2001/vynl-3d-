"""The right-hand panel: the Scene tree on top, and below it the sections for what is selected or active."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import motion

DRAWING_MODES = {"rect", "poly", "circle", "ngon", "pushpull", "movebld", "rotatebld", "scalebld", "curve", "shape"}  # tools that use Snap / New height
SECTION_ORDER = ("sticker", "roof", "building", "drawing", "sun")


def visible_sections(sticker_selected: bool, buildings_selected: int, mode: str, sun_open: bool,
                     roof_selected: bool = False) -> list[str]:
    """Which sections to show under the Scene tree, top to bottom."""
    on = {"sticker": bool(sticker_selected), "roof": bool(roof_selected),
          "building": buildings_selected > 0 and not roof_selected,
          "drawing": mode in DRAWING_MODES, "sun": bool(sun_open)}
    return [k for k in SECTION_ORDER if on[k]]


class RightPanel(QtWidgets.QWidget):
    """Scene tree (takes the free height) with the shown sections underneath; they scroll when too tall."""

    def __init__(self, tree_box: QtWidgets.QWidget, sections: dict, parent=None):
        super().__init__(parent)
        self.setObjectName("RightPanel")
        self.sections = dict(sections)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(tree_box, 1)
        self._inner = QtWidgets.QWidget()
        iv = QtWidgets.QVBoxLayout(self._inner)
        iv.setContentsMargins(6, 4, 6, 6)
        iv.setSpacing(6)
        for key in SECTION_ORDER:
            if key in self.sections:
                iv.addWidget(self.sections[key])
                self.sections[key].hide()
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setObjectName("RightSections")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._inner)
        self._scroll.hide()
        lay.addWidget(self._scroll)
        self._shown: list[str] = []

    def show_sections(self, names) -> None:
        names = [n for n in names if n in self.sections]
        before = set(self._shown)
        for key, w in self.sections.items():
            w.setVisible(key in names)
        self._shown = names
        self._scroll.setVisible(bool(names))
        QtCore.QTimer.singleShot(0, self, self._fit)
        self._fit()
        for key in names:
            if key not in before:  # a section that just appeared fades in
                motion.fade_in(self.sections[key], rise=6)

    def shown(self) -> list[str]:
        return list(self._shown)

    def _fit(self) -> None:
        """Give the sections the height they need, but leave at least a third of the panel to the tree."""
        if not self._shown:
            return
        self._inner.adjustSize()
        need = self._inner.sizeHint().height() + 2
        room = int(self.height() * 2 / 3) if self.height() > 0 else need
        self._scroll.setFixedHeight(max(60, min(need, room)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()
