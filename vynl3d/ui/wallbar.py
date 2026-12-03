"""The wall bar under the views: one chip per wall of the selected building ("South wall · 1 sticker"), then Roof.
Clicking a chip turns the 3D camera to face that wall."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from ..walls import ROOF
from .widgets import elide


def _count_text(n: int) -> str:
    return f" · {n} sticker{'s' if n != 1 else ''}" if n else ""


class WallBar(QtWidgets.QWidget):
    wallClicked = QtCore.Signal(int)  # a wall index, or ROOF

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WallBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(8)
        self.label = QtWidgets.QLabel()
        self.label.setObjectName("WallBarLabel")
        lay.addWidget(self.label)
        self._row = QtWidgets.QWidget()
        self._row_lay = QtWidgets.QHBoxLayout(self._row)
        self._row_lay.setContentsMargins(0, 0, 0, 0)
        self._row_lay.setSpacing(6)
        self._row_lay.addStretch(1)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setObjectName("WallBarScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)  # many walls scroll sideways
        self._scroll.setWidget(self._row)
        lay.addWidget(self._scroll, 1)
        self._chips: list[QtWidgets.QToolButton] = []
        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        self.setFixedHeight(40)

    def chips(self) -> list[QtWidgets.QToolButton]:
        return list(self._chips)

    def _clear(self) -> None:
        for b in self._chips:  # take them out now: deleteLater alone left them on screen until the next event loop
            self._group.removeButton(b)
            self._row_lay.removeWidget(b)
            b.hide()
            b.setParent(None)  # no longer the bar's: dropped with the list below
        self._chips = []

    def show_tip(self, text: str) -> None:
        self._clear()
        self.label.setText(text)
        self._scroll.hide()

    def show_building(self, name: str, walls, counts: dict, selected: int | None) -> None:
        self._clear()
        self.label.setText(elide(name, 24) + ":")
        self.label.setToolTip(name)
        items = [(w.index, w.name, w.length) for w in walls] + [(ROOF, "Roof", None)]
        for index, text, length in items:
            b = QtWidgets.QToolButton(text=text + _count_text(counts.get(index, 0)), checkable=True)
            b.setProperty("chip", True)
            b.setProperty("wallIndex", index)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(f"Turn the 3D view to the {text.lower()}" + (f" ({length:.1f} m)" if length else ""))
            b.setChecked(index == selected)
            b.clicked.connect(self._chip_clicked)  # a method, not a lambda holding the bar alive from its own chip
            self._group.addButton(b)
            self._row_lay.insertWidget(self._row_lay.count() - 1, b)
            self._chips.append(b)
        self._scroll.show()

    def _chip_clicked(self) -> None:
        b = self.sender()
        if b is not None:
            self.wallClicked.emit(int(b.property("wallIndex")))

    def set_selected(self, index: int | None) -> None:
        for b in self._chips:
            b.setChecked(b.property("wallIndex") == index)
