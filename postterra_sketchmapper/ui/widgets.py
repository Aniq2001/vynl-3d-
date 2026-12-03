"""Small building blocks for the window: segmented switches, fold-outs and hint / status cards."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import motion


def elide(text: str, max_chars: int) -> str:
    """Shorten *text* to at most *max_chars* characters, ending in "…" when cut."""
    text = str(text)
    return text if len(text) <= max_chars else text[: max(1, max_chars - 1)] + "…"


def repolish(widget: QtWidgets.QWidget) -> None:
    """Re-apply the stylesheet after a dynamic property used by it changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


class Segmented(QtWidgets.QWidget):
    """A row of buttons where exactly one is on (like "3D | Plan + 3D | 3 views")."""

    changed = QtCore.Signal(int)

    def __init__(self, labels, parent=None):
        super().__init__(parent)
        self.setObjectName("Segmented")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)  # no stretching in bars
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons = []
        for i, label in enumerate(labels):
            b = QtWidgets.QToolButton(text=label, checkable=True)
            b.setCursor(Qt.PointingHandCursor)
            self._group.addButton(b, i)
            lay.addWidget(b)
            self._buttons.append(b)
        self.pill = motion.SlidingPill(self, self._buttons)  # glass under the chosen one, sliding when it changes
        if self._buttons:
            self._buttons[0].setChecked(True)
        self._group.idClicked.connect(self.changed.emit)

    def index(self) -> int:
        return self._group.checkedId()

    def set_index(self, i: int) -> None:
        if 0 <= i < len(self._buttons):
            self._buttons[i].setChecked(True)


class Fold(QtWidgets.QWidget):
    """A titled section that opens and closes ("Advanced ▸")."""

    def __init__(self, title: str, content: QtWidgets.QWidget, open: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("Fold")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._header = QtWidgets.QToolButton(text=title, checkable=True)
        self._header.setObjectName("FoldHeader")
        self._header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self._header.setCursor(Qt.PointingHandCursor)
        self._header.toggled.connect(self._apply)
        self._content = content
        lay.addWidget(self._header)
        lay.addWidget(content)
        self.set_open(open)
        self._apply(open)

    def _apply(self, on: bool) -> None:
        self._header.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self._content.setVisible(on)

    def is_open(self) -> bool:
        return self._header.isChecked()

    def set_open(self, on: bool) -> None:
        self._header.setChecked(bool(on))


class _Card(QtWidgets.QFrame):
    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setObjectName(name)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        self._label = QtWidgets.QLabel(wordWrap=True)
        self._label.setTextFormat(Qt.PlainText)
        lay.addWidget(self._label, 1)

    def text(self) -> str:
        return self._label.text()


class HintCard(_Card):
    """Blue card telling the user what to do next."""

    def __init__(self, text: str = "", parent=None):
        super().__init__("HintCard", parent)
        self.set_text(text)

    def set_text(self, text: str) -> None:
        self._label.setText(text)


class OkCard(_Card):
    """Summary card: green when all is well ("ok"), grey when something is still to do ("todo")."""

    def __init__(self, parent=None):
        super().__init__("OkCard", parent)
        self.setProperty("kind", "todo")

    def set_text(self, text: str, kind: str) -> None:
        self._label.setText(text)
        if self.property("kind") != kind:
            self.setProperty("kind", kind)
            repolish(self)
            repolish(self._label)  # its colour comes from a rule on the card's kind


def card(*widgets: QtWidgets.QWidget) -> QtWidgets.QFrame:
    """A white rounded box around *widgets*."""
    f = QtWidgets.QFrame()
    f.setObjectName("Card")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(10, 8, 10, 8)
    for w in widgets:
        lay.addWidget(w)
    return f
