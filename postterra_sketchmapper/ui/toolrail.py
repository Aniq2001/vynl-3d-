"""The tool rail down the left edge: one button per tool, icon with a word under it."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th


class ToolRail(QtWidgets.QWidget):
    def __init__(self, actions, bottom=(), parent=None):
        super().__init__(parent)
        self.setObjectName("ToolRail")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 8, 4, 8)
        lay.setSpacing(2)
        self._buttons = []
        for act in actions:
            if act is None:
                line = QtWidgets.QFrame()
                line.setObjectName("RailLine")
                line.setFixedHeight(1)
                lay.addWidget(line)
                continue
            lay.addWidget(self._button(act), 0, Qt.AlignHCenter)
        lay.addStretch(1)
        for act in bottom:
            lay.addWidget(self._button(act), 0, Qt.AlignHCenter)

    def _button(self, act: QtGui.QAction) -> QtWidgets.QToolButton:
        b = QtWidgets.QToolButton()
        b.setDefaultAction(act)
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setFixedWidth(64)
        b.setIconSize(QtCore.QSize(22, 22))
        b.setCursor(Qt.PointingHandCursor)
        self._buttons.append(b)
        return b

    def buttons(self) -> list:
        return list(self._buttons)

    def retint(self, color: str, active: str) -> None:
        """Draw each action's icon in the theme colours. Its "tablerIcon" property names the Tabler icon
        (QAction already has a property called "icon", so that name cannot be used)."""
        for b in self._buttons:
            act = b.defaultAction()
            name = act.property("tablerIcon")
            if not name:
                continue
            off, on = th._svg_pixmap(name, color, 24), th._svg_pixmap(name, active, 24)
            if off is None:
                continue
            ico = QtGui.QIcon()
            ico.addPixmap(off, QtGui.QIcon.Normal, QtGui.QIcon.Off)
            ico.addPixmap(on, QtGui.QIcon.Normal, QtGui.QIcon.On)
            act.setIcon(ico)
