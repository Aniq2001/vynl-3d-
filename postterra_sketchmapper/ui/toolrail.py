"""The tool rail down the left edge: one button per tool. Compact (icons only, the name and key in the tooltip)
unless View › Tool names on the rail puts the word under each icon."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th


class ToolRail(QtWidgets.QWidget):
    def __init__(self, actions, bottom=(), parent=None):
        super().__init__(parent)
        self.setObjectName("ToolRail")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(2)
        self._buttons = []
        self._labels = False
        for act in actions:
            if act is None:
                line = QtWidgets.QFrame()
                line.setObjectName("RailLine")
                line.setFixedHeight(1)
                lay.addWidget(line)
                continue
            lay.addWidget(self._button(act), 0, Qt.AlignHCenter)
        tools = list(self._buttons)
        lay.addStretch(1)
        for act in bottom:
            lay.addWidget(self._button(act), 0, Qt.AlignHCenter)
        # a tinted glass pill slides to the chosen tool; the Sun below is on or off by itself and keeps its own look
        self.pill = motion.SlidingPill(self, tools, accent=True)

    def _button(self, act: QtGui.QAction) -> QtWidgets.QToolButton:
        b = QtWidgets.QToolButton()
        b.setDefaultAction(act)
        b.setCursor(Qt.PointingHandCursor)
        self._style_button(b)
        self._buttons.append(b)
        return b

    def _style_button(self, b: QtWidgets.QToolButton) -> None:
        if self._labels:
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setIconSize(QtCore.QSize(22, 22))
            b.setMinimumHeight(0)
            b.setMaximumHeight(16777215)  # no limit
            b.setFixedWidth(64)
        else:
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            b.setIconSize(QtCore.QSize(20, 20))
            b.setFixedSize(40, 34)

    def labels(self) -> bool:
        return self._labels

    def set_labels(self, on: bool) -> None:
        """Words under the icons (roomier) or icons only (compact)."""
        if bool(on) == self._labels:
            return
        self._labels = bool(on)
        for b in self._buttons:
            self._style_button(b)
        self.layout().invalidate()
        self.layout().activate()
        self.adjustSize()
        self.updateGeometry()
        QtCore.QTimer.singleShot(0, self.pill.snap)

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
