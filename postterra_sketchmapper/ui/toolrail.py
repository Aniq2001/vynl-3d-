"""The tool rail down the left edge: one button per tool. Compact (icons only, the name and key in the tooltip)
unless View › Tool names on the rail puts the word under each icon. When the window is too short for one column of
buttons (a 1366 x 768 laptop, or a screen scaled to 125 % or more), the buttons go two by two, like SketchUp's large
tool set, so the window still fits the screen."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th


# icon size of each layout choice: (icons only, with names under them)
ICON_SIZES = {"small": (14, 18), "normal": (16, 22), "large": (24, 28)}  # compact since 12-09 (normal was 20)


class ToolRail(QtWidgets.QWidget):
    def __init__(self, actions, bottom=(), parent=None):
        super().__init__(parent)
        self.setObjectName("ToolRail")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(3, 5, 3, 5)
        lay.setSpacing(1)
        self._buttons = []
        self._labels = False
        self._icons = ICON_SIZES["normal"]
        self._groups = [[]]  # the tool buttons between the lines
        self._lines = []
        for act in actions:
            if act is None:
                line = QtWidgets.QFrame(self)
                line.setObjectName("RailLine")
                line.setFixedHeight(1)
                self._lines.append(line)
                self._groups.append([])
                continue
            self._groups[-1].append(self._button(act))
        tools = list(self._buttons)
        self._bottom = [self._button(act) for act in bottom]
        self._columns = 0
        self._sizes = {}  # columns -> the size the buttons need laid out in that many columns
        self._measure()
        # a tinted glass pill slides to the chosen tool; the Sun below is on or off by itself and keeps its own look
        self.pill = motion.SlidingPill(self, tools, accent=True)

    def columns(self) -> int:
        return self._columns

    def _flow(self, columns: int) -> None:
        """Lay the buttons out in one column, or two by two (each group between the lines on its own rows). They move
        within the one grid: no layout is ever taken out and deleted (in PySide that frees it twice and crashes)."""
        lay = self.layout()
        for w in self._buttons + self._lines:
            lay.removeWidget(w)
        for r in range(lay.rowCount()):
            lay.setRowStretch(r, 0)
        self._columns = columns
        row = 0
        for i, group in enumerate(self._groups):
            if i:
                lay.addWidget(self._lines[i - 1], row, 0, 1, columns)
                row += 1
            for k, b in enumerate(group):
                lay.addWidget(b, row + k // columns, k % columns, Qt.AlignHCenter)
            row += -(-len(group) // columns)
        lay.setRowStretch(row, 1)  # an empty row that takes the spare height: the bottom buttons stay at the bottom
        row += 1
        for b in self._bottom:
            lay.addWidget(b, row, 0, 1, columns, Qt.AlignHCenter)
            row += 1
        lay.invalidate()
        self.updateGeometry()

    def _measure(self) -> None:
        """What one column and two need (after a change of icon size, words or style), then the layout that fits."""
        for columns in (2, 1):
            self._flow(columns)
            self._sizes[columns] = self.layout().minimumSize()
        self._fit()

    def _fit(self) -> None:
        if self._sizes and self.isVisible():
            want = 1 if self.height() >= self._sizes[1].height() else 2
            if want != self._columns:
                self._flow(want)

    def minimumSizeHint(self) -> QtCore.QSize:
        """As short as two columns need, so the window may be shorter than one column of buttons."""
        if not self._sizes or not self._columns:
            return super().minimumSizeHint()
        return QtCore.QSize(self._sizes[self._columns].width(), self._sizes[2].height())

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._fit()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        QtCore.QTimer.singleShot(0, self._remeasure)  # the style sheet has sized the buttons by then

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() in (QtCore.QEvent.StyleChange, QtCore.QEvent.FontChange) and self._sizes:
            QtCore.QTimer.singleShot(0, self._remeasure)

    def _remeasure(self) -> None:
        try:
            self._measure()
        except RuntimeError:  # closed meanwhile
            pass

    def _button(self, act: QtGui.QAction) -> QtWidgets.QToolButton:
        b = QtWidgets.QToolButton(self)
        b.setDefaultAction(act)
        b.setCursor(Qt.PointingHandCursor)
        self._style_button(b)
        self._buttons.append(b)
        return b

    def _style_button(self, b: QtWidgets.QToolButton) -> None:
        alone, named = self._icons
        if self._labels:
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setIconSize(QtCore.QSize(named, named))
            b.setMinimumHeight(0)
            b.setMaximumHeight(16777215)  # no limit
            b.setFixedWidth(42 + named)
        else:
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            b.setIconSize(QtCore.QSize(alone, alone))
            b.setFixedSize(alone + 12, alone + 10)  # compact: normal icons in a 28 x 26 button

    def labels(self) -> bool:
        return self._labels

    def set_labels(self, on: bool) -> None:
        """Words under the icons (roomier) or icons only (compact)."""
        if bool(on) == self._labels:
            return
        self._labels = bool(on)
        self._restyle()

    def set_icon_size(self, name: str) -> None:
        """Small, normal or large icons (Theme studio › Layout)."""
        icons = ICON_SIZES.get(name, ICON_SIZES["normal"])
        if icons == self._icons:
            return
        self._icons = icons
        self._restyle()

    def _restyle(self) -> None:
        """Every button in its new size, measured and laid out again; the pill follows on the next turn."""
        for b in self._buttons:
            self._style_button(b)
        self._measure()
        self.layout().activate()
        self.adjustSize()
        self.updateGeometry()
        QtCore.QTimer.singleShot(0, self.pill, self.pill.snap)  # dropped if the rail is closed first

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
