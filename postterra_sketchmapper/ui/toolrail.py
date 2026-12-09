"""The tool rail down the left edge: one button per tool. Compact (icons only, the name and key in the tooltip)
unless View › Tool names on the rail puts the word under each icon. When the window is too short for one column of
buttons (a 1366 x 768 laptop, or a screen scaled to 125 % or more), the buttons go two by two, like SketchUp's large
tool set, so the window still fits the screen. On the top or bottom edge the rail lies down: one row, or two when the
window is too narrow. RailBar is the movable tool bar that carries it."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th


# icon size of each layout choice: (icons only, with names under them)
ICON_SIZES = {"small": (14, 18), "normal": (16, 22), "large": (24, 28)}  # compact since 12-09 (normal was 20)
QWIDGETSIZE_MAX = 16777215  # Qt's "no limit" for a widget's size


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
        self._lanes = 0  # columns while standing (left or right edge), rows while lying (top or bottom edge)
        self._orientation = Qt.Vertical
        self._sizes = {}  # lanes -> the size the buttons need laid out in that many lanes
        self._measure()
        # a tinted glass pill slides to the chosen tool; the Sun below is on or off by itself and keeps its own look
        self.pill = motion.SlidingPill(self, tools, accent=True)

    def lanes(self) -> int:
        return self._lanes

    def columns(self) -> int:
        return self._lanes

    def orientation(self) -> Qt.Orientation:
        return self._orientation

    def set_orientation(self, orientation: Qt.Orientation) -> None:
        """Stand (a column, on the left or right edge) or lie (a row, on the top or bottom edge)."""
        if orientation == self._orientation:
            return
        self._orientation = orientation
        for line in self._lines:
            if orientation == Qt.Horizontal:
                line.setMinimumHeight(0)
                line.setMaximumHeight(QWIDGETSIZE_MAX)
                line.setFixedWidth(1)
            else:
                line.setMinimumWidth(0)
                line.setMaximumWidth(QWIDGETSIZE_MAX)
                line.setFixedHeight(1)
        self._measure()
        self.layout().activate()
        self.adjustSize()
        self.updateGeometry()
        QtCore.QTimer.singleShot(0, self.pill, self.pill.snap)

    def _flow(self, lanes: int) -> None:
        """Lay the buttons out in one lane or two (each group between the lines on its own lanes): standing, one column
        or two by two; lying, one row or two. They move within the one grid: no layout is ever taken out and deleted
        (in PySide that frees it twice and crashes)."""
        lay = self.layout()
        for w in self._buttons + self._lines:
            lay.removeWidget(w)
        for r in range(lay.rowCount()):
            lay.setRowStretch(r, 0)
        for c in range(lay.columnCount()):
            lay.setColumnStretch(c, 0)
        self._lanes = lanes
        lying = self._orientation == Qt.Horizontal
        along = 0  # the row (standing) or column (lying) the next group starts at
        for i, group in enumerate(self._groups):
            if i:
                line = self._lines[i - 1]
                if lying:
                    lay.addWidget(line, 0, along, lanes, 1)
                else:
                    lay.addWidget(line, along, 0, 1, lanes)
                along += 1
            for k, b in enumerate(group):
                if lying:
                    lay.addWidget(b, k % lanes, along + k // lanes, Qt.AlignVCenter)
                else:
                    lay.addWidget(b, along + k // lanes, k % lanes, Qt.AlignHCenter)
            along += -(-len(group) // lanes)
        # an empty lane that takes the spare room: the bottom buttons (the Sun) stay at the far end
        if lying:
            lay.setColumnStretch(along, 1)
        else:
            lay.setRowStretch(along, 1)
        along += 1
        for b in self._bottom:
            if lying:
                lay.addWidget(b, 0, along, lanes, 1, Qt.AlignVCenter)
            else:
                lay.addWidget(b, along, 0, 1, lanes, Qt.AlignHCenter)
            along += 1
        lay.invalidate()
        self.updateGeometry()

    def _measure(self) -> None:
        """What one lane and two need (after a change of icon size, words, style or orientation), then the layout
        that fits."""
        for lanes in (2, 1):
            self._flow(lanes)
            self._sizes[lanes] = self.layout().minimumSize()
        self._fit()

    def _fit(self) -> None:
        if self._sizes and self.isVisible():
            if self._orientation == Qt.Horizontal:
                want = 1 if self.width() >= self._sizes[1].width() else 2
            else:
                want = 1 if self.height() >= self._sizes[1].height() else 2
            if want != self._lanes:
                self._flow(want)

    def sizeHint(self) -> QtCore.QSize:
        """One lane when there is room: a bar sharing a row (the tools beside the panel icons) is given its size hint,
        not the spare room, so the hint must not keep two lanes once there is space for one."""
        if not self._sizes or not self._lanes:
            return super().sizeHint()
        one, now = self._sizes[1], self._sizes[self._lanes]
        if self._orientation == Qt.Horizontal:
            return QtCore.QSize(one.width(), now.height())
        return QtCore.QSize(now.width(), one.height())

    def minimumSizeHint(self) -> QtCore.QSize:
        """As short (standing) or as narrow (lying) as two lanes need, so the window may be smaller than one lane of
        buttons."""
        if not self._sizes or not self._lanes:
            return super().minimumSizeHint()
        if self._orientation == Qt.Horizontal:
            return QtCore.QSize(self._sizes[2].width(), self._sizes[self._lanes].height())
        return QtCore.QSize(self._sizes[self._lanes].width(), self._sizes[2].height())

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



class RailBar(QtWidgets.QToolBar):
    """The movable tool bar that carries a ToolRail. Drag its dotted grip to the left, top, right or bottom edge (on the
    top and bottom the rail lies down in a row) or drop it anywhere to float; a right-click offers the four edges.
    Qt starts a drag only on the bar's handle, so the grip sits just outside the rail's glass: above it on a side,
    left of it on the top or bottom."""

    placeWanted = QtCore.Signal(str)
    PLACES = (("Left", "left"), ("Top", "top"), ("Right", "right"), ("Bottom", "bottom"))

    def __init__(self, title: str, rail: ToolRail, parent=None, name: str = "RailHolder", what: str = "tools"):
        super().__init__(title, parent)
        self.setObjectName(name)  # RailHolder: the tool bar; TrayHolder: the panel icons
        self.what = what
        self.setMovable(True)
        self.setFloatable(True)
        self.setAllowedAreas(Qt.AllToolBarAreas)
        self.toggleViewAction().setVisible(False)
        self.rail = rail
        self.addWidget(rail)
        self._grip = QtGui.QColor("#8a8a8a")
        self.orientationChanged.connect(rail.set_orientation)

    def set_place(self, place: str) -> None:
        """Which edge the bar is on (left, top, right, bottom): the style sheet pads it away from that edge."""
        self.setProperty("place", place)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def retint_grip(self, color: str) -> None:
        self._grip = QtGui.QColor(color)
        self.update()

    def grip_rect(self) -> QtCore.QRect:
        """Where Qt lets the bar be dragged from (its handle)."""
        opt = QtWidgets.QStyleOptionToolBar()
        self.initStyleOption(opt)
        return self.style().subElementRect(QtWidgets.QStyle.SE_ToolBarHandle, opt, self)

    def place_menu(self) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)
        for text, key in self.PLACES:
            act = menu.addAction(text)
            act.setToolTip(f"Put the {self.what} on the {key} edge of the window")
            act.triggered.connect(lambda _=False, k=key: self.placeWanted.emit(k))
        return menu

    def contextMenuEvent(self, e) -> None:
        menu = self.place_menu()
        menu.exec(e.globalPos())
        menu.deleteLater()
        e.accept()

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self.isMovable():
            return
        g = self.grip_rect()
        if g.isEmpty():
            return
        # six dots: across the bar's thickness three by two (standing) or two by three (lying)
        cols, rows = (2, 3) if self.orientation() == Qt.Horizontal else (3, 2)
        step, dot = 4.0, 2.2
        x0 = g.center().x() + 0.5 - ((cols - 1) * step + dot) / 2
        y0 = g.center().y() + 0.5 - ((rows - 1) * step + dot) / 2
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(self._grip)
        for i in range(cols):
            for j in range(rows):
                p.drawEllipse(QtCore.QRectF(x0 + i * step, y0 + j * step, dot, dot))
        p.end()
