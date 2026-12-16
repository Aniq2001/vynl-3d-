"""The tool rail down the left edge: one button per tool. Compact (icons only, the name and key in the tooltip)
unless View › Tool names on the rail puts the word under each icon. When the window is too short for one column of
buttons (a 1366 x 768 laptop, or a screen scaled to 125 % or more), the buttons go two by two, like SketchUp's large
tool set, so the window still fits the screen. On the top or bottom edge the rail lies down: one row, or two when the
window is too narrow. RailBar is the movable tool bar that carries it.

Right-click a bar › Animation picks how the bars move (motion.RAIL_EFFECTS): the glass pill glides to the chosen tool;
with Bounce the tool you pick hops like an app in a dock (RailButton) and the pill lands with a bounce; with Spotlight
a soft light follows the mouse along the bar (RailSpotlight)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th


# icon size of each layout choice: (icons only, with names under them)
ICON_SIZES = {"small": (14, 18), "normal": (16, 22), "large": (24, 28)}  # compact since 12-09 (normal was 20)
QWIDGETSIZE_MAX = 16777215  # Qt's "no limit" for a widget's size
LINEAR = QtCore.QEasingCurve(QtCore.QEasingCurve.Linear)


# a dock bounce: like a ball dropped on the bar, each hop a parabola 60 % as long and about a third as high as the one
# before (a ball that keeps 60 % of its speed at each landing); the lengths add up to the whole hop
HOPS = ((0.51, 5.0), (0.306, 1.8), (0.184, 0.65))  # (share of the hop's time, height in px)


def hop_lift(t: float) -> float:
    """How many pixels a hopping tool is lifted when its hop is *t* of the way through (0 at the start, 1 at the end):
    0 at both ends, a peak of 5 px (a normal icon has 5 px of room above it in its button), then two smaller
    bounces."""
    start = 0.0
    for length, height in HOPS:
        if t < start + length:
            u = (t - start) / length
            return 4.0 * height * u * (1.0 - u)
        start += length
    return 0.0


class RailButton(QtWidgets.QToolButton):
    """A tool bar button that can hop (Bounce) and yields gently on press: while its hop or press runs, its face
    translates without shifting the layout, the glass pill or neighboring buttons."""

    HOP_MS = 680  # about 350 ms up and down, then two quick small bounces
    PRESS_PX = 1.25  # subtle tactile press-down feel

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hop = 1.0  # how far through its hop (1: resting)
        self._press = 0.0  # tactile press progress (0: resting, 1: pressed)

    def _get_hop(self) -> float:
        return self._hop

    def _set_hop(self, t: float) -> None:
        self._hop = float(t)
        self.update()

    hop = QtCore.Property(float, _get_hop, _set_hop)

    def _get_press(self) -> float:
        return self._press

    def _set_press(self, v: float) -> None:
        self._press = float(v)
        self.update()

    press = QtCore.Property(float, _get_press, _set_press)

    def lift(self) -> float:
        return hop_lift(self._hop) if 0.0 < self._hop < 1.0 else 0.0

    def start_hop(self) -> None:
        motion.animate(self, b"hop", 1.0, ms=self.HOP_MS, curve=LINEAR, start=0.0)

    def _picked(self) -> None:
        if motion.bounces():
            self.start_hop()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and motion.enabled():
            motion.animate(self, b"press", 1.0, ms=80, curve=motion.SNAPPY)
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._press > 0.0 or motion.is_running(self, b"press"):
            motion.animate(self, b"press", 0.0, ms=140, curve=motion.DECEL)
        super().mouseReleaseEvent(e)

    def leaveEvent(self, e) -> None:
        if self._press > 0.0 or motion.is_running(self, b"press"):
            motion.animate(self, b"press", 0.0, ms=140, curve=motion.DECEL)
        super().leaveEvent(e)

    def contextMenuEvent(self, e) -> None:
        e.ignore()

    def paintEvent(self, e) -> None:
        dy = self._press * self.PRESS_PX - self.lift()
        if not dy:
            super().paintEvent(e)
            return
        p = QtWidgets.QStylePainter(self)
        p.translate(0, dy)
        opt = QtWidgets.QStyleOptionToolButton()
        self.initStyleOption(opt)
        p.drawComplexControl(QtWidgets.QStyle.CC_ToolButton, opt)


class RailSpotlight(QtWidgets.QWidget):
    """Spotlight: a soft round light that follows the mouse along a bar. It lies over the glass pill and under the
    buttons, fades in where the mouse comes in and fades out when it leaves."""

    RADIUS = 34

    def __init__(self, rail: QtWidgets.QWidget):
        super().__init__(rail)
        self.setObjectName("RailSpotlight")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._at = QtCore.QPointF()
        self._strength = 0.0
        self._colour = QtGui.QColor(255, 255, 255)
        self.hide()

    def _get_strength(self) -> float:
        return self._strength

    def _set_strength(self, v: float) -> None:
        self._strength = float(v)
        self.update()

    strength = QtCore.Property(float, _get_strength, _set_strength)

    def center(self) -> QtCore.QPointF:
        return QtCore.QPointF(self._at)

    def set_colour(self, colour: QtGui.QColor) -> None:
        self._colour = QtGui.QColor(colour)
        self.update()

    def follow(self, at: QtCore.QPoint) -> None:
        """Light the bar at *at* (the bar's own coordinates)."""
        self._at = QtCore.QPointF(at)
        self.setGeometry(self.parentWidget().rect())
        if not self.isVisible():
            self.show()
            motion.animate(self, b"strength", 1.0, ms=150, curve=motion.SMOOTH)
        elif self._strength < 0.99 and not motion.is_running(self, b"strength"):
            motion.animate(self, b"strength", 1.0, ms=150, curve=motion.SMOOTH)
        elif motion.is_running(self, b"strength"):
            anim = motion.running(self, b"strength")
            if anim is not None and float(anim.endValue()) < 1.0:
                motion.animate(self, b"strength", 1.0, ms=150, curve=motion.SMOOTH)
        self.update()

    def fade(self) -> None:
        if self.isVisible():
            motion.animate(self, b"strength", 0.0, ms=240, curve=motion.DECEL, done=self._faded)

    def _faded(self) -> None:
        if self._strength <= 0.0:
            self.hide()

    def paintEvent(self, e) -> None:
        if self._strength <= 0.0:
            return
        glow = QtGui.QRadialGradient(self._at, self.RADIUS)
        core = QtGui.QColor(self._colour)
        mid = QtGui.QColor(self._colour)
        rim = QtGui.QColor(self._colour)
        alpha = core.alphaF() * self._strength
        core.setAlphaF(alpha)
        mid.setAlphaF(alpha * 0.42)
        rim.setAlpha(0)
        glow.setColorAt(0.0, core)
        glow.setColorAt(0.45, mid)
        glow.setColorAt(1.0, rim)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(self._at, self.RADIUS, self.RADIUS)
        p.end()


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
        self._last_tint = None
        self._rendered_icon_px = 0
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
        self.pill = motion.SlidingPill(self, tools, accent=True, lively=True)
        # Spotlight: a light that follows the mouse, over the pill and under the buttons
        self.spotlight = RailSpotlight(self)
        if self._buttons:
            self.spotlight.stackUnder(self._buttons[0])
        self.setAttribute(Qt.WA_Hover, True)
        self.installEventFilter(self)
        for b in self._buttons:
            b.installEventFilter(self)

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
        self.layout().setHorizontalSpacing(0 if orientation == Qt.Horizontal else 1)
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

    def eventFilter(self, obj, e) -> bool:
        """Spotlight: the light follows the mouse over the bar and its buttons and fades when the mouse leaves."""
        kind = e.type()
        if kind in (QtCore.QEvent.MouseMove, QtCore.QEvent.HoverMove, QtCore.QEvent.HoverEnter):
            if motion.spotlights():
                at = e.position().toPoint()
                self.spotlight.follow(at if obj is self else obj.mapTo(self, at))
            elif self.spotlight.isVisible():
                self.spotlight.fade()
        elif obj is self and kind in (QtCore.QEvent.Leave, QtCore.QEvent.HoverLeave):
            self.spotlight.fade()
        return False

    def contextMenuEvent(self, e) -> None:
        """A right-click offers the Animation choices (on the tool bar they come with its places, from RailBar)."""
        p = self.parentWidget()
        while p is not None:
            if isinstance(p, RailBar):
                e.ignore()
                return
            p = p.parentWidget()
        menu = th.round_menu(motion.effect_menu(self))
        menu.exec(e.globalPos())
        menu.deleteLater()
        e.accept()

    def _button(self, act: QtGui.QAction) -> QtWidgets.QToolButton:
        b = RailButton(self)
        b.setDefaultAction(act)
        b.setAttribute(Qt.WA_Hover, True)
        act.triggered.connect(b._picked)  # a click or the tool's key: the button hops when the bars bounce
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
        changed = icons != self._icons
        self._icons = icons
        if self._last_tint is not None and max(24, self._icons[0] * 2) > self._rendered_icon_px:
            self.retint(*self._last_tint)
        if changed:
            self._restyle()

    def icon_px(self) -> int:
        """Current icon size in pixels (icons-only mode)."""
        return int(self._icons[0])

    def set_icon_px(self, px: int) -> None:
        """Set a custom icon size in pixels (clamped to 12..36) and restyle live."""
        px = max(12, min(36, int(px)))
        icons = (px, min(42, px + 6))
        changed = icons != self._icons
        self._icons = icons
        if self._last_tint is not None and max(24, px * 2) > self._rendered_icon_px:
            self.retint(*self._last_tint)
        if changed:
            self._restyle()

    def _new_line(self) -> QtWidgets.QFrame:
        line = QtWidgets.QFrame(self)
        line.setObjectName("RailLine")
        if self._orientation == Qt.Horizontal:
            line.setMinimumHeight(0)
            line.setMaximumHeight(QWIDGETSIZE_MAX)
            line.setFixedWidth(1)
        else:
            line.setMinimumWidth(0)
            line.setMaximumWidth(QWIDGETSIZE_MAX)
            line.setFixedHeight(1)
        return line

    def set_actions(self, actions, bottom=None) -> None:
        """Replace the buttons and separator lines in-place without recreating this ToolRail."""
        lay = self.layout()
        if bottom is None:
            keep_bottom = [b.defaultAction() for b in self._bottom if b.defaultAction() is not None]
        else:
            keep_bottom = [act for act in bottom if act is not None]

        old_pill = getattr(self, "pill", None)
        if old_pill is not None:
            try:
                motion.stop_all(old_pill.widget)
            except RuntimeError:
                pass
            self.removeEventFilter(old_pill)
            for b in getattr(old_pill, "_buttons", ()):
                try:
                    b.removeEventFilter(old_pill)
                except RuntimeError:
                    pass
            try:
                old_pill.widget.hide()
                old_pill.widget.setParent(None)
                old_pill.widget.deleteLater()
            except RuntimeError:
                pass
            old_pill.deleteLater()

        for b in self._buttons:
            act = b.defaultAction()
            if act is not None:
                try:
                    act.triggered.disconnect(b._picked)
                except (RuntimeError, TypeError):
                    pass
            try:
                b.removeEventFilter(self)
                motion.stop_all(b)
            except RuntimeError:
                pass
            lay.removeWidget(b)
            b.hide()
            b.setParent(None)
            b.deleteLater()
        for line in self._lines:
            lay.removeWidget(line)
            line.hide()
            line.setParent(None)
            line.deleteLater()

        self._buttons = []
        self._groups = [[]]
        self._lines = []
        self._bottom = []

        # Build groups cleanly, avoiding empty leading, trailing, or duplicate separators.
        pending_sep = False
        for act in actions:
            if act is None:
                if self._groups[-1]:
                    pending_sep = True
                continue
            if pending_sep:
                self._lines.append(self._new_line())
                self._groups.append([])
                pending_sep = False
            self._groups[-1].append(self._button(act))
        tools = list(self._buttons)
        self._bottom = [self._button(act) for act in keep_bottom]

        for b in self._buttons:
            b.installEventFilter(self)
            b.show()
        for line in self._lines:
            line.show()

        self.pill = motion.SlidingPill(self, tools, accent=True, lively=True)
        for b in self._buttons:
            b.raise_()
        self.pill.widget.lower()
        if self._buttons:
            self.spotlight.stackUnder(self._buttons[0])

        self._restyle()
        if self._last_tint is not None:
            self.retint(*self._last_tint)
        self.pill.snap()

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
        self._last_tint = (color, active)
        render_px = max(24, self._icons[0] * 2)
        self._rendered_icon_px = render_px
        for b in self._buttons:
            act = b.defaultAction()
            name = act.property("tablerIcon")
            if not name:
                continue
            off, on = th._svg_pixmap(name, color, render_px), th._svg_pixmap(name, active, render_px)
            if off is None:
                continue
            ico = QtGui.QIcon()
            ico.addPixmap(off, QtGui.QIcon.Normal, QtGui.QIcon.Off)
            ico.addPixmap(on, QtGui.QIcon.Normal, QtGui.QIcon.On)
            act.setIcon(ico)
        # the light: white on a dark theme (light icons); on a light one a pale glow of the accent, as white would
        # not show and the accent's own dark text colour would look like a shadow
        if QtGui.QColor(color).lightness() > 140:
            light = QtGui.QColor(255, 255, 255, 54)
        else:
            tint = QtGui.QColor(active)
            light = QtGui.QColor.fromHsl(tint.hslHue(), min(255, tint.hslSaturation() + 40), 175, 90)
        self.spotlight.set_colour(light)
        self.pill.widget.update()



class RailBar(QtWidgets.QToolBar):
    """The movable tool bar that carries a ToolRail. Drag its dotted grip to the left, top, right or bottom edge (on the
    top and bottom the rail lies down in a row) or drop it anywhere to float; a right-click offers the four edges.
    Qt starts a drag only on the bar's handle, so the grip sits just outside the rail's glass: above it on a side,
    left of it on the top or bottom."""

    placeWanted = QtCore.Signal(str)
    customizeWanted = QtCore.Signal()
    PLACES = (("Left", "left"), ("Top", "top"), ("Right", "right"), ("Bottom", "bottom"))

    def __init__(self, title: str, rail: ToolRail, parent=None, name: str = "RailHolder", what: str = "tools"):
        super().__init__(title, parent)
        self.setObjectName(name)  # RailHolder: the tool bar; TrayHolder: the panel icons
        self.what = what
        self._customizable = False
        self.setMovable(True)
        self.setFloatable(True)
        self.setAllowedAreas(Qt.AllToolBarAreas)
        self.toggleViewAction().setVisible(False)
        self.rail = rail
        self.addWidget(rail)
        self._grip = QtGui.QColor("#8a8a8a")
        self._grip_hover = False
        self.setAttribute(Qt.WA_Hover, True)
        self.orientationChanged.connect(rail.set_orientation)

    def set_customizable(self, on: bool) -> None:
        self._customizable = bool(on)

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
        menu.addSeparator()
        menu.addMenu(motion.effect_menu(menu))  # how the bars move: Glide, Bounce, Spotlight or both
        if self._customizable or self.isSignalConnected(QtCore.QMetaMethod.fromSignal(self.customizeWanted)):
            menu.addSeparator()
            cust = menu.addAction("Customize icons & size…")
            cust.setToolTip(f"Adjust icon size (px) and arrange or show/hide {self.what}")
            cust.triggered.connect(lambda _=False: self.customizeWanted.emit())
        return menu

    def contextMenuEvent(self, e) -> None:
        menu = th.round_menu(self.place_menu())
        menu.exec(e.globalPos())
        menu.deleteLater()
        e.accept()

    def event(self, e) -> bool:
        t = e.type()
        if t in (QtCore.QEvent.HoverEnter, QtCore.QEvent.HoverMove):
            over = self.grip_rect().contains(e.position().toPoint())
            if over != self._grip_hover:
                self._grip_hover = over
                self.update()
        elif t == QtCore.QEvent.HoverLeave and self._grip_hover:
            self._grip_hover = False
            self.update()
        return super().event(e)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self.isMovable() or self._grip.alpha() == 0:
            return
        g = self.grip_rect()
        if g.isEmpty():
            return
        # six dots: across the bar's thickness three by two (standing) or two by three (lying)
        cols, rows = (2, 3) if self.orientation() == Qt.Horizontal else (3, 2)
        step, dot = 4.0, 2.3 if self._grip_hover else 2.2
        x0 = g.center().x() + 0.5 - ((cols - 1) * step + dot) / 2
        y0 = g.center().y() + 0.5 - ((rows - 1) * step + dot) / 2
        colour = QtGui.QColor(self._grip)
        if self._grip_hover:
            colour.setAlpha(min(255, int(colour.alpha() * 1.35)))
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(colour)
        for i in range(cols):
            for j in range(rows):
                p.drawEllipse(QtCore.QRectF(x0 + i * step, y0 + j * step, dot, dot))
        p.end()
