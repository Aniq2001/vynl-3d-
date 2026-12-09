"""Side panels that float over the 3D view as cards of liquid glass.

The 3D view always uses the whole width between the two icon rails; the Workflow, Scene and tray panels lie on top of
it, 12 px in from its edges. Each card shows what lies behind it, blurred, through :class:`~.glass.GlassBackdrop`
(Qt can't see through a widget to the OpenGL picture underneath, so the glass is painted from the picture itself).

:class:`FloatPanel` keeps the few parts of QDockWidget's interface that the window uses (``setWidget``,
``toggleViewAction``, ``visibilityChanged``, ``isFloating``...), so the rest of the app treats it like the dock it
replaces. The window places the cards (:func:`place_panels`): each side's shown cards from the edge inwards, as tall as
the view. The inner edge of a card can be dragged to make it wider or narrower.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th

MARGIN = 12  # from the 3D view's edges
GAP = 10  # between two cards on the same side
SPACING = {"compact": (6, 6), "normal": (12, 10), "roomy": (20, 16)}  # (MARGIN, GAP) of each layout choice
RADIUS = 22  # the cards' rounded corners
MAX_WIDTH = 640


def set_spacing(name: str) -> None:
    """Room around and between the cards: "compact", "normal" or "roomy" (place the cards again afterwards)."""
    global MARGIN, GAP
    MARGIN, GAP = SPACING.get(name, SPACING["normal"])


class _EdgeGrip(QtWidgets.QWidget):
    """The strip along a card's inner edge: drag it to make the card wider or narrower."""

    def __init__(self, panel: "FloatPanel"):
        super().__init__(panel)
        self._panel = panel
        self._start = None
        self.setCursor(Qt.SplitHCursor)
        self.setToolTip("Drag to make the panel wider or narrower")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._start = (e.globalPosition().x(), self._panel.width())
            e.accept()

    def mouseMoveEvent(self, e):
        if self._start is None:
            return
        x0, w0 = self._start
        dx = e.globalPosition().x() - x0
        self._panel.set_width(w0 + (dx if self._panel.side == "left" else -dx))
        self._panel.widthDragged.emit(self._panel.width())

    def mouseReleaseEvent(self, e):
        self._start = None


class FloatPanel(QtWidgets.QWidget):
    """One side panel on a card of glass over the 3D view (see the module text)."""

    visibilityChanged = QtCore.Signal(bool)
    dockLocationChanged = QtCore.Signal(object)  # its side changed ("left" / "right")
    topLevelChanged = QtCore.Signal(bool)  # never: a card is never pulled out into its own window
    geometryWanted = QtCore.Signal()  # shown, hidden, wider, narrower or moved to the other side: place the cards again
    widthDragged = QtCore.Signal(int)
    placed = QtCore.Signal()  # it moved or changed size (a card beside it follows: ui/design_preview.py)

    def __init__(self, title: str, host: QtWidgets.QWidget, side: str = "left", name: str = ""):
        super().__init__(host)
        self.setObjectName(name or "FloatPanel")
        self.setProperty("floatPanel", True)
        self.side = "right" if side == "right" else "left"
        self._width = 280
        self._content = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(4)
        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(4, 0, 0, 0)
        head.setSpacing(4)
        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setObjectName("FloatTitle")
        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setObjectName("FloatClose")
        self.close_btn.setToolTip("Fold this panel away (the panel buttons in the top bar bring it back)")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setAutoRaise(True)
        self.close_btn.clicked.connect(self.hide)
        head.addWidget(self.title_label, 1)
        head.addWidget(self.close_btn)
        lay.addLayout(head)
        self._body = lay
        self.grip = _EdgeGrip(self)
        self._view_act = QtGui.QAction(title, self, checkable=True, checked=True)
        self._view_act.toggled.connect(self._view_act_toggled)
        self.setWindowTitle(title)
        self.hide()  # shown by the window once it is placed

    # ------------------------------------------------------------------ the QDockWidget parts the window uses
    def setWidget(self, widget: QtWidgets.QWidget) -> None:
        if self._content is not None:
            self._body.removeWidget(self._content)
        self._content = widget
        self._body.addWidget(widget, 1)

    def widget(self):
        return self._content

    def toggleViewAction(self) -> QtGui.QAction:
        return self._view_act

    def isFloating(self) -> bool:
        return False

    def setFloating(self, _on) -> None:
        pass

    def set_close_icon(self, icon: QtGui.QIcon) -> None:
        self.close_btn.setIcon(icon)
        self.close_btn.setIconSize(QtCore.QSize(14, 14))

    def set_side(self, side: str) -> None:
        side = "right" if side == "right" else "left"
        if side != self.side:
            self.side = side
            self.dockLocationChanged.emit(side)
            self.geometryWanted.emit()

    def set_width(self, width: int) -> None:
        w = int(max(self.minimumWidth(), min(MAX_WIDTH, int(width))))
        if w != self._width:
            self._width = w
            self.geometryWanted.emit()

    def wanted_width(self) -> int:
        return max(self._width, self.minimumWidth())

    def _view_act_toggled(self, on):
        if on != self.isVisibleTo(self.parentWidget()):
            self.setVisible(on)

    # ------------------------------------------------------------------ events
    def changeEvent(self, e):
        if e.type() == QtCore.QEvent.WindowTitleChange:
            self.title_label.setText(self.windowTitle())
            self._view_act.setText(self.windowTitle())
        super().changeEvent(e)

    def showEvent(self, e):
        super().showEvent(e)
        if not e.spontaneous():
            self._sync(True)

    def hideEvent(self, e):
        super().hideEvent(e)
        if not e.spontaneous():
            self._sync(False)

    def _sync(self, shown: bool) -> None:
        if self._view_act.isChecked() != shown:
            self._view_act.blockSignals(True)
            self._view_act.setChecked(shown)
            self._view_act.blockSignals(False)
        self.visibilityChanged.emit(shown)
        self.geometryWanted.emit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        g = 7
        r = round(th.radius(RADIUS))  # the corners, as the theme rounds them, stay free of the grip
        self.grip.setGeometry(self.width() - g if self.side == "left" else 0, r, g, self.height() - 2 * r)
        self.grip.raise_()
        self.placed.emit()

    def moveEvent(self, e):
        super().moveEvent(e)
        self.placed.emit()


def place_panels(panels, view_rect: QtCore.QRect) -> dict:
    """Put the shown *panels* over *view_rect* (the 3D view, in their parent's coordinates): each side's cards from
    the edge inwards, as tall as the view. Returns how much of each side they cover: {"left": px, "right": px}."""
    cover = {"left": 0, "right": 0}
    top = view_rect.top() + MARGIN
    height = max(80, view_rect.height() - 2 * MARGIN)
    x_left = view_rect.left() + MARGIN
    x_right = view_rect.left() + view_rect.width() - MARGIN
    for p in panels:
        if not p.isVisibleTo(p.parentWidget()):
            continue
        w = p.wanted_width()
        if p.side == "left":
            g = QtCore.QRect(x_left, top, w, height)
            x_left += w + GAP
            cover["left"] = x_left - GAP - view_rect.left()
        else:
            x_right -= w
            g = QtCore.QRect(x_right, top, w, height)
            x_right -= GAP
            cover["right"] = view_rect.left() + view_rect.width() - x_right - GAP
        if p.geometry() != g:
            p.setGeometry(g)
        p.raise_()
    return cover
