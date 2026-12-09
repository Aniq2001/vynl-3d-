"""The theme picker: the glass popup under the top bar's theme button. Every preset and own theme as a small swatch,
and "Customize theme…" to open the Theme studio."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import appearance as ap
from . import theme as th

COLUMNS = 4
_swatches: dict = {}


def swatch_icon(t: ap.Theme, size: QtCore.QSize = QtCore.QSize(56, 36)) -> QtGui.QIcon:
    """A small picture of theme *t*: its colour field with the blobs, a glass card on it with a line of text, and
    dots in the accent and highlight colours."""
    key = (ap.theme_key(t), size.width(), size.height())
    icon = _swatches.get(key)
    if icon is not None:
        return icon
    w, h = size.width(), size.height()
    pm = QtGui.QPixmap(w * 2, h * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    pal = ap.palette_for(t)
    light = th.qcolor(t.backdrop).lightness() > 128
    p = QtGui.QPainter(pm)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        rect = QtCore.QRectF(0.5, 0.5, w - 1, h - 1)
        frame = QtGui.QPainterPath()
        frame.addRoundedRect(rect, 7, 7)
        p.setClipPath(frame)
        p.drawImage(rect, th._backdrop_base(t.backdrop, tuple(t.blobs), light))
        card = rect.adjusted(8, 7, -8, -7)
        r = 5.0 * t.roundness
        glass = th.qcolor(pal["panel"] if t.glass_style == "solid" else pal["glass_strong"])
        p.setPen(QtGui.QPen(th.qcolor(pal["glass_edge"]), 1.0))
        p.setBrush(glass)
        p.drawRoundedRect(card, r, r)
        p.setPen(Qt.NoPen)
        p.setBrush(th.qcolor(t.text))
        p.drawRoundedRect(QtCore.QRectF(card.left() + 5, card.top() + 5, card.width() * 0.45, 3), 1.5, 1.5)
        p.setBrush(th.qcolor(t.muted))
        p.drawRoundedRect(QtCore.QRectF(card.left() + 5, card.top() + 11, card.width() * 0.3, 2.5), 1.2, 1.2)
        p.setBrush(th.qcolor(t.accent))
        p.drawEllipse(QtCore.QPointF(card.right() - 8, card.center().y()), 4.5, 4.5)
        p.setBrush(th.qcolor(t.highlight))
        p.drawEllipse(QtCore.QPointF(card.right() - 16, card.center().y() + 2), 2.2, 2.2)
        p.setClipping(False)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 40), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawPath(frame)
    finally:
        p.end()
    icon = QtGui.QIcon(pm)
    if len(_swatches) > 64:
        _swatches.clear()
    _swatches[key] = icon
    return icon


def same_theme(a: ap.Theme, b: ap.Theme) -> bool:
    """*a* and *b* are the same entry of the list: the same preset, or the same own theme."""
    if a.builtin or b.builtin:
        return a.builtin and b.builtin and a.preset == b.preset
    return a.name == b.name


class ThemePicker(QtWidgets.QMenu):
    """Every theme as a swatch button (presets, then own themes); a click wears it. "Follow the festivals" ticks the
    festive themes coming on by themselves in their months. "Customize theme…" asks for the Theme studio."""

    chosen = QtCore.Signal(object)  # an appearance.Theme
    studioWanted = QtCore.Signal()
    followToggled = QtCore.Signal(bool)

    def __init__(self, parent, current: ap.Theme, following: bool = True):
        super().__init__(parent)
        self.setObjectName("ThemePicker")
        th.round_menu(self)
        grid = QtWidgets.QWidget(self)
        grid.setObjectName("ThemeSwatches")
        lay = QtWidgets.QVBoxLayout(grid)
        lay.setContentsMargins(8, 6, 8, 4)
        lay.setSpacing(4)
        for title, themes in (("Preset themes", ap.everyday_presets()), ("Festive themes", ap.festive_presets()),
                              ("My themes", ap.own_themes())):
            if not themes:
                continue
            head = QtWidgets.QLabel(title)
            head.setProperty("muted", True)
            lay.addWidget(head)
            cells = QtWidgets.QGridLayout()
            cells.setSpacing(2)
            for i, t in enumerate(themes):
                b = QtWidgets.QToolButton(grid)
                b.setObjectName(f"swatch:{t.name}")
                b.setIcon(swatch_icon(t))
                b.setIconSize(QtCore.QSize(56, 36))
                b.setText(t.name)
                b.setToolTip(t.name)
                b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                b.setCheckable(True)
                b.setChecked(same_theme(t, current))
                b.setAutoRaise(True)
                b.setFixedWidth(78)
                b.setCursor(Qt.PointingHandCursor)
                b.clicked.connect(lambda _=False, t=t: self._choose(t))
                cells.addWidget(b, i // COLUMNS, i % COLUMNS)
            lay.addLayout(cells)
        act = QtWidgets.QWidgetAction(self)
        act.setDefaultWidget(grid)
        self.addAction(act)
        self.addSeparator()
        follow = self.addAction("Follow the festivals")
        follow.setObjectName("FollowFestivals")
        follow.setCheckable(True)
        follow.setChecked(bool(following))
        follow.setToolTip("Each festive theme shows in its festival's month: Chinese New Year, Hari Raya, Gawai, "
                          "Halloween, Christmas, Sakura in April and Autumn in November. A theme you pick yourself stays until the next festival.")
        follow.toggled.connect(self.followToggled.emit)
        self.setToolTipsVisible(True)
        studio = self.addAction("Customize theme…")
        studio.setToolTip("Open the Theme studio: change colours, glass, corners, font and extras, and keep your own")
        studio.triggered.connect(self.studioWanted.emit)

    def _choose(self, t: ap.Theme) -> None:
        self.close()
        self.chosen.emit(t)
