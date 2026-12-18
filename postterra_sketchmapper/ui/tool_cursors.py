"""Each tool's own mouse pointer over the 3D view, as in SketchUp: Move shows four arrows, Line a pencil, Paint a
bucket and so on. set_mode() calls _tool_cursor_apply(); a pointer of the moment (a pan drag, a label under the
mouse, VTK's own pointer) gives way to the tool's again when it ends.

Every tool has a line in TOOL_CURSORS; a tool missing from it shows the arrow (tests/test_tool_cursors.py checks
that every toolbar tool has one). An entry is one of:
- a Qt pointer shape (Qt.SizeAllCursor ...),
- ("tip", icon, (x, y)): the icon itself, its point (x, y) on the 24-unit icon grid being where the pointer works,
- ("badge", icon): a small crosshair that works, with the icon beside it; icon None is the tool's own toolbar icon.
Drawn pointers have dark ink with a white rim, so they read on a white wall and on a dark photo alike.
"""
from __future__ import annotations

import weakref

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

SIZE = 32  # the pointer's picture, in pixels
INK = "#15191e"
RIM = "#ffffff"
CROSS = 7  # the badge crosshair's centre (its hotspot)
ICON_AT = 13  # where the badge's icon starts (both x and y)

PENCIL = ("tip", "pencil", (4.0, 20.0))  # Tabler's pencil: the point is at the bottom left
BADGE = ("badge", None)


def badge(icon: str) -> tuple:
    return ("badge", icon)


TOOL_CURSORS: dict = {
    # selecting
    "select": Qt.ArrowCursor, "lasso": BADGE, "seeface": BADGE, "faceview": BADGE,
    # drawing: a pencil
    "line": PENCIL, "rect": PENCIL, "poly": PENCIL, "circle": PENCIL, "curve": PENCIL, "arc3": PENCIL,
    "arc2": PENCIL, "ngon": PENCIL, "freehand": PENCIL, "arc_center": PENCIL, "pie": PENCIL, "rrect": PENCIL,
    "line3d": PENCIL, "ring3d": PENCIL, "ellipse": PENCIL, "closedcurve": PENCIL, "thickface": PENCIL,
    "pipe": PENCIL, "copypath": PENCIL, "geopath": PENCIL,
    # changing what is there
    "movebld": Qt.SizeAllCursor, "move": Qt.SizeAllCursor, "pushpull": Qt.SizeVerCursor,
    "scalebld": Qt.SizeFDiagCursor, "rotatebld": badge("rotate-clockwise"), "offset": BADGE, "cut": BADGE,
    "roof": BADGE, "followme": BADGE, "flip": BADGE, "flipedge": BADGE, "onefillet": BADGE, "onechamfer": BADGE,
    "fillet": BADGE, "divideedge": BADGE, "splitplane": BADGE, "room": BADGE, "curtain": BADGE, "lattice": BADGE,
    "eraser": ("tip", "eraser", (5.0, 17.5)), "paint": badge("bucket"), "mappiece": BADGE,
    # sandbox
    "sbscratch": BADGE, "smoove": BADGE, "stamp": BADGE, "adddetail": BADGE, "platform": BADGE,
    # measuring and notes
    "tape": badge("ruler-measure"), "protractor": BADGE, "dimension": BADGE, "text": BADGE, "text3d": BADGE,
    "mmradius": BADGE, "mmdiameter": BADGE, "mmangle": BADGE, "mmface": BADGE, "guidepoint": BADGE,
    "tagtool": BADGE, "axes3d": BADGE, "north": BADGE,
    # sections, stickers and photos
    "section": BADGE, "sectionbox": BADGE, "place": BADGE,
    # the camera
    "orbit": badge("rotate-360"), "pan": Qt.OpenHandCursor, "zoom": ("tip", "su-zoom", (10.0, 10.0)),
    "zoomwin": badge("su-zoom-window"), "poscam": badge("su-position-camera"), "walk": badge("su-walk"),
    "look": badge("eye"),
}


# ---------------------------------------------------------------------------------------------- drawing pointers
def _glyph(name: str | None, colour: str, size: int) -> QtGui.QImage | None:
    """The app's icon *name* drawn *size* pixels wide in *colour*; None when there is no such icon."""
    if not name:
        return None
    from PySide6 import QtSvg

    from .theme import ICON_DIR

    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        return None
    data = path.read_text(encoding="utf-8").replace("currentColor", colour)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(data.encode("utf-8")))
    if not renderer.isValid():
        return None
    img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    renderer.render(p)
    p.end()
    return img


def _with_rim(p: QtGui.QPainter, name: str, x: float, y: float, size: int) -> bool:
    """Draw icon *name* at (x, y) in dark ink with a white rim round it."""
    ink, rim = _glyph(name, INK, size), _glyph(name, RIM, size)
    if ink is None or rim is None:
        return False
    for dx, dy in ((-1.5, 0), (1.5, 0), (0, -1.5), (0, 1.5), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        p.drawImage(QtCore.QPointF(x + dx, y + dy), rim)
    p.drawImage(QtCore.QPointF(x, y), ink)
    return True


def _crosshair(p: QtGui.QPainter, c: int) -> None:
    arm = 6
    for colour, width in ((RIM, 3.2), (INK, 1.2)):
        p.setPen(QtGui.QPen(QtGui.QColor(colour), width, Qt.SolidLine, Qt.FlatCap))
        p.drawLine(QtCore.QPointF(c - arm, c + 0.5), QtCore.QPointF(c + arm + 1, c + 0.5))
        p.drawLine(QtCore.QPointF(c + 0.5, c - arm), QtCore.QPointF(c + 0.5, c + arm + 1))


def _canvas() -> QtGui.QImage:
    img = QtGui.QImage(SIZE, SIZE, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    return img


_cache: dict = {}


def _drawn(spec: tuple, own_icon: str | None) -> QtGui.QCursor:
    kind, name = spec[0], spec[1] or own_icon
    key = (spec, name)
    if key in _cache:
        return _cache[key]
    img = _canvas()
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    if kind == "tip":
        side, at = SIZE - 6, 3
        drawn = _with_rim(p, name, at, at, side)
        hx, hy = (round(at + v * side / 24.0) for v in spec[2])
        if not drawn:  # no such icon: the crosshair alone
            _crosshair(p, CROSS)
            hx = hy = CROSS
    else:
        _crosshair(p, CROSS)
        _with_rim(p, name, ICON_AT, ICON_AT, SIZE - ICON_AT - 1)
        hx = hy = CROSS
    p.end()
    cur = QtGui.QCursor(QtGui.QPixmap.fromImage(img), hx, hy)
    _cache[key] = cur
    return cur


def cursor_for(mode: str | None, own_icon: str | None = None) -> QtGui.QCursor:
    """The pointer tool *mode* shows over the 3D view; *own_icon* is its toolbar icon (for ("badge", None))."""
    spec = TOOL_CURSORS.get(mode, Qt.ArrowCursor)
    if isinstance(spec, tuple):
        if own_icon is None and spec[1] is None:
            from .theme import TOOL_ICONS

            own_icon = TOOL_ICONS.get(mode)
        return _drawn(spec, own_icon)
    return QtGui.QCursor(spec)


# ---------------------------------------------------------------------------------------------- the window part
def _is_bare_bitmap(c) -> bool:
    """A pointer given only as the shape Qt.BitmapCursor (a saved .shape() of a drawn pointer): no picture."""
    if isinstance(c, QtGui.QCursor):
        return c.shape() == Qt.BitmapCursor and c.pixmap().isNull() and c.bitmap().isNull()
    return c == Qt.BitmapCursor


class ToolCursors:
    """Mixed into MainWindow: the 3D view wears the pointer of the tool in use."""

    def _tool_cursor(self, mode: str | None = None) -> QtGui.QCursor:
        mode = mode if mode is not None else getattr(self, "click_mode", "select")
        own = getattr(self, "_own_tool_cursor", None)  # a window part's pointer that changes as it goes
        cur = own(mode) if own is not None else None
        if cur is not None:
            return cur
        act = getattr(self, "tool_actions", {}).get(mode)
        own = act.property("tablerIcon") if act is not None else None
        return cursor_for(mode, own or None)

    def _tool_cursor_apply(self, mode: str | None = None) -> None:
        """set_mode calls this: the 3D view's pointer becomes the tool's."""
        it = getattr(getattr(self, "plotter", None), "interactor", None)
        if it is None:
            return
        self._tool_cursor_hooks(it)
        QtWidgets.QWidget.setCursor(it, self._tool_cursor(mode))

    def _tool_cursor_hooks(self, it) -> None:
        """Pointers of the moment end in the tool's pointer, not the arrow: the 3D view's unsetCursor() puts the
        tool's back, as does setCursor() of a bare saved shape (navigation.py restores its pan drags so) and
        VTK asking for its default pointer."""
        if getattr(it, "_tc_hooked", False):
            return
        ref = weakref.ref(self)

        def tool_cursor():
            win = ref()
            return win._tool_cursor() if win is not None else QtGui.QCursor(Qt.ArrowCursor)

        def unset_cursor():
            QtWidgets.QWidget.setCursor(it, tool_cursor())

        def set_cursor(c):
            QtWidgets.QWidget.setCursor(it, tool_cursor() if _is_bare_bitmap(c) else c)

        it.unsetCursor = unset_cursor
        it.setCursor = set_cursor
        show = getattr(it, "ShowCursor", None)
        if show is not None:
            def show_cursor():
                try:
                    vtk_cursor = it._Iren.GetRenderWindow().GetCurrentCursor()
                except Exception:  # noqa: BLE001 - no render window any more: the tool's pointer
                    vtk_cursor = 0
                if vtk_cursor in (0, 1):  # VTK's default / arrow: the tool's pointer instead
                    unset_cursor()
                else:
                    show()

            it.ShowCursor = show_cursor
        it._tc_hooked = True
