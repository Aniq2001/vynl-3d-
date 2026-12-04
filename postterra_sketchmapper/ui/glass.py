"""Liquid glass over the 3D view.

Qt can't see through a widget to the 3D picture underneath it, because VTK draws that picture with OpenGL. So after
every render, :class:`GlassBackdrop` reads the pixels under each floating control (the Present title card, bar and
full-screen button), blurs them and paints them back behind the control's text, tinted like frosted glass. The
corners outside the rounded shape get the pixels as they are, so the control looks cut out of the view.

The side panels (:mod:`.floatpanel`) use the "liquid" style: a deeper blur with livelier colours, a rim where what
lies behind is bent and magnified as thick glass bends light, a sheen from the top, a bright specular edge and a tint
that grows stronger over a bright view, so their text stays readable. They are big, so they read the view at most
``max_fps`` times a second while it moves, and once more when it stops.

:class:`ViewCorners` rounds the 3D view's own corners by painting the window's backdrop over them.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th


def blur(img: QtGui.QImage, radius: int) -> QtGui.QImage:
    """A soft, frosted copy of *img* (same size): averaged down by about *radius* pixels, then smoothly scaled back."""
    if img is None or img.isNull():
        return QtGui.QImage()
    w, h = img.width(), img.height()
    f = max(2, int(radius))
    small = img.scaled(max(1, w // f), max(1, h // f), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    if small.width() > 2 and small.height() > 2:  # one more gentle pass hides the blocks of the first one
        small = small.scaled(small.width() * 2, small.height() * 2, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        small = small.scaled(max(1, small.width() // 2), max(1, small.height() // 2), Qt.IgnoreAspectRatio,
                             Qt.SmoothTransformation)
    return small.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


def render_rect(rect: QtCore.QRect, dpr: float, rw_size) -> tuple[int, int, int, int] | None:
    """The render window pixels (x0, y0, x1, y1, inclusive, rows counted from the bottom as VTK does) under *rect*,
    a rectangle in the view's own coordinates; None when it lies outside the view."""
    width, height = int(rw_size[0]), int(rw_size[1])
    x0 = max(0, math.floor(rect.left() * dpr))
    x1 = min(width - 1, math.ceil((rect.left() + rect.width()) * dpr) - 1)
    top = max(0, math.floor(rect.top() * dpr))
    bottom = min(height, math.ceil((rect.top() + rect.height()) * dpr))
    if x0 > x1 or top >= bottom:
        return None
    return x0, height - bottom, x1, height - 1 - top


def read_pixels(ren_win, x0: int, y0: int, x1: int, y1: int) -> QtGui.QImage:
    """The rendered picture between the two corners (render window pixels, rows from the bottom), top row first."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkUnsignedCharArray

    arr = vtkUnsignedCharArray()
    ren_win.GetPixelData(x0, y0, x1, y1, 0, arr, 0)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    a = np.ascontiguousarray(vtk_to_numpy(arr).reshape(h, w, 3)[::-1])
    return QtGui.QImage(a.tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()


def paint_glass(painter: QtGui.QPainter, rect: QtCore.QRectF, radius: float, raw: QtGui.QImage | None,
                blurred: QtGui.QImage | None, palette: dict, source: QtCore.QRectF | None = None) -> None:
    """Frosted glass in *rect* with rounded corners: *blurred* (what lies behind) inside, tinted and lit from the top,
    with a fine bright rim; *raw* (the same, sharp) in the corners outside the rounding. *source* is the part of the
    two pictures to use (all of them when None). Without a picture the glass is drawn nearly opaque, so text on it
    stays readable."""
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    light = th.qcolor(palette["backdrop"]).lightness() > 128
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    target = QtCore.QRectF(rect.toAlignedRect())

    def draw(img):
        part = source if source is not None else QtCore.QRectF(img.rect())
        painter.drawImage(target, img, part)

    if raw is not None and not raw.isNull():
        draw(raw)
    if blurred is not None and not blurred.isNull():
        painter.save()
        painter.setClipPath(path)
        draw(blurred)
        painter.restore()
        painter.fillPath(path, th.qcolor(palette["glass"]))
    else:
        solid = th.qcolor(palette["panel"])
        solid.setAlpha(232)
        painter.fillPath(path, solid)
    shine = QtGui.QLinearGradient(rect.topLeft(), rect.bottomLeft())
    shine.setColorAt(0.0, QtGui.QColor(255, 255, 255, 90 if light else 30))
    shine.setColorAt(0.55, QtGui.QColor(255, 255, 255, 0))
    painter.fillPath(path, shine)
    rim = QtGui.QPainterPath()
    inner = rect.adjusted(0.5, 0.5, -0.5, -0.5)
    rim.addRoundedRect(inner, max(0.0, radius - 0.5), max(0.0, radius - 0.5))
    painter.setPen(QtGui.QPen(th.qcolor(palette["glass_edge"]), 1.0))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(rim)
    painter.restore()


def _lively(img: QtGui.QImage, saturation: float = 1.4) -> tuple[QtGui.QImage, float]:
    """*img* with livelier colours (as glass seems to deepen what lies behind it), and its mean brightness 0..1."""
    img = img.convertToFormat(QtGui.QImage.Format_RGB888)
    w, h = img.width(), img.height()
    if w < 1 or h < 1:
        return img, 0.5
    bpl = img.bytesPerLine()
    a = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    a = a.astype(np.float32)
    grey = a @ np.array([0.299, 0.587, 0.114], np.float32)
    out = np.clip(grey[..., None] + (a - grey[..., None]) * saturation, 0, 255).astype(np.uint8)
    res = QtGui.QImage(np.ascontiguousarray(out).tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
    return res, float(grey.mean() / 255.0)


def liquid_pictures(raw: QtGui.QImage, radius: int) -> tuple[QtGui.QImage, QtGui.QImage, float]:
    """For the liquid style: (deeply blurred with livelier colours, lightly blurred for the bent rim, brightness)."""
    if raw is None or raw.isNull():
        return QtGui.QImage(), QtGui.QImage(), 0.5
    w, h = raw.width(), raw.height()
    f = max(2, int(radius))
    small = raw.scaled(max(1, w // f), max(1, h // f), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    if small.width() > 2 and small.height() > 2:
        small = small.scaled(small.width() * 2, small.height() * 2, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        small = small.scaled(max(1, small.width() // 2), max(1, small.height() // 2), Qt.IgnoreAspectRatio,
                             Qt.SmoothTransformation)
    small, lum = _lively(small)
    deep = small.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    lens = blur(raw, max(2, f // 6))
    return deep, lens, lum


def paint_liquid_glass(painter: QtGui.QPainter, rect: QtCore.QRectF, radius: float, raw, deep, lens, lum: float,
                       palette: dict, source: QtCore.QRectF | None = None) -> None:
    """A card of liquid glass in *rect*: *deep* (what lies behind, deeply blurred) inside, *lens* bent and magnified
    in a band along the rim, a tint that follows the brightness *lum* behind, a sheen from the top and a bright
    specular edge; *raw* (sharp) in the corners outside the rounding. Without pictures it is drawn nearly solid."""
    light = th.qcolor(palette["backdrop"]).lightness() > 128
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    target = QtCore.QRectF(rect.toAlignedRect())
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    def part(img):
        return source if source is not None else QtCore.QRectF(img.rect())

    have = deep is not None and not deep.isNull()
    if raw is not None and not raw.isNull():
        painter.drawImage(target, raw, part(raw))
    elif not have:
        painter.fillRect(target, th.qcolor(palette["panel"]))
    if have:
        painter.save()
        painter.setClipPath(path)
        painter.drawImage(target, deep, part(deep))
        if lens is not None and not lens.isNull():
            band = 11.0
            inner = QtGui.QPainterPath()
            inner.addRoundedRect(rect.adjusted(band, band, -band, -band), max(0.0, radius - band),
                                 max(0.0, radius - band))
            painter.setClipPath(path.subtracted(inner))
            src = part(lens)
            k = 0.035  # magnified 1.07 times about the middle: the view seems bent at the glass's rounded edge
            src = src.adjusted(src.width() * k, src.height() * k, -src.width() * k, -src.height() * k)
            painter.setOpacity(0.8)
            painter.drawImage(target, lens, src)
            painter.setOpacity(1.0)
        painter.restore()
        lum = min(1.0, max(0.0, float(lum)))
        if light:
            tint = QtGui.QColor(255, 255, 255, int(255 * (0.40 + 0.28 * (1.0 - lum))))
        else:
            tint = QtGui.QColor(14, 18, 28, int(255 * (0.44 + 0.34 * lum)))
        painter.fillPath(path, tint)
    else:
        solid = th.qcolor(palette["panel"])
        solid.setAlpha(240)
        painter.fillPath(path, solid)
    sheen = QtGui.QLinearGradient(rect.topLeft(), rect.bottomLeft())
    sheen.setColorAt(0.0, QtGui.QColor(255, 255, 255, 70 if light else 26))
    sheen.setColorAt(0.18, QtGui.QColor(255, 255, 255, 18 if light else 6))
    sheen.setColorAt(0.5, QtGui.QColor(255, 255, 255, 0))
    painter.fillPath(path, sheen)
    # the glass's thickness: a faint dark line just inside the rim, then the bright specular edge on top
    inset = rect.adjusted(1.6, 1.6, -1.6, -1.6)
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 22 if light else 70), 1.0))
    painter.drawRoundedRect(inset, max(0.0, radius - 1.6), max(0.0, radius - 1.6))
    edge = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
    edge.setColorAt(0.0, QtGui.QColor(255, 255, 255, 235 if light else 150))
    edge.setColorAt(0.28, QtGui.QColor(255, 255, 255, 70 if light else 34))
    edge.setColorAt(0.62, QtGui.QColor(255, 255, 255, 40 if light else 16))
    edge.setColorAt(1.0, QtGui.QColor(255, 255, 255, 190 if light else 96))
    painter.setPen(QtGui.QPen(QtGui.QBrush(edge), 1.3))
    rim = rect.adjusted(0.65, 0.65, -0.65, -0.65)
    painter.drawRoundedRect(rim, max(0.0, radius - 0.65), max(0.0, radius - 0.65))
    painter.restore()


class GlassBackdrop(QtCore.QObject):
    """Gives floating controls over a 3D view real frosted glass: see the module text."""

    def __init__(self, plotter, view: QtWidgets.QWidget, palette, parent=None):
        super().__init__(parent)
        self._plotter = plotter
        self._view = view
        self._palette = palette  # callable: the current theme's palette dict
        self._items: dict = {}
        self.enabled = True
        self.reads = 0  # how many pictures were read (the self-test checks that glass follows the view)
        self._tag = plotter.ren_win.AddObserver("EndEvent", self._after_render)
        # a card that skipped frames while the view moved reads it once more when the view stops
        self._catch_up = QtCore.QTimer(self, singleShot=True, interval=90, timeout=self._read_again)

    def attach(self, widget: QtWidgets.QWidget, radius: float, blur_radius: int = 14, area=None,
               style: str = "frost", max_fps: float | None = None) -> None:
        """Paint *widget*'s background as glass (its own stylesheet background should be transparent).

        *area*, if given, is a callable giving a larger rectangle (in the widget's parent's coordinates) to read behind
        it: the glass is then cut from that, so it stays right while the widget glides or grows within it between
        renders."""
        self._items[widget] = {"radius": radius, "blur_radius": blur_radius, "area": area, "raw": None, "blur": None,
                               "at": None, "style": style, "max_fps": max_fps, "lens": None, "lum": 0.5,
                               "t": 0.0, "behind": False}
        widget.installEventFilter(self)

    def _read_again(self):
        if self.enabled and any(item["behind"] and w.isVisible() for w, item in self._items.items()):
            self._plotter.render()

    def pictures(self, widget: QtWidgets.QWidget):
        """(sharp, blurred) pictures of what lies behind *widget*, or (None, None) before the first render."""
        item = self._items.get(widget, {})
        return item.get("raw"), item.get("blur")

    def covered(self, widget: QtWidgets.QWidget) -> QtCore.QRectF | None:
        """Where the pictures of *widget* were read, in its parent's coordinates (None before the first render)."""
        return self._items.get(widget, {}).get("at")

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.Paint and obj in self._items:
            item = self._items[obj]
            source = None
            at = item["at"]
            if item["area"] is not None and at is not None and item["raw"] is not None and at.width() > 0:
                scale = item["raw"].width() / at.width()
                g = QtCore.QRectF(obj.geometry())
                source = QtCore.QRectF((g.left() - at.left()) * scale, (g.top() - at.top()) * scale,
                                       g.width() * scale, g.height() * scale)
            p = QtGui.QPainter(obj)
            try:
                if item["style"] == "liquid":
                    paint_liquid_glass(p, QtCore.QRectF(obj.rect()), item["radius"], item["raw"], item["blur"],
                                       item["lens"], item["lum"], self._palette(), source)
                else:
                    paint_glass(p, QtCore.QRectF(obj.rect()), item["radius"], item["raw"], item["blur"],
                                self._palette(), source)
            finally:
                p.end()
        return False

    def _after_render(self, *_):
        if not self.enabled:
            return
        shown = [w for w in self._items if w.isVisible()]
        if not shown:
            return
        try:
            rw = self._plotter.ren_win
            size = rw.GetSize()
            dpr = self._view.devicePixelRatioF()
            now = time.perf_counter()
            for w in shown:
                item = self._items[w]
                if item["max_fps"] and now - item["t"] < 1.0 / item["max_fps"]:
                    item["behind"] = True  # too soon after its last read: catch up when the view stops
                    self._catch_up.start()
                    continue
                item["t"], item["behind"] = now, False
                parent = w.parentWidget()
                rect = item["area"]() if item["area"] is not None else w.geometry()
                offset = self._view.mapFromGlobal(parent.mapToGlobal(QtCore.QPoint(0, 0)))
                rr = render_rect(rect.translated(offset), dpr, size)
                if rr is None:
                    continue
                raw = read_pixels(rw, *rr)
                x0, y0, x1, y1 = rr
                item["raw"] = raw
                if item["style"] == "liquid":
                    item["blur"], item["lens"], item["lum"] = liquid_pictures(raw, int(item["blur_radius"] * dpr))
                else:
                    item["blur"] = blur(raw, int(item["blur_radius"] * dpr))
                item["at"] = QtCore.QRectF(x0 / dpr - offset.x(), (size[1] - 1 - y1) / dpr - offset.y(),
                                           (x1 - x0 + 1) / dpr, (y1 - y0 + 1) / dpr)
                self.reads += 1
                w.update()
        except Exception:  # never let the look break rendering: fall back to plain frosted panels
            self.enabled = False
            for item in self._items.values():
                item["raw"] = item["blur"] = item["lens"] = None


class ViewCorners(QtCore.QObject):
    """Rounds a view's corners: four small mouse-transparent patches paint the window's backdrop outside a curve."""

    def __init__(self, view: QtWidgets.QWidget, radius: int, theme_name, parent=None):
        super().__init__(parent)
        self._view = view
        self.radius = radius
        self._theme = theme_name  # callable: "light" or "dark"
        host = view.parentWidget()
        self.patches = [_Corner(host, self, i) for i in range(4)]
        view.installEventFilter(self)
        self.place()

    def place(self) -> None:
        g, r = self._view.geometry(), self.radius
        spots = (g.topLeft(), QtCore.QPoint(g.right() - r + 1, g.top()), QtCore.QPoint(g.left(), g.bottom() - r + 1),
                 QtCore.QPoint(g.right() - r + 1, g.bottom() - r + 1))
        for patch, at in zip(self.patches, spots):
            patch.setGeometry(QtCore.QRect(at, QtCore.QSize(r, r)))
            patch.setVisible(self._view.isVisible())
            patch.raise_()

    def eventFilter(self, obj, e):
        if obj is self._view and e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move, QtCore.QEvent.Show,
                                              QtCore.QEvent.Hide):
            self.place()
        return False


class _Corner(QtWidgets.QWidget):
    def __init__(self, host, owner: ViewCorners, which: int):
        super().__init__(host)
        self._owner = owner
        self._which = which  # 0 top left, 1 top right, 2 bottom left, 3 bottom right
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setObjectName("ViewCorner")

    def paintEvent(self, e):
        win = self.window()
        r = self._owner.radius
        img = th.backdrop(self._owner._theme(), win.size())
        at = self.mapTo(win, QtCore.QPoint(0, 0))
        cx = r if self._which in (0, 2) else 0
        cy = r if self._which in (0, 1) else 0
        outside = QtGui.QPainterPath()
        outside.addRect(QtCore.QRectF(0, 0, r, r))
        arc = QtGui.QPainterPath()
        arc.addEllipse(QtCore.QPointF(cx, cy), r, r)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setClipPath(outside.subtracted(arc))
        p.drawImage(QtCore.QPoint(0, 0), img, QtCore.QRect(at, self.size()))
        p.end()
