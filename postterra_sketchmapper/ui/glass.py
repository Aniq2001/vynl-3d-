"""Liquid glass over the 3D view.

Qt can't blur what lies under a widget, and the 3D picture is drawn by VTK with OpenGL. So after a render,
:class:`GlassBackdrop` reads the pixels under each floating control (the Present title card, bar and full-screen
button, the hint chip, the side panels), blurs them and paints them back behind the control's text, tinted like
frosted glass. The corners outside the rounded shape are left clear: Qt lays the widgets over the OpenGL view, so the
live view shows there.

The side panels (:mod:`.floatpanel`) use the "liquid" style: a deeper blur with livelier colours, a rim where what
lies behind is bent and magnified as thick glass bends light, a sheen from the top, a bright specular edge and a tint
that grows stronger over a bright view, so their text stays readable. While the view moves, all the glass reads it at
most :attr:`GlassBackdrop.max_fps` times a second, and the last frame once more when it stops. :class:`SceneClock`
tells when nothing in the scene changed since the last render: then nothing is read again.

The graphics quality (ui/graphics.py) sets :attr:`GlassBackdrop.mode`: "live" as above; "adaptive" measures what a
read of all the glass costs and, where it is slow (built-in graphics: on an Intel UHD 770 it was 88 % of an orbit
frame), keeps the pictures while the view moves and reads once it stops; "still" always does that; "off" reads nothing
(solid panels).

:class:`ViewCorners` rounds the 3D view's own corners by painting the window's backdrop over them.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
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
    """The rendered picture between the two corners (render window pixels, rows from the bottom), top row first.

    It reads the finished frame (the front buffer): the same picture right after a render, and still there later, so a
    card can catch up without drawing the scene again."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkUnsignedCharArray

    arr = vtkUnsignedCharArray()
    ren_win.GetPixelData(x0, y0, x1, y1, 1, arr, 0)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    a = vtk_to_numpy(arr).reshape(h, w, 3)
    img = QtGui.QImage(a.data, w, h, w * 3, QtGui.QImage.Format_RGB888)  # over VTK's pixels, not a copy
    # turned top row first: one copy, which owns its pixels (the array goes with this function)
    return img.flipped(Qt.Vertical) if hasattr(img, "flipped") else img.mirrored(False, True)


def _theme_glass(radius: float) -> tuple[float, bool, int]:
    """How the active theme wants a glass surface drawn: its corner radius, whether the glass is Solid (no see-through
    at all), and how strongly (alpha 0..235) the panel colour covers what shows through."""
    return th.radius(radius), th.glass_style() == "solid", round((1.0 - th.see_through()) * 235)


def _cover(painter: QtGui.QPainter, path: QtGui.QPainterPath, palette: dict, alpha: int) -> None:
    if alpha > 0:
        c = th.qcolor(palette["panel"])
        c.setAlpha(alpha)
        painter.fillPath(path, c)


def _bright_cover(img: QtGui.QImage, source: QtCore.QRectF | None) -> int:
    """How strongly (alpha) the panel colour of a dark theme has to cover the bright view in *img* for its light text
    to stay readable: not at all over a dark or middling view."""
    part = img if source is None else img.copy(source.toAlignedRect().intersected(img.rect()))
    if part.isNull():
        return 0
    c = part.scaled(1, 1, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).pixelColor(0, 0)
    return round(195 * min(1.0, max(0.0, (c.lightnessF() - 0.4) / 0.5)))


def paint_glass(painter: QtGui.QPainter, rect: QtCore.QRectF, radius: float, blurred: QtGui.QImage | None,
                palette: dict, source: QtCore.QRectF | None = None) -> None:
    """Frosted glass in *rect* with rounded corners: *blurred* (what lies behind) inside, tinted and lit from the top,
    with a fine bright rim. The corners outside the rounding are left clear: the live 3D view shows there. *source* is
    the part of the picture to use (all of it when None). Without a picture the glass is drawn nearly opaque, so text
    on it stays readable. The active theme rounds the corners, and its Solid glass or lower see-through hide the
    picture (see :func:`_theme_glass`)."""
    radius, solid_style, cover = _theme_glass(radius)
    if solid_style:
        blurred = None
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

    if blurred is not None and not blurred.isNull():
        painter.save()
        painter.setClipPath(path)
        draw(blurred)
        painter.restore()
        painter.fillPath(path, th.qcolor(palette["glass"]))
        _cover(painter, path, palette, cover if light else max(cover, _bright_cover(blurred, source)))
    else:
        solid = th.qcolor(palette["panel"])
        solid.setAlpha(255 if solid_style else 232)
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


def glass_tint(lum: float, light: bool) -> QtGui.QColor:
    """The liquid glass's tint over a view of brightness *lum* (0..1): stronger over a bright view, so the text on the
    glass stays readable."""
    lum = min(1.0, max(0.0, float(lum)))
    if light:
        return QtGui.QColor(255, 255, 255, int(255 * (0.34 + 0.26 * (1.0 - lum))))
    return QtGui.QColor(14, 18, 28, int(255 * (0.36 + 0.30 * lum + 0.20 * lum ** 3)))  # (dark glass on a white scene)


def _sheen(height: float, light: bool) -> QtGui.QLinearGradient:
    """The light falling on the glass from the top, over *height* pixels."""
    sheen = QtGui.QLinearGradient(0, 0, 0, height)
    sheen.setColorAt(0.0, QtGui.QColor(255, 255, 255, 70 if light else 26))
    sheen.setColorAt(0.18, QtGui.QColor(255, 255, 255, 18 if light else 6))
    sheen.setColorAt(0.5, QtGui.QColor(255, 255, 255, 0))
    return sheen


def _tinted(img: QtGui.QImage, lum: float, light: bool) -> QtGui.QImage:
    """*img* under the glass's tint and its sheen: laid on the small picture once, instead of over the whole card at
    every paint."""
    out = img.convertToFormat(QtGui.QImage.Format_RGB32)
    p = QtGui.QPainter(out)
    p.fillRect(out.rect(), glass_tint(lum, light))
    p.fillRect(out.rect(), _sheen(out.height(), light))
    p.end()
    return out


def liquid_pictures(raw: QtGui.QImage, radius: int, light: bool = False) -> tuple[QtGui.QImage, QtGui.QImage, float]:
    """For the liquid style: (deeply blurred with livelier colours, lightly blurred for the bent rim, brightness).
    Both already carry the tint and sheen of the *light* or dark glass.

    Both pictures are small: the painter stretches them over the card, and stretching smoothly is the last part of the
    blur. That keeps the work after each read small, as the cards are big."""
    if raw is None or raw.isNull():
        return QtGui.QImage(), QtGui.QImage(), 0.5
    w, h = raw.width(), raw.height()
    f = max(2, int(radius))
    lens = raw.scaled(max(1, w // 4), max(1, h // 4), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    small = lens.scaled(max(1, w // f), max(1, h // f), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    if small.width() > 2 and small.height() > 2:  # one more gentle pass hides the blocks of the first one
        small = small.scaled(small.width() * 2, small.height() * 2, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        small = small.scaled(max(1, small.width() // 2), max(1, small.height() // 2), Qt.IgnoreAspectRatio,
                             Qt.SmoothTransformation)
    deep, lum = _lively(small)
    return _tinted(deep, lum, light), _tinted(lens, lum, light), lum


def paint_liquid_glass(painter: QtGui.QPainter, rect: QtCore.QRectF, radius: float, deep, lens, palette: dict,
                       source: QtCore.QRectF | None = None, sharp_size: QtCore.QSize | None = None) -> None:
    """A card of liquid glass in *rect*: *deep* (what lies behind, deeply blurred, tinted and lit, from
    :func:`liquid_pictures`) inside, *lens* bent and magnified in a band along the rim, and a bright specular edge.
    The corners outside the rounding are left clear: the live 3D view shows there. *source* is the part of the
    pictures to use, in the pixels of the sharp picture they were made from (*sharp_size*). Without pictures the card
    is drawn nearly solid. The active theme rounds the corners; its Frosted glass has no bent rim, its Solid glass and
    lower see-through hide the pictures (see :func:`_theme_glass`)."""
    radius, solid_style, cover = _theme_glass(radius)
    if solid_style:
        deep = lens = None
    elif th.glass_style() == "frosted":
        lens = None
    light = th.qcolor(palette["backdrop"]).lightness() > 128
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    target = QtCore.QRectF(rect.toAlignedRect())
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    def part(img):  # *source* is in the sharp picture's pixels; the blurred ones are smaller
        if source is None:
            return QtCore.QRectF(img.rect())
        if sharp_size is None or sharp_size.width() < 1 or sharp_size.height() < 1:
            return source
        kx, ky = img.width() / sharp_size.width(), img.height() / sharp_size.height()
        return QtCore.QRectF(source.x() * kx, source.y() * ky, source.width() * kx, source.height() * ky)

    if deep is not None and not deep.isNull():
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
        _cover(painter, path, palette, cover)
    else:
        solid = th.qcolor(palette["panel"])
        solid.setAlpha(255 if solid_style else 240)
        painter.fillPath(path, solid)
        sheen = _sheen(rect.height(), light)
        sheen.setStart(rect.topLeft())
        sheen.setFinalStop(rect.bottomLeft())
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


class SceneClock:
    """Tells whether anything the render window draws may have changed since its last render.

    VTK stamps every change with one ever-growing counter: each Modified() takes the next number. A probe takes a
    number when a render ends; if the number it takes later is the very next one, nothing was modified in between, and
    rendering again would draw the same picture."""

    def __init__(self, ren_win):
        from vtkmodules.vtkCommonCore import vtkObject

        self._probe = vtkObject()
        self._end = None
        ren_win.AddObserver("EndEvent", self._ended, -1000.0)  # after every other observer of the render's end

    def _now(self) -> int:
        self._probe.Modified()
        return self._probe.GetMTime()

    def _ended(self, *_):
        self._end = self._now()

    def same_scene(self) -> None:
        """What was made since the last check is no change to the scene (the glass's own read of the view makes a
        pixel array, which takes a number too): without this, a read after a render made the next tick of the app's
        auto redraw draw again, and its read the next one, five times a second while nothing moved."""
        if self._end is not None:
            self._end = self._now()

    def changed(self) -> bool:
        """True when something was modified since the last render ended (or nothing was rendered yet)."""
        t = self._now()
        if self._end is not None and t == self._end + 1:
            self._end = t  # the probe's own number is no change
            return False
        return True


class GlassBackdrop(QtCore.QObject):
    """Gives floating controls over a 3D view real frosted glass: see the module text."""

    # While the view moves, all the glass reads it at most this often, in the same frames: a read makes the computer
    # wait for the graphics card to finish the frame, and repaints the controls with all their contents, so the frames
    # in between are left free of both. When the view stops, the glass reads the last frame once more.
    max_fps = 20.0
    # while the camera is dragged (orbit, pan, zoom tool) half as often: each read waits for the graphics card, and
    # orbiting stays smoother (the user's pick, 2026-12-10); the last frame is still read once the view stops
    moving_fps = 10.0
    slow_ms = 8.0  # "adaptive": reads of all the glass costing more than this wait for the view to stop
    MODES = ("live", "adaptive", "still", "off")

    def __init__(self, plotter, view: QtWidgets.QWidget, palette, parent=None):
        super().__init__(parent)
        self._plotter = plotter
        self._view = view
        self._palette = palette  # callable: the current theme's palette dict
        self._items: dict = {}
        self._enabled = True
        self.reads = 0  # how many pictures were read (the self-test checks that glass follows the view)
        self.clock = SceneClock(plotter.ren_win)
        self._dirty = True  # the scene changed since the glass last read it
        self._t = -1e9  # when the glass last read the view
        self.mode = "live"  # see the module text; set_mode() changes it
        self._costs = []  # ms that the last live reads of all the glass took ("adaptive")
        self._held = 0  # inside held(): frames drawn now are read once the moves stop
        self._camera_moving = False  # a camera drag is under way: read at most moving_fps times a second
        plotter.ren_win.AddObserver("StartEvent", self._before_render, 1000.0)
        self._tag = plotter.ren_win.AddObserver("EndEvent", self._after_render)
        # a card that skipped frames while the view moved reads the last frame once the view stops
        self._catch_up = QtCore.QTimer(self, singleShot=True, interval=90, timeout=self._read_again)

    def attach(self, widget: QtWidgets.QWidget, radius: float, blur_radius: int = 14, area=None,
               style: str = "frost", max_fps: float | None = None) -> None:
        """Paint *widget*'s background as glass (its own stylesheet background should be transparent).

        *area*, if given, is a callable giving a larger rectangle (in the widget's parent's coordinates) to read behind
        it: the glass is then cut from that, so it stays right while the widget glides or grows within it between
        renders. *max_fps* reads this widget's glass even less often than :attr:`max_fps` while the view moves."""
        self._items[widget] = {"radius": radius, "blur_radius": blur_radius, "area": area, "raw": None, "blur": None,
                               "at": None, "style": style, "max_fps": max_fps, "lens": None, "lum": 0.5,
                               "t": 0.0, "behind": False, "rr": None, "light": None}
        widget.installEventFilter(self)

    def restyle(self) -> None:
        """The theme's glass changed (style, blur, roundness, colours): forget every picture and read them again."""
        for item in self._items.values():
            item.update(raw=None, blur=None, lens=None, rr=None, at=None, behind=False, light=None, made=None)
        if self.enabled and self.mode != "off" and th.glass_style() != "solid" and self._view.isVisible():
            self._dirty = True
            try:
                self._plotter.render()
            except Exception:  # no render window yet: the next render reads them
                pass
        for w in self._items:
            w.update()

    def set_mode(self, mode: str) -> None:
        """Read the view "live", "adaptive", "still" (only once it stops moving) or "off" (solid panels)."""
        mode = mode if mode in self.MODES else "live"
        if mode == self.mode:
            return
        was_off, self.mode, self._costs = self.mode == "off", mode, []
        if mode == "off":
            for w, item in self._items.items():
                item["raw"] = item["blur"] = item["lens"] = item["at"] = item["rr"] = None
                item["behind"] = False
                w.update()
        elif was_off:
            self.restyle()

    def camera_moving(self, on: bool) -> None:
        """A camera drag started (True) or ended (False)."""
        self._camera_moving = bool(on)

    @property
    def holding(self) -> bool:
        return self._held > 0

    @contextmanager
    def held(self):
        """Frames drawn inside are read once things rest (the catch-up), as "still" glass does while the view moves:
        a drawing tool's preview line changes nothing the glass shows, and each read makes the computer wait for the
        graphics card (a few ms a frame)."""
        self._held += 1
        try:
            yield
        finally:
            self._held -= 1

    @property
    def slow(self) -> bool:
        """True once reading all the glass took more than :attr:`slow_ms` at each of the last (two or three) live
        reads: then "adaptive" glass waits for the view to stop."""
        return len(self._costs) >= 2 and min(self._costs[-3:]) > self.slow_ms

    def _kind(self, item) -> str:
        """How an item's pictures are made under the active theme: "liquid" (a liquid item, liquid glass) or "frost"."""
        return "liquid" if item["style"] == "liquid" and th.glass_style() == "liquid" else "frost"

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, on: bool) -> None:
        """Off (high contrast, or after a failed read), the cards are drawn solid: the pictures read before are
        dropped, or a picture read under another theme would stay painted behind the text. On again, the cards read
        the view at the next render."""
        self._enabled = bool(on)
        if not self._enabled:
            for w, item in self._items.items():
                item["raw"] = item["blur"] = item["lens"] = item["at"] = item["rr"] = None
                item["behind"] = False
                w.update()

    def _read_again(self):
        if not (self.enabled and self.mode != "off"
                and any(item["behind"] and w.isVisible() for w, item in self._items.items())):
            return
        if self.clock.changed():  # the last frame is out of date: draw a new one (which reads)
            self._settled = True  # the view stopped: that render reads now, even where glass waits for a stop
            try:
                self._plotter.render()
            finally:
                self._settled = False
        else:
            self._read(catch_up=True)
            self.clock.same_scene()

    def _before_render(self, *_):
        if self.clock.changed():
            self._dirty = True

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
                if (item.get("made") or self._kind(item)) == "liquid":
                    sharp = item["raw"].size() if item["raw"] is not None else None
                    paint_liquid_glass(p, QtCore.QRectF(obj.rect()), item["radius"], item["blur"], item["lens"],
                                       self._palette(), source, sharp)
                else:
                    paint_glass(p, QtCore.QRectF(obj.rect()), item["radius"], item["blur"], self._palette(), source)
                if obj.property("floatPanel"):  # the side cards: snow and a snow cap, when the theme has them
                    from . import festive

                    festive.paint_card(obj, p, item["radius"])
            finally:
                p.end()
        return False

    def _after_render(self, *_):
        dirty, self._dirty = self._dirty, False
        self._read(dirty=dirty, settled=getattr(self, "_settled", False))

    def _read(self, dirty: bool = False, catch_up: bool = False, settled: bool = False) -> None:
        """Read the finished frame behind each shown control that needs it: the scene changed (*dirty*), the control
        moved or grew, it has no picture yet, or it skipped a frame (*catch_up* reads only those). *settled*: the
        render the catch-up asked for once the view stopped, read even where the glass waits for a stop."""
        if not self.enabled or self.mode == "off" or th.glass_style() == "solid":  # solid: read nothing
            return
        shown = [w for w in self._items if w.isVisible()]
        if dirty:  # a hidden control's picture is now out of date: read it when it shows again
            for w, item in self._items.items():
                if w not in shown:
                    item["rr"] = None
        if not shown:
            return
        try:
            rw = self._plotter.ren_win
            size = rw.GetSize()
            dpr = self._view.devicePixelRatioF()
            light = th.qcolor(self._palette()["backdrop"]).lightness() > 128
            now = time.perf_counter()
            fps = min(self.max_fps, self.moving_fps) if self._camera_moving else self.max_fps
            soon = not (catch_up or settled) and now - self._t < 1.0 / fps  # read a moment ago
            if not (catch_up or settled) and (self.mode == "still" or (self.mode == "adaptive" and self.slow)
                                              or self.holding):
                soon = True  # reading is slow here: keep the pictures while the view moves, read once it stops
            read_any = False
            for w in shown:
                item = self._items[w]
                if catch_up and not item["behind"]:
                    continue
                parent = w.parentWidget()
                rect = item["area"]() if item["area"] is not None else w.geometry()
                offset = self._view.mapFromGlobal(parent.mapToGlobal(QtCore.QPoint(0, 0)))
                rr = render_rect(rect.translated(offset), dpr, size)
                if rr is None:
                    continue
                kind = self._kind(item)
                if not (dirty or item["behind"] or rr != item["rr"] or item["raw"] is None or item.get("made") != kind
                        or (kind == "liquid" and item["light"] != light)):
                    continue  # the same picture would be read again
                if soon or (not catch_up and item["max_fps"] and now - item["t"] < 1.0 / item["max_fps"]):
                    item["behind"] = True  # too soon after the last read: catch up when the view stops
                    self._catch_up.start()
                    continue
                item["t"], item["behind"], item["rr"] = now, False, rr
                self._t = now
                raw = read_pixels(rw, *rr)
                x0, y0, x1, y1 = rr
                item["raw"] = raw
                spread = int(item["blur_radius"] * dpr * th.blur_scale())
                if kind == "liquid":
                    item["blur"], item["lens"], item["lum"] = liquid_pictures(raw, spread, light)
                    item["light"] = light
                else:
                    item["blur"], item["lens"] = blur(raw, spread), None
                item["made"] = kind
                item["at"] = QtCore.QRectF(x0 / dpr - offset.x(), (size[1] - 1 - y1) / dpr - offset.y(),
                                           (x1 - x0 + 1) / dpr, (y1 - y0 + 1) / dpr)
                self.reads += 1
                read_any = True
                w.update()
            if read_any and not (catch_up or settled):  # what a live read costs here (graphics quality "adaptive")
                self._costs = (self._costs + [(time.perf_counter() - now) * 1000.0])[-3:]
        except Exception:  # never let the look break rendering: fall back to plain frosted panels
            self.enabled = False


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
