"""Festive extras a theme can turn on, for five festivals: Chinese New Year, Hari Raya, Gawai, Halloween and Christmas.

Christmas brings falling snow, a string of twinkling lights along the top bar, soft snow caps on the top edges of the
cards, the top bar and the command bar, and a gold star. A theme's ``decor`` dresses the window for its festival: the
:class:`~.festive_stage.FestiveStage` hangs lanterns or a ketupat in the free space of the top band, flies Halloween bats
through it and the Chinese New Year dragon over it (``dragon``); :class:`~.festive_stage.GroundProps` stand in the status
row; Gawai beads line the top bar and a gold moon and star sit before the app's name for Hari Raya. The pictures are
drawn in code (:mod:`.festive_art`, :mod:`.dragon`).

They dress the UI only: snow falls behind the window frame (top bar, rails, around the cards), on the panel cards'
glass and on dialogs, never on the 3D view, and nothing here ever makes the 3D view render. One :class:`FestiveClock`
repaints only what moves, at most 20 times a second, and only while the theme has something that moves
(:func:`wants_motion`), animations are on and the app is in front. Cards and dialogs join it for snow only.
"""
from __future__ import annotations

import math
import random
import time

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th

FPS = 20
FLAKE_AREA = 9000  # one flake per this many square pixels
BULBS = ("#e5484d", "#30a46c", "#ffc53d", "#4ea8ff")
BULB_STEP = 34
CAP_DEPTH = 7.0

_flake_cache: dict = {}


# ---------------------------------------------------------------------------------------------- snow
def flakes(width: int, height: int, t: float, density: float = 1.0) -> list[tuple[float, float, float, float]]:
    """The snowflakes over a *width* x *height* window at time *t* (seconds): (x, y, radius, alpha) each. The same
    arguments always give the same flakes; each falls at its own speed and sways a little sideways."""
    key = (int(width), int(height), round(t, 4), density)
    got = _flake_cache.get(key)
    if got is not None:
        return got
    n = int(width * height / FLAKE_AREA * density)
    rng = random.Random(20261225)
    out = []
    span = height + 10
    for _ in range(n):
        x0, y0 = rng.random() * width, rng.random() * span
        speed = 18.0 + rng.random() * 22.0
        radius = 1.2 + rng.random() * 2.0
        amp = 6.0 + rng.random() * 8.0
        period = 3.0 + rng.random() * 4.0
        phase = rng.random() * math.tau
        x = (x0 + amp * math.sin(math.tau * t / period + phase)) % max(1, width)
        y = (y0 + speed * t) % span - 5.0
        out.append((x, y, radius, 0.55 + 0.4 * (radius - 1.2) / 2.0))
    if len(_flake_cache) > 8:
        _flake_cache.clear()
    _flake_cache[key] = out
    return out


def paint_snow(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
               light: bool) -> None:
    """Draw the flakes that fall inside *area* (in *p*'s coordinates). *origin* is where *p*'s (0, 0) lies in the
    window, so every part of the window shows the same snowfall; *window* is the window's size."""
    ox, oy = origin.x(), origin.y()
    left, top, right, bottom = area.left() - 4, area.top() - 4, area.right() + 4, area.bottom() + 4
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    rim = QtGui.QColor("#9fb3c8")
    for x, y, r, a in flakes(window.width(), window.height(), t):
        x, y = x - ox, y - oy
        if not (left <= x <= right and top <= y <= bottom):
            continue
        c = QtGui.QColor(255, 255, 255, int(255 * a))
        if light:
            rim.setAlpha(int(150 * a))
            p.setPen(QtGui.QPen(rim, 0.8))
        else:
            p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawEllipse(QtCore.QPointF(x, y), r, r)
    p.restore()


def paint_snow_cap(p: QtGui.QPainter, rect: QtCore.QRectF, radius: float) -> None:
    """A soft white rim of snow lying along the top edge of *rect* (a card or bar with corners of *radius*)."""
    edge = QtGui.QPainterPath()
    edge.addRoundedRect(rect, radius, radius)
    band = QtGui.QPainterPath()
    band.moveTo(rect.left(), rect.top() - 2)
    band.lineTo(rect.right(), rect.top() - 2)
    x = rect.right()
    while x >= rect.left() - 4:
        y = rect.top() + CAP_DEPTH * 0.55 + 2.0 * math.sin(x * 0.21) + 1.1 * math.sin(x * 0.057 + 1.0)
        band.lineTo(x, y)
        x -= 4.0
    band.closeSubpath()
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setClipPath(edge)
    p.fillPath(band, QtGui.QColor(255, 255, 255, 236))
    p.setPen(QtGui.QPen(QtGui.QColor(150, 180, 210, 110), 1.0))
    p.setBrush(Qt.NoBrush)
    p.drawPath(band)
    p.restore()


# ---------------------------------------------------------------------------------------------- the clock
def wants_motion(t) -> bool:
    """The theme *t* has something the clock moves: snow, lights, festive decorations or the dragon."""
    return bool(t.snow or t.lights or getattr(t, "decor", "") or getattr(t, "dragon", False))


class FestiveClock(QtCore.QObject):
    """Repaints what the festive extras move (see the module text). One for the app: :func:`clock`."""

    def __init__(self):
        super().__init__()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(int(1000 / FPS))
        self._timer.timeout.connect(self._tick)
        self._widgets: dict = {}  # widget -> callable giving the region to repaint (None: all of it)
        self._needs: dict = {}  # widget -> the theme switch it repaints for ("snow" ...); absent: any motion
        self._t0 = time.perf_counter()

    def time(self) -> float:
        return time.perf_counter() - self._t0

    def running(self) -> bool:
        return self._timer.isActive()

    def register(self, w: QtWidgets.QWidget, region=None, needs: str | None = None) -> None:
        """Repaint *w* (only *region()* of it, when given) on every tick; with *needs* ("snow" ...), only while the
        theme has that switch on."""
        self._widgets[w] = region
        if needs:
            self._needs[w] = needs
        else:
            self._needs.pop(w, None)

    def unregister(self, w: QtWidgets.QWidget) -> None:
        self._widgets.pop(w, None)
        self._needs.pop(w, None)

    def _serves(self, w, t) -> bool:
        need = self._needs.get(w)
        return not need or bool(getattr(t, need, False))

    def _active(self) -> bool:
        """The app is in front and its windows are not minimised."""
        app = QtWidgets.QApplication.instance()
        if app is None or app.applicationState() != Qt.ApplicationActive:
            return False
        return any(_alive(w) and not w.window().isMinimized() for w in self._widgets)

    def _wanted(self) -> bool:
        t = th.active()
        from . import graphics  # Low graphics quality: no festive animation (ui/graphics.py)

        return bool(wants_motion(t) and motion.enabled() and graphics.current().animations and self._active()
                    and any(_alive(w) and w.isVisible() and self._serves(w, t) for w in self._widgets))

    def sync(self) -> None:
        """Start or stop repainting, as the theme, the animation setting and the app's state now say."""
        if self._wanted():
            if not self._timer.isActive():
                self._timer.start()
        elif self._timer.isActive():
            self._timer.stop()
            for w in list(self._widgets):  # one last frame, so nothing stays half-drawn
                if _alive(w):
                    w.update()

    def _tick(self) -> None:
        if not self._wanted():
            self.sync()
            return
        t = th.active()
        for w, region in list(self._widgets.items()):
            if not _alive(w):
                self._widgets.pop(w, None)
                self._needs.pop(w, None)
            elif w.isVisible() and self._serves(w, t):
                if region is None:
                    w.update()
                else:
                    w.update(region())

    def stop(self) -> None:
        self._timer.stop()
        self._widgets.clear()
        self._needs.clear()


def _alive(w) -> bool:
    try:
        import shiboken6

        return shiboken6.isValid(w)
    except ImportError:  # pragma: no cover
        return True


_clock: FestiveClock | None = None


def clock() -> FestiveClock:
    global _clock
    if _clock is None or not _alive(_clock):
        _clock = FestiveClock()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(lambda *_: _clock.sync() if _clock is not None else None)
            app.aboutToQuit.connect(_clock.stop)
    return _clock


# ---------------------------------------------------------------------------------------------- overlays
class LightsStrip(QtWidgets.QWidget):
    """A string of small coloured bulbs, gently twinkling, along the bottom edge of its parent."""

    HEIGHT = 10

    def __init__(self, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.setObjectName("LightsStrip")
        self.setProperty("festive", "lights")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFixedHeight(self.HEIGHT)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            t = clock().time()
            w = self.width()
            wire = QtGui.QPainterPath()
            wire.moveTo(0, 2)
            for x in range(0, w + BULB_STEP, BULB_STEP):
                wire.quadTo(x + BULB_STEP / 2, 5.0, x + BULB_STEP, 2.0)
            p.setPen(QtGui.QPen(th.qcolor(th.palette()["muted"]), 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawPath(wire)
            p.setPen(Qt.NoPen)
            for i, x in enumerate(range(BULB_STEP // 2, w, BULB_STEP)):
                k = 0.55 + 0.45 * math.sin(t * 2.2 + i * 1.7)
                c = QtGui.QColor(BULBS[i % len(BULBS)])
                glow = QtGui.QColor(c)
                glow.setAlpha(int(70 * k))
                p.setBrush(glow)
                p.drawEllipse(QtCore.QPointF(x, 6.0), 5.0, 4.5)
                lit = QtGui.QColor.fromRgbF(c.redF() * (0.6 + 0.4 * k), c.greenF() * (0.6 + 0.4 * k),
                                            c.blueF() * (0.6 + 0.4 * k))
                p.setBrush(lit)
                p.drawEllipse(QtCore.QPointF(x, 6.2), 2.6, 3.4)
                p.setBrush(QtGui.QColor(60, 60, 60, 200))
                p.drawRect(QtCore.QRectF(x - 1.2, 2.0, 2.4, 1.6))
        finally:
            p.end()


class SnowCap(QtWidgets.QWidget):
    """A soft rim of snow on the top edge of its parent, *inset* (left, top, right) from it, with corners of
    *radius* (scaled by the theme's roundness)."""

    def __init__(self, parent: QtWidgets.QWidget, inset=(0, 0, 0), radius: float = 0.0):
        super().__init__(parent)
        self.setObjectName("SnowCap")
        self.setProperty("festive", "cap")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.inset = inset
        self.radius = radius

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            r = QtCore.QRectF(0, 0, self.width(), self.height() + 40)  # the edge's corners, not a closed box
            paint_snow_cap(p, r, th.radius(self.radius))
        finally:
            p.end()


class BeadStrip(QtWidgets.QWidget):
    """A band of Gawai beadwork (black, red, cream and yellow) along the bottom edge of its parent."""

    HEIGHT = 6

    def __init__(self, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.setObjectName("BeadStrip")
        self.setProperty("festive", "beads")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFixedHeight(self.HEIGHT)

    def paintEvent(self, e):
        from . import festive_art

        dpr = self.devicePixelRatioF() or 1.0
        key = (self.width(), self.height(), dpr)
        if getattr(self, "_key", None) != key:  # the beadwork is drawn once per size (and screen), then shown again
            self._key = key
            self._picture = QtGui.QPixmap.fromImage(festive_art.picture("beads", self.size(), dpr))
        p = QtGui.QPainter(self)
        try:
            p.drawPixmap(0, 0, self._picture)
        finally:
            p.end()


def follow(host: QtWidgets.QWidget) -> None:
    """Keep *host*'s festive overlays on its edges (call from its resizeEvent)."""
    children = host.findChildren(QtWidgets.QWidget, options=Qt.FindDirectChildrenOnly)
    lights = next((w.height() for w in children if w.property("festive") == "lights" and not w.isHidden()), 0)
    for w in children:
        kind = w.property("festive")
        if kind == "lights":
            w.setGeometry(0, host.height() - w.height(), host.width(), w.height())
        elif kind == "beads":  # above the lights when both show
            w.setGeometry(0, host.height() - lights - w.height(), host.width(), w.height())
        elif kind == "cap":
            left, top, right = w.inset
            w.setGeometry(left, top, max(0, host.width() - left - right), int(CAP_DEPTH + 4))
        else:
            continue
        w.raise_()


def _overlay(host, kind: str, on: bool, make):
    found = next((w for w in host.findChildren(QtWidgets.QWidget, options=Qt.FindDirectChildrenOnly)
                  if w.property("festive") == kind), None)
    if on and found is None:
        found = make()
    if found is not None:
        found.setVisible(on)
        if on:
            follow(host)
    return found


# ---------------------------------------------------------------------------------------------- the window
def frame_region(win: QtWidgets.QWidget) -> QtGui.QRegion:
    """The window minus the 3D view: where the snow behind the frame is repainted (never the view itself)."""
    region = QtGui.QRegion(win.rect())
    view = getattr(getattr(win, "plotter", None), "interactor", None)
    if view is not None and view.isVisible():
        region -= QtGui.QRegion(QtCore.QRect(view.mapTo(win, QtCore.QPoint(0, 0)), view.size()))
    return region


def paint_window(win: QtWidgets.QWidget, p: QtGui.QPainter) -> None:
    """The snow behind the window frame (from the window's paintEvent, after the colour backdrop)."""
    if th.active().snow:
        paint_snow(p, win.rect(), QtCore.QPoint(0, 0), win.size(), clock().time(),
                   th.qcolor(th.palette()["backdrop"]).lightness() > 128)


def paint_card(card: QtWidgets.QWidget, p: QtGui.QPainter, radius: float) -> None:
    """Snow on a panel card's glass and a snow cap on its top edge (after the glass, under the card's contents)."""
    t = th.active()
    if t.snow:
        win = card.window()
        paint_snow(p, card.rect(), card.mapTo(win, QtCore.QPoint(0, 0)), win.size(), clock().time(),
                   th.qcolor(th.palette()["backdrop"]).lightness() > 128)
    if t.snow_caps:
        paint_snow_cap(p, QtCore.QRectF(card.rect()), th.radius(radius))


def paint_dialog(dlg: QtWidgets.QWidget, p: QtGui.QPainter, sheet: QtCore.QRectF, radius: float) -> None:
    """Snow on a dialog's glass sheet and its cap (after the sheet, under the dialog's contents)."""
    t = th.active()
    if t.snow:
        p.save()
        path = QtGui.QPainterPath()
        path.addRoundedRect(sheet, th.radius(radius), th.radius(radius))
        p.setClipPath(path)
        paint_snow(p, dlg.rect(), QtCore.QPoint(0, 0), dlg.size(), clock().time(),
                   th.qcolor(th.palette()["backdrop"]).lightness() > 128)
        p.restore()
    if t.snow_caps:
        paint_snow_cap(p, sheet, th.radius(radius))


def relayout(win) -> None:
    """Put the festive stage back over the top band of *win* (after bars show, hide or change size)."""
    stage = getattr(win, "_festive_stage", None)
    if stage is not None and _alive(stage):
        stage.relayout()
        stage.relayout_soon()  # and again once the bars' queued shows and layouts have run


def _stage(win, top):
    """*win*'s festive stage, made once (None when the window has no 3D view to keep clear of)."""
    stage = getattr(win, "_festive_stage", None)
    if stage is not None and _alive(stage):
        return stage
    view = getattr(getattr(win, "plotter", None), "interactor", None)
    if view is None:
        return None
    from .festive_stage import FestiveStage

    rows = tuple(w for w in (getattr(win, "view_bar_widget", None), getattr(win, "view_bar", None)) if w is not None)
    stage = win._festive_stage = FestiveStage(win, top, rows, view)
    stage.hide()
    return stage


def _props(win):
    """*win*'s ground props in the status row, made once."""
    props = getattr(win, "_festive_props", None)
    if props is not None and _alive(props):
        return props
    if not hasattr(win, "statusBar"):
        return None
    from .festive_stage import GroundProps

    props = win._festive_props = GroundProps()
    win.statusBar().addPermanentWidget(props)
    return props


def retheme(win) -> None:
    """Show, hide and register the festive extras of the main window *win* for the active theme. Every piece is made
    once per window and re-used; no event filters (the stage follows through :func:`relayout` and its own paint)."""
    from .festive_stage import FLYERS, GROUND, HANGING

    t = th.active()
    c = clock()
    top = win.top_bar
    decor = getattr(t, "decor", "")
    _overlay(top, "lights", t.lights, lambda: LightsStrip(top))
    _overlay(top, "beads", decor == "gawai", lambda: BeadStrip(top))
    _overlay(top, "cap", t.snow_caps, lambda: SnowCap(top, (0, 0, 0), 0.0))
    cmd = getattr(win, "cmd_bar", None)
    if cmd is not None:
        _overlay(cmd, "cap", t.snow_caps, lambda: SnowCap(cmd, (8, 1, 8), 12.0))
    if hasattr(top, "set_star"):
        top.set_star(t.star)
    if hasattr(top, "set_moon"):
        top.set_moon(decor == "raya")
    if t.lights:
        c.register(top)
    else:
        c.unregister(top)
    cards = [d for d in getattr(win, "_panel_docks", lambda: [])()]
    if t.snow:
        c.register(win, lambda: frame_region(win), needs="snow")
        for d in cards:
            c.register(d, needs="snow")
    else:
        c.unregister(win)
        for d in cards:
            c.unregister(d)
    stage = _stage(win, top)
    if stage is not None:
        stage.set_theme(t)
        wanted = bool(HANGING.get(decor) or FLYERS.get(decor) or t.dragon)
        stage.setVisible(wanted)
        if wanted:
            c.register(stage, stage.dirty_region)
            seen = getattr(win, "_festive_seen", None)
            if t.dragon and (seen is None or seen[0] != t.name or not seen[1]):
                stage.start_dragon(c.time())
        else:
            c.unregister(stage)
        win._festive_seen = (t.name, bool(t.dragon))
    props = _props(win)
    if props is not None:
        props.set_decor(decor)
        if GROUND.get(decor) and props.moving():
            c.register(props)
        else:
            c.unregister(props)
    c.sync()
