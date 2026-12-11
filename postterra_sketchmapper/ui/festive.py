"""Festive extras a theme can turn on, for five festivals: Chinese New Year, Hari Raya, Gawai, Halloween and Christmas.

Christmas brings falling snow, a string of twinkling lights along the top bar, soft snow caps on the top edges of the
cards, the top bar and the command bar, and a gold star. A theme's ``decor`` dresses the window for its festival: the
:class:`~.festive_stage.FestiveStage` hangs lanterns or a ketupat in the free space of the top band, flies Halloween bats
through it and the Chinese New Year dragon over it (``dragon``); :class:`~.festive_stage.GroundProps` stand in the status
row; Gawai beads line the top bar and a gold moon and star sit before the app's name for Hari Raya. The pictures are
drawn in code (:mod:`.festive_art`, :mod:`.dragon`).

They dress the UI only: snow falls behind the window frame (top bar, rails, around the cards), on the panel cards'
glass and on dialogs, never on the 3D view, and nothing here ever makes the 3D view render. The Sakura theme's
cherry-blossom petals (``petals``) and the Autumn theme's maple leaves (``leaves``) fall the same way, and the
Halloween theme's ghosts (``ghosts``) fade in and out there. One :class:`FestiveClock` repaints only what moves (for
these, only where they were drawn and are drawn now: :func:`falling_moved`), at most 20 times a second, and only while
the theme has something that moves (:func:`wants_motion`), animations are on, the graphics quality moves them (High)
and the app is in front. Cards and dialogs join it for snow and petals
only.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th

FPS = 20
FLAKE_AREA = 9000  # one flake per this many square pixels
PETAL_AREA = 10000  # one cherry-blossom petal per this many square pixels (Sakura)
PETAL_TONES = ("#f7b6c8", "#f9c3d3", "#f4a6bd", "#f2b8cf")
PETAL_RIM = "#d9809d"  # a deeper pink edge, so petals show on a light backdrop as the snow's rim does
LEAF_AREA = 13500  # one maple leaf per this many square pixels (Autumn)
LEAF_TONES = ("#d9442b", "#ee7b22", "#f2b233", "#a8642a")  # red, orange, gold, brown
LEAF_RIM = "#7a3b14"
GHOST_AREA = 110000  # one ghost per this many square pixels (Halloween); most are hidden at any moment
GHOST_ALPHA = 0.8  # a ghost at its clearest: still see-through
SHY_R = 90.0  # a ghost this near the pointer fades away
RISE_AREA = 18000  # one rising pelita light per this many square pixels (Hari Raya)
FEATHER_AREA = 22000  # one hornbill feather per this many square pixels (Gawai)
FEATHER_TONES = ("#f6f2ea", "#221c1a", "#ece4d4")  # white with a black band, black with a white tip, cream black-tipped
FALLING = ("snow", "petals", "leaves", "ghosts", "rising_lights", "feathers")  # the switches whose things move over the window frame, cards and
# dialogs (and repaint them)
BULBS = ("#e5484d", "#30a46c", "#ffc53d", "#4ea8ff")
BULB_STEP = 34
CAP_DEPTH = 7.0
WIND_MAX = 60.0  # the gentle wind drifts everything at most this far sideways (pixels), back and forth
SWIRL_R = 70.0  # the pointer pushes falling things within this many pixels of it
SWIRL_PUSH = 26.0  # ... at most this far, partly sideways, so they swirl round it
GUST_S, GUST_PX = 1.6, 90.0  # a gust carries everything this far sideways over this many seconds, then settles
FLURRY_S, FLURRY_EXTRA = 2.2, 1.2  # a snow flurry: up to this much more snow, in and out again over FLURRY_S
NEAR_EVERY = 14  # one big soft flake near you per this many flakes
CHASE_S = 2.0  # a run of light along the Christmas string lasts this long
SHIMMER_S = 1.6  # a gleam along the Gawai beads lasts this long

_flake_cache: dict = {}
_near_cache: dict = {}
_gusts: list = []  # (start, strength) of the gusts not yet folded into _gust_base
_gust_base = 0.0  # how far the gusts that have blown out left everything
_flurry_t0: float | None = None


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
        out.append((x, y, radius, 0.4 + 0.55 * (radius - 1.2) / 2.0))  # the small ones further off are fainter
    if len(_flake_cache) > 8:
        _flake_cache.clear()
    _flake_cache[key] = out
    return out


def near_flakes(width: int, height: int, t: float) -> list[tuple[float, float, float, float]]:
    """A few big soft flakes close to you over a *width* x *height* window at time *t*: (x, y, radius, alpha) each,
    as :func:`flakes`; bigger, faster and more see-through than the rest."""
    key = (int(width), int(height), round(t, 4))
    got = _near_cache.get(key)
    if got is not None:
        return got
    n = max(4, int(width * height / FLAKE_AREA) // NEAR_EVERY)
    rng = random.Random(20261226)
    out = []
    span = height + 16
    for _ in range(n):
        x0, y0 = rng.random() * width, rng.random() * span
        speed = 46.0 + rng.random() * 16.0
        radius = 4.0 + rng.random() * 1.5
        amp = 10.0 + rng.random() * 8.0
        period = 3.5 + rng.random() * 3.0
        phase = rng.random() * math.tau
        x = (x0 + amp * math.sin(math.tau * t / period + phase)) % max(1, width)
        y = (y0 + speed * t) % span - 8.0
        out.append((x, y, radius, 0.32 + 0.18 * rng.random()))
    if len(_near_cache) > 8:
        _near_cache.clear()
    _near_cache[key] = out
    return out


# ---------------------------------------------------------------------------------------------- wind, gusts, pointer
def wind_x(t: float) -> float:
    """How far (pixels) the gentle wind has drifted everything sideways at time *t*: smooth, back and forth, changing
    now and then, never more than :data:`WIND_MAX`."""
    return 30.0 * math.sin(t / 9.0) + 18.0 * math.sin(t / 4.1 + 1.3) + 9.0 * math.sin(t / 2.3 + 0.4)


def gust(now: float, strength: float = 1.0) -> None:
    """A gust starting at clock time *now*: everything falling is carried :data:`GUST_PX` x *strength* sideways
    (negative: to the left) over :data:`GUST_S`, lifting a little on the way."""
    global _gust_base
    keep = []
    for t0, k in _gusts:
        if t0 + GUST_S <= now:
            _gust_base += k * GUST_PX  # blown out: where it left everything stays
        else:
            keep.append((t0, k))
    _gusts[:] = keep + [(float(now), float(strength))]


def gust_offset(t: float) -> tuple[float, float]:
    """How far (dx, dy) the gusts have carried everything at time *t*."""
    dx, dy = _gust_base, 0.0
    for t0, k in _gusts:
        f = (t - t0) / GUST_S
        if f <= 0.0:
            continue
        if f >= 1.0:
            dx += k * GUST_PX
            continue
        dx += k * GUST_PX * f * f * (3.0 - 2.0 * f)
        dy -= abs(k) * 14.0 * math.sin(math.pi * f)
    return dx, dy


def flurry(now: float) -> None:
    """A snow flurry from clock time *now*: more snow for :data:`FLURRY_S`, fading in and out."""
    global _flurry_t0
    _flurry_t0 = float(now)


def flurry_k(t: float) -> float:
    """How strong the flurry is at time *t*: 0 (none) .. 1."""
    if _flurry_t0 is None:
        return 0.0
    f = (t - _flurry_t0) / FLURRY_S
    return math.sin(math.pi * f) if 0.0 < f < 1.0 else 0.0


def push(x: float, y: float, px: float, py: float) -> tuple[float, float]:
    """How far the pointer at (px, py) pushes something falling at (x, y): away from it and partly round it, most
    near it, nothing from :data:`SWIRL_R` on."""
    dx, dy = x - px, y - py
    d = math.hypot(dx, dy)
    if d >= SWIRL_R:
        return 0.0, 0.0
    if d < 1e-6:
        dx, dy, d = 0.0, -1.0, 1.0
    k = SWIRL_PUSH * (1.0 - d / SWIRL_R) ** 2
    ux, uy = dx / d, dy / d
    c, s_ = 0.82, 0.57  # 35 degrees round
    return k * (ux * c - uy * s_), k * (ux * s_ + uy * c)


def _drift(t: float) -> tuple[float, float]:
    """The wind's and the gusts' (dx, dy) at time *t*, for those nearest you (the further off move less)."""
    gx, gy = gust_offset(t)
    return wind_x(t) + gx, gy


def _moved(x: float, y: float, depth: float, width: int, drift, pointer) -> tuple[float, float]:
    """(x, y) of something falling *depth* (0 far .. 1 near) away, drifted and pushed aside by the pointer."""
    par = 0.55 + 0.45 * depth
    x = (x + drift[0] * par) % max(1, width)
    y += drift[1] * par
    if pointer is not None:
        dx, dy = push(x, y, pointer.x(), pointer.y())
        x, y = x + dx, y + dy
    return x, y


def paint_snow(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
               light: bool, pointer: QtCore.QPointF | None = None) -> None:
    """Draw the flakes that fall inside *area* (in *p*'s coordinates). *origin* is where *p*'s (0, 0) lies in the
    window, so every part of the window shows the same snowfall; *window* is the window's size; *pointer* (window
    coordinates) pushes the flakes near it aside. The wind, gusts and a flurry move them too."""
    ox, oy = origin.x(), origin.y()
    w, h = window.width(), window.height()
    left, top, right, bottom = area.left() - 7, area.top() - 7, area.right() + 7, area.bottom() + 7
    drift = _drift(t)
    base = flakes(w, h, t)
    k = flurry_k(t)
    extra = flakes(w, h, t, 1.0 + FLURRY_EXTRA)[len(base):] if k > 0.0 else []
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    rim = QtGui.QColor("#9fb3c8")
    for fade, items in ((1.0, base), (k, extra)):
        for x, y, r, a in items:
            x, y = _moved(x, y, (r - 1.2) / 2.0, w, drift, pointer)
            x, y = x - ox, y - oy
            if not (left <= x <= right and top <= y <= bottom):
                continue
            a *= fade
            c = QtGui.QColor(255, 255, 255, int(255 * a))
            if light:
                rim.setAlpha(int(150 * a))
                p.setPen(QtGui.QPen(rim, 0.8))
            else:
                p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawEllipse(QtCore.QPointF(x, y), r, r)
    p.setPen(Qt.NoPen)
    for x, y, r, a in near_flakes(w, h, t):  # the big soft ones near you, last: in front
        x, y = _moved(x, y, 1.4, w, drift, pointer)
        x, y = x - ox, y - oy
        if not (left <= x <= right and top <= y <= bottom):
            continue
        g = QtGui.QRadialGradient(QtCore.QPointF(x, y), r)
        core = QtGui.QColor(255, 255, 255, int(255 * a)) if not light else QtGui.QColor(214, 226, 240, int(255 * a))
        g.setColorAt(0.0, core)
        g.setColorAt(0.55, QtGui.QColor(core.red(), core.green(), core.blue(), int(170 * a)))
        g.setColorAt(1.0, QtGui.QColor(core.red(), core.green(), core.blue(), 0))
        p.setBrush(QtGui.QBrush(g))
        p.drawEllipse(QtCore.QPointF(x, y), r, r)
    p.restore()


# ---------------------------------------------------------------------------------------------- petals (Sakura)
_petal_cache: dict = {}
_petal_path: QtGui.QPainterPath | None = None


def petals(width: int, height: int, t: float, density: float = 1.0) -> list[tuple]:
    """The cherry-blossom petals over a *width* x *height* window at time *t* (seconds): (x, y, size, angle in
    degrees, flutter 0.45..1 (how much of its width faces you), tone index) each. The same arguments always give the
    same list; each drifts down slower than snow, sways wider and turns as it falls."""
    key = (int(width), int(height), round(t, 4), density)
    got = _petal_cache.get(key)
    if got is not None:
        return got
    n = int(width * height / PETAL_AREA * density)
    rng = random.Random(20260401)
    out = []
    span = height + 14
    for _ in range(n):
        x0, y0 = rng.random() * width, rng.random() * span
        speed = 14.0 + rng.random() * 14.0
        size = 7.0 + rng.random() * 4.5
        amp = 10.0 + rng.random() * 16.0
        period = 3.0 + rng.random() * 3.0
        phase = rng.random() * math.tau
        spin = (40.0 + rng.random() * 80.0) * (1 if rng.random() < 0.5 else -1)
        angle0 = rng.random() * 360.0
        tone = rng.randrange(len(PETAL_TONES))
        x = (x0 + amp * math.sin(math.tau * t / period + phase)) % max(1, width)
        y = (y0 + speed * t) % span - 7.0
        flutter = 0.45 + 0.55 * abs(math.cos(math.tau * t / (period * 0.7) + phase))
        out.append((x, y, size, (angle0 + spin * t) % 360.0, flutter, tone))
    if len(_petal_cache) > 8:
        _petal_cache.clear()
    _petal_cache[key] = out
    return out


def _petal_shape() -> QtGui.QPainterPath:
    """One petal, 2 units long and about 1.5 wide round (0, 0), with the small notch at its tip."""
    global _petal_path
    if _petal_path is None:
        path = QtGui.QPainterPath(QtCore.QPointF(0.0, -1.0))
        path.cubicTo(QtCore.QPointF(0.8, -0.8), QtCore.QPointF(0.75, 0.55), QtCore.QPointF(0.16, 1.0))
        path.lineTo(QtCore.QPointF(0.0, 0.8))
        path.lineTo(QtCore.QPointF(-0.16, 1.0))
        path.cubicTo(QtCore.QPointF(-0.75, 0.55), QtCore.QPointF(-0.8, -0.8), QtCore.QPointF(0.0, -1.0))
        _petal_path = path
    return _petal_path


def paint_petals(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
                 light: bool, pointer: QtCore.QPointF | None = None) -> None:
    """Draw the petals that fall inside *area* (in *p*'s coordinates), as :func:`paint_snow` draws the flakes: one
    petal fall for the whole window, *origin* being where *p*'s (0, 0) lies in it."""
    _paint_shapes(p, area, origin, petals(window.width(), window.height(), t), _petal_shape(), PETAL_TONES,
                  PETAL_RIM, light, window.width(), _drift(t), pointer, (7.0, 4.5))


def _paint_shapes(p, area, origin, items, shape, tone_names, rim_name, light, width, drift, pointer, sizes) -> None:
    """Draw falling *items* (x, y, size, angle, flutter, tone) as *shape* inside *area*, with a rim on light
    backdrops; drifted by the wind and gusts (the bigger, nearer ones more; *sizes* = smallest size, size range)
    and pushed aside by the *pointer*."""
    ox, oy = origin.x(), origin.y()
    lo, span = sizes
    reach = 0.6 * max((it[2] for it in items), default=0.0) + 1.0  # the largest one's half-length, and a pixel
    left, top, right, bottom = area.left() - reach, area.top() - reach, area.right() + reach, area.bottom() + reach
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    rim = QtGui.QColor(rim_name)
    rim.setAlpha(170)
    pen = QtGui.QPen(rim, 0.7)
    pen.setCosmetic(True)  # the rim keeps its width however the shape is scaled
    p.setPen(pen if light else Qt.NoPen)
    tones = [QtGui.QColor(c) for c in tone_names]
    for c in tones:
        c.setAlpha(225)
    for x, y, size, angle, flutter, tone in items:
        x, y = _moved(x, y, (size - lo) / span, width, drift, pointer)
        x, y = x - ox, y - oy
        if not (left <= x <= right and top <= y <= bottom):
            continue
        p.save()
        p.translate(x, y)
        p.rotate(angle)
        p.scale(0.5 * size * flutter, 0.5 * size)
        p.setBrush(tones[tone])
        p.drawPath(shape)
        p.restore()
    p.restore()


# ---------------------------------------------------------------------------------------------- leaves (Autumn)
_leaf_cache: dict = {}


def leaves(width: int, height: int, t: float, density: float = 1.0) -> list[tuple]:
    """The maple leaves over a *width* x *height* window at time *t* (seconds), as :func:`petals` gives the petals:
    (x, y, size, angle in degrees, flutter 0.3..1, tone index into :data:`LEAF_TONES`). They tumble: they turn
    faster than petals and flip over as they fall."""
    key = (int(width), int(height), round(t, 4), density)
    got = _leaf_cache.get(key)
    if got is not None:
        return got
    n = int(width * height / LEAF_AREA * density)
    rng = random.Random(20261101)
    out = []
    span = height + 18
    for i in range(n):
        x0, y0 = rng.random() * width, rng.random() * span
        speed = 16.0 + rng.random() * 16.0
        size = 11.0 + rng.random() * 5.0
        amp = 12.0 + rng.random() * 18.0
        period = 2.6 + rng.random() * 3.0
        phase = rng.random() * math.tau
        spin = (60.0 + rng.random() * 110.0) * (1 if rng.random() < 0.5 else -1)
        angle0 = rng.random() * 360.0
        tone = i % len(LEAF_TONES)
        x = (x0 + amp * math.sin(math.tau * t / period + phase)) % max(1, width)
        y = (y0 + speed * t) % span - 9.0
        flutter = 0.3 + 0.7 * abs(math.cos(math.tau * t / (period * 0.55) + phase))
        out.append((x, y, size, (angle0 + spin * t) % 360.0, flutter, tone))
    if len(_leaf_cache) > 8:
        _leaf_cache.clear()
    _leaf_cache[key] = out
    return out


def _leaf_shape() -> QtGui.QPainterPath:
    """A maple leaf about 2 units across round (0, 0) (drawn in :mod:`.festive_art`)."""
    from . import festive_art

    return festive_art.maple_leaf()


def paint_leaves(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
                 light: bool, pointer: QtCore.QPointF | None = None) -> None:
    """Draw the leaves that fall inside *area* (in *p*'s coordinates), as :func:`paint_petals` draws the petals."""
    _paint_shapes(p, area, origin, leaves(window.width(), window.height(), t), _leaf_shape(), LEAF_TONES, LEAF_RIM,
                  light, window.width(), _drift(t), pointer, (11.0, 5.0))


# ---------------------------------------------------------------------------------------------- ghosts (Halloween)
_ghost_cache: dict = {}
_ghost_path: QtGui.QPainterPath | None = None


def _ease(f: float) -> float:
    f = min(1.0, max(0.0, f))
    return f * f * (3.0 - 2.0 * f)


def ghosts(width: int, height: int, t: float) -> list[tuple[float, float, float, float, float]]:
    """The ghosts over a *width* x *height* window at time *t*: (x, y, size, alpha, tilt in degrees) each, alpha 0 for
    those hidden just now. Each keeps its own round: it fades in somewhere, drifts slowly up and sideways, fades out,
    stays away a while and then turns up somewhere else."""
    key = (int(width), int(height), round(t, 4))
    got = _ghost_cache.get(key)
    if got is not None:
        return got
    n = max(3, int(width * height / GHOST_AREA))
    rng = random.Random(20261031)
    out = []
    for i in range(n):
        period = 9.0 + rng.random() * 6.0
        offset = rng.random() * period
        size = 26.0 + rng.random() * 12.0
        rise = 5.0 + rng.random() * 7.0
        sway = 8.0 + rng.random() * 12.0
        wob = rng.random() * math.tau
        k, u = divmod(t + offset, period)
        where = random.Random(i * 7919 + int(k) * 104729 + 31)  # each round its own place
        x0, y0 = where.random() * width, 20.0 + where.random() * max(1.0, height - 20.0)
        f = u / period
        if f < 0.18:
            a = _ease(f / 0.18)  # fading in
        elif f < 0.52:
            a = 1.0
        elif f < 0.7:
            a = _ease((0.7 - f) / 0.18)  # fading out
        else:
            a = 0.0  # away
        out.append(((x0 + sway * math.sin(u * 0.9 + wob)) % max(1, width), y0 - rise * u, size, GHOST_ALPHA * a,
                    7.0 * math.sin(u * 1.3 + wob)))
    if len(_ghost_cache) > 8:
        _ghost_cache.clear()
    _ghost_cache[key] = out
    return out


def shy(alpha: float, x: float, y: float, pointer) -> float:
    """A ghost's *alpha* at (x, y) with the pointer at *pointer* (None: nowhere): it fades away as the pointer
    comes near."""
    if pointer is None:
        return alpha
    d = math.hypot(x - pointer.x(), y - pointer.y())
    return alpha if d >= SHY_R else alpha * max(0.12, (d / SHY_R) ** 1.5)


def _ghost_shape() -> QtGui.QPainterPath:
    """A sheet ghost 2 units tall round (0, 0): a round head and a scalloped hem."""
    global _ghost_path
    if _ghost_path is None:
        P = QtCore.QPointF
        path = QtGui.QPainterPath(P(-0.72, 0.85))
        path.lineTo(P(-0.72, -0.25))
        path.arcTo(QtCore.QRectF(-0.72, -1.0, 1.44, 1.44), 180.0, -180.0)
        path.lineTo(P(0.72, 0.85))
        for x0 in (0.72, 0.24, -0.24):
            path.quadTo(P(x0 - 0.24, 1.18), P(x0 - 0.48, 0.85))
        path.closeSubpath()
        _ghost_path = path
    return _ghost_path


def paint_ghosts(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
                 light: bool, pointer: QtCore.QPointF | None = None) -> None:
    """Draw the ghosts showing inside *area* (in *p*'s coordinates), as :func:`paint_snow` draws the flakes; those
    near the *pointer* (window coordinates) fade away."""
    ox, oy = origin.x(), origin.y()
    m = 30  # the biggest ghost's glow reaches this far from its middle
    left, top, right, bottom = area.left() - m, area.top() - m, area.right() + m, area.bottom() + m
    shape = _ghost_shape()
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    for x, y, size, a, tilt in ghosts(window.width(), window.height(), t):
        if a <= 0.0:
            continue
        a = shy(a, x, y, pointer)
        x, y = x - ox, y - oy
        if not (left <= x <= right and top <= y <= bottom):
            continue
        p.save()
        p.translate(x, y)
        p.rotate(tilt)
        p.scale(size / 2.0, size / 2.0)
        g = QtGui.QLinearGradient(0, -1, 0, 1)
        g.setColorAt(0.0, QtGui.QColor(250, 249, 255, int(255 * a)))
        g.setColorAt(1.0, QtGui.QColor(214, 206, 236, int(235 * a)))
        if light:
            pen = QtGui.QPen(QtGui.QColor(120, 105, 150, int(170 * a)), 0.8)
            pen.setCosmetic(True)
            p.setPen(pen)
        else:  # a faint glow round it in the dark
            halo = QtGui.QRadialGradient(QtCore.QPointF(0.0, -0.1), 1.5)
            halo.setColorAt(0.0, QtGui.QColor(220, 214, 255, int(70 * a)))
            halo.setColorAt(1.0, QtGui.QColor(220, 214, 255, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QBrush(halo))
            p.drawEllipse(QtCore.QPointF(0.0, -0.1), 1.5, 1.5)
        p.setBrush(QtGui.QBrush(g))
        p.drawPath(shape)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(43, 31, 54, int(255 * a)))
        for ex in (-0.26, 0.26):
            p.drawEllipse(QtCore.QPointF(ex, -0.32), 0.12, 0.17)
        p.drawEllipse(QtCore.QPointF(0.0, 0.02), 0.1, 0.13)
        p.restore()
    p.restore()


# ---------------------------------------------------------------------------------------------- rising lights (Raya)
_rise_cache: dict = {}


def rising_lights(width: int, height: int, t: float) -> list[tuple[float, float, float, float]]:
    """The little pelita lights over a *width* x *height* window at time *t*: (x, y, radius, alpha) each. They drift
    slowly up, wobbling sideways and flickering, fading in just above the bottom edge and out before the top."""
    key = (int(width), int(height), round(t, 4))
    got = _rise_cache.get(key)
    if got is not None:
        return got
    n = max(6, int(width * height / RISE_AREA))
    rng = random.Random(20270310)
    out = []
    span = height + 20
    for _ in range(n):
        x0, y0 = rng.random() * width, rng.random() * span
        speed = 10.0 + rng.random() * 14.0
        radius = 1.6 + rng.random() * 1.6
        amp = 8.0 + rng.random() * 8.0
        period = 3.0 + rng.random() * 3.0
        phase = rng.random() * math.tau
        flick = 3.0 + rng.random() * 4.0
        u = ((y0 + speed * t) % span) / span  # 0 just below the bottom .. 1 just above the top
        x = (x0 + amp * math.sin(math.tau * t / period + phase)) % max(1, width)
        y = height + 10.0 - u * span
        envelope = _ease(u / 0.15) * _ease((1.0 - u) / 0.25)
        alpha = envelope * (0.75 + 0.25 * math.sin(flick * t + phase))
        out.append((x, y, radius, alpha))
    if len(_rise_cache) > 8:
        _rise_cache.clear()
    _rise_cache[key] = out
    return out


def paint_rising_lights(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
                        light: bool, pointer: QtCore.QPointF | None = None) -> None:
    """Draw the rising lights showing inside *area* (in *p*'s coordinates), as :func:`paint_snow` draws the flakes:
    a warm glow round a bright core (deeper amber on light backdrops, so they show there too)."""
    ox, oy = origin.x(), origin.y()
    m = 12  # the biggest glow's reach
    left, top, right, bottom = area.left() - m, area.top() - m, area.right() + m, area.bottom() + m
    halo_rgb = (230, 140, 30) if light else (255, 196, 90)
    core_rgb = (232, 150, 42) if light else (255, 238, 176)
    drift = _drift(t)
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    for x, y, r, a in rising_lights(window.width(), window.height(), t):
        if a <= 0.02:
            continue
        x, y = _moved(x, y, (r - 1.6) / 1.6, window.width(), drift, pointer)
        x, y = x - ox, y - oy
        if not (left <= x <= right and top <= y <= bottom):
            continue
        c = QtCore.QPointF(x, y)
        g = QtGui.QRadialGradient(c, r * 3.2)
        g.setColorAt(0.0, QtGui.QColor(*halo_rgb, int(120 * a)))
        g.setColorAt(1.0, QtGui.QColor(*halo_rgb, 0))
        p.setBrush(QtGui.QBrush(g))
        p.drawEllipse(c, r * 3.2, r * 3.2)
        p.setBrush(QtGui.QColor(*core_rgb, int(255 * a)))
        p.drawEllipse(c, r, r)
    p.restore()


# ---------------------------------------------------------------------------------------------- feathers (Gawai)
_feather_cache: dict = {}
_feather_path: QtGui.QPainterPath | None = None


def feathers(width: int, height: int, t: float) -> list[tuple[float, float, float, float, int]]:
    """The hornbill feathers over a *width* x *height* window at time *t*: (x, y, size, angle in degrees, tone index
    into :data:`FEATHER_TONES`) each. They drift down slowly, rocking from side to side like a pendulum as they go."""
    key = (int(width), int(height), round(t, 4))
    got = _feather_cache.get(key)
    if got is not None:
        return got
    n = max(6, int(width * height / FEATHER_AREA))
    rng = random.Random(20270601)
    out = []
    span = height + 24
    for i in range(n):
        x0, y0 = rng.random() * width, rng.random() * span
        speed = 12.0 + rng.random() * 10.0
        size = 14.0 + rng.random() * 8.0
        amp = 18.0 + rng.random() * 12.0
        period = 3.0 + rng.random() * 2.0
        phase = rng.random() * math.tau
        swing = math.sin(math.tau * t / period + phase)
        x = (x0 + amp * swing) % max(1, width)
        y = (y0 + speed * t) % span - 12.0
        out.append((x, y, size, 35.0 * swing, i % len(FEATHER_TONES)))
    if len(_feather_cache) > 8:
        _feather_cache.clear()
    _feather_cache[key] = out
    return out


def _feather_shape() -> QtGui.QPainterPath:
    """One feather's vane, 2 units long round (0, 0): the tip at the top, the quill end at the bottom."""
    global _feather_path
    if _feather_path is None:
        P = QtCore.QPointF
        path = QtGui.QPainterPath(P(0.0, 0.9))
        path.cubicTo(P(0.52, 0.6), P(0.5, -0.5), P(0.05, -1.0))
        path.cubicTo(P(-0.36, -0.68), P(-0.44, 0.52), P(0.0, 0.9))
        _feather_path = path
    return _feather_path


def paint_feathers(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize, t: float,
                   light: bool, pointer: QtCore.QPointF | None = None) -> None:
    """Draw the feathers showing inside *area* (in *p*'s coordinates), as :func:`paint_snow` draws the flakes: white
    ones banded or tipped black, black ones tipped white, each with its quill; edged where the backdrop is close to
    their colour."""
    ox, oy = origin.x(), origin.y()
    m = 16
    left, top, right, bottom = area.left() - m, area.top() - m, area.right() + m, area.bottom() + m
    shape = _feather_shape()
    tones = [QtGui.QColor(c) for c in FEATHER_TONES]
    black, white = QtGui.QColor("#221c1a"), QtGui.QColor("#f6f2ea")
    dark_rim = QtGui.QPen(QtGui.QColor(120, 108, 96, 190), 0.8)
    light_rim = QtGui.QPen(QtGui.QColor(225, 214, 198, 170), 0.8)
    for pen in (dark_rim, light_rim):
        pen.setCosmetic(True)
    drift = _drift(t)
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    for x, y, size, angle, tone in feathers(window.width(), window.height(), t):
        x, y = _moved(x, y, (size - 14.0) / 8.0, window.width(), drift, pointer)
        x, y = x - ox, y - oy
        if not (left <= x <= right and top <= y <= bottom):
            continue
        p.save()
        p.translate(x, y)
        p.rotate(angle)
        p.scale(size / 2.0, size / 2.0)
        dark = tone == 1
        p.setPen(Qt.NoPen)
        p.setBrush(tones[tone])
        p.drawPath(shape)
        p.save()
        p.setClipPath(shape, Qt.IntersectClip)
        if tone == 0:
            p.fillRect(QtCore.QRectF(-1, -0.2, 2, 0.34), black)  # the black band across a tail feather
        elif tone == 1:
            p.fillRect(QtCore.QRectF(-1, -1.1, 2, 0.42), white)  # a white tip
        else:
            p.fillRect(QtCore.QRectF(-1, -1.1, 2, 0.4), black)  # a black tip
        p.restore()
        rim = (dark_rim if light and not dark else light_rim if not light and dark else None)
        if rim is not None:
            p.setPen(rim)
            p.setBrush(Qt.NoBrush)
            p.drawPath(shape)
        quill = QtGui.QPen(QtGui.QColor("#8a7c6c") if not dark else QtGui.QColor("#6b5d52"), 0.9)
        quill.setCosmetic(True)
        p.setPen(quill)
        p.drawLine(QtCore.QPointF(0.0, 1.15), QtCore.QPointF(0.02, -0.85))
        p.restore()
    p.restore()


def paint_falling(p: QtGui.QPainter, area: QtCore.QRect, origin: QtCore.QPoint, window: QtCore.QSize,
                  pointer: QtCore.QPointF | None = None) -> None:
    """The snow, petals and leaves the active theme has, falling inside *area* now (see :func:`paint_snow`), pushed
    aside round *pointer* (window coordinates; None: no pointer)."""
    theme = th.active()
    if not any(getattr(theme, n, False) for n in FALLING):
        return
    light = th.qcolor(th.palette()["backdrop"]).lightness() > 128
    now = clock().frame_time()  # the same frame for every part repainted until the next tick
    if getattr(theme, "ghosts", False):  # behind what falls
        paint_ghosts(p, area, origin, window, now, light, pointer)
    if theme.snow:
        paint_snow(p, area, origin, window, now, light, pointer)
    if getattr(theme, "petals", False):
        paint_petals(p, area, origin, window, now, light, pointer)
    if getattr(theme, "leaves", False):
        paint_leaves(p, area, origin, window, now, light, pointer)
    if getattr(theme, "rising_lights", False):
        paint_rising_lights(p, area, origin, window, now, light, pointer)
    if getattr(theme, "feathers", False):
        paint_feathers(p, area, origin, window, now, light, pointer)


MASK_SCALE = 4  # the falling things' footprint is drawn at a quarter of the window's size: 4 px cells


def _fall_footprint(win: QtWidgets.QWidget) -> QtGui.QRegion:
    """Where :func:`paint_falling` draws in *win* at the clock's frame (window coordinates), a cell wider all round:
    drawn by the painters themselves at a quarter of the size, so it always matches what they draw (wind, gusts,
    flurries, the pointer's push)."""
    s = MASK_SCALE
    w, h = math.ceil(win.width() / s) + 2, math.ceil(win.height() / s) + 2
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QtGui.QPainter(img)
    p.translate(1, 1)  # a cell of room for what hangs just over the window's top and left edges
    p.scale(1 / s, 1 / s)
    paint_falling(p, win.rect(), QtCore.QPoint(0, 0), win.size(), pointer_in(win))
    p.end()
    drawn = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w, 3] > 0
    grown = drawn.copy()  # and a cell round each: what the smoothed edges reach
    grown[1:] |= drawn[:-1]
    grown[:-1] |= drawn[1:]
    wide = grown.copy()
    wide[:, 1:] |= grown[:, :-1]
    wide[:, :-1] |= grown[:, 1:]
    bits = np.packbits(wide, axis=1, bitorder="little")
    mask = QtGui.QBitmap.fromData(QtCore.QSize(w, h), bits.tobytes(), QtGui.QImage.Format_MonoLSB)
    return QtGui.QTransform(s, 0, 0, s, -s, -s).map(QtGui.QRegion(mask))


def falling_moved(w: QtWidgets.QWidget, within: QtGui.QRegion | None = None) -> QtGui.QRegion:
    """Where *w*'s falling things were drawn at the frame before and are drawn now (in *w*'s coordinates, inside
    *within*, all of *w* by default): all a tick needs to repaint of it, a few hundredths of it, not the whole."""
    within = QtGui.QRegion(w.rect()) if within is None else within
    win = w if w.isWindow() else w.window()
    moved = clock()._moved(win)
    if w is not win:
        o = w.mapTo(win, QtCore.QPoint(0, 0))
        moved = moved.translated(-o.x(), -o.y())
    return moved.intersected(within)


_cap_cache: dict = {}


def paint_snow_cap(p: QtGui.QPainter, rect: QtCore.QRectF, radius: float) -> None:
    """A soft white rim of snow lying along the top edge of *rect* (a card or bar with corners of *radius*): drawn once
    for a place, size and screen, then shown again as it is."""
    dev = p.device()
    dpr = dev.devicePixelRatioF() if dev is not None else 1.0
    key = (rect.x(), rect.y(), rect.width(), rect.height(), float(radius), dpr)
    got = _cap_cache.get(key)
    if got is None:
        x0, y0 = math.floor(rect.left() * dpr) - 2, math.floor(rect.top() * dpr) - 4  # whole screen pixels
        w = math.ceil(rect.right() * dpr) + 2 - x0
        h = math.ceil((rect.top() + CAP_DEPTH + 6) * dpr) - y0  # down past the wave's lowest point and its line
        img = QtGui.QImage(max(1, w), max(1, h), QtGui.QImage.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(0)
        q = QtGui.QPainter(img)
        q.translate(-x0 / dpr, -y0 / dpr)
        _draw_snow_cap(q, rect, radius)
        q.end()
        if len(_cap_cache) > 32:
            _cap_cache.clear()
        got = _cap_cache[key] = (QtCore.QPointF(x0 / dpr, y0 / dpr), QtGui.QPixmap.fromImage(img))
    p.drawPixmap(*got)


def _draw_snow_cap(p: QtGui.QPainter, rect: QtCore.QRectF, radius: float) -> None:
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
def reacts() -> bool:
    """The festive decorations answer the pointer and clicks only while animations are on (and graphics not Low);
    otherwise clicks fall through to what lies under them, as without the decorations."""
    from . import graphics

    return bool(motion.enabled() and graphics.current().animations)


def celebrate(win, now: float, big: bool = False) -> None:
    """The festival's effects across the main window *win*, from clock time *now* (a click on a prop; *big*: the
    theme coming on): every hanging item swings and bursts, the bats fly, the lights run a chase, the beads gleam, a
    gust carries the petals or leaves, the snow comes thicker for a moment, the props wobble."""
    if not reacts():
        return
    t = th.active()
    stage = getattr(win, "_festive_stage", None)
    if stage is not None and _alive(stage) and stage.isVisible():
        stage.celebrate(now, big)
    top = getattr(win, "top_bar", None)
    if top is not None:
        for w in top.findChildren(LightsStrip, options=Qt.FindDirectChildrenOnly):
            if not w.isHidden():
                w.chase(now)
        for w in top.findChildren(BeadStrip, options=Qt.FindDirectChildrenOnly):
            if not w.isHidden():
                w.shimmer(now)
    if getattr(t, "petals", False) or getattr(t, "leaves", False):
        gust(now, 1.0)
    if t.snow:
        flurry(now)
    props = getattr(win, "_festive_props", None)
    if props is not None and _alive(props) and props.isVisible():
        props.celebrate(now)
    clock().sync()


def wants_motion(t) -> bool:
    """The theme *t* has something the clock moves: snow, lights, festive decorations or the dragon."""
    return bool(any(getattr(t, n, False) for n in FALLING) or t.lights or getattr(t, "decor", "")
                or getattr(t, "dragon", False))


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
        self._frame = 0.0  # the time of the last frame drawn: still while the clock is stopped
        self._pointer: QtCore.QPoint | None = None  # the pointer (global) at the last frame; None while stopped
        self._drawn: dict = {}  # window -> (frame, where its falling things are drawn then, and the frame before)

    def time(self) -> float:
        return time.perf_counter() - self._t0

    def frame_time(self) -> float:
        """The time of the frame being drawn: it moves on only when the clock ticks, so a part of a window that
        repaints in between (a hovered button) draws the same snow and petals as the rest of it, and a tick repaints
        only where they moved (:func:`falling_moved`)."""
        return self._frame

    def pointer(self) -> QtCore.QPoint | None:
        """Where the pointer was (screen coordinates) when the frame being drawn began; None while the clock is
        stopped, so nothing reacts to it then."""
        return self._pointer

    def running(self) -> bool:
        return self._timer.isActive()

    def _moved(self, win: QtWidgets.QWidget) -> QtGui.QRegion:
        """Where *win*'s falling things were drawn at the frame before and are drawn at this one (window coordinates;
        all of it the first time, when what is on screen is not known). Worked out once a frame per window."""
        got = self._drawn.get(win)
        if got is None or got[0] != self._frame:
            now = _fall_footprint(win)
            got = self._drawn[win] = (self._frame, now, QtGui.QRegion(win.rect()) if got is None else got[1])
        return got[1].united(got[2])

    def register(self, w: QtWidgets.QWidget, region=None, needs: str | tuple | None = None) -> None:
        """Repaint *w* (only *region()* of it, when given) on every tick; with *needs* ("snow", or a tuple such as
        :data:`FALLING`), only while the theme has that switch (one of them) on. A widget that joins for falling things
        only and gives no region repaints only where they moved."""
        if region is None and needs and set((needs,) if isinstance(needs, str) else needs) <= set(FALLING):
            region = lambda: falling_moved(w)  # noqa: E731
        self._widgets[w] = region
        if needs:
            self._needs[w] = needs
        else:
            self._needs.pop(w, None)

    def unregister(self, w: QtWidgets.QWidget) -> None:
        self._widgets.pop(w, None)
        self._drawn.pop(w, None)
        self._needs.pop(w, None)

    def _serves(self, w, t) -> bool:
        need = self._needs.get(w)
        if not need:
            return True
        return any(getattr(t, n, False) for n in ((need,) if isinstance(need, str) else need))

    def _active(self) -> bool:
        """The app is in front and its windows are not minimised."""
        app = QtWidgets.QApplication.instance()
        if app is None or app.applicationState() != Qt.ApplicationActive:
            return False
        return any(_alive(w) and not w.window().isMinimized() for w in self._widgets)

    def _wanted(self) -> bool:
        t = th.active()
        from . import graphics  # Balanced and Low graphics quality: no festive animation (ui/graphics.py)

        return bool(wants_motion(t) and motion.enabled() and graphics.current().animations and self._active()
                    and any(_alive(w) and w.isVisible() and self._serves(w, t) for w in self._widgets))

    def sync(self) -> None:
        """Start or stop repainting, as the theme, the animation setting and the app's state now say."""
        if self._wanted():
            if not self._timer.isActive():
                self._frame = self.time()
                self._pointer = _cursor_pos()
                self._drawn.clear()
                self._timer.start()
                t = th.active()
                for w in list(self._widgets):  # one whole frame first: ticks repaint only what then moves
                    if _alive(w) and self._serves(w, t):
                        w.update()
        elif self._timer.isActive():
            self._timer.stop()
            self._frame = self.time()
            self._pointer = None
            self._drawn.clear()
            for w in list(self._widgets):  # one last frame, so nothing stays half-drawn
                if _alive(w):
                    w.update()

    def _tick(self) -> None:
        if not self._wanted():
            self.sync()
            return
        self._frame = self.time()
        self._pointer = _cursor_pos()
        t = th.active()
        for w, region in list(self._widgets.items()):
            if not _alive(w):
                self._widgets.pop(w, None)
                self._needs.pop(w, None)
                self._drawn.pop(w, None)
            elif w.isVisible() and self._serves(w, t):
                if region is None:
                    w.update()
                else:
                    w.update(region())

    def stop(self) -> None:
        self._timer.stop()
        self._widgets.clear()
        self._needs.clear()
        self._drawn.clear()


def _cursor_pos() -> QtCore.QPoint:
    return QtGui.QCursor.pos()


def pointer_in(w: QtWidgets.QWidget) -> QtCore.QPointF | None:
    """The clock's pointer in *w*'s coordinates (None while the clock is stopped)."""
    g = clock().pointer()
    return None if g is None else QtCore.QPointF(w.mapFromGlobal(g))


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
def _draw_wire(p: QtGui.QPainter, width: int, colour: str) -> None:
    """The lights' wire, sagging between the bulbs along a strip *width* wide."""
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    wire = QtGui.QPainterPath()
    wire.moveTo(0, 2)
    for x in range(0, width + BULB_STEP, BULB_STEP):
        wire.quadTo(x + BULB_STEP / 2, 5.0, x + BULB_STEP, 2.0)
    p.setPen(QtGui.QPen(th.qcolor(colour), 1.0))
    p.setBrush(Qt.NoBrush)
    p.drawPath(wire)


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
        self._chase_t0: float | None = None

    def chase(self, now: float) -> None:
        """A run of light along the string from clock time *now*, for :data:`CHASE_S`."""
        self._chase_t0 = float(now)

    def chasing(self, now: float) -> bool:
        return self._chase_t0 is not None and 0.0 <= now - self._chase_t0 < CHASE_S

    def level(self, i: int, now: float) -> float:
        """How brightly bulb *i* shines at *now*: 0.1 .. 1 (twinkling; during a chase a bright run passes along)."""
        k = 0.55 + 0.45 * math.sin(now * 2.2 + i * 1.7)
        if self.chasing(now):
            dt = now - self._chase_t0
            fade = math.sin(math.pi * dt / CHASE_S)
            run = math.exp(-((dt * 14.0 - i) / 1.6) ** 2)
            k = max(k * (1.0 - 0.75 * fade), run)
        return max(0.1, min(1.0, k))

    def _wire(self, p: QtGui.QPainter) -> QtGui.QPixmap:
        """The wire the bulbs hang on, drawn once per width, screen and colour (one long curve: about 7 ms a draw)."""
        dev = p.device()
        dpr = (dev.devicePixelRatioF() if dev is not None else 0) or 1.0
        colour = th.palette()["muted"]
        key = (self.width(), self.height(), dpr, colour)
        if getattr(self, "_wire_key", None) != key:
            self._wire_key = key
            img = QtGui.QImage(max(1, math.ceil(self.width() * dpr)), max(1, math.ceil(self.height() * dpr)),
                               QtGui.QImage.Format_ARGB32_Premultiplied)
            img.setDevicePixelRatio(dpr)
            img.fill(0)
            q = QtGui.QPainter(img)
            _draw_wire(q, self.width(), colour)
            q.end()
            self._wire_picture = QtGui.QPixmap.fromImage(img)
        return self._wire_picture

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            p.drawPixmap(0, 0, self._wire(p))
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            t = clock().time()
            w = self.width()
            p.setPen(Qt.NoPen)
            dark = th.qcolor(th.palette()["backdrop"]).lightness() <= 128  # bulbs glow brighter in the dark
            for i, x in enumerate(range(BULB_STEP // 2, w, BULB_STEP)):
                k = self.level(i, t)
                c = QtGui.QColor(BULBS[i % len(BULBS)])
                glow = QtGui.QColor(c)
                glow.setAlpha(int((115 if dark else 70) * k))
                p.setBrush(glow)
                p.drawEllipse(QtCore.QPointF(x, 6.0), 6.2 if dark else 5.0, 5.0 if dark else 4.5)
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
        self._shimmer_t0: float | None = None

    def shimmer(self, now: float) -> None:
        """A gleam runs along the beads from clock time *now*, for :data:`SHIMMER_S` (repainted by the clock only
        meanwhile)."""
        self._shimmer_t0 = float(now)
        clock().register(self)
        clock().sync()

    def shimmering(self, now: float) -> bool:
        return self._shimmer_t0 is not None and 0.0 <= now - self._shimmer_t0 < SHIMMER_S

    def paintEvent(self, e):
        from . import festive_art

        dpr = self.devicePixelRatioF() or 1.0
        key = (self.width(), self.height(), dpr)
        if getattr(self, "_key", None) != key:  # the beadwork is drawn once per size (and screen), then shown again
            self._key = key
            self._picture = QtGui.QPixmap.fromImage(festive_art.picture("beads", self.size(), dpr))
        now = clock().time()
        picture = self._picture
        if self.shimmering(now):
            f = (now - self._shimmer_t0) / SHIMMER_S
            img = picture.toImage()
            q = QtGui.QPainter(img)
            q.setCompositionMode(QtGui.QPainter.CompositionMode_SourceAtop)  # on the beads only
            x = f * (self.width() + 160) - 80
            g = QtGui.QLinearGradient(x - 50, 0, x + 50, 0)
            g.setColorAt(0.0, QtGui.QColor(255, 255, 255, 0))
            g.setColorAt(0.5, QtGui.QColor(255, 246, 214, 170))
            g.setColorAt(1.0, QtGui.QColor(255, 255, 255, 0))
            q.fillRect(QtCore.QRectF(0, 0, self.width(), self.height()), QtGui.QBrush(g))
            q.end()
            picture = QtGui.QPixmap.fromImage(img)
        elif self._shimmer_t0 is not None:
            self._shimmer_t0 = None
            clock().unregister(self)  # still again: no more repaints
        p = QtGui.QPainter(self)
        try:
            p.drawPixmap(0, 0, picture)
        finally:
            p.end()


class SongketStrip(QtWidgets.QWidget):
    """A thin band of gold songket weave (gold threads on royal blue) along the bottom edge of its parent (Hari
    Raya); drawn once per size."""

    HEIGHT = 5
    GOLD, SILK = "#d4a017", "#23408e"

    def __init__(self, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.setObjectName("SongketStrip")
        self.setProperty("festive", "songket")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFixedHeight(self.HEIGHT)

    def _draw(self, dpr: float) -> QtGui.QPixmap:
        w, h = self.width(), self.height()
        img = QtGui.QImage(max(1, round(w * dpr)), max(1, round(h * dpr)), QtGui.QImage.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(QtGui.QColor(self.SILK))
        p = QtGui.QPainter(img)
        try:
            gold = QtGui.QColor(self.GOLD)
            p.fillRect(QtCore.QRectF(0, 0, w, 1), gold)  # the gold edges
            p.fillRect(QtCore.QRectF(0, h - 1, w, 1), gold)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            mid = h / 2.0
            for i, x in enumerate(range(5, w + 10, 10)):  # diamonds, and the bamboo-shoot points between them
                if i % 2 == 0:
                    p.setBrush(gold)
                    p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, mid - 1.6), QtCore.QPointF(x + 2.2, mid),
                                                   QtCore.QPointF(x, mid + 1.6), QtCore.QPointF(x - 2.2, mid)]))
                else:
                    p.setBrush(QtGui.QColor("#f2cf63"))
                    p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x - 1.6, h - 1), QtCore.QPointF(x, 1.2),
                                                   QtCore.QPointF(x + 1.6, h - 1)]))
        finally:
            p.end()
        return QtGui.QPixmap.fromImage(img)

    def paintEvent(self, e):
        dpr = self.devicePixelRatioF() or 1.0
        key = (self.width(), self.height(), dpr)
        if getattr(self, "_key", None) != key:
            self._key = key
            self._picture = self._draw(dpr)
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
        elif kind in ("beads", "songket"):  # above the lights when both show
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
    """The snow or petals behind the window frame (from the window's paintEvent, after the colour backdrop)."""
    paint_falling(p, win.rect(), QtCore.QPoint(0, 0), win.size(), pointer_in(win))


def paint_card(card: QtWidgets.QWidget, p: QtGui.QPainter, radius: float) -> None:
    """Snow or petals on a panel card's glass and a snow cap on its top edge (after the glass, under the card's
    contents)."""
    t = th.active()
    win = card.window()
    paint_falling(p, card.rect(), card.mapTo(win, QtCore.QPoint(0, 0)), win.size(), pointer_in(win))
    if t.snow_caps:
        paint_snow_cap(p, QtCore.QRectF(card.rect()), th.radius(radius))


def paint_dialog(dlg: QtWidgets.QWidget, p: QtGui.QPainter, sheet: QtCore.QRectF, radius: float) -> None:
    """Snow or petals on a dialog's glass sheet and its cap (after the sheet, under the dialog's contents)."""
    t = th.active()
    if any(getattr(t, n, False) for n in FALLING):
        p.save()
        path = QtGui.QPainterPath()
        path.addRoundedRect(sheet, th.radius(radius), th.radius(radius))
        p.setClipPath(path)
        paint_falling(p, dlg.rect(), QtCore.QPoint(0, 0), dlg.size(), pointer_in(dlg))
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

    rows = getattr(win, "_festive_rows", None)  # the main window: the tool bars on the top, the view tools' row
    if rows is None:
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
    lights = _overlay(top, "lights", t.lights, lambda: LightsStrip(top))
    _overlay(top, "beads", decor == "gawai", lambda: BeadStrip(top))
    _overlay(top, "songket", decor == "raya", lambda: SongketStrip(top))
    _overlay(top, "cap", t.snow_caps, lambda: SnowCap(top, (0, 0, 0), 0.0))
    cmd = getattr(win, "cmd_bar", None)
    if cmd is not None:
        _overlay(cmd, "cap", t.snow_caps, lambda: SnowCap(cmd, (8, 1, 8), 12.0))
    if hasattr(top, "set_star"):
        top.set_star(t.star)
    if hasattr(top, "set_moon"):
        top.set_moon(decor == "raya")
    c.unregister(top)  # the bulbs repaint their own strip: Qt repaints the bar only under it, not every button on it
    if lights is not None:
        if t.lights:
            c.register(lights)
        else:
            c.unregister(lights)
    cards = [d for d in getattr(win, "_panel_docks", lambda: [])()]
    if any(getattr(t, n, False) for n in FALLING):
        c.register(win, lambda: falling_moved(win, frame_region(win)), needs=FALLING)
        for d in cards:
            c.register(d, needs=FALLING)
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
    seen = getattr(win, "_festive_seen", None)
    win._festive_seen = (t.name, bool(t.dragon))
    props = _props(win)
    if props is not None:
        props.set_decor(decor)
        if GROUND.get(decor):  # every prop can be set wobbling now
            c.register(props)
        else:
            c.unregister(props)
    c.sync()
    if decor and (seen is None or seen[0] != t.name):  # a festive theme has just come on: a moment's welcome
        celebrate(win, c.time(), big=True)
