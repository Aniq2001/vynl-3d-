"""The Chinese New Year dragon: an original Chinese dragon in the flat style of the user's Khubaib character sheet, flying
along the wave the user drew (``figures/dragon_wave.json``) over the top bar.

One pass takes :data:`PASS_S` seconds and a pass starts every :data:`EVERY_S` seconds (:func:`progress`). The wave is
followed by arc length (:func:`wave_point`), and the body is :data:`N_SEG` points snaking back along it behind the head
(:func:`body`). :func:`paint_dragon` draws it: a red body of overlapping segments that taper toward a flame-like tail, a
gold belly with scale marks, a gold mane, horns, whiskers and small claws.
"""
from __future__ import annotations

import json
import math

import numpy as np
from PySide6 import QtCore, QtGui

from .. import khubaib as kb

PASS_S = 5.0
EVERY_S = 15.0
LENGTH_PX = 300.0
N_SEG = 24

RED = "#d8222c"
RED_DARK = "#a8141f"
GOLD = "#f0b429"
GOLD_DARK = "#d4921c"
P = QtCore.QPointF


def _load_wave() -> np.ndarray:
    try:
        data = json.loads((kb.ART.parent / "dragon_wave.json").read_text(encoding="utf-8"))
        pts = np.asarray(data["points"], float)
        if pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 3 and np.isfinite(pts).all():
            return pts
    except (OSError, ValueError, KeyError, TypeError):
        pass
    x = np.linspace(0.04, 0.92, 64)  # a gentle wave if the file is missing
    return np.column_stack([x, 0.67 + 0.22 * np.sin(x * 2 * np.pi * 4)])


WAVE = _load_wave()


# ---------------------------------------------------------------------------------------------- timing and path
def progress(since: float) -> float | None:
    """How far through its pass the dragon is (0..1), *since* seconds after it first set off; None between passes."""
    if since is None or since < 0 or since != since:
        return None
    k = since % EVERY_S
    return k / PASS_S if k < PASS_S else None


def length_for(rect: QtCore.QRectF) -> float:
    """The dragon's length in pixels: shorter on a narrow window."""
    return LENGTH_PX * min(1.0, rect.width() / 1600.0)


def _scaled(rect: QtCore.QRectF) -> tuple[np.ndarray, np.ndarray]:
    pts = np.column_stack([rect.left() + WAVE[:, 0] * rect.width(), rect.top() + WAVE[:, 1] * rect.height()])
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return pts, cum


def _along(d: np.ndarray, pts: np.ndarray, cum: np.ndarray) -> np.ndarray:
    """The points *d* pixels along the wave (before its start and past its end: on along the end tangents)."""
    d = np.atleast_1d(np.asarray(d, float))
    total = cum[-1]
    out = np.column_stack([np.interp(d, cum, pts[:, 0]), np.interp(d, cum, pts[:, 1])])
    if total <= 1e-9:
        return out
    u0 = pts[min(2, len(pts) - 1)] - pts[0]
    u1 = pts[-1] - pts[max(0, len(pts) - 3)]
    u0 /= max(1e-9, float(np.hypot(*u0)))
    u1 /= max(1e-9, float(np.hypot(*u1)))
    before, after = d < 0, d > total
    out[before] = pts[0] + np.outer(d[before], u0)
    out[after] = pts[-1] + np.outer(d[after] - total, u1)
    return out


def wave_point(s: float, rect: QtCore.QRectF) -> QtCore.QPointF:
    """The point the fraction *s* of the way along the wave, in *rect* (outside 0..1: on along the end tangents)."""
    pts, cum = _scaled(rect)
    x, y = _along(s * cum[-1], pts, cum)[0]
    return P(float(x), float(y))


def body(at: float, rect: QtCore.QRectF) -> list[tuple[float, float, float]]:
    """N_SEG (x, y, angle in degrees) of the dragon *at* (0..1) through its pass in *rect*, head first."""
    pts, cum = _scaled(rect)
    total = cum[-1]
    length = length_for(rect)
    if total <= 1e-9:
        return [(rect.left(), rect.top(), 0.0)] * N_SEG
    lf = length / total
    head = at * (1.0 + lf)
    d = (head - np.arange(N_SEG) * lf / (N_SEG - 1)) * total
    xy = _along(d, pts, cum)
    eps = max(1.0, 0.5 * length / (N_SEG - 1))
    ahead, behind = _along(d + eps, pts, cum), _along(d - eps, pts, cum)
    ang = np.degrees(np.arctan2(ahead[:, 1] - behind[:, 1], ahead[:, 0] - behind[:, 0]))
    return [(float(x), float(y), float(a)) for (x, y), a in zip(xy, ang)]


# ---------------------------------------------------------------------------------------------- drawing
def _shade(x0, y0, x1, y1, colour: str, light: int = 115, dark: int = 118) -> QtGui.QBrush:
    c = QtGui.QColor(colour)
    g = QtGui.QLinearGradient(x0, y0, x1, y1)
    g.setColorAt(0.0, c.lighter(light))
    g.setColorAt(1.0, c.darker(dark))
    return QtGui.QBrush(g)


def _fill(p: QtGui.QPainter, path: QtGui.QPainterPath, brush) -> None:
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(brush if isinstance(brush, QtGui.QBrush) else QtGui.QBrush(QtGui.QColor(brush)))
    p.drawPath(path)


def _stroke(p: QtGui.QPainter, path: QtGui.QPainterPath, colour: str, width: float) -> None:
    pen = QtGui.QPen(QtGui.QColor(colour), width)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)


def _smooth(points: list) -> QtGui.QPainterPath:
    """A smooth path through *points* (quadratic curves between their midpoints)."""
    path = QtGui.QPainterPath(points[0])
    for a, b in zip(points[1:-1], points[2:]):
        path.quadTo(a, (a + b) / 2)
    path.lineTo(points[-1])
    return path


def _tear(length: float, width: float, bend: float = 0.0) -> QtGui.QPainterPath:
    """A flame lobe pointing back (-x) from the origin: *length* long, *width* wide at its root."""
    path = QtGui.QPainterPath(P(0, -width / 2))
    path.cubicTo(P(-length * 0.45, -width * 0.7 + bend * 0.5), P(-length * 0.8, bend - width * 0.15), P(-length, bend))
    path.cubicTo(P(-length * 0.8, bend + width * 0.15), P(-length * 0.45, width * 0.7 + bend * 0.5), P(0, width / 2))
    path.closeSubpath()
    return path


def _ellipse(cx, cy, rx, ry) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addEllipse(QtCore.QRectF(cx - rx, cy - ry, 2 * rx, 2 * ry))
    return path


def _rounded(x, y, w, h, r) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(x, y, w, h), r, r)
    return path


def _sizes(rect: QtCore.QRectF) -> tuple[float, np.ndarray]:
    r0 = max(4.0, min(rect.height() * 0.09, length_for(rect) * 0.05))
    return r0, r0 * (1.0 - 0.6 * np.arange(N_SEG) / (N_SEG - 1))


def _box(segs, radii, head: float, tail: float) -> QtCore.QRectF:
    box = QtCore.QRectF()
    for i, (x, y, _a) in enumerate(segs):
        m = 2.4 * head if i == 0 else (3.4 * tail if i == N_SEG - 1 else 2.2 * radii[i])
        box = box.united(QtCore.QRectF(x - m, y - m, 2 * m, 2 * m))
    return box


def _paint_tail(p, x, y, a, r, t):
    p.save()
    p.translate(x, y)
    p.rotate(a)
    for k, (ang, length, colour) in enumerate(((-28, 2.0, GOLD), (28, 2.0, GOLD), (0, 2.7, GOLD), (0, 1.6, "#f07a1a"))):
        p.save()
        p.rotate(ang + 6 * math.sin(2 * math.pi * 1.3 * t + k))
        _fill(p, _tear(length * r, 1.3 * r, 0.25 * r * math.sin(2 * math.pi * 1.6 * t + k)), colour)
        p.restore()
    p.restore()


def _paint_leg(p, x, y, a, r):
    p.save()
    p.translate(x, y)
    p.rotate(a)
    leg = QtGui.QPainterPath(P(0.1 * r, 0.5 * r))
    leg.quadTo(P(0.2 * r, 1.2 * r), P(-0.35 * r, 1.55 * r))
    _stroke(p, leg, RED, 0.55 * r)
    for dx, dy in ((0.45, -0.05), (0.42, 0.18), (0.3, 0.36)):  # three small claws, pointing forward
        claw = QtGui.QPainterPath(P(-0.35 * r, 1.55 * r))
        claw.lineTo(P((-0.35 + dx) * r, (1.55 + dy) * r))
        _stroke(p, claw, GOLD, 0.16 * r)
    p.restore()


def _paint_head(p, x, y, a, h, t):
    p.save()
    p.translate(x, y)
    p.rotate(a)
    ripple = 2 * math.pi * 1.4 * t
    for k in range(4):  # the gold mane flows back over the neck
        p.save()
        p.translate(-0.15 * h, (-0.45 + 0.22 * k) * h)
        p.rotate(-14 + 9 * k + 5 * math.sin(ripple + k))
        _fill(p, _tear((1.55 - 0.15 * k) * h, 0.5 * h, 0.12 * h * math.sin(ripple + 0.7 * k)),
              GOLD if k % 2 == 0 else GOLD_DARK)
        p.restore()
    for dx in (0.0, 0.22):  # horns, curving back
        horn = QtGui.QPainterPath(P((-0.05 - dx) * h, -0.55 * h))
        horn.quadTo(P((-0.35 - dx) * h, -1.2 * h), P((-0.95 - dx) * h, -1.25 * h))
        _stroke(p, horn, GOLD_DARK if dx else GOLD, 0.16 * h)
    for k in range(2):
        p.save()
        p.translate(0.15 * h, (0.4 + 0.12 * k) * h)
        p.rotate(18 + 10 * k + 4 * math.sin(ripple + 2 + k))
        _fill(p, _tear(0.85 * h, 0.32 * h), GOLD)
        p.restore()
    jaw = QtGui.QPainterPath()
    jaw.addRoundedRect(QtCore.QRectF(0.05 * h, 0.12 * h, 1.15 * h, 0.34 * h), 0.16 * h, 0.16 * h)
    p.save()
    p.rotate(9)
    _fill(p, jaw, _shade(0, 0.1 * h, 0, 0.5 * h, RED_DARK, 110, 110))
    p.restore()
    mouth = QtGui.QPainterPath(P(0.3 * h, 0.12 * h))
    mouth.lineTo(P(1.25 * h, 0.02 * h))
    mouth.lineTo(P(1.15 * h, 0.3 * h))
    mouth.closeSubpath()
    _fill(p, mouth, "#5a0a14")
    _fill(p, _ellipse(0, 0, 0.85 * h, 0.7 * h), _shade(0, -0.7 * h, 0, 0.7 * h, RED))
    _fill(p, _rounded(0.15 * h, -0.45 * h, 1.15 * h, 0.52 * h, 0.24 * h), _shade(0, -0.45 * h, 0, 0.1 * h, RED))
    _fill(p, _ellipse(1.22 * h, -0.24 * h, 0.22 * h, 0.2 * h), RED_DARK)
    _fill(p, _ellipse(1.3 * h, -0.27 * h, 0.06 * h, 0.05 * h), "#3a0a10")
    for tx in (0.55, 0.95):  # two small teeth
        tooth = QtGui.QPainterPath(P(tx * h, 0.06 * h))
        tooth.lineTo(P((tx + 0.12) * h, 0.06 * h))
        tooth.lineTo(P((tx + 0.06) * h, 0.2 * h))
        tooth.closeSubpath()
        _fill(p, tooth, "#fff6e0")
    _fill(p, _rounded(0.12 * h, -0.64 * h, 0.62 * h, 0.17 * h, 0.08 * h), GOLD)
    _fill(p, _ellipse(0.42 * h, -0.32 * h, 0.17 * h, 0.15 * h), "#fffaf0")
    _fill(p, _ellipse(0.48 * h, -0.32 * h, 0.08 * h, 0.09 * h), "#1d1a1c")
    for k, y0 in enumerate((-0.12, 0.02)):  # whiskers trail back, rippling
        pts = []
        for j in range(12):
            u = j / 11
            pts.append(P((1.25 - 2.9 * u) * h,
                         (y0 + 0.35 * u + 0.16 * u * math.sin(2 * math.pi * 1.2 * t + 5.5 * u + 1.7 * k)) * h))
        _stroke(p, _smooth(pts), GOLD, max(1.0, 0.07 * h))
    p.restore()


def box(rect: QtCore.QRectF, at: float) -> QtCore.QRectF:
    """The box :func:`paint_dragon` draws in for *at* (empty when the dragon is out of *rect*)."""
    rect = QtCore.QRectF(rect)
    if rect.width() < 40 or rect.height() < 12:
        return QtCore.QRectF()
    r0, radii = _sizes(rect)
    return _box(body(at, rect), radii, 1.6 * r0, max(radii[-1], 0.65 * r0)).adjusted(-2, -2, 2, 2).intersected(rect)


def paint_dragon(p: QtGui.QPainter, rect: QtCore.QRectF, at: float, t: float) -> QtCore.QRectF:
    """Draw the dragon *at* (0..1) through its pass along the wave in *rect*, clipped to *rect*; *t* (seconds) ripples
    its whiskers, mane and tail. Returns the box it drew in."""
    rect = QtCore.QRectF(rect)
    drawn = box(rect, at)
    if drawn.isEmpty():
        return QtCore.QRectF()
    segs = body(at, rect)
    r0, radii = _sizes(rect)
    h = 1.6 * r0
    tail = max(radii[-1], 0.65 * r0)
    c = [P(x, y) for x, y, _a in segs]
    n = [P(-math.sin(math.radians(a)), math.cos(math.radians(a))) for _x, _y, a in segs]  # the belly side
    fwd = [P(math.cos(math.radians(a)), math.sin(math.radians(a))) for _x, _y, a in segs]
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setClipRect(rect, QtCore.Qt.IntersectClip)
        last = N_SEG - 1
        _paint_tail(p, c[last].x(), c[last].y(), segs[last][2], tail, t)
        for i in (13, 4):  # the back legs, then the front legs
            _paint_leg(p, c[i].x(), c[i].y(), segs[i][2], radii[i])
        for i in range(1, last, 2):  # the gold fins along the back
            r = radii[i]
            base = c[i] - n[i] * (0.8 * r)
            fin = QtGui.QPainterPath(base + fwd[i] * (0.45 * r))
            fin.lineTo(base - n[i] * (0.75 * r) - fwd[i] * (0.55 * r))
            fin.lineTo(base - fwd[i] * (0.4 * r))
            fin.closeSubpath()
            _fill(p, fin, GOLD)
        back = [c[i] - n[i] * radii[i] for i in range(N_SEG)]
        belly = [c[i] + n[i] * radii[i] for i in range(N_SEG)]
        outline = _smooth(back)
        outline.connectPath(_smooth(belly[::-1]))
        outline.closeSubpath()
        mid = c[N_SEG // 2]
        _fill(p, outline, _shade(mid.x(), mid.y() - r0, mid.x(), mid.y() + r0, RED, 112, 112))
        for i in range(last, 0, -1):  # the overlapping segments: a darker crescent at the back of each
            r = radii[i]
            p.save()
            p.translate(c[i])
            p.rotate(segs[i][2])
            seg = QtGui.QPainterPath()
            seg.arcMoveTo(QtCore.QRectF(-1.15 * r, -0.95 * r, 1.5 * r, 1.6 * r), 70)
            seg.arcTo(QtCore.QRectF(-1.15 * r, -0.95 * r, 1.5 * r, 1.6 * r), 70, -140)
            _stroke(p, seg, RED_DARK, max(0.8, 0.12 * r))
            p.restore()
        inner = [c[i] + n[i] * (0.22 * radii[i]) for i in range(N_SEG)]
        outer = [c[i] + n[i] * (0.95 * radii[i]) for i in range(N_SEG)]
        strip = _smooth(inner)
        strip.connectPath(_smooth(outer[::-1]))
        strip.closeSubpath()
        _fill(p, strip, GOLD)
        for i in range(1, last):  # scale marks across the belly
            mark = QtGui.QPainterPath(inner[i])
            mark.quadTo((inner[i] + outer[i]) / 2 - fwd[i] * (0.25 * radii[i]), outer[i])
            _stroke(p, mark, GOLD_DARK, max(0.7, 0.1 * radii[i]))
        _paint_head(p, c[0].x(), c[0].y(), segs[0][2], h, t)
    finally:
        p.restore()
    return drawn
