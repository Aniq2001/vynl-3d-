"""The festive decorations, drawn in code in the flat style of the user's Khubaib character sheet.

Each kind is drawn in its own natural box (:data:`SIZES`, logical pixels) and :func:`paint` fits that box into any
rectangle, keeping its shape: hanging kinds hang from the top, ground kinds stand on the bottom, beads repeat along the
width. Flat colours, a soft linear shade, no outlines. *t* (seconds) moves the kinds in :data:`MOVING`.
"""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui

KINDS = ("lantern", "ketupat", "ketupat_small", "ketupat_big", "moon_star", "bat", "beads", "oranges", "red_packet", "pelita", "rice", "tajau", "jack",
         "jack_lantern", "tree", "gifts", "blossom_branch", "sakura_tree", "maple_branch", "maple_tree", "hornbill",
         "tassel", "sape")
MOVING = frozenset({"lantern", "ketupat", "ketupat_small", "ketupat_big", "bat", "pelita", "rice", "jack", "jack_lantern", "blossom_branch",
                    "sakura_tree", "maple_branch", "maple_tree", "hornbill", "tassel"})
SIZES = {
    "lantern": (30, 52), "ketupat": (24, 40), "ketupat_small": (18, 50), "ketupat_big": (30, 44), "moon_star": (30, 22), "bat": (30, 14), "beads": (48, 6),
    "oranges": (34, 20), "red_packet": (16, 22), "pelita": (12, 22), "rice": (16, 22), "tajau": (22, 22),
    "jack": (22, 20), "jack_lantern": (40, 64), "tree": (18, 22), "gifts": (26, 14), "blossom_branch": (48, 44),
    "sakura_tree": (24, 24), "maple_branch": (48, 44), "maple_tree": (24, 24), "hornbill": (44, 22),
    "tassel": (14, 46), "sape": (12, 22),
}
PLUCKS = frozenset({"sape"})  # kinds whose strings ring when plucked (paint's *pluck*)
RIMS = frozenset({"hornbill"})  # dark kinds given a thin pale outline on a dark backdrop (paint's *glow*)
GLOWS = {  # kind -> (cx, cy, radius, colour) in its natural box: the soft light round a lamp on a dark backdrop
    "lantern": (15.0, 22.0, 15.0, "#ff5a2e"), "jack_lantern": (20.0, 50.0, 21.0, "#ff9a2e"),
    "pelita": (6.0, 5.5, 6.0, "#ffc446"), "jack": (11.0, 11.5, 14.0, "#ff9a2e"), "tree": (9.0, 3.2, 6.0, "#ffe27a"),
}
TWIRLS = frozenset({"ketupat", "ketupat_small", "ketupat_big"})  # kinds that can spin on their string (twirl)
_HANGING = frozenset({"lantern", "ketupat", "ketupat_small", "ketupat_big", "tassel", "jack_lantern", "blossom_branch", "maple_branch"})
_GROUND = frozenset({"oranges", "red_packet", "pelita", "rice", "tajau", "sape", "jack", "tree", "gifts", "sakura_tree",
                     "maple_tree"})

RED, GOLD, GREEN = "#c8102e", "#e0a526", "#3d9b3f"
BLOSSOM, BLOSSOM_DEEP, BLOSSOM_HEART, BARK = "#f7b6c8", "#f4a6bd", "#e0607f", "#7a4a2e"
MAPLE = ("#d9442b", "#ee7b22", "#f2b233", "#c2541f")  # red, orange, gold, rust
P = QtCore.QPointF


def _shade(x0: float, y0: float, x1: float, y1: float, colour: str, light: int = 118, dark: int = 125):
    """A soft shade: *colour* a little lighter at (x0, y0), a little darker at (x1, y1)."""
    c = QtGui.QColor(colour)
    g = QtGui.QLinearGradient(x0, y0, x1, y1)
    g.setColorAt(0.0, c.lighter(light))
    g.setColorAt(1.0, c.darker(dark))
    return QtGui.QBrush(g)


def _fill(p: QtGui.QPainter, shape, brush) -> None:
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(brush if isinstance(brush, QtGui.QBrush) else QtGui.QBrush(QtGui.QColor(brush)))
    if isinstance(shape, QtGui.QPainterPath):
        p.drawPath(shape)
    elif isinstance(shape, QtGui.QPolygonF):
        p.drawPolygon(shape)
    else:
        p.drawRect(shape)


def _line(p: QtGui.QPainter, a, b, colour: str, width: float) -> None:
    pen = QtGui.QPen(QtGui.QColor(colour), width)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(a, b)


def _star(cx: float, cy: float, r: float, inner: float = 0.45) -> QtGui.QPolygonF:
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * inner
        pts.append(P(cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return QtGui.QPolygonF(pts)


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addEllipse(QtCore.QRectF(cx - rx, cy - ry, 2 * rx, 2 * ry))
    return path


def _rounded(x: float, y: float, w: float, h: float, r: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(x, y, w, h), r, r)
    return path


def _swing(p: QtGui.QPainter, px: float, py: float, degrees: float) -> None:
    p.translate(px, py)
    p.rotate(degrees)
    p.translate(-px, -py)


# ---------------------------------------------------------------------------------------------- the kinds
def _lantern(p, t):
    _swing(p, 15, 0, 4.5 * math.sin(2 * math.pi * t / 2.6))
    _line(p, P(15, 0), P(15, 7), "#7a4a1e", 1.0)
    _fill(p, _rounded(9.5, 6, 11, 4, 1.6), _shade(9.5, 6, 20.5, 10, GOLD))
    body = QtGui.QPainterPath()
    body.addRoundedRect(QtCore.QRectF(5, 8.5, 20, 27), 9.5, 12)
    _fill(p, body, _shade(5, 8.5, 25, 35.5, RED))
    for dx in (-5.5, 0.0, 5.5):  # the ribs
        rib = QtGui.QPainterPath(P(15 + dx * 0.55, 9.5))
        rib.quadTo(P(15 + dx * 1.45, 22), P(15 + dx * 0.55, 34.5))
        p.setPen(QtGui.QPen(QtGui.QColor("#a30d25"), 0.9))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(rib)
    _fill(p, _ellipse(15, 22, 3.2, 3.2), _shade(12, 19, 18, 25, GOLD))
    _fill(p, _rounded(9.5, 34.5, 11, 4, 1.6), _shade(9.5, 34.5, 20.5, 38.5, GOLD))
    _swing(p, 15, 38.5, 3.0 * math.sin(2 * math.pi * t / 2.6 - 0.6))  # the tassel lags a little
    _fill(p, _ellipse(15, 40, 1.6, 1.6), GOLD)
    for dx in (-1.6, -0.5, 0.5, 1.6):
        _line(p, P(15 + dx * 0.6, 41), P(15 + dx, 49.5), "#d9332f" if abs(dx) < 1 else GOLD, 0.9)


def _ketupat_on(p, t, cx: float, string: float, s: float, period: float, green: str = GREEN) -> None:
    """A woven ketupat *s* times the usual size on a string *string* long from (cx, 0), swaying with *period*."""
    _swing(p, cx, 0, 4.0 * math.sin(2 * math.pi * t / period))
    _line(p, P(cx, 0), P(cx, string), "#6b8a3a", 0.9)
    top, hw, hh = string, 9.0 * s, 12.0 * s
    mid = top + hh
    d = QtGui.QPolygonF([P(cx, top), P(cx + hw, mid), P(cx, mid + hh), P(cx - hw, mid)])
    _fill(p, d, _shade(cx - hw, top, cx + hw, mid + hh, green))
    p.save()
    clip = QtGui.QPainterPath()
    clip.addPolygon(d)
    p.setClipPath(clip, QtCore.Qt.IntersectClip)
    for k in range(-3, 4):  # the weave: light strips one way, dark lines the other
        o = k * 4.2 * s
        _line(p, P(cx - hw + o, mid - hh), P(cx - hw + o + 2 * hw, mid + hh), "#8fcf6a", 1.6 * s)
        _line(p, P(cx - hw + o, mid + hh), P(cx - hw + o + 2 * hw, mid - hh), "#2a6e2c", 0.7 * s)
    p.restore()
    _fill(p, _ellipse(cx - 0.35 * hw, mid - 0.35 * hh, 0.18 * hw, 0.12 * hh), QtGui.QColor(255, 255, 255, 70))
    for dx in (-3.0, 3.0):  # the two tails
        y0, y1 = mid + hh - 1.5 * s, mid + hh + 5.5 * s
        tail = QtGui.QPolygonF([P(cx - 0.8 * s, y0), P(cx + 0.8 * s, y0), P(cx + (dx + 0.9) * s, y1),
                                P(cx + (dx - 0.9) * s, y1)])
        _fill(p, tail, "#8cc63f")


def _ketupat(p, t):
    _ketupat_on(p, t, 12, 10, 1.0, 3.1)


def _ketupat_small(p, t):
    """A smaller ketupat on a longer string."""
    _ketupat_on(p, t, 9, 26, 0.75, 2.7, "#4caf50")


def _ketupat_big(p, t):
    """A bigger ketupat on a short string."""
    _ketupat_on(p, t, 15, 6, 1.25, 3.6, "#368f38")


def _moon_star(p, t):
    moon = _ellipse(11, 11, 10, 10).subtracted(_ellipse(15.5, 8.5, 8, 8))
    _fill(p, moon, _shade(1, 1, 21, 21, "#e8b830"))
    _fill(p, _star(24, 8, 5.2), _shade(19, 3, 29, 13, "#f2c94c"))


def _bat(p, t):
    flap = math.sin(2 * math.pi * 2.6 * t)
    ty = 5.0 - 3.6 * flap  # the wing tips: 1.4 (up) .. 8.6 (down)
    dark = "#2b1f36"
    for side in (-1, 1):
        sx = 15 + side * 1.8
        tx = 15 + side * 14.2
        wing = QtGui.QPainterPath(P(sx, 4.6))
        wing.quadTo(P(15 + side * 8, ty - 2.2 + 1.2 * max(0.0, flap)), P(tx, ty))
        bx = 15 + side * 2.2
        a = P(tx + (bx - tx) / 3, ty + (9.8 - ty) / 3)
        b = P(tx + 2 * (bx - tx) / 3, ty + 2 * (9.8 - ty) / 3)
        wing.quadTo(P((tx + a.x()) / 2, max(ty, a.y()) + 2.2), a)
        wing.quadTo(P((a.x() + b.x()) / 2, max(a.y(), b.y()) + 2.0), b)
        wing.quadTo(P((b.x() + bx) / 2, max(b.y(), 9.8) + 1.4), P(bx, 9.8))
        wing.closeSubpath()
        _fill(p, wing, _shade(15, 2, tx, 12, "#4a3560", 110, 140))
    _fill(p, _ellipse(15, 7.5, 2.8, 4.0), _shade(12, 3.5, 18, 11.5, dark))
    for side in (-1, 1):  # ears
        _fill(p, QtGui.QPolygonF([P(15 + side * 0.6, 4.2), P(15 + side * 2.4, 4.6), P(15 + side * 1.9, 1.6)]), dark)
        _fill(p, _ellipse(15 + side * 1.0, 6.4, 0.55, 0.55), "#ffb52e")


def _hornbill(p, t, rim: bool = False):
    """A rhinoceros hornbill flying right: black body and wings, white tail with a black band, white thighs, a long
    yellow bill under an upturned orange-red casque; *rim* (a dark backdrop): a thin pale outline round it all."""
    flap = math.sin(2 * math.pi * 1.4 * t)
    black = "#1c1716"
    p.translate(22.0, 11.0)  # a little in from the box all round: the box clips, so the wing tips and the rim
    p.scale(0.95, 0.95)  # must never reach it (they would be cut flat)
    p.translate(-22.0, -11.0)
    tail = QtGui.QPolygonF([P(14.5, 8.6), P(1.0, 7.4), P(0.6, 14.6), P(14.5, 13.4)])
    far = QtGui.QPainterPath(P(19.0, 9.6))  # the far wing, a shade lighter
    far.quadTo(P(23.0, 9.0 - 7.2 * flap), P(27.5, 9.4 - 8.4 * flap))
    far.quadTo(P(27.0, 9.8), P(25.0, 10.2))
    far.closeSubpath()
    body = _ellipse(22.0, 11.0, 9.0, 4.4)
    neck = QtGui.QPainterPath(P(27.0, 8.6))
    neck.quadTo(P(30.0, 7.0), P(33.2, 7.2))
    neck.lineTo(P(33.6, 11.2))
    neck.quadTo(P(30.0, 12.6), P(27.6, 12.6))
    neck.closeSubpath()
    head = _ellipse(33.0, 9.0, 3.0, 2.8)
    bill = QtGui.QPainterPath(P(35.2, 8.0))
    bill.quadTo(P(40.5, 8.4), P(43.6, 13.2))
    bill.quadTo(P(39.5, 11.4), P(35.0, 10.8))
    bill.closeSubpath()
    casque = QtGui.QPainterPath(P(35.0, 8.1))
    casque.quadTo(P(37.5, 5.0), P(41.5, 4.2))
    casque.quadTo(P(39.8, 6.4), P(38.6, 8.4))
    casque.closeSubpath()
    near = QtGui.QPainterPath(P(18.0, 10.4))  # the near wing over the body
    near.quadTo(P(22.0, 10.8 - 7.9 * flap), P(28.5, 10.0 - 9.0 * flap))
    near.quadTo(P(27.5, 11.4), P(24.5, 12.0))
    near.closeSubpath()
    if rim:  # stroked under the fills: the half outside the bird shows, about 1.1 units wide
        outline = QtGui.QPainterPath()
        outline.addPolygon(tail)
        outline.closeSubpath()
        for part in (far, body, neck, head, bill, casque, near):
            outline = outline.united(part)
        pen = QtGui.QPen(QtGui.QColor(243, 237, 226, 225), 2.2)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(outline)
    _fill(p, tail, _shade(0.6, 7.4, 14.5, 14.6, "#f4f0e8", 104, 112))
    _fill(p, QtCore.QRectF(4.2, 7.0, 2.6, 8.0), black)  # the black band across the tail
    _fill(p, far, "#3a3230")
    _fill(p, body, _shade(13, 6.6, 31, 15.4, black))
    _fill(p, _ellipse(16.2, 13.2, 3.0, 1.8), "#f4f0e8")  # the white thighs
    _fill(p, neck, black)
    _fill(p, head, black)
    _fill(p, bill, _shade(35, 8, 43.6, 13.2, "#f2c230", 112, 118))
    _fill(p, casque, _shade(35, 4.2, 41.5, 8.4, "#e8501f", 110, 116))
    _fill(p, _ellipse(33.6, 8.4, 0.75, 0.75), "#d9332f")
    _fill(p, near, _shade(18, 0, 28.5, 22, black, 112, 104))
    _line(p, P(19.5, 11.6), P(25.5 + 2.0 * flap, 11.2 - 6.5 * flap), "#5a504c", 0.5)  # a feather line on the wing


_TASSEL_BEADS = ("#1d1a1c", "#c0392b", "#e9c46a", "#f1e6c8")


def _tassel(p, t):
    """A strand of Gawai beads ending in a gold bead and a red tassel, swaying, the tassel lagging."""
    _swing(p, 7, 0, 3.5 * math.sin(2 * math.pi * t / 2.9))
    _line(p, P(7, 0), P(7, 30), "#5a3a22", 0.7)
    for k, y in enumerate([2.6 + 3.1 * j for j in range(9)]):
        c = _TASSEL_BEADS[k % len(_TASSEL_BEADS)]
        _fill(p, _ellipse(7, y, 1.7, 1.45), _shade(5.3, y - 1.5, 8.7, y + 1.5, c))
    _fill(p, _ellipse(7, 31.4, 2.5, 2.3), _shade(4.5, 29, 9.5, 33.8, GOLD))
    _swing(p, 7, 33, 4.0 * math.sin(2 * math.pi * t / 2.9 - 0.7))
    for dx in (-4.0, -2.6, -1.3, 0.0, 1.3, 2.6, 4.0):
        _line(p, P(7 + dx * 0.25, 33.2), P(7 + dx, 45.2), "#c0392b" if abs(dx) > 1 else "#e05a3a", 0.9)


def _sape(p, t, pluck: float = 0.0):
    """A sape (Sarawak lute) standing up: a long white boat-shaped body with red and black curls, a carved dark
    head, three strings; *pluck* (0 .. 1) sets them ringing, shimmering gold."""
    body = QtGui.QPainterPath(P(5.2, 3.5))
    body.lineTo(P(6.8, 3.5))
    body.lineTo(P(7.2, 9.0))
    body.cubicTo(P(10.6, 11.5), P(10.4, 18.5), P(8.6, 21.4))
    body.quadTo(P(6.0, 22.6), P(3.4, 21.4))
    body.cubicTo(P(1.6, 18.5), P(1.4, 11.5), P(4.8, 9.0))
    body.closeSubpath()
    _fill(p, body, _shade(1.4, 3.5, 10.6, 22.6, "#f3ece0", 104, 114))
    p.save()
    p.setClipPath(body, QtCore.Qt.IntersectClip)
    for cy, colour, d in ((13.0, "#b8322a", 1.0), (17.2, "#1d1a1c", -1.0), (19.8, "#b8322a", 1.0)):
        curl = QtGui.QPainterPath(P(3.0, cy))
        curl.cubicTo(P(4.5, cy - 2.2 * d), P(7.6, cy + 1.6 * d), P(9.0, cy - 0.8 * d))
        p.setPen(QtGui.QPen(QtGui.QColor(colour), 0.7))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(curl)
    p.restore()
    head = QtGui.QPainterPath(P(5.0, 4.0))  # the carved head, curling back
    head.cubicTo(P(4.2, 1.6), P(6.0, -0.4), P(8.2, 0.8))
    head.quadTo(P(6.4, 1.6), P(7.0, 4.0))
    head.closeSubpath()
    _fill(p, head, "#3a2a20")
    _fill(p, QtCore.QRectF(4.2, 19.6, 3.6, 0.8), "#3a2a20")  # the bridge
    ring = max(0.0, min(1.0, pluck))
    colour = QtGui.QColor("#e8c25a") if ring > 0 else QtGui.QColor("#a39270")
    pen = QtGui.QPen(colour, 0.45 + 0.25 * ring)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    for j, x in enumerate((5.3, 6.0, 6.7)):
        if ring <= 0:
            p.drawLine(P(x, 4.6), P(x, 20.0))
            continue
        path = QtGui.QPainterPath(P(x, 4.6))
        for k in range(1, 13):
            y = 4.6 + 15.4 * k / 12
            a = 0.55 * ring * math.sin(math.pi * k / 12) * math.sin(2 * math.pi * 9.0 * t + 1.7 * j)
            path.lineTo(P(x + a, y))
        p.drawPath(path)


_BEAD_COLOURS = {"K": "#1d1a1c", "R": "#c0392b", "C": "#f1e6c8", "Y": "#e9c46a"}
_BEAD_ROWS = ("KRYCCYRK" * 2, "RKYCCYKR" * 2)


def _beads(p, t, rect: QtCore.QRectF):
    s = rect.height() / 6.0
    p.translate(rect.left(), rect.top())
    p.scale(s, s)
    width = rect.width() / s
    x0 = 0.0
    while x0 < width:
        for row, pattern in enumerate(_BEAD_ROWS):
            for col, key in enumerate(pattern):
                cx = x0 + col * 3 + 1.5
                if cx - 1.5 > width:
                    break
                _fill(p, _ellipse(cx, 1.5 + row * 3, 1.45, 1.45), _shade(cx - 1.5, row * 3, cx + 1.5, row * 3 + 3,
                                                                          _BEAD_COLOURS[key], 125, 115))
        x0 += 48


def _shine(p, cx: float, cy: float, rx: float, ry: float, alpha: int = 95) -> None:
    """A soft white gleam (a highlight on something round or glossy)."""
    _fill(p, _ellipse(cx, cy, rx, ry), QtGui.QColor(255, 255, 255, alpha))


def _oranges(p, t):
    orange = "#f28c1e"
    for cx in (7, 17, 27):
        _fill(p, _ellipse(cx, 13.6, 6.4, 6.2), _shade(cx - 6, 7.5, cx + 6, 19.8, orange))
        _shine(p, cx - 2.4, 11.2, 1.5, 1.0)
    _fill(p, _ellipse(17, 7.6, 6.0, 5.8), _shade(11, 2, 23, 13.4, orange))
    _shine(p, 14.8, 5.6, 1.4, 0.9)
    for cx, cy in ((7, 7.8), (27, 7.8), (17, 2.2)):
        _fill(p, _ellipse(cx, cy, 0.9, 0.7), "#6b4a1e")
    leaf = QtGui.QPainterPath(P(17.4, 2.2))
    leaf.quadTo(P(21, -0.4), P(24, 1.6))
    leaf.quadTo(P(20.5, 3.6), P(17.4, 2.2))
    _fill(p, leaf, _shade(17, 0, 24, 3.6, "#3f8f3a"))
    leaf2 = QtGui.QPainterPath(P(16.6, 2.2))
    leaf2.quadTo(P(13.4, 0.2), P(10.5, 1.8))
    leaf2.quadTo(P(13.8, 3.6), P(16.6, 2.2))
    _fill(p, leaf2, _shade(10, 0, 17, 3.6, "#3f8f3a"))


def _red_packet(p, t):
    body = QtGui.QPainterPath()
    body.addRoundedRect(QtCore.QRectF(1, 1.5, 14, 20.5), 1.8, 1.8)
    _fill(p, body, _shade(1, 1.5, 15, 22, RED))
    _fill(p, QtGui.QPolygonF([P(1.4, 2.4), P(14.6, 2.4), P(8, 8.2)]), _shade(1, 2, 15, 8, "#a30d25", 110, 115))
    p.setPen(QtGui.QPen(QtGui.QColor(GOLD), 0.5))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(QtCore.QRectF(2.2, 9.6, 11.6, 11.2), 1.0, 1.0)  # a gold border
    _fill(p, _ellipse(8, 12.5, 3.4, 3.4), _shade(4.6, 9, 11.4, 16, GOLD))
    _fill(p, QtCore.QRectF(6.9, 11.4, 2.2, 2.2), "#b7811a")
    for cx in (4.4, 11.6):  # little gold blossoms below
        _fill(p, _star(cx, 18.2, 1.3, 0.55), GOLD)


def _pelita(p, t):
    flick = 0.86 + 0.10 * math.sin(2 * math.pi * 2.3 * t) + 0.06 * math.sin(2 * math.pi * 5.3 * t + 1.0)
    lean = 0.7 * math.sin(2 * math.pi * 1.7 * t)
    glow = QtGui.QRadialGradient(6, 5.2, 5.0)
    glow.setColorAt(0.0, QtGui.QColor(255, 196, 70, int(120 * flick)))
    glow.setColorAt(1.0, QtGui.QColor(255, 196, 70, 0))
    _fill(p, _ellipse(6, 5.2, 5.0, 5.0), QtGui.QBrush(glow))
    _fill(p, _rounded(4, 9.5, 4, 12.5, 1.0), _shade(4, 9.5, 8, 22, "#b9a24a"))
    for y in (13.5, 18):  # bamboo nodes
        _fill(p, QtCore.QRectF(3.7, y, 4.6, 1.0), "#8a7430")
    _fill(p, _rounded(3.4, 7.6, 5.2, 2.2, 0.8), _shade(3.4, 7.6, 8.6, 9.8, "#8d8f94"))
    h = 6.2 * flick
    flame = QtGui.QPainterPath(P(6, 7.8))
    flame.cubicTo(P(3.6, 7.6), P(4.4, 7.8 - h * 0.55), P(6 + lean, 7.8 - h))
    flame.cubicTo(P(7.6, 7.8 - h * 0.55), P(8.4, 7.6), P(6, 7.8))
    g = QtGui.QLinearGradient(6, 7.8, 6, 7.8 - h)
    g.setColorAt(0.0, QtGui.QColor("#f07a1a"))
    g.setColorAt(1.0, QtGui.QColor("#ffe27a"))
    _fill(p, flame, QtGui.QBrush(g))


def _rice(p, t):
    for i, (dx, top, phase) in enumerate(((-4.5, 5.0, 0.0), (0.0, 2.0, 1.3), (4.5, 4.0, 2.4))):
        sway = 1.4 * math.sin(2 * math.pi * t / 2.2 + phase)
        base = P(8 + dx * 0.25, 22)
        tip = P(8 + dx + sway, top)
        stem = QtGui.QPainterPath(base)
        stem.quadTo(P(8 + dx * 0.6, (22 + top) / 2), tip)
        p.setPen(QtGui.QPen(QtGui.QColor("#b58a2a"), 1.0))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(stem)
        droop = 1.0 if dx >= 0 else -1.0
        for k in range(5):  # the grains droop away from the middle
            gx = tip.x() + droop * (0.6 + k * 0.75) + (0.4 * sway if k > 2 else 0.0)
            gy = tip.y() + k * 1.5
            _fill(p, _ellipse(gx, gy, 1.0, 1.4), _shade(gx - 1, gy - 1.4, gx + 1, gy + 1.4, "#e2b23a"))


def _tajau(p, t):
    jar = QtGui.QPainterPath(P(8.2, 1.2))
    jar.lineTo(P(13.8, 1.2))
    jar.lineTo(P(13.6, 4.2))
    jar.cubicTo(P(20.5, 5.4), P(21.6, 10.5), P(19.8, 15.0))
    jar.cubicTo(P(18.8, 18.4), P(17.6, 20.6), P(16.4, 22.0))
    jar.lineTo(P(5.6, 22.0))
    jar.cubicTo(P(4.4, 20.6), P(3.2, 18.4), P(2.2, 15.0))
    jar.cubicTo(P(0.4, 10.5), P(1.5, 5.4), P(8.4, 4.2))
    jar.closeSubpath()
    _fill(p, jar, _shade(1, 1, 21, 22, "#7a4a28"))
    _fill(p, _rounded(7.4, 0.4, 7.2, 1.8, 0.8), _shade(7.4, 0.4, 14.6, 2.2, "#8f5a32"))
    p.save()
    p.setClipPath(jar, QtCore.Qt.IntersectClip)
    _fill(p, QtCore.QRectF(0, 7.6, 22, 2.0), _shade(0, 7.6, 22, 9.6, GOLD))
    for cx in (5.0, 9.0, 13.0, 17.0):
        _fill(p, _ellipse(cx, 13.2, 1.0, 1.0), "#d8a33a")
    _fill(p, QtCore.QRectF(0, 16.6, 22, 0.9), "#5a341c")
    _shine(p, 6.0, 10.5, 1.3, 3.8, 60)
    p.restore()


def _jack(p, t):
    flick = 0.5 + 0.3 * math.sin(2 * math.pi * 3.1 * t) + 0.2 * math.sin(2 * math.pi * 7.3 * t + 0.8)
    for cx, rx in ((6.5, 5.6), (15.5, 5.6), (11, 6.4)):
        _fill(p, _ellipse(cx, 12, rx, 7.6), _shade(cx - rx, 4.4, cx + rx, 19.6, "#e8731a", 112, 112))
    for cx in (8.4, 13.6):  # the creases between the lobes
        crease = QtGui.QPainterPath(P(cx, 5.4))
        crease.quadTo(P(cx + (0.9 if cx > 11 else -0.9), 12), P(cx, 18.8))
        p.setPen(QtGui.QPen(QtGui.QColor("#c85f12"), 0.8))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(crease)
    _fill(p, _rounded(10, 0.6, 2.2, 4.4, 0.9), _shade(10, 0.6, 12.2, 5, "#5d6b2a"))
    _shine(p, 4.6, 8.6, 1.1, 2.0, 70)
    lit = QtGui.QColor("#ffb52e")
    hot = QtGui.QColor("#ffe27a")
    face = QtGui.QColor(int(lit.red() + (hot.red() - lit.red()) * flick),
                        int(lit.green() + (hot.green() - lit.green()) * flick),
                        int(lit.blue() + (hot.blue() - lit.blue()) * flick))
    for cx in (7.6, 14.4):
        _fill(p, QtGui.QPolygonF([P(cx - 1.7, 11), P(cx + 1.7, 11), P(cx, 8.2)]), face)
    mouth = QtGui.QPolygonF([P(6.2, 13.6), P(15.8, 13.6), P(14.6, 15.6), P(13.0, 14.8), P(11.0, 16.4), P(9.0, 14.8),
                             P(7.4, 15.6)])
    _fill(p, mouth, face)


def _jack_lantern(p, t):
    """A jack-o'-lantern hanging by its wire handle from a string, swinging, its face flickering."""
    _swing(p, 20, 0, 3.0 * math.sin(2 * math.pi * t / 2.8))
    _line(p, P(20, 0), P(20, 25), "#4a3a2a", 1.1)
    handle = QtGui.QPainterPath(P(8.5, 38.5))
    handle.cubicTo(P(7.5, 21.5), P(32.5, 21.5), P(31.5, 38.5))
    p.setPen(QtGui.QPen(QtGui.QColor("#3a2f2a"), 1.4))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(handle)
    p.translate(4, 34.5)
    p.scale(32 / 22, 29 / 20)  # the ground jack-o'-lantern, bigger
    _jack(p, t)


def _tree(p, t):
    _fill(p, QtCore.QRectF(7.6, 18.6, 2.8, 3.4), _shade(7.6, 18.6, 10.4, 22, "#7a4a28"))
    for top, bottom, half in ((4.2, 10.6, 4.6), (7.6, 14.8, 6.4), (11.0, 19.2, 8.2)):
        _fill(p, QtGui.QPolygonF([P(9, top), P(9 + half, bottom), P(9 - half, bottom)]),
              _shade(9 - half, top, 9 + half, bottom, "#2f7d3a"))
    garland = QtGui.QPainterPath(P(5.6, 9.8))
    garland.quadTo(P(9.5, 12.4), P(13.2, 11.2))
    garland.moveTo(P(4.0, 14.4))
    garland.quadTo(P(9.0, 17.4), P(14.8, 15.6))
    p.setPen(QtGui.QPen(QtGui.QColor(255, 236, 160, 200), 0.6))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(garland)
    for (cx, cy), c in zip(((7.2, 9.6), (11.4, 13.2), (6.0, 16.8), (12.6, 17.6), (9.4, 7.0), (14.6, 18.0),
                            (3.6, 18.2)),
                           ("#d9332f", "#f2c14e", "#4ea8ff", "#d9332f", "#4ea8ff", "#f2c14e", "#f2c14e")):
        _fill(p, _ellipse(cx, cy, 0.9, 0.9), c)
        _shine(p, cx - 0.3, cy - 0.3, 0.3, 0.3, 160)
    twinkle = 1.0 + 0.12 * math.sin(t * 4.0)
    _fill(p, _star(9, 3.2, 3.0 * twinkle), _shade(6, 0.2, 12, 6.2, "#f2c14e"))


def _gifts(p, t):
    _fill(p, QtCore.QRectF(1, 4, 12, 10), _shade(1, 4, 13, 14, "#c62f2f"))
    _fill(p, QtCore.QRectF(6.1, 4, 1.8, 10), GOLD)
    _fill(p, QtCore.QRectF(1, 7.8, 12, 1.6), GOLD)
    _fill(p, QtCore.QRectF(12.5, 7, 12.5, 7), _shade(12.5, 7, 25, 14, "#2f7d3a"))
    _fill(p, QtCore.QRectF(17.9, 7, 1.6, 7), GOLD)
    _fill(p, QtCore.QRectF(12.5, 9.8, 12.5, 1.4), GOLD)
    for x0, y0, x1, y1 in ((7, 4, 4.6, 6.6), (7, 4, 9.4, 6.6), (18.7, 7, 16.6, 9.2), (18.7, 7, 20.8, 9.2)):
        _line(p, P(x0, y0), P(x1, y1), GOLD, 0.8)  # the ribbon tails
    _shine(p, 3.4, 6.0, 1.4, 0.6, 70)
    for cx, cy in ((7, 4), (18.7, 7)):  # the bows
        _fill(p, _ellipse(cx - 1.9, cy - 1.6, 1.9, 1.3), GOLD)
        _fill(p, _ellipse(cx + 1.9, cy - 1.6, 1.9, 1.3), GOLD)
        _fill(p, _ellipse(cx, cy - 1.2, 0.9, 0.9), "#b7811a")


def _blossom(p, cx: float, cy: float, r: float, colour: str = BLOSSOM) -> None:
    """A five-petalled cherry blossom of radius *r* with its deep pink heart."""
    brush = _shade(cx - r, cy - r, cx + r, cy + r, colour, 110, 106)
    for i in range(5):
        a = math.radians(-90 + i * 72)
        _fill(p, _ellipse(cx + 0.55 * r * math.cos(a), cy + 0.55 * r * math.sin(a), 0.5 * r, 0.5 * r), brush)
    _fill(p, _ellipse(cx, cy, 0.3 * r, 0.3 * r), BLOSSOM_HEART)


def _blossom_branch(p, t):
    """A cherry branch hanging from the top bar, swaying a little, thick with blossom."""
    _swing(p, 24, 0, 3.0 * math.sin(2 * math.pi * t / 3.4))
    for a, b, w in (((24, 0), (22, 10), 2.4), ((22, 10), (16, 20), 2.1), ((16, 20), (11, 30), 1.8),
                    ((22, 10), (32, 18), 1.6), ((32, 18), (37, 28), 1.4), ((16, 20), (24, 30), 1.2),
                    ((22, 10), (29, 7), 1.0)):
        _line(p, P(*a), P(*b), BARK, w)
    for cx, cy, r, c in ((11, 32, 5.0, BLOSSOM), (16, 23, 4.6, BLOSSOM_DEEP), (7, 25, 4.0, BLOSSOM),
                         (24, 32, 4.4, BLOSSOM_DEEP), (33, 20, 4.6, BLOSSOM), (38, 30, 5.0, BLOSSOM_DEEP),
                         (30, 27, 3.8, BLOSSOM), (20, 14, 3.6, BLOSSOM), (29, 8, 3.4, BLOSSOM_DEEP),
                         (17, 37, 3.2, BLOSSOM)):
        _blossom(p, cx, cy, r, c)
    for cx, cy in ((42, 37), (5, 34), (27, 38)):  # buds
        _fill(p, _ellipse(cx, cy, 1.7, 1.9), BLOSSOM_HEART)


def _sakura_tree(p, t):
    """A small cherry tree in bloom; its crown sways a little in the breeze."""
    _fill(p, QtGui.QPolygonF([P(10.2, 24), P(13.8, 24), P(13.0, 13), P(11.0, 13)]), _shade(10, 13, 14, 24, BARK))
    _swing(p, 12, 22, 1.8 * math.sin(2 * math.pi * t / 3.0))
    _line(p, P(12, 15), P(7, 10), BARK, 1.3)
    _line(p, P(12, 14), P(17, 9), BARK, 1.3)
    for cx, cy, r, c in ((12, 9, 6.4, BLOSSOM), (6, 11, 4.8, BLOSSOM_DEEP), (18, 11, 4.8, BLOSSOM_DEEP),
                         (8, 6, 4.4, BLOSSOM), (16, 6, 4.4, BLOSSOM), (12, 4.6, 4.2, BLOSSOM_DEEP)):
        _fill(p, _ellipse(cx, cy, r, r), _shade(cx - r, cy - r, cx + r, cy + r, c, 110, 106))
    for cx, cy in ((9, 8), (14, 4.5), (17.5, 12), (5.5, 12.5), (12, 11.5), (19.5, 7.5), (4, 8)):  # single blossoms
        _blossom(p, cx, cy, 1.9, "#fbd3df")


_maple_path: QtGui.QPainterPath | None = None


def maple_leaf() -> QtGui.QPainterPath:
    """A maple leaf about 2 units across round (0, 0): five pointed lobes, the top one longest, and a short stem
    (shared with the falling leaves of :mod:`.festive`)."""
    global _maple_path
    if _maple_path is None:
        lobes = ((-90.0, 1.0), (-28.0, 0.86), (38.0, 0.58), (142.0, 0.58), (208.0, 0.86))  # degrees (y down), length
        pts = []
        for i, (a, r) in enumerate(lobes):
            prev = lobes[i - 1][0] if i else lobes[-1][0] - 360.0
            pts.append(((prev + a) / 2.0, 0.22 if i == 3 else 0.38))  # the notches; the deep one at the stem
            pts += [(a - 14.0, r * 0.66), (a - 6.0, r * 0.78), (a, r), (a + 6.0, r * 0.78), (a + 14.0, r * 0.66)]
        path = QtGui.QPainterPath()
        for k, (a, r) in enumerate(pts):
            q = P(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)) + 0.1)
            if k == 0:
                path.moveTo(q)
            else:
                path.lineTo(q)
        path.closeSubpath()
        stem = QtGui.QPainterPath()
        stem.addRect(QtCore.QRectF(-0.05, 0.25, 0.1, 0.75))
        _maple_path = path.united(stem)
    return _maple_path


def _leaf(p, cx: float, cy: float, r: float, angle: float, colour: str) -> None:
    """A maple leaf of radius *r* at (cx, cy), turned *angle* degrees, softly shaded, with its veins."""
    p.save()
    p.translate(cx, cy)
    p.rotate(angle)
    p.scale(r, r)
    _fill(p, maple_leaf(), _shade(-1, -1, 1, 1, colour, 112, 115))
    vein = QtGui.QPen(QtGui.QColor(colour).darker(135), 0.09)
    p.setPen(vein)
    for a in (-90.0, -28.0, 208.0):
        p.drawLine(P(0, 0.25), P(0.7 * math.cos(math.radians(a)), 0.7 * math.sin(math.radians(a)) + 0.1))
    p.restore()


def _maple_branch(p, t):
    """A maple twig hanging from the top bar in autumn colours, swaying a little."""
    _swing(p, 24, 0, 3.2 * math.sin(2 * math.pi * t / 3.6))
    for a, b, w in (((24, 0), (23, 10), 2.4), ((23, 10), (17, 20), 2.0), ((17, 20), (12, 29), 1.6),
                    ((23, 10), (32, 19), 1.6), ((32, 19), (36, 29), 1.3), ((17, 20), (25, 29), 1.2)):
        _line(p, P(*a), P(*b), BARK, w)
    for cx, cy, r, ang, c in ((12, 33, 6.2, 8, MAPLE[0]), (25, 33, 5.6, -12, MAPLE[1]), (36, 33, 6.0, 14, MAPLE[2]),
                              (8, 24, 4.8, -40, MAPLE[1]), (31, 21, 5.0, 30, MAPLE[0]), (19, 19, 4.4, -20, MAPLE[3]),
                              (42, 24, 4.4, 45, MAPLE[3]), (16, 40, 3.8, 160, MAPLE[2]),
                              (4, 33, 4.0, -60, MAPLE[2]), (30, 40, 3.8, 20, MAPLE[0])):
        _leaf(p, cx, cy, r, ang, c)
    for cx, cy in ((28, 11), (30, 13)):  # a pair of winged seeds
        _fill(p, _ellipse(cx, cy, 2.4, 0.9), "#c9a25a")


def _maple_tree(p, t):
    """A small maple tree in autumn colours, a few leaves fallen at its foot; its crown sways a little."""
    for cx, ang, c in ((4.5, 30, MAPLE[1]), (19.5, -25, MAPLE[0]), (22, 60, MAPLE[2])):  # fallen leaves
        _leaf(p, cx, 22.8, 1.5, ang, c)
    _fill(p, QtGui.QPolygonF([P(10.2, 24), P(13.8, 24), P(13.0, 13), P(11.0, 13)]), _shade(10, 13, 14, 24, BARK))
    _swing(p, 12, 22, 1.8 * math.sin(2 * math.pi * t / 3.2))
    _line(p, P(12, 15), P(7, 10), BARK, 1.3)
    _line(p, P(12, 14), P(17, 9), BARK, 1.3)
    for cx, cy, r, c in ((12, 9, 6.4, MAPLE[1]), (6, 11, 4.8, MAPLE[0]), (18, 11, 4.8, MAPLE[3]),
                         (8, 6, 4.4, MAPLE[2]), (16, 6, 4.4, MAPLE[0]), (12, 4.6, 4.2, MAPLE[2])):
        _fill(p, _ellipse(cx, cy, r, r), _shade(cx - r, cy - r, cx + r, cy + r, c, 110, 106))
    for cx, cy, ang, c in ((9, 8, 10, MAPLE[2]), (14.5, 4.5, -15, MAPLE[0]), (17.5, 12, 25, MAPLE[2]),
                           (5.5, 12.5, -30, MAPLE[3]), (19.5, 7.5, 40, MAPLE[1])):  # single leaves on the crown
        _leaf(p, cx, cy, 1.9, ang, c)


_PAINTERS = {"hornbill": _hornbill, "tassel": _tassel, "sape": _sape, "lantern": _lantern, "ketupat": _ketupat, "ketupat_small": _ketupat_small, "ketupat_big": _ketupat_big, "moon_star": _moon_star, "bat": _bat, "oranges": _oranges,
             "red_packet": _red_packet, "pelita": _pelita, "rice": _rice, "tajau": _tajau, "jack": _jack,
             "jack_lantern": _jack_lantern,
             "tree": _tree, "gifts": _gifts, "blossom_branch": _blossom_branch, "sakura_tree": _sakura_tree,
             "maple_branch": _maple_branch, "maple_tree": _maple_tree}


# ---------------------------------------------------------------------------------------------- public
def _box(kind: str, rect: QtCore.QRectF) -> QtCore.QRectF:
    """Where *kind*'s natural box lands fitted in *rect* (shape kept, centred across; hanging kinds at the top,
    ground kinds on the bottom)."""
    w0, h0 = SIZES[kind]
    s = min(rect.width() / w0, rect.height() / h0)
    x = rect.left() + (rect.width() - w0 * s) / 2
    if kind in _HANGING:
        y = rect.top()
    elif kind in _GROUND:
        y = rect.bottom() - h0 * s
    else:
        y = rect.top() + (rect.height() - h0 * s) / 2
    return QtCore.QRectF(x, y, w0 * s, h0 * s)


def reach(kind: str, rect: QtCore.QRectF, swing: float) -> QtCore.QRectF:
    """All *kind* can cover fitted in *rect* while swung up to *swing* degrees (hanging kinds about the top middle,
    ground kinds about the foot): the box turned, and *rect* itself."""
    rect = QtCore.QRectF(rect)
    if kind not in SIZES or not swing or kind == "beads":
        return rect
    box = _box(kind, rect)
    a = math.radians(min(abs(swing), 60.0))
    dx = max(0.0, box.height() * math.sin(a) + box.width() / 2 * (math.cos(a) - 1.0)) + 0.5
    dy = box.width() / 2 * math.sin(a) + 0.5
    grown = box.adjusted(-dx, 0, dx, dy) if kind not in _GROUND else box.adjusted(-dx, -dy, dx, 0)
    return grown.united(rect)


def paint(p: QtGui.QPainter, kind: str, rect: QtCore.QRectF, t: float, swing: float = 0.0,
          glow: bool = False, twirl: float = 1.0, pluck: float = 0.0) -> None:
    """Draw *kind* fitted inside *rect* (shape kept, centred across; hanging kinds from the top, ground kinds on the
    bottom, beads repeated along the width) at time *t* seconds, swung *swing* degrees more (hanging kinds about
    their top middle, ground kinds wobbling about their foot; see :func:`reach`), with a soft pulsing light round the
    lamps of :data:`GLOWS` when *glow* (a dark backdrop), and turned on its string (*twirl*: the width it shows,
    -1 .. 1; 1 faces you) for the kinds of :data:`TWIRLS`, its strings ringing (*pluck* 0 .. 1) for the kinds of
    :data:`PLUCKS`, and a thin pale outline round the dark kinds of :data:`RIMS` when *glow*. Unknown kinds draw
    nothing."""
    if kind not in SIZES or rect.width() <= 0 or rect.height() <= 0:
        return
    rect = QtCore.QRectF(rect)
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        clip = reach(kind, rect, swing)
        if kind == "beads":
            p.setClipRect(clip, QtCore.Qt.IntersectClip)
            _beads(p, t, rect)
            return
        w0, h0 = SIZES[kind]
        box = _box(kind, rect)
        if glow and kind in GLOWS:  # the light may spread a little past the box
            cx, cy, r, _c = GLOWS[kind]
            k = box.width() / w0
            clip = clip.united(QtCore.QRectF(box.left() + (cx - r) * k, box.top() + (cy - r) * k, 2 * r * k, 2 * r * k))
        p.setClipRect(clip, QtCore.Qt.IntersectClip)
        p.translate(box.left(), box.top())
        p.scale(box.width() / w0, box.height() / h0)
        if swing:
            px, py = w0 / 2.0, (h0 if kind in _GROUND else 0.0 if kind in _HANGING else h0 / 2.0)
            p.translate(px, py)
            p.rotate(swing)
            p.translate(-px, -py)
        if twirl != 1.0 and kind in TWIRLS:
            p.translate(w0 / 2.0, 0.0)
            p.scale(twirl if abs(twirl) > 0.02 else 0.02, 1.0)
            p.translate(-w0 / 2.0, 0.0)
        if glow and kind in GLOWS:
            cx, cy, r, colour = GLOWS[kind]
            pulse = 0.85 + 0.15 * math.sin(t * 3.1)
            c = QtGui.QColor(colour)
            g = QtGui.QRadialGradient(cx, cy, r)
            g.setColorAt(0.0, QtGui.QColor(c.red(), c.green(), c.blue(), int(150 * pulse)))
            g.setColorAt(0.5, QtGui.QColor(c.red(), c.green(), c.blue(), int(70 * pulse)))
            g.setColorAt(1.0, QtGui.QColor(c.red(), c.green(), c.blue(), 0))
            _fill(p, _ellipse(cx, cy, r, r), QtGui.QBrush(g))
        if kind in PLUCKS:
            _PAINTERS[kind](p, t, pluck)
        elif kind in RIMS:
            _PAINTERS[kind](p, t, glow)
        else:
            _PAINTERS[kind](p, t)
    finally:
        p.restore()


def picture(kind: str, size: QtCore.QSize, dpr: float, t: float = 0.0) -> QtGui.QImage:
    """*kind* painted on a transparent image of *size* logical pixels at *dpr* device pixels per pixel."""
    img = QtGui.QImage(max(1, round(size.width() * dpr)), max(1, round(size.height() * dpr)),
                       QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    img.setDevicePixelRatio(dpr)
    p = QtGui.QPainter(img)
    try:
        paint(p, kind, QtCore.QRectF(0, 0, size.width(), size.height()), t)
    finally:
        p.end()
    return img
