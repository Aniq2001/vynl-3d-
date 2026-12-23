"""Cute Animals pet art pack: Capybara, Red Panda, Bunny, Fox, Hamster, and Axolotl.

Drawn with QPainter in a 32.0 x 24.0 unit box standing on y = 24.0 and facing right (+x),
matching :mod:`postterra_sketchmapper.ui.pet_art`'s crisp flat-outline style with readable
outlines on both light and dark themes.
"""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QPointF, Qt

UNIT_W, UNIT_H = 32.0, 24.0
LINE_W = 0.88

PACK_KINDS: list[tuple[str, str]] = [
    ("capybara", "Capybara"),
    ("red_panda", "Red Panda"),
    ("bunny", "Bunny"),
    ("fox", "Fox"),
    ("hamster", "Hamster"),
    ("axolotl", "Axolotl"),
]

PACK_RUN_SPEED: dict[str, float] = {
    "capybara": 44.0,
    "red_panda": 52.0,
    "bunny": 58.0,
    "fox": 60.0,
    "hamster": 54.0,
    "axolotl": 48.0,
}

# ---------------------------------------------------------------------------------------------- palettes
CAPYBARA = {
    "body": "#a6764c",
    "dark": "#7c5231",
    "light": "#cca078",
    "snout": "#8c5f3b",
    "line": "#422714",
    "line_dark": "#d2b090",
    "eye": "#24170e",
    "nose": "#3c2414",
    "blush": "#e88a78",
    "yuzu": "#f59b23",
    "yuzu_hi": "#ffd16b",
    "yuzu_line": "#8c4a0a",
    "leaf": "#4fa346",
}

RED_PANDA = {
    "body": "#cc5229",
    "hi": "#e57242",
    "dark": "#2d1d1a",
    "cream": "#fff3e2",
    "ring": "#f0c294",
    "line": "#361c14",
    "line_dark": "#dba58c",
    "eye": "#1d120f",
    "nose": "#241614",
    "blush": "#f48882",
}

BUNNY = {
    "body": "#fbf6ee",
    "shade": "#ebe0d0",
    "inner": "#f7b2c2",
    "tail": "#ffffff",
    "line": "#695548",
    "line_dark": "#c6bab0",
    "eye": "#2b201c",
    "nose": "#e68398",
    "blush": "#f9a7b8",
}

FOX = {
    "body": "#e67228",
    "hi": "#f7954a",
    "cream": "#fff7ec",
    "dark": "#2c1e1a",
    "ear_in": "#f5cfa8",
    "line": "#57260e",
    "line_dark": "#e0ae88",
    "eye": "#211510",
    "nose": "#221612",
    "blush": "#f48c7e",
}

HAMSTER = {
    "body": "#e6b164",
    "shade": "#cc9142",
    "belly": "#fff5df",
    "paw": "#f7a4b4",
    "inner": "#f5a0b0",
    "line": "#633f18",
    "line_dark": "#d9bd94",
    "eye": "#241810",
    "nose": "#e67c92",
    "blush": "#f6899e",
}

AXOLOTL = {
    "body": "#ffb9cd",
    "hi": "#ffe0ea",
    "fin": "#ff97b5",
    "gill": "#ee5f82",
    "gill_hi": "#ff87a5",
    "line": "#752842",
    "line_dark": "#f2a8c0",
    "eye": "#24131c",
    "blush": "#f77c9c",
}


# ---------------------------------------------------------------------------------------------- primitives
def _pen(color: str, width: float = LINE_W) -> QtGui.QPen:
    pen = QtGui.QPen(QtGui.QColor(color), width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def _alpha(color: str, a: int) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlpha(max(0, min(255, a)))
    return c


def _fill(p: QtGui.QPainter, path: QtGui.QPainterPath, fill, line: str | None, width: float = LINE_W) -> None:
    if isinstance(fill, QtGui.QGradient):
        p.setBrush(QtGui.QBrush(fill))
    elif isinstance(fill, (QtGui.QBrush, QtGui.QColor)):
        p.setBrush(fill)
    else:
        p.setBrush(QtGui.QColor(fill))
    p.setPen(_pen(line, width) if line else Qt.NoPen)
    p.drawPath(path)


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addEllipse(QPointF(cx, cy), rx, ry)
    return path


def _rrect(x: float, y: float, w: float, h: float, r: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(x, y, w, h), r, r)
    return path


def _poly(*pts) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath(QPointF(*pts[0]))
    for pt in pts[1:]:
        path.lineTo(QPointF(*pt))
    path.closeSubpath()
    return path


def _stroke(
    p: QtGui.QPainter,
    path: QtGui.QPainterPath,
    color: str,
    width: float,
    line: str | None = None,
    line_w: float = LINE_W,
) -> None:
    p.setBrush(Qt.NoBrush)
    if line:
        p.setPen(_pen(line, width + 2.0 * line_w))
        p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)


def _rot_pt(x: float, y: float, ox: float, oy: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = x - ox, y - oy
    return ox + dx * ca - dy * sa, oy + dx * sa + dy * ca


def _eyes(
    p: QtGui.QPainter,
    spots: tuple[tuple[float, float], ...],
    color: str,
    blink: bool,
    happy: bool,
    r: float = 0.9,
    chill: bool = False,
) -> None:
    if blink or happy:
        p.setPen(_pen(color, 0.78))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            if happy:
                p.drawPolyline([QPointF(x - 0.85, y + 0.45), QPointF(x, y - 0.5), QPointF(x + 0.85, y + 0.45)])
            else:
                p.drawLine(QPointF(x - 0.85, y + 0.05), QPointF(x + 0.85, y + 0.05))
        return
    if chill:
        # Signature zen chill capybara half-lidded eyes (serene & friendly)
        for x, y in spots:
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(color))
            p.drawEllipse(QPointF(x, y + 0.25), r * 0.88, r * 0.68)
            p.setBrush(QtGui.QColor(255, 255, 255, 225))
            p.drawEllipse(QPointF(x + 0.24, y + 0.08), 0.24, 0.24)
            p.setPen(_pen(color, 0.68))
            p.setBrush(Qt.NoBrush)
            lid = QtGui.QPainterPath(QPointF(x - r * 1.05, y - 0.14))
            lid.quadTo(QPointF(x, y - 0.42), QPointF(x + r * 1.05, y - 0.14))
            p.drawPath(lid)
        return
    p.setPen(Qt.NoPen)
    for x, y in spots:
        p.setBrush(QtGui.QColor(color))
        p.drawEllipse(QPointF(x, y), r, r * 1.08)
        p.setBrush(QtGui.QColor(255, 255, 255, 230))
        p.drawEllipse(QPointF(x + 0.28, y - 0.32), r * 0.32, r * 0.32)


def _closed_eyes(p: QtGui.QPainter, spots: tuple[tuple[float, float], ...], color: str) -> None:
    p.setPen(_pen(color, 0.78))
    p.setBrush(Qt.NoBrush)
    for x, y in spots:
        path = QtGui.QPainterPath(QPointF(x - 0.95, y))
        path.quadTo(QPointF(x, y + 0.85), QPointF(x + 0.95, y))
        p.drawPath(path)


def _blush(p: QtGui.QPainter, spots: tuple[tuple[float, float], ...], color: str, alpha: int = 130) -> None:
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(color, alpha))
    for x, y in spots:
        p.drawEllipse(QPointF(x, y), 1.05, 0.56)


def _sparkle_4pt(p: QtGui.QPainter, cx: float, cy: float, r: float, color: str) -> None:
    if r <= 0.1:
        return
    star = QtGui.QPainterPath(QPointF(cx, cy - r))
    for k in range(4):
        a1 = k * math.pi / 2.0 - math.pi / 2.0
        a2 = a1 + math.pi / 4.0
        star.lineTo(QPointF(cx + r * math.cos(a1), cy + r * math.sin(a1)))
        star.lineTo(QPointF(cx + r * 0.28 * math.cos(a2), cy + r * 0.28 * math.sin(a2)))
    star.closeSubpath()
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(color))
    p.drawPath(star)


def _legs_simple(
    p: QtGui.QPainter,
    xs: tuple[float, ...],
    top: float,
    fill: str,
    line: str,
    phase: float | None,
    width: float = 2.4,
    amp: float = 1.25,
    bottom: float = UNIT_H,
) -> None:
    for k, x in enumerate(xs):
        dx = 0.0 if phase is None else amp * math.sin(phase + (math.pi if k % 2 else 0.0))
        lift = 0.0 if phase is None else max(0.0, -math.cos(phase + (math.pi if k % 2 else 0.0))) * 0.65
        h = max(1.8, bottom - top - lift)
        _fill(p, _rrect(x + dx, top, width, h, width * 0.45), fill, line)


# ---------------------------------------------------------------------------------------------- 1. capybara
def _capy_yuzu(p: QtGui.QPainter, cx: float, cy: float, tilt: float = 0.0, r: float = 1.85) -> None:
    c = CAPYBARA
    p.save()
    p.translate(cx, cy)
    p.rotate(tilt)
    _fill(p, _ellipse(0.0, 0.0, r, r * 0.90), c["yuzu"], c["yuzu_line"], 0.62)
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(c["yuzu_hi"]))
    p.drawEllipse(QPointF(-r * 0.32, -r * 0.28), r * 0.34, r * 0.22)
    # Tiny green leaf on top
    leaf = QtGui.QPainterPath(QPointF(0.1, -r * 0.85))
    leaf.quadTo(QPointF(r * 0.85, -r * 1.45), QPointF(r * 1.05, -r * 0.72))
    leaf.quadTo(QPointF(r * 0.55, -r * 0.48), QPointF(0.1, -r * 0.85))
    _fill(p, leaf, c["leaf"], "#285923", 0.45)
    p.restore()


def _capy_head(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    blink: bool,
    look: float,
    happy: bool,
    sleeping: bool = False,
    yuzu_dy: float = 0.0,
    yuzu_tilt: float = 0.0,
) -> None:
    c = CAPYBARA
    dx = 0.65 * look
    # Small rounded back ear
    _fill(p, _ellipse(hx - 3.6, hy - 3.2, 1.35, 1.55), c["dark"], line, 0.75)
    # Signature blocky-rounded capybara head & boxy muzzle
    head = _rrect(hx - 4.4, hy - 3.9, 9.6, 7.6, 3.0)
    _fill(p, head, c["body"], line)
    # Warm lower cheek / muzzle patch
    _fill(p, _rrect(hx + 1.1, hy - 0.6, 3.9, 4.0, 1.6), c["snout"], None)
    _fill(p, _ellipse(hx - 0.4, hy + 2.3, 2.3, 1.1), c["light"], None)
    # Front ear slightly tucked
    _fill(p, _ellipse(hx - 2.3, hy - 3.5, 1.25, 1.35), c["body"], line, 0.72)
    _fill(p, _ellipse(hx - 2.3, hy - 3.4, 0.6, 0.7), c["dark"], None)
    # Eyes
    spots = ((hx - 0.5 + dx, hy - 0.8), (hx + 2.1 + dx, hy - 0.8))
    if sleeping:
        _closed_eyes(p, spots, c["eye"])
    else:
        _eyes(p, spots, c["eye"], blink, happy, r=0.85, chill=not happy)
    if happy:
        _blush(p, ((hx - 1.5, hy + 0.8), (hx + 2.5, hy + 0.8)), c["blush"], 145)
    # Nose & chill Y-mouth
    _fill(p, _ellipse(hx + 4.35, hy + 0.35, 0.72, 0.52), c["nose"], None)
    p.setPen(_pen(c["nose"], 0.62))
    p.drawLine(QPointF(hx + 4.2, hy + 0.9), QPointF(hx + 4.0, hy + 1.85))
    p.drawLine(QPointF(hx + 3.45, hy + 2.2), QPointF(hx + 4.45, hy + 2.05))
    # Balanced orange yuzu on top of flat head!
    _capy_yuzu(p, hx - 0.2, hy - 5.25 + yuzu_dy, tilt=yuzu_tilt, r=1.82)


def _capybara(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = CAPYBARA
    line = c["line_dark"] if dark else c["line"]
    yuzu_sway = 4.0 * math.sin(t * 2.2)

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.5)
        ry = 4.9 * breathe
        _fill(p, _ellipse(14.0, 24.0 - ry, 10.6, ry), c["body"], line)
        _fill(p, _ellipse(13.2, 24.0 - ry * 0.45, 7.6, ry * 0.45), c["light"], None)
        # Tucked stubby front paw
        _fill(p, _rrect(17.5, 21.8, 3.6, 2.0, 0.9), c["dark"], line, 0.72)
        _capy_head(p, 22.8, 17.6 + 0.18 * math.sin(t * 1.5), line, blink, 0.0, False,
                   sleeping=True, yuzu_tilt=3.0 * math.sin(t * 1.5))
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (15.0 if run else 7.5)
        bob = (0.45 if run else 0.25) * math.sin(phase * 2.0)
        _legs_simple(p, (8.0, 10.8, 16.6, 19.4), 17.5, c["dark"], line, phase, width=2.5, amp=1.45 if run else 1.05)
        _fill(p, _ellipse(13.8, 15.6 + bob * 0.5, 8.8, 5.2), c["body"], line)
        _fill(p, _ellipse(14.2, 18.2 + bob * 0.5, 5.8, 2.0), c["light"], None)
        _capy_head(
            p,
            22.4,
            11.4 + bob,
            line,
            blink,
            look,
            happy,
            yuzu_dy=-0.45 * abs(math.sin(phase)) if run else 0.0,
            yuzu_tilt=10.0 * math.sin(phase) if run else 4.0 * math.sin(phase),
        )
        return

    if pose in ("play", "bow"):
        pat = max(0.0, math.sin(t * 8.0)) * 1.3
        _legs_simple(p, (7.6, 10.2), 15.2, c["dark"], line, None, width=2.5)
        p.save()
        p.translate(14.0, 16.4)
        p.rotate(12.0)
        _fill(p, _ellipse(0.0, 0.0, 8.6, 5.0), c["body"], line)
        _fill(p, _ellipse(0.4, 2.2, 5.6, 1.9), c["light"], None)
        p.restore()
        _fill(p, _rrect(16.6, 21.4, 6.2, 2.4, 1.1), c["dark"], line)
        _fill(p, _rrect(17.8, 21.2 - pat, 6.0, 2.3, 1.1), c["dark"], line)
        _capy_head(p, 22.8, 14.2, line, blink, look, True, yuzu_tilt=8.0 + 4.0 * math.sin(t * 7.0))
        return

    if pose == "hop":
        lift = 1.6
        _legs_simple(p, (8.6, 11.4, 16.4, 19.2), 18.0 - lift, c["dark"], line, None, width=2.4, bottom=22.4)
        _fill(p, _ellipse(14.2, 15.2 - lift, 8.2, 5.1), c["body"], line)
        _fill(p, _ellipse(14.8, 17.6 - lift, 5.4, 1.9), c["light"], None)
        _capy_head(p, 21.8, 10.6 - lift, line, blink, look, True, yuzu_dy=-1.0, yuzu_tilt=-8.0)
        return

    # sit and happy
    bounce = 0.55 * abs(math.sin(t * 6.5)) if pose == "happy" else 0.15 * math.sin(t * 2.0)
    tilt = 3.5 * math.sin(t * 6.5) if pose == "happy" else 0.0
    p.save()
    if tilt:
        p.translate(15.5, 23.8)
        p.rotate(tilt)
        p.translate(-15.5, -23.8)
    trunk = _ellipse(13.8, 17.4 - bounce, 7.8, 6.4).united(_ellipse(18.0, 16.2 - bounce, 4.6, 6.0))
    _fill(p, trunk, c["body"], line)
    _fill(p, _ellipse(18.6, 17.5 - bounce, 2.8, 3.8), c["light"], None)
    _legs_simple(p, (16.4, 19.4), 18.6 - bounce * 0.5, c["dark"], line, None, width=2.5)
    _capy_head(
        p,
        21.0,
        10.8 - bounce,
        line,
        blink,
        look,
        happy or pose == "happy",
        yuzu_dy=-0.3 * bounce,
        yuzu_tilt=yuzu_sway,
    )
    p.restore()


# ---------------------------------------------------------------------------------------------- 2. red_panda
def _rp_tail(
    p: QtGui.QPainter,
    pts: tuple[QPointF, QPointF, QPointF, QPointF],
    line: str,
    width: float = 3.8,
) -> None:
    c = RED_PANDA
    path = QtGui.QPainterPath(pts[0])
    path.cubicTo(pts[1], pts[2], pts[3])
    _stroke(p, path, c["body"], width, line, 0.8)
    # Fluffy pale cream-tan stripes along the tail
    p.setPen(Qt.NoPen)
    for frac in (0.28, 0.54, 0.78):
        pt = path.pointAtPercent(frac)
        p.setBrush(QtGui.QColor(c["ring"]))
        p.drawEllipse(pt, width * 0.44, width * 0.36)
    # Dark chocolate tail tip
    tip = path.pointAtPercent(0.96)
    p.setBrush(QtGui.QColor(c["dark"]))
    p.drawEllipse(tip, width * 0.48, width * 0.48)


def _rp_head(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    blink: bool,
    look: float,
    happy: bool,
    sleeping: bool = False,
) -> None:
    c = RED_PANDA
    dx = 0.65 * look
    # Rounded triangular ears with cream rims and dark inner centers
    ear_l = _poly((hx - 4.6, hy - 1.6), (hx - 4.6, hy - 6.6), (hx - 0.6, hy - 4.2))
    ear_r = _poly((hx + 1.0, hy - 4.4), (hx + 4.5, hy - 6.7), (hx + 4.8, hy - 1.6))
    _fill(p, ear_l, c["cream"], line, 0.82)
    _fill(p, ear_r, c["cream"], line, 0.82)
    _fill(p, _poly((hx - 4.0, hy - 2.4), (hx - 4.0, hy - 5.2), (hx - 1.7, hy - 3.9)), c["dark"], None)
    _fill(p, _poly((hx + 1.8, hy - 4.0), (hx + 3.9, hy - 5.3), (hx + 4.1, hy - 2.3)), c["dark"], None)
    # Plush wide head
    _fill(p, _ellipse(hx, hy, 5.4, 4.6), c["body"], line)
    _fill(p, _ellipse(hx - 0.6, hy - 2.0, 3.6, 1.7), c["hi"], None)
    # Cream face mask: cheek tufts, muzzle & cute eyebrow dots
    _fill(p, _ellipse(hx - 3.3, hy + 1.8, 2.0, 1.5), c["cream"], None)
    _fill(p, _ellipse(hx + 3.6, hy + 1.7, 1.9, 1.5), c["cream"], None)
    _fill(p, _ellipse(hx + 1.5, hy + 2.1, 2.5, 1.75), c["cream"], None)
    # Russet cheek tear-stripes
    p.setPen(_pen(c["body"], 0.9))
    p.drawLine(QPointF(hx - 1.6, hy + 0.8), QPointF(hx - 2.2, hy + 2.6))
    p.drawLine(QPointF(hx + 2.5, hy + 0.8), QPointF(hx + 3.0, hy + 2.5))
    # Eyebrow cream spots
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(c["cream"]))
    p.drawEllipse(QPointF(hx - 1.1, hy - 2.0), 0.78, 0.52)
    p.drawEllipse(QPointF(hx + 2.2, hy - 2.0), 0.78, 0.52)
    # Eyes
    spots = ((hx - 1.0 + dx, hy - 0.2), (hx + 2.2 + dx, hy - 0.2))
    if sleeping:
        _closed_eyes(p, spots, c["eye"])
    else:
        _eyes(p, spots, c["eye"], blink, happy, r=0.88)
    if happy:
        _blush(p, ((hx - 2.6, hy + 1.4), (hx + 3.4, hy + 1.4)), c["blush"], 145)
    # Cute button nose & tiny smile
    _fill(p, _ellipse(hx + 1.4, hy + 1.35, 0.85, 0.62), c["nose"], None)
    p.setPen(_pen(c["nose"], 0.58))
    p.setBrush(Qt.NoBrush)
    smile = QtGui.QPainterPath(QPointF(hx + 0.45, hy + 2.2))
    smile.quadTo(QPointF(hx + 1.4, hy + (3.1 if happy else 2.75)), QPointF(hx + 2.35, hy + 2.2))
    p.drawPath(smile)


def _red_panda(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = RED_PANDA
    line = c["line_dark"] if dark else c["line"]
    sway = math.sin(t * 2.4) * 1.4

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.6)
        ry = 4.6 * breathe
        _fill(p, _ellipse(14.5, 24.0 - ry, 9.4, ry), c["body"], line)
        _rp_head(p, 21.8, 17.6, line, blink, 0.0, False, sleeping=True)
        # Big fluffy striped tail wrapped right in front like a cozy blanket!
        _rp_tail(
            p,
            (QPointF(6.2, 20.6), QPointF(7.2, 23.8), QPointF(15.2, 23.6), QPointF(21.4, 21.8)),
            line,
            width=3.6,
        )
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.45 if run else 0.28) * math.sin(phase * 2.0)
        _rp_tail(
            p,
            (
                QPointF(8.6, 14.8),
                QPointF(5.0, 13.6 + (0.0 if run else sway * 0.4)),
                QPointF(2.8, 12.6 + sway * 0.6),
                QPointF(1.6, 14.0 - sway * 0.5),
            ),
            line,
            width=3.5,
        )
        _legs_simple(p, (9.4, 11.8, 17.4, 19.8), 16.4, c["dark"], line, phase, width=2.3, amp=1.5 if run else 1.1)
        _fill(p, _ellipse(15.0, 15.2 + bob * 0.5, 7.6, 4.4), c["body"], line)
        _fill(p, _ellipse(15.4, 17.8 + bob * 0.5, 5.2, 1.5), c["dark"], None)
        _rp_head(p, 23.0, 10.6 + bob, line, blink, look, happy)
        return

    if pose in ("play", "bow"):
        pat = max(0.0, math.sin(t * 9.5)) * 1.6
        _rp_tail(
            p,
            (QPointF(8.0, 13.2), QPointF(4.0, 10.0), QPointF(3.6 + sway, 5.6), QPointF(6.2 + sway, 3.6)),
            line,
            width=3.5,
        )
        _legs_simple(p, (8.4, 10.8), 14.6, c["dark"], line, None, width=2.3)
        p.save()
        p.translate(14.8, 16.2)
        p.rotate(15.0)
        _fill(p, _ellipse(0.0, 0.0, 7.6, 4.3), c["body"], line)
        p.restore()
        _fill(p, _rrect(16.4, 21.5, 6.6, 2.3, 1.1), c["dark"], line)
        _fill(p, _rrect(17.6, 21.2 - pat, 6.4, 2.2, 1.05), c["dark"], line)
        _rp_head(p, 22.8, 14.6, line, blink, look, True)
        return

    if pose == "happy":
        # Iconic standing hands-up red panda "scare" pose!
        wiggle = 5.0 * math.sin(t * 8.0)
        bounce = 0.5 * abs(math.sin(t * 8.0))
        p.save()
        p.translate(16.5, 23.8)
        p.rotate(wiggle)
        p.translate(-16.5, -23.8 - bounce)
        _rp_tail(
            p,
            (QPointF(12.2, 21.0), QPointF(6.6, 22.0), QPointF(3.2, 17.6), QPointF(4.2, 12.6 + sway * 0.5)),
            line,
            width=3.6,
        )
        # Cute standing legs
        _legs_simple(p, (13.4, 17.8), 19.6, c["dark"], line, None, width=2.4)
        # Upright fluffy torso
        _fill(p, _ellipse(16.6, 16.4, 5.0, 5.4), c["body"], line)
        _fill(p, _ellipse(17.2, 17.4, 3.3, 3.8), c["dark"], None)
        # BOTH little paws raised high in the adorable "scare" gesture!
        arm_l = QtGui.QPainterPath(QPointF(12.2, 14.4))
        arm_l.quadTo(QPointF(9.2, 11.4), QPointF(9.4, 8.2))
        _stroke(p, arm_l, c["dark"], 2.3, line, 0.72)
        arm_r = QtGui.QPainterPath(QPointF(21.0, 14.2))
        arm_r.quadTo(QPointF(24.0, 11.2), QPointF(24.2, 8.0))
        _stroke(p, arm_r, c["dark"], 2.3, line, 0.72)
        _rp_head(p, 16.8, 9.2, line, blink, look, True)
        p.restore()
        return

    if pose == "hop":
        lift = 1.8
        _rp_tail(
            p,
            (QPointF(10.4, 18.8 - lift), QPointF(5.2, 19.2 - lift), QPointF(2.8, 14.6 - lift), QPointF(4.4, 10.6 - lift)),
            line,
            width=3.5,
        )
        _legs_simple(p, (13.6, 18.0), 18.4 - lift, c["dark"], line, None, width=2.3, bottom=22.4)
        _fill(p, _ellipse(16.6, 16.2 - lift, 5.4, 5.0), c["body"], line)
        _fill(p, _ellipse(17.4, 17.0 - lift, 3.0, 3.3), c["dark"], None)
        _rp_head(p, 19.2, 9.6 - lift, line, blink, look, True)
        return

    # sit
    _rp_tail(
        p,
        (QPointF(11.0, 22.0), QPointF(4.8, 23.0), QPointF(2.2 + 0.3 * sway, 17.4), QPointF(4.6 + sway, 12.2)),
        line,
        width=3.8,
    )
    trunk = _ellipse(15.0, 17.8, 6.2, 5.8).united(_ellipse(18.2, 16.2, 4.0, 5.6))
    _fill(p, trunk, c["body"], line)
    _fill(p, _ellipse(18.6, 17.6, 2.5, 3.6), c["dark"], None)
    _legs_simple(p, (16.8, 19.4), 17.8, c["dark"], line, None, width=2.2)
    _rp_head(p, 19.6, 9.8, line, blink, look, happy)


# ---------------------------------------------------------------------------------------------- 3. bunny
def _bunny_ears(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    ang_back: float,
    ang_front: float,
) -> None:
    c = BUNNY
    for ox, oy, ang in ((hx - 1.8, hy - 3.6, ang_back), (hx + 0.4, hy - 3.7, ang_front)):
        p.save()
        p.translate(ox, oy)
        p.rotate(ang)
        ear = _ellipse(0.0, -3.5, 1.55, 4.1)
        _fill(p, ear, c["body"], line, 0.82)
        _fill(p, _ellipse(0.15, -3.3, 0.78, 2.8), c["inner"], None)
        p.restore()


def _bunny_tail(p: QtGui.QPainter, cx: float, cy: float, line: str, r: float = 2.15) -> None:
    c = BUNNY
    puff = _ellipse(cx, cy, r, r * 0.95).united(_ellipse(cx - 0.7, cy - 0.6, r * 0.65, r * 0.65))
    _fill(p, puff, c["tail"], line, 0.8)


def _bunny_head(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    blink: bool,
    look: float,
    happy: bool,
    ang_back: float,
    ang_front: float,
    sleeping: bool = False,
) -> None:
    c = BUNNY
    dx = 0.6 * look
    _bunny_ears(p, hx, hy, line, ang_back, ang_front)
    _fill(p, _ellipse(hx, hy, 4.6, 4.2), c["body"], line)
    _fill(p, _ellipse(hx + 1.8, hy + 1.6, 2.3, 1.5), c["shade"], None)
    spots = ((hx - 0.7 + dx, hy - 0.3), (hx + 2.1 + dx, hy - 0.3))
    if sleeping:
        _closed_eyes(p, spots, c["eye"])
    else:
        _eyes(p, spots, c["eye"], blink, happy, r=0.88)
    _blush(p, ((hx - 2.0, hy + 1.1), (hx + 3.0, hy + 1.1)), c["blush"], 145 if happy else 100)
    # Pink Y-nose
    _fill(p, _poly((hx + 2.8, hy + 0.8), (hx + 4.0, hy + 0.8), (hx + 3.4, hy + 1.55)), c["nose"], None)
    p.setPen(_pen(c["nose"], 0.52))
    p.drawLine(QPointF(hx + 3.4, hy + 1.55), QPointF(hx + 3.4, hy + 2.2))


def _bunny(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = BUNNY
    line = c["line_dark"] if dark else c["line"]

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.5)
        ry = 4.6 * breathe
        _bunny_tail(p, 7.6, 20.6, line, 2.1)
        _fill(p, _ellipse(15.2, 24.0 - ry, 8.6, ry), c["body"], line)
        _fill(p, _ellipse(15.2, 24.0 - ry * 0.45, 5.8, ry * 0.45), c["shade"], None)
        _bunny_head(p, 22.0, 18.2, line, blink, 0.0, False, -72.0, -56.0, sleeping=True)
        return

    if pose in ("walk", "run"):
        # Bunnies hop instead of walking!
        run = pose == "run"
        phase = t * (13.5 if run else 7.8)
        arc = abs(math.sin(phase))
        lift = (3.4 if run else 2.2) * arc
        tilt = (-12.0 if run else -7.0) * math.cos(phase)
        ear_trail = (-48.0 if run else -28.0) - 18.0 * arc
        p.save()
        p.translate(16.0, 21.0 - lift)
        p.rotate(tilt)
        p.translate(-16.0, -21.0)
        _bunny_tail(p, 8.2, 17.6, line, 2.0)
        # Extended kicking hind leg + front paws anchored to torso
        hind = _ellipse(10.6 - 1.1 * arc, 21.2 + 0.5 * arc, 3.5, 1.45)
        _fill(p, hind, c["body"], line)
        _fill(p, _rrect(18.2 + 0.6 * arc, 18.8, 2.2, 3.6, 1.0), c["body"], line)
        _fill(p, _ellipse(15.2, 16.8, 7.2, 4.6), c["body"], line)
        _fill(p, _ellipse(15.6, 19.0, 4.6, 1.6), c["shade"], None)
        _bunny_head(p, 21.8, 12.0, line, blink, look, happy or run, ear_trail - 12.0, ear_trail)
        p.restore()
        return

    if pose in ("play", "bow"):
        wiggle = math.sin(t * 10.0)
        _bunny_tail(p, 8.4, 15.8, line, 2.1)
        _fill(p, _ellipse(12.2, 22.4, 3.4, 1.4), c["body"], line)
        p.save()
        p.translate(15.0, 17.2)
        p.rotate(14.0)
        _fill(p, _ellipse(0.0, 0.0, 6.8, 4.5), c["body"], line)
        p.restore()
        _fill(p, _rrect(19.0, 21.5 - max(0.0, wiggle) * 1.6, 5.2, 2.2, 1.0), c["body"], line)
        _bunny_head(p, 22.2, 14.8, line, blink, look, True, -28.0 + 12.0 * wiggle, 10.0 - 12.0 * wiggle)
        return

    if pose == "hop":
        lift = 2.6
        p.save()
        p.translate(0.0, -lift)
        _bunny_tail(p, 9.0, 18.2, line, 2.0)
        _fill(p, _ellipse(11.2, 22.0, 3.3, 1.45), c["body"], line)
        _fill(p, _ellipse(15.4, 17.2, 6.6, 4.8), c["body"], line)
        _fill(p, _rrect(18.8, 18.8, 2.2, 3.8, 1.0), c["body"], line)
        _bunny_head(p, 20.8, 11.4, line, blink, look, True, -34.0, -14.0)
        p.restore()
        return

    if pose == "happy":
        bounce = 0.7 * abs(math.sin(t * 7.5))
        flap = 16.0 * math.sin(t * 7.5)
        _bunny_tail(p, 10.6, 20.8 - bounce, line, 2.1)
        _fill(p, _ellipse(16.4, 22.6 - bounce * 0.4, 4.2, 1.45), c["body"], line)
        _fill(p, _ellipse(16.6, 17.0 - bounce, 5.4, 5.8), c["body"], line)
        _fill(p, _ellipse(18.2, 17.6 - bounce, 2.6, 3.6), c["shade"], None)
        # Cute lifted front paws
        _fill(p, _ellipse(19.6, 15.8 - bounce, 1.4, 0.9), c["body"], line, 0.72)
        _fill(p, _ellipse(20.6, 17.2 - bounce, 1.4, 0.9), c["body"], line, 0.72)
        _bunny_head(p, 18.2, 10.4 - bounce, line, blink, look, True, -18.0 - flap, 12.0 + flap)
        return

    # sit
    ear_flop = 6.0 * math.sin(t * 2.0)
    _bunny_tail(p, 9.2, 20.6, line, 2.2)
    trunk = _ellipse(15.2, 18.2, 6.2, 5.5).united(_ellipse(18.0, 16.4, 4.2, 5.2))
    _fill(p, trunk, c["body"], line)
    _fill(p, _ellipse(15.2, 22.6, 3.8, 1.35), c["body"], line)
    _fill(p, _rrect(18.2, 18.6, 2.1, 5.2, 1.0), c["body"], line)
    _bunny_head(p, 19.6, 11.0, line, blink, look, happy, -20.0 + ear_flop, 8.0 - ear_flop * 0.6)


# ---------------------------------------------------------------------------------------------- 4. fox
def _fox_tail(
    p: QtGui.QPainter,
    base: QPointF,
    c1: QPointF,
    c2: QPointF,
    tip: QPointF,
    line: str,
    width: float = 3.9,
) -> None:
    c = FOX
    path = QtGui.QPainterPath(base)
    path.cubicTo(c1, c2, tip)
    _stroke(p, path, c["body"], width, line, 0.82)
    # Bushy white tail tip
    tip_path = QtGui.QPainterPath(path.pointAtPercent(0.66))
    tip_path.quadTo(path.pointAtPercent(0.84), tip)
    _stroke(p, tip_path, c["cream"], width * 0.88, None)
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(c["cream"]))
    p.drawEllipse(tip, width * 0.44, width * 0.44)


def _fox_head(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    blink: bool,
    look: float,
    happy: bool,
    sleeping: bool = False,
) -> None:
    c = FOX
    dx = 0.65 * look
    # Tall pointed ears with dark tips
    ear_l = _poly((hx - 4.2, hy - 2.0), (hx - 4.4, hy - 7.8), (hx - 0.8, hy - 4.4))
    ear_r = _poly((hx + 0.6, hy - 4.5), (hx + 3.8, hy - 7.9), (hx + 4.4, hy - 2.2))
    _fill(p, ear_l, c["body"], line, 0.82)
    _fill(p, ear_r, c["body"], line, 0.82)
    _fill(p, _poly((hx - 4.3, hy - 5.2), (hx - 4.4, hy - 7.7), (hx - 2.6, hy - 6.0)), c["dark"], None)
    _fill(p, _poly((hx + 2.2, hy - 6.0), (hx + 3.8, hy - 7.8), (hx + 4.1, hy - 5.1)), c["dark"], None)
    _fill(p, _poly((hx - 3.6, hy - 2.8), (hx - 3.6, hy - 5.2), (hx - 1.6, hy - 4.0)), c["ear_in"], None)
    # Sleek tapered fox head with fluffy cheek ruffs
    head = QtGui.QPainterPath(QPointF(hx - 4.9, hy + 0.4))
    head.cubicTo(QPointF(hx - 5.0, hy - 4.4), QPointF(hx + 3.6, hy - 4.6), QPointF(hx + 4.8, hy - 0.6))
    head.lineTo(QPointF(hx + 6.6, hy + 1.1))
    head.quadTo(QPointF(hx + 4.8, hy + 3.6), QPointF(hx + 0.2, hy + 3.8))
    head.quadTo(QPointF(hx - 4.2, hy + 3.6), QPointF(hx - 4.9, hy + 0.4))
    head.closeSubpath()
    _fill(p, head, c["body"], line)
    # Crisp white cheek & lower muzzle mask
    cheek = QtGui.QPainterPath(QPointF(hx - 4.3, hy + 1.1))
    cheek.quadTo(QPointF(hx - 1.5, hy + 0.4), QPointF(hx + 1.4, hy + 1.4))
    cheek.quadTo(QPointF(hx + 4.0, hy + 0.5), QPointF(hx + 5.9, hy + 1.2))
    cheek.quadTo(QPointF(hx + 4.2, hy + 3.4), QPointF(hx + 0.2, hy + 3.5))
    cheek.quadTo(QPointF(hx - 3.5, hy + 3.3), QPointF(hx - 4.3, hy + 1.1))
    cheek.closeSubpath()
    _fill(p, cheek, c["cream"], None)
    # Eyes
    spots = ((hx - 0.8 + dx, hy - 0.4), (hx + 2.1 + dx, hy - 0.4))
    if sleeping:
        _closed_eyes(p, spots, c["eye"])
    else:
        _eyes(p, spots, c["eye"], blink, happy, r=0.86)
    if happy:
        _blush(p, ((hx - 2.3, hy + 1.2), (hx + 3.1, hy + 1.2)), c["blush"], 135)
    # Dark button nose at tip of sleek muzzle
    _fill(p, _ellipse(hx + 6.35, hy + 0.95, 0.82, 0.65), c["nose"], None)


def _fox(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = FOX
    line = c["line_dark"] if dark else c["line"]
    sway = math.sin(t * 2.5) * 1.5

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.6)
        ry = 4.6 * breathe
        _fill(p, _ellipse(14.8, 24.0 - ry, 9.4, ry), c["body"], line)
        _fox_head(p, 20.6, 17.8, line, blink, 0.0, False, sleeping=True)
        # Classic firefox curled bushy tail tucked over nose
        _fox_tail(
            p,
            QPointF(6.4, 20.2),
            QPointF(8.4, 23.9),
            QPointF(17.6, 23.8),
            QPointF(24.6, 20.6),
            line,
            width=3.8,
        )
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (18.0 if run else 9.5)
        bob = (0.45 if run else 0.28) * math.sin(phase * 2.0)
        _fox_tail(
            p,
            QPointF(8.8, 14.6),
            QPointF(5.2, 13.6 + (0.0 if run else sway * 0.3)),
            QPointF(2.8, 13.0 + sway * 0.4),
            QPointF(1.4, 14.2 - sway * 0.4),
            line,
            width=3.6,
        )
        _legs_simple(p, (9.4, 11.6, 17.6, 19.8), 16.0, c["dark"], line, phase, width=2.0, amp=1.6 if run else 1.15)
        _fill(p, _ellipse(15.0, 14.8 + bob * 0.5, 7.6, 4.1), c["body"], line)
        _fill(p, _ellipse(15.6, 17.1 + bob * 0.5, 4.8, 1.5), c["cream"], None)
        _fox_head(p, 22.8, 10.4 + bob, line, blink, look, happy)
        return

    if pose in ("play", "bow"):
        pat = max(0.0, math.sin(t * 10.0)) * 1.6
        _fox_tail(
            p,
            QPointF(8.0, 12.6),
            QPointF(4.2, 9.0),
            QPointF(4.4 + sway, 4.6),
            QPointF(7.2 + sway, 3.0),
            line,
            width=3.6,
        )
        _legs_simple(p, (8.6, 10.8), 14.2, c["dark"], line, None, width=2.0)
        p.save()
        p.translate(14.8, 16.0)
        p.rotate(16.0)
        _fill(p, _ellipse(0.0, 0.0, 7.6, 4.1), c["body"], line)
        _fill(p, _ellipse(0.8, 2.0, 4.6, 1.3), c["cream"], None)
        p.restore()
        _fill(p, _rrect(16.4, 21.6, 6.8, 2.2, 1.0), c["dark"], line)
        _fill(p, _rrect(17.6, 21.3 - pat, 6.4, 2.1, 1.0), c["dark"], line)
        _fox_head(p, 22.6, 14.6, line, blink, look, True)
        return

    if pose == "hop":
        lift = 2.0
        _fox_tail(
            p,
            QPointF(9.6, 16.8 - lift),
            QPointF(4.6, 15.6 - lift),
            QPointF(2.6, 11.4 - lift),
            QPointF(5.2, 8.6 - lift),
            line,
            width=3.6,
        )
        _legs_simple(p, (10.2, 12.6, 17.6, 20.0), 17.6 - lift, c["dark"], line, None, width=2.0, bottom=22.6)
        _fill(p, _ellipse(15.2, 15.4 - lift, 7.2, 4.2), c["body"], line)
        _fill(p, _ellipse(15.8, 17.4 - lift, 4.4, 1.4), c["cream"], None)
        _fox_head(p, 22.2, 10.6 - lift, line, blink, look, True)
        return

    # sit and happy
    bounce = 0.55 * abs(math.sin(t * 7.5)) if pose == "happy" else 0.0
    wag = 2.4 * math.sin(t * (11.0 if (happy or pose == "happy") else 2.5))
    _fox_tail(
        p,
        QPointF(11.4, 21.8 - bounce * 0.4),
        QPointF(4.6, 22.8 - bounce * 0.4),
        QPointF(2.0 + wag * 0.4, 17.0 - bounce * 0.4),
        QPointF(4.8 + wag, 11.8 - bounce * 0.4),
        line,
        width=3.9,
    )
    trunk = _ellipse(15.0, 17.8 - bounce, 6.0, 5.8).united(_ellipse(18.2, 16.0 - bounce, 3.8, 5.8))
    _fill(p, trunk, c["body"], line)
    _fill(p, _ellipse(19.0, 16.6 - bounce, 2.3, 4.0), c["cream"], None)
    _legs_simple(p, (16.8, 19.2), 17.6 - bounce * 0.4, c["dark"], line, None, width=2.0)
    _fox_head(p, 19.4, 10.0 - bounce, line, blink, look, happy or pose == "happy")


# ---------------------------------------------------------------------------------------------- 5. hamster
def _hamster_head_features(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    blink: bool,
    look: float,
    happy: bool,
    sleeping: bool = False,
    cheek_puff: float = 0.0,
) -> None:
    c = HAMSTER
    dx = 0.6 * look
    # Tiny round cupped ears
    for ex in (hx - 4.0, hx + 3.2):
        _fill(p, _ellipse(ex, hy - 3.6, 1.65, 1.55), c["body"], line, 0.8)
        _fill(p, _ellipse(ex, hy - 3.5, 0.9, 0.85), c["inner"], None)
    # Plump chubby hamster head with rosy puffed cheeks
    _fill(p, _ellipse(hx, hy, 5.4 + cheek_puff * 0.5, 4.6), c["body"], line)
    # Oversized cream puffed cheeks!
    _fill(p, _ellipse(hx - 2.6 - cheek_puff * 0.5, hy + 1.5, 2.5 + cheek_puff * 0.45, 2.0 + cheek_puff * 0.3), c["belly"], None)
    _fill(p, _ellipse(hx + 3.2 + cheek_puff * 0.5, hy + 1.5, 2.4 + cheek_puff * 0.45, 2.0 + cheek_puff * 0.3), c["belly"], None)
    _fill(p, _ellipse(hx + 0.6, hy + 1.9, 2.4, 1.7), c["belly"], None)
    # Rosy cheek blushes
    _blush(
        p,
        ((hx - 3.1 - cheek_puff * 0.35, hy + 1.4), (hx + 3.7 + cheek_puff * 0.35, hy + 1.4)),
        c["blush"],
        180 if (happy or cheek_puff > 0.1) else 130,
    )
    # Eyes
    spots = ((hx - 1.2 + dx, hy - 0.5), (hx + 2.1 + dx, hy - 0.5))
    if sleeping:
        _closed_eyes(p, spots, c["eye"])
    else:
        _eyes(p, spots, c["eye"], blink, happy, r=0.9)
    # Tiny pink button nose & `:3` mouth
    _fill(p, _ellipse(hx + 0.95, hy + 0.8, 0.68, 0.52), c["nose"], None)
    p.setPen(_pen(c["line"], 0.52))
    p.setBrush(Qt.NoBrush)
    m1 = QtGui.QPainterPath(QPointF(hx + 0.05, hy + 1.6))
    m1.quadTo(QPointF(hx + 0.5, hy + 2.2), QPointF(hx + 0.95, hy + 1.55))
    m1.quadTo(QPointF(hx + 1.4, hy + 2.2), QPointF(hx + 1.85, hy + 1.6))
    p.drawPath(m1)


def _hamster(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = HAMSTER
    line = c["line_dark"] if dark else c["line"]

    if pose == "sleep":
        breathe = 1.0 + 0.05 * math.sin(t * 1.7)
        ry = 5.4 * breathe
        # Tiny tail nub
        _fill(p, _ellipse(7.8, 21.8, 1.25, 1.15), c["belly"], line, 0.72)
        _fill(p, _ellipse(15.8, 24.0 - ry, 8.2, ry), c["body"], line)
        _fill(p, _ellipse(16.6, 24.0 - ry * 0.42, 5.6, ry * 0.45), c["belly"], None)
        _hamster_head_features(p, 21.4, 18.2, line, blink, 0.0, False, sleeping=True, cheek_puff=0.2)
        _fill(p, _ellipse(21.2, 22.8, 1.4, 0.8), c["paw"], line, 0.62)
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (20.0 if run else 12.0)
        wobble = (4.5 if run else 2.5) * math.sin(phase)
        bob = 0.35 * abs(math.sin(phase))
        p.save()
        p.translate(16.0, 22.0 - bob)
        p.rotate(wobble)
        p.translate(-16.0, -22.0)
        # Tiny cotton nub tail
        _fill(p, _ellipse(7.2, 18.2, 1.2, 1.1), c["belly"], line, 0.72)
        # Rapidly scurrying tiny pink feet
        _legs_simple(p, (10.4, 12.6, 17.6, 19.8), 20.6, c["paw"], line, phase, width=1.9, amp=1.6 if run else 1.0)
        # Chubby oval hamster body
        _fill(p, _ellipse(15.2, 17.2, 7.4, 5.2), c["body"], line)
        _fill(p, _ellipse(15.8, 19.2, 5.0, 2.5), c["belly"], None)
        _hamster_head_features(p, 21.2, 14.2, line, blink, look, happy or run, cheek_puff=0.35)
        p.restore()
        return

    if pose in ("play", "bow"):
        wiggle = math.sin(t * 11.0)
        _fill(p, _ellipse(8.0, 17.4, 1.25, 1.15), c["belly"], line, 0.72)
        _fill(p, _ellipse(12.2, 22.6, 1.8, 1.0), c["paw"], line, 0.7)
        p.save()
        p.translate(15.4, 17.6)
        p.rotate(12.0)
        _fill(p, _ellipse(0.0, 0.0, 7.0, 5.1), c["body"], line)
        _fill(p, _ellipse(0.6, 2.2, 4.6, 2.1), c["belly"], None)
        p.restore()
        _fill(p, _ellipse(21.2, 22.2 - max(0.0, wiggle) * 1.4, 1.7, 1.0), c["paw"], line, 0.7)
        _hamster_head_features(p, 21.4, 15.2, line, blink, look, True, cheek_puff=0.55)
        return

    if pose == "hop":
        lift = 2.4
        p.save()
        p.translate(0.0, -lift)
        _fill(p, _ellipse(9.2, 19.2, 1.2, 1.1), c["belly"], line, 0.72)
        for px, py in ((11.4, 21.8), (19.6, 21.8), (11.6, 16.4), (21.6, 16.4)):
            _fill(p, _ellipse(px, py, 1.45, 0.95), c["paw"], line, 0.68)
        _fill(p, _ellipse(16.2, 17.2, 6.4, 5.8), c["body"], line)
        _fill(p, _ellipse(17.2, 18.2, 4.0, 4.2), c["belly"], None)
        _hamster_head_features(p, 17.4, 11.6, line, blink, look, True, cheek_puff=0.5)
        p.restore()
        return

    # sit and happy (super round chubby upright hamster!)
    is_happy = happy or pose == "happy"
    bounce = 0.6 * abs(math.sin(t * 8.5)) if pose == "happy" else 0.0
    puff = 0.85 if pose == "happy" else (0.45 if happy else 0.25)
    wiggle = 4.5 * math.sin(t * 8.5) if pose == "happy" else 0.0
    p.save()
    if wiggle:
        p.translate(16.2, 23.8)
        p.rotate(wiggle)
        p.translate(-16.2, -23.8 - bounce)
    # Tiny round tail nub
    _fill(p, _ellipse(9.8, 21.2, 1.25, 1.15), c["belly"], line, 0.72)
    # Plump round chubby torso
    _fill(p, _ellipse(16.2, 17.8, 6.5, 6.0), c["body"], line)
    _fill(p, _ellipse(17.4, 18.6, 4.2, 4.4), c["belly"], None)
    # Tiny pink hind feet resting on y = 24
    _fill(p, _ellipse(13.2, 23.0, 1.85, 0.95), c["paw"], line, 0.7)
    _fill(p, _ellipse(19.2, 23.0, 1.85, 0.95), c["paw"], line, 0.7)
    # Tiny pink front paws held near tummy (or raised happily!)
    py_paw = 15.8 if pose == "happy" else 17.6
    _fill(p, _ellipse(14.8, py_paw, 1.35, 0.95), c["paw"], line, 0.68)
    _fill(p, _ellipse(19.8, py_paw, 1.35, 0.95), c["paw"], line, 0.68)
    _hamster_head_features(p, 17.2, 11.2, line, blink, look, is_happy, cheek_puff=puff)
    p.restore()


# ---------------------------------------------------------------------------------------------- 6. axolotl
def _axo_gills(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    flutter: float,
) -> None:
    c = AXOLOTL
    # 3 frilly coral external gill stalks on each side of the head!
    for side in (-1.0, 1.0):
        base_x = hx + side * 4.2
        for k, base_deg in enumerate((-32.0, 2.0, 34.0)):
            ang = math.radians(base_deg + side * flutter * (1.0 + 0.15 * k))
            stalk_len = 3.2 if k == 1 else 2.75
            ex = base_x + side * stalk_len * math.cos(ang)
            ey = hy - 0.5 + stalk_len * math.sin(ang)
            stalk = QtGui.QPainterPath(QPointF(base_x, hy - 0.5 + (k - 1) * 0.9))
            stalk.quadTo(QPointF((base_x + ex) * 0.5, (hy - 0.5 + ey) * 0.5 - 0.4), QPointF(ex, ey))
            _stroke(p, stalk, c["gill"], 1.35, line, 0.45)
            # Little feathery gill fronds along each stalk
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(c["gill_hi"]))
            for frac in (0.45, 0.78, 1.0):
                pt = stalk.pointAtPercent(frac)
                p.drawEllipse(pt, 0.62, 0.52)


def _axo_head(
    p: QtGui.QPainter,
    hx: float,
    hy: float,
    line: str,
    blink: bool,
    look: float,
    happy: bool,
    flutter: float,
    sleeping: bool = False,
) -> None:
    c = AXOLOTL
    dx = 0.6 * look
    _axo_gills(p, hx, hy, line, flutter)
    # Wide soft pastel-pink smiling axolotl head
    _fill(p, _ellipse(hx, hy, 5.1, 4.1), c["body"], line)
    _fill(p, _ellipse(hx + 0.4, hy + 1.5, 3.2, 1.4), c["hi"], None)
    # Wide-set shiny dark eyes
    spots = ((hx - 1.5 + dx, hy - 0.5), (hx + 2.2 + dx, hy - 0.5))
    if sleeping:
        _closed_eyes(p, spots, c["eye"])
    else:
        _eyes(p, spots, c["eye"], blink, happy, r=0.88)
    _blush(p, ((hx - 2.6, hy + 0.8), (hx + 3.2, hy + 0.8)), c["blush"], 145 if happy else 95)
    # Iconic wide gentle axolotl smile!
    p.setPen(_pen(c["eye"], 0.62))
    p.setBrush(Qt.NoBrush)
    smile = QtGui.QPainterPath(QPointF(hx - 1.1, hy + 1.25))
    smile.quadTo(QPointF(hx + 0.6, hy + (2.55 if happy else 2.15)), QPointF(hx + 2.3, hy + 1.2))
    p.drawPath(smile)


def _axo_tail(
    p: QtGui.QPainter,
    base: QPointF,
    mid: QPointF,
    tip: QPointF,
    line: str,
) -> None:
    c = AXOLOTL
    # Translucent outer tail fin membrane with soft rounded salamander curve
    fin = QtGui.QPainterPath(QPointF(base.x(), base.y() - 2.3))
    fin.quadTo(QPointF(mid.x(), mid.y() - 2.8), tip)
    fin.quadTo(QPointF(mid.x(), mid.y() + 2.3), QPointF(base.x(), base.y() + 1.9))
    fin.closeSubpath()
    _fill(p, fin, c["fin"], line, 0.72)
    # Tapered inner tail core
    core = QtGui.QPainterPath(QPointF(base.x(), base.y() - 1.1))
    core.quadTo(QPointF(mid.x(), mid.y() - 0.9), tip)
    core.quadTo(QPointF(mid.x(), mid.y() + 0.9), QPointF(base.x(), base.y() + 1.1))
    core.closeSubpath()
    _fill(p, core, c["body"], None)


def _axolotl(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = AXOLOTL
    line = c["line_dark"] if dark else c["line"]
    flutter = 9.0 * math.sin(t * (7.5 if happy else 2.8))
    wiggle = math.sin(t * 6.0)

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.5)
        ry = 4.0 * breathe
        _axo_tail(p, QPointF(9.6, 20.4), QPointF(4.8, 22.6), QPointF(2.8, 19.8), line)
        _fill(p, _ellipse(14.8, 24.0 - ry, 7.8, ry), c["body"], line)
        _fill(p, _ellipse(15.2, 24.0 - ry * 0.4, 5.2, ry * 0.42), c["hi"], None)
        _axo_head(p, 21.8, 19.0, line, blink, 0.0, False, 3.0 * math.sin(t * 1.5), sleeping=True)
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (16.0 if run else 9.0)
        wave = math.sin(phase)
        lift = 1.2 if run else 0.0
        _axo_tail(
            p,
            QPointF(9.4, 17.6 - lift),
            QPointF(5.2, 16.8 - lift + 1.6 * wave),
            QPointF(1.6, 17.4 - lift - 2.0 * wave),
            line,
        )
        _legs_simple(
            p,
            (10.8, 13.0, 17.2, 19.4),
            19.8 - lift,
            c["body"],
            line,
            phase,
            width=1.9,
            amp=1.35 if run else 0.95,
            bottom=UNIT_H - lift * 0.6,
        )
        _fill(p, _ellipse(15.0, 17.6 - lift + 0.3 * wave, 6.8, 3.6), c["body"], line)
        _fill(p, _ellipse(15.4, 19.4 - lift + 0.3 * wave, 4.6, 1.3), c["hi"], None)
        _axo_head(p, 22.0, 14.4 - lift + 0.3 * wave, line, blink, look, happy or run, 12.0 * wave)
        return

    if pose in ("play", "bow"):
        pat = max(0.0, math.sin(t * 10.0)) * 1.4
        _axo_tail(p, QPointF(9.4, 16.6), QPointF(4.8, 13.6), QPointF(3.6 + wiggle * 1.2, 9.6), line)
        _legs_simple(p, (10.2, 12.4), 19.2, c["body"], line, None, width=1.9)
        p.save()
        p.translate(15.0, 17.8)
        p.rotate(11.0)
        _fill(p, _ellipse(0.0, 0.0, 6.6, 3.6), c["body"], line)
        _fill(p, _ellipse(0.4, 1.5, 4.4, 1.2), c["hi"], None)
        p.restore()
        _fill(p, _rrect(17.2, 21.6, 5.0, 2.0, 0.95), c["body"], line)
        _fill(p, _rrect(18.2, 21.4 - pat, 4.8, 1.9, 0.9), c["body"], line)
        _axo_head(p, 21.8, 15.6, line, blink, look, True, 14.0 * math.sin(t * 10.0))
        return

    if pose == "hop":
        lift = 2.2
        p.save()
        p.translate(0.0, -lift)
        _axo_tail(p, QPointF(9.8, 18.0), QPointF(5.2, 16.2), QPointF(2.2, 13.2), line)
        for lx in (11.2, 13.4, 17.4, 19.4):
            _fill(p, _ellipse(lx, 21.4, 1.15, 1.35), c["body"], line, 0.72)
        _fill(p, _ellipse(15.2, 17.4, 6.5, 3.8), c["body"], line)
        _fill(p, _ellipse(15.6, 19.0, 4.4, 1.3), c["hi"], None)
        _axo_head(p, 21.4, 13.6, line, blink, look, True, 14.0)
        p.restore()
        return

    # sit and happy
    bounce = 0.6 * abs(math.sin(t * 7.5)) if pose == "happy" else 0.0
    tail_wave = 1.6 * math.sin(t * (7.5 if pose == "happy" else 2.4))
    _axo_tail(
        p,
        QPointF(10.6, 20.6 - bounce * 0.5),
        QPointF(5.0, 21.2 - bounce * 0.5 + tail_wave * 0.5),
        QPointF(2.8, 15.6 - bounce * 0.5 - tail_wave),
        line,
    )
    _legs_simple(p, (11.4, 13.8, 17.2, 19.6), 20.2 - bounce * 0.4, c["body"], line, None, width=1.9)
    _fill(p, _ellipse(15.6, 18.2 - bounce, 6.4, 4.3), c["body"], line)
    _fill(p, _ellipse(16.6, 19.6 - bounce, 4.2, 1.8), c["hi"], None)
    _axo_head(p, 20.4, 13.0 - bounce, line, blink, look, happy or pose == "happy", flutter)


# ---------------------------------------------------------------------------------------------- public API
def paint_body(
    p: QtGui.QPainter,
    kind: str,
    pose: str,
    t: float,
    blink: bool,
    look: float,
    dark: bool,
    happy: bool,
) -> None:
    """Draw one of the 6 Cute Animals species in 32 x 24 unit coordinates."""
    p.save()
    try:
        if kind == "red_panda":
            _red_panda(p, pose, t, blink, look, happy, dark)
        elif kind == "bunny":
            _bunny(p, pose, t, blink, look, happy, dark)
        elif kind == "fox":
            _fox(p, pose, t, blink, look, happy, dark)
        elif kind == "hamster":
            _hamster(p, pose, t, blink, look, happy, dark)
        elif kind == "axolotl":
            _axolotl(p, pose, t, blink, look, happy, dark)
        else:
            _capybara(p, pose, t, blink, look, happy, dark)
    finally:
        p.restore()


def head_anchor(
    kind: str,
    pose: str,
    t: float,
) -> tuple[float, float, float, float, tuple[float, float], tuple[float, float] | None]:
    """Return (cx, cy, tilt_deg, scale, eye_l, eye_r) in 32 x 24 unit coords for hats & shades."""
    if kind == "capybara":
        if pose == "sleep":
            hy = 17.6 + 0.18 * math.sin(t * 1.5)
            return (22.6, hy - 3.9, 3.0, 0.90, (22.3, hy - 0.8), (24.9, hy - 0.8))
        if pose in ("walk", "run"):
            phase = t * (15.0 if pose == "run" else 7.5)
            bob = (0.45 if pose == "run" else 0.25) * math.sin(phase * 2.0)
            hy = 11.4 + bob
            return (22.2, hy - 3.9, 2.0, 0.92, (21.9, hy - 0.8), (24.5, hy - 0.8))
        if pose in ("play", "bow"):
            return (22.6, 10.3, 8.0, 0.92, (22.3, 13.4), (24.9, 13.4))
        if pose == "hop":
            return (21.6, 5.1, -4.0, 0.92, (21.3, 8.2), (23.9, 8.2))
        bounce = 0.55 * abs(math.sin(t * 6.5)) if pose == "happy" else 0.15 * math.sin(t * 2.0)
        tilt = 3.5 * math.sin(t * 6.5) if pose == "happy" else 0.0
        hx, hy = 21.0, 10.8 - bounce
        cx, cy = _rot_pt(hx - 0.2, hy - 3.9, 15.5, 23.8, tilt) if tilt else (hx - 0.2, hy - 3.9)
        e1 = _rot_pt(hx - 0.5, hy - 0.8, 15.5, 23.8, tilt) if tilt else (hx - 0.5, hy - 0.8)
        e2 = _rot_pt(hx + 2.1, hy - 0.8, 15.5, 23.8, tilt) if tilt else (hx + 2.1, hy - 0.8)
        return (cx, cy, tilt, 0.94, e1, e2)

    if kind == "red_panda":
        if pose == "sleep":
            return (21.8, 13.2, 4.0, 0.88, (20.8, 17.4), (24.0, 17.4))
        if pose in ("walk", "run"):
            phase = t * (17.0 if pose == "run" else 9.0)
            bob = (0.45 if pose == "run" else 0.28) * math.sin(phase * 2.0)
            hy = 10.6 + bob
            return (23.0, hy - 4.4, 2.0, 0.94, (22.0, hy - 0.2), (25.2, hy - 0.2))
        if pose in ("play", "bow"):
            return (22.8, 10.2, 9.0, 0.94, (21.8, 14.4), (25.0, 14.4))
        if pose == "happy":
            wiggle = 5.0 * math.sin(t * 8.0)
            bounce = 0.5 * abs(math.sin(t * 8.0))
            cx, cy = _rot_pt(16.8, 4.8 - bounce, 16.5, 23.8, wiggle)
            e1 = _rot_pt(15.8, 9.0 - bounce, 16.5, 23.8, wiggle)
            e2 = _rot_pt(19.0, 9.0 - bounce, 16.5, 23.8, wiggle)
            return (cx, cy, wiggle, 0.95, e1, e2)
        if pose == "hop":
            return (19.2, 3.6, -3.0, 0.94, (18.2, 7.6), (21.4, 7.6))
        return (19.6, 5.4, 0.0, 0.96, (18.6, 9.6), (21.8, 9.6))

    if kind == "bunny":
        if pose == "sleep":
            return (22.0, 14.2, 4.0, 0.86, (21.3, 17.9), (24.1, 17.9))
        if pose in ("walk", "run"):
            run = pose == "run"
            phase = t * (13.5 if run else 7.8)
            arc = abs(math.sin(phase))
            lift = (3.4 if run else 2.2) * arc
            tilt = (-12.0 if run else -7.0) * math.cos(phase)
            cx, cy = _rot_pt(21.8, 8.0, 16.0, 21.0, tilt)
            e1 = _rot_pt(21.1, 11.7, 16.0, 21.0, tilt)
            e2 = _rot_pt(23.9, 11.7, 16.0, 21.0, tilt)
            return (cx, cy - lift, tilt, 0.88, (e1[0], e1[1] - lift), (e2[0], e2[1] - lift))
        if pose in ("play", "bow"):
            return (22.2, 10.8, 8.0, 0.88, (21.5, 14.5), (24.3, 14.5))
        if pose == "hop":
            return (20.8, 4.8, -4.0, 0.88, (20.1, 8.5), (22.9, 8.5))
        if pose == "happy":
            bounce = 0.7 * abs(math.sin(t * 7.5))
            return (18.2, 6.4 - bounce, 0.0, 0.90, (17.5, 10.1 - bounce), (20.3, 10.1 - bounce))
        return (19.6, 7.0, 0.0, 0.90, (18.9, 10.7), (21.7, 10.7))

    if kind == "fox":
        if pose == "sleep":
            return (20.6, 13.8, 4.0, 0.88, (19.8, 17.4), (22.7, 17.4))
        if pose in ("walk", "run"):
            phase = t * (18.0 if pose == "run" else 9.5)
            bob = (0.45 if pose == "run" else 0.28) * math.sin(phase * 2.0)
            hy = 10.4 + bob
            return (22.8, hy - 4.1, 2.0, 0.92, (22.0, hy - 0.4), (24.9, hy - 0.4))
        if pose in ("play", "bow"):
            return (22.6, 10.5, 10.0, 0.92, (21.8, 14.2), (24.7, 14.2))
        if pose == "hop":
            return (22.2, 4.5, -4.0, 0.92, (21.4, 8.2), (24.3, 8.2))
        bounce = 0.55 * abs(math.sin(t * 7.5)) if pose == "happy" else 0.0
        return (19.4, 5.9 - bounce, 0.0, 0.94, (18.6, 9.6 - bounce), (21.5, 9.6 - bounce))

    if kind == "hamster":
        if pose == "sleep":
            return (21.4, 13.8, 4.0, 0.88, (20.2, 17.7), (23.5, 17.7))
        if pose in ("walk", "run"):
            run = pose == "run"
            phase = t * (20.0 if run else 12.0)
            wobble = (4.5 if run else 2.5) * math.sin(phase)
            bob = 0.35 * abs(math.sin(phase))
            cx, cy = _rot_pt(21.2, 9.8, 16.0, 22.0, wobble)
            e1 = _rot_pt(20.0, 13.7, 16.0, 22.0, wobble)
            e2 = _rot_pt(23.3, 13.7, 16.0, 22.0, wobble)
            return (cx, cy - bob, wobble, 0.92, (e1[0], e1[1] - bob), (e2[0], e2[1] - bob))
        if pose in ("play", "bow"):
            return (21.4, 10.8, 8.0, 0.92, (20.2, 14.7), (23.5, 14.7))
        if pose == "hop":
            return (17.4, 4.8, 0.0, 0.94, (16.2, 8.7), (19.5, 8.7))
        bounce = 0.6 * abs(math.sin(t * 8.5)) if pose == "happy" else 0.0
        wiggle = 4.5 * math.sin(t * 8.5) if pose == "happy" else 0.0
        cx, cy = _rot_pt(17.2, 6.8 - bounce, 16.2, 23.8, wiggle) if wiggle else (17.2, 6.8 - bounce)
        e1 = _rot_pt(16.0, 10.7 - bounce, 16.2, 23.8, wiggle) if wiggle else (16.0, 10.7 - bounce)
        e2 = _rot_pt(19.3, 10.7 - bounce, 16.2, 23.8, wiggle) if wiggle else (19.3, 10.7 - bounce)
        return (cx, cy, wiggle, 0.94, e1, e2)

    # axolotl
    if pose == "sleep":
        return (21.8, 15.0, 4.0, 0.86, (20.3, 18.5), (24.0, 18.5))
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (16.0 if run else 9.0)
        wave = math.sin(phase)
        lift = 1.2 if run else 0.0
        hy = 14.4 - lift + 0.3 * wave
        return (22.0, hy - 4.0, 2.0, 0.90, (20.5, hy - 0.5), (24.2, hy - 0.5))
    if pose in ("play", "bow"):
        return (21.8, 11.6, 8.0, 0.90, (20.3, 15.1), (24.0, 15.1))
    if pose == "hop":
        return (21.4, 7.4, -3.0, 0.90, (19.9, 10.9), (23.6, 10.9))
    bounce = 0.6 * abs(math.sin(t * 7.5)) if pose == "happy" else 0.0
    return (20.4, 9.0 - bounce, 0.0, 0.92, (18.9, 12.5 - bounce), (22.6, 12.5 - bounce))


def trick_transform(
    p: QtGui.QPainter,
    kind: str,
    u: float,
) -> tuple[str, list[tuple[float, float, float, str]]]:
    """Apply signature trick transform for *kind* at progress *u* in 0..1 and return (draw_pose, extra_sparkles)."""
    u = max(0.0, min(1.0, float(u)))

    if kind == "capybara":
        # Zen stretch & bliss sigh
        if u < 0.36:
            f = math.sin(math.pi * (u / 0.36))
            p.translate(16.0, 23.6)
            p.scale(1.0 + 0.09 * f, 1.0 - 0.06 * f)
            p.translate(-16.0, -23.6)
            return ("bow", [(26.5, 5.2, 1.25, "#ffd966")])
        if u < 0.80:
            f = (u - 0.36) / 0.44
            swell = 1.0 + 0.055 * math.sin(math.pi * f)
            tilt = -4.5 * math.sin(math.pi * f)
            p.translate(16.5, 23.6)
            p.rotate(tilt)
            p.scale(swell, swell)
            p.translate(-16.5, -23.6)
            return ("happy", [(26.2, 4.6, 1.35, "#ffd966"), (7.2, 6.8, 1.05, "#a8e6cf")])
        return ("sit", [(25.8, 5.4, 1.1, "#ffd966")])

    if kind == "red_panda":
        # Adorable standing hands-up "scare" pose!
        if u < 0.18:
            f = u / 0.18
            p.translate(16.5, 23.6)
            p.scale(1.0 + 0.05 * f, 1.0 - 0.07 * f)
            p.translate(-16.5, -23.6)
            return ("bow", [(26.0, 6.0, 1.1, "#ff9e5e")])
        if u < 0.86:
            f = (u - 0.18) / 0.68
            pop = math.sin(math.pi * min(1.0, f * 1.4))
            wiggle = 8.5 * math.sin(f * math.pi * 5.0)
            p.translate(16.5, 23.6 - 1.2 * pop)
            p.rotate(wiggle)
            p.scale(0.96, 1.0 + 0.09 * pop)
            p.translate(-16.5, -23.6)
            return ("happy", [(26.5, 4.4, 1.35, "#ff9e5e"), (6.5, 5.2, 1.2, "#ffe066")])
        return ("sit", [(25.5, 5.2, 1.1, "#ffe066")])

    if kind == "bunny":
        # Joyful airborne binky jump!
        if u < 0.18:
            f = u / 0.18
            p.translate(16.0, 23.6)
            p.scale(1.0 + 0.08 * f, 1.0 - 0.10 * f)
            p.translate(-16.0, -23.6)
            return ("bow", [(25.8, 6.2, 1.15, "#ffb3d1")])
        if u < 0.82:
            f = (u - 0.18) / 0.64
            lift = math.sin(math.pi * f) * 5.8
            twist = 20.0 * math.sin(2.0 * math.pi * f)
            p.translate(16.0, 16.0 - lift)
            p.rotate(twist)
            p.translate(-16.0, -16.0)
            return ("hop", [(6.5, 5.0, 1.35, "#ffb3d1"), (26.2, 4.6, 1.3, "#ffe47a")])
        f = (u - 0.82) / 0.18
        sq = 1.0 - 0.08 * math.sin(math.pi * f)
        p.translate(16.0, 23.6)
        p.scale(1.0 / sq, sq)
        p.translate(-16.0, -23.6)
        return ("happy", [(26.0, 5.2, 1.2, "#ffe47a")])

    if kind == "fox":
        # Playful crouch-and-pounce leap!
        if u < 0.30:
            f = u / 0.30
            wiggle = 3.5 * math.sin(f * math.pi * 6.0)
            p.translate(16.0, 23.6)
            p.rotate(wiggle)
            p.scale(1.0 + 0.05 * f, 1.0 - 0.08 * f)
            p.translate(-16.0, -23.6)
            return ("bow", [(26.2, 6.4, 1.15, "#ffc847")])
        if u < 0.78:
            f = (u - 0.30) / 0.48
            lift = math.sin(math.pi * f) * 5.6
            pitch = -22.0 * math.cos(math.pi * f)
            dx = 2.0 * math.sin(math.pi * f)
            p.translate(16.0 + dx, 16.0 - lift)
            p.rotate(pitch)
            p.translate(-16.0, -16.0)
            return ("hop", [(27.0, 5.0, 1.35, "#ffc847"), (6.5, 7.6, 1.15, "#ff8b47")])
        f = (u - 0.78) / 0.22
        sq = 1.0 - 0.07 * math.sin(math.pi * f)
        p.translate(16.0, 23.6)
        p.scale(1.0 / sq, sq)
        p.translate(-16.0, -23.6)
        return ("happy", [(26.2, 5.4, 1.2, "#ffc847")])

    if kind == "hamster":
        # Adorable cheek-stuff happy wiggle!
        if u < 0.26:
            f = u / 0.26
            chew = math.sin(f * math.pi * 4.0)
            p.translate(16.2, 23.6)
            p.scale(1.0 + 0.06 * abs(chew), 1.0 - 0.04 * abs(chew))
            p.translate(-16.2, -23.6)
            return ("play", [(25.8, 6.0, 1.15, "#ffd95e")])
        if u < 0.84:
            f = (u - 0.26) / 0.58
            puff = math.sin(math.pi * f)
            wiggle = 9.0 * math.sin(f * math.pi * 6.0)
            p.translate(16.2, 23.6 - 0.8 * puff)
            p.rotate(wiggle)
            p.scale(1.0 + 0.13 * puff, 1.0 - 0.05 * puff)
            p.translate(-16.2, -23.6)
            return ("happy", [(6.5, 5.8, 1.25, "#ff9eb5"), (26.4, 5.2, 1.3, "#ffd95e")])
        return ("sit", [(25.8, 5.8, 1.15, "#ff9eb5")])

    # axolotl: joyful floating bubble-pop!
    if u < 0.22:
        f = u / 0.22
        p.translate(16.0, 23.6)
        p.scale(1.0 + 0.04 * f, 1.0 - 0.06 * f)
        p.translate(-16.0, -23.6)
        return ("play", [(26.2, 6.2, 1.15, "#7ce8ff")])
    if u < 0.82:
        f = (u - 0.22) / 0.60
        lift = math.sin(math.pi * f) * 4.4
        sway = 10.0 * math.sin(f * math.pi * 3.0)
        p.translate(16.0, 17.5 - lift)
        p.rotate(sway)
        p.translate(-16.0, -17.5)
        return ("hop", [(26.5, 4.4, 1.3, "#7ce8ff"), (6.8, 5.8, 1.15, "#ff9ec8")])
    return ("happy", [(26.0, 5.0, 1.2, "#7ce8ff")])


def paint_trick_overlay(p: QtGui.QPainter, kind: str, u: float, dark: bool) -> None:
    """Foreground trick FX in 32 x 24 unit coords."""
    u = max(0.0, min(1.0, float(u)))
    p.save()
    try:
        if kind == "capybara":
            # Zen onsen steam curls & serene golden yuzu sparkles
            steam_col = _alpha("#fff6e3" if dark else "#d8b48a", 210)
            p.setPen(_pen(steam_col.name(), 0.72))
            p.setBrush(Qt.NoBrush)
            for k, bx in enumerate((17.0, 21.0, 24.5)):
                rise = ((u * 1.4 + k * 0.28) % 1.0) * 5.0
                sy = 8.0 - rise
                wisp = QtGui.QPainterPath(QPointF(bx, sy + 2.8))
                wisp.cubicTo(QPointF(bx - 1.1, sy + 1.8), QPointF(bx + 1.1, sy + 0.9), QPointF(bx, sy))
                p.drawPath(wisp)
            _sparkle_4pt(p, 26.8, 4.2, 1.15 + 0.35 * math.sin(u * math.pi), "#ffd966")

        elif kind == "red_panda":
            # Cute comic "boo / fierce!" radial burst lines around raised paws
            burst = "#ffd166" if dark else "#e65b2e"
            p.setPen(_pen(burst, 0.75))
            p.setBrush(Qt.NoBrush)
            pulse = 0.8 + 0.4 * math.sin(u * math.pi * 4.0)
            for cx, cy, ang0 in ((8.0, 6.2, 210.0), (25.4, 6.0, -30.0)):
                for da in (-28.0, 0.0, 28.0):
                    a = math.radians(ang0 + da)
                    p.drawLine(
                        QPointF(cx + 1.2 * math.cos(a), cy + 1.2 * math.sin(a)),
                        QPointF(cx + (2.6 * pulse) * math.cos(a), cy + (2.6 * pulse) * math.sin(a)),
                    )
            _sparkle_4pt(p, 16.8, 2.6, 1.1, "#ffe066")

        elif kind == "bunny":
            # Joyful pastel binky stars & curved spring arcs
            arc_col = "#ffc2dc" if dark else "#e37aa6"
            p.setPen(_pen(arc_col, 0.75))
            p.setBrush(Qt.NoBrush)
            for sx, sy in ((8.5, 20.5), (23.5, 20.5)):
                arc = QtGui.QPainterPath(QPointF(sx - 1.6, sy))
                arc.quadTo(QPointF(sx, sy - 1.8), QPointF(sx + 1.6, sy))
                p.drawPath(arc)
            _sparkle_4pt(p, 7.2, 5.2, 1.3, "#ffb3d1")
            _sparkle_4pt(p, 25.8, 4.4, 1.35, "#ffe47a")
            _sparkle_4pt(p, 16.5, 2.5, 1.0, "#a8ebd2")

        elif kind == "fox":
            # Sleek pounce arc trail & playful spring dust puffs
            trail_col = "#ffd08a" if dark else "#d96c2b"
            p.setPen(_pen(trail_col, 0.78))
            p.setBrush(Qt.NoBrush)
            arc = QtGui.QPainterPath(QPointF(4.8, 19.5))
            arc.quadTo(QPointF(10.5, 11.2 - 2.0 * math.sin(u * math.pi)), QPointF(17.5, 9.8))
            p.drawPath(arc)
            puff_col = _alpha("#ffe8cc" if dark else "#e8b482", 190)
            p.setPen(Qt.NoPen)
            p.setBrush(puff_col)
            for px, py, pr in ((6.2, 21.8, 1.25), (8.4, 22.4, 1.0), (24.8, 22.2, 1.1)):
                p.drawEllipse(QPointF(px, py), pr, pr * 0.75)

        elif kind == "hamster":
            # Floating mini sunflower seeds & happy blush pops around puffed cheeks
            for k, (sx, sy) in enumerate(((7.2, 8.2), (25.6, 7.6), (11.2, 4.4))):
                dy = -1.6 * math.sin((u + k * 0.25) * math.pi)
                _fill(p, _ellipse(sx, sy + dy, 1.05, 0.65), "#4c515c", "#202329", 0.45)
                p.setPen(_pen("#f7f4eb", 0.35))
                p.drawLine(QPointF(sx - 0.6, sy + dy), QPointF(sx + 0.6, sy + dy))
            _sparkle_4pt(p, 26.2, 4.5, 1.25, "#ff9eb5")

        else:
            # Axolotl: rising iridescent water bubbles + crisp bubble-pop burst!
            bub_line = "#9eeeff" if dark else "#3f99c2"
            bub_fill = _alpha("#ccf6ff", 130)
            for k, (bx, base_y, br) in enumerate(((7.8, 14.0, 1.35), (25.8, 13.0, 1.65), (14.5, 6.2, 1.2))):
                cy = base_y - 3.6 * u + 0.6 * math.sin(u * 6.0 + k)
                if k == 1 and u > 0.68:
                    # Popped top bubble burst rays!
                    p.setPen(_pen(bub_line, 0.72))
                    p.setBrush(Qt.NoBrush)
                    for i in range(6):
                        a = i * math.pi / 3.0
                        p.drawLine(
                            QPointF(bx + 1.0 * math.cos(a), cy + 1.0 * math.sin(a)),
                            QPointF(bx + 2.3 * math.cos(a), cy + 2.3 * math.sin(a)),
                        )
                else:
                    _fill(p, _ellipse(bx, cy, br, br), bub_fill, bub_line, 0.6)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QtGui.QColor(255, 255, 255, 230))
                    p.drawEllipse(QPointF(bx - br * 0.32, cy - br * 0.32), br * 0.26, br * 0.22)
    finally:
        p.restore()


# ---------------------------------------------------------------------------------------------- toys
def paint_toy(p: QtGui.QPainter, kind: str, r: float, spin: float) -> None:
    """Draw the species' toy centered at (0, 0) with radius *r* and rotation *spin* (radians)."""
    p.save()
    try:
        lw = max(0.75, r * 0.15)
        p.rotate(math.degrees(spin))

        if kind == "capybara":
            # Plump orange yuzu fruit toy
            _fill(p, _ellipse(0.0, 0.0, r, r * 0.94), "#f7961e", "#8f4a0a", lw)
            # Citrus dimples & glossy highlight
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#d9740b"))
            for dx, dy in ((0.35 * r, 0.28 * r), (0.12 * r, 0.48 * r), (-0.28 * r, 0.36 * r)):
                p.drawEllipse(QPointF(dx, dy), r * 0.08, r * 0.08)
            p.setBrush(QtGui.QColor("#ffd878"))
            p.drawEllipse(QPointF(-r * 0.32, -r * 0.30), r * 0.28, r * 0.18)
            leaf = QtGui.QPainterPath(QPointF(0.0, -r * 0.88))
            leaf.quadTo(QPointF(r * 0.65, -r * 1.38), QPointF(r * 0.78, -r * 0.75))
            leaf.quadTo(QPointF(r * 0.35, -r * 0.52), QPointF(0.0, -r * 0.88))
            _fill(p, leaf, "#4ea844", "#24571f", max(0.6, lw * 0.75))

        elif kind == "red_panda":
            # Woven bamboo ball
            _fill(p, _ellipse(0.0, 0.0, r, r), "#b5d47b", "#456324", lw)
            p.save()
            p.setClipPath(_ellipse(0.0, 0.0, r * 0.94, r * 0.94))
            p.setBrush(Qt.NoBrush)
            p.setPen(_pen("#628534", max(0.65, r * 0.14)))
            for offset in (-r * 0.45, 0.0, r * 0.45):
                p.drawArc(QtCore.QRectF(-r * 1.1, offset - r * 0.55, r * 2.2, r * 1.1), 0, 180 * 16)
                p.drawArc(QtCore.QRectF(offset - r * 0.55, -r * 1.1, r * 1.1, r * 2.2), 90 * 16, 180 * 16)
            p.setPen(_pen("#e4f2b8", max(0.55, r * 0.10)))
            p.drawLine(QPointF(-r * 0.6, -r * 0.3), QPointF(r * 0.6, r * 0.3))
            p.restore()
            _fill(p, _ellipse(0.0, 0.0, r, r), Qt.transparent, "#456324", lw)

        elif kind == "bunny":
            # Pastel striped mini play ball
            _fill(p, _ellipse(0.0, 0.0, r, r), "#fff0a8", "#7d6878", lw)
            p.save()
            p.setClipPath(_ellipse(0.0, 0.0, r * 0.96, r * 0.96))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#ffb5cf"))
            p.drawPie(QtCore.QRectF(-r, -r, 2 * r, 2 * r), 30 * 16, 120 * 16)
            p.setBrush(QtGui.QColor("#a8ebd2"))
            p.drawPie(QtCore.QRectF(-r, -r, 2 * r, 2 * r), 150 * 16, 120 * 16)
            p.setBrush(QtGui.QColor("#b8dfff"))
            p.drawPie(QtCore.QRectF(-r, -r, 2 * r, 2 * r), 270 * 16, 120 * 16)
            p.restore()
            _fill(p, _ellipse(0.0, 0.0, r * 0.28, r * 0.28), "#ffffff", "#7d6878", max(0.55, lw * 0.65))
            _fill(p, _ellipse(0.0, 0.0, r, r), Qt.transparent, "#7d6878", lw)

        elif kind == "fox":
            # Golden jingle bell
            _fill(p, _ellipse(0.0, -r * 0.92, r * 0.28, r * 0.24), "#e8b322", "#6e4508", max(0.6, lw * 0.75))
            grad = QtGui.QRadialGradient(QPointF(-r * 0.28, -r * 0.30), r * 1.2)
            grad.setColorAt(0.0, QtGui.QColor("#fff2ad"))
            grad.setColorAt(0.45, QtGui.QColor("#f5c431"))
            grad.setColorAt(1.0, QtGui.QColor("#c48612"))
            _fill(p, _ellipse(0.0, 0.0, r * 0.96, r * 0.96), grad, "#6e4508", lw)
            # Center ridge & jingle keyhole slit
            p.setPen(_pen("#9c630c", max(0.6, r * 0.11)))
            p.drawLine(QPointF(-r * 0.88, 0.0), QPointF(r * 0.88, 0.0))
            p.setPen(_pen("#4a2c04", max(0.7, r * 0.14)))
            p.drawLine(QPointF(-r * 0.42, r * 0.38), QPointF(r * 0.42, r * 0.38))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#4a2c04"))
            p.drawEllipse(QPointF(-r * 0.44, r * 0.38), r * 0.14, r * 0.14)
            p.drawEllipse(QPointF(r * 0.44, r * 0.38), r * 0.14, r * 0.14)
            p.setBrush(QtGui.QColor(255, 255, 255, 210))
            p.drawEllipse(QPointF(-r * 0.32, -r * 0.34), r * 0.22, r * 0.15)

        elif kind == "hamster":
            # Mini translucent hamster exercise wheel / ball
            _fill(p, _ellipse(0.0, 0.0, r, r), "#d9faf5", "#2d7a73", lw)
            p.setBrush(Qt.NoBrush)
            p.setPen(_pen("#62c4ba", max(0.75, r * 0.16)))
            p.drawEllipse(QPointF(0.0, 0.0), r * 0.78, r * 0.78)
            p.setPen(_pen("#3a998f", max(0.65, r * 0.12)))
            for k in range(4):
                a = k * math.pi / 4.0
                p.drawLine(
                    QPointF(-r * 0.74 * math.cos(a), -r * 0.74 * math.sin(a)),
                    QPointF(r * 0.74 * math.cos(a), r * 0.74 * math.sin(a)),
                )
            _fill(p, _ellipse(0.0, 0.0, r * 0.24, r * 0.24), "#f5b856", "#6e4714", max(0.55, lw * 0.65))

        else:
            # Axolotl: iridescent shimmering water bubble
            grad = QtGui.QRadialGradient(QPointF(-r * 0.28, -r * 0.30), r * 1.25)
            grad.setColorAt(0.0, QtGui.QColor(255, 255, 255, 235))
            grad.setColorAt(0.45, QtGui.QColor(178, 240, 255, 195))
            grad.setColorAt(0.78, QtGui.QColor(232, 196, 255, 195))
            grad.setColorAt(1.0, QtGui.QColor(135, 216, 248, 220))
            _fill(p, _ellipse(0.0, 0.0, r, r), grad, "#3f96c2", lw)
            p.setPen(_pen("#ffb5df", max(0.65, r * 0.13)))
            p.setBrush(Qt.NoBrush)
            p.drawArc(QtCore.QRectF(-r * 0.68, -r * 0.68, r * 1.36, r * 1.36), 210 * 16, 95 * 16)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 240))
            p.drawEllipse(QPointF(-r * 0.34, -r * 0.34), r * 0.24, r * 0.16)
            p.drawEllipse(QPointF(-r * 0.10, -r * 0.54), r * 0.10, r * 0.08)
    finally:
        p.restore()


# ---------------------------------------------------------------------------------------------- treats
def paint_treat(p: QtGui.QPainter, kind: str, size: float, bite: float) -> None:
    """Draw the species' treat centered at (0, 0) with *size* and nibble progress *bite* in 0..1."""
    p.save()
    try:
        b = max(0.0, min(1.0, float(bite)))
        rem = max(0.30, 1.0 - 0.62 * b)
        r = size * 0.5 * rem
        lw = max(0.72, size * 0.08)

        # Optional bite-mask clipper that carves cute scalloped bite notches as bite progresses
        def _apply_bite_clip() -> None:
            if b <= 0.12:
                return
            full = QtGui.QPainterPath()
            full.addRect(QtCore.QRectF(-size, -size, 2.0 * size, 2.0 * size))
            notch = _ellipse(r * (0.95 - 0.35 * b), -r * 0.15, r * (0.35 + 0.25 * b), r * (0.42 + 0.20 * b))
            if b > 0.55:
                notch = notch.united(_ellipse(r * 0.55, r * 0.42, r * 0.34, r * 0.34))
            p.setClipPath(full.subtracted(notch), Qt.IntersectClip)

        p.save()
        _apply_bite_clip()
        if kind == "capybara":
            # Juicy watermelon slice
            rind = QtGui.QPainterPath(QPointF(-r * 0.95, r * 0.15))
            rind.quadTo(QPointF(0.0, r * 1.15), QPointF(r * 0.95, r * 0.15))
            rind.lineTo(QPointF(0.0, -r * 0.85))
            rind.closeSubpath()
            _fill(p, rind, "#2e8540", "#1b4f26", lw)
            white_r = QtGui.QPainterPath(QPointF(-r * 0.82, r * 0.10))
            white_r.quadTo(QPointF(0.0, r * 0.92), QPointF(r * 0.82, r * 0.10))
            white_r.lineTo(QPointF(0.0, -r * 0.72))
            white_r.closeSubpath()
            _fill(p, white_r, "#d8f2cf", None)
            flesh = QtGui.QPainterPath(QPointF(-r * 0.72, r * 0.05))
            flesh.quadTo(QPointF(0.0, r * 0.76), QPointF(r * 0.72, r * 0.05))
            flesh.lineTo(QPointF(0.0, -r * 0.70))
            flesh.closeSubpath()
            _fill(p, flesh, "#f24c5c", None)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#2b1c1c"))
            for sx, sy in ((-r * 0.28, r * 0.05), (0.0, -r * 0.15), (r * 0.28, r * 0.08)):
                p.drawEllipse(QPointF(sx, sy), max(0.5, r * 0.09), max(0.7, r * 0.13))

        elif kind == "red_panda":
            # Crisp plump red apple slice
            skin = QtGui.QPainterPath(QPointF(-r * 0.92, -r * 0.28))
            skin.cubicTo(QPointF(-r * 0.62, r * 1.02), QPointF(r * 0.62, r * 1.02), QPointF(r * 0.92, -r * 0.28))
            skin.quadTo(QPointF(0.0, -r * 0.02), QPointF(-r * 0.92, -r * 0.28))
            skin.closeSubpath()
            _fill(p, skin, "#e03636", "#7a1616", lw)
            flesh = QtGui.QPainterPath(QPointF(-r * 0.72, -r * 0.24))
            flesh.cubicTo(QPointF(-r * 0.45, r * 0.64), QPointF(r * 0.45, r * 0.64), QPointF(r * 0.72, -r * 0.24))
            flesh.quadTo(QPointF(0.0, -r * 0.02), QPointF(-r * 0.72, -r * 0.24))
            flesh.closeSubpath()
            _fill(p, flesh, "#fff6dc", None)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#593318"))
            p.drawEllipse(QPointF(-r * 0.14, r * 0.12), max(0.55, r * 0.10), max(0.75, r * 0.15))
            p.drawEllipse(QPointF(r * 0.16, r * 0.16), max(0.55, r * 0.10), max(0.75, r * 0.15))

        elif kind == "bunny":
            # Leafy orange carrot
            leaves = _poly((-r * 0.72, -r * 0.05), (-r * 1.25, -r * 0.52), (-r * 0.95, 0.0),
                           (-r * 1.25, r * 0.45), (-r * 0.72, r * 0.08))
            _fill(p, leaves, "#4caf50", "#226125", max(0.6, lw * 0.8))
            body = QtGui.QPainterPath(QPointF(-r * 0.75, -r * 0.44))
            body.quadTo(QPointF(r * 0.25, -r * 0.36), QPointF(r * 1.05, 0.0))
            body.quadTo(QPointF(r * 0.25, r * 0.36), QPointF(-r * 0.75, r * 0.44))
            body.quadTo(QPointF(-r * 0.92, 0.0), QPointF(-r * 0.75, -r * 0.44))
            body.closeSubpath()
            _fill(p, body, "#f58220", "#8f4209", lw)
            p.setPen(_pen("#c95d0c", max(0.55, lw * 0.7)))
            for cx_l in (-r * 0.32, r * 0.12, r * 0.50):
                p.drawLine(QPointF(cx_l, -r * 0.22), QPointF(cx_l, r * 0.10))

        elif kind == "fox":
            # Plump forest berry with leafy crown
            _fill(p, _ellipse(0.0, r * 0.12, r * 0.76, r * 0.78), "#6042b8", "#2d1a69", lw)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#9d85eb"))
            p.drawEllipse(QPointF(-r * 0.26, -r * 0.10), r * 0.24, r * 0.18)
            p.setBrush(QtGui.QColor(255, 255, 255, 210))
            p.drawEllipse(QPointF(-r * 0.30, -r * 0.18), r * 0.10, r * 0.08)
            calyx = _poly(
                (-r * 0.48, -r * 0.52), (-r * 0.18, -r * 0.38), (0.0, -r * 0.86),
                (r * 0.18, -r * 0.38), (r * 0.48, -r * 0.52), (0.0, -r * 0.18),
            )
            _fill(p, calyx, "#48a64d", "#205923", max(0.55, lw * 0.72))

        elif kind == "hamster":
            # Striped sunflower seed
            seed = QtGui.QPainterPath(QPointF(r * 0.95, 0.0))
            seed.cubicTo(QPointF(r * 0.35, -r * 0.68), QPointF(-r * 0.75, -r * 0.68), QPointF(-r * 0.88, 0.0))
            seed.cubicTo(QPointF(-r * 0.75, r * 0.68), QPointF(r * 0.35, r * 0.68), QPointF(r * 0.95, 0.0))
            seed.closeSubpath()
            _fill(p, seed, "#444852", "#1e2026", lw)
            p.setPen(_pen("#f7f4eb", max(0.65, r * 0.16)))
            p.setBrush(Qt.NoBrush)
            for dy in (-r * 0.24, 0.0, r * 0.24):
                p.drawLine(QPointF(-r * 0.55, dy), QPointF(r * 0.48, dy * 0.45))

        else:
            # Axolotl: tiny curled pink shrimp snack
            shrimp = QtGui.QPainterPath(QPointF(r * 0.55, -r * 0.42))
            shrimp.cubicTo(QPointF(-r * 0.45, -r * 0.92), QPointF(-r * 1.05, r * 0.05), QPointF(-r * 0.35, r * 0.68))
            shrimp.cubicTo(QPointF(r * 0.25, r * 0.92), QPointF(r * 0.75, r * 0.52), QPointF(r * 0.62, r * 0.12))
            shrimp.cubicTo(QPointF(r * 0.20, r * 0.32), QPointF(-r * 0.25, r * 0.15), QPointF(-r * 0.18, -r * 0.18))
            shrimp.quadTo(QPointF(r * 0.18, -r * 0.32), QPointF(r * 0.55, -r * 0.42))
            shrimp.closeSubpath()
            _fill(p, shrimp, "#ff877c", "#b83930", lw)
            # Cute fanned tail & dot eye
            tail = _poly((r * 0.55, r * 0.18), (r * 0.98, r * 0.02), (r * 0.95, r * 0.45))
            _fill(p, tail, "#ff5c52", "#b83930", max(0.55, lw * 0.72))
            p.setPen(_pen("#ffd8d2", max(0.55, r * 0.12)))
            p.drawLine(QPointF(-r * 0.42, -r * 0.28), QPointF(-r * 0.62, r * 0.05))
            p.drawLine(QPointF(-r * 0.25, r * 0.38), QPointF(-r * 0.02, r * 0.58))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#241414"))
            p.drawEllipse(QPointF(r * 0.32, -r * 0.34), max(0.5, r * 0.10), max(0.5, r * 0.10))
        p.restore()

        # Animated nibble crumbs when bite > 0
        if b > 0.05:
            crumb_col = {
                "capybara": "#ff6b7a",
                "red_panda": "#fff0c8",
                "bunny": "#ff9e42",
                "fox": "#9175e8",
                "hamster": "#e8dec3",
                "axolotl": "#ffa89e",
            }.get(kind, "#f2c46d")
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(crumb_col))
            for k in range(3):
                phase = (b * 4.5 + k * 0.33) % 1.0
                cx_c = (k - 1) * size * 0.26 + math.sin(phase * math.pi * 2.0) * 1.1
                cy_c = -size * (0.24 + 0.52 * phase)
                cr = max(0.75, size * 0.085 * (1.0 - 0.45 * phase))
                p.drawEllipse(QPointF(cx_c, cy_c), cr, cr)
    finally:
        p.restore()
