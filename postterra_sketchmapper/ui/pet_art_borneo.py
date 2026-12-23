"""Sarawak / Borneo Wildlife pet art pack: Rhinoceros Hornbill (Kenyalang), Baby Orangutan, and Sun Bear.

Drawn with QPainter in a 32 x 24 unit box, standing on its bottom edge (y = 24.0) and facing right (+x),
matching the flat-outline style of :mod:`postterra_sketchmapper.ui.pet_art` and readable on both light and dark themes.
"""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QPointF, Qt

UNIT_W, UNIT_H = 32.0, 24.0
LINE_W = 0.9

PACK_KINDS: list[tuple[str, str]] = [
    ("hornbill", "Hornbill (Kenyalang)"),
    ("orangutan", "Baby Orangutan"),
    ("sun_bear", "Sun Bear"),
]

PACK_RUN_SPEED: dict[str, float] = {
    "hornbill": 58.0,
    "orangutan": 50.0,
    "sun_bear": 48.0,
}

HORNBILL = {
    "plumage": "#222936",
    "plumage_hi": "#3f4b61",
    "wing_dark": "#151a24",
    "white": "#f7f9fc",
    "tail_band": "#1a202b",
    "beak": "#f7cb3b",
    "beak_base": "#ed7a26",
    "casque": "#e64328",
    "casque_hi": "#ff9e44",
    "foot": "#6f7d8f",
    "eye_ring": "#e34f3c",
    "eye": "#11161f",
    "cheek": "#f58a7a",
    "line": "#11161f",
    "line_dark": "#8ea2bd",
}

ORANGUTAN = {
    "fur": "#e86e22",
    "fur_hi": "#fa9d48",
    "fur_dark": "#bd4b13",
    "face": "#dba072",
    "face_shade": "#c28052",
    "belly": "#f39d5b",
    "eye": "#1f140f",
    "nose": "#6e3d24",
    "cheek": "#f47b7b",
    "mouth": "#7d3920",
    "mouth_open": "#df6868",
    "line": "#5c260a",
    "line_dark": "#7c3410",
}

SUN_BEAR = {
    "fur": "#27201e",
    "fur_hi": "#483c37",
    "crescent": "#f7c632",
    "crescent_hi": "#ffe680",
    "snout": "#e8c896",
    "snout_shade": "#cfa46b",
    "nose": "#171110",
    "tongue": "#ef768b",
    "eye": "#140f0d",
    "paw_pad": "#b99065",
    "cheek": "#ea8686",
    "line": "#120e0d",
    "line_dark": "#9e8e84",
}


# ---------------------------------------------------------------------------------------------- drawing primitives

def _pen(color: str | QtGui.QColor, width: float = LINE_W) -> QtGui.QPen:
    pen = QtGui.QPen(QtGui.QColor(color) if isinstance(color, str) else color, width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def _fill(p: QtGui.QPainter, path: QtGui.QPainterPath, fill: str | QtGui.QColor,
          line: str | QtGui.QColor | None, width: float = LINE_W) -> None:
    p.setBrush(QtGui.QColor(fill) if isinstance(fill, str) else fill)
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


def _poly(*pts: tuple[float, float]) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath(QPointF(*pts[0]))
    for pt in pts[1:]:
        path.lineTo(QPointF(*pt))
    path.closeSubpath()
    return path


def _stroke(p: QtGui.QPainter, path: QtGui.QPainterPath, color: str, width: float,
            line: str | None = None, line_w: float = LINE_W) -> None:
    """Thick rounded limb or tail stroke with an optional crisp outer outline."""
    p.setBrush(Qt.NoBrush)
    if line:
        p.setPen(_pen(line, width + 2.0 * line_w))
        p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)


def _alpha(color: str, a: int) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlpha(a)
    return c


def _rot_pt(x: float, y: float, ox: float, oy: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = x - ox, y - oy
    return ox + dx * ca - dy * sa, oy + dx * sa + dy * ca


def _eyes(p: QtGui.QPainter, spots: tuple[tuple[float, float], ...], color: str,
          blink: bool, happy: bool, r: float = 1.0, rim: str | None = None) -> None:
    if blink or happy:
        p.setPen(_pen(color, 0.8))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            if happy:
                p.drawPolyline([QPointF(x - 0.95, y + 0.45), QPointF(x, y - 0.55), QPointF(x + 0.95, y + 0.45)])
            else:
                p.drawLine(QPointF(x - 0.95, y), QPointF(x + 0.95, y))
        return
    p.setPen(Qt.NoPen)
    for x, y in spots:
        if rim:
            p.setBrush(QtGui.QColor(rim))
            p.drawEllipse(QPointF(x, y), r * 1.32, r * 1.32)
        p.setBrush(QtGui.QColor(color))
        p.drawEllipse(QPointF(x, y), r, r * 1.08)
        p.setBrush(QtGui.QColor(255, 255, 255, 235))
        p.drawEllipse(QPointF(x + r * 0.28, y - r * 0.34), r * 0.34, r * 0.34)


def _closed_eyes(p: QtGui.QPainter, spots: tuple[tuple[float, float], ...], color: str) -> None:
    p.setPen(_pen(color, 0.8))
    p.setBrush(Qt.NoBrush)
    for x, y in spots:
        path = QtGui.QPainterPath(QPointF(x - 1.0, y))
        path.quadTo(QPointF(x, y + 0.9), QPointF(x + 1.0, y))
        p.drawPath(path)


# ---------------------------------------------------------------------------------------------- 1. Hornbill (Kenyalang)

def _hornbill_tail(p: QtGui.QPainter, c: dict[str, str], line: str,
                   base_x: float, base_y: float, angle_deg: float, length: float = 9.2) -> None:
    """Long white Sarawak Rhinoceros Hornbill tail with its iconic bold black band."""
    p.save()
    p.translate(base_x, base_y)
    p.rotate(angle_deg)
    tail = QtGui.QPainterPath(QPointF(0.0, -1.25))
    tail.quadTo(QPointF(-length * 0.55, -1.65), QPointF(-length, -0.95))
    tail.quadTo(QPointF(-length - 0.8, 0.0), QPointF(-length, 1.05))
    tail.quadTo(QPointF(-length * 0.55, 1.65), QPointF(0.0, 1.25))
    tail.closeSubpath()
    _fill(p, tail, c["white"], line, 0.82)

    # Iconic bold black horizontal band across the middle of the white tail
    p.save()
    p.setClipPath(tail, Qt.IntersectClip)
    band = QtGui.QPainterPath()
    band.addRect(QtCore.QRectF(-length * 0.70, -2.2, length * 0.30, 4.4))
    _fill(p, band, c["tail_band"], None)
    p.restore()
    # Re-stroke clean outline over band edges
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(line, 0.82))
    p.drawPath(tail)
    p.restore()


def _hornbill_wing(p: QtGui.QPainter, c: dict[str, str], line: str,
                   ox: float, oy: float, angle_deg: float, spread: float = 1.0) -> None:
    """Sleek glossy-black hornbill wing with layered feather sheen."""
    p.save()
    p.translate(ox, oy)
    p.rotate(angle_deg)
    w = 6.2 * spread
    h = 2.75 * (0.85 + 0.15 * spread)
    wing = QtGui.QPainterPath(QPointF(1.8, -0.7))
    wing.cubicTo(QPointF(-0.5, -h * 1.05), QPointF(-w * 0.72, -h * 0.72), QPointF(-w, 0.25))
    wing.cubicTo(QPointF(-w * 0.62, h * 0.95), QPointF(-0.3, h * 0.92), QPointF(1.8, 0.65))
    wing.closeSubpath()
    _fill(p, wing, c["plumage"], line, 0.82)
    # Feather highlight arcs
    p.setPen(_pen(c["plumage_hi"], 0.65))
    p.setBrush(Qt.NoBrush)
    arc1 = QtGui.QPainterPath(QPointF(0.4, -0.35))
    arc1.quadTo(QPointF(-w * 0.36, -h * 0.45), QPointF(-w * 0.72, 0.05))
    p.drawPath(arc1)
    arc2 = QtGui.QPainterPath(QPointF(-0.2, 0.45))
    arc2.quadTo(QPointF(-w * 0.34, h * 0.35), QPointF(-w * 0.64, 0.55))
    p.drawPath(arc2)
    p.restore()


def _hornbill_head(p: QtGui.QPainter, c: dict[str, str], line: str,
                   hx: float, hy: float, tilt_deg: float,
                   blink: bool, look: float, happy: bool, closed: bool = False) -> None:
    """Glossy-black head with curved yellow beak & iconic upturned red-orange rhinoceros casque."""
    beak_line = "#4a210f"
    p.save()
    p.translate(hx, hy)
    p.rotate(tilt_deg)

    # Curved bright-yellow lower & upper hornbill beak
    beak = QtGui.QPainterPath(QPointF(1.7, -1.2))
    beak.cubicTo(QPointF(5.4, -1.6), QPointF(8.6, -0.5), QPointF(10.6, 1.55))
    beak.cubicTo(QPointF(7.8, 1.55), QPointF(4.6, 1.45), QPointF(1.6, 1.55))
    beak.closeSubpath()
    _fill(p, beak, c["beak"], beak_line, 0.82)

    # Warm orange blush at beak base + crisp beak seam line
    p.save()
    p.setClipPath(beak, Qt.IntersectClip)
    _fill(p, _ellipse(2.1, 0.2, 1.5, 1.9), c["beak_base"], None)
    p.restore()
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(beak_line, 0.82))
    p.drawPath(beak)
    seam = QtGui.QPainterPath(QPointF(2.1, 0.45))
    seam.quadTo(QPointF(6.0, 0.35), QPointF(10.0, 1.42))
    p.setPen(_pen(beak_line, 0.52))
    p.drawPath(seam)

    # Iconic upturned red-orange rhinoceros casque sitting atop the beak
    casque = QtGui.QPainterPath(QPointF(0.2, -1.5))
    casque.cubicTo(QPointF(1.4, -3.9), QPointF(4.6, -3.5), QPointF(6.7, -4.65))
    casque.cubicTo(QPointF(7.35, -3.25), QPointF(6.55, -1.6), QPointF(5.2, -1.15))
    casque.quadTo(QPointF(2.6, -1.0), QPointF(0.2, -1.5))
    casque.closeSubpath()
    _fill(p, casque, c["casque"], beak_line, 0.80)
    # Bright orange-gold ridge highlight on casque
    p.setPen(_pen(c["casque_hi"], 0.62))
    p.setBrush(Qt.NoBrush)
    ridge = QtGui.QPainterPath(QPointF(1.7, -2.55))
    ridge.quadTo(QPointF(4.3, -2.65), QPointF(6.1, -3.7))
    p.drawPath(ridge)

    # Round glossy black head
    _fill(p, _ellipse(0.0, 0.0, 3.35, 3.05), c["plumage"], line, 0.85)
    # Subtle crown sheen
    p.setPen(_pen(c["plumage_hi"], 0.6))
    p.setBrush(Qt.NoBrush)
    p.drawArc(QtCore.QRectF(-2.2, -2.35, 3.6, 2.5), 40 * 16, 110 * 16)

    # Expressive side-profile eye (white highlight + subtle red eye-ring on open eye)
    ex = 1.05 + 0.45 * look
    ey = -0.35
    if closed:
        _closed_eyes(p, ((1.05, -0.25),), c["white"])
    elif blink or happy:
        _eyes(p, ((ex, ey),), c["white"], blink, happy, r=0.95)
    else:
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(c["eye_ring"]))
        p.drawEllipse(QPointF(ex, ey), 1.25, 1.25)
        p.setBrush(QtGui.QColor(c["white"]))
        p.drawEllipse(QPointF(ex, ey), 0.96, 0.98)
        p.setBrush(QtGui.QColor(c["eye"]))
        p.drawEllipse(QPointF(ex + 0.14 * look, ey), 0.66, 0.72)
        p.setBrush(QtGui.QColor("#ffffff"))
        p.drawEllipse(QPointF(ex + 0.25, ey - 0.28), 0.28, 0.28)

    if happy and not closed:
        _fill(p, _ellipse(1.55, 1.05, 0.85, 0.45), c["cheek"], None)

    p.restore()


def _hornbill_feet(p: QtGui.QPainter, c: dict[str, str], line: str,
                   xs: tuple[float, float], top_y: float, lifts: tuple[float, float]) -> None:
    """Sturdy perching bird legs & three-toed claws grounded cleanly on y = 24.0."""
    for x, lift in zip(xs, lifts):
        foot_y = min(23.5, 23.5 - lift)
        p.setPen(_pen(line, 1.55))
        p.drawLine(QPointF(x, top_y), QPointF(x, foot_y))
        p.setPen(_pen(c["foot"], 0.85))
        p.drawLine(QPointF(x, top_y), QPointF(x, foot_y))
        # Perching toes
        toes = _poly((x - 1.3, foot_y + 0.35), (x, foot_y - 0.35), (x + 2.0, foot_y + 0.35), (x + 0.3, foot_y + 0.5))
        _fill(p, toes, c["foot"], line, 0.65)


def _hornbill(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float,
              happy: bool, dark: bool) -> None:
    c = HORNBILL
    line = c["line_dark"] if dark else c["line"]

    if pose == "sleep":
        breathe = 1.0 + 0.035 * math.sin(t * 1.6)
        _hornbill_tail(p, c, line, 10.6, 19.6, -12.0, length=8.4)
        _hornbill_feet(p, c, line, (14.4, 17.4), 20.6, (0.0, 0.0))
        # Plump fluffed resting body
        _fill(p, _ellipse(15.2, 22.8 - 4.4 * breathe, 6.2, 4.4 * breathe), c["plumage"], line, 0.88)
        _fill(p, _ellipse(12.2, 20.2, 1.9, 1.3), c["white"], None)
        _hornbill_wing(p, c, line, 15.2, 18.2, -6.0, spread=0.92)
        _hornbill_head(p, c, line, 19.6, 14.4 + 0.25 * math.sin(t * 1.6), 14.0,
                       False, 0.0, False, closed=True)
        return

    if pose == "run":
        phase = t * 16.0
        hop = abs(math.sin(phase)) * 2.2
        flap = math.sin(phase * 1.0)
        # Subtle speed streaks behind tail
        streak = _alpha(line, 130)
        p.setPen(_pen(streak, 0.65))
        p.drawLine(QPointF(0.6, 13.4), QPointF(3.2, 13.4))
        p.drawLine(QPointF(1.2, 15.6), QPointF(3.5, 15.6))

        p.save()
        p.translate(0.0, -hop)
        _hornbill_tail(p, c, line, 10.2, 15.2, -5.0 + 4.0 * flap, length=8.8)
        # Back wing raised high in flutter
        _hornbill_wing(p, c, line, 15.2, 12.6, 36.0 + 38.0 * flap, spread=1.08)
        _hornbill_feet(p, c, line, (13.6, 16.6), 19.0, (1.4 * abs(math.sin(phase)), 1.4 * abs(math.cos(phase))))
        # Sleek forward-leaning body
        p.save()
        p.translate(15.2, 14.6)
        p.rotate(12.0)
        _fill(p, _ellipse(0.0, 0.0, 6.1, 4.3), c["plumage"], line, 0.88)
        _fill(p, _ellipse(-2.0, 2.7, 2.2, 1.4), c["white"], None)
        p.restore()
        # Front wing flapping briskly
        _hornbill_wing(p, c, line, 14.6, 13.8, 12.0 - 44.0 * flap, spread=1.12)
        _hornbill_head(p, c, line, 20.6, 9.6, 7.0 + 2.5 * flap, blink, look, happy)
        p.restore()
        return

    if pose == "walk":
        # Playful wing-hop walk!
        phase = t * 9.0
        hop = abs(math.sin(phase)) * 1.9
        wing_lift = 18.0 + 34.0 * abs(math.sin(phase))
        p.save()
        p.translate(0.0, -hop)
        _hornbill_tail(p, c, line, 10.4, 16.4, -22.0 + 5.0 * math.sin(phase), length=8.8)
        _hornbill_wing(p, c, line, 15.2, 13.0, 20.0 + wing_lift * 0.55, spread=0.95)
        _hornbill_feet(p, c, line, (13.6, 16.8), 19.2, (0.8 * abs(math.sin(phase)), 0.8 * abs(math.sin(phase))))
        p.save()
        p.translate(14.8, 15.2)
        p.rotate(-6.0 + 6.0 * abs(math.sin(phase)))
        _fill(p, _ellipse(0.0, 0.0, 5.7, 4.5), c["plumage"], line, 0.88)
        _fill(p, _ellipse(-1.4, 3.0, 2.1, 1.4), c["white"], None)
        p.restore()
        _hornbill_wing(p, c, line, 14.4, 14.4, -14.0 + wing_lift, spread=1.0)
        _hornbill_head(p, c, line, 19.4, 9.0, 3.0 * math.sin(phase), blink, look, happy)
        p.restore()
        return

    if pose in ("play", "bow"):
        is_bow = pose == "bow"
        flutter = math.sin(t * 11.0)
        _hornbill_tail(p, c, line, 10.2, 15.6, 16.0 + (4.0 * flutter if not is_bow else 0.0), length=8.6)
        _hornbill_wing(p, c, line, 14.8, 13.6, 48.0 + 18.0 * flutter, spread=1.05)
        _hornbill_feet(p, c, line, (13.4, 16.6), 19.2, (0.0, 0.0))
        p.save()
        p.translate(15.0, 16.4)
        p.rotate(20.0 if is_bow else 16.0)
        _fill(p, _ellipse(0.0, 0.0, 5.8, 4.2), c["plumage"], line, 0.88)
        _fill(p, _ellipse(-1.8, 2.7, 2.0, 1.3), c["white"], None)
        p.restore()
        _hornbill_wing(p, c, line, 14.2, 15.0, 24.0 - 22.0 * flutter, spread=1.06)
        head_tilt = 22.0 if is_bow else (14.0 + 5.0 * flutter)
        _hornbill_head(p, c, line, 20.2, 12.2 if is_bow else 11.4, head_tilt, blink, look, True)
        return

    if pose == "hop":
        # Proud airborne wing-spread flutter!
        flutter = math.sin(t * 18.0)
        _hornbill_tail(p, c, line, 10.4, 16.6, -16.0, length=8.8)
        _hornbill_wing(p, c, line, 15.2, 12.6, 58.0 + 16.0 * flutter, spread=1.18)
        _hornbill_feet(p, c, line, (13.8, 16.8), 19.4, (1.6, 1.6))
        p.save()
        p.translate(14.8, 14.8)
        p.rotate(-10.0)
        _fill(p, _ellipse(0.0, 0.0, 5.5, 4.5), c["plumage"], line, 0.88)
        _fill(p, _ellipse(-1.4, 2.9, 2.1, 1.4), c["white"], None)
        p.restore()
        _hornbill_wing(p, c, line, 14.2, 13.6, 36.0 - 20.0 * flutter, spread=1.22)
        _hornbill_head(p, c, line, 19.0, 8.2, -5.0, blink, look, True)
        return

    if pose == "happy":
        bounce = 0.7 * abs(math.sin(t * 7.5))
        flutter = math.sin(t * 13.0)
        p.save()
        p.translate(0.0, -bounce)
        _hornbill_tail(p, c, line, 10.4, 16.8, -24.0 + 8.0 * flutter, length=8.8)
        _hornbill_wing(p, c, line, 15.0, 13.0, 44.0 + 16.0 * flutter, spread=1.10)
        _hornbill_feet(p, c, line, (13.6, 16.8), 19.4, (0.0, 0.0))
        p.save()
        p.translate(14.6, 15.2)
        p.rotate(-12.0)
        _fill(p, _ellipse(0.0, 0.0, 5.4, 4.6), c["plumage"], line, 0.88)
        _fill(p, _ellipse(-1.2, 3.0, 2.1, 1.4), c["white"], None)
        p.restore()
        _hornbill_wing(p, c, line, 14.2, 14.2, 18.0 - 18.0 * flutter, spread=1.08)
        _hornbill_head(p, c, line, 18.8, 8.2, -3.0 + 4.0 * flutter, blink, look, True)
        p.restore()
        return

    # sit (regal perched Kenyalang)
    sway = math.sin(t * 1.6)
    _hornbill_tail(p, c, line, 10.4, 17.2, -28.0 + 2.5 * sway, length=9.0)
    _hornbill_feet(p, c, line, (13.6, 16.8), 19.4, (0.0, 0.0))
    p.save()
    p.translate(14.6, 15.4)
    p.rotate(-14.0)
    _fill(p, _ellipse(0.0, 0.0, 5.4, 4.7), c["plumage"], line, 0.88)
    _fill(p, _ellipse(-1.2, 3.1, 2.1, 1.4), c["white"], None)
    p.restore()
    _hornbill_wing(p, c, line, 14.2, 14.6, -24.0 + 2.5 * sway, spread=0.98)
    _hornbill_head(p, c, line, 18.8, 8.8 + 0.2 * sway, 2.0 * sway, blink, look, happy)


# ---------------------------------------------------------------------------------------------- 2. Baby Orangutan

def _orangutan_arm(p: QtGui.QPainter, c: dict[str, str], line: str,
                   sx: float, sy: float, mx: float, my: float, ex: float, ey: float,
                   fur_col: str | None = None) -> None:
    """Long playful fuzzy orangutan arm with cute peach palm."""
    path = QtGui.QPainterPath(QPointF(sx, sy))
    path.quadTo(QPointF(mx, my), QPointF(ex, ey))
    _stroke(p, path, fur_col or c["fur"], 2.35, line, 0.80)
    _fill(p, _ellipse(ex, ey, 1.25, 1.05), c["face"], line, 0.72)


def _orangutan_head(p: QtGui.QPainter, c: dict[str, str], line: str,
                    hx: float, hy: float, tilt_deg: float,
                    blink: bool, look: float, happy: bool, closed: bool = False) -> None:
    """Fuzzy bright-orange baby orangutan head with shaggy tufts and big round soulful eyes."""
    dx = 0.65 * look
    p.save()
    p.translate(hx, hy)
    p.rotate(tilt_deg)

    # Small round ears peeking through shaggy cheek fur
    _fill(p, _ellipse(-4.9, 0.2, 1.25, 1.35), c["face"], line, 0.78)
    _fill(p, _ellipse(4.9, 0.2, 1.25, 1.35), c["face"], line, 0.78)

    # Shaggy bright-orange head silhouette with playful spiky tufts on crown & cheeks
    skull = QtGui.QPainterPath(QPointF(-4.8, 0.6))
    skull.cubicTo(QPointF(-5.5, -1.8), QPointF(-4.4, -4.3), QPointF(-2.2, -4.7))
    # Shaggy crown hair tufts (strictly inside y >= 1.2 at standard head y)
    skull.lineTo(QPointF(-1.4, -6.2))
    skull.lineTo(QPointF(-0.3, -4.9))
    skull.lineTo(QPointF(0.7, -6.4))
    skull.lineTo(QPointF(1.6, -4.8))
    skull.lineTo(QPointF(2.9, -5.8))
    skull.lineTo(QPointF(3.2, -4.3))
    skull.cubicTo(QPointF(5.2, -3.4), QPointF(5.6, -1.2), QPointF(4.9, 1.1))
    # Fluffy side cheek tufts
    skull.lineTo(QPointF(5.5, 2.2))
    skull.lineTo(QPointF(4.3, 2.8))
    skull.cubicTo(QPointF(3.2, 4.8), QPointF(-3.0, 4.8), QPointF(-4.3, 2.8))
    skull.lineTo(QPointF(-5.4, 2.1))
    skull.closeSubpath()
    _fill(p, skull, c["fur"], line, 0.85)

    # Bright tangerine crown highlight tuft
    tuft_hi = _poly((-1.0, -4.4), (0.5, -5.6), (1.7, -4.2))
    _fill(p, tuft_hi, c["fur_hi"], None)

    # Soft peach-tan baby face mask (heart-like brow + round cheeks)
    face = _ellipse(0.3, 0.85, 3.85, 3.25).united(_ellipse(-1.0, -0.8, 2.0, 1.7)).united(_ellipse(1.6, -0.8, 2.0, 1.7))
    _fill(p, face, c["face"], line, 0.55)

    # Rosy cheeks
    _fill(p, _ellipse(-2.15, 1.6, 0.9, 0.5), _alpha(c["cheek"], 160 if happy else 110), None)
    _fill(p, _ellipse(2.85, 1.6, 0.9, 0.5), _alpha(c["cheek"], 160 if happy else 110), None)

    # Big expressive round dark eyes
    el = (-1.15 + dx, -0.15)
    er = (1.95 + dx, -0.15)
    if closed:
        _closed_eyes(p, ((-1.15, 0.0), (1.95, 0.0)), c["eye"])
    else:
        _eyes(p, (el, er), c["eye"], blink, happy, r=1.18)

    # Cute tiny button nostrils
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(c["nose"]))
    p.drawEllipse(QPointF(0.1, 1.15), 0.34, 0.26)
    p.drawEllipse(QPointF(0.85, 1.15), 0.34, 0.26)

    # Sweet baby orangutan mouth
    if closed:
        p.setPen(_pen(c["mouth"], 0.58))
        p.drawLine(QPointF(-0.3, 2.35), QPointF(1.1, 2.35))
    elif happy:
        grin = QtGui.QPainterPath(QPointF(-0.9, 2.0))
        grin.quadTo(QPointF(0.45, 3.55), QPointF(1.8, 2.0))
        grin.closeSubpath()
        _fill(p, grin, c["mouth_open"], c["mouth"], 0.55)
    else:
        smile = QtGui.QPainterPath(QPointF(-0.75, 2.15))
        smile.quadTo(QPointF(0.45, 2.95), QPointF(1.65, 2.1))
        p.setPen(_pen(c["mouth"], 0.65))
        p.setBrush(Qt.NoBrush)
        p.drawPath(smile)

    p.restore()


def _orangutan(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float,
               happy: bool, dark: bool) -> None:
    c = ORANGUTAN
    line = c["line_dark"] if dark else c["line"]

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.6)
        # Snuggled fuzzy sleeping ball
        _fill(p, _ellipse(15.2, 23.8 - 4.7 * breathe, 7.6, 4.7 * breathe), c["fur"], line, 0.88)
        _fill(p, _ellipse(14.5, 21.8, 3.8, 2.0), c["belly"], None)
        # Cozy long arm draped over tucked knees
        _orangutan_arm(p, c, line, 12.0, 17.6, 15.2, 22.8, 21.2, 22.6)
        _orangutan_head(p, c, line, 20.6, 17.2 + 0.2 * math.sin(t * 1.6), 14.0,
                        False, 0.0, False, closed=True)
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (15.5 if run else 9.0)
        swing = math.sin(phase)
        bounce = (1.35 if run else 0.55) * abs(swing)
        lean = 12.0 if run else 6.0

        p.save()
        p.translate(0.0, -bounce)
        # Back long arm knuckle-walking
        _orangutan_arm(p, c, line, 17.6, 14.0, 19.8 - 2.6 * swing, 18.6, 21.8 - 3.6 * swing, 22.9, c["fur_dark"])
        # Back hind leg
        _orangutan_arm(p, c, line, 11.2, 18.4, 9.6 + 1.8 * swing, 21.2, 9.4 + 2.4 * swing, 22.9, c["fur_dark"])

        # Plump fuzzy torso
        p.save()
        p.translate(15.0, 16.4)
        p.rotate(lean)
        _fill(p, _ellipse(0.0, 0.0, 5.4, 4.6), c["fur"], line, 0.88)
        _fill(p, _ellipse(1.5, 0.8, 2.9, 3.1), c["belly"], None)
        p.restore()

        # Front hind leg
        _orangutan_arm(p, c, line, 13.0, 18.8, 12.2 - 1.8 * swing, 21.4, 12.4 - 2.4 * swing, 22.9)
        # Front long playful arm swinging forward
        _orangutan_arm(p, c, line, 16.4, 14.4, 18.6 + 3.0 * swing, 18.6, 20.6 + 4.0 * swing, 22.9)

        _orangutan_head(p, c, line, 20.2, 9.5 + 0.35 * math.sin(phase * 2.0), 5.0 if run else 2.0,
                        blink, look, happy)
        p.restore()
        return

    if pose in ("play", "bow"):
        is_bow = pose == "bow"
        pat = max(0.0, math.sin(t * 9.0)) * 2.4
        # Back supporting arm
        _orangutan_arm(p, c, line, 17.2, 15.6, 19.6, 19.6, 21.2, 22.9, c["fur_dark"])
        # Crouched hind legs
        _fill(p, _ellipse(10.8, 22.4, 2.2, 1.4), c["fur_dark"], line, 0.80)
        _fill(p, _ellipse(13.4, 22.6, 2.2, 1.3), c["fur"], line, 0.80)
        # Forward-tilted fuzzy torso
        p.save()
        p.translate(14.8, 17.2)
        p.rotate(20.0 if is_bow else 15.0)
        _fill(p, _ellipse(0.0, 0.0, 5.6, 4.4), c["fur"], line, 0.88)
        _fill(p, _ellipse(1.6, 1.0, 2.8, 2.6), c["belly"], None)
        p.restore()
        # Long front arm patting playfully toward rambutan
        if is_bow:
            _orangutan_arm(p, c, line, 16.6, 16.0, 20.5, 20.5, 24.4, 22.8)
        else:
            _orangutan_arm(p, c, line, 16.6, 15.8, 21.4, 19.4 - pat * 0.5, 25.8, 22.0 - pat)
        _orangutan_head(p, c, line, 20.4, 12.6 if is_bow else 11.8, 14.0 if is_bow else 9.0,
                        blink, look, True)
        return

    if pose == "hop":
        # Joyful arms-thrown-high baby leap!
        wave = 1.2 * math.sin(t * 14.0)
        _orangutan_arm(p, c, line, 12.4, 14.0, 8.2, 9.8, 7.6 + wave, 5.2, c["fur_dark"])
        _orangutan_arm(p, c, line, 19.8, 14.0, 24.2, 9.8, 24.6 - wave, 5.2)
        # Tucked happy legs
        _orangutan_arm(p, c, line, 13.6, 19.6, 12.2, 21.8, 12.6, 22.8, c["fur_dark"])
        _orangutan_arm(p, c, line, 18.6, 19.6, 20.0, 21.8, 19.6, 22.8)
        _fill(p, _ellipse(16.0, 16.4, 5.1, 4.9), c["fur"], line, 0.88)
        _fill(p, _ellipse(16.4, 17.0, 3.0, 3.2), c["belly"], None)
        _orangutan_head(p, c, line, 16.2, 9.0, -3.0, blink, look, True)
        return

    if pose == "happy":
        bounce = 0.7 * abs(math.sin(t * 7.0))
        wave = 1.6 * math.sin(t * 11.0)
        p.save()
        p.translate(0.0, -bounce)
        _orangutan_arm(p, c, line, 12.2, 14.8, 8.8, 19.2, 9.8, 22.8, c["fur_dark"])
        # One long arm waving enthusiastically high!
        _orangutan_arm(p, c, line, 19.8, 14.4, 24.4, 10.6, 25.2 + wave, 5.6)
        _fill(p, _ellipse(16.0, 17.6, 5.3, 5.2), c["fur"], line, 0.88)
        _fill(p, _ellipse(16.4, 18.2, 3.1, 3.4), c["belly"], None)
        _fill(p, _ellipse(13.2, 22.7, 2.0, 1.2), c["face"], line, 0.75)
        _fill(p, _ellipse(18.8, 22.7, 2.0, 1.2), c["face"], line, 0.75)
        _orangutan_head(p, c, line, 16.2, 9.6, 4.0 * math.sin(t * 7.0), blink, look, True)
        p.restore()
        return

    # sit (adorable seated Bornean baby orangutan with long relaxed arms)
    sway = math.sin(t * 1.8)
    _orangutan_arm(p, c, line, 12.2, 15.2, 8.4, 19.2, 9.6, 22.8, c["fur_dark"])
    _fill(p, _ellipse(16.0, 17.8, 5.4, 5.2), c["fur"], line, 0.88)
    _fill(p, _ellipse(16.4, 18.4, 3.1, 3.4), c["belly"], None)
    # Cute grasping baby feet
    _fill(p, _ellipse(13.2, 22.7, 2.0, 1.2), c["face"], line, 0.75)
    _fill(p, _ellipse(18.8, 22.7, 2.0, 1.2), c["face"], line, 0.75)
    # Long playful front arm resting by knee / gentle wave
    _orangutan_arm(p, c, line, 19.6, 15.4, 23.4, 18.8, 22.4 + 0.5 * sway, 22.7)
    _orangutan_head(p, c, line, 16.2, 9.8, 2.5 * sway, blink, look, happy)


# ---------------------------------------------------------------------------------------------- 3. Sun Bear (Beruang Madu)

def _sun_bear_crescent(p: QtGui.QPainter, c: dict[str, str], cx: float, cy: float,
                       rx: float = 3.2, ry: float = 2.4, tilt_deg: float = 0.0) -> None:
    """Iconic golden-yellow U-shaped rising-sun chest patch of the Malayan Sun Bear."""
    p.save()
    p.translate(cx, cy)
    p.rotate(tilt_deg)
    crescent = QtGui.QPainterPath(QPointF(-rx, -ry * 0.45))
    crescent.cubicTo(QPointF(-rx * 0.92, ry * 1.05), QPointF(rx * 0.92, ry * 1.05), QPointF(rx, -ry * 0.45))
    crescent.cubicTo(QPointF(rx * 0.58, ry * 0.32), QPointF(-rx * 0.58, ry * 0.32), QPointF(-rx, -ry * 0.45))
    crescent.closeSubpath()
    _fill(p, crescent, c["crescent"], None)
    # Sunny inner highlight band
    inner = QtGui.QPainterPath(QPointF(-rx * 0.68, -ry * 0.10))
    inner.quadTo(QPointF(0.0, ry * 0.75), QPointF(rx * 0.68, -ry * 0.10))
    p.setPen(_pen(c["crescent_hi"], 0.48))
    p.setBrush(Qt.NoBrush)
    p.drawPath(inner)
    p.restore()


def _sun_bear_head(p: QtGui.QPainter, c: dict[str, str], line: str,
                   hx: float, hy: float, tilt_deg: float,
                   blink: bool, look: float, happy: bool, closed: bool = False) -> None:
    """Glossy black-brown Sun Bear head with small round ears, pale snout, and honey-loving tongue."""
    dx = 0.65 * look
    p.save()
    p.translate(hx, hy)
    p.rotate(tilt_deg)

    # Iconic small low-set round bear ears
    for ex in (-4.1, 4.1):
        _fill(p, _ellipse(ex, -3.2, 1.55, 1.5), c["fur"], line, 0.82)
        _fill(p, _ellipse(ex, -3.15, 0.78, 0.72), c["snout_shade"], None)

    # Broad cute glossy bear head
    _fill(p, _ellipse(0.0, 0.0, 5.15, 4.45), c["fur"], line, 0.88)
    # Soft fur highlight arc on forehead
    p.setPen(_pen(c["fur_hi"], 0.65))
    p.setBrush(Qt.NoBrush)
    p.drawArc(QtCore.QRectF(-3.2, -3.5, 5.2, 3.0), 35 * 16, 110 * 16)

    # Pale snout & subtle light-tan brow dots (classic sun bear face marking)
    _fill(p, _ellipse(0.85, 1.55, 2.75, 2.15), c["snout"], line, 0.55)
    _fill(p, _ellipse(-1.45, -1.75, 0.65, 0.35), c["snout_shade"], None)
    _fill(p, _ellipse(2.05, -1.75, 0.65, 0.35), c["snout_shade"], None)

    # Expressive eyes (bright white sclera glint / smiling arcs visible against dark fur!)
    el = (-1.45 + dx, -0.55)
    er = (2.15 + dx, -0.55)
    if closed:
        _closed_eyes(p, ((-1.45, -0.45), (2.15, -0.45)), c["snout"])
    elif blink or happy:
        _eyes(p, (el, er), c["snout"], blink, happy, r=0.95)
    else:
        p.setPen(Qt.NoPen)
        for ex, ey in (el, er):
            p.setBrush(QtGui.QColor(c["snout"]))
            p.drawEllipse(QPointF(ex, ey), 1.05, 1.12)
            p.setBrush(QtGui.QColor(c["eye"]))
            p.drawEllipse(QPointF(ex + 0.1 * look, ey), 0.78, 0.86)
            p.setBrush(QtGui.QColor("#ffffff"))
            p.drawEllipse(QPointF(ex + 0.25, ey - 0.30), 0.28, 0.28)

    if happy and not closed:
        _fill(p, _ellipse(-2.5, 1.2, 0.85, 0.45), _alpha(c["cheek"], 165), None)
        _fill(p, _ellipse(3.35, 1.2, 0.85, 0.45), _alpha(c["cheek"], 165), None)

    # Shiny dark bear nose & cute mouth (+ playful pink tongue when happy!)
    _fill(p, _ellipse(1.15, 0.85, 1.1, 0.78), c["nose"], None)
    if happy and not closed:
        tongue = _rrect(0.55, 2.1, 1.3, 1.75, 0.65)
        _fill(p, tongue, c["tongue"], c["nose"], 0.45)
    if not closed:
        p.setPen(_pen(c["nose"], 0.58))
        p.setBrush(Qt.NoBrush)
        m = QtGui.QPainterPath(QPointF(0.25, 2.05))
        m.quadTo(QPointF(1.15, 2.65), QPointF(2.05, 2.05))
        p.drawPath(m)

    p.restore()


def _sun_bear_legs(p: QtGui.QPainter, c: dict[str, str], line: str,
                   xs: tuple[float, ...], top_y: float, phase: float | None) -> None:
    """Chunky bear legs with pale paw tips."""
    for k, x in enumerate(xs):
        dx = 0.0 if phase is None else 1.45 * math.sin(phase + (math.pi if k % 2 else 0.0))
        leg = _rrect(x + dx, top_y, 2.8, UNIT_H - top_y, 1.2)
        _fill(p, leg, c["fur"], line, 0.84)
        _fill(p, _ellipse(x + dx + 1.85, 23.35, 0.75, 0.42), c["paw_pad"], None)


def _sun_bear(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float,
              happy: bool, dark: bool) -> None:
    c = SUN_BEAR
    line = c["line_dark"] if dark else c["line"]

    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.6)
        _fill(p, _ellipse(14.6, 23.9 - 4.8 * breathe, 9.6, 4.8 * breathe), c["fur"], line, 0.88)
        # Golden chest crescent peeking warmly at front chest
        _sun_bear_crescent(p, c, 20.6, 20.8, rx=2.4, ry=1.7, tilt_deg=-15.0)
        # Tucked front paw pillow
        _fill(p, _ellipse(24.6, 22.8, 2.2, 1.15), c["fur"], line, 0.80)
        _sun_bear_head(p, c, line, 22.2, 18.2 + 0.2 * math.sin(t * 1.6), 10.0,
                       False, 0.0, False, closed=True)
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (15.0 if run else 8.5)
        bob = (0.65 if run else 0.35) * abs(math.sin(phase * 2.0))
        _sun_bear_legs(p, c, line, (7.8, 10.6, 17.0, 19.6), 16.4, phase)
        # Plump quadruped bear body
        p.save()
        p.translate(14.4, 15.2 - bob * 0.4)
        p.rotate(4.0 if run else 0.0)
        _fill(p, _ellipse(0.0, 0.0, 8.2, 5.1), c["fur"], line, 0.88)
        _fill(p, _ellipse(-6.8, -0.8, 1.3, 1.2), c["fur"], line, 0.78)  # tiny bear bobtail
        # Golden sun crescent prominently across chest
        _sun_bear_crescent(p, c, 5.6, 0.9, rx=2.5, ry=2.1, tilt_deg=-18.0)
        p.restore()
        _sun_bear_head(p, c, line, 22.4, 10.2 - bob, 4.0 if run else 1.5, blink, look, happy or run)
        return

    if pose in ("play", "bow"):
        is_bow = pose == "bow"
        pat = max(0.0, math.sin(t * 9.0)) * 2.1
        _sun_bear_legs(p, c, line, (8.0, 10.8), 14.8, None)
        p.save()
        p.translate(14.8, 16.2)
        p.rotate(18.0 if is_bow else 15.0)
        _fill(p, _ellipse(0.0, 0.0, 7.8, 4.9), c["fur"], line, 0.88)
        _fill(p, _ellipse(-6.8, -1.2, 1.3, 1.2), c["fur"], line, 0.78)
        _sun_bear_crescent(p, c, 5.4, 1.1, rx=2.4, ry=2.0, tilt_deg=-16.0)
        p.restore()
        # Front paws stretched forward (one patting honeycomb ball)
        _fill(p, _rrect(17.8, 21.4, 6.2, 2.5, 1.2), c["fur"], line, 0.82)
        lift = 0.0 if is_bow else pat
        _fill(p, _rrect(19.4, 21.4 - lift, 6.6, 2.5, 1.2), c["fur"], line, 0.82)
        _fill(p, _ellipse(25.2, 22.6 - lift, 0.7, 0.55), c["paw_pad"], None)
        _sun_bear_head(p, c, line, 22.2, 13.6 if is_bow else 13.0, 12.0 if is_bow else 8.0,
                       blink, look, True)
        return

    if pose == "hop":
        # Cheerful upright cub hop with paws out & golden crescent shining!
        _fill(p, _ellipse(16.0, 17.0, 6.2, 5.5), c["fur"], line, 0.88)
        _sun_bear_crescent(p, c, 16.4, 15.6, rx=3.5, ry=2.4)
        # Raised happy bear arms
        _stroke(p, _poly_curve((11.0, 15.2), (8.2, 13.4), (7.6, 10.6)), c["fur"], 2.4, line, 0.80)
        _stroke(p, _poly_curve((21.0, 15.2), (23.8, 13.4), (24.4, 10.6)), c["fur"], 2.4, line, 0.80)
        # Cute tucked paws lifted off ground
        _fill(p, _ellipse(13.0, 22.2, 2.2, 1.35), c["fur"], line, 0.82)
        _fill(p, _ellipse(19.2, 22.2, 2.2, 1.35), c["fur"], line, 0.82)
        _fill(p, _ellipse(13.0, 22.2, 1.0, 0.65), c["paw_pad"], None)
        _fill(p, _ellipse(19.2, 22.2, 1.0, 0.65), c["paw_pad"], None)
        _sun_bear_head(p, c, line, 16.2, 9.2, -3.0, blink, look, True)
        return

    if pose == "happy":
        # Adorable sitting belly-pat bounce!
        bounce = 0.65 * abs(math.sin(t * 8.0))
        pat = math.sin(t * 12.0)
        p.save()
        p.translate(0.0, -bounce)
        _fill(p, _ellipse(16.0, 17.8, 6.4, 5.6), c["fur"], line, 0.88)
        _sun_bear_crescent(p, c, 16.4, 16.0, rx=3.6, ry=2.5)
        # Hind seated bear feet with cute pads facing forward
        for fx in (12.4, 19.6):
            _fill(p, _ellipse(fx, 22.5, 2.3, 1.4), c["fur"], line, 0.82)
            _fill(p, _ellipse(fx, 22.5, 1.05, 0.68), c["paw_pad"], None)
        # Front paws happily patting the golden tummy!
        _stroke(p, _poly_curve((10.6, 16.2), (11.2, 18.4), (13.4, 18.6 - 0.9 * max(0.0, pat))),
                c["fur"], 2.3, line, 0.80)
        _stroke(p, _poly_curve((21.4, 16.2), (20.8, 18.4), (18.6, 18.6 - 0.9 * max(0.0, -pat))),
                c["fur"], 2.3, line, 0.80)
        _sun_bear_head(p, c, line, 16.2, 9.8, 4.5 * math.sin(t * 8.0), blink, look, True)
        p.restore()
        return

    # sit (iconic seated Beruang Madu showing bright golden sun crescent)
    sway = math.sin(t * 1.6)
    _fill(p, _ellipse(16.0, 17.8, 6.4, 5.6), c["fur"], line, 0.88)
    _sun_bear_crescent(p, c, 16.4, 16.0, rx=3.6, ry=2.5)
    for fx in (12.4, 19.6):
        _fill(p, _ellipse(fx, 22.6, 2.3, 1.35), c["fur"], line, 0.82)
        _fill(p, _ellipse(fx, 22.6, 1.05, 0.65), c["paw_pad"], None)
    # Relaxed front paws resting gently by sides/tummy
    _stroke(p, _poly_curve((10.6, 16.4), (10.2, 19.2), (12.6, 20.0)), c["fur"], 2.3, line, 0.80)
    _stroke(p, _poly_curve((21.4, 16.4), (21.8, 19.2), (19.4, 20.0 + 0.35 * sway)), c["fur"], 2.3, line, 0.80)
    _sun_bear_head(p, c, line, 16.2, 10.1, 2.2 * sway, blink, look, happy)


def _poly_curve(p0: tuple[float, float], p1: tuple[float, float],
                p2: tuple[float, float]) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath(QPointF(*p0))
    path.quadTo(QPointF(*p1), QPointF(*p2))
    return path


# ---------------------------------------------------------------------------------------------- public API

def paint_body(p: QtGui.QPainter, kind: str, pose: str, t: float,
               blink: bool, look: float, dark: bool, happy: bool) -> None:
    """Draw the Sarawak/Borneo pet body in 32 x 24 unit coordinates, standing on y = 24.0 facing right."""
    if kind == "hornbill":
        _hornbill(p, pose, t, blink, look, happy, dark)
    elif kind == "orangutan":
        _orangutan(p, pose, t, blink, look, happy, dark)
    elif kind == "sun_bear":
        _sun_bear(p, pose, t, blink, look, happy, dark)
    else:
        _hornbill(p, pose, t, blink, look, happy, dark)


def head_anchor(
    kind: str, pose: str, t: float
) -> tuple[float, float, float, float, tuple[float, float], tuple[float, float] | None]:
    """Return (cx, cy, tilt_deg, scale, eye_l, eye_r) in 32 x 24 unit coords so hats & shades fit every pose."""
    if kind == "hornbill":
        if pose == "sleep":
            hx, hy, tilt = 19.6, 14.4 + 0.25 * math.sin(t * 1.6), 14.0
            cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
            ex, ey = _rot_pt(hx + 1.05, hy - 0.25, hx, hy, tilt)
            return (cx, cy, tilt, 0.80, (ex, ey), None)
        if pose == "run":
            phase = t * 16.0
            hop = abs(math.sin(phase)) * 2.2
            tilt = 7.0 + 2.5 * math.sin(phase)
            hx, hy = 20.6, 9.6 - hop
            cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
            ex, ey = _rot_pt(hx + 1.05, hy - 0.35, hx, hy, tilt)
            return (cx, cy, tilt, 0.82, (ex, ey), None)
        if pose == "walk":
            phase = t * 9.0
            hop = abs(math.sin(phase)) * 1.9
            tilt = 3.0 * math.sin(phase)
            hx, hy = 19.4, 9.0 - hop
            cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
            ex, ey = _rot_pt(hx + 1.05, hy - 0.35, hx, hy, tilt)
            return (cx, cy, tilt, 0.82, (ex, ey), None)
        if pose in ("play", "bow"):
            is_bow = pose == "bow"
            tilt = 22.0 if is_bow else (14.0 + 5.0 * math.sin(t * 11.0))
            hx, hy = 20.2, 12.2 if is_bow else 11.4
            cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
            ex, ey = _rot_pt(hx + 1.05, hy - 0.35, hx, hy, tilt)
            return (cx, cy, tilt, 0.82, (ex, ey), None)
        if pose == "hop":
            hx, hy, tilt = 19.0, 8.2, -5.0
            cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
            ex, ey = _rot_pt(hx + 1.05, hy - 0.35, hx, hy, tilt)
            return (cx, cy, tilt, 0.82, (ex, ey), None)
        if pose == "happy":
            bounce = 0.7 * abs(math.sin(t * 7.5))
            tilt = -3.0 + 4.0 * math.sin(t * 13.0)
            hx, hy = 18.8, 8.2 - bounce
            cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
            ex, ey = _rot_pt(hx + 1.05, hy - 0.35, hx, hy, tilt)
            return (cx, cy, tilt, 0.82, (ex, ey), None)
        sway = math.sin(t * 1.6)
        hx, hy, tilt = 18.8, 8.8 + 0.2 * sway, 2.0 * sway
        cx, cy = _rot_pt(hx - 0.5, hy - 3.0, hx, hy, tilt)
        ex, ey = _rot_pt(hx + 1.05, hy - 0.35, hx, hy, tilt)
        return (cx, cy, tilt, 0.82, (ex, ey), None)

    if kind == "orangutan":
        if pose == "sleep":
            hx, hy, tilt = 20.6, 17.2 + 0.2 * math.sin(t * 1.6), 14.0
            scale = 0.90
        elif pose in ("walk", "run"):
            run = pose == "run"
            phase = t * (15.5 if run else 9.0)
            bounce = (1.35 if run else 0.55) * abs(math.sin(phase))
            hx = 20.2
            hy = 9.5 + 0.35 * math.sin(phase * 2.0) - bounce
            tilt = 5.0 if run else 2.0
            scale = 0.95
        elif pose in ("play", "bow"):
            is_bow = pose == "bow"
            hx, hy = 20.4, 12.6 if is_bow else 11.8
            tilt = 14.0 if is_bow else 9.0
            scale = 0.94
        elif pose == "hop":
            hx, hy, tilt, scale = 16.2, 9.0, -3.0, 0.96
        elif pose == "happy":
            bounce = 0.7 * abs(math.sin(t * 7.0))
            hx, hy = 16.2, 9.6 - bounce
            tilt = 4.0 * math.sin(t * 7.0)
            scale = 0.96
        else:
            sway = math.sin(t * 1.8)
            hx, hy, tilt, scale = 16.2, 9.8, 2.5 * sway, 0.96
        cx, cy = _rot_pt(hx, hy - 5.1, hx, hy, tilt)
        e1 = _rot_pt(hx - 1.15, hy - 0.15, hx, hy, tilt)
        e2 = _rot_pt(hx + 1.95, hy - 0.15, hx, hy, tilt)
        return (cx, cy, tilt, scale, e1, e2)

    # sun_bear
    if pose == "sleep":
        hx, hy, tilt, scale = 22.2, 18.2 + 0.2 * math.sin(t * 1.6), 10.0, 0.90
    elif pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (15.0 if run else 8.5)
        bob = (0.65 if run else 0.35) * abs(math.sin(phase * 2.0))
        hx, hy = 22.4, 10.2 - bob
        tilt = 4.0 if run else 1.5
        scale = 0.96
    elif pose in ("play", "bow"):
        is_bow = pose == "bow"
        hx, hy = 22.2, 13.6 if is_bow else 13.0
        tilt = 12.0 if is_bow else 8.0
        scale = 0.94
    elif pose == "hop":
        hx, hy, tilt, scale = 16.2, 9.2, -3.0, 0.96
    elif pose == "happy":
        bounce = 0.65 * abs(math.sin(t * 8.0))
        hx, hy = 16.2, 9.8 - bounce
        tilt = 4.5 * math.sin(t * 8.0)
        scale = 0.96
    else:
        sway = math.sin(t * 1.6)
        hx, hy, tilt, scale = 16.2, 10.1, 2.2 * sway, 0.96
    cx, cy = _rot_pt(hx, hy - 4.4, hx, hy, tilt)
    e1 = _rot_pt(hx - 1.45, hy - 0.55, hx, hy, tilt)
    e2 = _rot_pt(hx + 2.15, hy - 0.55, hx, hy, tilt)
    return (cx, cy, tilt, scale, e1, e2)


def trick_transform(
    p: QtGui.QPainter, kind: str, u: float
) -> tuple[str, list[tuple[float, float, float, str]]]:
    """Apply painter transform for each Borneo species' signature trick (u in 0..1).

    Returns ``(draw_pose, extra_sparkles)`` where each sparkle is ``(x, y, radius, glow_hex)``.
    """
    u = max(0.0, min(1.0, float(u)))

    if kind == "hornbill":
        # Proud wing-spread flutter!
        if u < 0.20:
            draw_pose = "bow"
            sq = 1.0 - 0.08 * math.sin(math.pi * (u / 0.20))
            p.translate(15.5, 23.8)
            p.scale(1.0 / sq, sq)
            p.translate(-15.5, -23.8)
        elif u < 0.82:
            f = (u - 0.20) / 0.62
            draw_pose = "hop"
            lift = math.sin(math.pi * f) * 3.0
            sway = 8.0 * math.sin(f * math.pi * 4.0)
            p.translate(15.5, 16.0 - lift)
            p.rotate(sway)
            p.translate(-15.5, -16.0)
        else:
            f = (u - 0.82) / 0.18
            draw_pose = "happy"
            sq = 1.0 - 0.07 * math.sin(math.pi * f)
            p.translate(15.5, 23.8)
            p.scale(1.0 / sq, sq)
            p.translate(-15.5, -23.8)
        sparkles = [
            (27.0, 4.6, 1.35, "#ff9e44"),
            (7.2, 6.4, 1.20, "#f7cb3b"),
        ]
        return draw_pose, sparkles

    if kind == "orangutan":
        # Joyful somersault tumble!
        if u < 0.16:
            draw_pose = "play"
            f = u / 0.16
            p.translate(16.0, 23.8)
            p.rotate(8.0 * f)
            p.translate(-16.0, -23.8)
        elif u < 0.84:
            f = (u - 0.16) / 0.68
            draw_pose = "hop"
            lift = math.sin(math.pi * f) * 3.8
            surge = 1.6 * math.sin(2.0 * math.pi * f)
            p.translate(16.0 + surge, 15.2 - lift)
            p.rotate(360.0 * f)
            p.translate(-16.0, -15.2)
        else:
            f = (u - 0.84) / 0.16
            draw_pose = "happy"
            sq = 1.0 - 0.09 * math.sin(math.pi * f)
            p.translate(16.0, 23.8)
            p.scale(1.0 / sq, sq)
            p.translate(-16.0, -23.8)
        sparkles = [
            (26.0, 5.0, 1.35, "#ffd95e"),
            (6.4, 5.8, 1.25, "#6dd468"),
        ]
        return draw_pose, sparkles

    # sun_bear: happy sitting belly-pat bounce!
    draw_pose = "happy"
    bounces = math.sin(u * math.pi * 3.0)
    lift = abs(bounces) * 2.2
    tilt = 7.0 * math.sin(u * math.pi * 6.0) * math.sin(math.pi * u)
    sq = 1.0 + 0.07 * (abs(bounces) - 0.5)
    p.translate(16.0, 23.8 - lift)
    p.rotate(tilt)
    p.scale(1.0 / sq, sq)
    p.translate(-16.0, -23.8)
    sparkles = [
        (25.8, 5.4, 1.35, "#f7c632"),
        (6.6, 6.2, 1.25, "#ffe680"),
    ]
    return draw_pose, sparkles


def _draw_sparkle_star(p: QtGui.QPainter, cx: float, cy: float, r: float, color: str) -> None:
    if r <= 0.12:
        return
    star = QtGui.QPainterPath()
    for k in range(8):
        rad = r if k % 2 == 0 else r * 0.30
        ang = -math.pi / 2.0 + k * math.pi / 4.0
        pt = QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang))
        if k == 0:
            star.moveTo(pt)
        else:
            star.lineTo(pt)
    star.closeSubpath()
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(color))
    p.drawPath(star)


def paint_trick_overlay(p: QtGui.QPainter, kind: str, u: float, dark: bool) -> None:
    """Foreground trick FX in 32 x 24 units for each Borneo pet."""
    u = max(0.0, min(1.0, float(u)))
    env = math.sin(math.pi * u)
    if env <= 0.02:
        return

    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        alpha = int(max(30, min(240, 235 * env)))

        if kind == "hornbill":
            # Proud wing-flutter air arcs + drifting Kenyalang feathers!
            arc_col = QtGui.QColor("#ffe082" if dark else "#e86a2a")
            arc_col.setAlpha(alpha)
            p.setBrush(Qt.NoBrush)
            p.setPen(_pen(arc_col, 0.72))
            for idx, (cx, cy, start_a) in enumerate(((7.2, 9.8, 125), (23.2, 8.6, 20))):
                rr = 3.2 + 1.4 * u + idx * 0.3
                p.drawArc(QtCore.QRectF(cx - rr, cy - rr, rr * 2.0, rr * 2.0), start_a * 16, 65 * 16)
                rr2 = rr + 1.5
                p.drawArc(QtCore.QRectF(cx - rr2, cy - rr2, rr2 * 2.0, rr2 * 2.0), (start_a + 12) * 16, 48 * 16)

            # Drifting miniature black-banded white & crimson feathers
            outline = HORNBILL["line_dark"] if dark else HORNBILL["line"]
            for k, (fx0, fy0, ang0) in enumerate(((5.6, 13.8, -32.0), (25.6, 12.2, 28.0))):
                drift_x = fx0 + (-1.6 if k == 0 else 1.6) * u + 0.6 * math.sin(u * 10.0 + k)
                drift_y = fy0 - 3.6 * u + 1.4 * u * u
                p.save()
                p.translate(drift_x, drift_y)
                p.rotate(ang0 + 25.0 * math.sin(u * 8.0 + k))
                feather = _ellipse(0.0, 0.0, 1.85, 0.65)
                col_f = QtGui.QColor(HORNBILL["white"]) if k == 0 else QtGui.QColor(HORNBILL["casque"])
                col_f.setAlpha(alpha)
                ol = QtGui.QColor(outline)
                ol.setAlpha(alpha)
                _fill(p, feather, col_f, ol, 0.42)
                if k == 0:
                    band = QtGui.QColor(HORNBILL["tail_band"])
                    band.setAlpha(alpha)
                    p.setPen(Qt.NoPen)
                    p.setBrush(band)
                    p.drawRect(QtCore.QRectF(-0.35, -0.58, 0.7, 1.16))
                p.restore()
            return

        if kind == "orangutan":
            # Somersault tumble motion speed rings + cheerful rainforest leaf puffs!
            swoosh = QtGui.QColor("#ffb86c" if dark else "#d95d18")
            swoosh.setAlpha(alpha)
            p.setBrush(Qt.NoBrush)
            p.setPen(_pen(swoosh, 0.78))
            ang_off = int(u * 360.0)
            p.drawArc(QtCore.QRectF(6.8, 5.2, 18.4, 15.6), (30 - ang_off) * 16, 75 * 16)
            p.drawArc(QtCore.QRectF(8.6, 6.8, 14.8, 12.4), (210 - ang_off) * 16, 70 * 16)

            # Tiny bouncing jungle leaves & golden star dots
            leaf_col = QtGui.QColor("#7ee372" if dark else "#3aa646")
            leaf_col.setAlpha(alpha)
            leaf_ol = QtGui.QColor("#235c28" if not dark else "#b9f7b0")
            leaf_ol.setAlpha(alpha)
            for k, (lx, ly, rot) in enumerate(((6.2, 8.2, -35.0), (26.4, 10.6, 40.0))):
                p.save()
                p.translate(lx + (k * 2 - 1) * 1.4 * u, ly - 2.2 * math.sin(math.pi * u))
                p.rotate(rot + 45.0 * u)
                leaf = QtGui.QPainterPath(QPointF(-1.4, 0.0))
                leaf.quadTo(QPointF(0.0, -1.1), QPointF(1.5, 0.0))
                leaf.quadTo(QPointF(0.0, 1.1), QPointF(-1.4, 0.0))
                leaf.closeSubpath()
                _fill(p, leaf, leaf_col, leaf_ol, 0.42)
                p.restore()
            _draw_sparkle_star(p, 25.0, 5.8 - 1.2 * env, 1.25 * env, "#ffe266")
            return

        # sun_bear: joyful golden honey sparkles & belly-pat pulse rings!
        pulse_col = QtGui.QColor("#ffe680" if dark else "#e6a412")
        pulse_col.setAlpha(alpha)
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen(pulse_col, 0.72))
        pulse = (u * 3.0) % 1.0
        pr = 2.6 + 4.4 * pulse
        p.drawArc(QtCore.QRectF(16.2 - pr, 16.0 - pr * 0.75, pr * 2.0, pr * 1.5), 25 * 16, 45 * 16)
        p.drawArc(QtCore.QRectF(16.2 - pr, 16.0 - pr * 0.75, pr * 2.0, pr * 1.5), 110 * 16, 45 * 16)

        # Floating golden honey droplets & sparkles
        honey = QtGui.QColor("#f7c632")
        honey.setAlpha(alpha)
        honey_ol = QtGui.QColor("#996206" if not dark else "#fff2b3")
        honey_ol.setAlpha(alpha)
        for k, (hx, hy) in enumerate(((7.0, 11.4), (25.4, 10.6), (24.4, 4.6))):
            fy = hy - 2.0 * math.sin(math.pi * ((u + k * 0.22) % 1.0))
            if k < 2:
                drop = QtGui.QPainterPath(QPointF(hx, fy - 1.35))
                drop.cubicTo(QPointF(hx + 1.0, fy + 0.1), QPointF(hx + 0.85, fy + 1.15), QPointF(hx, fy + 1.15))
                drop.cubicTo(QPointF(hx - 0.85, fy + 1.15), QPointF(hx - 1.0, fy + 0.1), QPointF(hx, fy - 1.35))
                drop.closeSubpath()
                _fill(p, drop, honey, honey_ol, 0.42)
            else:
                _draw_sparkle_star(p, hx, fy, 1.45 * env, "#ffe97a")
        _draw_sparkle_star(p, 8.2, 5.4, 1.25 * env, "#ffd447")
        _draw_sparkle_star(p, 26.8, 6.8, 1.15 * env, "#fff09e")
    finally:
        p.restore()


def paint_toy(p: QtGui.QPainter, kind: str, r: float, spin: float) -> None:
    """Draw the Borneo pet's toy centered at (0, 0) with radius *r* and rotation *spin* (radians).

    - ``hornbill``: round red wild fig
    - ``orangutan``: spiky red rambutan fruit
    - ``sun_bear``: golden honeycomb ball
    """
    if r <= 0.0:
        return
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.rotate(math.degrees(spin))
        lw = max(0.75, r * 0.16)

        if kind == "hornbill":
            # Round red wild fig (plump ruby-crimson fruit with tiny green calyx/leaf & golden seeds)
            fig = QtGui.QPainterPath(QPointF(0.0, -r * 1.05))
            fig.cubicTo(QPointF(r * 0.72, -r * 0.92), QPointF(r * 1.05, -r * 0.25), QPointF(r * 0.96, r * 0.35))
            fig.cubicTo(QPointF(r * 0.85, r * 0.98), QPointF(-r * 0.85, r * 0.98), QPointF(-r * 0.96, r * 0.35))
            fig.cubicTo(QPointF(-r * 1.05, -r * 0.25), QPointF(-r * 0.72, -r * 0.92), QPointF(0.0, -r * 1.05))
            fig.closeSubpath()
            _fill(p, fig, "#d93245", "#6e1320", lw)
            # Subtle berry shading & glossy highlight
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#a81c2e"))
            p.drawEllipse(QPointF(r * 0.22, r * 0.34), r * 0.55, r * 0.36)
            p.setBrush(QtGui.QColor("#ff8a97"))
            p.drawEllipse(QPointF(-r * 0.32, -r * 0.22), r * 0.28, r * 0.22)
            # Tiny golden wild-fig speckles
            p.setBrush(QtGui.QColor("#ffd27a"))
            for sx, sy in ((-0.15, 0.35), (0.32, -0.05), (0.08, 0.55)):
                p.drawEllipse(QPointF(r * sx, r * sy), max(0.45, r * 0.08), max(0.45, r * 0.08))
            # Cute tiny green leaf-stem nub on top
            stem = _poly((-r * 0.15, -r * 0.96), (r * 0.15, -r * 0.96), (r * 0.25, -r * 1.24), (-r * 0.05, -r * 1.24))
            _fill(p, stem, "#499c3c", "#23571c", max(0.55, lw * 0.7))
            leaf = QtGui.QPainterPath(QPointF(r * 0.08, -r * 1.06))
            leaf.quadTo(QPointF(r * 0.62, -r * 1.38), QPointF(r * 0.76, -r * 0.96))
            leaf.quadTo(QPointF(r * 0.40, -r * 0.85), QPointF(r * 0.08, -r * 1.06))
            _fill(p, leaf, "#5eb84d", "#23571c", max(0.55, lw * 0.65))
            return

        if kind == "orangutan":
            # Spiky red rambutan fruit! Lively curved crimson-to-lime hairs ("rambut") around a bright red orb
            core_r = r * 0.74
            spokes = 10
            for k in range(spokes):
                ang = k * (2.0 * math.pi / spokes)
                ca, sa = math.cos(ang), math.sin(ang)
                tx, ty = -sa, ca
                p0 = QPointF(core_r * 0.88 * ca, core_r * 0.88 * sa)
                pm = QPointF((core_r + r * 0.24) * ca + r * 0.14 * tx, (core_r + r * 0.24) * sa + r * 0.14 * ty)
                p1 = QPointF(r * 1.18 * ca + r * 0.08 * tx, r * 1.18 * sa + r * 0.08 * ty)
                hair = QtGui.QPainterPath(p0)
                hair.quadTo(pm, p1)
                p.setBrush(Qt.NoBrush)
                p.setPen(_pen("#78111b", max(0.75, r * 0.20)))
                p.drawPath(hair)
                p.setPen(_pen("#e82c3e" if k % 2 == 0 else "#77c43b", max(0.55, r * 0.12)))
                p.drawPath(hair)

            _fill(p, _ellipse(0.0, 0.0, core_r, core_r), "#e62e3d", "#78111b", lw)
            # Soft highlight & rambutan surface bumps
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#ff858f"))
            p.drawEllipse(QPointF(-core_r * 0.30, -core_r * 0.30), core_r * 0.26, core_r * 0.20)
            p.setBrush(QtGui.QColor("#b81827"))
            for bx, by in ((0.28, 0.25), (-0.20, 0.35), (0.35, -0.18)):
                p.drawEllipse(QPointF(core_r * bx, core_r * by), core_r * 0.12, core_r * 0.12)
            return

        # sun_bear: golden honeycomb ball!
        ball = _ellipse(0.0, 0.0, r, r)
        _fill(p, ball, "#f7c22e", "#875309", lw)
        # Crisp hexagonal honeycomb cells clipped inside the ball
        p.save()
        p.setClipPath(ball, Qt.IntersectClip)
        hr = r * 0.42
        p.setPen(_pen("#b8750c", max(0.6, r * 0.11)))
        for hx_c, hy_c, fill_c in (
            (0.0, 0.0, "#ffd95c"),
            (-hr * 1.5, -hr * 0.86, "#e8a517"),
            (hr * 1.5, -hr * 0.86, "#f2b824"),
            (-hr * 1.5, hr * 0.86, "#e8a517"),
            (hr * 1.5, hr * 0.86, "#df9912"),
            (0.0, -hr * 1.72, "#ffe37a"),
            (0.0, hr * 1.72, "#df9912"),
        ):
            hx_pts = tuple(
                (hx_c + hr * math.cos(math.pi / 3.0 * k), hy_c + hr * math.sin(math.pi / 3.0 * k))
                for k in range(6)
            )
            p.setBrush(QtGui.QColor(fill_c))
            p.drawPath(_poly(*hx_pts))
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(255, 250, 215, 210))
        p.drawEllipse(QPointF(-r * 0.32, -r * 0.34), r * 0.26, r * 0.18)
        p.restore()
        # Crisp outer ring
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen("#875309", lw))
        p.drawPath(ball)
    finally:
        p.restore()


def paint_treat(p: QtGui.QPainter, kind: str, size: float, bite: float) -> None:
    """Draw the Borneo pet's treat centered at (0, 0) with *size* and nibble progress *bite* (0..1, with crumbs).

    - ``hornbill``: split juicy fig fruit
    - ``orangutan``: peeled yellow banana
    - ``sun_bear``: dripping golden honeycomb wedge
    """
    if size <= 0.0:
        return
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        b = max(0.0, min(1.0, float(bite)))
        rem = max(0.28, 1.0 - 0.65 * b)
        r = size * 0.5 * rem
        lw = max(0.75, size * 0.085)

        if kind == "hornbill":
            # Split juicy fig fruit half: dark plum-ruby outer skin, pale cream inner ring, luscious coral-red seeded core
            outer = QtGui.QPainterPath(QPointF(0.0, -r * 0.98))
            outer.cubicTo(QPointF(r * 0.95, -r * 0.68), QPointF(r * 1.08, r * 0.85), QPointF(0.0, r * 0.96))
            outer.cubicTo(QPointF(-r * 1.08, r * 0.85), QPointF(-r * 0.95, -r * 0.68), QPointF(0.0, -r * 0.98))
            outer.closeSubpath()
            _fill(p, outer, "#7d1d42", "#470c22", lw)
            # Creamy pith layer
            _fill(p, _ellipse(0.0, r * 0.12, r * 0.74, r * 0.68), "#fce4cf", None)
            # Lush juicy crimson-coral flesh
            _fill(p, _ellipse(0.0, r * 0.16, r * 0.58, r * 0.52), "#eb465c", "#a31d32", max(0.5, lw * 0.6))
            # Tiny golden fig seeds
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#ffe07d"))
            for sx, sy in ((-0.24, 0.05), (0.24, 0.05), (0.0, 0.30), (-0.18, 0.36), (0.20, 0.34)):
                p.drawEllipse(QPointF(r * sx, r * sy), max(0.45, r * 0.09), max(0.45, r * 0.09))
            # Tiny green stem nub
            p.setPen(_pen("#3a7d2c", max(0.7, lw * 0.8)))
            p.drawLine(QPointF(0.0, -r * 0.95), QPointF(0.0, -r * 1.20))

        elif kind == "orangutan":
            # Peeled yellow banana: creamy fruit rising out of curling golden peel flaps
            # Back peel flap
            flap_back = QtGui.QPainterPath(QPointF(-r * 0.25, r * 0.12))
            flap_back.cubicTo(QPointF(-r * 0.85, -r * 0.15), QPointF(-r * 1.12, r * 0.45), QPointF(-r * 0.88, r * 0.82))
            flap_back.quadTo(QPointF(-r * 0.45, r * 0.58), QPointF(-r * 0.10, r * 0.55))
            flap_back.closeSubpath()
            _fill(p, flap_back, "#f5cc2c", "#8c640b", lw)

            # Creamy peeled inner banana tip
            fruit = QtGui.QPainterPath(QPointF(-r * 0.22, r * 0.40))
            fruit.cubicTo(QPointF(-r * 0.30, -r * 0.35), QPointF(r * 0.05, -r * 0.95), QPointF(r * 0.52, -r * 0.92))
            fruit.cubicTo(QPointF(r * 0.72, -r * 0.62), QPointF(r * 0.48, -r * 0.05), QPointF(r * 0.30, r * 0.40))
            fruit.closeSubpath()
            _fill(p, fruit, "#fff6d1", "#997324", lw)

            # Front peeling golden skin & right curling flap
            peel_base = QtGui.QPainterPath(QPointF(-r * 0.36, r * 0.25))
            peel_base.quadTo(QPointF(0.0, r * 0.38), QPointF(r * 0.38, r * 0.22))
            peel_base.cubicTo(QPointF(r * 0.95, r * 0.15), QPointF(r * 1.12, r * 0.68), QPointF(r * 0.84, r * 0.92))
            peel_base.quadTo(QPointF(r * 0.38, r * 0.62), QPointF(r * 0.10, r * 0.95))
            peel_base.lineTo(QPointF(-r * 0.22, r * 0.95))
            peel_base.closeSubpath()
            _fill(p, peel_base, "#ffd633", "#8c640b", lw)

        else:
            # Sun Bear: dripping golden honeycomb wedge!
            wedge = _poly(
                (-r * 0.92, r * 0.52),
                (r * 0.92, r * 0.52),
                (r * 0.68, -r * 0.65),
                (-r * 0.58, -r * 0.72),
            )
            _fill(p, wedge, "#f7c22e", "#875309", lw)
            # Honeycomb hexagon texture inside wedge
            p.save()
            p.setClipPath(wedge, Qt.IntersectClip)
            hr = r * 0.34
            p.setPen(_pen("#b8750c", max(0.55, lw * 0.65)))
            for hx_c, hy_c, col_h in (
                (-hr * 1.1, -hr * 0.4, "#ffe066"),
                (hr * 0.5, -hr * 0.4, "#f0b01a"),
                (-hr * 0.3, hr * 0.9, "#f5be27"),
                (hr * 1.3, hr * 0.9, "#e6a010"),
            ):
                pts = tuple(
                    (hx_c + hr * math.cos(math.pi / 3.0 * k), hy_c + hr * math.sin(math.pi / 3.0 * k))
                    for k in range(6)
                )
                p.setBrush(QtGui.QColor(col_h))
                p.drawPath(_poly(*pts))
            p.restore()
            # Re-stroke clean wedge border
            p.setBrush(Qt.NoBrush)
            p.setPen(_pen("#875309", lw))
            p.drawPath(wedge)

            # Glossy dripping golden honey glaze & hanging droplets along top/bottom!
            glaze = QtGui.QPainterPath(QPointF(-r * 0.56, -r * 0.68))
            glaze.lineTo(QPointF(r * 0.66, -r * 0.62))
            glaze.cubicTo(QPointF(r * 0.76, -r * 0.15), QPointF(r * 0.44, -r * 0.15), QPointF(r * 0.36, -r * 0.42))
            glaze.cubicTo(QPointF(r * 0.24, r * 0.18), QPointF(-r * 0.08, r * 0.18), QPointF(-r * 0.14, -r * 0.38))
            glaze.cubicTo(QPointF(-r * 0.32, -r * 0.22), QPointF(-r * 0.64, -r * 0.35), QPointF(-r * 0.56, -r * 0.68))
            glaze.closeSubpath()
            _fill(p, glaze, "#ffdf5c", "#9c620a", max(0.5, lw * 0.65))
            # Hanging honey droplet below wedge
            drop = QtGui.QPainterPath(QPointF(r * 0.22, r * 0.50))
            drop.cubicTo(QPointF(r * 0.42, r * 0.85), QPointF(r * 0.35, r * 1.06), QPointF(r * 0.22, r * 1.06))
            drop.cubicTo(QPointF(r * 0.09, r * 1.06), QPointF(r * 0.02, r * 0.85), QPointF(r * 0.22, r * 0.50))
            drop.closeSubpath()
            _fill(p, drop, "#ffd644", "#9c620a", max(0.5, lw * 0.65))

        # Animated munch crumbs when being eaten (bite > 0.05)
        if b > 0.05:
            crumb_col = {
                "hornbill": "#f06074",
                "orangutan": "#fff2b3",
                "sun_bear": "#ffd247",
            }.get(kind, "#f2c46d")
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(crumb_col))
            for k in range(3):
                phase = (b * 4.5 + k * 0.33) % 1.0
                cx_c = (k - 1) * size * 0.28 + math.sin(phase * math.pi * 2.0) * 1.2
                cy_c = -size * (0.25 + 0.55 * phase)
                cr = max(0.8, size * 0.09 * (1.0 - 0.5 * phase))
                p.drawEllipse(QPointF(cx_c, cy_c), cr, cr)
    finally:
        p.restore()
