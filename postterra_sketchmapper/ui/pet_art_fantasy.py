"""Fantasy & Tech Mascots pet art pack: Baby Dragon, Survey Drone, and Slime.

Drawn with QPainter in pet_art's 32 x 24 unit box, standing/hovering on its bottom
edge (y = 24.0) and facing right (+x), in the app's flat-outline style readable on
both Light (dark=False) and Dark (dark=True) themes."""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QPointF, Qt

UNIT_W, UNIT_H = 32.0, 24.0
LINE_W = 0.78

PACK_KINDS: list[tuple[str, str]] = [
    ("baby_dragon", "Baby Dragon"),
    ("drone", "Survey Drone"),
    ("slime", "Slime"),
]

PACK_RUN_SPEED: dict[str, float] = {
    "baby_dragon": 58.0,
    "drone": 64.0,
    "slime": 50.0,
}

# ---------------------------------------------------------------------------------------------- palettes
DRAGON = {
    "body": "#2eb886",
    "body_hi": "#5de0ae",
    "body_shade": "#1d8f68",
    "belly": "#f9e6a2",
    "belly_rib": "#d2a447",
    "horn": "#f6c644",
    "horn_shade": "#c88d19",
    "wing": "#4fd6a5",
    "wing_mem": "#f6cf65",
    "cheek": "#ff968a",
    "ink": "#122920",
    "line": "#124030",
    "line_dark": "#8ed9bc",
    "mouth": "#b94a48",
    "mouth_fill": "#f28482",
}

DRONE = {
    "shell": "#f2f7fa",
    "shell_hi": "#ffffff",
    "shell_shade": "#cfdce6",
    "teal": "#1ea8a8",
    "teal_hi": "#5ce3de",
    "teal_shade": "#127578",
    "visor": "#151f2e",
    "visor_glint": "#364b68",
    "cyan": "#3ef2ff",
    "cyan_core": "#e0feff",
    "cyan_dim": "#4c7a96",
    "metal": "#3a495c",
    "metal_hi": "#6b7e96",
    "led_on": "#45f29c",
    "led_sleep": "#6ba2c9",
    "line": "#243447",
    "line_dark": "#9db8cf",
}

SLIME = {
    "top": "#9af8ff",
    "mid": "#36ddf0",
    "bot": "#17aec9",
    "inner": "#ccfaff",
    "shine": "#ffffff",
    "cheek": "#ff8eb8",
    "ink": "#0c313d",
    "line": "#0e697d",
    "line_dark": "#a6f6ff",
    "mouth": "#15576b",
    "mouth_fill": "#6beeff",
}


# ---------------------------------------------------------------------------------------------- drawing helpers
def _pen(color: str | QtGui.QColor, width: float = LINE_W) -> QtGui.QPen:
    pen = QtGui.QPen(QtGui.QColor(color) if isinstance(color, str) else color, width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def _alpha(color: str, a: int) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlpha(max(0, min(255, a)))
    return c


def _fill(
    p: QtGui.QPainter,
    path: QtGui.QPainterPath,
    fill: str | QtGui.QColor | QtGui.QBrush | QtGui.QGradient,
    line: str | QtGui.QColor | None,
    width: float = LINE_W,
) -> None:
    if isinstance(fill, QtGui.QGradient):
        p.setBrush(QtGui.QBrush(fill))
    elif isinstance(fill, (QtGui.QBrush, QtGui.QColor)):
        p.setBrush(fill)
    else:
        p.setBrush(QtGui.QColor(fill))
    p.setPen(_pen(line, width) if line is not None else Qt.NoPen)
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


def _stroke(
    p: QtGui.QPainter,
    path: QtGui.QPainterPath,
    color: str,
    width: float,
    line: str | None = None,
    outline_w: float = LINE_W,
) -> None:
    p.setBrush(Qt.NoBrush)
    if line:
        p.setPen(_pen(line, width + 2.0 * outline_w))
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
    closed: bool = False,
    rx: float = 0.92,
    ry: float = 1.04,
) -> None:
    if closed:
        p.setPen(_pen(color, 0.72))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            arc = QtGui.QPainterPath(QPointF(x - 0.95, y))
            arc.quadTo(QPointF(x, y + 0.85), QPointF(x + 0.95, y))
            p.drawPath(arc)
        return
    if blink or happy:
        p.setPen(_pen(color, 0.76))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            if happy and not blink:
                p.drawPolyline([QPointF(x - 0.9, y + 0.45), QPointF(x, y - 0.5), QPointF(x + 0.9, y + 0.45)])
            else:
                p.drawLine(QPointF(x - 0.9, y), QPointF(x + 0.9, y))
        return
    p.setPen(Qt.NoPen)
    for x, y in spots:
        p.setBrush(QtGui.QColor(color))
        p.drawEllipse(QPointF(x, y), rx, ry)
        p.setBrush(QtGui.QColor(255, 255, 255, 235))
        p.drawEllipse(QPointF(x + rx * 0.30, y - ry * 0.32), rx * 0.34, rx * 0.34)
        p.setBrush(QtGui.QColor(255, 255, 255, 165))
        p.drawEllipse(QPointF(x - rx * 0.28, y + ry * 0.32), rx * 0.16, rx * 0.16)


def _sparkle_star(p: QtGui.QPainter, cx: float, cy: float, r: float, color: str, glow: str) -> None:
    if r <= 0.12:
        return
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(glow, 110))
    p.drawEllipse(QPointF(cx, cy), r * 1.25, r * 1.25)
    star = QtGui.QPainterPath()
    for i in range(8):
        rad = r if i % 2 == 0 else r * 0.28
        ang = -math.pi / 2.0 + i * math.pi / 4.0
        pt = QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang))
        if i == 0:
            star.moveTo(pt)
        else:
            star.lineTo(pt)
    star.closeSubpath()
    p.setBrush(QtGui.QColor(color))
    p.drawPath(star)
    p.restore()


# ---------------------------------------------------------------------------------------------- baby_dragon
def _dragon_wing(p: QtGui.QPainter, c: dict[str, str], ox: float, oy: float, flap_deg: float, scale: float = 1.0) -> None:
    """Cute mini bat-like emerald dragon wing with golden scalloped membrane."""
    p.save()
    p.translate(ox, oy)
    p.rotate(flap_deg)
    p.scale(scale, scale)

    wing = QtGui.QPainterPath(QPointF(0.0, 0.0))
    wing.cubicTo(QPointF(-2.2, -3.6), QPointF(-5.4, -4.8), QPointF(-7.4, -2.8))
    wing.quadTo(QPointF(-5.6, -1.6), QPointF(-6.0, 0.2))
    wing.quadTo(QPointF(-4.2, -0.4), QPointF(-3.8, 1.3))
    wing.quadTo(QPointF(-2.0, 0.4), QPointF(-0.4, 1.4))
    wing.closeSubpath()
    _fill(p, wing, c["wing"], c["outline"], 0.68)

    mem = QtGui.QPainterPath(QPointF(-0.9, 0.0))
    mem.cubicTo(QPointF(-2.4, -2.4), QPointF(-4.6, -3.2), QPointF(-6.2, -2.0))
    mem.quadTo(QPointF(-4.8, -1.0), QPointF(-5.0, 0.0))
    mem.quadTo(QPointF(-3.5, -0.3), QPointF(-3.2, 0.8))
    mem.quadTo(QPointF(-1.8, 0.2), QPointF(-0.9, 0.0))
    mem.closeSubpath()
    _fill(p, mem, c["wing_mem"], None)

    # Tiny wing rib
    p.setPen(_pen(c["body_shade"], 0.45))
    p.setBrush(Qt.NoBrush)
    p.drawLine(QPointF(-0.6, -0.1), QPointF(-4.8, -1.7))
    p.restore()


def _dragon_tail(p: QtGui.QPainter, c: dict[str, str], bx: float, by: float, tip_x: float, tip_y: float, ctrl1: QPointF, ctrl2: QPointF, spade_ang: float) -> None:
    """Curved emerald dragon tail ending in a cute golden-trimmed spade tip."""
    tail = QtGui.QPainterPath(QPointF(bx, by))
    tail.cubicTo(ctrl1, ctrl2, QPointF(tip_x, tip_y))
    _stroke(p, tail, c["body"], 2.0, c["outline"], 0.65)

    p.save()
    p.translate(tip_x, tip_y)
    p.rotate(spade_ang)
    spade = _poly((0.5, 0.0), (-0.8, -1.6), (-3.1, 0.0), (-0.8, 1.6))
    _fill(p, spade, c["horn"], c["outline"], 0.62)
    p.restore()


def _dragon_head(
    p: QtGui.QPainter,
    c: dict[str, str],
    hx: float,
    hy: float,
    blink: bool,
    look: float,
    happy: bool,
    closed: bool = False,
) -> None:
    dx = 0.6 * look

    # Back golden horn
    back_horn = QtGui.QPainterPath(QPointF(hx - 0.6, hy - 3.6))
    back_horn.quadTo(QPointF(hx - 1.2, hy - 6.2), QPointF(hx - 2.6, hy - 6.8))
    back_horn.quadTo(QPointF(hx - 2.5, hy - 4.7), QPointF(hx - 2.0, hy - 3.4))
    back_horn.closeSubpath()
    _fill(p, back_horn, c["horn"], c["outline"], 0.62)

    # Front golden horn
    front_horn = QtGui.QPainterPath(QPointF(hx + 1.4, hy - 3.5))
    front_horn.quadTo(QPointF(hx + 0.8, hy - 6.0), QPointF(hx - 0.5, hy - 6.5))
    front_horn.quadTo(QPointF(hx - 0.4, hy - 4.6), QPointF(hx + 0.1, hy - 3.4))
    front_horn.closeSubpath()
    _fill(p, front_horn, c["horn"], c["outline"], 0.62)

    # Cute tiny ear fin behind head
    ear_fin = _poly((hx - 3.8, hy - 1.2), (hx - 6.0, hy - 2.4), (hx - 4.4, hy + 0.5))
    _fill(p, ear_fin, c["wing"], c["outline"], 0.60)

    # Unified head + rounded cute snout silhouette
    head = _ellipse(hx, hy, 4.7, 4.1).united(_ellipse(hx + 3.4, hy + 1.1, 2.7, 2.15))
    _fill(p, head, c["body"], c["outline"], 0.74)

    # Subtle top-head highlight
    _fill(p, _ellipse(hx - 1.0, hy - 2.2, 2.1, 0.9), c["body_hi"], None)

    # Pale cream jaw highlight
    _fill(p, _ellipse(hx + 3.2, hy + 2.35, 2.0, 0.85), c["belly"], None)

    # Rosy cheek
    _fill(p, _ellipse(hx + 1.4, hy + 1.9, 0.95, 0.52), _alpha(c["cheek"], 165 if happy else 110), None)

    # Nostril dot on snout
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(c["ink"]))
    p.drawEllipse(QPointF(hx + 4.9, hy + 0.45), 0.34, 0.28)

    # Eyes
    _eyes(
        p,
        ((hx - 0.7 + dx, hy - 0.35), (hx + 2.3 + dx, hy - 0.35)),
        c["ink"],
        blink,
        happy,
        closed=closed,
        rx=0.88,
        ry=1.0,
    )

    # Smile / happy open grin
    if happy and not closed:
        grin = QtGui.QPainterPath(QPointF(hx + 2.6, hy + 1.75))
        grin.quadTo(QPointF(hx + 4.0, hy + 3.05), QPointF(hx + 5.2, hy + 1.65))
        grin.closeSubpath()
        _fill(p, grin, c["mouth_fill"], c["ink"], 0.44)
    elif not closed:
        p.setPen(_pen(c["ink"], 0.52))
        p.setBrush(Qt.NoBrush)
        smile = QtGui.QPainterPath(QPointF(hx + 2.8, hy + 2.0))
        smile.quadTo(QPointF(hx + 4.0, hy + 2.45), QPointF(hx + 5.0, hy + 1.8))
        p.drawPath(smile)


def _dragon_belly_plates(p: QtGui.QPainter, c: dict[str, str], cx: float, cy: float, rx: float, ry: float, tilt: float = 0.0) -> None:
    p.save()
    p.translate(cx, cy)
    p.rotate(tilt)
    belly = _ellipse(0.0, 0.0, rx, ry)
    _fill(p, belly, c["belly"], None)
    p.setClipPath(belly, Qt.IntersectClip)
    p.setPen(_pen(c["belly_rib"], 0.48))
    p.setBrush(Qt.NoBrush)
    for dy in (-ry * 0.42, 0.0, ry * 0.42):
        arc = QtGui.QPainterPath(QPointF(-rx * 0.9, dy))
        arc.quadTo(QPointF(0.0, dy + 0.45), QPointF(rx * 0.9, dy))
        p.drawPath(arc)
    p.restore()


def _dragon_legs(p: QtGui.QPainter, c: dict[str, str], xs: tuple[float, ...], top: float, phase: float | None, lift: float = 0.0) -> None:
    for k, x in enumerate(xs):
        dx = 0.0 if phase is None else 1.35 * math.sin(phase + (math.pi if k % 2 else 0.0))
        foot_lift = lift + (0.0 if phase is None else max(0.0, -math.cos(phase + (math.pi if k % 2 else 0.0))) * 0.55)
        h = max(2.2, UNIT_H - top - foot_lift)
        leg = _rrect(x + dx, top, 2.35, h, 1.1)
        _fill(p, leg, c["body"], c["outline"], 0.72)


def _baby_dragon(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = dict(DRAGON, outline=DRAGON["line_dark"] if dark else DRAGON["line"])
    sway = math.sin(t * 2.4) * 1.4

    if pose == "sleep":
        breathe = 1.0 + 0.035 * math.sin(t * 1.6)
        # Curled tail wrapping snugly forward with spade tip near front
        tail = QtGui.QPainterPath(QPointF(6.8, 20.6))
        tail.cubicTo(QPointF(3.6, 23.8), QPointF(12.2, 24.0), QPointF(17.8, 22.8))
        _stroke(p, tail, c["body"], 2.0, c["outline"], 0.65)
        p.save()
        p.translate(18.0, 22.8)
        p.rotate(172.0)
        _fill(p, _poly((0.4, 0.0), (-0.7, -1.3), (-2.6, 0.0), (-0.7, 1.3)), c["horn"], c["outline"], 0.56)
        p.restore()

        # Loaf body
        body_y = 24.0 - 4.4 * breathe
        _fill(p, _ellipse(14.0, body_y, 8.6, 4.4 * breathe), c["body"], c["outline"], 0.74)
        _dragon_belly_plates(p, c, 14.8, body_y + 2.2, 5.2, 1.5)
        # Folded mini wing resting gently on back
        _dragon_wing(p, c, 14.5, body_y - 1.2, 15.0 + 2.5 * math.sin(t * 1.6), scale=0.88)
        # Tiny golden back spikes
        for sx in (10.2, 12.6):
            _fill(p, _poly((sx - 0.7, body_y - 3.6), (sx, body_y - 5.1), (sx + 0.8, body_y - 3.7)), c["horn"], c["outline"], 0.50)
        _dragon_head(p, c, 21.4, 17.6, False, 0.0, False, closed=True)
        return

    if pose in ("play", "bow"):
        pat = max(0.0, math.sin(t * 9.0)) * 2.1
        flap = -22.0 + 26.0 * math.sin(t * 13.0)
        _dragon_tail(
            p, c, 7.6, 13.2, 4.4 + 0.9 * sway, 5.2,
            QPointF(4.4, 10.6), QPointF(6.2 + sway, 7.0), 42.0 + 10.0 * math.sin(t * 6.0),
        )
        # Back wing
        _dragon_wing(p, c, 14.2, 12.6, flap - 12.0, scale=0.92)
        _dragon_legs(p, c, (8.2, 10.6), 14.6, None)
        p.save()
        p.translate(14.5, 16.0)
        p.rotate(15.0)
        _fill(p, _ellipse(0.0, 0.0, 7.6, 4.3), c["body"], c["outline"], 0.74)
        _dragon_belly_plates(p, c, 0.6, 2.2, 4.6, 1.6)
        p.restore()
        # Front wing
        _dragon_wing(p, c, 13.4, 13.2, flap, scale=0.98)
        # Front paws, one patting
        for x, lift in ((17.4, 0.0), (19.0, pat)):
            _fill(p, _rrect(x, 21.5 - lift, 7.2, 2.4, 1.15), c["body"], c["outline"], 0.70)
        _dragon_head(p, c, 22.4, 14.4, blink, look, True)
        return

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (16.5 if run else 9.0)
        bob = (0.55 if run else 0.30) * math.sin(phase * 2.0)
        flap = (-18.0 if run else -6.0) + (28.0 if run else 14.0) * math.sin(t * (18.0 if run else 9.0))
        _dragon_tail(
            p, c, 7.8, 15.2 + bob, 3.6 + 0.7 * sway, 10.4 + 0.5 * bob,
            QPointF(4.6, 15.6), QPointF(3.2, 12.6), 25.0 + 8.0 * sway,
        )
        _dragon_wing(p, c, 14.6, 12.6 + bob, flap - 14.0, scale=0.92)
        _dragon_legs(p, c, (8.6, 11.2, 16.6, 19.0), 16.2 + bob * 0.4, phase)
        _fill(p, _ellipse(14.2, 15.4 + bob, 7.8, 4.4), c["body"], c["outline"], 0.74)
        _dragon_belly_plates(p, c, 14.8, 17.8 + bob, 4.8, 1.6)
        for sx in (10.8, 13.2):
            _fill(p, _poly((sx - 0.7, 11.4 + bob), (sx, 9.7 + bob), (sx + 0.8, 11.3 + bob)), c["horn"], c["outline"], 0.50)
        _dragon_wing(p, c, 13.2, 13.2 + bob, flap, scale=1.0)
        _dragon_head(p, c, 22.6, 10.2 + bob, blink, look, happy or run)
        return

    if pose == "hop":
        lift = 1.45
        flap = -34.0 + 22.0 * math.sin(t * 20.0)
        _dragon_tail(
            p, c, 9.8, 19.4 - lift, 4.4 + 0.7 * sway, 15.6 - lift,
            QPointF(5.8, 21.0 - lift), QPointF(4.4, 18.4 - lift), 20.0,
        )
        _dragon_wing(p, c, 15.6, 12.8 - lift, flap - 16.0, scale=0.96)
        trunk = _ellipse(14.4, 16.8 - lift, 6.2, 5.4).united(_ellipse(17.8, 15.0 - lift, 3.8, 5.2))
        _fill(p, trunk, c["body"], c["outline"], 0.74)
        _dragon_belly_plates(p, c, 18.2, 16.2 - lift, 2.3, 3.4, tilt=-8.0)
        _dragon_legs(p, c, (12.2, 16.6, 19.0), 18.0 - lift, None, lift=1.5)
        _dragon_wing(p, c, 13.6, 13.4 - lift, flap, scale=1.06)
        _dragon_head(p, c, 20.2, 9.5 - lift * 0.45, False, look, True)
        return

    if pose == "happy":
        bounce = 0.55 * abs(math.sin(t * 7.5))
        tilt = 4.2 * math.sin(t * 7.5)
        flap = -20.0 + 26.0 * math.sin(t * 16.0)
        p.save()
        p.translate(16.0, 23.6)
        p.rotate(tilt)
        p.translate(-16.0, -23.6)
        _dragon_tail(
            p, c, 9.8, 21.6 - bounce, 4.2 + 1.1 * math.sin(t * 8.0), 13.4 - bounce,
            QPointF(4.6, 22.6 - bounce), QPointF(3.2, 17.6 - bounce), 32.0,
        )
        _dragon_wing(p, c, 15.8, 13.8 - bounce, flap - 12.0, scale=0.94)
        trunk = _ellipse(14.4, 17.8 - bounce, 6.4, 5.8).united(_ellipse(17.8, 15.8 - bounce, 3.9, 5.6))
        _fill(p, trunk, c["body"], c["outline"], 0.74)
        _dragon_belly_plates(p, c, 18.4, 16.8 - bounce, 2.3, 3.5, tilt=-6.0)
        _dragon_legs(p, c, (16.4, 19.2), 17.8 - bounce, None, lift=0.2)
        _dragon_wing(p, c, 13.4, 14.0 - bounce, flap, scale=1.04)
        _dragon_head(p, c, 20.2, 9.6 - bounce, False, look, True)
        p.restore()
        return

    # sit (default upright cute dragon)
    flap = -8.0 + 10.0 * math.sin(t * 3.8)
    _dragon_tail(
        p, c, 9.8, 22.0, 4.2 + 0.8 * sway, 14.2,
        QPointF(4.6, 23.2), QPointF(3.0, 18.4), 28.0 + 6.0 * sway,
    )
    _dragon_wing(p, c, 15.8, 13.8, flap - 12.0, scale=0.90)
    trunk = _ellipse(14.4, 18.0, 6.4, 5.8).united(_ellipse(17.8, 16.0, 3.9, 5.6))
    _fill(p, trunk, c["body"], c["outline"], 0.74)
    _dragon_belly_plates(p, c, 18.4, 17.0, 2.3, 3.6, tilt=-6.0)
    # Two small golden dorsal neck spikes
    _fill(p, _poly((13.4, 12.4), (12.0, 11.4), (13.8, 11.0)), c["horn"], c["outline"], 0.48)
    _dragon_legs(p, c, (16.6, 19.2), 17.8, None)
    _dragon_wing(p, c, 13.4, 14.2, flap, scale=1.0)
    _dragon_head(p, c, 20.2, 9.6, blink, look, happy)


# ---------------------------------------------------------------------------------------------- drone
def _drone_rotor(p: QtGui.QPainter, c: dict[str, str], cx: float, cy: float, spin_phase: float, spinning: bool) -> None:
    """Tiny top rotor assembly with mast, hub, and animated spinning blades."""
    p.setPen(_pen(c["outline"], 0.95))
    p.drawLine(QPointF(cx, cy + 2.1), QPointF(cx, cy))
    if spinning:
        # Translucent spin disc blur
        _fill(p, _ellipse(cx, cy, 4.3, 0.78), _alpha(c["teal_hi"], 105), _alpha(c["cyan"], 165), 0.40)
        blade_w = 1.1 + 3.2 * abs(math.cos(spin_phase))
        p.setPen(_pen(c["metal"], 0.82))
        p.drawLine(QPointF(cx - blade_w, cy), QPointF(cx + blade_w, cy))
    else:
        # Parked flat rotor blades
        p.setPen(_pen(c["metal"], 0.92))
        p.drawLine(QPointF(cx - 3.6, cy + 0.15), QPointF(cx + 3.6, cy + 0.15))
    _fill(p, _ellipse(cx, cy, 0.82, 0.62), c["teal"], c["outline"], 0.52)


def _drone_led_eyes(
    p: QtGui.QPainter,
    c: dict[str, str],
    spots: tuple[tuple[float, float], ...],
    blink: bool,
    happy: bool,
    closed: bool,
) -> None:
    """Expressive glowing cyan LED eyes inside the dark visor screen."""
    if closed:
        p.setPen(_pen(c["cyan_dim"], 0.78))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            p.drawLine(QPointF(x - 0.9, y + 0.1), QPointF(x + 0.9, y + 0.1))
        return
    if blink:
        p.setPen(_pen(c["cyan"], 0.86))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            p.drawLine(QPointF(x - 0.95, y), QPointF(x + 0.95, y))
        return
    if happy:
        for x, y in spots:
            # Outer soft cyan LED bloom
            p.setPen(_pen(_alpha(c["cyan"], 115), 1.65))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline([QPointF(x - 0.95, y + 0.45), QPointF(x, y - 0.60), QPointF(x + 0.95, y + 0.45)])
            # Crisp inner LED chevron
            p.setPen(_pen(c["cyan_core"], 0.72))
            p.drawPolyline([QPointF(x - 0.95, y + 0.45), QPointF(x, y - 0.60), QPointF(x + 0.95, y + 0.45)])
        return
    # Glowing cyan dot eyes `• •`
    p.setPen(Qt.NoPen)
    for x, y in spots:
        p.setBrush(_alpha(c["cyan"], 95))
        p.drawEllipse(QPointF(x, y), 1.45, 1.55)
        p.setBrush(QtGui.QColor(c["cyan"]))
        p.drawEllipse(QPointF(x, y), 0.92, 1.04)
        p.setBrush(QtGui.QColor(c["cyan_core"]))
        p.drawEllipse(QPointF(x + 0.18, y - 0.22), 0.36, 0.40)


def _drone_state(pose: str, t: float) -> tuple[float, float, float]:
    """Return (cx, cy, tilt_deg) of the drone's chassis center for the given pose & time."""
    if pose == "sleep":
        return (16.0, 17.6 + 0.12 * math.sin(t * 1.4), 0.0)
    if pose == "walk":
        return (16.0, 14.0 + 0.55 * math.sin(t * 5.0), 10.0)
    if pose == "run":
        return (16.2, 13.6 + 0.45 * math.sin(t * 9.0), 18.0)
    if pose in ("play", "bow"):
        return (16.4, 14.8 + 0.75 * math.sin(t * 8.5), 15.0 + 3.0 * math.sin(t * 8.5))
    if pose == "hop":
        return (16.0, 12.2, -4.0)
    if pose == "happy":
        return (16.0, 13.4 - 0.55 * abs(math.sin(t * 7.5)), 7.5 * math.sin(t * 7.5))
    # sit
    return (16.0, 14.2 + 0.70 * math.sin(t * 2.8), 2.0 * math.sin(t * 1.6))


def _drone(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = dict(DRONE, outline=DRONE["line_dark"] if dark else DRONE["line"])
    cx, cy, tilt = _drone_state(pose, t)
    sleeping = pose == "sleep"
    spinning = not sleeping
    spin_speed = 34.0 if pose == "run" else (24.0 if pose in ("walk", "play", "bow", "hop", "happy") else 18.0)

    # Subtle ground hover shadow when airborne
    if not sleeping:
        alt = max(0.0, 17.6 - cy)
        sh_rx = max(4.2, 7.0 - alt * 0.35)
        sh_col = _alpha("#99c7d4" if dark else "#1b2c3b", 65 if dark else 52)
        _fill(p, _ellipse(16.0, 23.3, sh_rx, 0.72), sh_col, None)

    p.save()
    p.translate(cx, cy)
    p.rotate(tilt)

    # Speed streaks behind drone when running
    if pose == "run":
        p.setPen(_pen(_alpha(c["cyan"], 190), 0.72))
        p.drawLine(QPointF(-10.8, -1.6), QPointF(-13.8, -1.6))
        p.drawLine(QPointF(-10.0, 0.6), QPointF(-12.6, 0.6))
        p.drawLine(QPointF(-10.4, 2.6), QPointF(-13.0, 2.6))

    # Boost glow puffs under skids on hop
    if pose == "hop":
        for bx in (-3.6, 3.6):
            _fill(p, _ellipse(bx, 6.2, 1.35, 0.9), _alpha(c["cyan"], 135), None)
            _fill(p, _ellipse(bx, 6.0, 0.72, 0.48), c["cyan_core"], None)

    # Small playful under-belly scan glint in play/bow pose
    if pose in ("play", "bow"):
        cone = _poly((1.0, 4.6), (6.5, 8.6), (2.4, 9.2))
        _fill(p, cone, _alpha(c["cyan"], 78), None)

    # Twin angled rotor arms (behind chassis)
    p.setPen(_pen(c["outline"], 1.75))
    p.drawLine(QPointF(-4.2, -3.2), QPointF(-7.2, -5.2))
    p.drawLine(QPointF(4.2, -3.2), QPointF(7.2, -5.2))
    p.setPen(_pen(c["metal_hi"], 0.92))
    p.drawLine(QPointF(-4.2, -3.2), QPointF(-7.2, -5.2))
    p.drawLine(QPointF(4.2, -3.2), QPointF(7.2, -5.2))

    # Rotors
    _drone_rotor(p, c, -7.2, -7.1, t * spin_speed, spinning)
    _drone_rotor(p, c, 7.2, -7.1, t * spin_speed + 1.1, spinning)

    # Cute rear telemetry antenna with blinking status LED
    p.setPen(_pen(c["outline"], 0.75))
    p.drawLine(QPointF(-6.0, -1.0), QPointF(-8.2, -2.6))
    led_pulse = 0.55 + 0.45 * math.sin(t * (2.0 if sleeping else 6.0))
    led_col = _alpha(c["led_sleep"] if sleeping else c["led_on"], int(140 + 115 * led_pulse))
    _fill(p, _ellipse(-8.4, -2.8, 0.85, 0.85), led_col, c["outline"], 0.45)

    # Landing skids (touch y=24.0 when sleeping -> local y = 24.0 - 17.6 = 6.4)
    skid_y = 5.95
    p.setPen(_pen(c["outline"], 0.95))
    p.setBrush(Qt.NoBrush)
    for sx in (-3.6, 3.6):
        p.drawLine(QPointF(sx, 3.8), QPointF(sx * 1.15, skid_y))
    p.setPen(_pen(c["metal"], 1.15))
    p.drawLine(QPointF(-5.4, skid_y), QPointF(-2.6, skid_y))
    p.drawLine(QPointF(2.6, skid_y), QPointF(5.4, skid_y))

    # Under-belly LiDAR sensor pod
    _fill(p, _ellipse(0.8, 4.5, 1.55, 0.95), c["metal"], c["outline"], 0.56)
    _fill(p, _ellipse(1.1, 4.7, 0.65, 0.45), c["cyan_dim"] if sleeping else c["cyan"], None)

    # Main rounded white-teal chassis shell
    shell = _rrect(-7.4, -4.8, 14.8, 9.2, 4.4)
    grad = QtGui.QLinearGradient(QPointF(0.0, -4.8), QPointF(0.0, 4.4))
    grad.setColorAt(0.0, QtGui.QColor(c["shell_hi"]))
    grad.setColorAt(0.55, QtGui.QColor(c["shell"]))
    grad.setColorAt(1.0, QtGui.QColor(c["shell_shade"]))
    _fill(p, shell, grad, c["outline"], 0.78)

    # Teal PostTerra tech band & top dome accent clipped inside shell
    p.save()
    p.setClipPath(shell, Qt.IntersectClip)
    _fill(p, _rrect(-8.0, -5.0, 16.0, 2.5, 0.6), c["teal"], None)
    _fill(p, _rrect(-8.0, 2.6, 16.0, 2.2, 0.6), c["teal_shade"], None)
    # Specular highlight bar on upper teal trim
    p.setPen(_pen(c["teal_hi"], 0.55))
    p.drawLine(QPointF(-4.2, -3.8), QPointF(2.8, -3.8))
    p.restore()
    # Re-stroke clean outer shell outline
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["outline"], 0.78))
    p.drawPath(shell)

    # Side teal tech thruster/ear pod on the left
    _fill(p, _rrect(-8.2, -1.4, 2.0, 3.0, 0.8), c["teal"], c["outline"], 0.56)

    # Dark rounded visor screen shifted slightly right (+x facing)
    visor = _rrect(-2.0, -2.6, 8.6, 5.2, 2.1)
    _fill(p, visor, c["visor"], c["outline"], 0.62)

    # Subtle glass glint on upper visor
    p.setPen(_pen(_alpha(c["visor_glint"], 175), 0.52))
    p.drawLine(QPointF(-0.6, -1.75), QPointF(2.4, -1.75))

    # Expressive glowing cyan LED eyes
    dx = 0.65 * look
    is_happy = happy or pose in ("play", "bow", "hop", "happy")
    _drone_led_eyes(
        p,
        c,
        ((0.45 + dx, 0.0), (4.15 + dx, 0.0)),
        blink=blink,
        happy=is_happy,
        closed=sleeping,
    )

    # Tiny cute glowing LED smile pixel when happy
    if is_happy and not sleeping:
        p.setPen(_pen(c["cyan"], 0.50))
        p.setBrush(Qt.NoBrush)
        sm = QtGui.QPainterPath(QPointF(1.6 + dx * 0.5, 1.25))
        sm.quadTo(QPointF(2.3 + dx * 0.5, 1.85), QPointF(3.0 + dx * 0.5, 1.25))
        p.drawPath(sm)

    p.restore()


# ---------------------------------------------------------------------------------------------- slime
def _slime_params(pose: str, t: float) -> tuple[float, float, float, float, float]:
    """Return (cx, bottom_y, sx, sy, lean_deg) for the bouncy translucent slime blob."""
    if pose == "sleep":
        breathe = 0.04 * math.sin(t * 1.5)
        return (16.0, 23.9, 1.26 + breathe, 0.62 - breathe * 0.5, 0.0)
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (14.0 if run else 7.5)
        s = abs(math.sin(phase))
        lift = (3.4 if run else 2.2) * (s ** 1.15)
        # Squash near ground, stretch vertically in mid-air
        sq = (1.0 - s) * (0.20 if run else 0.14)
        st = s * (0.22 if run else 0.15)
        sx = 1.0 + sq - st * 0.62
        sy = 1.0 - sq * 0.72 + st
        lean = (8.0 if run else 4.5) * s
        return (16.0, 23.9 - lift, sx, sy, lean)
    if pose in ("play", "bow"):
        jiggle = 0.08 * math.sin(t * 10.0)
        return (16.8, 23.9, 1.18 + jiggle, 0.80 - jiggle * 0.8, 7.0)
    if pose == "hop":
        return (16.0, 21.8, 0.86, 1.18, 2.0)
    if pose == "happy":
        w = math.sin(t * 8.5)
        lift = max(0.0, w) * 1.4
        sx = 1.0 - 0.12 * w
        sy = 1.0 + 0.14 * w
        return (16.0, 23.9 - lift, sx, sy, 4.5 * math.sin(t * 4.25))
    # sit
    breathe = 0.045 * math.sin(t * 2.6)
    return (16.0, 23.9, 1.0 + breathe, 1.0 - breathe, 0.0)


def _slime_blob_path(rx: float, ry: float) -> QtGui.QPainterPath:
    """Cute plump dome-blob resting flat on local y = 0, top crest at local y = -2*ry."""
    h = 2.0 * ry
    path = QtGui.QPainterPath(QPointF(-rx * 0.92, 0.0))
    path.cubicTo(QPointF(-rx * 1.10, -h * 0.34), QPointF(-rx * 0.88, -h * 0.98), QPointF(0.0, -h))
    path.cubicTo(QPointF(rx * 0.88, -h * 0.98), QPointF(rx * 1.10, -h * 0.34), QPointF(rx * 0.92, 0.0))
    path.quadTo(QPointF(0.0, 0.25), QPointF(-rx * 0.92, 0.0))
    path.closeSubpath()
    return path


def _slime(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = dict(SLIME, outline=SLIME["line_dark"] if dark else SLIME["line"])
    cx, bottom_y, sx, sy, lean = _slime_params(pose, t)
    base_rx, base_ry = 8.4, 6.2
    rx = base_rx * sx
    ry = base_ry * sy
    h = 2.0 * ry

    # Soft ground shadow when airborne
    if bottom_y < 23.6:
        alt = 23.9 - bottom_y
        sh_rx = max(4.0, rx * (1.0 - alt * 0.06))
        sh_col = _alpha("#8ae8f2" if dark else "#125c6e", 68 if dark else 54)
        _fill(p, _ellipse(cx, 23.5, sh_rx, 0.72), sh_col, None)

    # Trailing jelly droplet when running
    if pose == "run":
        drop_y = 21.5 + 0.8 * math.sin(t * 14.0)
        _fill(p, _ellipse(cx - rx - 2.2, drop_y, 1.35, 1.05), _alpha(c["mid"], 215), c["outline"], 0.56)
        _fill(p, _ellipse(cx - rx - 2.5, drop_y - 0.3, 0.42, 0.32), c["shine"], None)

    p.save()
    p.translate(cx, bottom_y)
    p.rotate(lean)

    blob = _slime_blob_path(rx, ry)

    # Translucent glossy aqua/cyan jelly gradient
    grad = QtGui.QRadialGradient(QPointF(-rx * 0.22, -h * 0.65), max(rx, h) * 1.15)
    grad.setColorAt(0.0, _alpha(c["top"], 235))
    grad.setColorAt(0.52, _alpha(c["mid"], 222))
    grad.setColorAt(1.0, _alpha(c["bot"], 236))
    _fill(p, blob, grad, c["outline"], 0.80)

    # Translucent internal jelly depth + floating air bubbles + specular shine
    p.save()
    p.setClipPath(blob, Qt.IntersectClip)

    # Soft inner lower-core glow
    _fill(p, _ellipse(0.4, -h * 0.28, rx * 0.68, h * 0.26), _alpha(c["inner"], 95), None)

    # Floating internal micro-bubbles
    b1_y = -h * (0.28 + 0.05 * math.sin(t * 2.2))
    b2_y = -h * (0.48 + 0.05 * math.cos(t * 2.6))
    _fill(p, _ellipse(-rx * 0.46, b1_y, 1.15, 1.05), _alpha(c["shine"], 115), None)
    _fill(p, _ellipse(rx * 0.52, b2_y, 0.72, 0.68), _alpha(c["shine"], 105), None)

    # Glossy crescent specular highlight on upper-left dome
    shine = QtGui.QPainterPath(QPointF(-rx * 0.58, -h * 0.64))
    shine.quadTo(QPointF(-rx * 0.42, -h * 0.88), QPointF(-rx * 0.12, -h * 0.86))
    shine.quadTo(QPointF(-rx * 0.32, -h * 0.78), QPointF(-rx * 0.44, -h * 0.58))
    shine.closeSubpath()
    _fill(p, shine, _alpha(c["shine"], 225), None)
    _fill(p, _ellipse(-rx * 0.02, -h * 0.84, 0.72, 0.42), _alpha(c["shine"], 200), None)
    p.restore()

    # Re-stroke crisp outer outline over highlights
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["outline"], 0.80))
    p.drawPath(blob)

    # Wide expressive eyes & cute mouth (shifted slightly right to face +x)
    sleeping = pose == "sleep"
    is_happy = happy or pose in ("play", "bow", "hop", "happy")
    dx = 0.65 * look
    face_x = 1.55
    eye_y = -h * 0.44
    eye_sep = min(2.35, rx * 0.28)

    # Rosy cheeks
    cheek_a = 165 if is_happy else 105
    _fill(p, _ellipse(face_x - eye_sep - 0.85, eye_y + 1.35, 0.95, 0.50), _alpha(c["cheek"], cheek_a), None)
    _fill(p, _ellipse(face_x + eye_sep + 0.85, eye_y + 1.35, 0.95, 0.50), _alpha(c["cheek"], cheek_a), None)

    _eyes(
        p,
        ((face_x - eye_sep + dx, eye_y), (face_x + eye_sep + dx, eye_y)),
        c["ink"],
        blink=blink,
        happy=is_happy,
        closed=sleeping,
        rx=1.08,
        ry=1.20,
    )

    # Cute mouth
    mx = face_x + dx * 0.4
    my = eye_y + 1.45
    if sleeping:
        # Tiny peaceful o-mouth + sleep bubble
        _fill(p, _ellipse(mx, my + 0.1, 0.48, 0.36), c["mouth"], None)
        br = 1.05 + 0.28 * math.sin(t * 1.5)
        _fill(p, _ellipse(mx + 2.6, my - 1.2, br, br * 0.92), _alpha(c["top"], 160), c["outline"], 0.45)
        _fill(p, _ellipse(mx + 2.2, my - 1.5, br * 0.3, br * 0.25), c["shine"], None)
    elif is_happy:
        grin = QtGui.QPainterPath(QPointF(mx - 1.1, my - 0.15))
        grin.quadTo(QPointF(mx, my + 1.35), QPointF(mx + 1.1, my - 0.15))
        grin.closeSubpath()
        _fill(p, grin, c["mouth_fill"], c["ink"], 0.46)
    else:
        p.setPen(_pen(c["ink"], 0.56))
        p.setBrush(Qt.NoBrush)
        w = QtGui.QPainterPath(QPointF(mx - 1.0, my))
        w.quadTo(QPointF(mx - 0.5, my + 0.65), QPointF(mx, my + 0.1))
        w.quadTo(QPointF(mx + 0.5, my + 0.65), QPointF(mx + 1.0, my))
        p.drawPath(w)

    # Extra little floating joy droplets in happy pose
    if pose == "happy":
        for ox, oy, r in ((-rx - 1.4, -h * 0.78, 0.85), (rx + 1.5, -h * 0.85, 0.75)):
            _fill(p, _ellipse(ox, oy + 0.5 * math.sin(t * 9.0), r, r * 0.9), _alpha(c["top"], 210), c["outline"], 0.45)

    p.restore()


# ---------------------------------------------------------------------------------------------- public contract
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
    """Draw the fantasy/tech pet body in pet_art's 32 x 24 unit space."""
    if kind == "drone":
        _drone(p, pose, t, blink, look, happy, dark)
    elif kind == "slime":
        _slime(p, pose, t, blink, look, happy, dark)
    else:
        _baby_dragon(p, pose, t, blink, look, happy, dark)


def head_anchor(
    kind: str,
    pose: str,
    t: float,
) -> tuple[float, float, float, float, tuple[float, float], tuple[float, float] | None]:
    """Return (cx, cy, tilt_deg, scale, eye_l, eye_r) in 32 x 24 units for accurate hat placement."""
    if kind == "drone":
        cx, cy, tilt = _drone_state(pose, t)
        crown_x, crown_y = _rot_pt(cx, cy - 4.7, cx, cy, tilt)
        e1 = _rot_pt(cx + 0.45, cy, cx, cy, tilt)
        e2 = _rot_pt(cx + 4.15, cy, cx, cy, tilt)
        return (crown_x, crown_y, tilt, 0.92, e1, e2)

    if kind == "slime":
        cx, bottom_y, sx, sy, lean = _slime_params(pose, t)
        rx = 8.4 * sx
        h = 2.0 * 6.2 * sy
        crown_x, crown_y = _rot_pt(cx, bottom_y - h, cx, bottom_y, lean)
        face_x = 1.55
        eye_y = -h * 0.44
        eye_sep = min(2.35, rx * 0.28)
        e1 = _rot_pt(cx + face_x - eye_sep, bottom_y + eye_y, cx, bottom_y, lean)
        e2 = _rot_pt(cx + face_x + eye_sep, bottom_y + eye_y, cx, bottom_y, lean)
        return (crown_x, crown_y, lean, 0.96, e1, e2)

    # baby_dragon
    if pose == "sleep":
        hx, hy = 21.4, 17.6
        return (hx, hy - 4.0, 4.0, 0.86, (hx - 0.7, hy - 0.35), (hx + 2.3, hy - 0.35))
    if pose in ("play", "bow"):
        hx, hy = 22.4, 14.4
        return (hx, hy - 4.0, 8.0, 0.90, (hx - 0.7, hy - 0.35), (hx + 2.3, hy - 0.35))
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (16.5 if run else 9.0)
        bob = (0.55 if run else 0.30) * math.sin(phase * 2.0)
        hx, hy = 22.6, 10.2 + bob
        return (hx, hy - 4.0, 3.0 if run else 1.5, 0.92, (hx - 0.7, hy - 0.35), (hx + 2.3, hy - 0.35))
    if pose == "hop":
        hx, hy = 20.2, 9.5 - 1.45 * 0.45
        return (hx, hy - 4.0, -3.0, 0.92, (hx - 0.7, hy - 0.35), (hx + 2.3, hy - 0.35))
    if pose == "happy":
        bounce = 0.55 * abs(math.sin(t * 7.5))
        tilt = 4.2 * math.sin(t * 7.5)
        hx, hy = 20.2, 9.6 - bounce
        cx_t, cy_t = _rot_pt(hx, hy - 4.0, 16.0, 23.6, tilt)
        e1 = _rot_pt(hx - 0.7, hy - 0.35, 16.0, 23.6, tilt)
        e2 = _rot_pt(hx + 2.3, hy - 0.35, 16.0, 23.6, tilt)
        return (cx_t, cy_t, tilt, 0.92, e1, e2)
    hx, hy = 20.2, 9.6
    return (hx, hy - 4.0, 0.0, 0.92, (hx - 0.7, hy - 0.35), (hx + 2.3, hy - 0.35))


def trick_transform(
    p: QtGui.QPainter,
    kind: str,
    u: float,
) -> tuple[str, list[tuple[float, float, float, str]]]:
    """Apply painter transform for each mascot's signature trick and return (draw_pose, extra_sparkles)."""
    u = max(0.0, min(1.0, float(u)))

    if kind == "drone":
        # 360-degree scan spin at elevated hover altitude
        lift = 2.6 * math.sin(math.pi * u)
        sx = math.cos(2.0 * math.pi * u)
        if abs(sx) < 0.18:
            sx = math.copysign(0.18, sx if sx != 0.0 else 1.0)
        p.translate(16.0, 14.5 - lift)
        p.scale(sx, 1.0)
        p.translate(-16.0, -14.5)
        sparkles = [
            (7.0, 4.8, 1.25, "#3ef2ff"),
            (25.2, 5.4, 1.15, "#5ce3de"),
        ]
        return ("play", sparkles)

    if kind == "slime":
        # Giant jelly squish-and-bounce pop!
        if u < 0.32:
            # Deep elastic charge-squish
            f = math.sin(math.pi * 0.5 * (u / 0.32))
            sx = 1.0 + 0.38 * f
            sy = 1.0 - 0.38 * f
            p.translate(16.0, 23.9)
            p.scale(sx, sy)
            p.translate(-16.0, -23.9)
            return ("bow", [(25.5, 11.0, 1.05, "#7ceeff")])
        if u < 0.78:
            # Explosive high bouncy pop
            f = (u - 0.32) / 0.46
            arc = math.sin(math.pi * f)
            lift = 4.0 * arc
            stretch = math.cos(math.pi * f)
            sx = 1.0 - 0.16 * abs(stretch) + 0.08 * arc
            sy = 1.0 + 0.18 * abs(stretch) - 0.06 * arc
            p.translate(16.0, 23.9 - lift)
            p.scale(sx, sy)
            p.translate(-16.0, -23.9)
            return (
                "hop",
                [
                    (6.8, 6.4, 1.30, "#7ceeff"),
                    (25.6, 5.6, 1.35, "#9af8ff"),
                ],
            )
        # Elastic landing jiggle
        f = (u - 0.78) / 0.22
        wobble = math.sin(f * math.pi * 2.0) * (1.0 - f) * 0.16
        p.translate(16.0, 23.9)
        p.scale(1.0 + wobble, 1.0 - wobble)
        p.translate(-16.0, -23.9)
        return ("happy", [(25.0, 8.2, 1.15, "#7ceeff")])

    # baby_dragon: mini wing-hover + cute tiny fire puff!
    if u < 0.26:
        f = math.sin(math.pi * 0.5 * (u / 0.26))
        p.translate(16.0, 23.8)
        p.rotate(-6.0 * f)
        p.scale(1.0 + 0.06 * f, 1.0 - 0.07 * f)
        p.translate(-16.0, -23.8)
        return ("bow", [(25.4, 7.6, 1.10, "#ffba42")])
    if u < 0.82:
        f = (u - 0.26) / 0.56
        env = math.sin(math.pi * f)
        lift = 2.4 * env + 0.35 * math.sin(f * math.pi * 6.0) * env
        p.translate(16.0, 15.0 - lift)
        p.rotate(4.0 * env)
        p.translate(-16.0, -15.0)
        return (
            "hop",
            [
                (8.0, 5.4, 1.20, "#ffd95e"),
                (26.8, 4.8, 1.35, "#ff9138"),
            ],
        )
    f = (u - 0.82) / 0.18
    sq = 1.0 - 0.08 * math.sin(math.pi * f)
    p.translate(16.0, 23.8)
    p.scale(1.0 / sq, sq)
    p.translate(-16.0, -23.8)
    return ("sit", [(25.8, 6.8, 1.15, "#ffd95e")])


def paint_trick_overlay(p: QtGui.QPainter, kind: str, u: float, dark: bool) -> None:
    """Foreground trick FX drawn in 32 x 24 pet units after the pet body & hat."""
    u = max(0.0, min(1.0, float(u)))
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)

        if kind == "drone":
            # Translucent cyan LiDAR scan fan projecting downward from sensor pod
            if u < 0.08 or u > 0.94:
                return
            env = math.sin(math.pi * (u - 0.08) / 0.86)
            lift = 2.6 * math.sin(math.pi * u)
            ox, oy = 16.0, 16.4 - lift
            sweep = 4.6 * math.sin(u * math.pi * 4.0)
            left_x = max(2.5, 9.5 + sweep * 0.75)
            right_x = min(29.8, 23.0 + sweep * 0.75)
            ground_y = 23.6

            cone = _poly((ox, oy), (left_x, ground_y), (right_x, ground_y))
            grad = QtGui.QLinearGradient(QPointF(ox, oy), QPointF((left_x + right_x) * 0.5, ground_y))
            grad.setColorAt(0.0, _alpha("#3ef2ff", int(165 * env)))
            grad.setColorAt(0.6, _alpha("#22d8f0", int(88 * env)))
            grad.setColorAt(1.0, _alpha("#3ef2ff", int(28 * env)))
            _fill(p, cone, grad, None)

            # Crisp outer laser edges
            edge_col = _alpha("#7cf8ff" if dark else "#16b8d4", int(205 * env))
            p.setPen(_pen(edge_col, 0.55))
            p.drawLine(QPointF(ox, oy), QPointF(left_x, ground_y))
            p.drawLine(QPointF(ox, oy), QPointF(right_x, ground_y))

            # Animated horizontal LiDAR scan rings
            for k in range(3):
                frac = ((u * 2.4 + k * 0.33) % 1.0)
                sy = oy + (ground_y - oy) * frac
                lx = ox + (left_x - ox) * frac
                rx = ox + (right_x - ox) * frac
                p.setPen(_pen(_alpha("#b6fdff", int(185 * env * (1.0 - 0.35 * frac))), 0.48))
                p.drawLine(QPointF(lx, sy), QPointF(rx, sy))

            # Glowing survey ground points
            p.setPen(Qt.NoPen)
            p.setBrush(_alpha("#9efcff", int(225 * env)))
            for k in range(5):
                px = left_x + (right_x - left_x) * (k / 4.0)
                p.drawEllipse(QPointF(px, ground_y - 0.2), 0.55, 0.36)
            return

        if kind == "slime":
            # Sparkling jelly droplets bursting outward from the giant squish-bounce pop
            if u < 0.26 or u > 0.96:
                return
            f = (u - 0.26) / 0.70
            env = math.sin(math.pi * f)
            outline = SLIME["line_dark"] if dark else SLIME["line"]
            drops = (
                (-1.0, -1.05, 1.35),
                (-0.65, -1.45, 1.05),
                (0.75, -1.40, 1.15),
                (1.12, -0.95, 1.30),
                (0.08, -1.60, 0.95),
            )
            for idx, (vx, vy, r0) in enumerate(drops):
                dx = vx * (4.2 + 7.2 * f)
                dy = vy * (3.6 + 6.5 * f) + 4.8 * (f ** 2)
                px = 16.0 + dx
                py = 14.5 + dy
                if 0.6 <= px <= 31.4 and 0.6 <= py <= 23.4:
                    r = r0 * (0.55 + 0.55 * env)
                    _fill(p, _ellipse(px, py, r, r * 0.88), _alpha("#5eeeff", int(220 * env)), _alpha(outline, int(200 * env)), 0.42)
                    _fill(p, _ellipse(px - r * 0.25, py - r * 0.25, r * 0.32, r * 0.26), _alpha("#ffffff", int(225 * env)), None)
                if idx in (1, 3):
                    _sparkle_star(p, 16.0 + vx * (6.2 + 4.5 * f), 11.0 + vy * (2.6 + 2.8 * f), 1.15 * env, "#ffffff", "#5eeeff")
            return

        # baby_dragon: cute orange-yellow fire puff billowing from snout!
        if u < 0.28 or u > 0.88:
            return
        f = (u - 0.28) / 0.60
        env = math.sin(math.pi * f)
        hover_f = max(0.0, min(1.0, (u - 0.26) / 0.56))
        lift = 2.4 * math.sin(math.pi * hover_f)
        sx, sy = 25.0, 10.6 - lift * 0.78
        reach = 2.4 + 4.2 * env
        w = 1.15 + 1.55 * env

        # Outer warm orange flame puff
        outer = QtGui.QPainterPath(QPointF(sx, sy))
        outer.cubicTo(QPointF(sx + reach * 0.45, sy - w * 1.15), QPointF(sx + reach * 0.95, sy - w * 0.9), QPointF(sx + reach, sy - 0.15))
        outer.cubicTo(QPointF(sx + reach * 0.95, sy + w * 0.95), QPointF(sx + reach * 0.45, sy + w * 1.15), QPointF(sx, sy))
        outer.closeSubpath()
        _fill(p, outer, _alpha("#ff6b24", int(235 * env)), _alpha("#c43b0e" if not dark else "#ffbd6b", int(205 * env)), 0.46)

        # Mid golden-amber flame core
        mid = QtGui.QPainterPath(QPointF(sx + 0.3, sy))
        mid.cubicTo(QPointF(sx + reach * 0.4, sy - w * 0.72), QPointF(sx + reach * 0.75, sy - w * 0.52), QPointF(sx + reach * 0.78, sy))
        mid.cubicTo(QPointF(sx + reach * 0.75, sy + w * 0.52), QPointF(sx + reach * 0.4, sy + w * 0.72), QPointF(sx + 0.3, sy))
        mid.closeSubpath()
        _fill(p, mid, _alpha("#ffb92e", int(240 * env)), None)

        # Bright lemon-yellow inner tongue
        inner = _ellipse(sx + reach * 0.30, sy, reach * 0.24, w * 0.32)
        _fill(p, inner, _alpha("#fff6a1", int(245 * env)), None)

        # Tiny floating ember sparks
        p.setPen(Qt.NoPen)
        for k, (ex, ey, er) in enumerate(((0.95, -1.35, 0.52), (1.15, 0.95, 0.44), (0.72, -1.75, 0.36))):
            px = min(31.2, sx + reach * ex + 0.6 * math.sin(f * 10.0 + k))
            py = max(0.8, sy + ey - 0.8 * f)
            p.setBrush(_alpha("#ffd454" if k % 2 == 0 else "#ff7a2e", int(230 * env)))
            p.drawEllipse(QPointF(px, py), er * env, er * env)
    finally:
        p.restore()


# ---------------------------------------------------------------------------------------------- toys
def paint_toy(p: QtGui.QPainter, kind: str, r: float, spin: float) -> None:
    """Draw the mascot's toy centered at (0, 0) with radius *r* and rotation *spin* (radians)."""
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        lw = max(0.75, r * 0.16)

        if kind == "drone":
            # Glowing red laser target dot with crisp rotating reticle ticks
            halo = QtGui.QRadialGradient(QPointF(0.0, 0.0), r * 1.15)
            halo.setColorAt(0.0, _alpha("#ff5468", 220))
            halo.setColorAt(0.55, _alpha("#ff2442", 125))
            halo.setColorAt(1.0, _alpha("#ff1a35", 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QBrush(halo))
            p.drawEllipse(QPointF(0.0, 0.0), r * 1.15, r * 1.15)

            p.rotate(math.degrees(spin))
            # Outer targeting ring + 4 reticle ticks
            p.setBrush(Qt.NoBrush)
            p.setPen(_pen("#ff334d", max(0.7, r * 0.15)))
            p.drawEllipse(QPointF(0.0, 0.0), r * 0.78, r * 0.78)
            for k in range(4):
                a = k * math.pi * 0.5
                ca, sa = math.cos(a), math.sin(a)
                p.drawLine(QPointF(r * 0.52 * ca, r * 0.52 * sa), QPointF(r * 1.02 * ca, r * 1.02 * sa))

            # Glowing hot laser center dot
            p.setPen(_pen("#8f0e22", max(0.55, r * 0.10)))
            p.setBrush(QtGui.QColor("#ff2944"))
            p.drawEllipse(QPointF(0.0, 0.0), r * 0.42, r * 0.42)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#ffe3e8"))
            p.drawEllipse(QPointF(-r * 0.10, -r * 0.10), r * 0.16, r * 0.16)
            return

        if kind == "slime":
            # Plump golden mini star with warm specular shine
            p.rotate(math.degrees(spin))
            pts: list[tuple[float, float]] = []
            for i in range(10):
                rad = r * 1.04 if i % 2 == 0 else r * 0.48
                ang = -math.pi / 2.0 + i * math.pi / 5.0
                pts.append((rad * math.cos(ang), rad * math.sin(ang)))
            star = _poly(*pts)
            grad = QtGui.QRadialGradient(QPointF(-r * 0.20, -r * 0.25), r * 1.2)
            grad.setColorAt(0.0, QtGui.QColor("#fff6b0"))
            grad.setColorAt(0.55, QtGui.QColor("#ffd13b"))
            grad.setColorAt(1.0, QtGui.QColor("#e89a14"))
            _fill(p, star, grad, "#995c06", lw)
            # Glossy shine dot
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 225))
            p.drawEllipse(QPointF(-r * 0.18, -r * 0.24), r * 0.18, r * 0.14)
            return

        # baby_dragon: faceted red/purple ruby-amethyst gem
        p.rotate(math.degrees(spin))
        outer = _poly(
            (0.0, -r * 1.02),
            (r * 0.78, -r * 0.42),
            (r * 0.78, r * 0.42),
            (0.0, r * 1.02),
            (-r * 0.78, r * 0.42),
            (-r * 0.78, -r * 0.42),
        )
        grad = QtGui.QLinearGradient(QPointF(-r, -r), QPointF(r, r))
        grad.setColorAt(0.0, QtGui.QColor("#ff5c8a"))
        grad.setColorAt(0.48, QtGui.QColor("#d92b6b"))
        grad.setColorAt(1.0, QtGui.QColor("#7d228f"))
        _fill(p, outer, grad, "#4f0f4d", lw)

        # Inner table facet
        table = _poly(
            (0.0, -r * 0.54),
            (r * 0.40, -r * 0.22),
            (r * 0.40, r * 0.22),
            (0.0, r * 0.54),
            (-r * 0.40, r * 0.22),
            (-r * 0.40, -r * 0.22),
        )
        _fill(p, table, _alpha("#ff9cc2", 135), _alpha("#ffd1e4", 190), max(0.5, r * 0.09))

        # Facet ridge lines
        p.setPen(_pen(_alpha("#ffb5d3", 175), max(0.45, r * 0.08)))
        for ox, oy, ix, iy in (
            (0.0, -r * 1.0, 0.0, -r * 0.54),
            (r * 0.76, -r * 0.41, r * 0.40, -r * 0.22),
            (r * 0.76, r * 0.41, r * 0.40, r * 0.22),
            (0.0, r * 1.0, 0.0, r * 0.54),
            (-r * 0.76, r * 0.41, -r * 0.40, r * 0.22),
            (-r * 0.76, -r * 0.41, -r * 0.40, -r * 0.22),
        ):
            p.drawLine(QPointF(ox, oy), QPointF(ix, iy))

        # Specular gem glint
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(255, 255, 255, 235))
        p.drawEllipse(QPointF(-r * 0.22, -r * 0.30), r * 0.16, r * 0.13)
    finally:
        p.restore()


# ---------------------------------------------------------------------------------------------- treats
def paint_treat(p: QtGui.QPainter, kind: str, size: float, bite: float) -> None:
    """Draw the mascot's treat centered at (0, 0) with diameter *size* and nibble progress *bite* (0..1)."""
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        b = max(0.0, min(1.0, float(bite)))
        rem = max(0.30, 1.0 - 0.62 * b)
        r = size * 0.5 * rem
        lw = max(0.70, size * 0.085)

        if kind == "drone":
            # Cute green-glowing battery cell whose charge level & size drain as it's nibbled/absorbed
            bw = r * 1.55
            bh = r * 1.05
            # Soft emerald power halo
            _fill(p, _ellipse(0.0, 0.0, bw * 0.85, bh * 0.92), _alpha("#42f59b", 75), None)
            # Positive terminal nub on right
            _fill(p, _rrect(bw * 0.46, -bh * 0.24, r * 0.28, bh * 0.48, r * 0.08), "#cbd8e3", "#243447", lw * 0.85)
            # Battery casing
            body = _rrect(-bw * 0.52, -bh * 0.5, bw, bh, r * 0.22)
            _fill(p, body, "#1b2838", "#243447", lw)
            # Glowing green charge bars (3 -> 2 -> 1 as bite progresses)
            bars = 3 if b < 0.38 else (2 if b < 0.72 else 1)
            bar_w = (bw - r * 0.38) / 3.0
            for k in range(bars):
                bx = -bw * 0.42 + k * (bar_w + r * 0.05)
                _fill(p, _rrect(bx, -bh * 0.32, bar_w * 0.84, bh * 0.64, r * 0.08), "#42f59b", None)
                _fill(p, _rrect(bx, -bh * 0.32, bar_w * 0.84, bh * 0.22, r * 0.05), "#d4ffe8", None)

            # Tiny electric charge sparks when nibbled
            if b > 0.05:
                for k in range(3):
                    phase = (b * 4.5 + k * 0.33) % 1.0
                    sx = (k - 1) * size * 0.28 + math.sin(phase * math.pi * 2.0) * 1.1
                    sy = -size * (0.24 + 0.52 * phase)
                    sr = max(0.85, size * 0.11 * (1.0 - 0.45 * phase))
                    _sparkle_star(p, sx, sy, sr, "#e0fff0", "#38f09c")
            return

        if kind == "slime":
            # Juicy glossy purple berry with tiny mint leaf
            _fill(p, _ellipse(0.0, 0.0, r * 1.15, r * 1.10), _alpha("#c57aff", 65), None)
            # Tiny green crown leaf
            leaf = _poly((-r * 0.08, -r * 0.68), (-r * 0.62, -r * 1.05), (-r * 0.15, -r * 1.15), (r * 0.18, -r * 0.76))
            _fill(p, leaf, "#42c982", "#16613a", lw * 0.78)
            leaf2 = _poly((r * 0.05, -r * 0.70), (r * 0.64, -r * 0.98), (r * 0.25, -r * 1.12), (-r * 0.10, -r * 0.74))
            _fill(p, leaf2, "#59de96", "#16613a", lw * 0.78)
            # Plump juicy berry body
            grad = QtGui.QRadialGradient(QPointF(-r * 0.24, -r * 0.24), r * 1.15)
            grad.setColorAt(0.0, QtGui.QColor("#e3a3ff"))
            grad.setColorAt(0.45, QtGui.QColor("#9c42e8"))
            grad.setColorAt(1.0, QtGui.QColor("#5b1b99"))
            _fill(p, _ellipse(0.0, r * 0.08, r * 0.86, r * 0.80), grad, "#3c0e69", lw)
            # Glossy berry specular highlights
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 230))
            p.drawEllipse(QPointF(-r * 0.28, -r * 0.18), r * 0.22, r * 0.16)
            p.drawEllipse(QPointF(-r * 0.06, -r * 0.34), r * 0.10, r * 0.09)

            # Juicy lavender berry droplets/crumbs
            if b > 0.05:
                p.setPen(Qt.NoPen)
                for k in range(3):
                    phase = (b * 4.5 + k * 0.33) % 1.0
                    cx_c = (k - 1) * size * 0.26 + math.sin(phase * math.pi * 2.0) * 1.1
                    cy_c = -size * (0.24 + 0.50 * phase)
                    cr = max(0.8, size * 0.095 * (1.0 - 0.5 * phase))
                    p.setBrush(QtGui.QColor("#d494ff" if k % 2 == 0 else "#9c42e8"))
                    p.drawEllipse(QPointF(cx_c, cy_c), cr, cr)
            return

        # baby_dragon: glowing golden berry with tiny emerald leaves & golden sparkles
        _fill(p, _ellipse(0.0, 0.0, r * 1.24, r * 1.20), _alpha("#ffd859", 95), None)
        leaf = _poly((-r * 0.08, -r * 0.68), (-r * 0.65, -r * 1.02), (-r * 0.18, -r * 1.16), (r * 0.15, -r * 0.72))
        _fill(p, leaf, "#34c98e", "#125c3e", lw * 0.78)
        leaf2 = _poly((r * 0.05, -r * 0.68), (r * 0.65, -r * 0.96), (r * 0.26, -r * 1.12), (-r * 0.08, -r * 0.74))
        _fill(p, leaf2, "#5ce0ae", "#125c3e", lw * 0.78)

        grad = QtGui.QRadialGradient(QPointF(-r * 0.22, -r * 0.22), r * 1.18)
        grad.setColorAt(0.0, QtGui.QColor("#fff8bd"))
        grad.setColorAt(0.48, QtGui.QColor("#ffd23f"))
        grad.setColorAt(1.0, QtGui.QColor("#e08b14"))
        _fill(p, _ellipse(0.0, r * 0.08, r * 0.86, r * 0.80), grad, "#8a4f07", lw)

        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(255, 255, 255, 235))
        p.drawEllipse(QPointF(-r * 0.26, -r * 0.18), r * 0.22, r * 0.16)

        # Glowing golden crumbs & sparkles
        if b > 0.05:
            for k in range(3):
                phase = (b * 4.5 + k * 0.33) % 1.0
                cx_c = (k - 1) * size * 0.27 + math.sin(phase * math.pi * 2.0) * 1.1
                cy_c = -size * (0.24 + 0.52 * phase)
                cr = max(0.85, size * 0.10 * (1.0 - 0.48 * phase))
                if k == 1:
                    _sparkle_star(p, cx_c, cy_c, cr * 1.25, "#fffbe0", "#ffbd2e")
                else:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QtGui.QColor("#ffe066"))
                    p.drawEllipse(QPointF(cx_c, cy_c), cr, cr)
    finally:
        p.restore()
