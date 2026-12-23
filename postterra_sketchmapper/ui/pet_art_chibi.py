"""Chibi Characters pet art pack: Neko Chibi, Kitsune Chibi, and Mini Khubaib.

Drawn with QPainter in the standard 32 x 24 unit box (standing on y = 24.0, facing right +x) with crisp
outlines that stay legible on both Light (dark=False) and Dark (dark=True) themes."""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QPointF, Qt

UNIT_W, UNIT_H = 32.0, 24.0
CHIBI_LINE = 0.52

PACK_KINDS: list[tuple[str, str]] = [
    ("neko", "Neko Chibi"),
    ("kitsune", "Kitsune Chibi"),
    ("khubaib", "Mini Khubaib"),
]

PACK_RUN_SPEED: dict[str, float] = {
    "neko": 52.0,
    "kitsune": 54.0,
    "khubaib": 48.0,
}

# ---------------------------------------------------------------------------------------------- palettes
NEKO = {
    "hair_hi": "#fff2f7",
    "hair": "#f8b9d0",
    "hair_shade": "#e38fb0",
    "hair_deep": "#c4688f",
    "ear_inner": "#ff8fab",
    "ear_fluff": "#fff7fa",
    "tail_tip": "#fff4f8",
    "skin": "#ffefe6",
    "skin_shade": "#f6d1c2",
    "blush": "#ff7a9c",
    "dress": "#fff9f2",
    "dress_shade": "#eedccf",
    "skirt": "#e86894",
    "skirt_shade": "#c84774",
    "ribbon": "#ee4574",
    "ribbon_hi": "#ff86a8",
    "bell": "#ffd452",
    "bell_shade": "#d89514",
    "shoe": "#6e3247",
    "eye_top": "#7c3b08",
    "eye_mid": "#e89824",
    "eye_bot": "#ffe57d",
    "ink": "#381c2b",
    "line": "#3b2030",
    "line_dark": "#b85f85",
    "face_line_dark": "#5c2e44",
    "mouth": "#c9536e",
    "mouth_fill": "#f5949c",
}

KITSUNE = {
    "hair_hi": "#ffffff",
    "hair": "#f6f2ec",
    "hair_shade": "#ded4c8",
    "hair_deep": "#bfb2a4",
    "ear_outer": "#ef7c2b",
    "ear_shade": "#cc5a14",
    "ear_tip": "#fffaf4",
    "ear_inner": "#ffb88c",
    "tail": "#ef7c2b",
    "tail_shade": "#c95814",
    "tail_tip": "#fffaf4",
    "skin": "#fff0e8",
    "skin_shade": "#f4d3c4",
    "blush": "#ff8298",
    "top": "#ffffff",
    "top_shade": "#e7e1da",
    "hakama": "#d92638",
    "hakama_shade": "#a61828",
    "hakama_hi": "#f24c5c",
    "obi": "#f5c242",
    "obi_shade": "#c99214",
    "sandal": "#e6cba0",
    "eye_top": "#871426",
    "eye_mid": "#df3848",
    "eye_bot": "#ffbc6e",
    "orb_hi": "#ebfcff",
    "orb": "#54c9ff",
    "orb_deep": "#1e63d6",
    "ink": "#36161d",
    "line": "#38181e",
    "line_dark": "#c4624d",
    "face_line_dark": "#5c2724",
    "mouth": "#c24455",
    "mouth_fill": "#f49094",
}

KHUBAIB = {
    # Matches postterra_sketchmapper/khubaib.py & figures/khubaib.png
    "hair": "#1e2541",
    "hair_hi": "#39487a",
    "hair_deep": "#13182c",
    "skin": "#f7c7a3",
    "skin_shade": "#e3ac83",
    "blush": "#ef927e",
    "polo": "#293d72",
    "polo_shade": "#1f305e",
    "teal": "#26b8c9",
    "teal_hi": "#70e5f2",
    "belt": "#593c28",
    "buckle": "#cfd8e3",
    "chino": "#d9bd8b",
    "chino_shade": "#c4a674",
    "shoe": "#8b9bb4",
    "sole": "#f2f3f5",
    "ruler": "#e6e9f0",
    "ruler_tick": "#536278",
    "frame": "#1a2030",
    "lens": "#d8f0ff",
    "eye": "#192030",
    "ink": "#1a2030",
    "line": "#1a2236",
    "line_dark": "#94c2eb",
    "face_line_dark": "#354461",
    "mouth": "#a84a42",
    "mouth_fill": "#f08d84",
}


# ---------------------------------------------------------------------------------------------- drawing helpers
def _pen(color: str | QtGui.QColor, width: float = CHIBI_LINE) -> QtGui.QPen:
    pen = QtGui.QPen(QtGui.QColor(color) if isinstance(color, str) else color, width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def _fill(p: QtGui.QPainter, path: QtGui.QPainterPath, fill, line: str | None, width: float = CHIBI_LINE) -> None:
    if isinstance(fill, QtGui.QGradient):
        p.setBrush(QtGui.QBrush(fill))
    elif isinstance(fill, (QtGui.QBrush, QtGui.QColor)):
        p.setBrush(fill)
    else:
        p.setBrush(QtGui.QColor(fill))
    p.setPen(_pen(line, width) if line else Qt.NoPen)
    p.drawPath(path)


def _stroke(p: QtGui.QPainter, path: QtGui.QPainterPath, color: str, width: float,
            line: str | None = None, line_w: float = CHIBI_LINE) -> None:
    p.setBrush(Qt.NoBrush)
    if line:
        p.setPen(_pen(line, width + 2.0 * line_w))
        p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addEllipse(QPointF(cx, cy), rx, ry)
    return path


def _poly(*pts: tuple[float, float]) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath(QPointF(*pts[0]))
    for pt in pts[1:]:
        path.lineTo(QPointF(*pt))
    path.closeSubpath()
    return path


def _rrect(x: float, y: float, w: float, h: float, r: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(x, y, w, h), r, r)
    return path


def _alpha(color: str, a: int) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlpha(a)
    return c


def _rot_pt(x: float, y: float, ox: float, oy: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = x - ox, y - oy
    return ox + dx * ca - dy * sa, oy + dx * sa + dy * ca


def _sparkle(p: QtGui.QPainter, cx: float, cy: float, r: float, color: str = "#ffffff",
             glow: str = "#ffd95e") -> None:
    if r <= 0.12:
        return
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(glow, 118))
    p.drawEllipse(QPointF(cx, cy), r * 1.18, r * 1.18)
    star = QtGui.QPainterPath(QPointF(cx, cy - r))
    for k in range(4):
        a1 = k * math.pi / 2.0 - math.pi / 2.0
        a2 = a1 + math.pi / 4.0
        star.lineTo(QPointF(cx + r * math.cos(a1), cy + r * math.sin(a1)))
        star.lineTo(QPointF(cx + r * 0.27 * math.cos(a2), cy + r * 0.27 * math.sin(a2)))
    star.closeSubpath()
    p.setBrush(QtGui.QColor(color))
    p.drawPath(star)
    p.restore()


def _mini_heart(p: QtGui.QPainter, cx: float, cy: float, s: float, color: str = "#ff6b96",
                alpha: int = 230) -> None:
    path = QtGui.QPainterPath(QPointF(cx, cy + s * 0.85))
    path.cubicTo(QPointF(cx - s * 1.35, cy), QPointF(cx - s * 0.65, cy - s * 1.05), QPointF(cx, cy - s * 0.3))
    path.cubicTo(QPointF(cx + s * 0.65, cy - s * 1.05), QPointF(cx + s * 1.35, cy), QPointF(cx, cy + s * 0.85))
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(color, alpha))
    p.drawPath(path)
    p.restore()


def _anime_eye(p: QtGui.QPainter, c: dict, x: float, y: float, rx: float, ry: float,
               look: float, blink: bool, happy: bool, closed: bool, wink: bool = False,
               flick_dir: float = 0.0) -> None:
    ink = c["ink"]
    if closed:
        p.setPen(_pen(ink, 0.58))
        p.setBrush(Qt.NoBrush)
        arc = QtGui.QPainterPath(QPointF(x - rx, y + 0.05))
        arc.quadTo(QPointF(x, y + ry * 0.60), QPointF(x + rx, y + 0.05))
        p.drawPath(arc)
        return
    if wink:
        p.setPen(_pen(ink, 0.64))
        p.setBrush(Qt.NoBrush)
        arc = QtGui.QPainterPath(QPointF(x - rx * 0.95, y - 0.15))
        arc.quadTo(QPointF(x + 0.1, y - ry * 0.45), QPointF(x + rx * 0.95, y + 0.25))
        p.drawPath(arc)
        p.drawLine(QPointF(x - rx * 0.85, y + 0.48), QPointF(x + rx * 0.80, y + 0.22))
        return
    if blink:
        p.setPen(_pen(ink, 0.60))
        p.drawLine(QPointF(x - rx, y + 0.1), QPointF(x + rx, y + 0.1))
        return
    if happy:
        p.setPen(_pen(ink, 0.64))
        p.setBrush(Qt.NoBrush)
        arc = QtGui.QPainterPath(QPointF(x - rx, y + 0.30))
        arc.quadTo(QPointF(x, y - ry * 0.78), QPointF(x + rx, y + 0.30))
        p.drawPath(arc)
        return

    sclera = _ellipse(x, y, rx * 1.06, ry * 1.02)
    _fill(p, sclera, "#ffffff", None)

    ix = x + look * 0.34
    grad = QtGui.QLinearGradient(QPointF(ix, y - ry * 0.85), QPointF(ix, y + ry * 0.92))
    grad.setColorAt(0.0, QtGui.QColor(c["eye_top"]))
    grad.setColorAt(0.55, QtGui.QColor(c["eye_mid"]))
    grad.setColorAt(1.0, QtGui.QColor(c["eye_bot"]))

    p.save()
    p.setClipPath(sclera, Qt.IntersectClip)
    _fill(p, _ellipse(ix, y + 0.12, rx * 0.84, ry * 0.90), grad, c["eye_top"], 0.22)
    _fill(p, _ellipse(ix, y + 0.08, rx * 0.38, ry * 0.42), c["eye_top"], None)
    _fill(p, _ellipse(ix + rx * 0.25, y - ry * 0.34, rx * 0.34, ry * 0.32), "#ffffff", None)
    _fill(p, _ellipse(ix - rx * 0.30, y + ry * 0.30, rx * 0.16, ry * 0.16), "#ffffff", None)
    p.restore()

    # Crisp upper lash arch
    p.setPen(_pen(ink, 0.66))
    p.setBrush(Qt.NoBrush)
    lash = QtGui.QPainterPath(QPointF(x - rx * 1.12, y - ry * 0.18))
    lash.quadTo(QPointF(x, y - ry * 1.18), QPointF(x + rx * 1.16, y - ry * 0.28))
    p.drawPath(lash)
    if flick_dir != 0.0:
        p.setPen(_pen(c.get("hakama", ink), 0.46))
        ex = x + flick_dir * rx * 1.08
        p.drawLine(QPointF(ex, y - ry * 0.22), QPointF(ex + flick_dir * 0.65, y - ry * 0.55))


def _chibi_face_path(hx: float, hy: float) -> QtGui.QPainterPath:
    face = QtGui.QPainterPath(QPointF(hx - 4.9, hy - 1.6))
    face.cubicTo(QPointF(hx - 5.4, hy + 2.3), QPointF(hx - 3.0, hy + 4.7), QPointF(hx + 0.15, hy + 4.85))
    face.cubicTo(QPointF(hx + 3.2, hy + 4.7), QPointF(hx + 5.3, hy + 2.3), QPointF(hx + 4.9, hy - 1.6))
    face.quadTo(QPointF(hx, hy - 5.0), QPointF(hx - 4.9, hy - 1.6))
    face.closeSubpath()
    return face


# ============================================================================================== 1. NEKO CHIBI
def _neko_tail(p: QtGui.QPainter, c: dict, bx: float, by: float, t: float, pose: str, happy: bool) -> None:
    if pose == "sleep":
        tail = QtGui.QPainterPath(QPointF(bx, by))
        tail.cubicTo(QPointF(bx - 4.0, by + 0.9), QPointF(bx - 7.4, by - 0.6), QPointF(bx - 7.0, by - 3.2))
        _stroke(p, tail, c["hair"], 1.9, c["outline"], 0.48)
        _fill(p, _ellipse(bx - 7.0, by - 3.3, 0.98, 0.88), c["tail_tip"], c["outline"], 0.42)
        return
    fast = happy or pose in ("run", "play", "hop", "happy")
    sway = math.sin(t * (10.5 if fast else 3.2)) * (1.8 if fast else 1.0)
    if pose == "run":
        tail = QtGui.QPainterPath(QPointF(bx, by))
        tail.cubicTo(QPointF(bx - 3.8, by - 0.8), QPointF(bx - 7.0, by - 2.6 + sway * 0.4),
                     QPointF(bx - 9.2, by - 1.2 + sway * 0.6))
        tip_x, tip_y = bx - 9.2, by - 1.2 + sway * 0.6
    elif pose == "play":
        tail = QtGui.QPainterPath(QPointF(bx, by))
        tail.cubicTo(QPointF(bx - 4.4, by - 2.0), QPointF(bx - 8.2 + sway * 0.5, by - 6.2),
                     QPointF(bx - 6.0 + sway, by - 8.8))
        tip_x, tip_y = bx - 6.0 + sway, by - 8.8
    else:
        tail = QtGui.QPainterPath(QPointF(bx, by))
        tail.cubicTo(QPointF(bx - 4.6, by + 0.2), QPointF(bx - 8.2 + sway * 0.4, by - 3.2),
                     QPointF(bx - 6.8 + sway, by - 7.2))
        tip_x, tip_y = bx - 6.8 + sway, by - 7.2
    _stroke(p, tail, c["hair"], 1.9, c["outline"], 0.48)
    _fill(p, _ellipse(tip_x, tip_y, 1.02, 0.94), c["tail_tip"], c["outline"], 0.42)


def _neko_hair_back(p: QtGui.QPainter, c: dict, hx: float, hy: float, sway: float, end_y: float = 22.0) -> None:
    grad = QtGui.QLinearGradient(QPointF(hx, hy - 4.0), QPointF(hx + sway, end_y))
    grad.setColorAt(0.0, QtGui.QColor(c["hair_hi"]))
    grad.setColorAt(0.5, QtGui.QColor(c["hair"]))
    grad.setColorAt(1.0, QtGui.QColor(c["hair_shade"]))

    hair = QtGui.QPainterPath(QPointF(hx - 5.2, hy - 2.2))
    hair.cubicTo(QPointF(hx - 7.4, hy + 2.8), QPointF(hx - 8.8 + sway * 0.6, hy + 7.2),
                 QPointF(hx - 8.2 + sway, end_y - 0.8))
    hair.quadTo(QPointF(hx - 5.8 + sway * 0.7, end_y + 0.4), QPointF(hx - 4.0 + sway * 0.5, end_y - 1.2))
    hair.quadTo(QPointF(hx, end_y - 0.2), QPointF(hx + 4.2 + sway * 0.4, end_y - 1.1))
    hair.quadTo(QPointF(hx + 6.4 + sway * 0.5, end_y + 0.2), QPointF(hx + 7.8 + sway * 0.55, end_y - 1.0))
    hair.cubicTo(QPointF(hx + 8.4 + sway * 0.3, hy + 6.8), QPointF(hx + 7.0, hy + 2.6),
                 QPointF(hx + 5.0, hy - 2.2))
    hair.closeSubpath()
    _fill(p, hair, grad, c["outline"], 0.50)

    # Pastel twin-ribbon accent gloss
    p.save()
    p.setClipPath(hair, Qt.IntersectClip)
    shine = QtGui.QPainterPath(QPointF(hx - 7.6 + sway * 0.4, hy + 5.4))
    shine.quadTo(QPointF(hx, hy + 4.5), QPointF(hx + 7.4 + sway * 0.3, hy + 5.3))
    shine.quadTo(QPointF(hx, hy + 5.6), QPointF(hx - 7.6 + sway * 0.4, hy + 6.3))
    shine.closeSubpath()
    _fill(p, shine, _alpha("#ffffff", 150), None)
    p.restore()


def _neko_legs(p: QtGui.QPainter, c: dict, cx: float, top: float, phase: float | None, swing: float,
               lift: float = 0.0) -> None:
    for k, x in enumerate((cx - 1.4, cx + 0.45)):
        dx = 0.0 if phase is None else swing * math.sin(phase + (math.pi if k else 0.0))
        step_lift = 0.0 if phase is None else max(0.0, -math.cos(phase + (math.pi if k else 0.0))) * 0.55
        bx = x + dx
        bot = 23.6 - lift - step_lift
        # Cream knee sock
        sock = _rrect(bx, top, 1.25, max(1.0, bot - top - 0.7), 0.45)
        _fill(p, sock, c["dress"], c["outline"], 0.44)
        # Rosy Mary-Jane shoe
        shoe = QtGui.QPainterPath(QPointF(bx - 0.1, bot - 0.85))
        shoe.lineTo(QPointF(bx + 1.32, bot - 0.85))
        shoe.quadTo(QPointF(bx + 2.05, bot - 0.6), QPointF(bx + 1.92, bot))
        shoe.lineTo(QPointF(bx - 0.05, bot))
        shoe.closeSubpath()
        _fill(p, shoe, c["shoe"], c["outline"], 0.46)


def _neko_arm(p: QtGui.QPainter, c: dict, sx: float, sy: float, angle: float, length: float = 3.1) -> QPointF:
    a = math.radians(angle)
    ux, uy = math.sin(a), math.cos(a)
    end = QPointF(sx + length * ux, sy + length * uy)
    arm = QtGui.QPainterPath(QPointF(sx, sy))
    arm.lineTo(end)
    _stroke(p, arm, c["skin"], 1.18, c["outline"], 0.42)
    # Puffy cream sleeve at shoulder
    _fill(p, _ellipse(sx + ux * 0.45, sy + uy * 0.45, 0.95, 0.85), c["dress"], c["outline"], 0.42)
    # Cute little hand
    _fill(p, _ellipse(end.x(), end.y(), 0.58, 0.54), c["skin"], c["outline"], 0.38)
    return end


def _neko_dress(p: QtGui.QPainter, c: dict, cx: float, top: float, hem: float, flare: float = 0.0) -> None:
    waist = top + (hem - top) * 0.48
    # Cream blouse bodice
    bodice = QtGui.QPainterPath(QPointF(cx - 2.0, top))
    bodice.lineTo(QPointF(cx + 2.0, top))
    bodice.lineTo(QPointF(cx + 2.2, waist + 0.3))
    bodice.lineTo(QPointF(cx - 2.2, waist + 0.3))
    bodice.closeSubpath()
    _fill(p, bodice, c["dress"], c["outline"], 0.48)

    # Flared berry-pink pleated skirt
    skirt = QtGui.QPainterPath(QPointF(cx - 2.15, waist))
    skirt.lineTo(QPointF(cx + 2.15, waist))
    skirt.quadTo(QPointF(cx + 3.4 + flare * 0.5, waist + 1.6), QPointF(cx + 4.1 + flare, hem))
    skirt.quadTo(QPointF(cx, hem + 0.65), QPointF(cx - 4.1 - flare, hem))
    skirt.quadTo(QPointF(cx - 3.4 - flare * 0.5, waist + 1.6), QPointF(cx - 2.15, waist))
    skirt.closeSubpath()
    sgrad = QtGui.QLinearGradient(QPointF(cx, waist), QPointF(cx, hem))
    sgrad.setColorAt(0.0, QtGui.QColor(c["skirt"]))
    sgrad.setColorAt(1.0, QtGui.QColor(c["skirt_shade"]))
    _fill(p, skirt, sgrad, c["outline"], 0.48)
    # Cream lace hem trim
    p.setPen(_pen(c["dress"], 0.45))
    p.setBrush(Qt.NoBrush)
    lace = QtGui.QPainterPath(QPointF(cx - 3.7 - flare * 0.9, hem - 0.15))
    lace.quadTo(QPointF(cx, hem + 0.42), QPointF(cx + 3.7 + flare * 0.9, hem - 0.15))
    p.drawPath(lace)

    # Signature crimson ribbon bow collar + golden jingle bell!
    collar = _rrect(cx - 1.55, top - 0.38, 3.1, 0.72, 0.25)
    _fill(p, collar, c["ribbon"], c["ink"], 0.36)
    l_bow = _poly((cx - 0.2, top + 0.25), (cx - 2.1, top - 0.35), (cx - 1.9, top + 1.15))
    r_bow = _poly((cx + 0.2, top + 0.25), (cx + 2.1, top - 0.35), (cx + 1.9, top + 1.15))
    _fill(p, l_bow, c["ribbon"], c["ink"], 0.36)
    _fill(p, r_bow, c["ribbon"], c["ink"], 0.36)
    _fill(p, _ellipse(cx, top + 0.45, 0.72, 0.72), c["bell"], c["ink"], 0.34)
    p.setPen(_pen(c["bell_shade"], 0.25))
    p.drawLine(QPointF(cx - 0.45, top + 0.55), QPointF(cx + 0.45, top + 0.55))


def _neko_head(p: QtGui.QPainter, c: dict, hx: float, hy: float, blink: bool, look: float,
               happy: bool, closed: bool = False, ear_twitch: float = 0.0, droop: float = 0.0,
               wink: bool = False) -> None:
    # Bouncy pastel cat ears!
    le = QtGui.QPainterPath(QPointF(hx - 4.8, hy - 2.4))
    le.quadTo(QPointF(hx - 5.5, hy - 5.9 + droop), QPointF(hx - 4.1 + ear_twitch * 0.4, hy - 8.4 + droop))
    le.quadTo(QPointF(hx - 1.9, hy - 6.7 + droop * 0.6), QPointF(hx - 1.1, hy - 4.4))
    le.closeSubpath()

    re = QtGui.QPainterPath(QPointF(hx + 1.1, hy - 4.4))
    re.quadTo(QPointF(hx + 2.1, hy - 6.7 + droop * 0.6), QPointF(hx + 4.3 - ear_twitch * 0.4, hy - 8.4 + droop))
    re.quadTo(QPointF(hx + 5.5, hy - 5.9 + droop), QPointF(hx + 4.8, hy - 2.4))
    re.closeSubpath()

    _fill(p, le, c["hair"], c["outline"], 0.50)
    _fill(p, re, c["hair"], c["outline"], 0.50)

    # Soft pink inner ears + fluffy cream tufts
    li = _poly((hx - 4.2, hy - 3.3), (hx - 3.8 + ear_twitch * 0.3, hy - 6.8 + droop * 0.9), (hx - 2.0, hy - 4.5))
    ri = _poly((hx + 2.0, hy - 4.5), (hx + 4.0 - ear_twitch * 0.3, hy - 6.8 + droop * 0.9), (hx + 4.2, hy - 3.3))
    _fill(p, li, c["ear_inner"], None)
    _fill(p, ri, c["ear_inner"], None)
    _fill(p, _ellipse(hx - 3.1, hy - 4.2, 0.72, 0.45), c["ear_fluff"], None)
    _fill(p, _ellipse(hx + 3.1, hy - 4.2, 0.72, 0.45), c["ear_fluff"], None)

    # Face
    face = _chibi_face_path(hx, hy)
    fgrad = QtGui.QLinearGradient(QPointF(hx, hy - 3.5), QPointF(hx, hy + 4.8))
    fgrad.setColorAt(0.0, QtGui.QColor(c["skin_shade"]))
    fgrad.setColorAt(0.26, QtGui.QColor(c["skin"]))
    fgrad.setColorAt(1.0, QtGui.QColor("#fff6f0"))
    _fill(p, face, fgrad, c["face_outline"], 0.50)

    # Rosy cheeks
    ba = 155 if (happy or wink) else 95
    _fill(p, _ellipse(hx - 2.7, hy + 2.35, 0.92, 0.44), _alpha(c["blush"], ba), None)
    _fill(p, _ellipse(hx + 3.1, hy + 2.35, 0.88, 0.42), _alpha(c["blush"], ba), None)

    # Sparkling amber anime eyes
    _anime_eye(p, c, hx - 1.65, hy + 1.05, 1.38, 1.54, look, blink, happy, closed)
    _anime_eye(p, c, hx + 2.15, hy + 1.05, 1.34, 1.50, look, blink, happy, closed, wink=wink)

    # Cute cat `:3` mouth!
    mx, my = hx + 0.30, hy + 3.25
    p.setPen(_pen(c["mouth"], 0.46))
    if closed:
        p.drawLine(QPointF(mx - 0.45, my + 0.15), QPointF(mx + 0.45, my + 0.15))
    elif happy or wink:
        cat_smile = QtGui.QPainterPath(QPointF(mx - 0.95, my - 0.1))
        cat_smile.quadTo(QPointF(mx - 0.45, my + 0.55), QPointF(mx, my + 0.05))
        cat_smile.quadTo(QPointF(mx + 0.45, my + 0.55), QPointF(mx + 0.95, my - 0.1))
        cat_smile.quadTo(QPointF(mx, my + 1.15), QPointF(mx - 0.95, my - 0.1))
        _fill(p, cat_smile, c["mouth_fill"], c["mouth"], 0.36)
    else:
        p.setBrush(Qt.NoBrush)
        wmouth = QtGui.QPainterPath(QPointF(mx - 0.85, my + 0.05))
        wmouth.quadTo(QPointF(mx - 0.42, my + 0.55), QPointF(mx, my + 0.05))
        wmouth.quadTo(QPointF(mx + 0.42, my + 0.55), QPointF(mx + 0.85, my + 0.05))
        p.drawPath(wmouth)

    # Pastel-pink & cream bangs with side locks
    bgrad = QtGui.QLinearGradient(QPointF(hx, hy - 5.4), QPointF(hx, hy + 5.8))
    bgrad.setColorAt(0.0, QtGui.QColor(c["hair_hi"]))
    bgrad.setColorAt(0.55, QtGui.QColor(c["hair"]))
    bgrad.setColorAt(1.0, QtGui.QColor(c["hair_shade"]))

    bangs = QtGui.QPainterPath(QPointF(hx - 5.4, hy - 2.0))
    bangs.quadTo(QPointF(hx, hy - 6.0), QPointF(hx + 5.4, hy - 2.0))
    bangs.cubicTo(QPointF(hx + 6.2, hy + 1.2), QPointF(hx + 5.8, hy + 4.4), QPointF(hx + 4.9, hy + 6.4))
    bangs.quadTo(QPointF(hx + 4.1, hy + 3.4), QPointF(hx + 4.2, hy + 0.3))
    bangs.quadTo(QPointF(hx + 3.1, hy - 1.2), QPointF(hx + 2.1, hy + 0.1))
    bangs.quadTo(QPointF(hx + 1.4, hy - 1.6), QPointF(hx + 0.2, hy + 0.85))
    bangs.quadTo(QPointF(hx - 0.9, hy - 1.4), QPointF(hx - 1.9, hy + 0.2))
    bangs.quadTo(QPointF(hx - 2.9, hy - 1.2), QPointF(hx - 4.0, hy + 0.4))
    bangs.quadTo(QPointF(hx - 4.1, hy + 3.4), QPointF(hx - 5.0, hy + 6.5))
    bangs.cubicTo(QPointF(hx - 6.2, hy + 4.2), QPointF(hx - 6.2, hy + 1.0), QPointF(hx - 5.4, hy - 2.0))
    bangs.closeSubpath()
    _fill(p, bangs, bgrad, c["outline"], 0.48)

    # Glossy pastel halo highlight on hair
    p.save()
    p.setClipPath(bangs, Qt.IntersectClip)
    halo = QtGui.QPainterPath(QPointF(hx - 3.8, hy - 2.3))
    halo.quadTo(QPointF(hx, hy - 4.0), QPointF(hx + 3.8, hy - 2.2))
    halo.quadTo(QPointF(hx, hy - 2.9), QPointF(hx - 3.8, hy - 2.3))
    _fill(p, halo, _alpha("#ffffff", 210), None)
    p.restore()


def _neko(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = dict(NEKO,
             outline=NEKO["line_dark"] if dark else NEKO["line"],
             face_outline=NEKO["face_line_dark"] if dark else NEKO["line"])
    ear_tw = math.sin(t * 4.2) * 0.7

    if pose == "sleep":
        nod = 0.24 * math.sin(t * 1.6)
        hx, hy = 16.4, 12.6 + nod
        cx, top = hx, hy + 4.3
        _neko_tail(p, c, cx - 3.6, 22.4, t, pose, False)
        _neko_hair_back(p, c, hx, hy, -0.3, 23.4)
        skirt = QtGui.QPainterPath(QPointF(cx - 2.1, top))
        skirt.lineTo(QPointF(cx + 2.1, top))
        skirt.quadTo(QPointF(cx + 4.2, top + 3.0), QPointF(cx + 4.8, 23.4))
        skirt.quadTo(QPointF(cx, 23.9), QPointF(cx - 4.8, 23.4))
        skirt.quadTo(QPointF(cx - 4.2, top + 3.0), QPointF(cx - 2.1, top))
        skirt.closeSubpath()
        _fill(p, skirt, c["skirt"], c["outline"], 0.48)
        _neko_arm(p, c, cx - 1.9, top + 0.7, 34.0, 2.6)
        _neko_arm(p, c, cx + 1.9, top + 0.7, -24.0, 2.6)
        p.save()
        p.translate(hx, hy + 3.8)
        p.rotate(8.5 + 1.1 * math.sin(t * 1.6))
        p.translate(-hx, -(hy + 3.8))
        _neko_head(p, c, hx, hy, False, 0.0, False, closed=True, droop=1.0)
        p.restore()
        return

    if pose == "play":  # playful cat-paw swatting at a tiny floating golden shimmer
        hx, hy = 15.6, 11.2 + 0.25 * math.sin(t * 8.0)
        top, hem, legs_top = hy + 4.25, 20.1, 19.6
        _neko_tail(p, c, hx - 2.8, top + 3.2, t, pose, True)
        _neko_hair_back(p, c, hx, hy, -1.0 + 0.5 * math.sin(t * 4.0), 22.4)
        _neko_arm(p, c, hx - 2.0, top + 0.6, -30.0, 2.9)
        _neko_legs(p, c, hx, legs_top, None, 0.0)
        _neko_dress(p, c, hx, top, hem, flare=0.45)
        swat = 68.0 + 26.0 * math.sin(t * 10.0)
        hand = _neko_arm(p, c, hx + 2.0, top + 0.6, swat, 3.4)
        p.save()
        p.translate(hx, hy + 3.6)
        p.rotate(6.0)
        p.translate(-hx, -(hy + 3.6))
        _neko_head(p, c, hx, hy, blink, 0.6, True, ear_twitch=ear_tw)
        p.restore()
        _sparkle(p, hand.x() + 2.2, hand.y() - 0.8, 0.95 + 0.2 * math.sin(t * 7.0), "#ffffff", "#ffd452")
        return

    if pose == "bow":  # adorable polite chibi curtsy/bow
        bob = 0.2 * math.sin(t * 3.5)
        hx, hy = 16.6, 11.5 + bob
        top, hem, legs_top = hy + 4.2, 20.2, 19.7
        _neko_tail(p, c, hx - 3.0, top + 3.0, t, pose, True)
        _neko_hair_back(p, c, hx, hy, -0.6 + 0.35 * math.sin(t * 3.0), 22.6)
        _neko_legs(p, c, hx, legs_top, None, 0.0)
        p.save()
        p.translate(hx, 21.0)
        p.rotate(10.5)
        p.translate(-hx, -21.0)
        _neko_dress(p, c, hx, top, hem, flare=0.8)
        _neko_arm(p, c, hx - 2.0, top + 0.6, -24.0, 3.0)
        _neko_arm(p, c, hx + 2.0, top + 0.6, 24.0, 3.0)
        _neko_head(p, c, hx, hy, blink, look, True, ear_twitch=ear_tw * 0.5)
        p.restore()
        return

    hx, hy = 16.4, 10.6
    top, hem, legs_top = hy + 4.3, 19.9, 19.4

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.48 if run else 0.28) * abs(math.sin(phase))
        swing = (38.0 if run else 22.0) * math.sin(phase)
        sway = (-2.6 if run else -1.0) - 0.4 * math.sin(phase * 2.0)
        if run:
            p.save()
            p.translate(16.4, 24.0)
            p.rotate(8.5)
            p.translate(-16.4, -24.0)
        _neko_tail(p, c, hx - 2.8, top + 3.4 - bob, t, pose, happy or run)
        _neko_hair_back(p, c, hx, hy - bob, sway, 21.4 if run else 22.4)
        _neko_arm(p, c, hx - 2.0, top + 0.6 - bob, -20.0 - swing, 3.0)
        _neko_legs(p, c, hx, legs_top - bob, phase, 1.45 if run else 0.90)
        _neko_dress(p, c, hx, top - bob, hem - bob, flare=1.1 if run else 0.35)
        _neko_arm(p, c, hx + 2.0, top + 0.6 - bob, 20.0 + swing, 3.0)
        _neko_head(p, c, hx, hy - bob, blink, 0.35 if run else look, happy, ear_twitch=ear_tw)
        if run:
            p.restore()
        return

    if pose == "hop":  # joyful bouncy jump with wink/cheer
        lift = 0.72 + 0.18 * math.sin(t * 8.0)
        sway = 0.55 * math.sin(t * 4.5)
        _neko_tail(p, c, hx - 2.8, top + 3.3 - lift, t, pose, True)
        _neko_hair_back(p, c, hx, hy - lift, sway, 21.8)
        _neko_arm(p, c, hx - 2.0, top + 0.6 - lift, -126.0, 3.1)
        _neko_legs(p, c, hx, legs_top - lift, None, 0.0, lift=lift * 0.85)
        _neko_dress(p, c, hx, top - lift, hem - lift, flare=0.85)
        _neko_arm(p, c, hx + 2.0, top + 0.6 - lift, 132.0, 3.2)
        _neko_head(p, c, hx, hy - lift, False, 0.0, False, ear_twitch=0.6, wink=True)
        _mini_heart(p, hx + 7.2, hy - 4.6, 1.35, "#ff6b96")
        return

    if pose == "happy":  # cheerful bouncy peace-sign / paw-wave cheer
        bounce = 0.42 * abs(math.sin(t * 7.0))
        tilt = 4.2 * math.sin(t * 7.0)
        wave = 16.0 * math.sin(t * 10.0)
        p.save()
        p.translate(hx, 23.6)
        p.rotate(tilt)
        p.translate(-hx, -23.6)
        _neko_tail(p, c, hx - 2.8, top + 3.3 - bounce, t, pose, True)
        _neko_hair_back(p, c, hx, hy - bounce, 0.7 * math.sin(t * 7.0), 22.0)
        _neko_arm(p, c, hx - 2.0, top + 0.6 - bounce, -118.0 + wave, 3.1)
        _neko_legs(p, c, hx, legs_top - bounce, None, 0.0, lift=0.2)
        _neko_dress(p, c, hx, top - bounce, hem - bounce, flare=0.55)
        _neko_arm(p, c, hx + 2.0, top + 0.6 - bounce, 126.0 - wave, 3.2)
        _neko_head(p, c, hx, hy - bounce, False, look, True, ear_twitch=ear_tw)
        p.restore()
        return

    # sit (charming standing chibi idle with cute paw raised & gentle tail sway)
    sway = 0.45 * math.sin(t * 1.8)
    _neko_tail(p, c, hx - 3.6, top + 3.4, t, pose, happy)
    _neko_hair_back(p, c, hx, hy, sway, 22.4)
    _neko_arm(p, c, hx - 2.0, top + 0.6, -26.0, 2.9)
    _neko_legs(p, c, hx, legs_top, None, 0.0)
    _neko_dress(p, c, hx, top, hem, flare=0.25)
    _neko_head(p, c, hx, hy, blink, look, happy, ear_twitch=ear_tw)
    _neko_arm(p, c, hx + 2.0, top + 0.6, 86.0 + 6.0 * math.sin(t * 2.2), 2.9)


# ============================================================================================== 2. KITSUNE CHIBI
def _kitsune_tail(p: QtGui.QPainter, c: dict, bx: float, by: float, t: float, pose: str, happy: bool) -> None:
    """Fluffy swaying twin orange-and-white fox tails tied with a crimson shrine ribbon."""
    if pose == "sleep":
        # Plush tail curled warmly beside her
        tail = QtGui.QPainterPath(QPointF(bx, by))
        tail.cubicTo(QPointF(bx - 4.2, by + 1.0), QPointF(bx - 8.2, by - 0.8), QPointF(bx - 8.6, by - 3.6))
        tail.cubicTo(QPointF(bx - 6.2, by - 4.5), QPointF(bx - 3.2, by - 3.2), QPointF(bx + 0.4, by - 1.2))
        tail.closeSubpath()
        _fill(p, tail, c["tail"], c["outline"], 0.48)
        tip = QtGui.QPainterPath(QPointF(bx - 6.0, by - 3.6))
        tip.cubicTo(QPointF(bx - 7.8, by - 3.8), QPointF(bx - 8.7, by - 2.6), QPointF(bx - 8.0, by - 1.3))
        tip.quadTo(QPointF(bx - 6.6, by - 2.0), QPointF(bx - 6.0, by - 3.6))
        _fill(p, tip, c["tail_tip"], None)
        return

    fast = happy or pose in ("run", "play", "hop", "happy")
    wag = math.sin(t * (11.0 if fast else 3.4)) * (13.0 if fast else 6.5)
    base_ang = -14.0 if pose == "run" else (10.0 if pose in ("play", "hop", "happy") else 0.0)

    # Draw twin tails (back tail slightly higher/wider, front tail slightly lower)
    for idx, (ang_off, scale_t, wag_mul) in enumerate(((20.0, 0.96, -0.75), (-8.0, 1.08, 1.0))):
        p.save()
        p.translate(bx, by)
        p.rotate(base_ang + ang_off + wag * wag_mul)
        p.scale(scale_t, scale_t)
        tail = QtGui.QPainterPath(QPointF(0.2, 0.5))
        tail.cubicTo(QPointF(-4.2, 1.3), QPointF(-8.6, -1.7), QPointF(-9.2, -6.2))
        tail.quadTo(QPointF(-7.2, -7.2), QPointF(-5.4, -5.8))
        tail.cubicTo(QPointF(-3.6, -4.8), QPointF(-2.2, -2.5), QPointF(0.4, -1.2))
        tail.closeSubpath()
        tgrad = QtGui.QLinearGradient(QPointF(0.0, 0.0), QPointF(-9.2, -6.6))
        tgrad.setColorAt(0.0, QtGui.QColor(c["tail_shade"] if idx == 0 else c["tail"]))
        tgrad.setColorAt(0.62, QtGui.QColor(c["tail"]))
        tgrad.setColorAt(1.0, QtGui.QColor(c["tail_tip"]))
        _fill(p, tail, tgrad, c["outline"], 0.48)
        # Crisp snowy white fox-tail tip tuft
        p.save()
        p.setClipPath(tail, Qt.IntersectClip)
        tip = _ellipse(-8.2, -5.8, 2.7, 2.3)
        _fill(p, tip, c["tail_tip"], None)
        p.restore()
        p.restore()

    # Crimson shrine ribbon tied near the tail base
    _fill(p, _poly((bx - 0.6, by - 0.3), (bx - 2.3, by - 1.5), (bx - 1.9, by + 0.3)), c["hakama"], c["ink"], 0.34)
    _fill(p, _poly((bx - 0.6, by - 0.3), (bx - 2.1, by + 1.1), (bx - 1.1, by + 1.6)), c["hakama"], c["ink"], 0.34)
    _fill(p, _ellipse(bx - 0.7, by - 0.2, 0.55, 0.55), c["obi"], c["ink"], 0.32)


def _kitsune_hair_back(p: QtGui.QPainter, c: dict, hx: float, hy: float, sway: float, end_y: float = 22.4) -> None:
    grad = QtGui.QLinearGradient(QPointF(hx, hy - 4.0), QPointF(hx + sway, end_y))
    grad.setColorAt(0.0, QtGui.QColor(c["hair_hi"]))
    grad.setColorAt(0.55, QtGui.QColor(c["hair"]))
    grad.setColorAt(1.0, QtGui.QColor(c["hair_shade"]))

    hair = QtGui.QPainterPath(QPointF(hx - 5.2, hy - 2.2))
    hair.cubicTo(QPointF(hx - 7.4, hy + 3.4), QPointF(hx - 9.0 + sway * 0.7, hy + 9.0),
                 QPointF(hx - 8.6 + sway, end_y - 0.4))
    hair.quadTo(QPointF(hx - 5.4 + sway * 0.6, end_y - 1.6), QPointF(hx - 3.2 + sway * 0.4, end_y - 0.5))
    hair.quadTo(QPointF(hx, end_y - 1.4), QPointF(hx + 3.6 + sway * 0.35, end_y - 0.4))
    hair.quadTo(QPointF(hx + 6.4 + sway * 0.45, end_y - 1.6), QPointF(hx + 8.0 + sway * 0.5, end_y - 0.5))
    hair.cubicTo(QPointF(hx + 8.4 + sway * 0.3, hy + 8.4), QPointF(hx + 7.0, hy + 3.0),
                 QPointF(hx + 5.0, hy - 2.2))
    hair.closeSubpath()
    _fill(p, hair, grad, c["outline"], 0.48)


def _kitsune_legs(p: QtGui.QPainter, c: dict, cx: float, top: float, phase: float | None, swing: float,
                  lift: float = 0.0) -> None:
    for k, x in enumerate((cx - 1.4, cx + 0.45)):
        dx = 0.0 if phase is None else swing * math.sin(phase + (math.pi if k else 0.0))
        step_lift = 0.0 if phase is None else max(0.0, -math.cos(phase + (math.pi if k else 0.0))) * 0.55
        bx = x + dx
        bot = 23.6 - lift - step_lift
        # White tabi sock
        _fill(p, _rrect(bx, top, 1.25, max(0.9, bot - top - 0.55), 0.42), c["top"], c["outline"], 0.44)
        # Zori sandal base + red strap
        sandal = _rrect(bx - 0.12, bot - 0.65, 2.0, 0.68, 0.30)
        _fill(p, sandal, c["sandal"], c["outline"], 0.42)
        p.setPen(_pen(c["hakama"], 0.44))
        p.drawLine(QPointF(bx + 0.35, bot - 0.62), QPointF(bx + 1.35, bot - 0.25))


def _kitsune_sleeve(p: QtGui.QPainter, c: dict, sx: float, sy: float, angle: float, length: float = 3.3) -> QPointF:
    """Flowing white miko kimono sleeve with crimson trim and hand at tip."""
    a = math.radians(angle)
    ux, uy = math.sin(a), math.cos(a)
    nx, ny = -uy, ux
    end = QPointF(sx + length * ux, sy + length * uy)
    sleeve = _poly(
        (sx + nx * 0.72, sy + ny * 0.72),
        (end.x() + nx * 1.15, end.y() + ny * 1.15),
        (end.x() - nx * 0.85, end.y() - ny * 0.85),
        (sx - nx * 0.72, sy - ny * 0.72),
    )
    _fill(p, sleeve, c["top"], c["outline"], 0.44)
    # Crimson sleeve cuff trim
    p.setPen(_pen(c["hakama"], 0.45))
    p.drawLine(QPointF(end.x() + nx * 1.0, end.y() + ny * 1.0),
               QPointF(end.x() - nx * 0.72, end.y() - ny * 0.72))
    hand = QPointF(end.x() + 0.42 * ux, end.y() + 0.42 * uy)
    _fill(p, _ellipse(hand.x(), hand.y(), 0.54, 0.50), c["skin"], c["outline"], 0.38)
    return hand


def _kitsune_shrine_outfit(p: QtGui.QPainter, c: dict, cx: float, top: float, hem: float, flare: float = 0.0) -> None:
    """White kosode top with red collar trim, golden obi sash, and pleated crimson hakama."""
    waist = top + (hem - top) * 0.44
    # White kosode bodice
    bodice = _poly((cx - 2.1, top), (cx + 2.1, top), (cx + 2.15, waist + 0.4), (cx - 2.15, waist + 0.4))
    _fill(p, bodice, c["top"], c["outline"], 0.48)
    # Crossed crimson shrine collar (eri)
    p.setPen(_pen(c["hakama"], 0.56))
    p.drawLine(QPointF(cx - 1.15, top), QPointF(cx + 0.15, top + 1.55))
    p.drawLine(QPointF(cx + 1.15, top), QPointF(cx - 0.15, top + 1.55))

    # Pleated crimson hakama skirt
    hakama = QtGui.QPainterPath(QPointF(cx - 2.2, waist))
    hakama.lineTo(QPointF(cx + 2.2, waist))
    hakama.quadTo(QPointF(cx + 3.5 + flare * 0.4, waist + 2.0), QPointF(cx + 4.0 + flare, hem))
    hakama.quadTo(QPointF(cx, hem + 0.55), QPointF(cx - 4.0 - flare, hem))
    hakama.quadTo(QPointF(cx - 3.5 - flare * 0.4, waist + 2.0), QPointF(cx - 2.2, waist))
    hakama.closeSubpath()
    hgrad = QtGui.QLinearGradient(QPointF(cx, waist), QPointF(cx, hem))
    hgrad.setColorAt(0.0, QtGui.QColor(c["hakama_hi"]))
    hgrad.setColorAt(0.45, QtGui.QColor(c["hakama"]))
    hgrad.setColorAt(1.0, QtGui.QColor(c["hakama_shade"]))
    _fill(p, hakama, hgrad, c["outline"], 0.48)

    # Pleat lines
    p.setPen(_pen(c["hakama_shade"], 0.34))
    for dx in (-1.4, 0.0, 1.4):
        p.drawLine(QPointF(cx + dx * 0.8, waist + 0.5), QPointF(cx + dx * 1.4, hem - 0.2))

    # Golden shrine obi sash + crimson front bow
    _fill(p, _rrect(cx - 2.25, waist - 0.42, 4.5, 0.88, 0.2), c["obi"], c["ink"], 0.34)
    _fill(p, _ellipse(cx, waist, 0.65, 0.52), c["hakama_hi"], c["ink"], 0.30)


def _kitsune_head(p: QtGui.QPainter, c: dict, hx: float, hy: float, blink: bool, look: float,
                  happy: bool, closed: bool = False, ear_sway: float = 0.0, droop: float = 0.0) -> None:
    # Big fluffy orange-and-white fox ears!
    le = QtGui.QPainterPath(QPointF(hx - 5.1, hy - 2.2))
    le.quadTo(QPointF(hx - 6.3, hy - 6.2 + droop), QPointF(hx - 4.7 + ear_sway * 0.3, hy - 9.2 + droop))
    le.quadTo(QPointF(hx - 2.0, hy - 7.3 + droop * 0.6), QPointF(hx - 1.0, hy - 4.5))
    le.closeSubpath()

    re = QtGui.QPainterPath(QPointF(hx + 1.0, hy - 4.5))
    re.quadTo(QPointF(hx + 2.2, hy - 7.3 + droop * 0.6), QPointF(hx + 4.9 - ear_sway * 0.3, hy - 9.2 + droop))
    re.quadTo(QPointF(hx + 6.3, hy - 6.2 + droop), QPointF(hx + 5.1, hy - 2.2))
    re.closeSubpath()

    _fill(p, le, c["ear_outer"], c["outline"], 0.50)
    _fill(p, re, c["ear_outer"], c["outline"], 0.50)

    # Snowy white fox ear tips + fluffy warm inner ear tufts
    for ear_path, tip_x, tip_y in ((le, hx - 4.7 + ear_sway * 0.3, hy - 8.6 + droop),
                                   (re, hx + 4.9 - ear_sway * 0.3, hy - 8.6 + droop)):
        p.save()
        p.setClipPath(ear_path, Qt.IntersectClip)
        _fill(p, _ellipse(tip_x, tip_y, 1.85, 1.55), c["ear_tip"], None)
        p.restore()

    li = _poly((hx - 4.4, hy - 3.3), (hx - 4.2 + ear_sway * 0.25, hy - 7.0 + droop * 0.85), (hx - 2.0, hy - 4.5))
    ri = _poly((hx + 2.0, hy - 4.5), (hx + 4.4 - ear_sway * 0.25, hy - 7.0 + droop * 0.85), (hx + 4.4, hy - 3.3))
    _fill(p, li, c["ear_inner"], None)
    _fill(p, ri, c["ear_inner"], None)
    _fill(p, _ellipse(hx - 3.2, hy - 4.1, 0.85, 0.52), c["ear_tip"], None)
    _fill(p, _ellipse(hx + 3.2, hy - 4.1, 0.85, 0.52), c["ear_tip"], None)

    # Face
    face = _chibi_face_path(hx, hy)
    fgrad = QtGui.QLinearGradient(QPointF(hx, hy - 3.4), QPointF(hx, hy + 4.8))
    fgrad.setColorAt(0.0, QtGui.QColor(c["skin_shade"]))
    fgrad.setColorAt(0.25, QtGui.QColor(c["skin"]))
    fgrad.setColorAt(1.0, QtGui.QColor("#fff7f2"))
    _fill(p, face, fgrad, c["face_outline"], 0.50)

    ba = 145 if happy else 85
    _fill(p, _ellipse(hx - 2.7, hy + 2.35, 0.90, 0.42), _alpha(c["blush"], ba), None)
    _fill(p, _ellipse(hx + 3.1, hy + 2.35, 0.86, 0.40), _alpha(c["blush"], ba), None)

    # Mystical crimson-gold fox eyes with red shrine eyeliner flicks
    _anime_eye(p, c, hx - 1.65, hy + 1.05, 1.38, 1.52, look, blink, happy, closed, flick_dir=-1.0)
    _anime_eye(p, c, hx + 2.15, hy + 1.05, 1.34, 1.48, look, blink, happy, closed, flick_dir=1.0)

    # Serene / joyful fox smile
    mx, my = hx + 0.30, hy + 3.30
    p.setPen(_pen(c["mouth"], 0.46))
    if closed:
        p.drawLine(QPointF(mx - 0.45, my + 0.1), QPointF(mx + 0.45, my + 0.1))
    elif happy:
        smile = QtGui.QPainterPath(QPointF(mx - 0.65, my - 0.1))
        smile.quadTo(QPointF(mx, my + 0.95), QPointF(mx + 0.70, my - 0.1))
        smile.closeSubpath()
        _fill(p, smile, c["mouth_fill"], c["mouth"], 0.36)
    else:
        sm = QtGui.QPainterPath(QPointF(mx - 0.55, my + 0.05))
        sm.quadTo(QPointF(mx + 0.1, my + 0.48), QPointF(mx + 0.75, my - 0.08))
        p.setBrush(Qt.NoBrush)
        p.drawPath(sm)

    # Silky snow-white bangs with crimson hair-ribbon ties at the temples
    bgrad = QtGui.QLinearGradient(QPointF(hx, hy - 5.4), QPointF(hx, hy + 6.0))
    bgrad.setColorAt(0.0, QtGui.QColor(c["hair_hi"]))
    bgrad.setColorAt(0.60, QtGui.QColor(c["hair"]))
    bgrad.setColorAt(1.0, QtGui.QColor(c["hair_shade"]))

    bangs = QtGui.QPainterPath(QPointF(hx - 5.4, hy - 2.0))
    bangs.quadTo(QPointF(hx, hy - 6.0), QPointF(hx + 5.4, hy - 2.0))
    bangs.cubicTo(QPointF(hx + 6.2, hy + 1.2), QPointF(hx + 5.8, hy + 4.6), QPointF(hx + 4.9, hy + 6.8))
    bangs.quadTo(QPointF(hx + 4.1, hy + 3.6), QPointF(hx + 4.2, hy + 0.4))
    bangs.quadTo(QPointF(hx + 3.0, hy - 1.2), QPointF(hx + 2.0, hy + 0.0))
    bangs.quadTo(QPointF(hx + 1.3, hy - 1.6), QPointF(hx + 0.15, hy + 0.9))
    bangs.quadTo(QPointF(hx - 0.95, hy - 1.4), QPointF(hx - 1.95, hy + 0.1))
    bangs.quadTo(QPointF(hx - 3.0, hy - 1.2), QPointF(hx - 4.05, hy + 0.4))
    bangs.quadTo(QPointF(hx - 4.1, hy + 3.6), QPointF(hx - 5.0, hy + 6.8))
    bangs.cubicTo(QPointF(hx - 6.2, hy + 4.5), QPointF(hx - 6.2, hy + 1.0), QPointF(hx - 5.4, hy - 2.0))
    bangs.closeSubpath()
    _fill(p, bangs, bgrad, c["outline"], 0.48)

    # Small crimson & gold shrine hair-ties flanking the ears
    for sx in (-4.8, 4.8):
        _fill(p, _ellipse(hx + sx, hy - 2.1, 0.72, 0.56), c["hakama"], c["ink"], 0.34)
        _fill(p, _ellipse(hx + sx, hy - 2.1, 0.28, 0.28), c["obi"], None)


def _kitsune_orb(p: QtGui.QPainter, c: dict, cx: float, cy: float, r: float, spin: float) -> None:
    p.save()
    p.translate(cx, cy)
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(c["orb"], 92))
    p.drawEllipse(QPointF(0.0, 0.0), r * 1.45, r * 1.45)
    grad = QtGui.QRadialGradient(QPointF(-r * 0.25, -r * 0.25), r * 1.15)
    grad.setColorAt(0.0, QtGui.QColor(c["orb_hi"]))
    grad.setColorAt(0.55, QtGui.QColor(c["orb"]))
    grad.setColorAt(1.0, QtGui.QColor(c["orb_deep"]))
    _fill(p, _ellipse(0.0, 0.0, r, r), grad, c["orb_deep"], 0.34)
    p.rotate(math.degrees(spin))
    p.setPen(_pen(c["obi"], 0.36))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(0.0, 0.0), r * 1.25, r * 0.52)
    p.restore()


def _kitsune(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = dict(KITSUNE,
             outline=KITSUNE["line_dark"] if dark else KITSUNE["line"],
             face_outline=KITSUNE["face_line_dark"] if dark else KITSUNE["line"])
    ear_sw = math.sin(t * 3.6) * 0.65

    if pose == "sleep":
        nod = 0.24 * math.sin(t * 1.6)
        hx, hy = 16.4, 12.6 + nod
        cx, top = hx, hy + 4.3
        _kitsune_tail(p, c, cx - 2.8, 22.6, t, pose, False)
        _kitsune_hair_back(p, c, hx, hy, -0.3, 23.4)
        hakama = QtGui.QPainterPath(QPointF(cx - 2.1, top))
        hakama.lineTo(QPointF(cx + 2.1, top))
        hakama.quadTo(QPointF(cx + 4.4, top + 3.0), QPointF(cx + 4.9, 23.4))
        hakama.quadTo(QPointF(cx, 23.9), QPointF(cx - 4.9, 23.4))
        hakama.quadTo(QPointF(cx - 4.4, top + 3.0), QPointF(cx - 2.1, top))
        hakama.closeSubpath()
        _fill(p, hakama, c["hakama"], c["outline"], 0.48)
        _fill(p, _rrect(cx - 2.6, top + 1.5, 5.2, 0.75, 0.18), c["obi"], c["ink"], 0.32)
        _kitsune_sleeve(p, c, cx - 1.9, top + 0.7, 32.0, 2.7)
        _kitsune_sleeve(p, c, cx + 1.9, top + 0.7, -24.0, 2.7)
        p.save()
        p.translate(hx, hy + 3.8)
        p.rotate(8.5 + 1.1 * math.sin(t * 1.6))
        p.translate(-hx, -(hy + 3.8))
        _kitsune_head(p, c, hx, hy, False, 0.0, False, closed=True, droop=1.0)
        p.restore()
        return

    if pose == "play":  # summoning a floating blue-gold spirit orb
        hx, hy = 15.0, 10.7 + 0.18 * math.sin(t * 4.5)
        top, hem, legs_top = hy + 4.3, 19.9, 19.4
        _kitsune_tail(p, c, hx - 2.6, top + 3.4, t, pose, True)
        _kitsune_hair_back(p, c, hx, hy, -1.1 + 0.4 * math.sin(t * 3.5), 22.5)
        _kitsune_sleeve(p, c, hx - 2.0, top + 0.6, -28.0, 3.1)
        _kitsune_legs(p, c, hx, legs_top, None, 0.0)
        _kitsune_shrine_outfit(p, c, hx, top, hem, flare=0.45)
        hand = _kitsune_sleeve(p, c, hx + 2.0, top + 0.6, 82.0, 3.5)
        _kitsune_head(p, c, hx, hy, blink, 0.65, True, ear_sway=ear_sw)
        _kitsune_orb(p, c, hand.x() + 2.8, hand.y() - 0.8 + 0.45 * math.sin(t * 5.0), 1.65, t * 2.4)
        _sparkle(p, hand.x() + 1.2, hand.y() - 3.0, 0.85, "#ffffff", "#ffd95e")
        return

    if pose == "bow":  # graceful shrine bow with sleeves tucked politely
        bob = 0.18 * math.sin(t * 3.0)
        hx, hy = 16.6, 11.4 + bob
        top, hem, legs_top = hy + 4.25, 20.1, 19.6
        _kitsune_tail(p, c, hx - 2.8, top + 3.2, t, pose, True)
        _kitsune_hair_back(p, c, hx, hy, -0.5 + 0.3 * math.sin(t * 2.5), 22.6)
        _kitsune_legs(p, c, hx, legs_top, None, 0.0)
        p.save()
        p.translate(hx, 21.0)
        p.rotate(10.0)
        p.translate(-hx, -21.0)
        _kitsune_shrine_outfit(p, c, hx, top, hem, flare=0.55)
        _kitsune_sleeve(p, c, hx - 1.9, top + 0.6, 26.0, 2.8)
        _kitsune_sleeve(p, c, hx + 1.9, top + 0.6, -26.0, 2.8)
        _kitsune_head(p, c, hx, hy, blink, look, True, ear_sway=ear_sw * 0.4)
        p.restore()
        return

    hx, hy = 16.4, 10.6
    top, hem, legs_top = hy + 4.3, 19.9, 19.4

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.48 if run else 0.28) * abs(math.sin(phase))
        swing = (38.0 if run else 20.0) * math.sin(phase)
        sway = (-2.8 if run else -1.0) - 0.4 * math.sin(phase * 2.0)
        if run:
            p.save()
            p.translate(16.4, 24.0)
            p.rotate(8.5)
            p.translate(-16.4, -24.0)
        _kitsune_tail(p, c, hx - 2.6, top + 3.4 - bob, t, pose, happy or run)
        _kitsune_hair_back(p, c, hx, hy - bob, sway, 21.4 if run else 22.5)
        _kitsune_sleeve(p, c, hx - 2.0, top + 0.6 - bob, -20.0 - swing, 3.1)
        _kitsune_legs(p, c, hx, legs_top - bob, phase, 1.45 if run else 0.90)
        _kitsune_shrine_outfit(p, c, hx, top - bob, hem - bob, flare=1.05 if run else 0.35)
        _kitsune_sleeve(p, c, hx + 2.0, top + 0.6 - bob, 20.0 + swing, 3.1)
        _kitsune_head(p, c, hx, hy - bob, blink, 0.35 if run else look, happy, ear_sway=ear_sw)
        if run:
            _sparkle(p, hx - 8.4, hy + 4.4, 0.85, "#ffffff", "#54c9ff")
            p.restore()
        return

    if pose == "hop":  # mystical light-footed hop with wide sleeves fluttering
        lift = 0.72 + 0.16 * math.sin(t * 8.0)
        sway = 0.55 * math.sin(t * 4.0)
        _kitsune_tail(p, c, hx - 2.6, top + 3.2 - lift, t, pose, True)
        _kitsune_hair_back(p, c, hx, hy - lift, sway, 21.8)
        _kitsune_sleeve(p, c, hx - 2.0, top + 0.6 - lift, -124.0, 3.2)
        _kitsune_legs(p, c, hx, legs_top - lift, None, 0.0, lift=lift * 0.85)
        _kitsune_shrine_outfit(p, c, hx, top - lift, hem - lift, flare=0.85)
        _kitsune_sleeve(p, c, hx + 2.0, top + 0.6 - lift, 124.0, 3.2)
        _kitsune_head(p, c, hx, hy - lift, False, 0.0, True, ear_sway=0.6)
        _sparkle(p, hx + 7.6, hy - 3.6, 0.98, "#ffffff", "#54c9ff")
        _sparkle(p, hx - 7.8, hy - 2.6, 0.85, "#ffffff", "#ffd95e")
        return

    if pose == "happy":  # joyful shrine dance cheer
        bounce = 0.42 * abs(math.sin(t * 7.0))
        tilt = 4.0 * math.sin(t * 7.0)
        wave = 16.0 * math.sin(t * 10.0)
        p.save()
        p.translate(hx, 23.6)
        p.rotate(tilt)
        p.translate(-hx, -23.6)
        _kitsune_tail(p, c, hx - 2.6, top + 3.2 - bounce, t, pose, True)
        _kitsune_hair_back(p, c, hx, hy - bounce, 0.7 * math.sin(t * 7.0), 22.0)
        _kitsune_sleeve(p, c, hx - 2.0, top + 0.6 - bounce, -116.0 + wave, 3.2)
        _kitsune_legs(p, c, hx, legs_top - bounce, None, 0.0, lift=0.2)
        _kitsune_shrine_outfit(p, c, hx, top - bounce, hem - bounce, flare=0.55)
        _kitsune_sleeve(p, c, hx + 2.0, top + 0.6 - bounce, 116.0 - wave, 3.2)
        _kitsune_head(p, c, hx, hy - bounce, False, look, True, ear_sway=ear_sw)
        p.restore()
        return

    # sit (serene shrine stance, twin fox tails gently swaying)
    sway = 0.42 * math.sin(t * 1.8)
    _kitsune_tail(p, c, hx - 2.6, top + 3.4, t, pose, happy)
    _kitsune_hair_back(p, c, hx, hy, sway, 22.5)
    _kitsune_sleeve(p, c, hx - 2.0, top + 0.6, -24.0, 3.0)
    _kitsune_legs(p, c, hx, legs_top, None, 0.0)
    _kitsune_shrine_outfit(p, c, hx, top, hem, flare=0.25)
    _kitsune_sleeve(p, c, hx + 2.0, top + 0.6, 26.0 + 4.0 * math.sin(t * 1.6), 3.0)
    _kitsune_head(p, c, hx, hy, blink, look, happy, ear_sway=ear_sw)


# ============================================================================================== 3. MINI KHUBAIB
def _khubaib_ruler(p: QtGui.QPainter, c: dict, x: float, y: float, angle: float, length: float = 5.4) -> None:
    """Mini silver PostTerra architectural scale ruler held by Mini Khubaib."""
    p.save()
    p.translate(x, y)
    p.rotate(angle)
    ruler = _rrect(-0.62, -0.4, 1.24, length, 0.25)
    _fill(p, ruler, c["ruler"], c["outline"], 0.36)
    p.setPen(_pen(c["ruler_tick"], 0.28))
    for k in range(1, 5):
        ty = k * (length / 5.2)
        tw = 0.55 if k % 2 == 0 else 0.35
        p.drawLine(QPointF(-0.55, ty), QPointF(-0.55 + tw, ty))
    p.restore()


def _khubaib_legs(p: QtGui.QPainter, c: dict, cx: float, top: float, phase: float | None, swing: float,
                  lift: float = 0.0) -> None:
    """Khaki chinos and slate-blue trainers with crisp white soles."""
    for k, x in enumerate((cx - 1.65, cx + 0.35)):
        dx = 0.0 if phase is None else swing * math.sin(phase + (math.pi if k else 0.0))
        step_lift = 0.0 if phase is None else max(0.0, -math.cos(phase + (math.pi if k else 0.0))) * 0.55
        bx = x + dx
        bot = 23.6 - lift - step_lift
        # Khaki chino trouser leg
        leg = _rrect(bx, top, 1.55, max(1.0, bot - top - 0.75), 0.35)
        _fill(p, leg, c["chino"], c["outline"], 0.46)
        # Subtle inner trouser shade
        p.setPen(_pen(c["chino_shade"], 0.35))
        p.drawLine(QPointF(bx + 0.35, top + 0.4), QPointF(bx + 0.35, bot - 1.0))
        # Slate trainer with white sole
        shoe = QtGui.QPainterPath(QPointF(bx - 0.1, bot - 0.95))
        shoe.lineTo(QPointF(bx + 1.55, bot - 0.95))
        shoe.quadTo(QPointF(bx + 2.35, bot - 0.65), QPointF(bx + 2.25, bot))
        shoe.lineTo(QPointF(bx - 0.05, bot))
        shoe.closeSubpath()
        _fill(p, shoe, c["shoe"], c["outline"], 0.44)
        p.setPen(_pen(c["sole"], 0.46))
        p.drawLine(QPointF(bx + 0.05, bot - 0.08), QPointF(bx + 2.15, bot - 0.08))


def _khubaib_arm(p: QtGui.QPainter, c: dict, sx: float, sy: float, angle: float, length: float = 3.2,
                 thumbs_up: bool = False) -> QPointF:
    """Short navy PostTerra polo sleeve + warm peach chibi arm."""
    a = math.radians(angle)
    ux, uy = math.sin(a), math.cos(a)
    nx, ny = -uy, ux
    end = QPointF(sx + length * ux, sy + length * uy)
    elbow = QPointF(sx + length * 0.42 * ux, sy + length * 0.42 * uy)

    forearm = QtGui.QPainterPath(elbow)
    forearm.lineTo(end)
    _stroke(p, forearm, c["skin"], 1.15, c["outline"], 0.40)

    sleeve = _poly(
        (sx + nx * 0.78, sy + ny * 0.78),
        (elbow.x() + nx * 0.80, elbow.y() + ny * 0.80),
        (elbow.x() - nx * 0.80, elbow.y() - ny * 0.80),
        (sx - nx * 0.78, sy - ny * 0.78),
    )
    _fill(p, sleeve, c["polo"], c["outline"], 0.44)
    # Teal cuff trim on sleeve
    p.setPen(_pen(c["teal"], 0.34))
    p.drawLine(QPointF(elbow.x() + nx * 0.68, elbow.y() + ny * 0.68),
               QPointF(elbow.x() - nx * 0.68, elbow.y() - ny * 0.68))

    _fill(p, _ellipse(end.x(), end.y(), 0.60, 0.56), c["skin"], c["outline"], 0.38)
    if thumbs_up:
        thumb = QtGui.QPainterPath(QPointF(end.x() + 0.1, end.y() - 0.25))
        thumb.lineTo(QPointF(end.x() + 0.15, end.y() - 1.15))
        _stroke(p, thumb, c["skin"], 0.52, c["outline"], 0.30)
    return end


def _khubaib_torso(p: QtGui.QPainter, c: dict, cx: float, top: float, hem: float) -> None:
    """Signature PostTerra navy-and-teal polo shirt with collar, buttons, isometric cube badge, and brown belt."""
    grad = QtGui.QLinearGradient(QPointF(cx - 2.6, top), QPointF(cx + 2.6, hem))
    grad.setColorAt(0.0, QtGui.QColor(c["polo_shade"]))
    grad.setColorAt(0.35, QtGui.QColor(c["polo"]))
    grad.setColorAt(1.0, QtGui.QColor("#314987"))

    shirt = QtGui.QPainterPath(QPointF(cx - 2.35, top))
    shirt.lineTo(QPointF(cx + 2.35, top))
    shirt.quadTo(QPointF(cx + 2.55, (top + hem) * 0.5), QPointF(cx + 2.35, hem))
    shirt.lineTo(QPointF(cx - 2.35, hem))
    shirt.quadTo(QPointF(cx - 2.55, (top + hem) * 0.5), QPointF(cx - 2.35, top))
    shirt.closeSubpath()
    _fill(p, shirt, grad, c["outline"], 0.48)

    # Polo collar with teal accent edge
    col_l = _poly((cx - 1.65, top - 0.12), (cx - 0.05, top + 0.95), (cx - 1.15, top + 1.25))
    col_r = _poly((cx + 1.65, top - 0.12), (cx + 0.05, top + 0.95), (cx + 1.15, top + 1.25))
    _fill(p, col_l, c["polo_shade"], c["teal"], 0.32)
    _fill(p, col_r, c["polo_shade"], c["teal"], 0.32)

    # Two crisp white polo buttons
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor("#ffffff"))
    p.drawEllipse(QPointF(cx, top + 1.38), 0.22, 0.22)
    p.drawEllipse(QPointF(cx, top + 2.08), 0.22, 0.22)

    # Signature mini PostTerra teal/white cube logo on chest
    lx, ly = cx + 1.25, top + 1.55
    cube = _poly((lx, ly - 0.52), (lx + 0.48, ly - 0.22), (lx + 0.48, ly + 0.32),
                 (lx, ly + 0.56), (lx - 0.48, ly + 0.32), (lx - 0.48, ly - 0.22))
    _fill(p, cube, c["teal"], "#ffffff", 0.24)
    p.setPen(_pen(c["teal_hi"], 0.22))
    p.drawLine(QPointF(lx, ly), QPointF(lx, ly + 0.5))

    # Brown belt & silver buckle at hem
    _fill(p, _rrect(cx - 2.35, hem - 0.62, 4.7, 0.72, 0.16), c["belt"], c["ink"], 0.32)
    _fill(p, _rrect(cx - 0.42, hem - 0.58, 0.88, 0.64, 0.12), c["buckle"], c["ink"], 0.26)


def _khubaib_head(p: QtGui.QPainter, c: dict, hx: float, hy: float, blink: bool, look: float,
                  happy: bool, closed: bool = False) -> None:
    # Cute little ears peeking at the sides of his head
    _fill(p, _ellipse(hx - 4.95, hy + 1.0, 0.75, 0.92), c["skin"], c["outline"], 0.44)
    _fill(p, _ellipse(hx + 4.95, hy + 1.0, 0.75, 0.92), c["skin"], c["outline"], 0.44)

    # Rounded friendly chibi face
    face = _chibi_face_path(hx, hy)
    fgrad = QtGui.QLinearGradient(QPointF(hx, hy - 3.4), QPointF(hx, hy + 4.8))
    fgrad.setColorAt(0.0, QtGui.QColor(c["skin_shade"]))
    fgrad.setColorAt(0.24, QtGui.QColor(c["skin"]))
    fgrad.setColorAt(1.0, QtGui.QColor("#fad2b3"))
    _fill(p, face, fgrad, c["face_outline"], 0.50)

    # Warm cheeks
    _fill(p, _ellipse(hx - 2.85, hy + 2.45, 0.85, 0.40), _alpha(c["blush"], 130 if happy else 75), None)
    _fill(p, _ellipse(hx + 3.15, hy + 2.45, 0.85, 0.40), _alpha(c["blush"], 130 if happy else 75), None)

    # Friendly expressive eyes behind his glasses
    elx, erx, ey = hx - 1.65, hx + 2.05, hy + 1.05
    if closed:
        p.setPen(_pen(c["eye"], 0.56))
        p.setBrush(Qt.NoBrush)
        for ex in (elx, erx):
            arc = QtGui.QPainterPath(QPointF(ex - 0.9, ey + 0.05))
            arc.quadTo(QPointF(ex, ey + 0.75), QPointF(ex + 0.9, ey + 0.05))
            p.drawPath(arc)
    elif blink:
        p.setPen(_pen(c["eye"], 0.58))
        for ex in (elx, erx):
            p.drawLine(QPointF(ex - 0.9, ey + 0.08), QPointF(ex + 0.9, ey + 0.08))
    elif happy:
        p.setPen(_pen(c["eye"], 0.62))
        p.setBrush(Qt.NoBrush)
        for ex in (elx, erx):
            arc = QtGui.QPainterPath(QPointF(ex - 0.95, ey + 0.25))
            arc.quadTo(QPointF(ex, ey - 0.75), QPointF(ex + 0.95, ey + 0.25))
            p.drawPath(arc)
    else:
        dx = 0.38 * look
        p.setPen(Qt.NoPen)
        for ex in (elx, erx):
            p.setBrush(QtGui.QColor(c["eye"]))
            p.drawEllipse(QPointF(ex + dx, ey), 0.78, 0.88)
            p.setBrush(QtGui.QColor(255, 255, 255, 225))
            p.drawEllipse(QPointF(ex + dx + 0.25, ey - 0.30), 0.26, 0.26)

    # Signature Khubaib rectangular dark-rimmed glasses!
    for gx in (elx, erx):
        lens = _rrect(gx - 1.48, ey - 1.15, 2.96, 2.22, 0.45)
        _fill(p, lens, _alpha(c["lens"], 62), c["frame"], 0.48)
        p.setPen(_pen("#ffffff", 0.30))
        p.drawLine(QPointF(gx - 0.95, ey - 0.62), QPointF(gx - 0.35, ey - 0.15))
    # Bridge & side temple arms
    p.setPen(_pen(c["frame"], 0.48))
    p.drawLine(QPointF(elx + 1.48, ey - 0.15), QPointF(erx - 1.48, ey - 0.15))
    p.drawLine(QPointF(elx - 1.48, ey - 0.25), QPointF(hx - 4.7, ey - 0.25))
    p.drawLine(QPointF(erx + 1.48, ey - 0.25), QPointF(hx + 4.7, ey - 0.25))

    # Friendly eyebrows
    p.setPen(_pen(c["hair"], 0.44))
    p.drawLine(QPointF(elx - 0.9, ey - 1.65), QPointF(elx + 0.8, ey - 1.75))
    p.drawLine(QPointF(erx - 0.8, ey - 1.75), QPointF(erx + 0.9, ey - 1.65))

    # Warm friendly smile (matching khubaib.png's bright open smile)
    mx, my = hx + 0.20, hy + 3.25
    if closed:
        p.setPen(_pen(c["mouth"], 0.44))
        p.drawLine(QPointF(mx - 0.55, my + 0.15), QPointF(mx + 0.55, my + 0.15))
    else:
        smile = QtGui.QPainterPath(QPointF(mx - 1.15, my - 0.08))
        smile.quadTo(QPointF(mx, my + (1.25 if happy else 0.92)), QPointF(mx + 1.15, my - 0.08))
        smile.closeSubpath()
        _fill(p, smile, "#ffffff" if not happy else c["mouth_fill"], c["mouth"], 0.36)

    # Signature dark navy-black side-parted wavy hair (matching khubaib.png!)
    hair = QtGui.QPainterPath(QPointF(hx - 5.1, hy + 0.4))
    hair.cubicTo(QPointF(hx - 5.9, hy - 3.6), QPointF(hx - 2.6, hy - 6.3), QPointF(hx + 0.5, hy - 6.2))
    hair.cubicTo(QPointF(hx + 3.8, hy - 6.1), QPointF(hx + 5.8, hy - 3.4), QPointF(hx + 5.2, hy + 0.4))
    hair.lineTo(QPointF(hx + 4.55, hy + 0.5))
    hair.quadTo(QPointF(hx + 4.4, hy - 1.7), QPointF(hx + 3.2, hy - 2.2))
    hair.quadTo(QPointF(hx + 1.3, hy - 1.1), QPointF(hx - 0.9, hy - 1.6))
    hair.quadTo(QPointF(hx - 2.3, hy - 2.1), QPointF(hx - 3.2, hy - 0.9))
    hair.quadTo(QPointF(hx - 4.3, hy - 1.6), QPointF(hx - 4.5, hy + 0.5))
    hair.closeSubpath()
    _fill(p, hair, c["hair"], c["outline"], 0.50)

    # Layered navy hair shine streak (just like khubaib.png's sweeping highlight)
    p.setPen(_pen(c["hair_hi"], 0.62))
    p.setBrush(Qt.NoBrush)
    streak = QtGui.QPainterPath(QPointF(hx - 3.4, hy - 3.3))
    streak.quadTo(QPointF(hx - 0.2, hy - 5.1), QPointF(hx + 3.1, hy - 3.6))
    p.drawPath(streak)


def _khubaib(p: QtGui.QPainter, pose: str, t: float, blink: bool, look: float, happy: bool, dark: bool) -> None:
    c = dict(KHUBAIB,
             outline=KHUBAIB["line_dark"] if dark else KHUBAIB["line"],
             face_outline=KHUBAIB["face_line_dark"] if dark else KHUBAIB["line"])

    if pose == "sleep":  # cozy coffee-break seated nap
        nod = 0.24 * math.sin(t * 1.6)
        hx, hy = 16.0, 12.6 + nod
        cx, top = hx, hy + 4.3
        # Tucked khaki legs & trainers seated on ground
        _fill(p, _ellipse(cx - 2.2, 23.0, 1.5, 0.85), c["shoe"], c["outline"], 0.44)
        _fill(p, _ellipse(cx + 2.4, 23.0, 1.5, 0.85), c["shoe"], c["outline"], 0.44)
        _fill(p, _rrect(cx - 2.6, top + 2.8, 5.2, 2.5, 0.9), c["chino"], c["outline"], 0.46)
        _khubaib_torso(p, c, cx, top, top + 3.6)
        _khubaib_arm(p, c, cx - 2.1, top + 0.65, 34.0, 2.7)
        _khubaib_arm(p, c, cx + 2.1, top + 0.65, -26.0, 2.7)
        p.save()
        p.translate(hx, hy + 3.8)
        p.rotate(9.0 + 1.2 * math.sin(t * 1.6))
        p.translate(-hx, -(hy + 3.8))
        _khubaib_head(p, c, hx, hy, False, 0.0, False, closed=True)
        p.restore()
        return

    if pose == "play":  # measuring with his silver PostTerra ruler!
        bob = 0.22 * math.sin(t * 6.0)
        hx, hy = 15.2, 10.6 + bob
        top, hem, legs_top = hy + 4.3, 19.6, 19.2
        _khubaib_arm(p, c, hx - 2.2, top + 0.65, -24.0, 3.0)
        _khubaib_legs(p, c, hx, legs_top, None, 0.0)
        _khubaib_torso(p, c, hx, top, hem)
        hand = _khubaib_arm(p, c, hx + 2.2, top + 0.65, 76.0 + 10.0 * math.sin(t * 6.0), 3.3)
        _khubaib_ruler(p, c, hand.x() + 0.2, hand.y() - 0.1, -68.0 + 8.0 * math.sin(t * 6.0), 5.8)
        _khubaib_head(p, c, hx, hy, blink, 0.65, True)
        _sparkle(p, hand.x() + 4.8, hand.y() - 2.2, 0.85, "#ffffff", "#26b8c9")
        return

    if pose == "bow":  # polite architect greeting bow
        bob = 0.18 * math.sin(t * 3.0)
        hx, hy = 16.4, 11.2 + bob
        top, hem, legs_top = hy + 4.25, 19.8, 19.4
        _khubaib_legs(p, c, hx, legs_top, None, 0.0)
        p.save()
        p.translate(hx, 20.8)
        p.rotate(11.0)
        p.translate(-hx, -20.8)
        _khubaib_torso(p, c, hx, top, hem)
        _khubaib_arm(p, c, hx - 2.2, top + 0.65, 22.0, 2.9)
        _khubaib_arm(p, c, hx + 2.2, top + 0.65, -22.0, 2.9)
        _khubaib_head(p, c, hx, hy, blink, look, True)
        p.restore()
        return

    hx, hy = 16.0, 10.2
    top, hem, legs_top = hy + 4.3, 19.5, 19.1

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.48 if run else 0.28) * abs(math.sin(phase))
        swing = (38.0 if run else 22.0) * math.sin(phase)
        if run:
            p.save()
            p.translate(16.0, 24.0)
            p.rotate(8.5)
            p.translate(-16.0, -24.0)
        _khubaib_arm(p, c, hx - 2.2, top + 0.65 - bob, -20.0 - swing, 3.1)
        _khubaib_legs(p, c, hx, legs_top - bob, phase, 1.45 if run else 0.90)
        _khubaib_torso(p, c, hx, top - bob, hem - bob)
        hand = _khubaib_arm(p, c, hx + 2.2, top + 0.65 - bob, 20.0 + swing, 3.1)
        if not run:
            _khubaib_ruler(p, c, hand.x(), hand.y(), -12.0 - swing * 0.4, 4.4)
        _khubaib_head(p, c, hx, hy - bob, blink, 0.35 if run else look, happy)
        if run:
            p.restore()
        return

    if pose == "hop":  # cheerful celebratory hop
        lift = 0.72 + 0.16 * math.sin(t * 8.0)
        _khubaib_arm(p, c, hx - 2.2, top + 0.65 - lift, -128.0, 3.2)
        _khubaib_legs(p, c, hx, legs_top - lift, None, 0.0, lift=lift * 0.85)
        _khubaib_torso(p, c, hx, top - lift, hem - lift)
        _khubaib_arm(p, c, hx + 2.2, top + 0.65 - lift, 128.0, 3.2, thumbs_up=True)
        _khubaib_head(p, c, hx, hy - lift, False, 0.0, True)
        _sparkle(p, hx + 7.2, hy - 3.8, 0.95, "#ffffff", "#26b8c9")
        return

    if pose == "happy":  # cheerful thumbs-up wave!
        bounce = 0.42 * abs(math.sin(t * 7.0))
        tilt = 3.8 * math.sin(t * 7.0)
        wave = 18.0 * math.sin(t * 10.0)
        p.save()
        p.translate(hx, 23.6)
        p.rotate(tilt)
        p.translate(-hx, -23.6)
        _khubaib_arm(p, c, hx - 2.2, top + 0.65 - bounce, -32.0, 3.0)
        _khubaib_legs(p, c, hx, legs_top - bounce, None, 0.0, lift=0.2)
        _khubaib_torso(p, c, hx, top - bounce, hem - bounce)
        _khubaib_arm(p, c, hx + 2.2, top + 0.65 - bounce, 126.0 - wave, 3.3, thumbs_up=True)
        _khubaib_head(p, c, hx, hy - bounce, False, look, True)
        p.restore()
        return

    # sit (iconic friendly Khubaib stance: left hand by pocket, right hand holding his silver ruler)
    sway = 3.5 * math.sin(t * 1.8)
    _khubaib_arm(p, c, hx - 2.2, top + 0.65, -14.0, 3.0)
    _khubaib_legs(p, c, hx, legs_top, None, 0.0)
    _khubaib_torso(p, c, hx, top, hem)
    hand = _khubaib_arm(p, c, hx + 2.2, top + 0.65, 18.0 + sway, 3.0)
    _khubaib_ruler(p, c, hand.x() + 0.1, hand.y() - 0.2, -6.0 - sway * 0.5, 4.8)
    _khubaib_head(p, c, hx, hy, blink, look, happy)


# ============================================================================================== public contract
def paint_body(p: QtGui.QPainter, kind: str, pose: str, t: float, blink: bool,
               look: float, dark: bool, happy: bool) -> None:
    """Draw the chibi pet body in the 32 x 24 unit box (standing on y = 24.0, facing right +x)."""
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        if kind == "kitsune":
            _kitsune(p, pose, t, blink, look, happy, dark)
        elif kind == "khubaib":
            _khubaib(p, pose, t, blink, look, happy, dark)
        else:
            _neko(p, pose, t, blink, look, happy, dark)
    finally:
        p.restore()


def head_anchor(
    kind: str,
    pose: str,
    t: float,
) -> tuple[float, float, float, float, tuple[float, float], tuple[float, float] | None]:
    """Return (cx, cy, tilt_deg, scale, eye_l, eye_r) in 32 x 24 units for hats & shades."""
    if kind == "neko":
        if pose == "sleep":
            nod = 0.24 * math.sin(t * 1.6)
            hx, hy = 16.4, 12.6 + nod
            tilt = 8.5 + 1.1 * math.sin(t * 1.6)
            cx, cy = _rot_pt(hx, hy - 4.7, hx, hy + 3.8, tilt)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, hy + 3.8, tilt)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, hy + 3.8, tilt)
            return (cx, cy, tilt, 0.90, e1, e2)
        if pose == "play":
            hx, hy = 15.6, 11.2 + 0.25 * math.sin(t * 8.0)
            cx, cy = _rot_pt(hx, hy - 4.7, hx, hy + 3.6, 6.0)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, hy + 3.6, 6.0)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, hy + 3.6, 6.0)
            return (cx, cy, 6.0, 0.92, e1, e2)
        if pose == "bow":
            hx, hy = 16.6, 11.5 + 0.2 * math.sin(t * 3.5)
            cx, cy = _rot_pt(hx, hy - 4.7, hx, 21.0, 10.5)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, 21.0, 10.5)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, 21.0, 10.5)
            return (cx, cy, 10.5, 0.92, e1, e2)
        if pose in ("walk", "run"):
            run = pose == "run"
            phase = t * (17.0 if run else 9.0)
            bob = (0.48 if run else 0.28) * abs(math.sin(phase))
            hx, hy = 16.4, 10.6 - bob
            cx, cy = hx, hy - 4.7
            e1, e2 = (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05)
            tilt = 0.0
            if run:
                cx, cy = _rot_pt(cx, cy, 16.4, 24.0, 8.5)
                e1 = _rot_pt(e1[0], e1[1], 16.4, 24.0, 8.5)
                e2 = _rot_pt(e2[0], e2[1], 16.4, 24.0, 8.5)
                tilt = 8.5
            return (cx, cy, tilt, 0.92, e1, e2)
        if pose == "hop":
            lift = 0.72 + 0.18 * math.sin(t * 8.0)
            hx, hy = 16.4, 10.6 - lift
            return (hx, hy - 4.7, 0.0, 0.92, (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05))
        if pose == "happy":
            bounce = 0.42 * abs(math.sin(t * 7.0))
            tilt = 4.2 * math.sin(t * 7.0)
            hx, hy = 16.4, 10.6 - bounce
            cx, cy = _rot_pt(hx, hy - 4.7, hx, 23.6, tilt)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, 23.6, tilt)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, 23.6, tilt)
            return (cx, cy, tilt, 0.92, e1, e2)
        hx, hy = 16.4, 10.6
        return (hx, hy - 4.7, 0.0, 0.92, (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05))

    if kind == "kitsune":
        if pose == "sleep":
            nod = 0.24 * math.sin(t * 1.6)
            hx, hy = 16.4, 12.6 + nod
            tilt = 8.5 + 1.1 * math.sin(t * 1.6)
            cx, cy = _rot_pt(hx, hy - 4.7, hx, hy + 3.8, tilt)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, hy + 3.8, tilt)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, hy + 3.8, tilt)
            return (cx, cy, tilt, 0.90, e1, e2)
        if pose == "play":
            hx, hy = 15.0, 10.7 + 0.18 * math.sin(t * 4.5)
            return (hx, hy - 4.7, 0.0, 0.92, (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05))
        if pose == "bow":
            hx, hy = 16.6, 11.4 + 0.18 * math.sin(t * 3.0)
            cx, cy = _rot_pt(hx, hy - 4.7, hx, 21.0, 10.0)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, 21.0, 10.0)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, 21.0, 10.0)
            return (cx, cy, 10.0, 0.92, e1, e2)
        if pose in ("walk", "run"):
            run = pose == "run"
            phase = t * (17.0 if run else 9.0)
            bob = (0.48 if run else 0.28) * abs(math.sin(phase))
            hx, hy = 16.4, 10.6 - bob
            cx, cy = hx, hy - 4.7
            e1, e2 = (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05)
            tilt = 0.0
            if run:
                cx, cy = _rot_pt(cx, cy, 16.4, 24.0, 8.5)
                e1 = _rot_pt(e1[0], e1[1], 16.4, 24.0, 8.5)
                e2 = _rot_pt(e2[0], e2[1], 16.4, 24.0, 8.5)
                tilt = 8.5
            return (cx, cy, tilt, 0.92, e1, e2)
        if pose == "hop":
            lift = 0.72 + 0.16 * math.sin(t * 8.0)
            hx, hy = 16.4, 10.6 - lift
            return (hx, hy - 4.7, 0.0, 0.92, (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05))
        if pose == "happy":
            bounce = 0.42 * abs(math.sin(t * 7.0))
            tilt = 4.0 * math.sin(t * 7.0)
            hx, hy = 16.4, 10.6 - bounce
            cx, cy = _rot_pt(hx, hy - 4.7, hx, 23.6, tilt)
            e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, 23.6, tilt)
            e2 = _rot_pt(hx + 2.15, hy + 1.05, hx, 23.6, tilt)
            return (cx, cy, tilt, 0.92, e1, e2)
        hx, hy = 16.4, 10.6
        return (hx, hy - 4.7, 0.0, 0.92, (hx - 1.65, hy + 1.05), (hx + 2.15, hy + 1.05))

    # khubaib
    if pose == "sleep":
        nod = 0.24 * math.sin(t * 1.6)
        hx, hy = 16.0, 12.6 + nod
        tilt = 9.0 + 1.2 * math.sin(t * 1.6)
        cx, cy = _rot_pt(hx, hy - 5.2, hx, hy + 3.8, tilt)
        e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, hy + 3.8, tilt)
        e2 = _rot_pt(hx + 2.05, hy + 1.05, hx, hy + 3.8, tilt)
        return (cx, cy, tilt, 0.94, e1, e2)
    if pose == "play":
        hx, hy = 15.2, 10.6 + 0.22 * math.sin(t * 6.0)
        return (hx, hy - 5.2, 0.0, 0.95, (hx - 1.65, hy + 1.05), (hx + 2.05, hy + 1.05))
    if pose == "bow":
        hx, hy = 16.4, 11.2 + 0.18 * math.sin(t * 3.0)
        cx, cy = _rot_pt(hx, hy - 5.2, hx, 20.8, 11.0)
        e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, 20.8, 11.0)
        e2 = _rot_pt(hx + 2.05, hy + 1.05, hx, 20.8, 11.0)
        return (cx, cy, 11.0, 0.95, e1, e2)
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.48 if run else 0.28) * abs(math.sin(phase))
        hx, hy = 16.0, 10.2 - bob
        cx, cy = hx, hy - 5.2
        e1, e2 = (hx - 1.65, hy + 1.05), (hx + 2.05, hy + 1.05)
        tilt = 0.0
        if run:
            cx, cy = _rot_pt(cx, cy, 16.0, 24.0, 8.5)
            e1 = _rot_pt(e1[0], e1[1], 16.0, 24.0, 8.5)
            e2 = _rot_pt(e2[0], e2[1], 16.0, 24.0, 8.5)
            tilt = 8.5
        return (cx, cy, tilt, 0.95, e1, e2)
    if pose == "hop":
        lift = 0.72 + 0.16 * math.sin(t * 8.0)
        hx, hy = 16.0, 10.2 - lift
        return (hx, hy - 5.2, 0.0, 0.95, (hx - 1.65, hy + 1.05), (hx + 2.05, hy + 1.05))
    if pose == "happy":
        bounce = 0.42 * abs(math.sin(t * 7.0))
        tilt = 3.8 * math.sin(t * 7.0)
        hx, hy = 16.0, 10.2 - bounce
        cx, cy = _rot_pt(hx, hy - 5.2, hx, 23.6, tilt)
        e1 = _rot_pt(hx - 1.65, hy + 1.05, hx, 23.6, tilt)
        e2 = _rot_pt(hx + 2.05, hy + 1.05, hx, 23.6, tilt)
        return (cx, cy, tilt, 0.95, e1, e2)
    hx, hy = 16.0, 10.2
    return (hx, hy - 5.2, 0.0, 0.95, (hx - 1.65, hy + 1.05), (hx + 2.05, hy + 1.05))


def trick_transform(
    p: QtGui.QPainter,
    kind: str,
    u: float,
) -> tuple[str, list[tuple[float, float, float, str]]]:
    """Apply painter transform for signature trick at progress u in [0, 1]; return (draw_pose, extra_sparkles)."""
    u = max(0.0, min(1.0, float(u)))

    if kind == "neko":
        # Cute wink & peace-sign hop!
        if u < 0.18:
            f = u / 0.18
            sq = 1.0 - 0.10 * math.sin(math.pi * f)
            p.translate(16.4, 23.8)
            p.scale(1.0 / sq, sq)
            p.translate(-16.4, -23.8)
            draw_pose = "sit"
        elif u < 0.78:
            f = (u - 0.18) / 0.60
            lift = math.sin(math.pi * f) * 3.6
            tilt = 8.5 * math.sin(2.0 * math.pi * f)
            p.translate(16.4, 23.6 - lift)
            p.rotate(tilt)
            p.translate(-16.4, -23.6)
            draw_pose = "hop"
        else:
            f = (u - 0.78) / 0.22
            sq = 1.0 - 0.07 * math.sin(math.pi * f)
            p.translate(16.4, 23.8)
            p.scale(1.0 / sq, sq)
            p.translate(-16.4, -23.8)
            draw_pose = "happy"
        return draw_pose, [
            (25.8, 5.2, 1.35, "#ffd452"),
            (6.8, 6.2, 1.15, "#ff8fab"),
        ]

    if kind == "kitsune":
        # Graceful magic sparkle spin!
        if u < 0.68:
            f = u / 0.68
            sx = math.cos(2.0 * math.pi * f)
            if abs(sx) < 0.18:
                sx = math.copysign(0.18, sx if sx != 0.0 else 1.0)
            lift = math.sin(math.pi * f) * 2.6
            p.translate(16.4, 23.6 - lift)
            p.scale(sx, 1.0)
            p.translate(-16.4, -23.6)
            draw_pose = "hop" if 0.22 < f < 0.78 else "sit"
        else:
            f = (u - 0.68) / 0.32
            sway = 5.0 * math.sin(f * math.pi * 2.0)
            p.translate(16.4, 23.6)
            p.rotate(sway)
            p.translate(-16.4, -23.6)
            draw_pose = "play"
        return draw_pose, [
            (6.4, 4.8, 1.35, "#54c9ff"),
            (26.2, 4.4, 1.30, "#f5c242"),
        ]

    # khubaib: cheerful thumbs-up wave!
    lift = math.sin(math.pi * u) * 2.1
    tilt = -5.5 * math.sin(2.0 * math.pi * u)
    p.translate(16.0, 23.6 - lift)
    p.rotate(tilt)
    p.translate(-16.0, -23.6)
    draw_pose = "happy" if u >= 0.15 else "hop"
    return draw_pose, [
        (26.0, 5.0, 1.35, "#26b8c9"),
        (7.0, 6.5, 1.10, "#ffd23f"),
    ]


def paint_trick_overlay(p: QtGui.QPainter, kind: str, u: float, dark: bool) -> None:
    """Foreground trick FX in 32 x 24 unit space."""
    u = max(0.0, min(1.0, float(u)))
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pulse = 0.55 + 0.45 * math.sin(u * math.pi)
        ink = "#f4c2d7" if dark else "#3b2030"

        if kind == "neko":
            # Sparkling golden wink star + cute foreground peace-sign V + floating pink hearts
            sx, sy = 21.8 + 1.2 * math.sin(u * math.pi), 8.2 - 1.4 * u
            _sparkle(p, sx, sy, 1.85 * pulse, "#ffffff", "#ffd452")
            _mini_heart(p, 7.6 - 0.8 * u, 7.6 - 2.4 * u, 1.45 * pulse, "#ff6b96", 225)
            _mini_heart(p, 26.2 + 0.5 * u, 10.6 - 2.2 * u, 1.15 * pulse, "#ff8fab", 210)
            # Cute floating peace-sign badge near raised hand
            vx, vy = 24.4, 13.8 - 1.8 * math.sin(u * math.pi)
            _fill(p, _ellipse(vx, vy, 2.0, 2.0), _alpha("#fff6fa", 225), ink, 0.36)
            p.setPen(_pen("#ee4574", 0.56))
            p.drawLine(QPointF(vx - 0.25, vy + 0.85), QPointF(vx - 0.85, vy - 0.90))
            p.drawLine(QPointF(vx + 0.15, vy + 0.85), QPointF(vx + 0.85, vy - 0.90))
            return

        if kind == "kitsune":
            # Orbiting blue-gold kitsunebi wisps + swirling sakura/shrine petals
            for k in range(5):
                ang = u * math.pi * 2.5 + k * (2.0 * math.pi / 5.0)
                ox = 16.4 + 9.2 * math.cos(ang)
                oy = 12.2 + 4.8 * math.sin(ang) - 1.2 * u
                col = "#54c9ff" if k % 2 == 0 else "#f5c242"
                _sparkle(p, ox, oy, (1.15 + 0.45 * math.sin(ang + u * 4.0)) * pulse, "#ffffff", col)
            # Drifting crimson shrine petals
            for k in range(3):
                px = 9.0 + k * 7.2 + math.sin(u * 6.0 + k) * 1.4
                py = 4.2 + ((u * 14.0 + k * 4.5) % 14.0)
                p.save()
                p.translate(px, py)
                p.rotate(u * 160.0 + k * 55.0)
                petal = _ellipse(0.0, 0.0, 1.05, 0.52)
                _fill(p, petal, _alpha("#f24c5c" if not dark else "#ff7a8a", 215), None)
                p.restore()
            return

        # khubaib: cheerful thumbs-up badge + PostTerra teal/gold sparkles!
        bx, by = 24.6, 10.6 - 1.6 * math.sin(u * math.pi)
        badge_bg = "#203358" if dark else "#ffffff"
        badge_edge = "#70e5f2" if dark else "#26b8c9"
        _fill(p, _ellipse(bx, by, 2.55, 2.55), _alpha(badge_bg, 236), badge_edge, 0.46)
        # Crisp mini golden thumbs-up icon inside badge
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor("#ffd23f"))
        p.drawRoundedRect(QtCore.QRectF(bx - 0.95, by - 0.15, 1.95, 1.35), 0.35, 0.35)
        thumb = QtGui.QPainterPath(QPointF(bx - 0.25, by - 0.10))
        thumb.quadTo(QPointF(bx - 0.25, by - 1.35), QPointF(bx + 0.35, by - 1.35))
        thumb.quadTo(QPointF(bx + 0.65, by - 1.35), QPointF(bx + 0.55, by - 0.10))
        thumb.closeSubpath()
        p.drawPath(thumb)
        p.setBrush(QtGui.QColor("#26b8c9"))
        p.drawRect(QtCore.QRectF(bx - 1.45, by - 0.05, 0.52, 1.20))
        # Cheerful waving sparkles
        _sparkle(p, bx + 2.5, by - 2.6, 1.25 * pulse, "#ffffff", "#26b8c9")
        _sparkle(p, 7.6, 8.2 - 1.5 * u, 1.15 * pulse, "#ffffff", "#ffd23f")
    finally:
        p.restore()


def paint_toy(p: QtGui.QPainter, kind: str, r: float, spin: float) -> None:
    """Draw the species-matched toy centered at (0, 0) with radius r and rotation spin (radians)."""
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        lw = max(0.75, r * 0.14)

        if kind == "neko":
            # Golden jingle bell with crimson ribbon bow & keyhole slit
            p.rotate(math.degrees(spin))
            # Top hanging ring
            p.setPen(_pen("#b3740e", max(0.75, r * 0.15)))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(0.0, -r * 0.92), r * 0.28, r * 0.24)

            # Glossy golden bell sphere
            grad = QtGui.QRadialGradient(QPointF(-r * 0.3, -r * 0.3), r * 1.2)
            grad.setColorAt(0.0, QtGui.QColor("#fff2a8"))
            grad.setColorAt(0.50, QtGui.QColor("#ffd24c"))
            grad.setColorAt(1.0, QtGui.QColor("#c98210"))
            _fill(p, _ellipse(0.0, 0.0, r * 0.88, r * 0.88), grad, "#7d4b06", lw)

            # Center equatorial ridge
            p.setPen(_pen("#b5700c", max(0.65, r * 0.11)))
            p.drawLine(QPointF(-r * 0.84, r * 0.06), QPointF(r * 0.84, r * 0.06))
            # Keyhole jingle slit on lower half
            p.setPen(_pen("#5c3405", max(0.7, r * 0.13)))
            p.drawLine(QPointF(-r * 0.36, r * 0.44), QPointF(r * 0.36, r * 0.44))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#5c3405"))
            p.drawEllipse(QPointF(0.0, r * 0.44), r * 0.17, r * 0.17)

            # Cute crimson ribbon bow at top
            bow_l = _poly((0.0, -r * 0.72), (-r * 0.58, -r * 1.05), (-r * 0.52, -r * 0.48))
            bow_r = _poly((0.0, -r * 0.72), (r * 0.58, -r * 1.05), (r * 0.52, -r * 0.48))
            _fill(p, bow_l, "#ee4574", "#7d1c39", max(0.55, lw * 0.75))
            _fill(p, bow_r, "#ee4574", "#7d1c39", max(0.55, lw * 0.75))
            # Specular shine
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 220))
            p.drawEllipse(QPointF(-r * 0.32, -r * 0.28), r * 0.20, r * 0.14)
            return

        if kind == "kitsune":
            # Glowing blue-gold spirit orb
            p.setPen(Qt.NoPen)
            p.setBrush(_alpha("#54c9ff", 95))
            p.drawEllipse(QPointF(0.0, 0.0), r * 1.08, r * 1.08)

            grad = QtGui.QRadialGradient(QPointF(-r * 0.25, -r * 0.25), r * 1.15)
            grad.setColorAt(0.0, QtGui.QColor("#f0fdff"))
            grad.setColorAt(0.48, QtGui.QColor("#59ccff"))
            grad.setColorAt(1.0, QtGui.QColor("#1c58c9"))
            _fill(p, _ellipse(0.0, 0.0, r * 0.84, r * 0.84), grad, "#153d91", lw)

            # Rotating golden spirit ring & star wisp
            p.rotate(math.degrees(spin))
            p.setPen(_pen("#ffd659", max(0.75, r * 0.14)))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(0.0, 0.0), r * 0.96, r * 0.42)
            # Inner golden swirl crescent
            p.setPen(_pen("#fff4bd", max(0.6, r * 0.10)))
            p.drawArc(QtCore.QRectF(-r * 0.55, -r * 0.55, r * 1.1, r * 1.1), 20 * 16, 130 * 16)
            _sparkle(p, r * 0.82, -r * 0.18, r * 0.32, "#ffffff", "#ffd659")
            return

        # khubaib: tiny yellow architectural cube / tape measure
        p.rotate(math.degrees(spin))
        # Metal tape hook tab sticking out to the right
        hook = _rrect(r * 0.65, r * 0.28, r * 0.48, r * 0.34, r * 0.10)
        _fill(p, hook, "#dde4ed", "#465466", max(0.6, lw * 0.8))
        # Rounded yellow tape-measure / architectural block casing
        casing = _rrect(-r * 0.86, -r * 0.82, r * 1.72, r * 1.64, r * 0.36)
        grad = QtGui.QLinearGradient(QPointF(-r, -r), QPointF(r, r))
        grad.setColorAt(0.0, QtGui.QColor("#ffe473"))
        grad.setColorAt(0.55, QtGui.QColor("#f5c224"))
        grad.setColorAt(1.0, QtGui.QColor("#cf9210"))
        _fill(p, casing, grad, "#593b08", lw)
        # Charcoal grip band along top-left corner
        grip = _rrect(-r * 0.86, -r * 0.82, r * 0.65, r * 1.05, r * 0.28)
        _fill(p, grip, "#2b3445", "#161b26", max(0.55, lw * 0.75))
        # Center PostTerra teal emblem disc
        _fill(p, _ellipse(r * 0.08, 0.0, r * 0.44, r * 0.44), "#26b8c9", "#193a5c", max(0.55, lw * 0.75))
        # Tiny white isometric cube mark inside disc
        cube = _poly((r * 0.08, -r * 0.24), (r * 0.28, -r * 0.10), (r * 0.28, r * 0.14),
                     (r * 0.08, r * 0.26), (-r * 0.12, r * 0.14), (-r * 0.12, -r * 0.10))
        _fill(p, cube, "#ffffff", None)
    finally:
        p.restore()


def paint_treat(p: QtGui.QPainter, kind: str, size: float, bite: float) -> None:
    """Draw the species-matched treat centered at (0, 0) with size and nibble progress bite (0..1, with crumbs)."""
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        b = max(0.0, min(1.0, float(bite)))
        rem = max(0.28, 1.0 - 0.65 * b)
        r = size * 0.5 * rem
        lw = max(0.75, size * 0.08)

        if kind == "neko":
            # Cute golden taiyaki fish pastry with waffle grid & red bean filling when nibbled
            body = QtGui.QPainterPath(QPointF(-r * 0.78, 0.0))
            body.cubicTo(QPointF(-r * 0.25, -r * 0.74), QPointF(r * 0.68, -r * 0.68), QPointF(r * 0.96, 0.0))
            body.cubicTo(QPointF(r * 0.68, r * 0.68), QPointF(-r * 0.25, r * 0.74), QPointF(-r * 0.78, 0.0))
            body.closeSubpath()
            tail = _poly((-r * 0.68, 0.0), (-r * 1.18, -r * 0.55), (-r * 1.04, 0.0), (-r * 1.18, r * 0.55))
            pgrad = QtGui.QLinearGradient(QPointF(0.0, -r * 0.7), QPointF(0.0, r * 0.7))
            pgrad.setColorAt(0.0, QtGui.QColor("#f7c874"))
            pgrad.setColorAt(0.55, QtGui.QColor("#e39b42"))
            pgrad.setColorAt(1.0, QtGui.QColor("#bd7222"))
            _fill(p, tail, "#d98c34", "#7a4412", lw)
            _fill(p, body, pgrad, "#7a4412", lw)
            # Waffle pattern lines
            p.setPen(_pen("#a65e1c", max(0.5, lw * 0.6)))
            for dx in (-0.25, 0.12):
                p.drawLine(QPointF(r * dx, -r * 0.34), QPointF(r * (dx + 0.24), r * 0.34))
                p.drawLine(QPointF(r * (dx + 0.24), -r * 0.34), QPointF(r * dx, r * 0.34))
            # Cute baked fish eye
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#693710"))
            p.drawEllipse(QPointF(r * 0.56, -r * 0.14), max(0.6, r * 0.12), max(0.6, r * 0.12))
            # Sweet red bean (anko) filling peeking out when bitten
            if b > 0.15:
                _fill(p, _ellipse(r * 0.74, 0.0, r * 0.26, r * 0.34), "#6e2236", "#451120", max(0.45, lw * 0.5))

        elif kind == "kitsune":
            # 3-color hanami dango skewer (sakura pink, snow white, matcha green)
            p.save()
            p.rotate(-34.0)
            # Bamboo skewer stick
            p.setPen(_pen("#8f6734", max(0.85, size * 0.085)))
            p.drawLine(QPointF(-r * 1.25, 0.0), QPointF(r * 1.10, 0.0))
            p.setPen(_pen("#d9b478", max(0.5, size * 0.045)))
            p.drawLine(QPointF(-r * 1.20, 0.0), QPointF(r * 1.05, 0.0))
            # Three plump dango mochi balls (top ones eaten first as bite progresses)
            dango = [
                (-r * 0.48, "#7ec968", "#3d7a2c"),  # matcha green (bottom)
                (r * 0.12, "#fffaf5", "#9c8f84"),   # snow white (middle)
                (r * 0.72, "#ff9eb8", "#a84462"),   # sakura pink (top)
            ]
            ball_r = r * 0.38
            count = 3 if b < 0.38 else (2 if b < 0.72 else 1)
            for idx in range(count):
                dx, col, edge = dango[idx]
                _fill(p, _ellipse(dx, 0.0, ball_r, ball_r), col, edge, max(0.6, lw * 0.8))
                p.setPen(Qt.NoPen)
                p.setBrush(QtGui.QColor(255, 255, 255, 200))
                p.drawEllipse(QPointF(dx - ball_r * 0.28, -ball_r * 0.28), ball_r * 0.24, ball_r * 0.18)
            p.restore()

        else:
            # khubaib: warm cup of coffee / teh tarik with tiny rising steam!
            # Curved mug handle on the right
            p.setPen(_pen("#52647a", max(0.95, r * 0.22)))
            p.setBrush(Qt.NoBrush)
            p.drawArc(QtCore.QRectF(r * 0.35, -r * 0.34, r * 0.72, r * 0.76), -90 * 16, 180 * 16)
            p.setPen(_pen("#fffaf2", max(0.55, r * 0.11)))
            p.drawArc(QtCore.QRectF(r * 0.35, -r * 0.34, r * 0.72, r * 0.76), -90 * 16, 180 * 16)

            # Ceramic mug body
            mug = QtGui.QPainterPath(QPointF(-r * 0.68, -r * 0.52))
            mug.lineTo(QPointF(r * 0.68, -r * 0.52))
            mug.lineTo(QPointF(r * 0.56, r * 0.68))
            mug.quadTo(QPointF(0.0, r * 0.88), QPointF(-r * 0.56, r * 0.68))
            mug.closeSubpath()
            _fill(p, mug, "#fffaf2", "#4a5c73", lw)

            # PostTerra teal band around the mug
            p.save()
            p.setClipPath(mug, Qt.IntersectClip)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#26b8c9"))
            p.drawRect(QtCore.QRectF(-r * 0.8, -r * 0.02, r * 1.6, r * 0.30))
            p.restore()

            # Frothy caramel teh tarik / coffee surface
            _fill(p, _ellipse(0.0, -r * 0.52, r * 0.66, r * 0.24), "#a8642d", "#4a5c73", max(0.55, lw * 0.75))
            _fill(p, _ellipse(-r * 0.12, -r * 0.54, r * 0.36, r * 0.12), "#f2dab8", None)

            # Tiny curling steam wisps rising above the warm cup
            p.setPen(_pen(_alpha("#dce9f5", 220), max(0.65, size * 0.065)))
            p.setBrush(Qt.NoBrush)
            for sx, phase in ((-r * 0.24, 0.0), (r * 0.22, 1.4)):
                wob = math.sin(b * 9.0 + phase) * r * 0.18
                steam = QtGui.QPainterPath(QPointF(sx, -r * 0.86))
                steam.quadTo(QPointF(sx + wob, -r * 1.18), QPointF(sx - wob * 0.6, -r * 1.46))
                p.drawPath(steam)

        # Animated munch/sip crumbs when being enjoyed
        if b > 0.05:
            crumb_cols = {
                "neko": ("#f2b55c", "#d9822b", "#f7d494"),
                "kitsune": ("#ff9eb8", "#fffaf5", "#7ec968"),
                "khubaib": ("#f2dab8", "#c98542", "#70e5f2"),
            }.get(kind, ("#f2c46d", "#e8a848", "#fff2d0"))
            p.setPen(Qt.NoPen)
            for k in range(3):
                phase = (b * 4.5 + k * 0.33) % 1.0
                cx_c = (k - 1) * size * 0.28 + math.sin(phase * math.pi * 2.0) * 1.2
                cy_c = -size * (0.25 + 0.55 * phase)
                cr = max(0.8, size * 0.09 * (1.0 - 0.5 * phase))
                p.setBrush(QtGui.QColor(crumb_cols[k % len(crumb_cols)]))
                p.drawEllipse(QPointF(cx_c, cy_c), cr, cr)
    finally:
        p.restore()
