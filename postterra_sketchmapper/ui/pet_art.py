"""The pets' drawings: a cat, a dog, a penguin, a chibi girl (the waifu) and a chibi wolf-girl (Wolf Chibi), each sitting, walking, sleeping or hopping, in the app's flat style
with a thin outline (readable on light and dark themes). Drawn with QPainter in a 32 x 24 unit box, standing on its
bottom edge and facing right (:func:`paint` mirrors it to face left)."""
from __future__ import annotations

import math
import types

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QPointF, Qt

from . import pet_art_animals, pet_art_borneo, pet_art_chibi, pet_art_fantasy

UNIT_W, UNIT_H = 32.0, 24.0
LINE_W = 0.9

_PACKS = (pet_art_animals, pet_art_chibi, pet_art_borneo, pet_art_fantasy)
EXTRA_KINDS: list[tuple[str, str]] = [item for pack in _PACKS for item in pack.PACK_KINDS]
EXTRA_RUN_SPEED: dict[str, float] = {k: v for pack in _PACKS for k, v in pack.PACK_RUN_SPEED.items()}
_PACK_BY_KIND: dict[str, types.ModuleType] = {
    key: pack for pack in _PACKS for key, _ in pack.PACK_KINDS
}

CAT = {"body": "#eaa25a", "dark": "#bf6e2c", "light": "#fbe6c8", "line": "#6b3f1c", "nose": "#e07a8b",
       "eye": "#2b2118"}
DOG = {"body": "#d4a272", "dark": "#8b5a33", "light": "#f7e9d4", "line": "#5e3a1e", "nose": "#2b2118",
       "eye": "#2b2118", "tongue": "#e8788a"}
PENGUIN = {"body": "#2f3a48", "belly": "#f4f6f8", "beak": "#f2a93b", "line": "#141b24", "line_dark": "#7f91a6",
           "eye": "#11161c", "cheek": "#f4a3b4"}
WAIFU = {
    "hair_hi": "#d6ecff", "hair": "#9ecdf9", "hair_shade": "#6ea4e2", "hair_deep": "#4e80c4",
    "skin": "#ffede3", "skin_shade": "#f6cfc0", "blush": "#ff7a8f",
    "coat": "#fbfcfe", "coat_shade": "#dce3ee",
    "black": "#22242e", "black_hi": "#3f4456",
    "silver": "#d4dce8", "silver_dark": "#8b96a8",
    "eye_top": "#162d88", "eye_mid": "#2b5fd6", "eye_bot": "#82d4ff", "lid_blue": "#8cb6ec",
    "line": "#241f29", "line_dark": "#a9b7d6",
    "mouth": "#c95b6e", "mouth_fill": "#f28e88",
    "ice": "#7cd6ff", "ice_hi": "#eaf9ff", "ice_deep": "#2d7ee0",
}
WOLF = {"hair": "#1b110a", "hair_hi": "#4a301f", "ear_inner": "#824e28", "ear_inner_hi": "#a16536",
        "tail_tip": "#5a3720", "skin": "#cf964e", "cheek": "#d87d5e", "body": "#301e14", "body_hi": "#462d1e",
        "emblem": "#faf7f2", "ink": "#160d08", "line": "#120a06", "line_dark": "#aa8c70",
        "body_line_dark": "#80654e", "mouth_open": "#b95c4e"}


def _pen(color: str, width: float = LINE_W) -> QtGui.QPen:
    pen = QtGui.QPen(QtGui.QColor(color), width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def _fill(p: QtGui.QPainter, path: QtGui.QPainterPath, fill: str, line: str | None) -> None:
    p.setBrush(QtGui.QColor(fill))
    p.setPen(_pen(line) if line else Qt.NoPen)
    p.drawPath(path)


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addEllipse(QPointF(cx, cy), rx, ry)
    return path


def _poly(*pts) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath(QPointF(*pts[0]))
    for pt in pts[1:]:
        path.lineTo(QPointF(*pt))
    path.closeSubpath()
    return path


def _stroke(p: QtGui.QPainter, path: QtGui.QPainterPath, color: str, width: float, line: str | None = None) -> None:
    """A thick stroke (a tail) with a thin outline round it."""
    p.setBrush(Qt.NoBrush)
    if line:
        p.setPen(_pen(line, width + 2 * LINE_W))
        p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)


def _eyes(p: QtGui.QPainter, spots, color: str, blink: bool, happy: bool, r: float = 0.95) -> None:
    if blink or happy:
        p.setPen(_pen(color, 0.8))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            if happy:  # ^ ^
                p.drawPolyline([QPointF(x - 0.9, y + 0.5), QPointF(x, y - 0.5), QPointF(x + 0.9, y + 0.5)])
            else:
                p.drawLine(QPointF(x - 0.9, y), QPointF(x + 0.9, y))
        return
    p.setPen(Qt.NoPen)
    for x, y in spots:
        p.setBrush(QtGui.QColor(color))
        p.drawEllipse(QPointF(x, y), r, r * 1.1)
        p.setBrush(QtGui.QColor(255, 255, 255, 220))
        p.drawEllipse(QPointF(x + 0.3, y - 0.35), 0.3, 0.3)


def _closed_eyes(p: QtGui.QPainter, spots, color: str) -> None:
    p.setPen(_pen(color, 0.8))
    p.setBrush(Qt.NoBrush)
    for x, y in spots:
        path = QtGui.QPainterPath(QPointF(x - 1.0, y))
        path.quadTo(QPointF(x, y + 0.9), QPointF(x + 1.0, y))
        p.drawPath(path)


def _legs(p: QtGui.QPainter, xs, top: float, col: dict, phase: float | None) -> None:
    """Upright legs from *top* to the ground; *phase*: walking (pairs swing opposite), None: standing still."""
    for k, x in enumerate(xs):
        dx = 0.0 if phase is None else 1.3 * math.sin(phase + (math.pi if k % 2 else 0.0))
        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(x + dx, top, 2.3, UNIT_H - top), 1.1, 1.1)
        _fill(p, path, col["body"], col["line"])


# ---------------------------------------------------------------------------------------------- cat
def _cat_head(p, hx, hy, blink, look, happy):
    c = CAT
    dx = 0.8 * look
    _fill(p, _poly((hx - 3.6, hy - 2.6), (hx - 3.0, hy - 7.6), (hx - 0.2, hy - 4.8)), c["body"], c["line"])
    _fill(p, _poly((hx + 0.6, hy - 5.0), (hx + 3.6, hy - 7.8), (hx + 4.4, hy - 2.8)), c["body"], c["line"])
    _fill(p, _ellipse(hx, hy, 5.0, 4.7), c["body"], c["line"])
    _fill(p, _ellipse(hx + 2.1, hy + 1.9, 2.4, 1.7), c["light"], None)
    _eyes(p, ((hx - 0.9 + dx, hy - 0.4), (hx + 2.1 + dx, hy - 0.4)), c["eye"], blink, happy)
    _fill(p, _poly((hx + 3.4, hy + 0.9), (hx + 4.6, hy + 0.9), (hx + 4.0, hy + 1.7)), c["nose"], None)


def _bow(p, col: dict, t: float, sway: float, stripes: bool) -> None:
    """A play bow's body: chest down, rear up, the hind legs long, both front paws on the ground ahead, one patting."""
    pat = max(0.0, math.sin(t * 9.0)) * 2.2
    _legs(p, (8.2, 10.6), 14.2, col, None)
    p.save()
    p.translate(14.6, 15.6)
    p.rotate(16.0)
    _fill(p, _ellipse(0.0, 0.0, 8.2, 4.4), col["body"], col["line"])
    if stripes:
        p.setPen(_pen(col["dark"], 0.9))
        for x in (-4.0, -1.6, 0.8):
            p.drawLine(QPointF(x, -4.0), QPointF(x + 0.7, -2.0))
    else:
        _fill(p, _ellipse(-3.2, -1.4, 2.6, 1.9), col["dark"], None)
    p.restore()
    for x, lift in ((17.6, 0.0), (19.2, pat)):
        paw = QtGui.QPainterPath()
        paw.addRoundedRect(QtCore.QRectF(x, 21.5 - lift, 8.2, 2.5), 1.2, 1.2)
        _fill(p, paw, col["body"], col["line"])

def _cat(p, pose, t, blink, look, happy):
    c = CAT
    sway = math.sin(t * 1.8) * 1.8
    dx = 0.8 * look
    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.6)
        tail = QtGui.QPainterPath(QPointF(6.0, 20.5))
        tail.cubicTo(QPointF(4.0, 24.0), QPointF(14.0, 24.6), QPointF(20.5, 23.2))
        _stroke(p, tail, c["body"], 2.2, c["line"])
        _fill(p, _ellipse(15.0, 24.0 - 4.6 * breathe, 10.0, 4.6 * breathe), c["body"], c["line"])
        p.setPen(_pen(c["dark"], 0.9))
        for x in (10.5, 13.0, 15.5):
            p.drawLine(QPointF(x, 16.2), QPointF(x + 0.8, 18.2))
        tail2 = QtGui.QPainterPath(QPointF(9.0, 23.4))
        tail2.quadTo(QPointF(15.0, 24.4), QPointF(20.0, 23.0))
        _stroke(p, tail2, c["body"], 1.8)
        _fill(p, _poly((19.4, 15.6), (19.8, 11.8), (22.4, 14.2)), c["body"], c["line"])
        _fill(p, _poly((23.0, 13.8), (25.4, 11.9), (26.0, 15.6)), c["body"], c["line"])
        _fill(p, _ellipse(22.6, 17.6, 4.4, 4.0), c["body"], c["line"])
        _fill(p, _ellipse(24.4, 19.0, 2.2, 1.5), c["light"], None)
        _closed_eyes(p, ((21.4, 17.4), (24.2, 17.4)), c["eye"])
        return
    if pose in ("walk", "run"):
        phase = t * (17.0 if pose == "run" else 9.0)
        tail = QtGui.QPainterPath(QPointF(7.5, 14.0))
        tail.cubicTo(QPointF(4.0, 11.0), QPointF(3.0, 6.0), QPointF(5.0 + sway, 3.0))
        _stroke(p, tail, c["body"], 2.2, c["line"])
        _legs(p, (8.6, 11.0, 17.4, 19.8), 16.0, c, phase)
        _fill(p, _ellipse(14.5, 15.2, 8.6, 4.6), c["body"], c["line"])
        _fill(p, _ellipse(15.0, 17.6, 5.0, 1.6), c["light"], None)
        p.setPen(_pen(c["dark"], 0.9))
        for x in (11.0, 13.4, 15.8):
            p.drawLine(QPointF(x, 11.2), QPointF(x + 0.7, 13.2))
        _cat_head(p, 24.0, 10.4 + 0.35 * math.sin(phase * 2), blink, look, happy)
        return
    if pose == "play":  # a play bow, the tail high and swishing
        tail = QtGui.QPainterPath(QPointF(7.4, 12.6))
        tail.cubicTo(QPointF(4.6, 9.0), QPointF(6.6 + sway, 4.4), QPointF(4.0 + 1.4 * sway, 1.8))
        _stroke(p, tail, c["body"], 2.2, c["line"])
        _bow(p, c, t, sway, True)
        _cat_head(p, 23.4, 15.0, blink, look, True)
        return
    # sit (and hop: the same pose, lifted by the widget)
    tail = QtGui.QPainterPath(QPointF(10.5, 22.6))
    tail.cubicTo(QPointF(4.0, 23.6), QPointF(2.0 + 0.3 * sway, 17.0), QPointF(4.0 + sway, 12.0))
    _stroke(p, tail, c["body"], 2.3, c["line"])
    trunk = _ellipse(14.5, 17.6, 7.0, 6.3).united(_ellipse(18.4, 15.6, 4.2, 6.2))
    _fill(p, trunk, c["body"], c["line"])
    p.setPen(_pen(c["dark"], 0.9))
    for x, y in ((10.0, 14.4), (11.6, 13.0), (9.4, 16.8)):
        p.drawLine(QPointF(x, y), QPointF(x + 1.6, y + 1.2))
    _legs(p, (17.0, 19.8), 17.4, c, None)
    _fill(p, _ellipse(19.6, 16.4, 2.1, 3.6), c["light"], None)
    hx, hy = 20.6, 9.4
    _fill(p, _poly((hx - 5.0, hy - 2.2), (hx - 4.4, hy - 7.8), (hx - 1.0, hy - 4.6)), c["body"], c["line"])
    _fill(p, _poly((hx + 0.6, hy - 5.0), (hx + 3.8, hy - 8.0), (hx + 5.0, hy - 2.4)), c["body"], c["line"])
    _fill(p, _poly((hx - 4.2, hy - 3.0), (hx - 3.9, hy - 6.2), (hx - 2.0, hy - 4.4)), c["nose"], None)
    _fill(p, _ellipse(hx, hy, 5.6, 5.1), c["body"], c["line"])
    _fill(p, _ellipse(hx + 2.1, hy + 2.2, 2.6, 1.9), c["light"], None)
    _eyes(p, ((hx - 1.4 + dx, hy - 0.4), (hx + 2.0 + dx, hy - 0.4)), c["eye"], blink, happy)
    _fill(p, _poly((hx + 2.9, hy + 1.0), (hx + 4.3, hy + 1.0), (hx + 3.6, hy + 1.9)), c["nose"], None)
    p.setPen(_pen(c["line"], 0.45))
    for dy in (-0.3, 0.9):
        p.drawLine(QPointF(hx + 4.4, hy + 2.0), QPointF(hx + 7.6, hy + 1.4 + dy))


# ---------------------------------------------------------------------------------------------- dog
def _dog_tail(p, base: QPointF, t: float, happy: bool, up: float) -> None:
    wag = math.sin(t * (15.0 if happy else 4.5)) * (32.0 if happy else 16.0)
    ang = math.radians(up + wag)
    tip = QPointF(base.x() - 5.6 * math.cos(ang), base.y() - 5.6 * math.sin(ang))
    mid = QPointF((base.x() + tip.x()) / 2 - 0.8, (base.y() + tip.y()) / 2 + 0.6)
    tail = QtGui.QPainterPath(base)
    tail.quadTo(mid, tip)
    _stroke(p, tail, DOG["body"], 2.0, DOG["line"])


def _dog_head(p, hx, hy, blink, look, happy, ear_swing=0.0):
    c = DOG
    dx = 0.8 * look
    _fill(p, _ellipse(hx, hy, 5.3, 5.0), c["body"], c["line"])
    _fill(p, _ellipse(hx + 3.6, hy + 2.0, 3.3, 2.3), c["light"], c["line"])
    _fill(p, _ellipse(hx + 6.4, hy + 1.1, 1.15, 0.95), c["nose"], None)
    if happy:
        tongue = QtGui.QPainterPath()
        tongue.addRoundedRect(QtCore.QRectF(hx + 3.6, hy + 3.4, 1.7, 2.4), 0.8, 0.8)
        _fill(p, tongue, c["tongue"], None)
    _eyes(p, ((hx - 0.6 + dx, hy - 0.9), (hx + 2.2 + dx, hy - 0.9)), c["eye"], blink, happy)
    ear = QtGui.QPainterPath(QPointF(hx - 2.6, hy - 4.2))
    ear.cubicTo(QPointF(hx - 6.4 + ear_swing, hy - 3.6), QPointF(hx - 6.6 + ear_swing, hy + 3.6),
                QPointF(hx - 4.4 + ear_swing, hy + 4.0))
    ear.cubicTo(QPointF(hx - 2.6, hy + 3.0), QPointF(hx - 1.6, hy - 1.2), QPointF(hx - 2.6, hy - 4.2))
    _fill(p, ear, c["dark"], c["line"])


def _dog(p, pose, t, blink, look, happy):
    c = DOG
    if pose == "sleep":
        breathe = 1.0 + 0.04 * math.sin(t * 1.6)
        _fill(p, _ellipse(14.6, 24.0 - 4.7 * breathe, 10.2, 4.7 * breathe), c["body"], c["line"])
        _fill(p, _ellipse(11.6, 19.2, 2.6, 1.8), c["dark"], None)
        _fill(p, _ellipse(23.2, 18.8, 4.5, 4.0), c["body"], c["line"])
        _fill(p, _ellipse(26.2, 20.6, 2.8, 1.9), c["light"], c["line"])
        _fill(p, _ellipse(28.6, 19.9, 0.95, 0.8), c["nose"], None)
        _closed_eyes(p, ((22.4, 18.0), (25.0, 18.0)), c["eye"])
        ear = QtGui.QPainterPath(QPointF(21.0, 15.4))
        ear.cubicTo(QPointF(17.6, 15.6), QPointF(17.4, 21.0), QPointF(19.4, 21.4))
        ear.cubicTo(QPointF(21.0, 20.4), QPointF(21.8, 17.6), QPointF(21.0, 15.4))
        _fill(p, ear, c["dark"], c["line"])
        return
    if pose == "play":  # a play bow, the tail up and wagging hard
        _dog_tail(p, QPointF(7.4, 12.8), t, True, 70.0)
        _bow(p, c, t, 0.0, False)
        _dog_head(p, 23.2, 15.4, blink, look, True, 0.8 * math.sin(t * 9.0))
        return
    if pose in ("walk", "run"):
        phase = t * (17.0 if pose == "run" else 9.0)
        _dog_tail(p, QPointF(7.2, 13.4), t, happy or pose == "run", 50.0)
        _legs(p, (8.4, 10.8, 17.4, 19.8), 16.0, c, phase)
        _fill(p, _ellipse(14.4, 15.0, 8.6, 4.8), c["body"], c["line"])
        _fill(p, _ellipse(12.0, 13.6, 2.8, 2.0), c["dark"], None)
        _fill(p, _ellipse(15.0, 17.6, 5.0, 1.6), c["light"], None)
        _dog_head(p, 23.0, 9.6 + 0.35 * math.sin(phase * 2), blink, look, happy, 0.6 * math.sin(phase))
        return
    _dog_tail(p, QPointF(9.6, 21.4), t, happy, 35.0)
    trunk = _ellipse(14.5, 17.6, 7.0, 6.3).united(_ellipse(18.4, 15.6, 4.2, 6.2))
    _fill(p, trunk, c["body"], c["line"])
    _fill(p, _ellipse(11.6, 15.8, 2.6, 2.2), c["dark"], None)
    _legs(p, (17.0, 19.8), 17.4, c, None)
    _fill(p, _ellipse(19.6, 16.4, 2.1, 3.6), c["light"], None)
    _dog_head(p, 20.0, 9.4, blink, look, happy)


# ---------------------------------------------------------------------------------------------- penguin
def _penguin(p, pose, t, blink, look, happy, dark):
    c = PENGUIN
    line = c["line_dark"] if dark else c["line"]
    dx = 0.7 * look
    if pose == "run":  # a belly slide
        for x, y in ((4.4, 21.2), (5.2, 22.6)):
            _fill(p, _ellipse(x, y, 2.0, 0.9), c["beak"], line)
        _fill(p, _ellipse(15.6, 20.2, 11.0, 3.9), c["body"], line)
        _fill(p, _ellipse(16.8, 21.9, 9.0, 1.9), c["belly"], None)
        p.save()
        p.translate(13.0, 18.4)
        p.rotate(-8.0)
        _fill(p, _ellipse(-3.0, 0.0, 4.4, 1.3), c["body"], line)
        p.restore()
        _fill(p, _ellipse(25.6, 17.6, 4.0, 3.7), c["body"], line)
        _fill(p, _ellipse(26.8, 17.9, 2.6, 2.3), c["belly"], None)
        _eyes(p, ((27.4, 17.0),), c["eye"], blink, True)
        _fill(p, _ellipse(27.6, 19.0, 0.9, 0.5), c["cheek"], None)
        _fill(p, _poly((29.2, 17.0), (32.0, 17.9), (29.2, 18.8)), c["beak"], line)
        streak = QtGui.QColor(line)
        streak.setAlphaF(0.55)
        p.setPen(QtGui.QPen(streak, 0.7))
        for x, y, w in ((0.0, 17.6, 2.6), (0.8, 19.6, 2.0)):
            p.drawLine(QPointF(x, y), QPointF(x + w, y))
        return
    if pose == "walk":
        phase = t * 8.0
        tilt = 9.0 * math.sin(phase)
        lift = (max(0.0, math.sin(phase)) * 1.1, max(0.0, -math.sin(phase)) * 1.1)
    else:
        tilt = {"sleep": 6.0, "play": 7.0 * math.sin(t * 9.0)}.get(pose, 3.0 * math.sin(t * 1.4))
        lift = (max(0.0, math.sin(t * 9.0)) * 1.2, max(0.0, -math.sin(t * 9.0)) * 1.2) if pose == "play" else (0.0, 0.0)
    squash = 0.9 if pose == "sleep" else 1.0
    for k, x in enumerate((13.6, 18.4)):
        _fill(p, _ellipse(x, 23.2 - lift[k], 2.3, 0.95), c["beak"], line)
    p.save()
    p.translate(16.0, 23.0)
    p.rotate(tilt)
    p.translate(-16.0, -23.0)
    if squash != 1.0:
        p.translate(0, 23.0 * (1 - squash))
        p.scale(1.0, squash)
    _fill(p, _ellipse(16.0, 13.8, 7.0, 9.6), c["body"], line)
    _fill(p, _ellipse(17.4, 15.4, 4.9, 7.4), c["belly"], None)
    _fill(p, _ellipse(18.8, 8.2, 3.5, 2.7), c["belly"], None)
    p.save()
    p.translate(11.4, 11.0)
    if pose == "play":
        p.rotate(135.0 + 30.0 * math.sin(t * 14.0))  # flapping with joy
    else:
        p.rotate(140.0 if pose == "hop" else 14.0 + 4.0 * math.sin(t * (8.0 if pose == "walk" else 1.4)))
    _fill(p, _ellipse(0.0, 4.2, 1.8, 4.8), c["body"], line)
    p.restore()
    if pose == "sleep":
        _closed_eyes(p, ((19.4, 7.9),), c["eye"])
    else:
        _eyes(p, ((19.4 + dx, 7.7),), c["eye"], blink, happy or pose == "play")
    _fill(p, _ellipse(20.0, 10.4, 1.1, 0.6), c["cheek"], None)
    _fill(p, _poly((21.4, 8.4), (25.4, 9.5), (21.4, 10.6)), c["beak"], line)
    p.restore()


# ---------------------------------------------------------------------------------------------- waifu
# Esdeath chibi: oversized white peaked cap with black shield and white-outlined cross, wide pale
# ice-blue twin-curtain hair with curved white shine ribbons, royal-blue eyes (flustered blush on
# hop), white and black tunic with lapels, choker, chest emblem, long black gloves, hip rapier,
# strapped thigh-high boots, and a spinning ice crystal when playing.
W_LINE = 0.54


def _wfill(p, path, fill, line, width=W_LINE):
    if isinstance(fill, QtGui.QGradient):
        p.setBrush(QtGui.QBrush(fill))
    elif isinstance(fill, (QtGui.QBrush, QtGui.QColor)):
        p.setBrush(fill)
    else:
        p.setBrush(QtGui.QColor(fill))
    p.setPen(_pen(line, width) if line else Qt.NoPen)
    p.drawPath(path)


def _rect(x: float, y: float, w: float, h: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRect(QtCore.QRectF(x, y, w, h))
    return path


def _rrect(x: float, y: float, w: float, h: float, r: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(x, y, w, h), r, r)
    return path


def _alpha(color: str, a: int) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlpha(a)
    return c


def _waifu_sparkle(p, cx, cy, r, color="#ffffff", glow="#7cd6ff"):
    """Four-point frost or blush glint with soft halo."""
    if r <= 0.15:
        return
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(glow, 115))
    p.drawEllipse(QPointF(cx, cy), r * 1.15, r * 1.15)
    star = QtGui.QPainterPath(QPointF(cx, cy - r))
    for k in range(4):
        a1 = k * math.pi / 2.0 - math.pi / 2.0
        a2 = a1 + math.pi / 4.0
        star.lineTo(QPointF(cx + r * math.cos(a1), cy + r * math.sin(a1)))
        star.lineTo(QPointF(cx + r * 0.26 * math.cos(a2), cy + r * 0.26 * math.sin(a2)))
    star.closeSubpath()
    p.setBrush(QtGui.QColor(color))
    p.drawPath(star)
    p.restore()


def _waifu_hair_back(p, c, hx, hy, sway, bottom=23.3, spread=1.0):
    """Wide pale ice-blue twin-curtain hair fanning past her hips with white shine ribbons."""
    grad = QtGui.QLinearGradient(QPointF(hx, hy - 3.0), QPointF(hx + sway, bottom))
    grad.setColorAt(0.0, QtGui.QColor(c["hair_hi"]))
    grad.setColorAt(0.45, QtGui.QColor(c["hair"]))
    grad.setColorAt(1.0, QtGui.QColor(c["hair_shade"]))

    w_left = 10.9 * spread
    w_right = 9.9 * spread
    hair = QtGui.QPainterPath(QPointF(hx - 5.1, hy - 2.0))
    hair.cubicTo(QPointF(hx - 7.6 + sway * 0.3, hy + 4.6),
                 QPointF(hx - w_left - 0.5 + sway * 0.85, hy + 10.6),
                 QPointF(hx - w_left + sway, bottom - 0.1))
    hair.cubicTo(QPointF(hx - 7.8 + sway * 0.85, bottom - 0.6),
                 QPointF(hx - 5.4 + sway * 0.7, bottom - 2.9),
                 QPointF(hx - 3.5 + sway * 0.6, bottom - 1.2))
    hair.quadTo(QPointF(hx, bottom - 2.1), QPointF(hx + 3.5 + sway * 0.45, bottom - 1.1))
    hair.cubicTo(QPointF(hx + 5.5 + sway * 0.35, bottom - 2.7),
                 QPointF(hx + 7.4 + sway * 0.4, bottom - 0.5),
                 QPointF(hx + w_right + sway * 0.45, bottom - 0.1))
    hair.cubicTo(QPointF(hx + w_right + 0.4 + sway * 0.3, hy + 9.8),
                 QPointF(hx + 7.2 + sway * 0.15, hy + 4.2),
                 QPointF(hx + 4.9, hy - 2.0))
    hair.closeSubpath()
    _wfill(p, hair, grad, c["outline"])

    p.save()
    p.setClipPath(hair, Qt.IntersectClip)
    shade = QtGui.QPainterPath(QPointF(hx - 5.3, hy + 2.4))
    shade.quadTo(QPointF(hx - 6.4 + sway * 0.5, hy + 9.2), QPointF(hx - 4.7 + sway * 0.7, bottom))
    shade.lineTo(QPointF(hx + 4.5 + sway * 0.4, bottom))
    shade.quadTo(QPointF(hx + 5.4 + sway * 0.25, hy + 8.8), QPointF(hx + 4.5, hy + 2.4))
    shade.closeSubpath()
    _wfill(p, shade, _alpha(c["hair_deep"], 68), None)

    band_l = QtGui.QPainterPath(QPointF(hx - w_left - 0.4 + sway * 0.6, hy + 8.0))
    band_l.quadTo(QPointF(hx - 7.3 + sway * 0.5, hy + 7.6), QPointF(hx - 4.3 + sway * 0.4, hy + 8.6))
    band_l.quadTo(QPointF(hx - 7.2 + sway * 0.52, hy + 8.55), QPointF(hx - w_left - 0.4 + sway * 0.65, hy + 9.05))
    band_l.closeSubpath()
    _wfill(p, band_l, "#ffffff", None)

    band_r = QtGui.QPainterPath(QPointF(hx + 4.3 + sway * 0.25, hy + 8.4))
    band_r.quadTo(QPointF(hx + 7.2 + sway * 0.3, hy + 7.4), QPointF(hx + w_right + 0.4 + sway * 0.35, hy + 7.9))
    band_r.quadTo(QPointF(hx + 7.2 + sway * 0.32, hy + 8.35), QPointF(hx + 4.3 + sway * 0.25, hy + 8.95))
    band_r.closeSubpath()
    _wfill(p, band_r, "#ffffff", None)
    p.restore()


def _waifu_rapier(p, c, cx, waist_y, tilt=0.0):
    """Black-and-silver basket-hilted rapier worn at her hip."""
    p.save()
    p.translate(cx - 2.3, waist_y + 0.3)
    p.rotate(32.0 + tilt)
    scab = _poly((-0.32, 0.2), (0.32, 0.2), (0.16, 5.1), (-0.16, 5.1))
    _wfill(p, scab, c["black"], c["outline"], 0.38)
    tip = _poly((-0.18, 4.3), (0.18, 4.3), (0.0, 5.4))
    _wfill(p, tip, c["silver"], c["outline"], 0.30)
    guard = QtGui.QPainterPath(QPointF(-1.1, 0.1))
    guard.quadTo(QPointF(0.0, 0.9), QPointF(1.1, 0.1))
    guard.quadTo(QPointF(0.0, -0.55), QPointF(-1.1, 0.1))
    _wfill(p, guard, c["black"], c["silver"], 0.34)
    _wfill(p, _rrect(-0.28, -1.4, 0.56, 1.45, 0.2), c["black_hi"], c["outline"], 0.32)
    _wfill(p, _ellipse(0.0, -1.55, 0.36, 0.36), c["silver"], c["outline"], 0.30)
    p.restore()


def _waifu_legs(p, c, cx, top, phase, swing):
    """White thigh-high boots with twin black garter straps and dark soles."""
    for k, x in enumerate((cx - 1.45, cx + 0.45)):
        dx = 0.0 if phase is None else swing * math.sin(phase + (math.pi if k else 0.0))
        lift = 0.0 if phase is None else max(0.0, -math.cos(phase + (math.pi if k else 0.0))) * 0.55
        bx = x + dx
        bot = 23.5 - lift
        _wfill(p, _rect(bx, top - 0.3, 1.25, 1.0), c["skin"], c["outline"], 0.35)
        boot = QtGui.QPainterPath(QPointF(bx - 0.08, top + 0.45))
        boot.lineTo(QPointF(bx + 1.32, top + 0.45))
        boot.lineTo(QPointF(bx + 1.22, bot - 0.65))
        boot.quadTo(QPointF(bx + 2.05, bot - 0.45), QPointF(bx + 1.95, bot))
        boot.lineTo(QPointF(bx, bot))
        boot.closeSubpath()
        _wfill(p, boot, c["coat"], c["outline"], 0.48)
        _wfill(p, _rect(bx - 0.08, top + 0.42, 1.4, 0.54), c["black"], None)
        _wfill(p, _rect(bx - 0.04, top + 1.22, 1.32, 0.36), c["black"], None)
        p.setPen(_pen(c["black"], 0.44))
        p.drawLine(QPointF(bx + 0.05, bot), QPointF(bx + 1.9, bot))


def _waifu_arm(p, c, sx, sy, angle, length=3.2, bend_to=None):
    """Short white shoulder sleeve and long black opera glove; returns hand position."""
    if bend_to is not None:
        elbow = QPointF(sx - 2.35, sy + 0.7)
        sl = QtGui.QPainterPath(QPointF(sx, sy + 0.2))
        sl.lineTo(QPointF(sx - 1.1, sy + 0.55))
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen(c["outline"], 1.85))
        p.drawPath(sl)
        p.setPen(_pen(c["coat"], 1.12))
        p.drawPath(sl)
        arm = QtGui.QPainterPath(QPointF(sx - 0.95, sy + 0.52))
        arm.quadTo(elbow, bend_to)
        p.setPen(_pen(WAIFU["line"], 1.56))
        p.drawPath(arm)
        p.setPen(_pen(c["black"], 1.00))
        p.drawPath(arm)
        _wfill(p, _ellipse(bend_to.x(), bend_to.y(), 0.52, 0.48), c["black"], WAIFU["line"], 0.36)
        return bend_to

    a = math.radians(angle)
    ux, uy = math.sin(a), math.cos(a)
    nx, ny = -uy, ux
    end = QPointF(sx + length * ux, sy + length * uy)
    elbow = QPointF(sx + length * 0.35 * ux, sy + length * 0.35 * uy)

    glove = _poly(
        (elbow.x() + nx * 0.58, elbow.y() + ny * 0.58),
        (end.x() + nx * 0.56, end.y() + ny * 0.56),
        (end.x() - nx * 0.56, end.y() - ny * 0.56),
        (elbow.x() - nx * 0.58, elbow.y() - ny * 0.58),
    )
    _wfill(p, glove, c["black"], c["outline"], 0.44)
    sleeve = _poly(
        (sx + nx * 0.72, sy + ny * 0.72),
        (elbow.x() + nx * 0.74, elbow.y() + ny * 0.74),
        (elbow.x() - nx * 0.74, elbow.y() - ny * 0.74),
        (sx - nx * 0.72, sy - ny * 0.72),
    )
    _wfill(p, sleeve, c["coat"], c["outline"], 0.44)
    hand = QPointF(end.x() + 0.38 * ux, end.y() + 0.38 * uy)
    _wfill(p, _ellipse(hand.x(), hand.y(), 0.56, 0.52), c["black"], c["outline"], 0.40)
    return hand


def _waifu_uniform(p, c, cx, top, hem, flare=0.0):
    """White uniform tunic with slim black lapels, chest emblem, belt, and choker."""
    waist_y = top + (hem - top) * 0.46
    coat = QtGui.QPainterPath(QPointF(cx - 2.1, top))
    coat.lineTo(QPointF(cx + 2.1, top))
    coat.quadTo(QPointF(cx + 1.95, waist_y), QPointF(cx + 3.4 + flare * 0.35, hem))
    coat.quadTo(QPointF(cx + 1.6, hem + 0.4), QPointF(cx + 0.25, hem - 0.1))
    coat.lineTo(QPointF(cx + 0.05, waist_y + 1.15))
    coat.lineTo(QPointF(cx - 0.25, hem - 0.1))
    coat.quadTo(QPointF(cx - 1.8, hem + 0.4), QPointF(cx - 3.5 - flare, hem))
    coat.quadTo(QPointF(cx - 1.95, waist_y), QPointF(cx - 2.1, top))
    coat.closeSubpath()

    grad = QtGui.QLinearGradient(QPointF(cx - 3.0, top), QPointF(cx + 3.0, hem))
    grad.setColorAt(0.0, QtGui.QColor(c["coat_shade"]))
    grad.setColorAt(0.35, QtGui.QColor(c["coat"]))
    grad.setColorAt(1.0, QtGui.QColor("#eff3fa"))
    _wfill(p, coat, grad, c["outline"], 0.50)

    fink = WAIFU["line"]
    vneck = _poly((cx - 1.1, top - 0.15), (cx + 1.15, top - 0.15), (cx + 0.05, top + 1.90))
    _wfill(p, vneck, c["skin"], fink, 0.30)

    # Chest emblem inside the open collar
    tx, ty = cx + 0.05, top + 0.86
    p.setPen(_pen(c["black"], 0.28))
    p.setBrush(Qt.NoBrush)
    p.drawLine(QPointF(tx - 0.38, ty - 0.16), QPointF(tx + 0.38, ty - 0.16))
    p.drawLine(QPointF(tx - 0.38, ty - 0.16), QPointF(tx - 0.25, ty + 0.20))
    p.drawLine(QPointF(tx + 0.38, ty - 0.16), QPointF(tx + 0.25, ty + 0.20))
    p.drawLine(QPointF(tx, ty - 0.10), QPointF(tx, ty + 0.38))

    lap_l = _poly((cx - 1.75, top + 0.05), (cx - 1.05, top - 0.12), (cx + 0.05, top + 1.90), (cx - 1.05, top + 1.32))
    _wfill(p, lap_l, c["black"], fink, 0.30)
    lap_r = _poly((cx + 1.80, top + 0.05), (cx + 1.10, top - 0.12), (cx + 0.08, top + 1.90), (cx + 1.15, top + 1.32))
    _wfill(p, lap_r, c["black"], fink, 0.30)

    p.setPen(_pen(c["coat_shade"], 0.35))
    p.drawLine(QPointF(cx - 1.55, top + 1.75), QPointF(cx - 0.75, top + 1.75))
    p.drawLine(QPointF(cx + 0.80, top + 1.75), QPointF(cx + 1.60, top + 1.75))
    p.drawLine(QPointF(cx + 0.05, top + 1.90), QPointF(cx + 0.05, waist_y - 0.3))

    _wfill(p, _rrect(cx - 2.05, waist_y - 0.34, 4.1, 0.72, 0.16), c["black"], fink, 0.32)
    _wfill(p, _rrect(cx - 0.32, waist_y - 0.30, 0.74, 0.66, 0.12), c["silver"], fink, 0.25)
    _wfill(p, _rrect(cx - 1.18, top - 0.68, 2.36, 0.56, 0.20), c["black"], fink, 0.28)


def _waifu_eye(p, c, x, y, rx, ry, look, blink, happy, closed, wide=False):
    """Royal-blue anime eye with pale-blue lid band; facial ink stays dark on dark themes."""
    fink = WAIFU["line"]
    if closed:
        p.setPen(_pen(fink, 0.60))
        p.setBrush(Qt.NoBrush)
        arc = QtGui.QPainterPath(QPointF(x - rx, y + 0.05))
        arc.quadTo(QPointF(x, y + ry * 0.55), QPointF(x + rx, y + 0.05))
        p.drawPath(arc)
        return
    if blink:
        p.setPen(_pen(fink, 0.62))
        p.drawLine(QPointF(x - rx, y + 0.1), QPointF(x + rx, y + 0.1))
        return
    if happy and not wide:
        p.setPen(_pen(fink, 0.66))
        p.setBrush(Qt.NoBrush)
        arc = QtGui.QPainterPath(QPointF(x - rx, y + 0.3))
        arc.quadTo(QPointF(x, y - ry * 0.75), QPointF(x + rx, y + 0.3))
        p.drawPath(arc)
        return

    sclera = _ellipse(x, y, rx * 1.08, ry * 1.04)
    _wfill(p, sclera, "#ffffff", None)

    ix = x + look * 0.32
    grad = QtGui.QLinearGradient(QPointF(ix, y - ry * 0.85), QPointF(ix, y + ry * 0.9))
    grad.setColorAt(0.0, QtGui.QColor(c["eye_top"]))
    grad.setColorAt(0.56, QtGui.QColor(c["eye_mid"]))
    grad.setColorAt(1.0, QtGui.QColor(c["eye_bot"]))

    p.save()
    p.setClipPath(sclera, Qt.IntersectClip)
    _wfill(p, _ellipse(ix, y + 0.14, rx * 0.84, ry * 0.90), grad, c["eye_top"], 0.24)
    _wfill(p, _ellipse(ix, y + 0.10, rx * 0.40, ry * 0.44), c["eye_top"], None)
    p.setPen(_pen(c["eye_bot"], 0.34))
    p.setBrush(Qt.NoBrush)
    p.drawArc(QtCore.QRectF(ix - rx * 0.58, y - ry * 0.45, rx * 1.16, ry * 1.26), -150 * 16, 120 * 16)
    _wfill(p, _ellipse(ix + rx * 0.24, y - ry * 0.34, rx * 0.35, ry * 0.33), "#ffffff", None)
    _wfill(p, _ellipse(ix - rx * 0.32, y + ry * 0.30, rx * 0.15, ry * 0.15), "#ffffff", None)
    p.restore()

    lid = QtGui.QPainterPath(QPointF(x - rx * 1.08, y - ry * 0.25))
    lid.quadTo(QPointF(x, y - ry * 1.18), QPointF(x + rx * 1.12, y - ry * 0.36))
    lid.quadTo(QPointF(x, y - ry * 0.72), QPointF(x - rx * 1.08, y - ry * 0.25))
    _wfill(p, lid, c["lid_blue"], fink, 0.32)

    p.setPen(_pen(fink, 0.68))
    p.setBrush(Qt.NoBrush)
    lash = QtGui.QPainterPath(QPointF(x - rx * 1.16, y - ry * 0.20))
    lash.quadTo(QPointF(x, y - ry * 1.22), QPointF(x + rx * 1.24, y - ry * 0.36))
    p.drawPath(lash)


def _waifu_cap(p, c, hx, hy, cap_tilt):
    """Oversized white peaked officer cap with black shield, white-outlined cross, silver cord, and piped visor."""
    p.save()
    p.translate(hx - 0.2, hy - 2.65)
    p.rotate(cap_tilt)

    # Crown stays strictly inside y >= 0.7 across sit, walk, run, and hop
    crown = QtGui.QPainterPath(QPointF(-6.5, 0.35))
    crown.lineTo(QPointF(-8.2, -3.1))
    crown.quadTo(QPointF(-8.3, -4.6), QPointF(-6.6, -5.3))
    crown.quadTo(QPointF(-0.2, -7.0), QPointF(6.6, -5.3))
    crown.quadTo(QPointF(8.3, -4.6), QPointF(8.1, -3.0))
    crown.lineTo(QPointF(6.3, 0.25))
    crown.quadTo(QPointF(0.0, -0.65), QPointF(-6.5, 0.35))
    crown.closeSubpath()

    cg = QtGui.QLinearGradient(QPointF(-8.0, -6.8), QPointF(7.0, 0.5))
    cg.setColorAt(0.0, QtGui.QColor("#e8eef7"))
    cg.setColorAt(0.30, QtGui.QColor(c["coat"]))
    cg.setColorAt(0.80, QtGui.QColor("#f3f6fb"))
    cg.setColorAt(1.0, QtGui.QColor("#d4ddeb"))
    _wfill(p, crown, cg, c["outline"], 0.56)

    p.setPen(_pen(c["coat_shade"], 0.52))
    p.setBrush(Qt.NoBrush)
    ridge = QtGui.QPainterPath(QPointF(-7.5, -3.8))
    ridge.quadTo(QPointF(-0.2, -5.6), QPointF(7.5, -3.8))
    p.drawPath(ridge)

    visor = QtGui.QPainterPath(QPointF(-7.9, 0.82))
    visor.quadTo(QPointF(-4.4, 2.60), QPointF(1.25, 0.90))
    visor.quadTo(QPointF(-2.9, -0.28), QPointF(-6.8, 0.10))
    visor.closeSubpath()
    _wfill(p, visor, c["black"], c["outline"], 0.50)

    p.setPen(_pen("#ffffff", 0.34))
    p.setBrush(Qt.NoBrush)
    vtrim = QtGui.QPainterPath(QPointF(-7.1, 0.86))
    vtrim.quadTo(QPointF(-4.2, 2.02), QPointF(0.3, 0.84))
    p.drawPath(vtrim)

    fink = WAIFU["line"]
    shield = QtGui.QPainterPath(QPointF(-4.35, -0.32))
    shield.lineTo(QPointF(-4.65, -3.30))
    shield.quadTo(QPointF(-1.35, -5.05), QPointF(2.0, -3.30))
    shield.lineTo(QPointF(1.65, -0.32))
    shield.closeSubpath()
    _wfill(p, shield, c["black"], fink, 0.44)

    cx_s, cy_s = -1.35, -2.25
    p.setPen(_pen("#ffffff", 1.12))
    p.drawLine(QPointF(cx_s, cy_s - 1.25), QPointF(cx_s, cy_s + 1.15))
    p.drawLine(QPointF(cx_s - 1.28, cy_s - 0.05), QPointF(cx_s + 1.28, cy_s - 0.05))
    p.setPen(_pen(c["black"], 0.50))
    p.drawLine(QPointF(cx_s, cy_s - 1.08), QPointF(cx_s, cy_s + 0.98))
    p.drawLine(QPointF(cx_s - 1.10, cy_s - 0.05), QPointF(cx_s + 1.10, cy_s - 0.05))

    cord = QtGui.QPainterPath(QPointF(-6.7, 0.30))
    cord.quadTo(QPointF(-0.2, -0.52), QPointF(6.3, 0.24))
    p.setPen(_pen(fink, 0.86))
    p.drawPath(cord)
    p.setPen(_pen(c["silver"], 0.50))
    p.drawPath(cord)
    p.restore()

    rad = math.radians(cap_tilt)
    vx, vy = -6.6, 1.48
    return QPointF(hx - 0.2 + vx * math.cos(rad) - vy * math.sin(rad),
                   hy - 2.65 + vx * math.sin(rad) + vy * math.cos(rad))


def _waifu_head(p, c, hx, hy, blink, look, happy, closed=False, flustered=False, cap_tilt=-7.0):
    """Chibi face, royal-blue eyes, blush, bangs, and peaked cap; returns visor tip for brim-tip pose."""
    face = QtGui.QPainterPath(QPointF(hx - 5.1, hy - 1.8))
    face.cubicTo(QPointF(hx - 5.7, hy + 2.3), QPointF(hx - 3.2, hy + 4.8), QPointF(hx + 0.15, hy + 5.0))
    face.cubicTo(QPointF(hx + 3.4, hy + 4.8), QPointF(hx + 5.5, hy + 2.3), QPointF(hx + 5.05, hy - 1.8))
    face.quadTo(QPointF(hx, hy - 5.3), QPointF(hx - 5.1, hy - 1.8))
    face.closeSubpath()

    fgrad = QtGui.QLinearGradient(QPointF(hx, hy - 3.4), QPointF(hx, hy + 4.8))
    fgrad.setColorAt(0.0, QtGui.QColor(c["skin_shade"]))
    fgrad.setColorAt(0.24, QtGui.QColor(c["skin"]))
    fgrad.setColorAt(1.0, QtGui.QColor("#fff4ed"))
    _wfill(p, face, fgrad, c["outline"], 0.54)

    if flustered:
        bg = QtGui.QRadialGradient(QPointF(hx + 0.2, hy + 2.45), 4.3)
        bg.setColorAt(0.0, _alpha(c["blush"], 175))
        bg.setColorAt(1.0, _alpha(c["blush"], 0))
        p.save()
        p.setClipPath(face, Qt.IntersectClip)
        _wfill(p, _ellipse(hx + 0.2, hy + 2.45, 4.3, 1.8), bg, None)
        p.setPen(_pen("#e85d78", 0.28))
        for dx in (-2.9, -2.1, -1.3, 1.3, 2.1, 2.9):
            p.drawLine(QPointF(hx + dx - 0.25, hy + 2.75), QPointF(hx + dx + 0.2, hy + 2.05))
        p.restore()
    else:
        bc = _alpha(c["blush"], 140 if happy else 88)
        _wfill(p, _ellipse(hx - 2.75, hy + 2.35, 0.96, 0.46), bc, None)
        _wfill(p, _ellipse(hx + 3.20, hy + 2.35, 0.90, 0.44), bc, None)

    _waifu_eye(p, c, hx - 1.72, hy + 1.10, 1.44, 1.60, look, blink, happy, closed, wide=flustered)
    _waifu_eye(p, c, hx + 2.20, hy + 1.10, 1.38, 1.56, look, blink, happy, closed, wide=flustered)

    if closed:
        p.setPen(_pen(c["mouth"], 0.44))
        p.drawLine(QPointF(hx - 0.1, hy + 3.45), QPointF(hx + 0.75, hy + 3.45))
    elif flustered:
        wavy = QtGui.QPainterPath(QPointF(hx - 1.32, hy + 3.45))
        wavy.quadTo(QPointF(hx - 0.82, hy + 2.95), QPointF(hx - 0.34, hy + 3.35))
        wavy.quadTo(QPointF(hx + 0.14, hy + 2.95), QPointF(hx + 0.64, hy + 3.35))
        wavy.quadTo(QPointF(hx + 1.12, hy + 2.95), QPointF(hx + 1.52, hy + 3.35))
        wavy.quadTo(QPointF(hx + 1.48, hy + 4.05), QPointF(hx + 0.92, hy + 3.95))
        wavy.quadTo(QPointF(hx + 0.28, hy + 4.15), QPointF(hx - 0.24, hy + 3.95))
        wavy.quadTo(QPointF(hx - 0.92, hy + 4.15), QPointF(hx - 1.32, hy + 3.45))
        wavy.closeSubpath()
        _wfill(p, wavy, c["mouth_fill"], c["mouth"], 0.38)
    elif happy:
        smile = QtGui.QPainterPath(QPointF(hx - 0.45, hy + 3.15))
        smile.quadTo(QPointF(hx + 0.35, hy + 4.15), QPointF(hx + 1.15, hy + 3.15))
        smile.closeSubpath()
        _wfill(p, smile, c["mouth_fill"], c["mouth"], 0.36)
    else:
        smirk = QtGui.QPainterPath(QPointF(hx - 0.25, hy + 3.40))
        smirk.quadTo(QPointF(hx + 0.45, hy + 3.68), QPointF(hx + 1.05, hy + 3.15))
        p.setPen(_pen(c["mouth"], 0.48))
        p.setBrush(Qt.NoBrush)
        p.drawPath(smirk)

    bgrad = QtGui.QLinearGradient(QPointF(hx, hy - 5.6), QPointF(hx, hy + 6.3))
    bgrad.setColorAt(0.0, QtGui.QColor(c["hair_hi"]))
    bgrad.setColorAt(0.55, QtGui.QColor(c["hair"]))
    bgrad.setColorAt(1.0, QtGui.QColor(c["hair_shade"]))

    bangs = QtGui.QPainterPath(QPointF(hx - 5.8, hy - 2.2))
    bangs.quadTo(QPointF(hx, hy - 6.4), QPointF(hx + 5.7, hy - 2.2))
    bangs.cubicTo(QPointF(hx + 6.5, hy + 1.0), QPointF(hx + 6.1, hy + 4.5), QPointF(hx + 5.1, hy + 7.0))
    bangs.quadTo(QPointF(hx + 4.3, hy + 3.7), QPointF(hx + 4.35, hy + 0.5))
    bangs.quadTo(QPointF(hx + 3.3, hy - 1.1), QPointF(hx + 2.30, hy + 0.0))
    bangs.quadTo(QPointF(hx + 1.70, hy - 1.5), QPointF(hx + 0.20, hy + 1.30))
    bangs.quadTo(QPointF(hx - 0.85, hy - 1.3), QPointF(hx - 1.80, hy + 0.2))
    bangs.quadTo(QPointF(hx - 2.85, hy - 1.1), QPointF(hx - 4.10, hy + 0.5))
    bangs.quadTo(QPointF(hx - 4.3, hy + 3.7), QPointF(hx - 5.2, hy + 7.2))
    bangs.cubicTo(QPointF(hx - 6.6, hy + 4.4), QPointF(hx - 6.6, hy + 0.8), QPointF(hx - 5.8, hy - 2.2))
    bangs.closeSubpath()
    _wfill(p, bangs, bgrad, c["outline"], 0.52)

    p.save()
    p.setClipPath(bangs, Qt.IntersectClip)
    shine = QtGui.QPainterPath(QPointF(hx - 4.4, hy - 2.3))
    shine.quadTo(QPointF(hx, hy - 4.1), QPointF(hx + 4.4, hy - 2.1))
    shine.quadTo(QPointF(hx, hy - 3.0), QPointF(hx - 4.4, hy - 2.3))
    _wfill(p, shine, _alpha("#ffffff", 215), None)
    p.restore()

    return _waifu_cap(p, c, hx, hy, cap_tilt)


def _waifu_ice_crystal(p, c, cx, cy, r=2.1, spin=0.0):
    """Spinning hexagonal ice snowflake crystal conjured in play pose."""
    p.save()
    p.translate(cx, cy)
    p.rotate(math.degrees(spin))
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(c["ice"], 85))
    p.drawEllipse(QPointF(0.0, 0.0), r * 1.35, r * 1.35)
    pts = [(r * math.cos(math.pi / 3.0 * k - math.pi / 2.0),
            r * math.sin(math.pi / 3.0 * k - math.pi / 2.0)) for k in range(6)]
    grad = QtGui.QLinearGradient(QPointF(-r, -r), QPointF(r, r))
    grad.setColorAt(0.0, QtGui.QColor(c["ice_hi"]))
    grad.setColorAt(0.55, QtGui.QColor(c["ice"]))
    grad.setColorAt(1.0, QtGui.QColor(c["ice_deep"]))
    _wfill(p, _poly(*pts), grad, c["ice_deep"], 0.42)
    p.setPen(_pen("#ffffff", 0.36))
    for k in range(3):
        a = math.pi / 3.0 * k
        p.drawLine(QPointF(-r * 0.65 * math.cos(a), -r * 0.65 * math.sin(a)),
                   QPointF(r * 0.65 * math.cos(a), r * 0.65 * math.sin(a)))
    p.restore()


def _waifu(p, pose, t, blink, look, happy, dark):
    c = dict(WAIFU, outline=WAIFU["line_dark"] if dark else WAIFU["line"])
    if pose == "sleep":  # curled up dozing with cap tipped forward
        nod = 0.2 * math.sin(t * 1.6)
        hx, hy = 15.8, 12.8 + nod
        cx, top = hx, hy + 4.3
        _waifu_hair_back(p, c, hx, hy, -0.4, 23.4, spread=0.94)
        skirt = QtGui.QPainterPath(QPointF(cx - 2.1, top))
        skirt.lineTo(QPointF(cx + 2.1, top))
        skirt.quadTo(QPointF(cx + 3.6, top + 3.1), QPointF(cx + 5.2, 23.4))
        skirt.quadTo(QPointF(cx, 23.9), QPointF(cx - 5.2, 23.4))
        skirt.quadTo(QPointF(cx - 3.6, top + 3.1), QPointF(cx - 2.1, top))
        skirt.closeSubpath()
        _wfill(p, skirt, c["coat"], c["outline"], 0.50)
        _wfill(p, _rrect(cx - 3.0, top + 1.75, 6.0, 0.70, 0.18), c["black"], WAIFU["line"], 0.34)
        _waifu_arm(p, c, cx - 1.8, top + 0.55, 36.0, 2.7)
        _waifu_arm(p, c, cx + 1.8, top + 0.55, -24.0, 2.7)
        p.save()
        p.translate(hx, hy + 3.8)
        p.rotate(8.0 + 1.2 * math.sin(t * 1.6))
        p.translate(-hx, -(hy + 3.8))
        _waifu_head(p, c, hx, hy, False, 0.0, False, closed=True, cap_tilt=-12.0)
        p.restore()
        return

    if pose == "play":  # casting a spinning ice crystal with rapier ready at hip
        hx, hy = 14.0, 10.55
        top, hem, legs_top = hy + 4.45, 19.8, 19.3
        sway = -1.4 + 0.35 * math.sin(t * 3.5)
        _waifu_hair_back(p, c, hx, hy, sway, 23.3, spread=0.92)
        _waifu_rapier(p, c, hx, top + 2.0, tilt=6.0 + 3.0 * math.sin(t * 6.0))
        _waifu_arm(p, c, hx - 2.0, top + 0.5, -24.0, 3.0)
        _waifu_legs(p, c, hx, legs_top, None, 0.0)
        _waifu_uniform(p, c, hx, top, hem, flare=0.4)
        hand = _waifu_arm(p, c, hx + 2.0, top + 0.5, 80.0, 3.6)
        _waifu_head(p, c, hx, hy, blink, 0.6, True, cap_tilt=-6.0)
        pulse = 0.88 + 0.16 * math.sin(t * 5.0)
        _waifu_ice_crystal(p, c, hand.x() + 3.0, hand.y() - 0.7, r=2.1, spin=t * 2.0)
        _waifu_sparkle(p, hand.x() + 1.3, hand.y() - 3.1, 0.98 * pulse)
        _waifu_sparkle(p, hand.x() + 4.9, hand.y() + 1.4, 0.75 * pulse)
        return

    hx, hy = 16.0, 10.55
    top, hem, legs_top = hy + 4.45, 19.8, 19.3

    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.45 if run else 0.26) * abs(math.sin(phase))
        swing = (36.0 if run else 20.0) * math.sin(phase)
        sway = (-3.4 if run else -1.2) - 0.5 * math.sin(phase * 2)
        if run:
            p.save()
            p.translate(16.0, 24.0)
            p.rotate(8.5)
            p.translate(-16.0, -24.0)
        _waifu_hair_back(p, c, hx, hy - bob, sway, 22.0 if run else 23.2, spread=0.95)
        _waifu_rapier(p, c, hx, top + 2.0 - bob, tilt=14.0 if run else 5.0)
        _waifu_arm(p, c, hx - 2.0, top + 0.5 - bob, -18.0 - swing, 3.1)
        _waifu_legs(p, c, hx, legs_top - bob, phase, 1.45 if run else 0.9)
        _waifu_uniform(p, c, hx, top - bob, hem - bob, flare=1.2 if run else 0.4)
        _waifu_arm(p, c, hx + 2.0, top + 0.5 - bob, 18.0 + swing, 3.1)
        _waifu_head(p, c, hx, hy - bob, blink, 0.35 if run else look, happy, cap_tilt=-7.0)
        if run:
            _waifu_sparkle(p, hx - 8.8, hy + 4.5, 0.9)
            p.restore()
        return

    if pose == "hop":  # flustered blushing jump when clicked
        lift = 0.72
        sway = 0.5 * math.sin(t * 2.5)
        _waifu_hair_back(p, c, hx, hy - lift, sway, 22.6, spread=1.02)
        _waifu_rapier(p, c, hx, top + 2.0 - lift, tilt=-5.0)
        _waifu_arm(p, c, hx - 2.0, top + 0.5 - lift, -124.0, 3.0)
        _waifu_legs(p, c, hx, legs_top - lift, None, 0.0)
        _waifu_uniform(p, c, hx, top - lift, hem - lift, flare=0.7)
        _waifu_arm(p, c, hx + 2.0, top + 0.5 - lift, 124.0, 3.0)
        _waifu_head(p, c, hx, hy - lift, False, 0.0, True, flustered=True, cap_tilt=-5.0)
        _waifu_sparkle(p, hx - 8.0, hy - 3.2, 1.0, "#ffffff", "#ff8fb1")
        _waifu_sparkle(p, hx + 8.4, hy - 2.2, 0.92, "#ffffff", "#ff8fb1")
        paint_heart(p, QPointF(hx + 7.6, hy - 5.4), 3.0, 0.95)
        return

    # sit (standing at ease, left gloved hand tipping her cap visor)
    sway = 0.4 * math.sin(t * 1.8)
    _waifu_hair_back(p, c, hx, hy, sway, 23.3, spread=1.04)
    _waifu_rapier(p, c, hx, top + 2.0, tilt=0.0)
    _waifu_legs(p, c, hx, legs_top, None, 0.0)
    _waifu_uniform(p, c, hx, top, hem, flare=0.25)
    _waifu_arm(p, c, hx + 2.0, top + 0.5, 16.0, 3.0)
    brim_pt = _waifu_head(p, c, hx, hy, blink, look, happy, cap_tilt=-8.0)
    _waifu_arm(p, c, hx - 2.05, top + 0.45, 0.0, bend_to=brim_pt)
    _waifu_sparkle(p, hx + 8.2, hy + 1.0, 0.85)


# ---------------------------------------------------------------------------------------------- wolf chibi
# a chibi dark-espresso wolf-girl: tall fluffy pointy wolf ears with warm chestnut inner tufts, bushy wagging dark wolf
# tail, lush layered dark hair fanning out behind her, warm golden-tan face with iconic big round hollow-outlined eyes
# (tiny outer lash ticks) and a tiny ^ mouth, dark-espresso chibi bodysuit with a tiny white chest puff, and a golden
# chicken drumstick toy.
WOLF_LINE = 0.52


def _wffill(p, path, fill, line, width=WOLF_LINE):
    p.setBrush(QtGui.QColor(fill))
    p.setPen(_pen(line, width) if line else Qt.NoPen)
    p.drawPath(path)


def _wfstroke(p, path, color, width, line):
    p.setBrush(Qt.NoBrush)
    if line:
        p.setPen(_pen(line, width + 2 * WOLF_LINE))
        p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)


def _wolf_tail(p, c, bx, by, t, pose, happy):
    """Bushy fluffy dark-espresso wolf tail peeking out behind her on the left, wagging with mood."""
    if pose == "sleep":
        # curled snugly low beside her as she sleeps
        tail = QtGui.QPainterPath(QPointF(bx, by))
        tail.cubicTo(QPointF(bx - 3.6, by + 0.8), QPointF(bx - 6.8, by - 0.6), QPointF(bx - 7.8, by - 3.0))
        tail.quadTo(QPointF(bx - 6.0, by - 3.4), QPointF(bx - 5.2, by - 2.4))
        tail.quadTo(QPointF(bx - 4.0, by - 3.5), QPointF(bx - 1.6, by - 2.2))
        tail.quadTo(QPointF(bx - 0.4, by - 1.2), QPointF(bx, by))
        tail.closeSubpath()
        _wffill(p, tail, c["hair"], c["line"])
        p.setPen(_pen(c["tail_tip"], 0.48))
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(bx - 5.8, by - 1.8), QPointF(bx - 3.6, by - 1.1))
        return
    fast = happy or pose in ("run", "play", "bow", "hop", "happy")
    wag = math.sin(t * (14.0 if fast else 4.2)) * (16.0 if fast else 7.5)
    base_ang = -10.0 if pose == "run" else (12.0 if pose in ("play", "bow", "hop", "happy") else 0.0)
    p.save()
    p.translate(bx, by)
    p.rotate(base_ang + wag)
    # plush tufted wolf tail silhouette curving upward-left
    tail = QtGui.QPainterPath(QPointF(0.0, 0.4))
    tail.cubicTo(QPointF(-3.4, 0.8), QPointF(-6.4, -1.6), QPointF(-7.2, -5.2))
    tail.quadTo(QPointF(-5.6, -5.6), QPointF(-4.6, -4.6))
    tail.quadTo(QPointF(-5.2, -6.2), QPointF(-3.8, -6.8))
    tail.cubicTo(QPointF(-2.2, -5.2), QPointF(-1.8, -2.6), QPointF(0.4, -1.4))
    tail.closeSubpath()
    _wffill(p, tail, c["hair"], c["line"])
    # subtle warm chestnut-espresso fur tuft sheen near tail tip
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["tail_tip"], 0.55))
    tuft = QtGui.QPainterPath(QPointF(-5.8, -4.4))
    tuft.quadTo(QPointF(-4.4, -3.0), QPointF(-2.6, -2.0))
    p.drawPath(tuft)
    p.restore()


def _wolf_hair_back_path(hx, hy, sway, end_y=22.4) -> QtGui.QPainterPath:
    """Long layered dark-espresso hair fanning out behind her head and body with jagged chibi tips."""
    s = sway
    y_mid = hy + 5.8
    hair = QtGui.QPainterPath(QPointF(hx - 5.4, hy - 2.6))
    hair.cubicTo(QPointF(hx - 7.8, hy + 0.6), QPointF(hx - 7.6, hy + 2.6), QPointF(hx - 9.2 + 0.25 * s, hy + 3.4))
    hair.quadTo(QPointF(hx - 7.4 + 0.2 * s, hy + 4.4), QPointF(hx - 7.8 + 0.3 * s, y_mid))
    hair.cubicTo(QPointF(hx - 9.4 + 0.5 * s, hy + 8.6), QPointF(hx - 10.6 + 0.8 * s, end_y - 2.8),
                 QPointF(hx - 11.2 + s, end_y - 1.6))
    hair.quadTo(QPointF(hx - 9.2 + 0.9 * s, end_y - 0.6), QPointF(hx - 8.2 + 0.85 * s, end_y))
    hair.quadTo(QPointF(hx - 6.6 + 0.75 * s, end_y - 1.3), QPointF(hx - 5.2 + 0.65 * s, end_y + 0.2))
    hair.quadTo(QPointF(hx - 3.4 + 0.4 * s, end_y - 1.4), QPointF(hx - 1.2 + 0.2 * s, end_y - 0.8))
    hair.lineTo(QPointF(hx + 2.0 + 0.2 * s, end_y - 0.8))
    hair.quadTo(QPointF(hx + 4.2 + 0.35 * s, end_y - 1.3), QPointF(hx + 5.6 + 0.55 * s, end_y - 0.1))
    hair.quadTo(QPointF(hx + 7.2 + 0.6 * s, end_y - 1.2), QPointF(hx + 8.8 + 0.75 * s, end_y - 1.4))
    hair.quadTo(QPointF(hx + 7.6 + 0.5 * s, end_y - 3.2), QPointF(hx + 9.4 + 0.45 * s, hy + 8.8))
    hair.quadTo(QPointF(hx + 7.4 + 0.25 * s, y_mid + 1.2), QPointF(hx + 8.2 + 0.15 * s, hy + 4.6))
    hair.quadTo(QPointF(hx + 6.8, hy + 3.2), QPointF(hx + 7.8, hy + 2.0))
    hair.cubicTo(QPointF(hx + 6.8, hy - 0.2), QPointF(hx + 6.4, hy - 1.8), QPointF(hx + 5.2, hy - 2.8))
    hair.closeSubpath()
    return hair


def _wolf_hair_back(p, c, hx, hy, sway, end_y=22.4):
    """Draw the fanning layered back hair with subtle warm-espresso layer strokes."""
    s = sway
    hair = _wolf_hair_back_path(hx, hy, sway, end_y)
    _wffill(p, hair, c["hair"], c["line"])
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["hair_hi"], 0.42))
    for k, dx_end in ((-6.8, -1.6), (-4.8, -0.9), (5.2, 1.0)):
        strand = QtGui.QPainterPath(QPointF(hx + k, hy + 4.2))
        strand.quadTo(QPointF(hx + k + dx_end * 0.5 + 0.4 * s, hy + 8.2),
                      QPointF(hx + k + dx_end + 0.75 * s, end_y - 1.8))
        p.drawPath(strand)


def _wolf_ear_paths(hx, hy, droop=0.0):
    """Tall fluffy pointy wolf ears and scalloped warm chestnut inner ear tuft paths."""
    le = QtGui.QPainterPath(QPointF(hx - 5.6, hy - 2.3))
    le.quadTo(QPointF(hx - 6.4, hy - 6.0 + droop), QPointF(hx - 5.2, hy - 9.0 + droop))
    le.quadTo(QPointF(hx - 2.6, hy - 7.2 + droop * 0.6), QPointF(hx - 1.1, hy - 4.7))
    le.closeSubpath()
    li = QtGui.QPainterPath(QPointF(hx - 4.9, hy - 3.3))
    li.quadTo(QPointF(hx - 5.3, hy - 5.8 + droop * 0.8), QPointF(hx - 4.5, hy - 7.3 + droop * 0.9))
    li.lineTo(QPointF(hx - 3.7, hy - 6.1 + droop * 0.7))
    li.lineTo(QPointF(hx - 3.2, hy - 6.8 + droop * 0.7))
    li.lineTo(QPointF(hx - 2.7, hy - 5.8 + droop * 0.5))
    li.lineTo(QPointF(hx - 1.9, hy - 4.7))
    li.closeSubpath()
    re = QtGui.QPainterPath(QPointF(hx + 1.1, hy - 4.7))
    re.quadTo(QPointF(hx + 2.8, hy - 7.2 + droop * 0.6), QPointF(hx + 5.2, hy - 9.0 + droop))
    re.quadTo(QPointF(hx + 6.4, hy - 6.0 + droop), QPointF(hx + 5.6, hy - 2.3))
    re.closeSubpath()
    ri = QtGui.QPainterPath(QPointF(hx + 1.9, hy - 4.7))
    ri.lineTo(QPointF(hx + 2.7, hy - 5.8 + droop * 0.5))
    ri.lineTo(QPointF(hx + 3.2, hy - 6.8 + droop * 0.7))
    ri.lineTo(QPointF(hx + 3.7, hy - 6.1 + droop * 0.7))
    ri.lineTo(QPointF(hx + 4.5, hy - 7.3 + droop * 0.9))
    ri.quadTo(QPointF(hx + 5.3, hy - 5.8 + droop * 0.8), QPointF(hx + 4.9, hy - 3.3))
    ri.closeSubpath()
    return le, li, re, ri


def _wolf_eyes(p, c, spots, blink, happy, closed):
    """Signature big round hollow/outlined cartoon eyes filled with skin tone + tiny outer lash ticks."""
    ink = c["ink"]
    if closed or blink or happy:
        p.setPen(_pen(ink, 0.58))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            arc = QtGui.QPainterPath(QPointF(x - 1.3, y + 0.1))
            if happy and not closed and not blink:  # cheerful ^ ^
                arc.quadTo(QPointF(x, y - 1.45), QPointF(x + 1.3, y + 0.1))
            elif closed:  # peaceful sleeping u u
                arc.quadTo(QPointF(x, y + 1.1), QPointF(x + 1.3, y + 0.1))
            else:  # quick blink - -
                arc.lineTo(QPointF(x + 1.3, y + 0.1))
            p.drawPath(arc)
        return
    # signature big hollow outlined cartoon circles with tiny outer lash tick
    for idx, (x, y) in enumerate(spots):
        rx, ry = 1.48, 1.56
        p.setBrush(QtGui.QColor(c["skin"]))
        p.setPen(_pen(ink, 0.52))
        p.drawEllipse(QPointF(x, y), rx, ry)
        side = -1.0 if idx == 0 else 1.0
        p.setPen(_pen(ink, 0.48))
        p.drawLine(QPointF(x + side * 1.0, y - 1.15), QPointF(x + side * 1.55, y - 1.62))


def _wolf_head(p, c, hx, hy, blink, look, happy, closed=False, droop=0.0):
    """Fluffy wolf ears, unified outer hair silhouette (seam-free on dark themes), golden-tan face, hollow eyes + ^ mouth, bangs."""
    dx = 0.55 * look
    le, li, re, ri = _wolf_ear_paths(hx, hy, droop=droop)
    hood = QtGui.QPainterPath(QPointF(hx - 5.6, hy - 2.4))
    hood.cubicTo(QPointF(hx - 4.4, hy - 5.6), QPointF(hx + 4.4, hy - 5.6), QPointF(hx + 5.6, hy - 2.4))
    hood.cubicTo(QPointF(hx + 6.8, hy + 0.0), QPointF(hx + 6.9, hy + 2.0), QPointF(hx + 8.0, hy + 2.8))
    hood.quadTo(QPointF(hx + 6.1, hy + 3.6), QPointF(hx + 4.4, hy + 3.0))
    hood.quadTo(QPointF(hx, hy + 4.0), QPointF(hx - 4.4, hy + 3.0))
    hood.quadTo(QPointF(hx - 6.2, hy + 3.6), QPointF(hx - 8.2, hy + 2.8))
    hood.cubicTo(QPointF(hx - 6.9, hy + 1.8), QPointF(hx - 6.8, hy + 0.0), QPointF(hx - 5.6, hy - 2.4))
    hood.closeSubpath()
    silhouette = hood.united(le).united(re)
    _wffill(p, silhouette, c["hair"], c["line"])
    _wffill(p, li, c["ear_inner"], None)
    _wffill(p, ri, c["ear_inner"], None)
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["hair_hi"], 0.45))
    hi = QtGui.QPainterPath(QPointF(hx - 3.6, hy - 3.5))
    hi.quadTo(QPointF(hx, hy - 4.6), QPointF(hx + 3.6, hy - 3.5))
    p.drawPath(hi)
    face = QtGui.QPainterPath(QPointF(hx - 5.1, hy + 0.3))
    face.cubicTo(QPointF(hx - 5.2, hy - 3.6), QPointF(hx + 5.2, hy - 3.6), QPointF(hx + 5.2, hy + 0.3))
    face.cubicTo(QPointF(hx + 5.3, hy + 3.8), QPointF(hx + 2.8, hy + 4.7), QPointF(hx + 0.2, hy + 4.7))
    face.cubicTo(QPointF(hx - 2.6, hy + 4.7), QPointF(hx - 5.1, hy + 3.8), QPointF(hx - 5.1, hy + 0.3))
    face.closeSubpath()
    _wffill(p, face, c["skin"], c["ink"], 0.44)
    if happy and not closed:
        for bx in (hx - 2.9 + dx * 0.45, hx + 3.7 + dx * 0.45):
            _wffill(p, _ellipse(bx, hy + 2.75, 0.82, 0.4), c["cheek"], None)
    _wolf_eyes(p, c, ((hx - 1.45 + dx, hy + 1.05), (hx + 2.35 + dx, hy + 1.05)), blink, happy, closed)
    mx, my = hx + 0.45 + dx * 0.35, hy + 3.35
    p.setPen(_pen(c["ink"], 0.48))
    if happy and not closed:
        mouth = QtGui.QPainterPath(QPointF(mx - 0.65, my - 0.1))
        mouth.quadTo(QPointF(mx, my + 0.92), QPointF(mx + 0.65, my - 0.1))
        mouth.closeSubpath()
        p.setBrush(QtGui.QColor(c["mouth_open"]))
        p.drawPath(mouth)
    else:
        p.setBrush(Qt.NoBrush)
        p.drawPolyline([QPointF(mx - 0.52, my + 0.32), QPointF(mx, my - 0.22), QPointF(mx + 0.52, my + 0.32)])
    bangs = QtGui.QPainterPath(QPointF(hx - 5.4, hy - 2.3))
    bangs.cubicTo(QPointF(hx - 4.0, hy - 5.0), QPointF(hx + 4.0, hy - 5.0), QPointF(hx + 5.4, hy - 2.3))
    for x, y in (
            (hx + 5.9, hy + 2.4),
            (hx + 5.1, hy + 0.9),
            (hx + 4.5, hy - 0.9),
            (hx + 2.8, hy - 3.0),
            (hx + 1.3, hy - 0.8),
            (hx + 0.45, hy + 0.65),
            (hx - 0.35, hy - 0.1),
            (hx - 0.85, hy - 1.0),
            (hx - 2.2, hy - 3.0),
            (hx - 4.0, hy - 0.9),
            (hx - 4.9, hy + 0.9),
            (hx - 5.8, hy + 2.4),
    ):
        bangs.lineTo(QPointF(x, y))
    bangs.closeSubpath()
    _wffill(p, bangs, c["hair"], None)


def _wolf_arm(p, c, sx, sy, angle, length=3.4):
    """Cute tapered dark-espresso chibi arm from (*sx*, *sy*) at *angle* degrees forward of straight down."""
    a = math.radians(angle)
    ux, uy = math.sin(a), math.cos(a)
    end = QPointF(sx + length * ux, sy + length * uy)
    arm = QtGui.QPainterPath(QPointF(sx, sy))
    arm.lineTo(end)
    _wfstroke(p, arm, c["body"], 1.38, c["body_line"])


def _wolf_legs(p, c, xs, top, phase, swing, lift=0.0):
    """Cute tapered chibi dark-espresso legs/feet from *top* to ground."""
    for k, x in enumerate(xs):
        dx = 0.0 if phase is None else swing * math.sin(phase + (math.pi if k % 2 else 0.0))
        foot_y = 23.6 - lift - (0.35 * max(0.0, math.sin(phase + (math.pi if k % 2 else 0.0))) if phase is not None else 0.0)
        leg = QtGui.QPainterPath(QPointF(x + dx - 0.92, top))
        leg.lineTo(QPointF(x + dx + 0.92, top))
        leg.quadTo(QPointF(x + dx + 0.85, (top + foot_y) * 0.5), QPointF(x + dx + 0.55, foot_y))
        leg.quadTo(QPointF(x + dx, foot_y + 0.3), QPointF(x + dx - 0.55, foot_y))
        leg.quadTo(QPointF(x + dx - 0.85, (top + foot_y) * 0.5), QPointF(x + dx - 0.92, top))
        leg.closeSubpath()
        _wffill(p, leg, c["body"], c["body_line"])


def _wolf_emblem(p, c, ex, ey):
    """Tiny white chest tuft/puff emblem."""
    puff = _ellipse(ex, ey, 0.72, 0.62).united(_ellipse(ex - 0.32, ey - 0.2, 0.42, 0.42)).united(
        _ellipse(ex + 0.32, ey - 0.2, 0.42, 0.42))
    _wffill(p, puff, c["emblem"], None)


def _wolf_body(p, c, cx, top, hem):
    """Cute pear-shaped chibi dark-espresso bodysuit with tiny white chest puff."""
    body = QtGui.QPainterPath(QPointF(cx - 1.7, top))
    body.lineTo(QPointF(cx + 1.7, top))
    body.cubicTo(QPointF(cx + 2.3, top + 1.8), QPointF(cx + 3.2, hem - 1.8), QPointF(cx + 2.9, hem))
    body.quadTo(QPointF(cx, hem + 0.7), QPointF(cx - 2.9, hem))
    body.cubicTo(QPointF(cx - 3.2, hem - 1.8), QPointF(cx - 2.3, top + 1.8), QPointF(cx - 1.7, top))
    body.closeSubpath()
    _wffill(p, body, c["body"], c["body_line"])
    _wolf_emblem(p, c, cx + 0.35, top + 2.05)


def _wolf_seated(p, c, hx, hy, sway, t, pose, happy):
    """Seated cozy posture with bushy wolf tail, fanning hair draped around her, and cute tucked chibi body."""
    _wolf_tail(p, c, hx - 7.8, 22.0, t, pose, happy)
    _wolf_hair_back(p, c, hx, hy, sway, end_y=23.5)
    cx, top = hx - 0.2, hy + 4.3
    _wffill(p, _ellipse(cx - 2.2, 23.2, 1.3, 0.72), c["body"], c["body_line"])
    _wffill(p, _ellipse(cx + 2.6, 23.2, 1.3, 0.72), c["body"], c["body_line"])
    torso = QtGui.QPainterPath(QPointF(cx - 1.8, top))
    torso.lineTo(QPointF(cx + 1.8, top))
    torso.cubicTo(QPointF(cx + 2.8, top + 2.0), QPointF(cx + 3.8, 22.8), QPointF(cx + 3.2, 23.4))
    torso.quadTo(QPointF(cx, 23.9), QPointF(cx - 3.2, 23.4))
    torso.cubicTo(QPointF(cx - 3.8, 22.8), QPointF(cx - 2.8, top + 2.0), QPointF(cx - 1.8, top))
    torso.closeSubpath()
    _wffill(p, torso, c["body"], c["body_line"])
    _wolf_emblem(p, c, cx + 0.35, top + 2.0)
    return cx, top


def _wolf(p, pose, t, blink, look, happy, dark):
    c = dict(WOLF, line=WOLF["line_dark"], body_line=WOLF["body_line_dark"]) if dark else dict(WOLF, body_line=WOLF["line"])
    if pose == "sleep":  # seated, dozing peacefully with curled wolf tail and head gently nodding
        nod = 0.28 * math.sin(t * 1.6)
        hx, hy = 16.8, 12.2 + nod
        cx, top = _wolf_seated(p, c, hx, hy, 0.0, t, pose, False)
        _wolf_arm(p, c, cx - 1.8, top + 0.9, 36.0, 2.8)
        _wolf_arm(p, c, cx + 1.8, top + 0.9, -22.0, 2.8)
        p.save()
        p.translate(hx, hy + 4.0)
        p.rotate(9.0)
        p.translate(-hx, -(hy + 4.0))
        _wolf_head(p, c, hx, hy, False, 0.0, False, closed=True, droop=0.9)
        p.restore()
        return
    if pose in ("play", "bow"):  # playful bow/crouch wagging tail and patting toward her golden chicken drumstick
        pat = max(0.0, math.sin(t * 9.0)) * 2.1
        hx, hy = 16.4, 11.6 + 0.22 * math.sin(t * 9.0)
        cx, top = _wolf_seated(p, c, hx, hy, -0.7 + 0.6 * math.sin(t * 3.5), t, pose, True)
        _wolf_arm(p, c, cx - 1.8, top + 0.9, -28.0, 3.0)
        reach = QtGui.QPainterPath(QPointF(cx + 1.8, top + 0.9))
        reach.quadTo(QPointF(cx + 5.6, top + 1.8), QPointF(cx + 8.6, 22.0 - pat))
        _wfstroke(p, reach, c["body"], 1.38, c["body_line"])
        p.save()
        p.translate(hx, hy + 3.8)
        p.rotate(6.0)
        p.translate(-hx, -(hy + 3.8))
        _wolf_head(p, c, hx, hy, blink, look, True)
        p.restore()
        return
    hx, hy = 17.0, 9.9
    top, hem, legs_top = hy + 4.3, 20.1, 19.3
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.55 if run else 0.32) * abs(math.sin(phase))
        swing = (42.0 if run else 24.0) * math.sin(phase)
        sway = (-2.4 if run else -0.8) - 0.35 * math.sin(phase * 2)
        if run:
            p.save()
            p.translate(17.2, 24.0)
            p.rotate(9.0)
            p.translate(-17.2, -24.0)
        _wolf_tail(p, c, hx - 7.8, 19.8 - bob, t, pose, happy or run)
        _wolf_hair_back(p, c, hx, hy - bob, sway, 21.4 if run else 22.4)
        _wolf_arm(p, c, hx - 2.0, top + 0.9 - bob, -22.0 - swing, 3.3)
        _wolf_legs(p, c, (hx - 1.35, hx + 1.35), legs_top - bob, phase, 1.55 if run else 0.95)
        _wolf_body(p, c, hx, top - bob, hem - bob)
        _wolf_arm(p, c, hx + 2.0, top + 0.9 - bob, 22.0 + swing, 3.3)
        _wolf_head(p, c, hx, hy - bob, blink, look, happy)
        if run:
            p.restore()
        return
    if pose == "happy":  # joyful bouncy cheer with fast-wagging wolf tail
        bounce = 0.45 * abs(math.sin(t * 7.0))
        tilt = 4.0 * math.sin(t * 7.0)
        wave = 16.0 * math.sin(t * 10.0)
        p.save()
        p.translate(17.0, 23.6)
        p.rotate(tilt)
        p.translate(-17.0, -23.6)
        _wolf_tail(p, c, hx - 7.8, 20.0 - bounce, t, pose, True)
        _wolf_hair_back(p, c, hx, hy - bounce, 0.7 * math.sin(t * 7.0), 22.0)
        _wolf_arm(p, c, hx - 2.0, top + 0.8 - bounce, -118.0 + wave, 3.5)
        _wolf_legs(p, c, (hx - 1.35, hx + 1.35), legs_top - bounce, None, 0.0, lift=0.2)
        _wolf_body(p, c, hx, top - bounce, hem - bounce)
        _wolf_arm(p, c, hx + 2.0, top + 0.8 - bounce, 118.0 - wave, 3.5)
        _wolf_head(p, c, hx, hy - bounce, False, look, True)
        p.restore()
        return
    # sit (iconic standing chibi pose, gently wagging wolf tail) and hop (both arms raised in delight)
    hop = pose == "hop"
    sway = 0.45 * math.sin(t * 1.8)
    _wolf_tail(p, c, hx - 7.8, 20.2 - (0.5 if hop else 0.0), t, pose, happy or hop)
    _wolf_hair_back(p, c, hx, hy, sway, 21.8 if hop else 22.5)
    _wolf_arm(p, c, hx - 2.0, top + 0.9, -128.0 if hop else -34.0, 3.4)
    _wolf_legs(p, c, (hx - 1.35, hx + 1.35), legs_top, None, 0.0, lift=0.5 if hop else 0.0)
    _wolf_body(p, c, hx, top, hem)
    _wolf_arm(p, c, hx + 2.0, top + 0.9, 128.0 if hop else 34.0 + 3.5 * math.sin(t * 1.4), 3.4)
    _wolf_head(p, c, hx, hy, blink, look, happy or hop)


# ---------------------------------------------------------------------------------------------- hats & accessories
HATS = ("none", "hardhat", "crown", "bow", "shades")
EMOTES = ("heart", "note", "star", "huh", "focus", "sparkle")


def _rot_pt(x: float, y: float, ox: float, oy: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = x - ox, y - oy
    return ox + dx * ca - dy * sa, oy + dx * sa + dy * ca


def _head_anchor(kind: str, pose: str, t: float) -> tuple[float, float, float, float, tuple[float, float], tuple[float, float] | None]:
    """Return (crown_x, crown_y, tilt_deg, scale, eye_l, eye_r) in 32x24 pet unit coords."""
    pack = _PACK_BY_KIND.get(kind)
    if pack is not None:
        return pack.head_anchor(kind, pose, t)
    if kind == "cat":
        if pose == "sleep":
            return (22.6, 13.7, 4.0, 0.88, (21.4, 17.4), (24.2, 17.4))
        if pose in ("walk", "run"):
            phase = t * (17.0 if pose == "run" else 9.0)
            bob = 0.35 * math.sin(phase * 2.0)
            return (24.0, 5.7 + bob, 2.0, 0.92, (23.1, 10.0 + bob), (26.1, 10.0 + bob))
        if pose == "play":
            return (23.4, 10.3, 10.0, 0.92, (22.5, 14.6), (25.5, 14.6))
        return (20.6, 4.3, 0.0, 1.0, (19.2, 9.0), (22.6, 9.0))

    if kind == "dog":
        if pose == "sleep":
            return (23.2, 14.9, 4.0, 0.88, (22.4, 18.0), (25.0, 18.0))
        if pose in ("walk", "run"):
            phase = t * (17.0 if pose == "run" else 9.0)
            bob = 0.35 * math.sin(phase * 2.0)
            return (23.0, 4.7 + bob, 2.0, 0.96, (22.4, 8.7 + bob), (25.2, 8.7 + bob))
        if pose == "play":
            return (23.2, 10.5, 10.0, 0.95, (22.6, 14.5), (25.4, 14.5))
        return (20.0, 4.5, 0.0, 1.0, (19.4, 8.5), (22.2, 8.5))

    if kind == "penguin":
        if pose == "run":
            return (25.6, 13.9, 6.0, 0.84, (27.4, 17.0), None)
        if pose == "walk":
            tilt = 9.0 * math.sin(t * 8.0)
        else:
            tilt = {"sleep": 6.0, "play": 7.0 * math.sin(t * 9.0)}.get(pose, 3.0 * math.sin(t * 1.4))
        squash = 0.9 if pose == "sleep" else 1.0
        cy_top = 23.0 - (23.0 - 4.3) * squash
        cy_eye = 23.0 - (23.0 - 7.7) * squash
        cx_t, cy_t = _rot_pt(16.0, cy_top, 16.0, 23.0, tilt)
        ex, ey = _rot_pt(19.4, cy_eye, 16.0, 23.0, tilt)
        return (cx_t, cy_t, tilt, 0.94, (ex, ey), None)

    if kind == "waifu":
        if pose == "sleep":
            nod = 0.2 * math.sin(t * 1.6)
            hx, hy = 15.8, 12.8 + nod
            tilt = 8.0 + 1.2 * math.sin(t * 1.6)
            cx_t, cy_t = _rot_pt(hx - 0.3, hy - 6.8, hx, hy + 3.8, tilt)
            e1 = _rot_pt(hx - 1.72, hy + 1.1, hx, hy + 3.8, tilt)
            e2 = _rot_pt(hx + 2.20, hy + 1.1, hx, hy + 3.8, tilt)
            return (cx_t, cy_t, tilt - 12.0, 0.90, e1, e2)
        if pose == "play":
            hx, hy = 14.0, 10.55
            return (hx - 0.3, hy - 6.6, -6.0, 0.92, (hx - 1.72, hy + 1.1), (hx + 2.20, hy + 1.1))
        if pose in ("walk", "run"):
            run = pose == "run"
            phase = t * (17.0 if run else 9.0)
            bob = (0.45 if run else 0.26) * abs(math.sin(phase))
            hx, hy = 16.0, 10.55 - bob
            cx, cy = hx - 0.3, hy - 6.6
            e1, e2 = (hx - 1.72, hy + 1.1), (hx + 2.20, hy + 1.1)
            tilt = -7.0
            if run:
                cx, cy = _rot_pt(cx, cy, 16.0, 24.0, 8.5)
                e1 = _rot_pt(e1[0], e1[1], 16.0, 24.0, 8.5)
                e2 = _rot_pt(e2[0], e2[1], 16.0, 24.0, 8.5)
                tilt += 8.5
            return (cx, cy, tilt, 0.92, e1, e2)
        if pose == "hop":
            hx, hy = 16.0, 10.55 - 0.72
            return (hx - 0.3, hy - 6.6, -5.0, 0.92, (hx - 1.72, hy + 1.1), (hx + 2.20, hy + 1.1))
        hx, hy = 16.0, 10.55
        return (hx - 0.3, hy - 6.6, -8.0, 0.92, (hx - 1.72, hy + 1.1), (hx + 2.20, hy + 1.1))

    # wolf
    if pose == "sleep":
        nod = 0.28 * math.sin(t * 1.6)
        hx, hy = 16.8, 12.2 + nod
        cx_t, cy_t = _rot_pt(hx, hy - 4.5, hx, hy + 4.0, 9.0)
        e1 = _rot_pt(hx - 1.45, hy + 1.05, hx, hy + 4.0, 9.0)
        e2 = _rot_pt(hx + 2.35, hy + 1.05, hx, hy + 4.0, 9.0)
        return (cx_t, cy_t, 9.0, 0.92, e1, e2)
    if pose in ("play", "bow"):
        hx, hy = 16.4, 11.6 + 0.22 * math.sin(t * 9.0)
        cx_t, cy_t = _rot_pt(hx, hy - 4.6, hx, hy + 3.8, 6.0)
        e1 = _rot_pt(hx - 1.45, hy + 1.05, hx, hy + 3.8, 6.0)
        e2 = _rot_pt(hx + 2.35, hy + 1.05, hx, hy + 3.8, 6.0)
        return (cx_t, cy_t, 6.0, 0.94, e1, e2)
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.55 if run else 0.32) * abs(math.sin(phase))
        hx, hy = 17.0, 9.9 - bob
        cx, cy = hx, hy - 4.6
        e1, e2 = (hx - 1.45, hy + 1.05), (hx + 2.35, hy + 1.05)
        tilt = 0.0
        if run:
            cx, cy = _rot_pt(cx, cy, 17.2, 24.0, 9.0)
            e1 = _rot_pt(e1[0], e1[1], 17.2, 24.0, 9.0)
            e2 = _rot_pt(e2[0], e2[1], 17.2, 24.0, 9.0)
            tilt = 9.0
        return (cx, cy, tilt, 0.95, e1, e2)
    if pose == "happy":
        bounce = 0.45 * abs(math.sin(t * 7.0))
        tilt = 4.0 * math.sin(t * 7.0)
        hx, hy = 17.0, 9.9 - bounce
        cx_t, cy_t = _rot_pt(hx, hy - 4.6, 17.0, 23.6, tilt)
        e1 = _rot_pt(hx - 1.45, hy + 1.05, 17.0, 23.6, tilt)
        e2 = _rot_pt(hx + 2.35, hy + 1.05, 17.0, 23.6, tilt)
        return (cx_t, cy_t, tilt, 0.95, e1, e2)
    hx, hy = 17.0, 9.9
    return (hx, hy - 4.6, 0.0, 0.95, (hx - 1.45, hy + 1.05), (hx + 2.35, hy + 1.05))


def _paint_hat(p: QtGui.QPainter, kind: str, draw_pose: str, t: float, dark: bool, hat: str) -> None:
    if not hat or hat == "none" or hat not in HATS:
        return
    cx, cy, tilt, scale, eye_l, eye_r = _head_anchor(kind, draw_pose, t)
    outline = "#3a280a" if not dark else "#221808"

    if hat == "shades":
        p.save()
        if eye_r is None:
            # Side-profile sleek wrap shades (penguin)
            ex, ey = eye_l
            p.translate(ex, ey)
            p.rotate(tilt)
            lens = QtGui.QPainterPath()
            lens.addRoundedRect(QtCore.QRectF(-2.2, -1.25, 4.1, 2.35), 0.9, 0.9)
            p.setBrush(QtGui.QColor("#1c2330"))
            p.setPen(_pen("#0e131b", 0.55))
            p.drawPath(lens)
            # side temple arm
            p.setPen(_pen("#101520", 0.65))
            p.drawLine(QPointF(-2.2, -0.35), QPointF(-4.2, -0.65))
            # lens highlight
            p.setPen(_pen("#7cc8ff", 0.45))
            p.drawLine(QPointF(-1.1, -0.6), QPointF(0.2, 0.45))
        else:
            mx = (eye_l[0] + eye_r[0]) * 0.5
            my = (eye_l[1] + eye_r[1]) * 0.5
            sep = max(2.2, math.hypot(eye_r[0] - eye_l[0], eye_r[1] - eye_l[1]))
            ang = math.degrees(math.atan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0]))
            p.translate(mx, my)
            p.rotate(ang)
            lw = max(1.9, sep * 0.62)
            lh = max(1.8, lw * 0.78)
            gap = max(0.35, sep - lw)
            # bridge + temples
            p.setPen(_pen("#111620", 0.62))
            p.setBrush(Qt.NoBrush)
            p.drawLine(QPointF(-gap * 0.5, -lh * 0.2), QPointF(gap * 0.5, -lh * 0.2))
            p.drawLine(QPointF(-sep * 0.5 - lw * 0.5, -lh * 0.25), QPointF(-sep * 0.5 - lw * 0.72, -lh * 0.45))
            for sx in (-sep * 0.5, sep * 0.5):
                lens = QtGui.QPainterPath()
                lens.addRoundedRect(QtCore.QRectF(sx - lw * 0.5, -lh * 0.5, lw, lh), 0.75, 0.75)
                p.setBrush(QtGui.QColor("#1b2230"))
                p.setPen(_pen("#0d1118", 0.52))
                p.drawPath(lens)
                p.setPen(_pen("#78c5ff", 0.40))
                p.drawLine(QPointF(sx - lw * 0.22, -lh * 0.24), QPointF(sx + lw * 0.12, lh * 0.18))
        p.restore()
        return

    p.save()
    p.translate(cx, cy)
    p.rotate(tilt)
    p.scale(scale, scale)

    if hat == "hardhat":
        # Classic yellow architect / construction safety helmet with top crest & forward brim
        dome = QtGui.QPainterPath(QPointF(-4.2, 0.4))
        dome.cubicTo(QPointF(-4.4, -3.5), QPointF(-1.6, -4.7), QPointF(0.2, -4.7))
        dome.cubicTo(QPointF(2.4, -4.7), QPointF(4.3, -3.3), QPointF(4.3, 0.4))
        dome.closeSubpath()
        grad = QtGui.QLinearGradient(QPointF(-4.0, -4.7), QPointF(4.0, 0.8))
        grad.setColorAt(0.0, QtGui.QColor("#ffe36e"))
        grad.setColorAt(0.45, QtGui.QColor("#f5c224"))
        grad.setColorAt(1.0, QtGui.QColor("#d49412"))
        _wfill(p, dome, grad, outline, 0.62)
        # Center crest rib
        rib = QtGui.QPainterPath()
        rib.addRoundedRect(QtCore.QRectF(-0.95, -5.0, 1.9, 4.4), 0.65, 0.65)
        _wfill(p, rib, "#ffd84d", outline, 0.48)
        # Forward brim
        brim = QtGui.QPainterPath()
        brim.addRoundedRect(QtCore.QRectF(-4.8, -0.25, 10.6, 1.35), 0.65, 0.65)
        _wfill(p, brim, "#e6ac17", outline, 0.56)
        # Specular shine
        p.setPen(_pen("#fff7c2", 0.55))
        p.setBrush(Qt.NoBrush)
        shine = QtGui.QPainterPath(QPointF(-2.9, -2.5))
        shine.quadTo(QPointF(-2.0, -3.6), QPointF(-1.2, -3.8))
        p.drawPath(shine)
    elif hat == "crown":
        # Golden royal crown with three peaks and tiny jewel dots
        crown = _poly(
            (-3.4, 0.4), (-4.0, -3.4), (-1.8, -1.6), (0.0, -4.4),
            (1.8, -1.6), (4.0, -3.4), (3.4, 0.4),
        )
        grad = QtGui.QLinearGradient(QPointF(-3.5, -4.4), QPointF(3.5, 0.5))
        grad.setColorAt(0.0, QtGui.QColor("#fff099"))
        grad.setColorAt(0.5, QtGui.QColor("#f6c436"))
        grad.setColorAt(1.0, QtGui.QColor("#cc8e14"))
        _wfill(p, crown, grad, "#6b4706", 0.58)
        # Gem dots
        p.setPen(Qt.NoPen)
        for gx, gy, col in ((0.0, -1.1, "#e84868"), (-2.0, -0.7, "#4596f5"), (2.0, -0.7, "#4596f5")):
            p.setBrush(QtGui.QColor(col))
            p.drawEllipse(QPointF(gx, gy), 0.55, 0.55)
        # Crown tips pearls
        p.setBrush(QtGui.QColor("#fff8cf"))
        for px, py in ((-4.0, -3.5), (0.0, -4.5), (4.0, -3.5)):
            p.drawEllipse(QPointF(px, py), 0.46, 0.46)
    elif hat == "bow":
        # Cute rosy ribbon bow with two plump loops and center knot
        left_loop = QtGui.QPainterPath(QPointF(-0.4, -0.8))
        left_loop.cubicTo(QPointF(-3.8, -3.4), QPointF(-4.6, 0.4), QPointF(-0.4, -0.1))
        left_loop.closeSubpath()
        right_loop = QtGui.QPainterPath(QPointF(0.4, -0.8))
        right_loop.cubicTo(QPointF(3.8, -3.4), QPointF(4.6, 0.4), QPointF(0.4, -0.1))
        right_loop.closeSubpath()
        _wfill(p, left_loop, "#f26696", "#7a1f41", 0.55)
        _wfill(p, right_loop, "#f26696", "#7a1f41", 0.55)
        # Inner highlights
        p.setPen(_pen("#ffbad2", 0.42))
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(-2.5, -1.4), QPointF(-1.5, -0.8))
        p.drawLine(QPointF(2.5, -1.4), QPointF(1.5, -0.8))
        # Center knot
        _wfill(p, _ellipse(0.0, -0.55, 0.95, 0.85), "#ff89b0", "#7a1f41", 0.52)

    p.restore()


# ---------------------------------------------------------------------------------------------- the one entry
def paint(p: QtGui.QPainter, kind: str, rect: QtCore.QRectF, pose: str, t: float = 0.0, facing: int = 1,
          blink: bool = False, look: float = 0.0, dark: bool = False, happy: bool = False,
          hat: str = "none", trick_p: float = 0.0, petted: bool = False) -> None:
    """Draw the *kind* pet (the 5 built-ins plus all 15 pack pets in :data:`EXTRA_KINDS`) in *pose* ("sit", "walk",
    "run", "play", "bow", "sleep", "hop", "happy", "eat", "trick", "watch", "surprised"; a penguin runs on its belly)
    standing on the bottom of *rect*, centred across it and as large as it fits. *t*: the animation time (tail, legs,
    breathing); *facing*: 1 right, -1 left; *blink*: eyes shut a moment; *look*: -1..1, the eyes turned back ..
    forward; *dark*: a dark backdrop (outlines lighten where needed); *happy*: just played with; *hat*: optional
    accessory ("none", "hardhat", "crown", "bow", "shades"); *trick_p*: 0..1 progress during signature trick;
    *petted*: vigorous happy head-rub wiggle."""
    s = min(rect.width() / UNIT_W, rect.height() / UNIT_H)
    pack = _PACK_BY_KIND.get(kind)
    trick_saved = False
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.translate(rect.center().x() - UNIT_W * s / 2, rect.bottom() - UNIT_H * s)
        p.scale(s, s)
        if facing < 0:
            p.translate(UNIT_W, 0)
            p.scale(-1, 1)

        draw_pose = pose
        draw_happy = happy or petted
        draw_blink = blink
        draw_look = look
        trick_u: float | None = None
        extra_sparkles: list[tuple[float, float, float, str]] = []

        if petted:
            wiggle = 3.8 * math.sin(t * 22.0)
            squash = 1.0 + 0.045 * math.sin(t * 18.0)
            p.translate(16.0, 23.6)
            p.rotate(wiggle)
            p.scale(1.0 / squash, squash)
            p.translate(-16.0, -23.6)

        if pose == "eat":
            # Rhythmic munching bob leaning forward toward treat
            chew = abs(math.sin(t * 11.0))
            draw_pose = "sit"
            draw_happy = True
            draw_look = 0.85
            p.translate(18.0, 23.6)
            p.rotate(5.5 + 4.5 * chew)
            p.translate(-18.0, -23.6 + 0.6 * chew)
        elif pose == "watch":
            # Focused curious posture while watching a long task
            draw_pose = "sit"
            draw_happy = False
            draw_blink = False
            draw_look = 0.7 if abs(look) < 0.15 else look
            breathe = 0.25 * math.sin(t * 3.0)
            p.translate(16.5, 23.6)
            p.rotate(3.5 + 1.0 * math.sin(t * 2.2))
            p.translate(-16.5, -23.6 - breathe)
        elif pose == "surprised":
            # Cute startled head-tilt / glance on undo
            draw_pose = "sit"
            draw_happy = False
            draw_blink = False
            p.translate(16.0, 23.6)
            p.rotate(-9.5)
            p.translate(-16.0, -24.8)
        elif pose == "trick":
            u = trick_p if trick_p > 0.0 else ((t % 1.4) / 1.4)
            u = max(0.0, min(1.0, u))
            trick_u = u
            draw_happy = True
            draw_blink = False
            if pack is not None:
                p.save()
                trick_saved = True
                draw_pose, pack_sparkles = pack.trick_transform(p, kind, u)
                extra_sparkles.extend(pack_sparkles)
            elif kind == "cat":
                # Playful stretch -> airborne 360 mini-flip -> proud landing
                if u < 0.24:
                    draw_pose = "play"
                elif u < 0.80:
                    f = (u - 0.24) / 0.56
                    draw_pose = "hop"
                    lift = math.sin(math.pi * f) * 5.2
                    p.translate(16.0, 14.5 - lift)
                    p.rotate(-360.0 * f)
                    p.translate(-16.0, -14.5)
                else:
                    f = (u - 0.80) / 0.20
                    draw_pose = "sit"
                    sq = 1.0 - 0.08 * math.sin(math.pi * f)
                    p.translate(16.0, 23.6)
                    p.scale(1.0 / sq, sq)
                    p.translate(-16.0, -23.6)
                extra_sparkles.append((26.5, 5.5, 1.4, "#ffd95e"))
            elif kind == "dog":
                # Joyful energetic barrel-spin / roll
                draw_pose = "play" if u < 0.18 else "sit"
                lift = math.sin(math.pi * u) * 3.2
                p.translate(16.0, 15.5 - lift)
                p.rotate(360.0 * u)
                p.translate(-16.0, -15.5)
                extra_sparkles.append((27.0, 6.0, 1.35, "#ffd95e"))
            elif kind == "penguin":
                # Joyful belly-slide into celebratory flipper-flap hop
                if u < 0.62:
                    draw_pose = "run"
                    slide_x = 2.2 * math.sin(u / 0.62 * math.pi * 2.0)
                    tilt = -6.0 * math.sin(u / 0.62 * math.pi * 2.0)
                    p.translate(16.0 + slide_x, 21.0)
                    p.rotate(tilt)
                    p.translate(-16.0, -21.0)
                else:
                    f = (u - 0.62) / 0.38
                    draw_pose = "play"
                    lift = math.sin(math.pi * f) * 3.2
                    p.translate(0.0, -lift)
                extra_sparkles.append((26.5, 7.0, 1.3, "#7cd6ff"))
            elif kind == "waifu":
                # Graceful chibi twirl + cheerful wave
                if u < 0.62:
                    f = u / 0.62
                    draw_pose = "sit"
                    cx_spin = 16.0
                    sx = math.cos(2.0 * math.pi * f)
                    if abs(sx) < 0.16:
                        sx = math.copysign(0.16, sx if sx != 0.0 else 1.0)
                    lift = math.sin(math.pi * f) * 2.0
                    p.translate(cx_spin, 23.6 - lift)
                    p.scale(sx, 1.0)
                    p.translate(-cx_spin, -23.6)
                else:
                    draw_pose = "hop"
                    sway = 5.5 * math.sin((u - 0.62) * 26.0)
                    p.translate(16.0, 23.6)
                    p.rotate(sway)
                    p.translate(-16.0, -23.6)
                extra_sparkles.append((7.0, 5.0, 1.35, "#ff9ec2"))
                extra_sparkles.append((25.5, 4.5, 1.25, "#7cd6ff"))
            else:
                # Wolf Chibi: adorable ear-perk & mini-howl!
                draw_pose = "happy"
                perk = math.sin(math.pi * u)
                p.translate(16.8, 23.6 - 1.6 * perk)
                p.rotate(-14.0 * perk)
                p.translate(-16.8, -23.6)
                extra_sparkles.append((26.2, 5.2, 1.3, "#ffd95e"))

        if pack is not None:
            pack.paint_body(p, kind, draw_pose, t, draw_blink, draw_look, dark, draw_happy)
        elif kind == "dog":
            _dog(p, draw_pose, t, draw_blink, draw_look, draw_happy)
        elif kind == "penguin":
            _penguin(p, draw_pose, t, draw_blink, draw_look, draw_happy, dark)
        elif kind == "waifu":
            _waifu(p, draw_pose, t, draw_blink, draw_look, draw_happy, dark)
        elif kind == "wolf":
            _wolf(p, draw_pose, t, draw_blink, draw_look, draw_happy, dark)
        else:
            _cat(p, draw_pose, t, draw_blink, draw_look, draw_happy)

        _paint_hat(p, kind, draw_pose, t, dark, hat)

        if trick_saved:
            p.restore()
            trick_saved = False

        for sx, sy, sr, glow in extra_sparkles:
            _waifu_sparkle(p, sx, sy, sr, "#ffffff", glow)

        if pose == "trick" and pack is not None and trick_u is not None and hasattr(pack, "paint_trick_overlay"):
            pack.paint_trick_overlay(p, kind, trick_u, dark)
    finally:
        if trick_saved:
            p.restore()
        p.restore()


def paint_treat(p: QtGui.QPainter, kind: str, centre: QPointF, size: float, bite: float = 0.0, alpha: float = 1.0) -> None:
    """Species-matched treat for all 20 pets, *size* pixels across, shrinking gently as *bite* progresses 0..1 with
    animated crumbs."""
    pack = _PACK_BY_KIND.get(kind)
    if pack is not None:
        p.save()
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            p.setOpacity(p.opacity() * max(0.0, min(1.0, alpha)))
            p.translate(centre)
            pack.paint_treat(p, kind, size, bite)
        finally:
            p.restore()
        return
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setOpacity(p.opacity() * max(0.0, min(1.0, alpha)))
        b = max(0.0, min(1.0, bite))
        rem = max(0.28, 1.0 - 0.65 * b)
        r = size * 0.5 * rem
        lw = max(0.75, size * 0.085)

        p.save()
        p.translate(centre)
        if kind == "cat":
            # Cute plump silver-blue fish
            body = QtGui.QPainterPath(QPointF(-r * 0.85, 0.0))
            body.cubicTo(QPointF(-r * 0.3, -r * 0.72), QPointF(r * 0.65, -r * 0.65), QPointF(r * 0.95, 0.0))
            body.cubicTo(QPointF(r * 0.65, r * 0.65), QPointF(-r * 0.3, r * 0.72), QPointF(-r * 0.85, 0.0))
            tail = _poly((-r * 0.75, 0.0), (-r * 1.25, -r * 0.55), (-r * 1.25, r * 0.55))
            p.setBrush(QtGui.QColor("#78b4d8"))
            p.setPen(_pen("#2b5675", lw))
            p.drawPath(tail)
            p.drawPath(body)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#dff2fc"))
            p.drawEllipse(QPointF(r * 0.1, r * 0.16), r * 0.55, r * 0.24)
            p.setBrush(QtGui.QColor("#1e2e3d"))
            p.drawEllipse(QPointF(r * 0.52, -r * 0.14), max(0.6, r * 0.14), max(0.6, r * 0.14))
        elif kind == "dog":
            # Classic creamy dog bone
            bone = QtGui.QPainterPath()
            bone.addRoundedRect(QtCore.QRectF(-r * 0.85, -r * 0.26, r * 1.7, r * 0.52), r * 0.2, r * 0.2)
            for sx in (-r * 0.82, r * 0.82):
                for sy in (-r * 0.26, r * 0.26):
                    bone = bone.united(_ellipse(sx, sy, r * 0.32, r * 0.32))
            p.setBrush(QtGui.QColor("#faf2e1"))
            p.setPen(_pen("#7c5c39", lw))
            p.drawPath(bone)
        elif kind == "penguin":
            # Frosty cyan fish/ice-pop treat on tiny stick
            p.setPen(_pen("#9c6d3e", max(0.8, r * 0.26)))
            p.drawLine(QPointF(-r * 1.15, 0.0), QPointF(-r * 0.45, 0.0))
            pop = QtGui.QPainterPath()
            pop.addRoundedRect(QtCore.QRectF(-r * 0.55, -r * 0.58, r * 1.55, r * 1.16), r * 0.48, r * 0.48)
            p.setBrush(QtGui.QColor("#5ed0f5"))
            p.setPen(_pen("#1f6e96", lw))
            p.drawPath(pop)
            p.setPen(_pen("#e8fbff", max(0.6, lw * 0.85)))
            p.drawLine(QPointF(-r * 0.2, -r * 0.22), QPointF(r * 0.65, -r * 0.22))
        elif kind == "waifu":
            # Cute strawberry shortcake slice
            cake = _poly((-r * 0.85, r * 0.55), (r * 0.85, r * 0.55), (r * 0.85, -r * 0.25), (-r * 0.55, -r * 0.45))
            p.setBrush(QtGui.QColor("#fff4e3"))
            p.setPen(_pen("#8c4a5c", lw))
            p.drawPath(cake)
            # Pink frosting stripe & top cream
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#ff99b4"))
            p.drawRect(QtCore.QRectF(-r * 0.72, r * 0.04, r * 1.46, r * 0.22))
            # Strawberry on top
            p.setBrush(QtGui.QColor("#e83858"))
            p.setPen(_pen("#7a1b2e", max(0.55, lw * 0.7)))
            p.drawEllipse(QPointF(r * 0.1, -r * 0.58), r * 0.36, r * 0.38)
        else:
            # Wolf: savory roasted meat drumstick
            bone = QtGui.QPainterPath()
            bone.addRoundedRect(QtCore.QRectF(-r * 1.05, -r * 0.18, r * 0.85, r * 0.36), r * 0.16, r * 0.16)
            bone = bone.united(_ellipse(-r * 1.05, -r * 0.17, r * 0.24, r * 0.24)).united(
                _ellipse(-r * 1.05, r * 0.17, r * 0.24, r * 0.24))
            p.setBrush(QtGui.QColor("#fbf6ec"))
            p.setPen(_pen("#6e3b14", lw))
            p.drawPath(bone)
            meat = QtGui.QPainterPath(QPointF(-r * 0.30, 0.0))
            meat.cubicTo(QPointF(-r * 0.10, -r * 0.68), QPointF(r * 0.90, -r * 0.85), QPointF(r * 1.05, 0.0))
            meat.cubicTo(QPointF(r * 0.90, r * 0.85), QPointF(-r * 0.10, r * 0.68), QPointF(-r * 0.30, 0.0))
            meat.closeSubpath()
            p.setBrush(QtGui.QColor("#d97c2b"))
            p.drawPath(meat)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#ffe3a0"))
            p.drawEllipse(QPointF(r * 0.38, -r * 0.24), r * 0.26, r * 0.14)
        p.restore()

        # Animated munch crumbs when being eaten
        if b > 0.05:
            crumb_col = {
                "cat": "#9ad0ee",
                "dog": "#f3e3c3",
                "penguin": "#9ce8ff",
                "waifu": "#ff9eb8",
                "wolf": "#e59a45",
            }.get(kind, "#f2c46d")
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(crumb_col))
            for k in range(3):
                phase = (b * 4.5 + k * 0.33) % 1.0
                cx_c = centre.x() + (k - 1) * size * 0.28 + math.sin(phase * math.pi * 2.0) * 1.2
                cy_c = centre.y() - size * (0.25 + 0.55 * phase)
                cr = max(0.8, size * 0.09 * (1.0 - 0.5 * phase))
                p.drawEllipse(QPointF(cx_c, cy_c), cr, cr)
    finally:
        p.restore()


def paint_emote(p: QtGui.QPainter, kind: str, centre: QPointF, size: float, alpha: float = 1.0, dark: bool = False) -> None:
    """Crisp painter-drawn mini emote bubble ("heart", "note", "star", "huh", "focus", "sparkle") floating above the pet."""
    a = max(0.0, min(1.0, alpha))
    if a <= 0.01:
        return
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setOpacity(p.opacity() * a)
        bw = size * 1.45
        bh = size * 1.15
        x0, y0 = centre.x() - bw * 0.5, centre.y() - bh * 0.5

        # Clean pill bubble with small bottom pointer
        bg = QtGui.QColor("#232a36" if dark else "#ffffff")
        bg.setAlpha(232)
        border = QtGui.QColor("#596880" if dark else "#cfd8e3")
        bubble = QtGui.QPainterPath()
        bubble.addRoundedRect(QtCore.QRectF(x0, y0, bw, bh), bh * 0.42, bh * 0.42)
        tail = _poly(
            (centre.x() - size * 0.16, y0 + bh - 0.5),
            (centre.x() + size * 0.16, y0 + bh - 0.5),
            (centre.x(), y0 + bh + size * 0.24),
        )
        p.setBrush(bg)
        p.setPen(QtGui.QPen(border, max(0.8, size * 0.09)))
        p.drawPath(bubble.united(tail))

        cx, cy = centre.x(), centre.y()
        s = size * 0.36
        if kind == "heart":
            paint_heart(p, QPointF(cx, cy), size * 0.72, 1.0)
        elif kind == "star":
            star = QtGui.QPainterPath()
            for i in range(10):
                rad = s * 1.15 if i % 2 == 0 else s * 0.48
                ang = -math.pi / 2.0 + i * math.pi / 5.0
                pt = QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang))
                if i == 0:
                    star.moveTo(pt)
                else:
                    star.lineTo(pt)
            star.closeSubpath()
            p.setBrush(QtGui.QColor("#f5b82e"))
            p.setPen(_pen("#b37909", max(0.6, size * 0.07)))
            p.drawPath(star)
        elif kind == "sparkle":
            spark = QtGui.QPainterPath()
            for i in range(8):
                rad = s * 1.2 if i % 2 == 0 else s * 0.34
                ang = -math.pi / 2.0 + i * math.pi / 4.0
                pt = QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang))
                if i == 0:
                    spark.moveTo(pt)
                else:
                    spark.lineTo(pt)
            spark.closeSubpath()
            p.setBrush(QtGui.QColor("#55c2ff" if dark else "#3aa6f5"))
            p.setPen(_pen("#2275c2", max(0.55, size * 0.06)))
            p.drawPath(spark)
        elif kind == "note":
            col = "#7db5ff" if dark else "#3d7ef0"
            p.setBrush(QtGui.QColor(col))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx - s * 0.38, cy + s * 0.48), s * 0.42, s * 0.32)
            p.setPen(_pen(col, max(1.0, size * 0.12)))
            p.setBrush(Qt.NoBrush)
            p.drawLine(QPointF(cx - s * 0.04, cy + s * 0.42), QPointF(cx - s * 0.04, cy - s * 0.72))
            flag = QtGui.QPainterPath(QPointF(cx - s * 0.04, cy - s * 0.72))
            flag.quadTo(QPointF(cx + s * 0.78, cy - s * 0.45), QPointF(cx + s * 0.56, cy + s * 0.08))
            p.drawPath(flag)
        elif kind == "huh":
            col = "#ff9662" if dark else "#e05a2b"
            p.setPen(_pen(col, max(1.0, size * 0.12)))
            p.setBrush(Qt.NoBrush)
            # '?' on left
            q = QtGui.QPainterPath(QPointF(cx - s * 0.82, cy - s * 0.42))
            q.cubicTo(QPointF(cx - s * 0.82, cy - s * 0.92), QPointF(cx - s * 0.05, cy - s * 0.92),
                      QPointF(cx - s * 0.05, cy - s * 0.42))
            q.quadTo(QPointF(cx - s * 0.05, cy - s * 0.08), QPointF(cx - s * 0.42, cy + s * 0.05))
            q.lineTo(QPointF(cx - s * 0.42, cy + s * 0.25))
            p.drawPath(q)
            # '!' on right
            p.drawLine(QPointF(cx + s * 0.48, cy - s * 0.78), QPointF(cx + s * 0.48, cy + s * 0.22))
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(col))
            p.drawEllipse(QPointF(cx - s * 0.42, cy + s * 0.62), max(0.7, s * 0.16), max(0.7, s * 0.16))
            p.drawEllipse(QPointF(cx + s * 0.48, cy + s * 0.62), max(0.7, s * 0.16), max(0.7, s * 0.16))
        else:
            # "focus": three crisp ellipsis dots
            col = "#c2d2e8" if dark else "#4c6280"
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(col))
            dr = max(0.85, s * 0.26)
            for k in (-1, 0, 1):
                p.drawEllipse(QPointF(cx + k * s * 0.72, cy), dr, dr)
    finally:
        p.restore()


def paint_heart(p: QtGui.QPainter, centre: QPointF, size: float, alpha: float) -> None:
    """A small heart (a click on the pet), *size* pixels across, fading with *alpha* 0..1."""
    s = size / 2.0
    x, y = centre.x(), centre.y()
    path = QtGui.QPainterPath(QPointF(x, y + s * 0.9))
    path.cubicTo(QPointF(x - s * 1.4, y), QPointF(x - s * 0.7, y - s * 1.1), QPointF(x, y - s * 0.35))
    path.cubicTo(QPointF(x + s * 0.7, y - s * 1.1), QPointF(x + s * 1.4, y), QPointF(x, y + s * 0.9))
    col = QtGui.QColor("#ef5b7a")
    col.setAlphaF(max(0.0, min(1.0, alpha)))
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    p.drawPath(path)
    p.restore()


def paint_z(p: QtGui.QPainter, at: QPointF, size: float, alpha: float, color: str) -> None:
    """A small "z" (a sleeping pet), *size* pixels tall."""
    col = QtGui.QColor(color)
    col.setAlphaF(max(0.0, min(1.0, alpha)))
    pen = QtGui.QPen(col, max(1.0, size / 6.0))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    x, y, w = at.x(), at.y(), size * 0.8
    p.drawPolyline([QPointF(x, y), QPointF(x + w, y), QPointF(x, y + size), QPointF(x + w, y + size)])
    p.restore()


TOYS = {"cat": ("#ec7fa0", "#a8405f"), "dog": ("#cfe24a", "#6f7f17"), "penguin": ("#f6f9fc", "#7f95ab"),
        "waifu": ("#bfe3ff", "#4f86c6"), "wolf": ("#e29737", "#6e3b14")}


def _paint_ice_toy(p: QtGui.QPainter, r: float) -> None:
    halo = QtGui.QRadialGradient(QPointF(0.0, 0.0), r)
    halo.setColorAt(0.0, QtGui.QColor("#eaf8ff"))
    halo.setColorAt(0.75, QtGui.QColor("#a8e2ff"))
    halo.setColorAt(1.0, QtGui.QColor(96, 174, 240, 210))
    p.setBrush(QtGui.QBrush(halo))
    p.setPen(_pen("#5ca8ec", max(0.75, r * 0.12)))
    p.drawEllipse(QPointF(0.0, 0.0), r, r)

    grad = QtGui.QRadialGradient(QPointF(-r * 0.22, -r * 0.24), r * 1.1)
    grad.setColorAt(0.0, QtGui.QColor("#ffffff"))
    grad.setColorAt(0.5, QtGui.QColor("#b8ecff"))
    grad.setColorAt(1.0, QtGui.QColor("#4f9be8"))
    p.setBrush(QtGui.QBrush(grad))
    p.setPen(_pen("#2b6cb8", max(0.75, r * 0.13)))
    hr = r * 0.86
    p.drawPath(_poly(*((hr * math.cos(math.pi / 3 * k), hr * math.sin(math.pi / 3 * k)) for k in range(6))))

    p.setPen(_pen("#ffffff", max(0.65, r * 0.12)))
    for k in range(3):
        a = math.pi / 3 * k
        ca, sa = math.cos(a), math.sin(a)
        p.drawLine(QPointF(-hr * 0.72 * ca, -hr * 0.72 * sa), QPointF(hr * 0.72 * ca, hr * 0.72 * sa))
        for sgn in (-1.0, 1.0):
            bx, by = sgn * hr * 0.46 * ca, sgn * hr * 0.46 * sa
            for da in (-0.65, 0.65):
                p.drawLine(QPointF(bx, by),
                           QPointF(bx + sgn * hr * 0.24 * math.cos(a + da),
                                   by + sgn * hr * 0.24 * math.sin(a + da)))
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(255, 255, 255, 235))
    p.drawEllipse(QPointF(-r * 0.26, -r * 0.30), r * 0.2, r * 0.16)


def paint_toy(p: QtGui.QPainter, kind: str, centre: QPointF, r: float, spin: float = 0.0, alpha: float = 1.0) -> None:
    """The *kind* pet's toy, a ball/item of radius *r* pixels at *centre*, turned by *spin* (radians) as it rolls."""
    pack = _PACK_BY_KIND.get(kind)
    if pack is not None:
        p.save()
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            p.setOpacity(p.opacity() * max(0.0, min(1.0, alpha)))
            p.translate(centre)
            pack.paint_toy(p, kind, r, spin)
        finally:
            p.restore()
        return
    fill, line = TOYS.get(kind, TOYS["cat"])
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setOpacity(p.opacity() * max(0.0, min(1.0, alpha)))
        p.translate(centre)
        if kind == "wolf":  # cute golden chicken drumstick
            p.rotate(math.degrees(spin) - 25.0)
            lw = max(0.8, r * 0.16)
            # bone handle with two little knuckle bumps on the left
            bone = QtGui.QPainterPath()
            bone.addRoundedRect(QtCore.QRectF(-r * 1.08, -r * 0.18, r * 0.9, r * 0.36), r * 0.16, r * 0.16)
            bone = bone.united(_ellipse(-r * 1.08, -r * 0.17, r * 0.24, r * 0.24)).united(
                _ellipse(-r * 1.08, r * 0.17, r * 0.24, r * 0.24))
            p.setBrush(QtGui.QColor("#fbf6ec"))
            p.setPen(_pen(line, lw))
            p.drawPath(bone)
            # plump golden-brown crispy drumstick meat on the right
            meat = QtGui.QPainterPath(QPointF(-r * 0.32, 0.0))
            meat.cubicTo(QPointF(-r * 0.15, -r * 0.65), QPointF(r * 0.88, -r * 0.88), QPointF(r * 1.08, 0.0))
            meat.cubicTo(QPointF(r * 0.88, r * 0.88), QPointF(-r * 0.15, r * 0.65), QPointF(-r * 0.32, 0.0))
            meat.closeSubpath()
            p.setBrush(QtGui.QColor(fill))
            p.setPen(_pen(line, lw))
            p.drawPath(meat)
            # toasted underside shading + glossy golden highlight
            p.save()
            p.setClipPath(meat, Qt.IntersectClip)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#b96a1c"))
            p.drawEllipse(QPointF(r * 0.45, r * 0.52), r * 0.72, r * 0.38)
            p.setBrush(QtGui.QColor("#ffe39e"))
            p.drawEllipse(QPointF(r * 0.42, -r * 0.28), r * 0.28, r * 0.16)
            p.restore()
            return
        if kind == "cat":  # a loose strand trailing on the ground
            strand = QtGui.QPainterPath(QPointF(0.0, r))
            strand.quadTo(QPointF(-r * 1.2, r * 1.05), QPointF(-r * 2.0, r * 0.75))
            p.setPen(_pen(line, max(0.8, r * 0.16)))
            p.setBrush(Qt.NoBrush)
            p.drawPath(strand)
        p.rotate(math.degrees(spin))
        if kind == "waifu":
            _paint_ice_toy(p, r)
            return
        p.setBrush(QtGui.QColor(fill))
        p.setPen(_pen(line, max(0.9, r * 0.18)))
        p.drawEllipse(QPointF(0.0, 0.0), r, r)
        if kind == "cat":
            p.setPen(_pen(line, max(0.7, r * 0.13)))
            p.setBrush(Qt.NoBrush)
            for k in (-1, 0, 1):
                p.drawArc(QtCore.QRectF(-r * 0.8, -r * 0.8 + k * r * 0.42, r * 1.6, r * 1.6), 200 * 16, 140 * 16)
        elif kind == "dog":
            p.setPen(_pen("#ffffff", max(0.8, r * 0.17)))
            p.setBrush(Qt.NoBrush)
            p.drawArc(QtCore.QRectF(-r * 1.7, -r * 0.8, r * 1.6, r * 1.6), -55 * 16, 110 * 16)
            p.drawArc(QtCore.QRectF(r * 0.1, -r * 0.8, r * 1.6, r * 1.6), 125 * 16, 110 * 16)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor("#d6e4f1"))
            p.drawEllipse(QPointF(r * 0.22, r * 0.3), r * 0.6, r * 0.5)
            p.setBrush(QtGui.QColor(255, 255, 255, 230))
            p.drawEllipse(QPointF(-r * 0.35, -r * 0.35), r * 0.28, r * 0.28)
    finally:
        p.restore()
