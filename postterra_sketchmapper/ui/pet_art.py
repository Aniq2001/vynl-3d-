"""The pets' drawings: a cat, a dog, a penguin, a chibi girl (the waifu) and a chibi wolf-girl (Wolf Chibi), each sitting, walking, sleeping or hopping, in the app's flat style
with a thin outline (readable on light and dark themes). Drawn with QPainter in a 32 x 24 unit box, standing on its
bottom edge and facing right (:func:`paint` mirrors it to face left)."""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QPointF, Qt

UNIT_W, UNIT_H = 32.0, 24.0
LINE_W = 0.9

CAT = {"body": "#eaa25a", "dark": "#bf6e2c", "light": "#fbe6c8", "line": "#6b3f1c", "nose": "#e07a8b",
       "eye": "#2b2118"}
DOG = {"body": "#d4a272", "dark": "#8b5a33", "light": "#f7e9d4", "line": "#5e3a1e", "nose": "#2b2118",
       "eye": "#2b2118", "tongue": "#e8788a"}
PENGUIN = {"body": "#2f3a48", "belly": "#f4f6f8", "beak": "#f2a93b", "line": "#141b24", "line_dark": "#7f91a6",
           "eye": "#11161c", "cheek": "#f4a3b4"}
WAIFU = {
    "hair": "#8ec5fb", "hair_mid": "#6aa8ee", "hair_dark": "#4778c8", "hair_light": "#d8eeff",
    "skin": "#feece0", "skin_shade": "#f5d2be",
    "coat": "#f8faff", "coat_shade": "#d5dfee", "lining": "#27375c",
    "navy": "#1f2b47", "navy_light": "#394d7a",
    "gold": "#efc253", "gold_dark": "#b88622",
    "line": "#28324d", "line_dark": "#8ca0c9",
    "eye_top": "#1c449c", "eye_mid": "#3f8df5", "eye_glow": "#9ce6ff", "pupil": "#142254",
    "cheek": "#f89eb2", "mouth": "#d86b82",
    "ice": "#b9ecff", "ice_deep": "#4c9ae6", "steel": "#dce7f5",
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
# Esdeath chibi: white peaked cap with navy band and gold crest, long ice-blue hair, white/navy
# coat with gold epaulettes, tall boots, frost glints, and a rapier when playing. Drawn with a
# thinner outline than the animals so the smaller details stay readable.
W_LINE = 0.48


def _wfill(p, path, fill, line, width=W_LINE):
    p.setBrush(fill if isinstance(fill, QtGui.QBrush) else QtGui.QColor(fill))
    p.setPen(_pen(line, width) if line else Qt.NoPen)
    p.drawPath(path)


def _wstroke(p, path, color, width, line):
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(line, width + 2 * W_LINE))
    p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)


def _rect(x: float, y: float, w: float, h: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRect(QtCore.QRectF(x, y, w, h))
    return path


def _rrect(x: float, y: float, w: float, h: float, r: float) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(x, y, w, h), r, r)
    return path


def _ice_sparkle(p, x, y, r, alpha=0.9):
    """Four-point frost glint."""
    if r <= 0.15 or alpha <= 0.05:
        return
    a = max(0.0, min(1.0, alpha))
    k = r * 0.28
    star = _poly(
        (x, y - r), (x + k, y - k), (x + r, y), (x + k, y + k),
        (x, y + r), (x - k, y + k), (x - r, y), (x - k, y - k),
    )
    col = QtGui.QColor(WAIFU["ice"])
    col.setAlphaF(a)
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    p.drawPath(star)
    p.setBrush(QtGui.QColor(255, 255, 255, int(235 * a)))
    p.drawEllipse(QPointF(x, y), r * 0.30, r * 0.30)


def _waifu_aura(p, t, pose, happy):
    """Drifting frost glints around her; brighter on hop or play."""
    boost = 1.25 if (happy or pose in ("hop", "play")) else (0.55 if pose == "sleep" else 0.9)
    spots = (
        (5.4, 7.6, 0.95, 0.0),
        (27.2, 6.4, 0.85, 2.1),
        (26.4, 15.8, 0.72, 4.2),
    )
    if happy or pose == "hop":
        spots = spots + ((8.0, 3.2, 0.9, 1.0), (24.6, 2.8, 0.95, 3.3))
    for bx, by, base_r, ph in spots:
        pulse = 0.5 + 0.5 * math.sin(t * 3.4 + ph)
        dy = -0.7 * math.sin(t * 2.0 + ph)
        dx = 0.4 * math.cos(t * 1.6 + ph) - (1.6 if pose == "run" else 0.0)
        _ice_sparkle(p, bx + dx, by + dy, base_r * (0.65 + 0.45 * pulse) * boost, (0.45 + 0.5 * pulse) * min(1.0, boost))


def _waifu_hair_back(p, c, hx, hy, sway, end_y=23.4):
    """Long hair behind her head and body down to *end_y*, swung back by *sway*."""
    tip_r = min(end_y - 2.6, hy + 10.6)
    hair = QtGui.QPainterPath(QPointF(hx - 4.4, hy - 2.6))
    hair.cubicTo(QPointF(hx - 8.6, hy + 0.4), QPointF(hx - 9.4 + 0.45 * sway, hy + 7.4),
                 QPointF(hx - 10.4 + sway, end_y - 0.2))
    hair.quadTo(QPointF(hx - 8.6 + 0.9 * sway, end_y - 1.6), QPointF(hx - 7.6 + 0.85 * sway, end_y + 0.1))
    hair.quadTo(QPointF(hx - 6.2 + 0.7 * sway, end_y - 1.5), QPointF(hx - 4.8 + 0.65 * sway, end_y - 0.3))
    hair.quadTo(QPointF(hx - 3.6 + 0.35 * sway, hy + 9.2), QPointF(hx - 1.4, hy + 5.6))
    hair.lineTo(QPointF(hx + 2.0, hy + 5.4))
    hair.quadTo(QPointF(hx + 3.8, hy + 7.2), QPointF(hx + 4.4 + 0.3 * sway, min(tip_r, hy + 8.0)))
    hair.quadTo(QPointF(hx + 5.7 + 0.2 * sway, hy + 5.6), QPointF(hx + 5.6, hy + 0.2))
    hair.quadTo(QPointF(hx + 5.3, hy - 1.8), QPointF(hx + 4.2, hy - 2.6))
    hair.closeSubpath()

    grad = QtGui.QLinearGradient(hx - 5.0, hy - 2.0, hx - 7.0 + sway, end_y)
    grad.setColorAt(0.0, QtGui.QColor(c["hair"]))
    grad.setColorAt(0.55, QtGui.QColor(c["hair_mid"]))
    grad.setColorAt(1.0, QtGui.QColor(c["hair_dark"]))
    _wfill(p, hair, QtGui.QBrush(grad), c["outline"])

    p.save()
    p.setClipPath(hair, Qt.IntersectClip)
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["hair_light"], 0.85))
    shine = QtGui.QPainterPath(QPointF(hx - 6.6, hy + 1.2))
    shine.quadTo(QPointF(hx - 7.9 + 0.45 * sway, hy + 6.8), QPointF(hx - 8.7 + 0.85 * sway, end_y - 2.4))
    p.drawPath(shine)
    p.setPen(_pen(c["hair_light"], 0.48))
    shine2 = QtGui.QPainterPath(QPointF(hx + 4.8, hy + 1.6))
    shine2.quadTo(QPointF(hx + 5.6, hy + 5.2), QPointF(hx + 5.3 + 0.25 * sway, tip_r - 1.4))
    p.drawPath(shine2)
    p.setPen(_pen(c["hair_dark"], 0.42))
    for k in (-5.6, -3.5):
        strand = QtGui.QPainterPath(QPointF(hx + k, hy + 4.2))
        strand.quadTo(QPointF(hx + k - 1.3 + 0.5 * sway, hy + 8.8), QPointF(hx + k - 2.2 + 0.8 * sway, end_y - 0.6))
        p.drawPath(strand)
    p.restore()


def _waifu_eyes(p, c, spots, blink, happy, closed):
    ink = WAIFU["line"]  # keep facial lines dark even on dark themes
    if closed or blink or happy:
        p.setPen(_pen(ink, 0.68))
        p.setBrush(Qt.NoBrush)
        for x, y in spots:
            arc = QtGui.QPainterPath(QPointF(x - 1.05, y + (0.15 if happy else -0.1)))
            if happy and not closed and not blink:
                arc.quadTo(QPointF(x, y - 1.25), QPointF(x + 1.05, y + 0.15))
            else:
                arc.quadTo(QPointF(x, y + 0.95), QPointF(x + 1.05, y - 0.1))
            p.drawPath(arc)
        return
    for idx, (x, y) in enumerate(spots):
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor("#ffffff"))
        p.drawEllipse(QPointF(x, y + 0.05), 1.05, 1.32)
        iris_grad = QtGui.QLinearGradient(x, y - 1.25, x, y + 1.25)
        iris_grad.setColorAt(0.0, QtGui.QColor(c["eye_top"]))
        iris_grad.setColorAt(0.55, QtGui.QColor(c["eye_mid"]))
        iris_grad.setColorAt(1.0, QtGui.QColor(c["eye_glow"]))
        p.setBrush(QtGui.QBrush(iris_grad))
        p.drawEllipse(QPointF(x, y + 0.05), 0.92, 1.22)
        p.setBrush(QtGui.QColor(c["pupil"]))
        p.drawEllipse(QPointF(x, y + 0.12), 0.44, 0.62)
        p.setBrush(QtGui.QColor(c["eye_glow"]))
        p.drawEllipse(QPointF(x + 0.05, y + 0.78), 0.46, 0.24)
        p.setBrush(QtGui.QColor(255, 255, 255, 245))
        p.drawEllipse(QPointF(x - 0.34, y - 0.45), 0.38, 0.38)
        p.drawEllipse(QPointF(x + 0.38, y + 0.56), 0.19, 0.19)
        wing = 0.28 if idx == 1 else -0.22
        lash = QtGui.QPainterPath(QPointF(x - 1.12, y - 0.55))
        lash.quadTo(QPointF(x, y - 1.55), QPointF(x + 1.15 + wing * 0.6, y - 0.65))
        p.setPen(_pen(ink, 0.72))
        p.setBrush(Qt.NoBrush)
        p.drawPath(lash)
        brow = QtGui.QPainterPath(QPointF(x - 0.85, y - 1.85))
        brow.quadTo(QPointF(x, y - 2.18), QPointF(x + 0.9, y - 1.75))
        p.setPen(_pen(c["hair_dark"], 0.38))
        p.drawPath(brow)


def _waifu_cap(p, c, hx, hy):
    """Peaked white cap with navy band, gold cord, visor, and emblem."""
    # Crown stays within y >= 0.8 so it never clips at the top edge
    crown = QtGui.QPainterPath(QPointF(hx - 5.9, hy - 2.5))
    crown.cubicTo(QPointF(hx - 7.9, hy - 6.4), QPointF(hx - 4.2, hy - 8.7), QPointF(hx + 0.3, hy - 8.6))
    crown.cubicTo(QPointF(hx + 4.6, hy - 8.4), QPointF(hx + 7.4, hy - 5.9), QPointF(hx + 6.2, hy - 3.5))
    crown.quadTo(QPointF(hx + 5.9, hy - 2.6), QPointF(hx + 5.1, hy - 2.5))
    crown.closeSubpath()

    crown_grad = QtGui.QLinearGradient(hx - 5.0, hy - 8.6, hx + 4.0, hy - 2.5)
    crown_grad.setColorAt(0.0, QtGui.QColor("#ffffff"))
    crown_grad.setColorAt(0.68, QtGui.QColor(c["coat"]))
    crown_grad.setColorAt(1.0, QtGui.QColor(c["coat_shade"]))
    _wfill(p, crown, QtGui.QBrush(crown_grad), c["outline"])

    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["coat_shade"], 0.55))
    fold = QtGui.QPainterPath(QPointF(hx - 5.1, hy - 4.4))
    fold.quadTo(QPointF(hx - 3.0, hy - 7.4), QPointF(hx + 0.8, hy - 7.8))
    p.drawPath(fold)
    p.setPen(_pen(c["navy_light"], 0.30))
    piping = QtGui.QPainterPath(QPointF(hx - 6.2, hy - 5.2))
    piping.quadTo(QPointF(hx - 0.5, hy - 8.0), QPointF(hx + 6.2, hy - 5.0))
    p.drawPath(piping)

    band = QtGui.QPainterPath(QPointF(hx - 5.8, hy - 2.2))
    band.quadTo(QPointF(hx + 0.1, hy - 3.4), QPointF(hx + 5.5, hy - 2.5))
    band.lineTo(QPointF(hx + 6.0, hy - 3.8))
    band.quadTo(QPointF(hx + 0.1, hy - 4.6), QPointF(hx - 6.2, hy - 3.5))
    band.closeSubpath()
    _wfill(p, band, c["navy"], c["outline"])

    cord = QtGui.QPainterPath(QPointF(hx - 5.2, hy - 2.7))
    cord.quadTo(QPointF(hx + 0.2, hy - 3.7), QPointF(hx + 5.3, hy - 2.9))
    p.setPen(_pen(c["gold"], 0.60))
    p.setBrush(Qt.NoBrush)
    p.drawPath(cord)
    _wfill(p, _ellipse(hx - 4.5, hy - 2.8, 0.42, 0.42), c["gold"], c["gold_dark"], 0.25)

    peak = QtGui.QPainterPath(QPointF(hx + 1.0, hy - 2.7))
    peak.quadTo(QPointF(hx + 6.2, hy - 3.2), QPointF(hx + 8.5, hy - 1.2))
    peak.quadTo(QPointF(hx + 5.0, hy - 1.5), QPointF(hx + 1.0, hy - 2.1))
    peak.closeSubpath()
    _wfill(p, peak, c["navy"], c["outline"])
    p.setPen(_pen("#7c96c9", 0.36))
    p.drawLine(QPointF(hx + 3.6, hy - 2.45), QPointF(hx + 6.5, hy - 1.8))

    bx, by = hx + 2.0, hy - 5.8
    _wfill(p, _ellipse(bx, by, 1.6, 1.5), c["gold"], c["gold_dark"], 0.35)
    _wfill(p, _ellipse(bx, by, 1.1, 1.04), c["navy"], None)
    p.setPen(_pen(c["ice"], 0.38))
    for k in range(4):
        a = math.pi / 4 * k
        r = 0.82 if k % 2 == 0 else 0.52
        p.drawLine(QPointF(bx - r * math.cos(a), by - r * math.sin(a)),
                   QPointF(bx + r * math.cos(a), by + r * math.sin(a)))
    _wfill(p, _ellipse(bx, by, 0.30, 0.30), "#ffffff", None)


def _waifu_head(p, c, hx, hy, blink, look, happy, closed=False, sway=0.0):
    """Face, eyes, bangs, side locks, and peaked cap."""
    dx = 0.55 * look
    ink = WAIFU["line"]
    face = QtGui.QPainterPath(QPointF(hx - 4.4, hy - 1.8))
    face.cubicTo(QPointF(hx - 4.6, hy + 2.6), QPointF(hx - 1.8, hy + 4.4), QPointF(hx + 0.8, hy + 4.35))
    face.cubicTo(QPointF(hx + 3.4, hy + 4.3), QPointF(hx + 4.6, hy + 2.2), QPointF(hx + 4.5, hy - 1.8))
    face.cubicTo(QPointF(hx + 4.2, hy - 4.4), QPointF(hx - 4.0, hy - 4.4), QPointF(hx - 4.4, hy - 1.8))
    face.closeSubpath()
    _wfill(p, face, c["skin"], c["outline"])

    for x in (hx - 0.95, hx + 3.85):
        col = QtGui.QColor(c["cheek"])
        col.setAlpha(215 if happy else 145)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QPointF(x, hy + 2.55), 0.78, 0.38)
    _waifu_eyes(p, c, ((hx + 0.25 + dx, hy + 1.05), (hx + 2.95 + dx, hy + 1.05)), blink, happy, closed)

    mouth = QtGui.QPainterPath(QPointF(hx + 1.25, hy + 3.15))
    p.setPen(_pen(ink, 0.38))
    if happy and not closed:
        mouth.quadTo(QPointF(hx + 1.85, hy + 4.15), QPointF(hx + 2.45, hy + 3.1))
        mouth.closeSubpath()
        p.setBrush(QtGui.QColor(c["mouth"]))
    elif closed:
        mouth.quadTo(QPointF(hx + 1.8, hy + 3.45), QPointF(hx + 2.25, hy + 3.25))
        p.setBrush(Qt.NoBrush)
    else:
        mouth.quadTo(QPointF(hx + 1.9, hy + 3.65), QPointF(hx + 2.5, hy + 3.0))
        p.setBrush(Qt.NoBrush)
    p.drawPath(mouth)

    # Bangs stay parted above the lashes and clear of the shoulder epaulettes
    fringe = QtGui.QPainterPath(QPointF(hx - 5.0, hy - 2.9))
    fringe.lineTo(QPointF(hx + 4.9, hy - 2.9))
    fringe.cubicTo(QPointF(hx + 5.3, hy - 0.6), QPointF(hx + 5.2 + 0.15 * sway, hy + 2.4),
                   QPointF(hx + 4.4 + 0.2 * sway, hy + 4.2))
    fringe.quadTo(QPointF(hx + 4.0, hy + 1.6), QPointF(hx + 4.0, hy - 0.8))
    fringe.quadTo(QPointF(hx + 3.2, hy - 1.8), QPointF(hx + 2.35, hy - 0.35))
    fringe.quadTo(QPointF(hx + 1.9, hy - 1.6), QPointF(hx + 1.15, hy - 2.0))
    fringe.quadTo(QPointF(hx + 0.35, hy - 0.55), QPointF(hx - 0.45, hy - 0.15))
    fringe.quadTo(QPointF(hx - 1.0, hy - 1.6), QPointF(hx - 1.75, hy - 2.0))
    fringe.quadTo(QPointF(hx - 2.55, hy - 0.6), QPointF(hx - 2.95, hy + 0.5))
    fringe.cubicTo(QPointF(hx - 3.3, hy + 2.2), QPointF(hx - 3.7 + 0.25 * sway, hy + 3.9),
                   QPointF(hx - 4.6 + 0.3 * sway, hy + 4.9))
    fringe.cubicTo(QPointF(hx - 5.4 + 0.15 * sway, hy + 2.8), QPointF(hx - 5.5, hy - 0.4), QPointF(hx - 5.0, hy - 2.9))
    fringe.closeSubpath()

    bang_grad = QtGui.QLinearGradient(hx, hy - 3.0, hx, hy + 5.4)
    bang_grad.setColorAt(0.0, QtGui.QColor(c["hair_mid"]))
    bang_grad.setColorAt(0.42, QtGui.QColor(c["hair"]))
    bang_grad.setColorAt(1.0, QtGui.QColor(c["hair_light"]))
    _wfill(p, fringe, QtGui.QBrush(bang_grad), c["outline"])

    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(c["hair_light"], 0.65))
    halo = QtGui.QPainterPath(QPointF(hx - 3.8, hy - 1.7))
    halo.quadTo(QPointF(hx, hy - 2.2), QPointF(hx + 3.8, hy - 1.6))
    p.drawPath(halo)

    _waifu_cap(p, c, hx, hy)


def _waifu_arm(p, c, sx, sy, angle, length=3.5, ice_palm=False, t=0.0):
    """Sleeve from (*sx*, *sy*), navy cuff with gold trim, hand, and optional frost glint."""
    a = math.radians(angle)
    ux, uy = math.sin(a), math.cos(a)
    end = QPointF(sx + length * ux, sy + length * uy)
    sleeve = QtGui.QPainterPath(QPointF(sx, sy))
    sleeve.lineTo(end)
    _wstroke(p, sleeve, c["coat"], 1.45, c["outline"])
    cuff = QtGui.QPainterPath(QPointF(sx + (length - 0.65) * ux, sy + (length - 0.65) * uy))
    cuff.lineTo(end)
    _wstroke(p, cuff, c["navy"], 1.5, c["outline"])
    p.setPen(_pen(c["gold"], 0.34))
    p.drawLine(QPointF(sx + (length - 0.65) * ux - 0.55 * uy, sy + (length - 0.65) * uy + 0.55 * ux),
               QPointF(sx + (length - 0.65) * ux + 0.55 * uy, sy + (length - 0.65) * uy - 0.55 * ux))
    hx_end, hy_end = end.x() + 0.48 * ux, end.y() + 0.48 * uy
    _wfill(p, _ellipse(hx_end, hy_end, 0.65, 0.65), c["skin"], c["outline"])
    if ice_palm:
        pulse = 0.8 + 0.25 * math.sin(t * 4.5)
        _ice_sparkle(p, hx_end + 1.0, hy_end - 1.0 - 0.25 * math.sin(t * 3.0), 1.05 * pulse, 0.92)


def _waifu_rapier(p, c, hx, hy, angle_deg):
    """Rapier with basket guard and ice-tipped blade."""
    a = math.radians(angle_deg)
    ux, uy = math.cos(a), math.sin(a)
    px, py = -uy, ux
    tip = QPointF(hx + 7.4 * ux, hy + 7.4 * uy)
    pommel = QPointF(hx - 1.2 * ux, hy - 1.2 * uy)
    blade = _poly(
        (hx + 0.5 * ux + 0.32 * px, hy + 0.5 * uy + 0.32 * py),
        (tip.x(), tip.y()),
        (hx + 0.5 * ux - 0.32 * px, hy + 0.5 * uy - 0.32 * py),
    )
    bgrad = QtGui.QLinearGradient(hx, hy, tip.x(), tip.y())
    bgrad.setColorAt(0.0, QtGui.QColor(c["steel"]))
    bgrad.setColorAt(0.7, QtGui.QColor("#ffffff"))
    bgrad.setColorAt(1.0, QtGui.QColor(c["ice"]))
    _wfill(p, blade, QtGui.QBrush(bgrad), c["outline"], 0.32)
    p.setPen(_pen(c["navy"], 0.65))
    p.drawLine(pommel, QPointF(hx + 0.4 * ux, hy + 0.4 * uy))
    guard = QtGui.QPainterPath(QPointF(hx + 0.45 * ux - 1.25 * px, hy + 0.45 * uy - 1.25 * py))
    guard.lineTo(QPointF(hx + 0.45 * ux + 1.25 * px, hy + 0.45 * uy + 1.25 * py))
    guard.quadTo(QPointF(hx - 0.45 * ux + 1.35 * px, hy - 0.45 * uy + 1.35 * py), pommel)
    p.setPen(_pen(c["gold"], 0.52))
    p.setBrush(Qt.NoBrush)
    p.drawPath(guard)
    _wfill(p, _ellipse(pommel.x(), pommel.y(), 0.4, 0.4), c["gold"], c["gold_dark"], 0.22)
    _ice_sparkle(p, tip.x(), tip.y(), 1.25, 0.96)


def _waifu_legs(p, c, xs, top, phase, swing):
    """Tall white boots with navy cuffs and soles."""
    for k, x in enumerate(xs):
        dx = 0.0 if phase is None else swing * math.sin(phase + (math.pi if k % 2 else 0.0))
        lift = 0.0 if phase is None else max(0.0, math.cos(phase + (math.pi if k % 2 else 0.0))) * 0.55
        bx = x + dx
        bot = 23.6 - lift
        _wfill(p, _rrect(bx, top, 1.48, bot - top, 0.55), c["coat"], c["outline"])
        _wfill(p, _rect(bx + 0.08, top + 0.25, 1.32, 0.62), c["navy"], None)
        p.setPen(_pen(c["gold"], 0.26))
        p.drawLine(QPointF(bx + 0.1, top + 0.88), QPointF(bx + 1.38, top + 0.88))
        _wfill(p, _ellipse(bx + 1.02, bot - 0.25, 1.15, 0.5), c["coat"], c["outline"])
        p.setPen(_pen(c["navy"], 0.42))
        p.drawLine(QPointF(bx - 0.05, bot + 0.05), QPointF(bx + 2.05, bot + 0.05))


def _waifu_coat(p, c, cx, top, hem, flare=0.0):
    """White uniform coat with navy lining, belt, buttons, collar, and gold epaulettes."""
    lining = _poly(
        (cx - 3.6 - flare, hem - 0.1),
        (cx + 3.5 + flare * 0.5, hem - 0.1),
        (cx + 3.2 + flare * 0.4, hem + 0.85),
        (cx - 4.1 - flare, hem + 0.9),
    )
    _wfill(p, lining, c["lining"], c["outline"])

    coat = QtGui.QPainterPath(QPointF(cx - 2.05, top))
    coat.lineTo(QPointF(cx + 2.05, top))
    coat.cubicTo(QPointF(cx + 2.5, top + 2.2), QPointF(cx + 3.1, hem - 2.0), QPointF(cx + 3.8 + flare * 0.5, hem - 0.1))
    coat.quadTo(QPointF(cx + 0.4, hem + 0.55), QPointF(cx - 3.9 - flare, hem - 0.05))
    coat.cubicTo(QPointF(cx - 3.2, hem - 2.0), QPointF(cx - 2.5, top + 2.2), QPointF(cx - 2.05, top))
    coat.closeSubpath()
    _wfill(p, coat, c["coat"], c["outline"])

    p.save()
    p.setClipPath(coat, Qt.IntersectClip)
    _wfill(p, _ellipse(cx - 3.7, (top + hem) / 2, 1.75, hem - top), c["coat_shade"], None)
    belt_y = top + (hem - top) * 0.46
    _wfill(p, _rect(cx - 4.5, belt_y, 9.0, 0.88), c["navy"], None)
    _wfill(p, _rect(cx - 5.0, hem - 0.42, 10.0, 0.6), c["navy_light"], None)
    p.restore()

    _wfill(p, _rrect(cx + 0.25, belt_y + 0.08, 1.05, 0.72, 0.2), c["gold"], c["gold_dark"], 0.25)
    p.setPen(_pen(c["coat_shade"], 0.36))
    p.drawLine(QPointF(cx + 0.78, top + 0.8), QPointF(cx + 0.78, hem - 0.3))
    for by in (top + 1.25, top + 2.15):
        for bx in (cx - 0.35, cx + 1.35):
            _wfill(p, _ellipse(bx, by, 0.26, 0.26), c["gold"], None)

    _wfill(p, _rrect(cx - 1.35, top - 0.55, 2.7, 0.82, 0.3), c["navy"], c["outline"], 0.35)
    _wfill(p, _poly((cx + 0.4, top - 0.1), (cx + 1.05, top + 0.35), (cx + 0.4, top + 0.9), (cx - 0.25, top + 0.35)),
           c["ice"], c["ice_deep"], 0.22)

    for sx in (cx - 2.15, cx + 2.15):
        _wfill(p, _rrect(sx - 0.75, top - 0.15, 1.5, 0.75, 0.35), c["gold"], c["gold_dark"], 0.28)


def _waifu_seated(p, c, hx, hy, sway):
    """Sitting on the ground with her coat flared around her."""
    _waifu_hair_back(p, c, hx, hy, sway)
    cx, top = hx - 0.4, hy + 4.2
    _wfill(p, _ellipse(cx - 5.2, 23.1, 1.25, 0.52), c["coat"], c["outline"])
    skirt = QtGui.QPainterPath(QPointF(cx - 2.0, top))
    skirt.lineTo(QPointF(cx + 2.0, top))
    skirt.quadTo(QPointF(cx + 3.6, top + 3.6), QPointF(cx + 5.7, 23.4))
    skirt.quadTo(QPointF(cx, 23.9), QPointF(cx - 5.7, 23.4))
    skirt.quadTo(QPointF(cx - 3.6, top + 3.6), QPointF(cx - 2.0, top))
    _wfill(p, skirt, c["coat"], c["outline"])
    p.save()
    p.setClipPath(skirt, Qt.IntersectClip)
    _wfill(p, _ellipse(cx - 5.2, 21.8, 2.3, 6.0), c["coat_shade"], None)
    _wfill(p, _rect(cx - 5.2, top + 2.2, 10.4, 0.85), c["navy"], None)
    _wfill(p, _rect(cx - 6.0, 23.0, 12.0, 0.9), c["navy_light"], None)
    p.restore()
    _wfill(p, _rrect(cx + 0.3, top + 2.28, 1.0, 0.68, 0.2), c["gold"], c["gold_dark"], 0.24)
    _wfill(p, _rrect(cx - 1.3, top - 0.5, 2.6, 0.78, 0.3), c["navy"], c["outline"], 0.35)
    for sx in (cx - 2.05, cx + 2.05):
        _wfill(p, _rrect(sx - 0.72, top - 0.12, 1.44, 0.72, 0.32), c["gold"], c["gold_dark"], 0.26)
    return cx, top


def _waifu(p, pose, t, blink, look, happy, dark):
    c = dict(WAIFU, outline=WAIFU["line_dark"] if dark else WAIFU["line"])
    _waifu_aura(p, t, pose, happy)
    if pose == "sleep":  # dozing where she sits, cap tipped over her brow
        nod = 0.28 * math.sin(t * 1.6)
        hx, hy = 15.8, 12.1 + nod
        cx, top = _waifu_seated(p, c, hx, hy, 0.25 * math.sin(t * 1.1))
        _waifu_arm(p, c, cx - 1.9, top + 0.8, 36.0, 3.0)
        _waifu_arm(p, c, cx + 1.9, top + 0.8, -22.0, 3.0)
        p.save()
        p.translate(hx, hy + 4.0)
        p.rotate(9.0 + 1.8 * math.sin(t * 1.6))
        p.translate(-hx, -(hy + 4.0))
        _waifu_head(p, c, hx, hy, False, 0.0, False, closed=True)
        p.restore()
        return
    if pose == "play":  # lunge forward with a rapier flick toward the toy
        flourish = math.sin(t * 10.0)
        hx, hy = 14.4, 9.9 + 0.25 * abs(flourish)
        top, hem, legs_top = hy + 4.1, 20.0, 19.4
        _waifu_hair_back(p, c, hx, hy, -2.0 + 0.6 * flourish, 22.9)
        _waifu_arm(p, c, hx - 2.1, top + 0.7, -36.0 - 10.0 * flourish, 3.3)
        _waifu_legs(p, c, (hx - 2.0, hx + 0.5), legs_top, None, 0.0)
        _waifu_coat(p, c, hx, top, hem, flare=0.6)
        arm_ang = 80.0 - 18.0 * max(0.0, flourish)
        a = math.radians(arm_ang)
        sx, sy, alen = hx + 2.0, top + 0.7, 3.6
        hand_x, hand_y = sx + (alen + 0.48) * math.sin(a), sy + (alen + 0.48) * math.cos(a)
        _waifu_rapier(p, c, hand_x, hand_y, 12.0 - 20.0 * max(0.0, flourish))
        _waifu_arm(p, c, sx, sy, arm_ang, alen)
        _waifu_head(p, c, hx, hy, blink, 0.85, False, sway=-1.2)
        return
    hx, hy = 16.4, 9.6
    top, hem, legs_top = hy + 4.1, 20.0, 19.4
    if pose in ("walk", "run"):
        run = pose == "run"
        phase = t * (17.0 if run else 9.0)
        bob = (0.55 if run else 0.3) * abs(math.sin(phase))
        swing = (42.0 if run else 22.0) * math.sin(phase)
        sway = (-2.8 if run else -0.9) - 0.5 * math.sin(phase * 2)
        if run:  # leaning into the run, hair streaming behind
            p.save()
            p.translate(16.8, 24.0)
            p.rotate(8.5)
            p.translate(-16.8, -24.0)
        _waifu_hair_back(p, c, hx, hy - bob, sway, 21.4 if run else 23.3)
        _waifu_arm(p, c, hx - 2.1, top + 0.7 - bob, -14.0 - swing)
        _waifu_legs(p, c, (hx - 1.9, hx + 0.4), legs_top - bob, phase, 1.65 if run else 1.05)
        _waifu_coat(p, c, hx, top - bob, hem - bob, flare=0.8 if run else 0.25)
        _waifu_arm(p, c, hx + 2.1, top + 0.7 - bob, 18.0 + swing)
        _waifu_head(p, c, hx, hy - bob, blink, look, happy, sway=sway * 0.4)
        if run:
            p.restore()
        return
    # sit (standing at ease with a frost glint) and hop (jump)
    hop = pose == "hop"
    sway = (-1.1 if hop else 0.65 * math.sin(t * 1.8))
    _waifu_hair_back(p, c, hx, hy, sway, 22.4 if hop else 23.5)
    _waifu_arm(p, c, hx - 2.1, top + 0.7, -126.0 if hop else -16.0)
    _waifu_legs(p, c, (hx - 1.9, hx + 0.4), legs_top, None, 0.0)
    _waifu_coat(p, c, hx, top, hem, flare=0.55 if hop else 0.1)
    _waifu_arm(p, c, hx + 2.1, top + 0.7, 126.0 if hop else 32.0 + 5.0 * math.sin(t * 1.4),
               ice_palm=not hop, t=t)
    _waifu_head(p, c, hx, hy, blink, look, happy or hop, sway=sway * 0.35)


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


# ---------------------------------------------------------------------------------------------- the one entry
def paint(p: QtGui.QPainter, kind: str, rect: QtCore.QRectF, pose: str, t: float = 0.0, facing: int = 1,
          blink: bool = False, look: float = 0.0, dark: bool = False, happy: bool = False) -> None:
    """Draw the *kind* pet ("cat", "dog", "penguin", "waifu", "wolf") in *pose* ("sit", "walk", "run", "play", "bow",
    "sleep", "hop", "happy"; a penguin runs on its belly) standing on the bottom
    of *rect*, centred across it and as large as it fits. *t*: the animation time (tail, legs, breathing); *facing*:
    1 right, -1 left; *blink*: eyes shut a moment; *look*: -1..1, the eyes turned back .. forward; *dark*: a dark
    backdrop (the penguin's, the waifu's and Wolf Chibi's outlines lighten); *happy*: just played with (smiling eyes, a dog's tongue and fast wag)."""
    s = min(rect.width() / UNIT_W, rect.height() / UNIT_H)
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.translate(rect.center().x() - UNIT_W * s / 2, rect.bottom() - UNIT_H * s)
        p.scale(s, s)
        if facing < 0:
            p.translate(UNIT_W, 0)
            p.scale(-1, 1)
        if kind == "dog":
            _dog(p, pose, t, blink, look, happy)
        elif kind == "penguin":
            _penguin(p, pose, t, blink, look, happy, dark)
        elif kind == "waifu":
            _waifu(p, pose, t, blink, look, happy, dark)
        elif kind == "wolf":
            _wolf(p, pose, t, blink, look, happy, dark)
        else:
            _cat(p, pose, t, blink, look, happy)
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
    """The *kind* pet's toy, a ball of radius *r* pixels at *centre*, turned by *spin* (radians) as it rolls: a ball of
    yarn for the cat, a tennis ball for the dog, a snowball for the penguin, an ice ball with a
    snowflake for the waifu, a golden chicken drumstick for Wolf Chibi."""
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
