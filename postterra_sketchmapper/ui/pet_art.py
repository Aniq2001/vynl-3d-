"""The pets' drawings: a cat, a dog and a penguin, each sitting, walking, sleeping or hopping, in the app's flat style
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


# ---------------------------------------------------------------------------------------------- the one entry
def paint(p: QtGui.QPainter, kind: str, rect: QtCore.QRectF, pose: str, t: float = 0.0, facing: int = 1,
          blink: bool = False, look: float = 0.0, dark: bool = False, happy: bool = False) -> None:
    """Draw the *kind* pet ("cat", "dog", "penguin") in *pose* ("sit", "walk", "run", "play", "sleep", "hop"; a
    penguin runs on its belly) standing on the bottom
    of *rect*, centred across it and as large as it fits. *t*: the animation time (tail, legs, breathing); *facing*:
    1 right, -1 left; *blink*: eyes shut a moment; *look*: -1..1, the eyes turned back .. forward; *dark*: a dark
    backdrop (the penguin's outline lightens); *happy*: just played with (smiling eyes, a dog's tongue and fast wag)."""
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


TOYS = {"cat": ("#ec7fa0", "#a8405f"), "dog": ("#cfe24a", "#6f7f17"), "penguin": ("#f6f9fc", "#7f95ab")}


def paint_toy(p: QtGui.QPainter, kind: str, centre: QPointF, r: float, spin: float = 0.0, alpha: float = 1.0) -> None:
    """The *kind* pet's toy, a ball of radius *r* pixels at *centre*, turned by *spin* (radians) as it rolls: a ball of
    yarn for the cat, a tennis ball for the dog, a snowball for the penguin."""
    fill, line = TOYS.get(kind, TOYS["cat"])
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setOpacity(p.opacity() * max(0.0, min(1.0, alpha)))
        p.translate(centre)
        if kind == "cat":  # a loose strand trailing on the ground
            strand = QtGui.QPainterPath(QPointF(0.0, r))
            strand.quadTo(QPointF(-r * 1.2, r * 1.05), QPointF(-r * 2.0, r * 0.75))
            p.setPen(_pen(line, max(0.8, r * 0.16)))
            p.setBrush(Qt.NoBrush)
            p.drawPath(strand)
        p.rotate(math.degrees(spin))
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
