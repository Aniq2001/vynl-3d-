"""A small pet idling in the status row (Customize theme… › Extras): a cat, a dog or a penguin. Off unless the person
switches it on (store.pet). It sits in the free stretch between the status message and the right corner (never on
the memory reading, the message, the festive props or the size grip), blinks, looks round, now and then strolls a few
steps, naps after a while, looks at the pointer when it comes near and hops with a heart when clicked.

It moves only while animations are on, graphics are High and the app is in front; otherwise it sits still and no timer
runs. The timer repaints only the pet's own small box."""
from __future__ import annotations

import math
import random

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion, pet_art
from . import theme as th

KINDS = [("cat", "Cat"), ("dog", "Dog"), ("penguin", "Penguin")]
FPS = 15
ART_H = 20  # the pet's drawing height (px), a little less on a thin row
ROOM = 10  # extra width beside the drawing for the heart and the "z"
GAP = 14  # kept clear of the message text and of what stands on the right
WALK_SPEED = 13.0  # px a second
SIT_S = (4.0, 10.0)
NAP_AFTER_S = (50.0, 70.0)  # awake this long, it naps ...
NAP_S = (45.0, 90.0)  # ... for this long (the pointer or a click wakes it sooner)
HOP_S = 0.7
HAPPY_S = 2.0
HEART_S = 1.3
BLINK_S = 0.15
NEAR_X, NEAR_Y = 140, 50  # the pointer this near (px) wakes it and catches its eye


def _graphics_animate() -> bool:
    from . import graphics

    return bool(graphics.current().animations)


class Pet(QtWidgets.QWidget):
    """The pet, a child of the status bar *bar*. *rng*: its random choices (a seeded one in tests)."""

    def __init__(self, bar: QtWidgets.QStatusBar, kind: str = "cat", rng: random.Random | None = None):
        super().__init__(bar)
        self.setObjectName("StatusPet")
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self._bar = bar
        self._rng = rng or random.Random()
        self._kind = kind if kind in dict(KINDS) else "cat"
        self._on = False
        self._t = 0.0  # animation time
        self._pose = "sit"
        self._pose_left = self._rng.uniform(*SIT_S)  # time left in the pose (sit, sleep, hop)
        self._awake = 0.0  # time since it last woke
        self._nap_at = self._rng.uniform(*NAP_AFTER_S)
        self._x = None  # the widget's left edge in the bar (float, for smooth walking)
        self._target = 0.0
        self._facing = -1
        self._look = 0.0
        self._glance = 0.0  # time left of a look round
        self._blink_in = self._rng.uniform(2.5, 5.0)
        self._blink = 0.0
        self._happy = 0.0
        self._hop = 0.0  # time into a hop
        self._hearts: list[float] = []  # each heart's age
        self._place_queued = False
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(int(1000 / FPS))
        self._timer.timeout.connect(self._tick)
        self._last = None  # perf time of the last tick
        self._clock = QtCore.QElapsedTimer()
        bar.installEventFilter(self)
        bar.messageChanged.connect(lambda *_: self.place_soon())
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(lambda *_: self.sync())
        self.hide()

    # ------------------------------------------------------------------ settings
    def set_on(self, on: bool) -> None:
        self._on = bool(on)
        if self._on:
            self._watch()
            self._place()
        else:
            self.hide()
        self.sync()

    def is_on(self) -> bool:
        return self._on

    def set_kind(self, kind: str) -> None:
        if kind in dict(KINDS) and kind != self._kind:
            self._kind = kind
            self.update()

    def kind(self) -> str:
        return self._kind

    # ------------------------------------------------------------------ what it is doing
    def pose(self) -> str:
        return self._pose

    def look(self) -> float:
        """Where its eyes turn: -1 left .. 1 right (on screen)."""
        return self._look

    def hearts(self) -> list[float]:
        return list(self._hearts)

    def moving(self) -> bool:
        return self._timer.isActive()

    # ------------------------------------------------------------------ where it lives
    def _watch(self) -> None:
        """Follow the widgets that bound its stretch (they may be made after the pet)."""
        for w in self._bounds():
            if w is not None and not w.property("_pet_watched"):
                w.setProperty("_pet_watched", True)
                w.installEventFilter(self)

    def _bounds(self):
        bar = self._bar
        strip = bar.findChild(QtWidgets.QWidget, "statusStrip")
        msg = bar.findChild(QtWidgets.QLabel, "statusMessage")
        props = bar.findChild(QtWidgets.QWidget, "FestiveProps")
        grip = bar.findChild(QtWidgets.QSizeGrip)
        meter = msg.parentWidget().layout().itemAt(0).widget() if msg is not None and msg.parentWidget() and \
            msg.parentWidget().layout() and msg.parentWidget().layout().count() else None
        return strip, msg, props, grip, meter

    def span(self) -> tuple[int, int]:
        """The x range (in the status bar) the pet may stand in: from past the status message's text to before the
        festive props, the size grip or the corner."""
        bar = self._bar
        strip, msg, props, grip, meter = self._bounds()
        left = 4
        if meter is not None and meter.isVisible():
            left = max(left, meter.mapTo(bar, QtCore.QPoint(meter.width(), 0)).x() + GAP)
        if msg is not None and msg.isVisible():
            text = msg.text()
            end = msg.contentsRect().left() + (msg.fontMetrics().horizontalAdvance(text) if text else 0)
            left = max(left, msg.mapTo(bar, QtCore.QPoint(end, 0)).x() + GAP)
        right = bar.width() - 4
        for w in (props, grip):
            if w is not None and w.isVisible() and w.parentWidget() is bar:
                right = min(right, w.geometry().left() - GAP // 2)
        return left, right

    def _size(self) -> QtCore.QSize:
        h = max(12, self._bar.height())
        art_h = min(ART_H, h - 4)
        art_w = int(math.ceil(art_h * pet_art.UNIT_W / pet_art.UNIT_H))
        return QtCore.QSize(art_w + 2 * ROOM, h)

    def place_soon(self) -> None:
        if not self._place_queued:
            self._place_queued = True
            QtCore.QTimer.singleShot(0, self, self._place)

    def _place(self) -> None:
        self._place_queued = False
        if not self._on or not self._bar.isVisible():
            return
        left, right = self.span()
        size = self._size()
        if right - left < size.width():  # no room: not shown, still switched on
            if not self.isHidden():
                self.hide()
            return
        if self._x is None:
            self._x = float(right - size.width())  # starts at the right end
            self._target = self._x
        self._x = min(max(self._x, float(left)), float(right - size.width()))
        self._target = min(max(self._target, float(left)), float(right - size.width()))
        self.setGeometry(int(round(self._x)), 0, size.width(), size.height())
        if self.isHidden():
            self.show()
            self.raise_()

    # ------------------------------------------------------------------ moving or not
    def _app_active(self) -> bool:
        app = QtWidgets.QApplication.instance()
        return bool(app is not None and app.applicationState() == Qt.ApplicationActive
                    and not self.window().isMinimized())

    def _wanted(self) -> bool:
        return bool(self._on and self.isVisible() and motion.enabled() and _graphics_animate() and self._app_active())

    def sync(self) -> None:
        """Start or stop the timer, as the setting, animations and the app's state now say."""
        if self._wanted():
            if not self._timer.isActive():
                self._clock.start()
                self._timer.start()
        elif self._timer.isActive():
            self._timer.stop()
            self._pose, self._hop, self._hearts, self._blink = ("sit" if self._pose == "hop" else self._pose), 0.0, [], 0.0
            self.update()

    def _tick(self) -> None:
        if not self._wanted():
            self.sync()
            return
        dt = min(0.25, self._clock.restart() / 1000.0)
        self.advance(dt, QtGui.QCursor.pos())
        self.update()

    # ------------------------------------------------------------------ behaviour
    def _centre_x(self) -> float:
        return (self._x if self._x is not None else self.x()) + self.width() / 2.0

    def _near(self, pointer: QtCore.QPoint | None) -> float | None:
        """How far right of the pet (px, on screen) the pointer is, when it is near; else None."""
        if pointer is None or not self.isVisible():
            return None
        c = self.mapToGlobal(QtCore.QPoint(self.width() // 2, self.height() // 2))
        dx, dy = pointer.x() - c.x(), pointer.y() - c.y()
        return float(dx) if abs(dx) <= NEAR_X and abs(dy) <= NEAR_Y else None

    def _sit(self, seconds: float | None = None) -> None:
        self._pose = "sit"
        self._pose_left = seconds if seconds is not None else self._rng.uniform(*SIT_S)

    def _wake(self) -> None:
        self._awake = 0.0
        self._nap_at = self._rng.uniform(*NAP_AFTER_S)
        self._sit()

    def advance(self, dt: float, pointer: QtCore.QPoint | None = None) -> None:
        """Move the pet on by *dt* seconds; *pointer*: where the pointer is on screen (None: far away)."""
        self._t += dt
        self._awake += dt if self._pose != "sleep" else 0.0
        self._hearts = [a + dt for a in self._hearts if a + dt < HEART_S]
        self._happy = max(0.0, self._happy - dt)
        self._blink = max(0.0, self._blink - dt)
        self._blink_in -= dt
        if self._blink_in <= 0:
            self._blink, self._blink_in = BLINK_S, self._rng.uniform(2.5, 5.0)
        near = self._near(pointer)
        if self._pose == "hop":
            self._hop += dt
            if self._hop >= HOP_S:
                self._hop = 0.0
                self._sit()
        elif near is not None:
            if self._pose in ("sleep", "walk"):
                self._wake()
            self._facing = 1 if near > 0 else -1
            self._look = max(-1.0, min(1.0, near / 40.0))
            self._glance = 0.0
            self._pose_left = max(self._pose_left, 1.0)  # stays sitting while watched
        else:
            self._idle(dt)
        self._place_x()

    def _idle(self, dt: float) -> None:
        if self._glance > 0:
            self._glance -= dt
        elif self._pose != "sleep":
            self._look *= max(0.0, 1.0 - 4.0 * dt)
        if self._pose == "walk":
            step = WALK_SPEED * dt
            gap = self._target - (self._x or 0.0)
            if abs(gap) <= step:
                self._x = self._target
                self._sit()
            else:
                self._x = (self._x or 0.0) + math.copysign(step, gap)
                self._facing = 1 if gap > 0 else -1
            return
        self._pose_left -= dt
        if self._pose == "sit" and self._awake >= self._nap_at:  # time for a nap
            self._pose, self._pose_left, self._look, self._glance = "sleep", self._rng.uniform(*NAP_S), 0.0, 0.0
            return
        if self._pose_left > 0:
            return
        if self._pose == "sleep":
            self._wake()
            return
        roll = self._rng.random()
        if roll < 0.55 and self._walk():
            return
        self._sit()
        if roll < 0.85:  # a look round
            self._look, self._glance = self._rng.choice((-1.0, -0.6, 0.6, 1.0)), self._rng.uniform(1.0, 2.2)

    def _walk(self) -> bool:
        """Set off a few steps along the row; False when there is no room."""
        if self._x is None:
            return False
        left, right = self.span()
        hi = right - self.width()
        if hi - left < 20:
            return False
        for _ in range(6):
            target = self._x + self._rng.choice((-1, 1)) * self._rng.uniform(20.0, 110.0)
            target = min(max(target, float(left)), float(hi))
            if abs(target - self._x) >= 15:
                self._target, self._pose = target, "walk"
                return True
        return False

    def _place_x(self) -> None:
        if self._x is None or not self._on:
            return
        left, right = self.span()
        hi = right - self.width()
        if hi < left:
            return
        self._x = min(max(self._x, float(left)), float(hi))
        self._target = min(max(self._target, float(left)), float(hi))
        x = int(round(self._x))
        if x != self.x():
            self.move(x, 0)

    # ------------------------------------------------------------------ events
    def eventFilter(self, obj, e):
        if e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move, QtCore.QEvent.Show, QtCore.QEvent.Hide):
            if obj is self._bar and e.type() == QtCore.QEvent.Show:
                self._watch()
            self.place_soon()
        return False

    def showEvent(self, e):
        super().showEvent(e)
        self.sync()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.sync()

    def body_rect(self) -> QtCore.QRectF:
        """Where the pet is drawn now (widget coordinates), lifted while it hops."""
        size = self._size()
        art_h = min(ART_H, size.height() - 4)
        art_w = art_h * pet_art.UNIT_W / pet_art.UNIT_H
        lift = math.sin(math.pi * min(1.0, self._hop / HOP_S)) * 4.0 if self._pose == "hop" else 0.0
        return QtCore.QRectF((self.width() - art_w) / 2.0, self.height() - 2 - art_h - lift, art_w, art_h)

    def mouseMoveEvent(self, e):
        on = self.body_rect().contains(e.position()) and self.moving()
        self.setCursor(Qt.PointingHandCursor if on else Qt.ArrowCursor)
        e.ignore()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self.body_rect().contains(e.position()) or not (
                self.moving() or (motion.enabled() and _graphics_animate())):
            e.ignore()
            return
        self._pose, self._hop, self._happy = "hop", 0.0, HAPPY_S
        self._awake = 0.0
        self._hearts.append(0.0)
        e.accept()
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            still = not self.moving()
            pal = th.palette()
            dark = th.qcolor(pal["backdrop"]).lightness() <= 128
            body = self.body_rect()
            look = self._look * self._facing  # the drawing's look is back .. forward
            pet_art.paint(p, self._kind, body, self._pose, t=0.0 if still else self._t, facing=self._facing,
                          blink=self._blink > 0 and self._pose != "sleep", look=look, dark=dark,
                          happy=self._happy > 0)
            head_x = body.center().x() + self._facing * body.width() * 0.32
            if self._pose == "sleep":
                size = max(5.0, body.height() * 0.3)
                rise = (self._t * 0.5) % 1.0 if not still else 0.4
                at = QtCore.QPointF(head_x + self._facing * 3.0 - size * 0.4, body.top() - size * 0.2 - rise * 3.0)
                pet_art.paint_z(p, at, size, 1.0 - 0.6 * rise, pal.get("muted", "#8a8f98"))
            for age in self._hearts:
                f = age / HEART_S
                centre = QtCore.QPointF(head_x + self._facing * (3.0 + 2.0 * f), body.top() + 2.0 - 7.0 * f)
                pet_art.paint_heart(p, centre, 7.0, 1.0 - f * f)
        finally:
            p.end()
