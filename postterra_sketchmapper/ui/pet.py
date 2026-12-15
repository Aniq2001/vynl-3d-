"""A small pet living in the status row (Customize theme… › Extras): a cat, a dog, a penguin, a chibi girl (the
waifu) or a chibi wolf-girl (Wolf Chibi). Off unless the person switches it on (store.pet). It has the free stretch between the status message and the right corner to itself (never
the memory reading, the message, the festive props or the size grip): it walks left and right along it, sits and looks
round, plays with its toy (a ball of yarn, a tennis ball, a snowball, an ice ball, a chicken drumstick: a play bow, a pat, then a chase; the penguin
chases on its belly), naps after a while, looks at the pointer when it comes near and hops with a heart when clicked.
While it shows, the status row is a little taller (:data:`ROW_H`) so it can be big enough to see.

It moves only while animations are on, graphics are High and the app is in front; otherwise it sits still and no timer
runs. The timer repaints only where the pet and its toy were and are."""
from __future__ import annotations

import math
import random

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion, pet_art
from . import theme as th

KINDS = [("cat", "Cat"), ("dog", "Dog"), ("penguin", "Penguin"), ("waifu", "Waifu"), ("wolf", "Wolf Chibi")]
FPS = 15
ART_H = 28  # the pet's drawing height (px)
ROW_H = 34  # the status row is at least this tall while the pet shows
ROOM = 12  # room beside the drawing for the heart and the "z"
GAP = 14  # kept clear of the message text and of what stands on the right
CORNER = 110  # the end of the status row kept for it: messages and the tool's hint line are cut short before it
WALK_SPEED = 22.0  # px a second
RUN_SPEED = {"cat": 50.0, "dog": 54.0, "penguin": 60.0, "waifu": 48.0, "wolf": 52.0}  # chasing the toy (the penguin slides)
WALK_PX = (60.0, 350.0)  # how far one stroll goes
SIT_S = (2.5, 6.0)
NAP_AFTER_S = (35.0, 55.0)  # awake this long, it naps ...
NAP_S = (18.0, 35.0)  # ... for this long (the pointer or a click wakes it sooner)
WALK_EVERY_S = 15.0  # sitting about longer than this, it goes for a stroll ...
PLAY_EVERY_S = 40.0  # ... and without a game for this long, it fetches its toy
PLAY_ROUNDS = (2, 4)  # pats in one game
BOW_S, BAT_AT_S = 0.9, 0.5  # a play bow lasts this long; the paw sends the toy off this far into it
BAT_SPEED = (75.0, 135.0)  # px a second
TOY_DRAG = 1.5  # the toy slows by this share a second
TOY_FADE_S = 1.2
GAME_MAX_S = 14.0  # a chase that can't end in this long is over
HOP_S = 0.7
HAPPY_S = 2.0
HEART_S = 1.3
BLINK_S = 0.15
NEAR_X, NEAR_Y = 140, 50  # the pointer this near (px) wakes it and catches its eye


def _graphics_animate() -> bool:
    from . import graphics

    return bool(graphics.current().animations)


class Pet(QtWidgets.QWidget):
    """The pet, a child of the status bar *bar*, covering its free stretch. *rng*: its random choices (a seeded one in
    tests)."""

    def __init__(self, bar: QtWidgets.QStatusBar, kind: str = "cat", rng: random.Random | None = None):
        super().__init__(bar)
        self.setObjectName("StatusPet")
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self._bar = bar
        self._row_min: int | None = None  # the row's own minimum height, put back when the pet goes (no strip)
        self._strut: QtWidgets.QWidget | None = None  # holds the row at ROW_H from inside its strip (see set_on)
        self._rng = rng or random.Random()
        self._kind = kind if kind in dict(KINDS) else "cat"
        self._on = False
        self._t = 0.0  # animation time
        self._pose = "sit"
        self._pose_left = 2.0  # time left in the pose (sit, sleep); the first look round comes soon
        self._awake = 0.0  # time since it last woke
        self._nap_at = self._rng.uniform(*NAP_AFTER_S)
        self._since_walk = 0.0
        self._since_play = 0.0
        self._px: float | None = None  # the middle of the pet, in the status bar's x
        self._target = 0.0
        self._last_way = -1
        self._facing = -1
        self._look = 0.0
        self._glance = 0.0  # time left of a look round
        self._blink_in = self._rng.uniform(2.5, 5.0)
        self._blink = 0.0
        self._happy = 0.0
        self._hop = 0.0  # time into a hop
        self._hearts: list[float] = []  # each heart's age
        self._toy: dict | None = None  # {"x" (status bar x), "vx", "spin", "fade" (None, or time into fading)}
        self._game = {"rounds": 0, "bow": 0.0, "batted": False, "time": 0.0}
        self._dirty = QtCore.QRect()
        self._place_queued = False
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(int(1000 / FPS))
        self._timer.timeout.connect(self._tick)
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
        strut = self._row_strut()
        if self._on:
            if strut is not None:  # a spacer in the row's own layout: the row still grows for anything taller (the
                strut.show()       # command messages); a minimum height on the bar would pin it at ROW_H
            else:
                if self._row_min is None:
                    self._row_min = self._bar.minimumHeight()
                self._bar.setMinimumHeight(max(self._row_min, ROW_H))
            self._watch()
            self._place()
        else:
            self.hide()
            if strut is not None:
                strut.hide()
            if self._row_min is not None:
                self._bar.setMinimumHeight(self._row_min)
                self._row_min = None
        self.sync()

    def _row_strut(self) -> QtWidgets.QWidget | None:
        """The pet's corner: a spacer CORNER wide at the end of the status row's strip, ROW_H tall less the bar's own
        3 + 2 px above and below the strip (made once; None when the bar has no strip). The message, and the hint line
        laid over it, end before it, so the pet always has a place to sit."""
        if self._strut is None:
            strip = self._bounds()[0]
            if strip is None or strip.layout() is None:
                return None
            self._strut = QtWidgets.QWidget(strip)
            self._strut.setObjectName("PetStrut")
            self._strut.setFixedSize(CORNER, ROW_H - 5)
            self._strut.hide()
            strip.layout().addWidget(self._strut)
        return self._strut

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
        """"sit", "walk", "run" (chasing its toy), "play" (a play bow, patting the toy), "sleep" or "hop"."""
        return self._pose

    def facing(self) -> int:
        """1: facing right, -1: facing left."""
        return self._facing

    def look(self) -> float:
        """Where its eyes turn: -1 left .. 1 right (on screen)."""
        return self._look

    def hearts(self) -> list[float]:
        return list(self._hearts)

    def moving(self) -> bool:
        return self._timer.isActive()

    # ------------------------------------------------------------------ where it lives
    def _watch(self) -> None:
        """Follow the widgets that bound its stretch (they may be made after the pet), lines laid over the message
        included."""
        bounds = self._bounds()
        msg = bounds[1]
        over = msg.findChildren(QtWidgets.QLabel, options=Qt.FindDirectChildrenOnly) if msg is not None else []
        for w in (*bounds, *over):
            if w is not None and not w.property("_pet_watched"):
                w.setProperty("_pet_watched", True)
                w.installEventFilter(self)

    def _bounds(self):
        bar = self._bar
        strip = bar.findChild(QtWidgets.QWidget, "statusStrip")
        msg = bar.findChild(QtWidgets.QLabel, "statusMessage")
        props = bar.findChild(QtWidgets.QWidget, "FestiveProps")
        grip = bar.findChild(QtWidgets.QSizeGrip)
        row = msg.parentWidget().layout() if msg is not None and msg.parentWidget() is not None else None
        meter = row.itemAt(0).widget() if row is not None and row.count() else None
        return strip, msg, props, grip, meter

    def span(self) -> tuple[int, int]:
        """The x range (in the status bar) that is the pet's: from past the status message's text (and the text of a
        line laid over it, such as the tool's hint, ui/large_toolset.py) to before the festive props, the size grip
        or the corner."""
        bar = self._bar
        strip, msg, props, grip, meter = self._bounds()
        left = 4
        if meter is not None and meter.isVisible():
            left = max(left, meter.mapTo(bar, QtCore.QPoint(meter.width(), 0)).x() + GAP)
        if msg is not None and msg.isVisible():
            lines = [msg] + [w for w in msg.findChildren(QtWidgets.QLabel, options=Qt.FindDirectChildrenOnly)
                             if w.isVisible()]
            for w in lines:
                text = w.text()
                end = w.contentsRect().left() + min(w.width(), w.fontMetrics().horizontalAdvance(text) if text else 0)
                left = max(left, w.mapTo(bar, QtCore.QPoint(end, 0)).x() + GAP)
        right = bar.width() - 4
        for w in (props, grip):
            if w is not None and w.isVisible() and w.parentWidget() is bar:
                right = min(right, w.geometry().left() - GAP // 2)
        return left, right

    def _art(self) -> tuple[float, float]:
        """The drawing's height and width (px)."""
        h = max(12, self.height() if self._on and not self.isHidden() else self._bar.height())
        art_h = float(min(ART_H, max(12, h - 6)))
        return art_h, art_h * pet_art.UNIT_W / pet_art.UNIT_H

    def _toy_r(self) -> float:
        return self._art()[0] * 0.17

    def _limits(self) -> tuple[float, float]:
        """Where the middle of the pet may be (status bar x)."""
        left, right = self.span()
        half = self._art()[1] / 2.0 + 2.0
        return left + half, max(left + half, right - half)

    def place_soon(self) -> None:
        if not self._place_queued:
            self._place_queued = True
            QtCore.QTimer.singleShot(0, self, self._place)

    def _place(self) -> None:
        self._place_queued = False
        if not self._on or not self._bar.isVisible():
            return
        self._watch()  # a line laid over the message since (the tool's hint) moves it too
        left, right = self.span()
        art_w = self._art()[1]
        if right - left < art_w + 2 * ROOM:  # no room: not shown, still switched on
            if not self.isHidden():
                self.hide()
            return
        self.setGeometry(left, 0, right - left, self._bar.height())
        if self._px is None:
            self._px = float(right) - art_w / 2.0 - 4.0  # starts at the right end
            self._target = self._px
        self._keep_inside()
        if self.isHidden():
            self.show()
            self.raise_()
        self.update()

    def _keep_inside(self) -> None:
        if self._px is None:
            return
        lo, hi = self._limits()
        self._px = min(max(self._px, lo), hi)
        self._target = min(max(self._target, lo), hi)
        if self._toy is not None:
            left, right = self.span()
            r = self._toy_r()
            self._toy["x"] = min(max(self._toy["x"], left + r), right - r)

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
            if self._pose in ("hop", "walk", "run", "play"):
                self._sit()
            self._toy, self._hop, self._hearts, self._blink = None, 0.0, [], 0.0
            self.update()

    def _tick(self) -> None:
        if not self._wanted():
            self.sync()
            return
        dt = min(0.25, self._clock.restart() / 1000.0)
        before = self._extent()
        self.advance(dt, QtGui.QCursor.pos())
        self.update(before.united(self._extent()))

    def _extent(self) -> QtCore.QRect:
        """Where the pet, its hearts, its "z" and its toy are drawn now (widget coordinates)."""
        body = self.body_rect()
        r = QtCore.QRectF(body.left() - ROOM, 0, body.width() + 2 * ROOM, self.height())
        toy = self.toy_rect()
        if toy is not None:
            r = r.united(toy.adjusted(-2.5 * toy.width(), -2, 2, 2))
        return r.toAlignedRect()

    # ------------------------------------------------------------------ behaviour
    def _near(self, pointer: QtCore.QPoint | None) -> float | None:
        """How far right of the pet (px, on screen) the pointer is, when it is near; else None."""
        if pointer is None or not self.isVisible():
            return None
        c = self.mapToGlobal(self.body_rect().center().toPoint())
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
        if self._pose != "sleep":
            self._awake += dt
            self._since_play += dt
            if self._pose != "walk":
                self._since_walk += dt
        self._hearts = [a + dt for a in self._hearts if a + dt < HEART_S]
        self._happy = max(0.0, self._happy - dt)
        self._blink = max(0.0, self._blink - dt)
        self._blink_in -= dt
        if self._blink_in <= 0:
            self._blink, self._blink_in = BLINK_S, self._rng.uniform(2.5, 5.0)
        self._roll_toy(dt)
        near = self._near(pointer)
        if self._pose == "hop":
            self._hop += dt
            if self._hop >= HOP_S:
                self._hop = 0.0
                self._sit()
        elif self._pose in ("play", "run"):
            self._play(dt)
        elif near is not None:
            if self._pose in ("sleep", "walk"):
                self._wake()
            self._facing = 1 if near > 0 else -1
            self._look = max(-1.0, min(1.0, near / 40.0))
            self._glance = 0.0
            self._pose_left = max(self._pose_left, 1.0)  # stays sitting while watched
        else:
            self._idle(dt)
        self._keep_inside()

    def _idle(self, dt: float) -> None:
        if self._glance > 0:
            self._glance -= dt
        elif self._pose != "sleep":
            self._look *= max(0.0, 1.0 - 4.0 * dt)
        if self._pose == "walk":
            if self._step_to(self._target, WALK_SPEED * dt):
                self._since_walk = 0.0
                self._sit()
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
        if self._since_play >= PLAY_EVERY_S and self._start_game():
            return
        if self._since_walk >= WALK_EVERY_S and self._walk():
            return
        roll = self._rng.random()
        if roll < 0.45 and self._walk():
            return
        if roll < 0.7 and self._start_game():
            return
        self._sit()
        self._look, self._glance = self._rng.choice((-1.0, -0.6, 0.6, 1.0)), self._rng.uniform(1.0, 2.2)  # a look round

    def _step_to(self, target: float, step: float) -> bool:
        """Move toward *target* by *step*, facing that way; True on arriving."""
        if self._px is None:
            return True
        gap = target - self._px
        if abs(gap) <= step:
            self._px = target
            return True
        self._px += math.copysign(step, gap)
        self._facing = 1 if gap > 0 else -1
        return False

    def _walk(self) -> bool:
        """Set off along the row, mostly the other way from the last stroll; False when there is no room."""
        if self._px is None:
            return False
        lo, hi = self._limits()
        room = {-1: self._px - lo, 1: hi - self._px}
        ways = [w for w in (-1, 1) if room[w] >= WALK_PX[0]]
        if not ways:
            return False
        way = -self._last_way if -self._last_way in ways and self._rng.random() < 0.75 else self._rng.choice(ways)
        self._target = self._px + way * self._rng.uniform(WALK_PX[0], min(WALK_PX[1], room[way]))
        self._pose, self._last_way, self._facing = "walk", way, way
        return True

    # ------------------------------------------------------------------ the game
    def _start_game(self) -> bool:
        """Fetch the toy and start a game; False when there is no room for one."""
        if self._px is None:
            return False
        lo, hi = self._limits()
        if hi - lo < 120:
            return False
        if (self._facing > 0 and hi - self._px < 60) or (self._facing < 0 and self._px - lo < 60):
            self._facing = -self._facing  # play toward the open side
        art_w, r = self._art()[1], self._toy_r()
        self._toy = {"x": self._px + self._facing * (art_w * 0.5 + r), "vx": 0.0, "spin": 0.0, "fade": None}
        self._game = {"rounds": self._rng.randint(*PLAY_ROUNDS), "bow": 0.0, "batted": False, "time": 0.0}
        self._pose, self._since_play, self._look = "play", 0.0, 0.0
        self._keep_inside()
        return True

    def _end_game(self) -> None:
        if self._toy is not None and self._toy["fade"] is None:
            self._toy["fade"] = 0.0
        self._happy = HAPPY_S
        self._sit()

    def _play(self, dt: float) -> None:
        g, toy = self._game, self._toy
        if toy is None or toy["fade"] is not None:
            self._sit()
            return
        g["time"] += dt
        if self._pose == "play":
            g["bow"] += dt
            if not g["batted"] and g["bow"] >= BAT_AT_S:
                toy["vx"] = self._facing * self._rng.uniform(*BAT_SPEED)
                g["batted"], g["rounds"] = True, g["rounds"] - 1
            if g["bow"] >= BOW_S:
                self._pose = "run"
            return
        # running after the toy: catch up with it from the side it is on
        art_w, r = self._art()[1], self._toy_r()
        way = 1 if toy["x"] >= self._px else -1
        target = toy["x"] - way * (art_w * 0.5 + r)
        arrived = self._step_to(target, RUN_SPEED.get(self._kind, 50.0) * dt)
        self._facing = way
        if arrived and abs(toy["vx"]) < 20.0:
            if g["rounds"] > 0:
                lo, hi = self._limits()
                if (way > 0 and hi - self._px < 50) or (way < 0 and self._px - lo < 50):
                    self._end_game()  # cornered: the game is over
                    return
                self._pose, g["bow"], g["batted"] = "play", 0.0, False
            else:
                self._end_game()
        elif g["time"] > GAME_MAX_S:
            self._end_game()

    def _roll_toy(self, dt: float) -> None:
        toy = self._toy
        if toy is None:
            return
        if toy["fade"] is not None:
            toy["fade"] += dt
            if toy["fade"] >= TOY_FADE_S:
                self._toy = None
                return
        r = self._toy_r()
        toy["x"] += toy["vx"] * dt
        toy["spin"] += toy["vx"] * dt / max(1.0, r)
        toy["vx"] *= math.exp(-TOY_DRAG * dt)
        if abs(toy["vx"]) < 3.0:
            toy["vx"] = 0.0
        left, right = self.span()
        if toy["x"] < left + r or toy["x"] > right - r:  # off the end of the stretch: it bounces back
            toy["x"] = min(max(toy["x"], left + r), right - r)
            toy["vx"] = -0.6 * toy["vx"]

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
        art_h, art_w = self._art()
        cx = (self._px if self._px is not None else self.x() + self.width() / 2.0) - self.x()
        lift = math.sin(math.pi * min(1.0, self._hop / HOP_S)) * 4.0 if self._pose == "hop" else 0.0
        return QtCore.QRectF(cx - art_w / 2.0, self.height() - 2 - art_h - lift, art_w, art_h)

    def toy_rect(self) -> QtCore.QRectF | None:
        """Where the toy is (widget coordinates); None without one."""
        if self._toy is None:
            return None
        r = self._toy_r()
        return QtCore.QRectF(self._toy["x"] - self.x() - r, self.height() - 2 - 2 * r, 2 * r, 2 * r)

    def mouseMoveEvent(self, e):
        on = self.body_rect().contains(e.position()) and self.moving()
        self.setCursor(Qt.PointingHandCursor if on else Qt.ArrowCursor)
        e.ignore()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self.body_rect().contains(e.position()) or not (
                self.moving() or (motion.enabled() and _graphics_animate())):
            e.ignore()
            return
        if self._toy is not None:
            self._end_game()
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
            toy = self.toy_rect()
            if toy is not None:
                fade = self._toy["fade"]
                pet_art.paint_toy(p, self._kind, toy.center(), toy.width() / 2.0, self._toy["spin"],
                                  1.0 if fade is None else 1.0 - fade / TOY_FADE_S)
            head_x = body.center().x() + self._facing * body.width() * 0.32
            if self._pose == "sleep":
                size = max(5.0, body.height() * 0.28)
                rise = (self._t * 0.5) % 1.0 if not still else 0.4
                at = QtCore.QPointF(head_x + self._facing * 3.0 - size * 0.4, body.top() - size * 0.1 - rise * 3.0)
                pet_art.paint_z(p, at, size, 1.0 - 0.6 * rise, pal.get("muted", "#8a8f98"))
            for age in self._hearts:
                f = age / HEART_S
                centre = QtCore.QPointF(head_x + self._facing * (3.0 + 2.0 * f), body.top() + 3.0 - 7.0 * f)
                pet_art.paint_heart(p, centre, 8.0, 1.0 - f * f)
        finally:
            p.end()
