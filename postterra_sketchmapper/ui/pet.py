"""A small pet (Customize theme… › Extras): a cat, a dog, a penguin, a chibi girl (the waifu) or a chibi wolf-girl
(Wolf Chibi). Off unless the person switches it on (store.pet).

By default it lives in the free stretch of the status row between the status message and the right corner (never the
memory reading, the message, the festive props or the size grip): it walks left and right along it, sits and looks
round, plays with its toy (a ball of yarn, a tennis ball, a snowball, an ice ball, a chicken drumstick: a play bow, a
pat, then a chase; the penguin chases on its belly), naps after a while, looks at the pointer when it comes near and
hops with a heart when clicked. While docked there, the status row is a little taller (:data:`ROW_H`) so it can be big
enough to see.

The user can also left-click and drag the pet to any UI chrome area in the main window (top bar, toolbars, left rail,
Scene panel, wall bar, status bar, etc.) EXCEPT the exposed 3D scene canvas. Dropping over the exposed 3D scene is
rejected and returns the pet to its last valid spot; dropping back onto the status bar re-docks it there cleanly.

It moves only while animations are on, graphics are High and the app is in front; otherwise it sits still and no timer
runs (though it can still be dragged to another valid spot). The timer repaints only where the pet and its toy were
and are."""
from __future__ import annotations

import math
import random
import time
from typing import Iterable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion, pet_art, store
from . import theme as th

KINDS = [
    ("cat", "Cat"),
    ("dog", "Dog"),
    ("penguin", "Penguin"),
    ("waifu", "Waifu"),
    ("wolf", "Wolf Chibi"),
    *pet_art.EXTRA_KINDS,
]
SIZES = [("small", "Small (0.8x)", 0.8), ("medium", "Medium (1.0x)", 1.0), ("large", "Large (1.3x)", 1.3)]
SIZE_SCALES = {k: scale for k, _, scale in SIZES}
HATS = [
    ("none", "None"),
    ("hardhat", "Hard hat"),
    ("crown", "Crown"),
    ("bow", "Bow"),
    ("shades", "Sunglasses"),
]
FPS = 15
ART_H = 28  # the pet's drawing height (px)
ROW_H = 34  # the status row is at least this tall while the pet shows in the status bar
ROOM = 16  # room beside the drawing for the heart, emotes, treat and the "z"
GAP = 14  # kept clear of the message text and of what stands on the right
CORNER = 110  # the end of the status row kept for it: messages and the tool's hint line are cut short before it
DRAG_THRESHOLD = 6  # px of movement before a left-press becomes a drag (under this: click hop + heart)
FLOAT_PAD_X = 6  # compact horizontal margin around the pet while floating in MainWindow
FLOAT_PAD_TOP = 10  # compact top margin for hop lift, hats, hearts, emotes and "z" while floating
FLOAT_PAD_BOT = 2  # bottom margin matching status bar resting line
FLOAT_PATROL_MAX_HALF = 180  # max px left/right a floating pet strolls from its drop anchor
FLOAT_PATROL_MIN_SPAN = 48  # minimum horizontal valid width required before a floating pet strolls
FLOAT_PATROL_STEP = 4
FLOAT_PATROL_MARGIN = 2
WALK_SPEED = 22.0  # px a second
FLOAT_WALK_SPEED = 17.0  # gentle floating patrol speed (px a second)
RUN_SPEED = {
    "cat": 50.0,
    "dog": 54.0,
    "penguin": 60.0,
    "waifu": 48.0,
    "wolf": 52.0,
    **pet_art.EXTRA_RUN_SPEED,
}  # chasing the toy (the penguin slides)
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
FLOAT_TOY_PLAY_S = 3.2  # joyful bounce-play duration when floating in a tight spot
HOP_S = 0.7
HAPPY_S = 2.0
HEART_S = 1.3
EMOTE_S = 1.6
EAT_S = 2.2
TRICK_S = 1.4
SURPRISED_S = 1.2
PETTED_S = 2.0
PET_RUB_WINDOW_S = 1.2
PET_RUB_MIN_DX = 4.0
PET_RUB_REVERSALS = 2
PET_RUB_COOLDOWN_S = 1.2
BLINK_S = 0.15
NEAR_X, NEAR_Y = 140, 50  # the pointer this near (px) wakes it and catches its eye

_IGNORED_OCCLUDER_NAMES = frozenset({
    "StatusPet",
    "PresentOverlay",
    "CompareHandle",
    "ViewCorner",
    "ViewChip",
    "frameMeter",
})
_SCENE_VIEWPORT_NAMES = frozenset({"SceneViewport", "PlanViewport", "Viewport3D"})
_SCENE_VIEWPORT_TYPES = frozenset({"QtInteractor", "QVTKRenderWindowInteractor"})


def _graphics_animate() -> bool:
    from . import graphics

    return bool(graphics.current().animations)


# --------------------------------------------------------------------------- pure drop-zone geometry helpers

def exposed_scene_region(
    scene_rects: Iterable[QtCore.QRect],
    occluder_rects: Iterable[QtCore.QRect],
) -> QtGui.QRegion:
    """Pure geometry helper: compute the exposed 3D scene region by unioning *scene_rects* and subtracting
    all overlapping UI panel / chrome *occluder_rects*."""
    region = QtGui.QRegion()
    for r in scene_rects:
        if r is not None and not r.isEmpty():
            region = region.united(QtGui.QRegion(r))
    if region.isEmpty():
        return region
    for r in occluder_rects:
        if r is not None and not r.isEmpty():
            region = region.subtracted(QtGui.QRegion(r))
    return region


def is_valid_pet_rect(
    body_rect: QtCore.QRect,
    window_rect: QtCore.QRect,
    forbidden_region: QtGui.QRegion,
) -> bool:
    """Pure validation helper: True iff *body_rect* fits completely inside *window_rect* and has ZERO overlap
    with *forbidden_region*."""
    if body_rect is None or window_rect is None or body_rect.isEmpty() or window_rect.isEmpty():
        return False
    if not window_rect.contains(body_rect):
        return False
    return not forbidden_region.intersects(body_rect)


def clamp_rect_to_bounds(rect: QtCore.QRect, bounds: QtCore.QRect) -> QtCore.QRect:
    """Shift *rect* minimally so it stays inside *bounds* (when *bounds* is at least as large as *rect*)."""
    if rect.isEmpty() or bounds.isEmpty():
        return QtCore.QRect(rect)
    x, y = rect.left(), rect.top()
    if rect.width() <= bounds.width():
        x = min(max(x, bounds.left()), bounds.right() - rect.width() + 1)
    if rect.height() <= bounds.height():
        y = min(max(y, bounds.top()), bounds.bottom() - rect.height() + 1)
    return QtCore.QRect(x, y, rect.width(), rect.height())


def resolve_valid_pet_rect(
    body_rect: QtCore.QRect,
    window_rect: QtCore.QRect,
    forbidden_region: QtGui.QRegion,
) -> QtCore.QRect | None:
    """Return a valid zero-overlap rect near *body_rect*, or None if invalid.

    If *body_rect* is already valid, returns it unchanged. If its center is over *forbidden_region* (the exposed
    3D scene), returns None immediately. Otherwise (the pointer is on valid UI chrome such as a narrow side rail or
    bar edge, and only a few pixels of the pet body graze the 3D scene border), finds the smallest shift within half
    the pet's size that achieves strict zero overlap inside *window_rect*."""
    if body_rect is None or window_rect is None or body_rect.isEmpty() or window_rect.isEmpty():
        return None
    if is_valid_pet_rect(body_rect, window_rect, forbidden_region):
        return QtCore.QRect(body_rect)
    if forbidden_region.contains(body_rect.center()):
        return None
    max_dx = body_rect.width() // 2 + 1
    max_dy = body_rect.height() // 2 + 1
    max_d = max(max_dx, max_dy)
    for d in range(1, max_d + 1):
        candidates: list[tuple[int, int]] = []
        if d <= max_dx:
            candidates.extend(((-d, 0), (d, 0)))
        if d <= max_dy:
            candidates.extend(((0, -d), (0, d)))
        if d <= max_dx and d <= max_dy:
            candidates.extend(((-d, -d), (d, -d), (-d, d), (d, d)))
        for dx, dy in candidates:
            cand = body_rect.translated(dx, dy)
            if is_valid_pet_rect(cand, window_rect, forbidden_region):
                return cand
    return None


def compute_safe_patrol_band(
    anchor_body_rect: QtCore.QRect,
    window_rect: QtCore.QRect,
    forbidden_region: QtGui.QRegion,
    *,
    max_half: int = FLOAT_PATROL_MAX_HALF,
) -> tuple[int, int]:
    """Pure geometry helper: compute the safe horizontal center-x patrol range ``(lo_dx, hi_dx)`` (offsets from
    *anchor_body_rect*) where every translated body rect stays strictly inside *window_rect* with ZERO overlap
    against *forbidden_region*."""
    if not is_valid_pet_rect(anchor_body_rect, window_rect, forbidden_region):
        return (0, 0)

    def _ok(dx: int) -> bool:
        return is_valid_pet_rect(anchor_body_rect.translated(dx, 0), window_rect, forbidden_region)

    lo = 0
    step = FLOAT_PATROL_STEP
    x = -step
    while x >= -max_half and _ok(x):
        lo = x
        x -= step
    while lo - 1 >= -max_half and _ok(lo - 1):
        lo -= 1

    hi = 0
    x = step
    while x <= max_half and _ok(x):
        hi = x
        x += step
    while hi + 1 <= max_half and _ok(hi + 1):
        hi += 1

    if hi - lo > 2 * FLOAT_PATROL_MARGIN:
        lo = min(0, lo + FLOAT_PATROL_MARGIN)
        hi = max(0, hi - FLOAT_PATROL_MARGIN)
    return (lo, hi)


# --------------------------------------------------------------------------- MainWindow region inspection

def _is_descendant_of_any(widget: QtWidgets.QWidget, ancestor_ids: set[int]) -> bool:
    p = widget.parentWidget()
    while p is not None:
        if id(p) in ancestor_ids:
            return True
        p = p.parentWidget()
    return False


def _scene_viewport_widgets(win: QtWidgets.QWidget) -> list[QtWidgets.QWidget]:
    """Collect all visible 3D / plan viewport widgets inside *win*."""
    candidates: list[QtWidgets.QWidget] = []
    seen: set[int] = set()

    def _add(w) -> None:
        if not isinstance(w, QtWidgets.QWidget):
            return
        wid = id(w)
        if wid in seen:
            return
        if not w.isVisible() or w.width() <= 0 or w.height() <= 0:
            return
        seen.add(wid)
        candidates.append(w)

    for attr in ("plotter", "plan_view", "plan_widget", "secondary_plotter", "split_plotter"):
        obj = getattr(win, attr, None)
        if obj is None:
            continue
        interactor = getattr(obj, "interactor", None)
        if isinstance(interactor, QtWidgets.QWidget):
            _add(interactor)
        elif isinstance(obj, QtWidgets.QWidget):
            _add(obj)

    qgl_type = getattr(QtWidgets, "QOpenGLWidget", None)
    for w in win.findChildren(QtWidgets.QWidget):
        if id(w) in seen or not w.isVisible() or w.width() <= 0 or w.height() <= 0:
            continue
        if w.testAttribute(Qt.WA_TransparentForMouseEvents):
            continue
        if (
            w.property("scene_viewport") is True
            or w.objectName() in _SCENE_VIEWPORT_NAMES
            or type(w).__name__ in _SCENE_VIEWPORT_TYPES
            or (qgl_type is not None and isinstance(w, qgl_type))
        ):
            _add(w)

    # Drop nested viewport children if their parent viewport is already included
    all_ids = {id(w) for w in candidates}
    return [w for w in candidates if not _is_descendant_of_any(w, all_ids)]


def _widget_rect_in_window(w: QtWidgets.QWidget, win: QtWidgets.QWidget) -> QtCore.QRect:
    return QtCore.QRect(w.mapTo(win, QtCore.QPoint(0, 0)), w.size()).intersected(win.rect())


def _ui_occluder_widgets(
    win: QtWidgets.QWidget,
    scene_widgets: list[QtWidgets.QWidget],
    exclude: QtWidgets.QWidget | None = None,
) -> list[QtWidgets.QWidget]:
    """Collect visible non-transparent UI widgets/panels overlapping the 3D scene (such as floating Scene/Stickers
    cards, toolbars, rails, wall bar, status bar), excluding mouse-transparent overlays and the pet itself."""
    scene_ids = {id(w) for w in scene_widgets}
    containers: list[QtWidgets.QWidget] = []
    container_ids: set[int] = set()

    def _add_container(c: QtWidgets.QWidget | None) -> None:
        while c is not None:
            cid = id(c)
            if cid not in container_ids:
                container_ids.add(cid)
                containers.append(c)
            if c is win:
                break
            c = c.parentWidget()

    for sv in scene_widgets:
        _add_container(sv.parentWidget())
    _add_container(win)

    occluders: list[QtWidgets.QWidget] = []
    seen: set[int] = set()
    for container in containers:
        for child in container.findChildren(QtWidgets.QWidget, options=Qt.FindDirectChildrenOnly):
            cid = id(child)
            if cid in seen or child is exclude or cid in scene_ids or cid in container_ids:
                continue
            if not child.isVisible() or child.isWindow() or child.width() <= 0 or child.height() <= 0:
                continue
            if child.testAttribute(Qt.WA_TransparentForMouseEvents):
                continue
            if child.objectName() in _IGNORED_OCCLUDER_NAMES:
                continue
            seen.add(cid)
            occluders.append(child)
    return occluders


def compute_forbidden_scene_region(
    win: QtWidgets.QWidget,
    exclude: QtWidgets.QWidget | None = None,
) -> QtGui.QRegion:
    """Compute the exposed 3D scene QRegion inside *win* coordinates (all visible 3D/plan viewports minus any
    visible overlapping UI panels/bars/chrome)."""
    if win is None or not win.isVisible() or win.rect().isEmpty():
        return QtGui.QRegion()
    scene_widgets = _scene_viewport_widgets(win)
    if not scene_widgets:
        return QtGui.QRegion()
    scene_rects = [_widget_rect_in_window(sv, win) for sv in scene_widgets]
    occluders = _ui_occluder_widgets(win, scene_widgets, exclude=exclude)
    occluder_rects = [_widget_rect_in_window(w, win) for w in occluders]
    return exposed_scene_region(scene_rects, occluder_rects)


def is_valid_pet_position(
    win: QtWidgets.QWidget,
    body_rect: QtCore.QRect,
    exclude: QtWidgets.QWidget | None = None,
) -> bool:
    """Return True iff *body_rect* (in *win* coordinates) stays inside *win* and has zero overlap with the
    exposed 3D scene region."""
    if win is None or win.rect().isEmpty():
        return False
    forbidden = compute_forbidden_scene_region(win, exclude=exclude)
    return is_valid_pet_rect(body_rect, win.rect(), forbidden)


# --------------------------------------------------------------------------- Pet widget

class Pet(QtWidgets.QWidget):
    """The pet: docked in the status bar *bar* by default, or dragged to float on any non-3D-scene UI area of the
    main window. *rng*: its random choices (a seeded one in tests)."""

    def __init__(self, bar: QtWidgets.QStatusBar, kind: str = "cat", rng: random.Random | None = None):
        super().__init__(bar)
        self.setObjectName("StatusPet")
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self._bar = bar
        self._row_min: int | None = None  # the row's own minimum height, put back when the pet goes (no strip)
        self._strut: QtWidgets.QWidget | None = None  # holds the row at ROW_H from inside its strip (see _sync_strut)
        self._rng = rng or random.Random()
        self._kind = kind if kind in dict(KINDS) else "cat"
        saved = store.pet()
        saved_size = saved.get("size", "medium")
        saved_hat = saved.get("hat", "none")
        self._size = saved_size if saved_size in SIZE_SCALES else "medium"
        self._hat = saved_hat if saved_hat in dict(HATS) else "none"
        self._size_explicit = False
        self._hat_explicit = False
        self._on = False
        self._dock = "status"  # "status" (inside QStatusBar) or "window" (floating child of MainWindow)
        self._float_center: QtCore.QPoint | None = None  # body center in MainWindow coords when floating
        self._float_anchor: QtCore.QPoint | None = None  # persisted drop anchor in MainWindow coords
        self._float_x: float = 0.0  # smooth horizontal center while patrolling in MainWindow
        self._float_target_x: float = 0.0
        self._float_patrol: tuple[int, int] | None = None  # safe [lo_x, hi_x] center band in MainWindow
        self._pending_float: QtCore.QPoint | None = None  # saved float pos waiting for MainWindow to show/layout
        self._reparenting = False
        self._press_valid = False
        self._press_global = QtCore.QPoint()
        self._press_body_offset = QtCore.QPointF()
        self._dragging = False
        self._drag_valid = True
        self._drag_origin: dict | None = None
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
        self._hop_scale = 1.0
        self._celebrate_hops = 0  # extra hops queued for double-hop celebrations
        self._petted = 0.0  # time left in happy head-rub reaction
        self._rub_samples: list[tuple[float, float]] = []
        self._rub_cooldown_until = 0.0
        self._trick_t = 0.0
        self._trick_duration = TRICK_S
        self._busy = False
        self._watch_emote_cd = 0.0
        self._hearts: list[float] = []  # each heart's age
        self._emotes: list[dict] = []  # {"kind", "age", "duration", "dx"}
        self._treat: dict | None = None  # {"mode", "x"/"offset_x", "phase", "eat_t", "duration"}
        self._toy: dict | None = None  # {"mode", "x", "vx", "spin", "fade", ...}
        self._game = {"rounds": 0, "bow": 0.0, "batted": False, "time": 0.0}
        self._dirty = QtCore.QRect()
        self._place_queued = False
        self._revalidate_queued = False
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

    # ------------------------------------------------------------------ settings & placement mode
    def _window(self) -> QtWidgets.QWidget | None:
        w = self._bar.window()
        return w if isinstance(w, QtWidgets.QWidget) else None

    def _target_row_h(self) -> int:
        return max(ROW_H, math.ceil(ART_H * self.size_scale()) + 6)

    def _sync_strut(self) -> None:
        strut = self._row_strut()
        row_h = self._target_row_h()
        need_strut = self._on and (self._dock == "status" or (self._dragging and self._drag_origin is not None
                                                              and self._drag_origin["dock"] == "status"))
        if need_strut:
            if strut is not None:  # a spacer in the row's own layout: the row still grows for anything taller (the
                strut.setFixedSize(CORNER, max(ROW_H - 5, row_h - 5))
                strut.show()       # command messages); a minimum height on the bar would pin it at ROW_H
            else:
                if self._row_min is None:
                    self._row_min = self._bar.minimumHeight()
                self._bar.setMinimumHeight(max(self._row_min, row_h))
        else:
            if strut is not None:
                strut.hide()
            if self._row_min is not None:
                self._bar.setMinimumHeight(self._row_min)
                self._row_min = None

    def set_on(self, on: bool) -> None:
        self._on = bool(on)
        if self._on:
            saved = store.pet()
            if not self._size_explicit:
                s = saved.get("size", "medium")
                if s in SIZE_SCALES:
                    self._size = s
            if not self._hat_explicit:
                h = saved.get("hat", "none")
                if h in dict(HATS):
                    self._hat = h
        self._sync_strut()
        if self._on:
            self._watch()
            self._watch_window()
            if self._dock == "status":
                self._place()
            else:
                self._revalidate_floating()
        else:
            if self._dragging:
                self._cancel_drag()
            self.hide()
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

    def size_name(self) -> str:
        """Current pet size preset: "small", "medium" or "large"."""
        return self._size

    def size_scale(self) -> float:
        """Current scale multiplier (0.8, 1.0 or 1.3)."""
        return SIZE_SCALES.get(self._size, 1.0)

    def set_size(self, size: str | None) -> None:
        """Set pet size ("small" | "medium" | "large"), keeping bounds safe and never overlapping the 3D scene."""
        norm = "medium" if size is None else size
        if norm not in SIZE_SCALES:
            return
        self._size_explicit = True
        if norm == self._size:
            return
        self._size = norm
        self._sync_strut()
        if self._on:
            if self._dock == "status":
                self._place()
            elif self._float_center is not None:
                resolved = self._resolve_floating_center(self._float_center, allow_nudge=True)
                if resolved is None:
                    self.dock_to_status_bar(persist=True)
                else:
                    self._float_center = QtCore.QPoint(resolved)
                    self._float_anchor = QtCore.QPoint(resolved)
                    self._float_x = float(resolved.x())
                    self._float_patrol = None
                    top_left = self._float_top_left_for_center(resolved)
                    self.setGeometry(QtCore.QRect(top_left, self._float_size()))
                    self._refresh_float_patrol()
                    self.raise_()
        self.update()

    def hat(self) -> str:
        """Current pet hat/accessory: "none", "hardhat", "crown", "bow" or "shades"."""
        return self._hat

    def set_hat(self, hat: str | None) -> None:
        """Set pet hat/accessory ("none" | "hardhat" | "crown" | "bow" | "shades")."""
        norm = "none" if hat is None else hat
        if norm not in dict(HATS):
            return
        self._hat_explicit = True
        if norm == self._hat:
            return
        self._hat = norm
        self.update()

    def dock_mode(self) -> str:
        """'status' when docked in the status bar, 'window' when floating in MainWindow."""
        return self._dock

    def is_docked(self) -> bool:
        return self._dock == "status"

    def is_dragging(self) -> bool:
        return self._dragging

    def is_drag_valid(self) -> bool:
        return self._drag_valid

    def float_center(self) -> QtCore.QPoint | None:
        return QtCore.QPoint(self._float_center) if self._float_center is not None else None

    def body_rect_in_window(self) -> QtCore.QRect:
        """Current pet body rect mapped into MainWindow coordinates."""
        win = self._window()
        if win is None:
            return self.body_rect().toAlignedRect()
        br = self.body_rect().toAlignedRect()
        return QtCore.QRect(self.mapTo(win, br.topLeft()), br.size())

    # ------------------------------------------------------------------ what it is doing
    def pose(self) -> str:
        """"sit", "walk", "run", "play", "sleep", "hop", "eat", "trick", "watch" or "surprised"."""
        return self._pose

    def facing(self) -> int:
        """1: facing right, -1: facing left."""
        return self._facing

    def look(self) -> float:
        """Where its eyes turn: -1 left .. 1 right (on screen)."""
        return self._look

    def hearts(self) -> list[float]:
        return list(self._hearts)

    def emotes(self) -> list[dict]:
        """Currently visible emote bubbles (each with kind, age, duration, dx)."""
        return [dict(em) for em in self._emotes]

    def is_petted(self) -> bool:
        return self._petted > 0.0

    def moving(self) -> bool:
        return self._timer.isActive()

    # ------------------------------------------------------------------ floating geometry & persistence
    def _float_art(self) -> tuple[float, float]:
        art_h = float(ART_H) * self.size_scale()
        return art_h, art_h * pet_art.UNIT_W / pet_art.UNIT_H

    def _float_size(self) -> QtCore.QSize:
        art_h, art_w = self._float_art()
        pad_x = max(FLOAT_PAD_X, int(round(FLOAT_PAD_X * self.size_scale())))
        pad_top = max(FLOAT_PAD_TOP, int(round(FLOAT_PAD_TOP * self.size_scale())))
        return QtCore.QSize(math.ceil(art_w) + 2 * pad_x, math.ceil(art_h) + pad_top + FLOAT_PAD_BOT)

    def _float_top_left_for_center(self, center: QtCore.QPoint | QtCore.QPointF) -> QtCore.QPoint:
        size = self._float_size()
        art_h, _ = self._float_art()
        local_cx = size.width() / 2.0
        local_cy = size.height() - FLOAT_PAD_BOT - art_h / 2.0
        return QtCore.QPoint(int(round(center.x() - local_cx)), int(round(center.y() - local_cy)))

    def _resting_float_body_in_win(self, top_left: QtCore.QPoint) -> QtCore.QRect:
        size = self._float_size()
        art_h, art_w = self._float_art()
        local_cx = size.width() / 2.0
        local_body = QtCore.QRectF(local_cx - art_w / 2.0, size.height() - FLOAT_PAD_BOT - art_h, art_w, art_h)
        return local_body.translated(float(top_left.x()), float(top_left.y())).toAlignedRect()

    def _clamp_center_to_window(self, center: QtCore.QPointF, win_rect: QtCore.QRect) -> QtCore.QPointF:
        if win_rect.isEmpty():
            return center
        art_h, art_w = self._float_art()
        half_w = math.ceil(art_w) / 2.0
        half_h = math.ceil(art_h) / 2.0
        cx = min(max(center.x(), win_rect.left() + half_w), win_rect.right() - half_w + 1)
        cy = min(max(center.y(), win_rect.top() + half_h), win_rect.bottom() - half_h + 1)
        return QtCore.QPointF(cx, cy)

    def _is_over_status_bar(self, center_in_win: QtCore.QPointF) -> bool:
        win = self._window()
        if win is None or not self._bar.isVisible():
            return False
        bar_rect = _widget_rect_in_window(self._bar, win)
        return bar_rect.contains(center_in_win.toPoint())

    def _resolve_floating_center(
        self,
        center_in_win: QtCore.QPoint | QtCore.QPointF,
        *,
        allow_nudge: bool = True,
    ) -> QtCore.QPoint | None:
        win = self._window()
        if win is None or win.rect().isEmpty():
            return None
        clamped = self._clamp_center_to_window(QtCore.QPointF(center_in_win), win.rect())
        top_left = self._float_top_left_for_center(clamped)
        body_rect = self._resting_float_body_in_win(top_left)
        forbidden = compute_forbidden_scene_region(win, exclude=self)
        if allow_nudge:
            resolved = resolve_valid_pet_rect(body_rect, win.rect(), forbidden)
        else:
            resolved = body_rect if is_valid_pet_rect(body_rect, win.rect(), forbidden) else None
        if resolved is None:
            return None
        delta = resolved.topLeft() - body_rect.topLeft()
        return QtCore.QPoint(int(round(clamped.x())) + delta.x(), int(round(clamped.y())) + delta.y())

    def _is_valid_floating_center(self, center_in_win: QtCore.QPoint | QtCore.QPointF, *, allow_nudge: bool = True) -> bool:
        return self._resolve_floating_center(center_in_win, allow_nudge=allow_nudge) is not None

    def _reparent(self, new_parent: QtWidgets.QWidget) -> None:
        if self.parentWidget() is new_parent:
            return
        self._reparenting = True
        try:
            self.setParent(new_parent)
        finally:
            self._reparenting = False

    def dock_to_status_bar(self, x: float | None = None, *, persist: bool = True) -> None:
        """Dock the pet cleanly back into the status bar (optionally at status-bar *x*)."""
        self._dock = "status"
        self._float_center = None
        self._float_anchor = None
        self._float_patrol = None
        self._pending_float = None
        if self._toy is not None and self._toy.get("mode") == "window":
            self._toy = None
        if self._treat is not None and self._treat.get("mode") == "window":
            self._treat = None
        self._reparent(self._bar)
        if x is not None:
            self._px = float(x)
            self._target = self._px
        self._sync_strut()
        if self._on:
            self._watch()
            self._place()
        else:
            self.hide()
        self.sync()
        if persist:
            store.set_pet(dock="status", pos=None)

    def _refresh_float_patrol(self) -> tuple[int, int]:
        """Compute & cache the safe horizontal center-x patrol range in MainWindow coordinates."""
        win = self._window()
        anchor = self._float_anchor or self._float_center
        if win is None or anchor is None or win.rect().isEmpty():
            self._float_patrol = None
            return (0, 0)
        top_left = self._float_top_left_for_center(anchor)
        body = self._resting_float_body_in_win(top_left)
        forbidden = compute_forbidden_scene_region(win, exclude=self)
        lo_dx, hi_dx = compute_safe_patrol_band(body, win.rect(), forbidden)
        band = (anchor.x() + lo_dx, anchor.x() + hi_dx)
        self._float_patrol = band
        return band

    def float_patrol_band(self) -> tuple[int, int] | None:
        """Safe horizontal center-x patrol band (MainWindow coords) while floating, or None when docked."""
        if self._dock != "window" or self._float_center is None:
            return None
        if self._float_patrol is None:
            self._refresh_float_patrol()
        return self._float_patrol

    def place_floating(self, center: QtCore.QPoint | QtCore.QPointF, *, persist: bool = True) -> bool:
        """Float the pet as a compact child of MainWindow centered at *center* (window coords).
        Returns False without moving if that spot would overlap the exposed 3D scene or lie outside the window."""
        win = self._window()
        if win is None or win.rect().isEmpty():
            return False
        resolved_center = self._resolve_floating_center(center, allow_nudge=True)
        if resolved_center is None:
            return False
        top_left = self._float_top_left_for_center(resolved_center)
        if self._toy is not None:
            self._toy = None
        if self._treat is not None:
            self._treat = None
        if self._pose in ("walk", "run", "play", "eat"):
            self._sit()
        self._dock = "window"
        self._float_center = QtCore.QPoint(resolved_center)
        self._float_anchor = QtCore.QPoint(resolved_center)
        self._float_x = float(resolved_center.x())
        self._float_target_x = self._float_x
        self._float_patrol = None
        self._pending_float = None
        self._reparent(win)
        self.setGeometry(QtCore.QRect(top_left, self._float_size()))
        self._sync_strut()
        self._watch_window()
        self._refresh_float_patrol()
        hidden_for_present = bool(getattr(win, "is_presenting", False) or not self._bar.isVisible())
        if self._on and not hidden_for_present:
            self.show()
            self.raise_()
        else:
            self.hide()
        self.sync()
        self.update()
        if persist:
            store.set_pet(dock="window", pos=(self._float_anchor.x(), self._float_anchor.y()))
        return True

    def apply_saved_placement(self, dock: str | None, pos) -> None:
        """Restore a persisted placement from store.pet(), deferring until MainWindow is visible and laid out,
        and falling back cleanly to the status bar if the saved spot is no longer valid."""
        if dock == "window" and isinstance(pos, (list, tuple)) and len(pos) == 2:
            try:
                pt = QtCore.QPoint(int(round(float(pos[0]))), int(round(float(pos[1]))))
            except (TypeError, ValueError):
                pt = None
            if pt is not None:
                self._watch_window()
                win = self._window()
                if (
                    win is not None
                    and win.isVisible()
                    and win.width() > 0
                    and win.height() > 0
                    and not getattr(win, "_place_queued", False)
                ):
                    if not self.place_floating(pt, persist=False):
                        self.dock_to_status_bar(persist=False)
                else:
                    self._pending_float = pt
                    self._revalidate_soon()
                return
        self._pending_float = None
        if self._dock != "status":
            self.dock_to_status_bar(persist=False)

    def on_window_layout_changed(self) -> None:
        """Called when MainWindow places/moves floating side panels; keeps the floating pet raised and valid."""
        self._watch_window()
        if self._dock == "window" or self._pending_float is not None:
            self._revalidate_soon()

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

    def _watch_window(self) -> None:
        """Watch MainWindow, centralWidget and their direct UI panels/bars so resize or panel hide re-validates
        a floating pet."""
        win = self._window()
        if win is None:
            return
        targets: list[QtWidgets.QWidget] = [win]
        central = win.centralWidget() if isinstance(win, QtWidgets.QMainWindow) else None
        if central is not None:
            targets.append(central)
        for container in list(targets):
            for child in container.findChildren(QtWidgets.QWidget, options=Qt.FindDirectChildrenOnly):
                if child is not self and not child.isWindow():
                    targets.append(child)
        for w in targets:
            if w is not None and w is not self and not w.property("_pet_win_watched"):
                w.setProperty("_pet_win_watched", True)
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
        if self._dock != "status" or self._dragging:
            return self._float_art()
        h = max(12, self.height() if self._on and not self.isHidden() else self._bar.height())
        target_h = float(ART_H) * self.size_scale()
        art_h = float(min(target_h, max(12.0, h - 6.0)))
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

    def _revalidate_soon(self) -> None:
        if not self._revalidate_queued:
            self._revalidate_queued = True
            QtCore.QTimer.singleShot(0, self, self._revalidate_floating)

    def _revalidate_floating(self) -> None:
        self._revalidate_queued = False
        if self._dragging or not self._on:
            return
        win = self._window()
        if win is None:
            return
        if self._pending_float is not None:
            if not win.isVisible() or win.width() <= 0 or win.height() <= 0 or getattr(win, "_place_queued", False):
                return
            pt = self._pending_float
            self._pending_float = None
            if not self.place_floating(pt, persist=False):
                self.dock_to_status_bar(persist=False)
            return
        if self._dock != "window":
            return
        hidden_for_present = bool(getattr(win, "is_presenting", False) or not self._bar.isVisible())
        if hidden_for_present:
            if not self.isHidden():
                self.hide()
            self.sync()
            return
        if not win.isVisible() or win.isMinimized() or win.width() <= 0 or win.height() <= 0:
            return
        if self._float_center is None or not self._is_valid_floating_center(self._float_center, allow_nudge=False):
            if self._float_anchor is not None and self._is_valid_floating_center(self._float_anchor, allow_nudge=False):
                self._float_center = QtCore.QPoint(self._float_anchor)
                self._float_x = float(self._float_center.x())
                if self._pose in ("walk", "run"):
                    self._sit()
            else:
                self.dock_to_status_bar(persist=True)
                return
        top_left = self._float_top_left_for_center(self._float_center)
        self.setGeometry(QtCore.QRect(top_left, self._float_size()))
        self._refresh_float_patrol()
        if self.isHidden():
            self.show()
        self.raise_()
        self.sync()
        self.update()

    def _place(self) -> None:
        self._place_queued = False
        if self._dragging or not self._on:
            return
        if self._dock != "status":
            self._revalidate_floating()
            return
        if not self._bar.isVisible():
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
        if self._dock != "status" or self._px is None:
            return
        lo, hi = self._limits()
        self._px = min(max(self._px, lo), hi)
        self._target = min(max(self._target, lo), hi)
        left, right = self.span()
        if self._toy is not None and self._toy.get("mode", "status") == "status":
            r = self._toy_r()
            self._toy["x"] = min(max(self._toy["x"], left + r), right - r)
        if self._treat is not None and self._treat.get("mode") == "status":
            tr = self._treat_size() * 0.55
            self._treat["x"] = min(max(self._treat["x"], left + tr), right - tr)

    def _treat_size(self) -> float:
        return max(9.0, self._art()[0] * 0.42)

    def _emit_emote(self, kind: str, duration: float = EMOTE_S, dx: float = 0.0) -> None:
        if kind not in pet_art.EMOTES:
            return
        self._emotes.append({"kind": kind, "age": 0.0, "duration": max(0.3, float(duration)), "dx": float(dx)})
        if len(self._emotes) > 6:
            self._emotes = self._emotes[-6:]

    # ------------------------------------------------------------------ public interactions & reactions
    def feed(self) -> bool:
        """Drop a species-matched treat in front of the pet; it walks/turns to it, munches happily, then hops!"""
        if not self._on:
            return False
        if self._dragging:
            self._cancel_drag()
        if self._pose == "sleep":
            self._wake()
        self._busy = False
        self._toy = None
        self._celebrate_hops = 0
        art_w = self._art()[1]
        tsize = self._treat_size()
        if self._dock == "status":
            if self._px is None:
                self._place()
            if self._px is None:
                return False
            lo, hi = self._limits()
            left, right = self.span()
            if (self._facing > 0 and hi - self._px < art_w * 0.4 + tsize) or (
                self._facing < 0 and self._px - lo < art_w * 0.4 + tsize
            ):
                self._facing = -self._facing
            tx = self._px + self._facing * (art_w * 0.78 + tsize * 0.5)
            tx = min(max(tx, left + tsize * 0.6), right - tsize * 0.6)
            mouth_x = self._px + self._facing * (art_w * 0.48)
            phase = "approach" if abs(tx - mouth_x) > 4.0 else "eat"
            self._treat = {"mode": "status", "x": tx, "phase": phase, "eat_t": 0.0, "duration": EAT_S}
            self._pose = "walk" if phase == "approach" else "eat"
            self._target = tx - self._facing * (art_w * 0.48)
        else:
            offset_x = self._facing * (art_w * 0.42)
            self._treat = {"mode": "window", "offset_x": offset_x, "phase": "eat", "eat_t": 0.0, "duration": EAT_S}
            self._pose = "eat"
        self._awake = 0.0
        self._happy = max(self._happy, 1.0)
        self.update()
        return True

    def do_trick(self) -> bool:
        """Trigger the pet's species-specific signature trick animation (~1.4s) with sparkle/star or mini-howl."""
        if not self._on:
            return False
        if self._dragging:
            self._cancel_drag()
        if self._pose == "sleep":
            self._wake()
        self._busy = False
        self._toy = None
        self._treat = None
        self._celebrate_hops = 0
        self._pose = "trick"
        self._trick_t = 0.0
        self._trick_duration = TRICK_S
        self._happy = max(self._happy, HAPPY_S + 0.4)
        self._awake = 0.0
        if self._kind == "wolf":
            self._emit_emote("note", 1.7, dx=0.0)
            self._emit_emote("sparkle", 1.5, dx=8.0)
        else:
            self._emit_emote("star", 1.7, dx=0.0)
            self._emit_emote("sparkle", 1.5, dx=8.0)
        self.update()
        return True

    def toss_toy(self) -> bool:
        """Immediately spawn and bat the pet's toy (docked status bar, floating patrol strip, or tight spot)."""
        if not self._on:
            return False
        if self._dragging:
            self._cancel_drag()
        if self._pose == "sleep":
            self._wake()
        self._busy = False
        self._treat = None
        self._celebrate_hops = 0
        if self._dock == "status":
            ok = self._start_game(force=True)
            self.update()
            return ok
        if self._float_center is None:
            return False
        lo, hi = self._refresh_float_patrol()
        can_patrol = (hi - lo) >= 60
        if can_patrol:
            cx = self._float_center.x()
            if (self._facing > 0 and hi - cx < 28) or (self._facing < 0 and cx - lo < 28):
                self._facing = -self._facing
        self._toy = {
            "mode": "window",
            "x": 0.0,
            "vx": 0.0,
            "spin": 0.0,
            "fade": None,
            "bounce_t": 0.0,
            "patrol": can_patrol,
        }
        self._game = {
            "rounds": 2 if can_patrol else 1,
            "bow": 0.0,
            "batted": False,
            "time": 0.0,
        }
        self._pose = "play"
        self._since_play = 0.0
        self._look = 0.0
        self._awake = 0.0
        self._happy = max(self._happy, HAPPY_S)
        self.update()
        return True

    def toggle_sleep(self) -> bool:
        """Toggle sleep/wake immediately. Returns True if now sleeping, False if awake (or off)."""
        if not self._on:
            return False
        if self._dragging:
            self._cancel_drag()
        if self._pose == "sleep":
            self._wake()
            self._happy = max(self._happy, 1.0)
            self.update()
            return False
        self._toy = None
        self._treat = None
        self._busy = False
        self._petted = 0.0
        self._celebrate_hops = 0
        self._pose = "sleep"
        self._pose_left = self._rng.uniform(*NAP_S)
        self._look = 0.0
        self._glance = 0.0
        self.update()
        return True

    def react(self, event: str) -> None:
        """React to a SketchMapper modeling event ("save", "export", "build", "roof", "undo",
        "busy_start", "busy_done"). Safe no-op when pet is off or event is unknown."""
        if not self._on or not isinstance(event, str):
            return
        ev = event.strip().lower()
        if ev == "save":
            if self._pose == "sleep":
                self._wake()
            self._busy = False
            self._toy = None
            self._treat = None
            self._celebrate_hops = 0
            self._pose = "hop"
            self._hop = 0.0
            self._hop_scale = 1.0
            self._happy = max(self._happy, HAPPY_S)
            self._awake = 0.0
            self._emit_emote("star", 1.7)
            self._emit_emote("sparkle", 1.5, dx=8.0)
            self.update()
        elif ev == "export":
            if self._pose == "sleep":
                self._wake()
            self._busy = False
            self._toy = None
            self._treat = None
            self._pose = "hop"
            self._hop = 0.0
            self._hop_scale = 1.15
            self._celebrate_hops = 1
            self._happy = max(self._happy, HAPPY_S + 0.8)
            self._awake = 0.0
            self._hearts.append(0.0)
            self._emit_emote("star", 1.8, dx=-4.0)
            self._emit_emote("heart", 1.8, dx=6.0)
            self.update()
        elif ev == "build":
            if self._pose == "sleep":
                self._wake()
            if self._pose not in ("trick", "eat", "watch"):
                self._pose = "hop"
                self._hop = 0.0
                self._hop_scale = 0.65
                self._celebrate_hops = 0
            self._happy = max(self._happy, 1.8)
            self._awake = 0.0
            self._emit_emote("note", 1.5)
            self.update()
        elif ev == "roof":
            if self._pose == "sleep":
                self._wake()
            if self._pose not in ("trick", "eat", "watch"):
                self._pose = "hop"
                self._hop = 0.0
                self._hop_scale = 0.85
                self._celebrate_hops = 0
            self._happy = max(self._happy, 2.0)
            self._awake = 0.0
            self._emit_emote("note", 1.6, dx=-4.0)
            self._emit_emote("star", 1.6, dx=6.0)
            self.update()
        elif ev == "undo":
            if self._pose == "sleep":
                self._wake()
            self._busy = False
            self._toy = None
            self._treat = None
            self._celebrate_hops = 0
            self._pose = "surprised"
            self._pose_left = SURPRISED_S
            self._look = -self._facing * 0.85
            self._glance = SURPRISED_S
            self._awake = 0.0
            self._emit_emote("huh", 1.5)
            self.update()
        elif ev == "busy_start":
            if self._pose == "sleep":
                self._wake()
            self._toy = None
            self._treat = None
            self._celebrate_hops = 0
            self._busy = True
            self._pose = "watch"
            self._watch_emote_cd = 1.8
            self._awake = 0.0
            self._emit_emote("focus", 1.9)
            self.update()
        elif ev == "busy_done":
            self._busy = False
            self._emotes = [em for em in self._emotes if em["kind"] != "focus"]
            self._pose = "hop"
            self._hop = 0.0
            self._hop_scale = 1.0
            self._celebrate_hops = 0
            self._happy = max(self._happy, HAPPY_S)
            self._awake = 0.0
            self._emit_emote("star", 1.7)
            self.update()

    # ------------------------------------------------------------------ head-rub petting detection
    def _record_rub(self, local_x: float) -> None:
        now = time.monotonic()
        cutoff = now - PET_RUB_WINDOW_S
        self._rub_samples = [(t, x) for (t, x) in self._rub_samples if t >= cutoff]
        self._rub_samples.append((now, float(local_x)))
        if now < self._rub_cooldown_until or len(self._rub_samples) < 3:
            return
        last_dir = 0
        extreme_x = self._rub_samples[0][1]
        reversals = 0
        for _, sx in self._rub_samples[1:]:
            if last_dir == 0:
                dx = sx - extreme_x
                if abs(dx) >= PET_RUB_MIN_DX:
                    last_dir = 1 if dx > 0 else -1
                    extreme_x = sx
            elif last_dir > 0:
                if sx > extreme_x:
                    extreme_x = sx
                elif sx <= extreme_x - PET_RUB_MIN_DX:
                    last_dir = -1
                    extreme_x = sx
                    reversals += 1
            else:
                if sx < extreme_x:
                    extreme_x = sx
                elif sx >= extreme_x + PET_RUB_MIN_DX:
                    last_dir = 1
                    extreme_x = sx
                    reversals += 1
        if reversals >= PET_RUB_REVERSALS:
            self._rub_samples.clear()
            self._rub_cooldown_until = now + PET_RUB_COOLDOWN_S
            self._trigger_petted()

    def _trigger_petted(self) -> None:
        if self._pose == "sleep":
            self._wake()
        self._petted = PETTED_S
        self._happy = max(self._happy, HAPPY_S + 0.6)
        self._awake = 0.0
        # Shower of extra hearts
        self._hearts.extend([0.0, 0.06, 0.12])
        self._emit_emote("heart", 1.7)
        self.update()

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
            if self._pose in ("hop", "walk", "run", "play", "trick", "eat", "surprised"):
                self._sit()
            self._toy, self._treat, self._hop, self._hearts, self._emotes, self._blink, self._petted = (
                None, None, 0.0, [], [], 0.0, 0.0,
            )
            self._celebrate_hops = 0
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
        """Where the pet, its hearts, emotes, treat, its "z" and its toy are drawn now (widget coordinates)."""
        body = self.body_rect()
        r = QtCore.QRectF(body.left() - ROOM - 6, 0, body.width() + 2 * ROOM + 12, self.height())
        toy = self.toy_rect()
        if toy is not None:
            r = r.united(toy.adjusted(-2.5 * toy.width(), -8, 4, 4))
        treat = self.treat_rect()
        if treat is not None:
            r = r.united(treat.adjusted(-6, -12, 6, 4))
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
        if self._pose not in ("sleep", "watch"):
            self._awake += dt
            self._since_play += dt
            if self._pose != "walk":
                self._since_walk += dt
        self._hearts = [a + dt for a in self._hearts if a + dt < HEART_S]
        self._emotes = [
            {**em, "age": em["age"] + dt}
            for em in self._emotes
            if em["age"] + dt < em["duration"]
        ]
        self._happy = max(0.0, self._happy - dt)
        self._petted = max(0.0, self._petted - dt)
        self._blink = max(0.0, self._blink - dt)
        self._blink_in -= dt
        if self._blink_in <= 0:
            self._blink, self._blink_in = BLINK_S, self._rng.uniform(2.5, 5.0)
        if self._dragging:
            return
        self._roll_toy(dt)
        near = self._near(pointer)
        if self._treat is not None:
            self._step_treat(dt)
        elif self._pose == "trick":
            self._trick_t += dt
            if self._trick_t >= self._trick_duration:
                self._trick_t = 0.0
                self._sit()
        elif self._pose == "surprised":
            self._pose_left -= dt
            self._glance = max(0.0, self._glance - dt)
            if self._pose_left <= 0.0:
                self._sit()
        elif self._pose == "watch":
            self._awake = 0.0
            self._watch_emote_cd -= dt
            if self._watch_emote_cd <= 0.0:
                self._watch_emote_cd = 2.0
                self._emit_emote("focus", 1.8)
            if near is not None:
                self._facing = 1 if near > 0 else -1
                self._look = max(-1.0, min(1.0, near / 40.0))
        elif self._pose == "hop":
            self._hop += dt
            if self._hop >= HOP_S:
                self._hop = 0.0
                if self._celebrate_hops > 0:
                    self._celebrate_hops -= 1
                else:
                    self._hop_scale = 1.0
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

    def _step_treat(self, dt: float) -> None:
        treat = self._treat
        if treat is None:
            return
        if treat["phase"] == "approach":
            if treat["mode"] == "status":
                arrived = self._step_to(self._target, WALK_SPEED * 1.15 * dt)
                self._facing = 1 if treat["x"] >= (self._px or 0.0) else -1
                if arrived:
                    treat["phase"] = "eat"
                    self._pose = "eat"
            else:
                treat["phase"] = "eat"
                self._pose = "eat"
            return
        # Eating phase
        self._pose = "eat"
        self._happy = max(self._happy, 0.5)
        treat["eat_t"] += dt
        if treat["eat_t"] >= treat["duration"]:
            self._treat = None
            self._pose = "hop"
            self._hop = 0.0
            self._hop_scale = 0.85
            self._happy = HAPPY_S
            self._hearts.append(0.0)
            self._emit_emote("star", 1.7)

    def _idle(self, dt: float) -> None:
        if self._glance > 0:
            self._glance -= dt
        elif self._pose != "sleep":
            self._look *= max(0.0, 1.0 - 4.0 * dt)
        if self._pose == "walk":
            if self._dock == "status":
                if self._step_to(self._target, WALK_SPEED * dt):
                    self._since_walk = 0.0
                    self._sit()
                return
            if self._step_floating(self._float_target_x, FLOAT_WALK_SPEED * dt):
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
        if self._dock == "status":
            if self._since_play >= PLAY_EVERY_S and self._start_game():
                return
            if self._since_walk >= WALK_EVERY_S and self._walk():
                return
            roll = self._rng.random()
            if roll < 0.45 and self._walk():
                return
            if roll < 0.7 and self._start_game():
                return
        elif self._dock == "window":
            if self._since_walk >= WALK_EVERY_S and self._float_walk():
                return
            if self._rng.random() < 0.40 and self._float_walk():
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

    def _step_floating(self, target_x: float, step: float) -> bool:
        """Gently step a floating pet horizontally within its safe patrol band; returns True on arrival or boundary."""
        win = self._window()
        if win is None or self._float_center is None:
            return True
        gap = target_x - self._float_x
        if abs(gap) <= step:
            nx = target_x
            arrived = True
        else:
            nx = self._float_x + math.copysign(step, gap)
            self._facing = 1 if gap > 0 else -1
            arrived = False
        cand_center = QtCore.QPoint(int(round(nx)), self._float_center.y())
        top_left = self._float_top_left_for_center(cand_center)
        body = self._resting_float_body_in_win(top_left)
        forbidden = compute_forbidden_scene_region(win, exclude=self)
        if not is_valid_pet_rect(body, win.rect(), forbidden):
            self._refresh_float_patrol()
            return True
        self._float_x = nx
        self._float_center = cand_center
        self.move(top_left)
        return arrived

    def _float_walk(self) -> bool:
        """Start a gentle horizontal patrol stroll within the safe non-3D-scene band; False if spot is narrow."""
        if self._dock != "window" or self._float_center is None:
            return False
        lo, hi = self._refresh_float_patrol()
        if hi - lo < FLOAT_PATROL_MIN_SPAN:
            return False
        cx = self._float_x
        room = {-1: cx - lo, 1: hi - cx}
        min_step = 24.0
        ways = [w for w in (-1, 1) if room[w] >= min_step]
        if not ways:
            return False
        way = -self._last_way if -self._last_way in ways and self._rng.random() < 0.75 else self._rng.choice(ways)
        dist = self._rng.uniform(min_step, min(140.0, room[way]))
        self._float_target_x = min(max(cx + way * dist, float(lo)), float(hi))
        self._pose, self._last_way, self._facing = "walk", way, way
        return True

    def _walk(self) -> bool:
        """Set off along the row, mostly the other way from the last stroll; False when there is no room."""
        if self._dock != "status" or self._px is None:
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
    def _start_game(self, *, force: bool = False) -> bool:
        """Fetch the toy and start a game; False when there is no room for one."""
        if self._dock != "status" or self._px is None:
            return False
        lo, hi = self._limits()
        if not force and hi - lo < 120:
            return False
        if force and hi - lo < 12:
            return False
        edge_need = 60 if not force else 20
        if (self._facing > 0 and hi - self._px < edge_need) or (self._facing < 0 and self._px - lo < edge_need):
            self._facing = -self._facing  # play toward the open side
        art_w, r = self._art()[1], self._toy_r()
        self._toy = {
            "mode": "status",
            "x": self._px + self._facing * (art_w * 0.5 + r),
            "vx": 0.0,
            "spin": 0.0,
            "fade": None,
        }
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
        if self._dock == "window":
            self._play_floating(dt)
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

    def _play_floating(self, dt: float) -> None:
        g, toy = self._game, self._toy
        if toy is None or self._float_center is None:
            self._sit()
            return
        g["time"] += dt
        toy["bounce_t"] = toy.get("bounce_t", 0.0) + dt
        toy["spin"] += self._facing * 6.0 * dt
        if not toy.get("patrol"):
            # Tight floating spot: joyful in-place bounce-play right in front of paws
            self._pose = "play"
            if g["time"] >= FLOAT_TOY_PLAY_S:
                self._hearts.append(0.0)
                self._end_game()
            return
        # Horizontal patrol strip with room: bow, bat & chase within safe patrol band
        if self._pose == "play":
            g["bow"] += dt
            if not g["batted"] and g["bow"] >= BAT_AT_S:
                lo, hi = self._refresh_float_patrol()
                way = self._facing
                room = (hi - self._float_x) if way > 0 else (self._float_x - lo)
                if room < 24.0:
                    way = -way
                    self._facing = way
                    room = (hi - self._float_x) if way > 0 else (self._float_x - lo)
                dist = min(90.0, max(24.0, room * 0.75))
                self._float_target_x = min(max(self._float_x + way * dist, float(lo)), float(hi))
                g["batted"], g["rounds"] = True, g["rounds"] - 1
            if g["bow"] >= BOW_S:
                self._pose = "run"
            return
        arrived = self._step_floating(self._float_target_x, RUN_SPEED.get(self._kind, 50.0) * 0.75 * dt)
        if arrived:
            if g["rounds"] > 0:
                self._facing = -self._facing
                self._pose, g["bow"], g["batted"] = "play", 0.0, False
            else:
                self._hearts.append(0.0)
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
        if toy.get("mode", "status") != "status":
            toy["bounce_t"] = toy.get("bounce_t", 0.0) + dt
            toy["spin"] += self._facing * 3.0 * dt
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

    # ------------------------------------------------------------------ drag & drop helpers
    def _begin_drag(self, global_pos: QtCore.QPoint) -> None:
        win = self._window()
        if win is None:
            return
        self._dragging = True
        self._toy = None
        if self._pose in ("walk", "run", "play", "sleep", "hop"):
            self._wake()
        self._reparent(win)
        self.resize(self._float_size())
        self.show()
        self.raise_()
        self._update_drag(global_pos)
        self.grabMouse()

    def _drag_center_for_global(self, global_pos: QtCore.QPoint) -> QtCore.QPointF:
        win = self._window()
        if win is None:
            return QtCore.QPointF()
        local_in_win = QtCore.QPointF(win.mapFromGlobal(global_pos)) + self._press_body_offset
        return self._clamp_center_to_window(local_in_win, win.rect())

    def _is_drop_valid_at(self, center_in_win: QtCore.QPointF) -> bool:
        if self._is_over_status_bar(center_in_win):
            return True
        return self._is_valid_floating_center(center_in_win)

    def _update_drag(self, global_pos: QtCore.QPoint) -> None:
        win = self._window()
        if win is None:
            return
        center = self._drag_center_for_global(global_pos)
        top_left = self._float_top_left_for_center(center)
        self.move(top_left)
        self.raise_()
        self._drag_valid = self._is_drop_valid_at(center)
        self.setCursor(Qt.ClosedHandCursor if self._drag_valid else Qt.ForbiddenCursor)
        self.update()

    def _restore_origin(self, origin: dict | None) -> None:
        if origin is None or origin.get("dock") == "status":
            px = origin.get("px") if origin is not None else None
            self.dock_to_status_bar(x=px, persist=False)
            return
        center = origin.get("float_center")
        if center is None or not self.place_floating(center, persist=False):
            self.dock_to_status_bar(persist=True)

    def _cancel_drag(self) -> None:
        if not self._dragging:
            self._press_valid = False
            self._drag_origin = None
            return
        self.releaseMouse()
        self._dragging = False
        self._press_valid = False
        origin, self._drag_origin = self._drag_origin, None
        self._drag_valid = True
        self._restore_origin(origin)
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def _finish_drag(self, global_pos: QtCore.QPoint) -> None:
        self.releaseMouse()
        self._dragging = False
        origin, self._drag_origin = self._drag_origin, None
        win = self._window()
        if win is None:
            self._restore_origin(origin)
            return
        center = self._drag_center_for_global(global_pos)
        if self._is_over_status_bar(center):
            bar_x = float(self._bar.mapFrom(win, center.toPoint()).x())
            self.dock_to_status_bar(x=bar_x, persist=True)
        elif self._is_valid_floating_center(center):
            if not self.place_floating(center, persist=True):
                self._restore_origin(origin)
        else:
            self._restore_origin(origin)
        self._drag_valid = True
        self.update()

    # ------------------------------------------------------------------ context menu
    def build_context_menu(self) -> QtWidgets.QMenu | None:
        """Build the compact quick-control context menu for the pet (works whether docked or floating)."""
        if not self._on:
            return None
        menu = QtWidgets.QMenu(self)

        feed_act = menu.addAction("Feed treat")
        feed_act.triggered.connect(self.feed)

        toy_act = menu.addAction("Play / Toss toy")
        toy_act.triggered.connect(self.toss_toy)

        trick_act = menu.addAction("Do a trick")
        trick_act.triggered.connect(self.do_trick)

        sleep_act = menu.addAction("Wake up" if self._pose == "sleep" else "Take a nap")
        sleep_act.triggered.connect(self.toggle_sleep)

        menu.addSeparator()

        pet_menu = menu.addMenu("Pet")
        pet_group = QtGui.QActionGroup(pet_menu)
        pet_group.setExclusive(True)
        for key, label in KINDS:
            act = pet_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(self._kind == key)
            pet_group.addAction(act)
            act.triggered.connect(lambda _checked=False, k=key: self._choose_kind(k))

        size_menu = menu.addMenu("Size")
        size_group = QtGui.QActionGroup(size_menu)
        size_group.setExclusive(True)
        for key, label, _scale in SIZES:
            act = size_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(self._size == key)
            size_group.addAction(act)
            act.triggered.connect(lambda _checked=False, s=key: self._choose_size(s))

        hat_menu = menu.addMenu("Hat")
        hat_group = QtGui.QActionGroup(hat_menu)
        hat_group.setExclusive(True)
        for key, label in HATS:
            act = hat_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(self._hat == key)
            hat_group.addAction(act)
            act.triggered.connect(lambda _checked=False, h=key: self._choose_hat(h))

        if self._dock != "status":
            menu.addSeparator()
            ret_act = menu.addAction("Return pet to status bar")
            ret_act.triggered.connect(lambda: self.dock_to_status_bar(persist=True))
        return menu

    def _choose_kind(self, kind: str) -> None:
        self.set_kind(kind)
        store.set_pet(kind=kind)

    def _choose_size(self, size: str) -> None:
        self.set_size(size)
        store.set_pet(size=size)

    def _choose_hat(self, hat: str) -> None:
        self.set_hat(hat)
        store.set_pet(hat=hat)

    # ------------------------------------------------------------------ events
    def eventFilter(self, obj, e):
        et = e.type()
        if et == QtCore.QEvent.ChildAdded:
            child = e.child()
            if isinstance(child, QtWidgets.QWidget) and child is not self and not child.isWindow():
                if not child.property("_pet_win_watched"):
                    child.setProperty("_pet_win_watched", True)
                    child.installEventFilter(self)
                if self._dock == "window" or self._pending_float is not None:
                    self._revalidate_soon()
            return False
        if et in (QtCore.QEvent.Resize, QtCore.QEvent.Move, QtCore.QEvent.Show,
                  QtCore.QEvent.Hide, QtCore.QEvent.WindowStateChange):
            if obj is self._bar:
                if et == QtCore.QEvent.Show:
                    self._watch()
                if self._dock == "status":
                    self.place_soon()
                elif et in (QtCore.QEvent.Show, QtCore.QEvent.Hide):
                    self._revalidate_soon()
            elif obj.property("_pet_watched"):
                if self._dock == "status":
                    self.place_soon()
            elif self._dock == "window" or self._pending_float is not None:
                self._revalidate_soon()
        return False

    def showEvent(self, e):
        super().showEvent(e)
        if not self._reparenting:
            self.sync()

    def hideEvent(self, e):
        super().hideEvent(e)
        if not self._reparenting:
            if self._dragging:
                self._cancel_drag()
            self.sync()

    def keyPressEvent(self, e):
        if self._dragging and e.key() == Qt.Key_Escape:
            self._cancel_drag()
            e.accept()
            return
        super().keyPressEvent(e)

    def body_rect(self) -> QtCore.QRectF:
        """Where the pet is drawn now (widget coordinates), lifted while it hops."""
        art_h, art_w = self._art()
        if self._dock != "status" or self._dragging:
            cx = self.width() / 2.0
            drag_lift = 1.5 if (self._dragging and self._drag_valid) else 0.0
            pad_bot = FLOAT_PAD_BOT
        else:
            cx = (self._px if self._px is not None else self.x() + self.width() / 2.0) - self.x()
            drag_lift = 0.0
            pad_bot = 2
        lift = math.sin(math.pi * min(1.0, self._hop / HOP_S)) * 4.0 * self._hop_scale if self._pose == "hop" else 0.0
        return QtCore.QRectF(cx - art_w / 2.0, self.height() - pad_bot - art_h - lift - drag_lift, art_w, art_h)

    def toy_rect(self) -> QtCore.QRectF | None:
        """Where the toy is (widget coordinates); None without one."""
        if self._toy is None:
            return None
        r = self._toy_r()
        if self._toy.get("mode", "status") == "status":
            if self._dock != "status":
                return None
            return QtCore.QRectF(self._toy["x"] - self.x() - r, self.height() - 2 - 2 * r, 2 * r, 2 * r)
        # Floating toy right in front of the pet's paws (bouncing joyfully!)
        body = self.body_rect()
        bounce = abs(math.sin(self._toy.get("bounce_t", 0.0) * 6.5)) * (r * 1.4)
        cx = body.center().x() + self._facing * (body.width() * 0.36)
        cx = min(max(cx, r + 1.0), self.width() - r - 1.0)
        cy = self.height() - FLOAT_PAD_BOT - r - bounce
        return QtCore.QRectF(cx - r, cy - r, 2 * r, 2 * r)

    def treat_rect(self) -> QtCore.QRectF | None:
        """Where the dropped treat is (widget coordinates); None without one."""
        if self._treat is None:
            return None
        s = self._treat_size()
        if self._treat.get("mode") == "status":
            if self._dock != "status":
                return None
            cx = self._treat["x"] - self.x()
            cy = self.height() - 2.0 - s * 0.45
            return QtCore.QRectF(cx - s * 0.5, cy - s * 0.45, s, s * 0.9)
        body = self.body_rect()
        cx = body.center().x() + self._treat.get("offset_x", self._facing * body.width() * 0.42)
        cx = min(max(cx, s * 0.5 + 1.0), self.width() - s * 0.5 - 1.0)
        cy = self.height() - FLOAT_PAD_BOT - s * 0.45
        return QtCore.QRectF(cx - s * 0.5, cy - s * 0.45, s, s * 0.9)

    def contextMenuEvent(self, e):
        if self._on and self.body_rect().contains(QtCore.QPointF(e.pos())):
            menu = self.build_context_menu()
            if menu is not None:
                menu.exec(e.globalPos())
                e.accept()
                return
        e.ignore()

    def mouseMoveEvent(self, e):
        if self._press_valid:
            gpos = e.globalPosition().toPoint()
            if not self._dragging:
                delta = gpos - self._press_global
                if math.hypot(delta.x(), delta.y()) >= DRAG_THRESHOLD:
                    self._begin_drag(gpos)
            else:
                self._update_drag(gpos)
            e.accept()
            return
        pos = e.position()
        on = self.body_rect().contains(pos)
        self.setCursor(Qt.OpenHandCursor if on else Qt.ArrowCursor)
        if on and self._on:
            self._record_rub(pos.x())
        elif not self.body_rect().adjusted(-12.0, -12.0, 12.0, 12.0).contains(pos):
            self._rub_samples.clear()
        e.ignore()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton and self._on and self.body_rect().contains(e.position()):
            self._press_valid = False
            self._drag_origin = None
            self.do_trick()
            e.accept()
            return
        e.ignore()

    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton:
            if self._on and self.body_rect().contains(e.position()):
                e.accept()
            else:
                e.ignore()
            return
        if e.button() != Qt.LeftButton or not self.body_rect().contains(e.position()):
            e.ignore()
            return
        self._press_valid = True
        self._press_global = e.globalPosition().toPoint()
        self._press_body_offset = self.body_rect().center() - e.position()
        self._dragging = False
        self._drag_valid = True
        self._drag_origin = {
            "dock": self._dock,
            "px": self._px,
            "float_center": QtCore.QPoint(self._float_center) if self._float_center is not None else None,
        }
        e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or not self._press_valid:
            e.ignore()
            return
        self._press_valid = False
        if self._dragging:
            gpos = e.globalPosition().toPoint()
            self._finish_drag(gpos)
            local_pos = QtCore.QPointF(self.mapFromGlobal(gpos))
            on = self.body_rect().contains(local_pos)
            self.setCursor(Qt.OpenHandCursor if on else Qt.ArrowCursor)
            e.accept()
            return
        self._drag_origin = None
        # Quick click (< DRAG_THRESHOLD): keep existing hop + heart + wake behavior
        if self.moving() or (motion.enabled() and _graphics_animate()):
            if self._toy is not None:
                self._end_game()
            self._treat = None
            self._busy = False
            self._pose, self._hop, self._hop_scale, self._happy = "hop", 0.0, 1.0, HAPPY_S
            self._celebrate_hops = 0
            self._awake = 0.0
            self._hearts.append(0.0)
            self.update()
        e.accept()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            still = not self.moving()
            pal = th.palette()
            dark = th.qcolor(pal["backdrop"]).lightness() <= 128
            body = self.body_rect()
            forbidden_drag = self._dragging and not self._drag_valid
            if forbidden_drag:
                p.save()
                p.setRenderHint(QtGui.QPainter.Antialiasing)
                pill = body.adjusted(-3.0, -3.0, 3.0, 2.0)
                p.setBrush(QtGui.QColor(220, 50, 50, 55))
                p.setPen(QtGui.QPen(QtGui.QColor(220, 60, 60, 165), 1.5))
                p.drawRoundedRect(pill, 8.0, 8.0)
                p.restore()
                p.setOpacity(0.55)
            look = self._look * self._facing  # the drawing's look is back .. forward
            trick_p = (self._trick_t / self._trick_duration) if self._pose == "trick" and self._trick_duration > 0 else 0.0
            pet_art.paint(
                p,
                self._kind,
                body,
                self._pose,
                t=0.0 if still else self._t,
                facing=self._facing,
                blink=self._blink > 0 and self._pose != "sleep",
                look=look,
                dark=dark,
                happy=self._happy > 0 or self._petted > 0,
                hat=self._hat,
                trick_p=trick_p,
                petted=self._petted > 0,
            )
            treat = self.treat_rect()
            if treat is not None and self._treat is not None:
                bite = self._treat["eat_t"] / max(0.1, self._treat["duration"]) if self._treat["phase"] == "eat" else 0.0
                pet_art.paint_treat(p, self._kind, treat.center(), treat.width(), bite=bite, alpha=1.0)
            toy = self.toy_rect()
            if toy is not None and self._toy is not None:
                fade = self._toy["fade"]
                pet_art.paint_toy(p, self._kind, toy.center(), toy.width() / 2.0, self._toy["spin"],
                                  1.0 if fade is None else 1.0 - fade / TOY_FADE_S)
            head_x = body.center().x() + self._facing * body.width() * 0.28
            if self._pose == "sleep":
                base_size = max(4.5, body.height() * 0.24)
                z_col = pal.get("muted", "#8a8f98")
                for k in range(2):
                    rise = ((self._t * 0.45 + k * 0.5) % 1.0) if not still else (0.25 + k * 0.45)
                    sz = base_size * (0.72 + 0.35 * rise)
                    at = QtCore.QPointF(
                        head_x + self._facing * (2.5 + rise * 4.0) - sz * 0.4,
                        max(1.0, body.top() + 1.0 - rise * 6.5),
                    )
                    pet_art.paint_z(p, at, sz, max(0.15, 1.0 - 0.75 * rise), z_col)
            for idx, age in enumerate(self._hearts):
                f = age / HEART_S
                spread = ((idx % 3) - 1) * 3.5
                centre = QtCore.QPointF(
                    head_x + self._facing * (3.0 + 2.0 * f) + spread,
                    max(4.0, body.top() + 3.0 - 7.5 * f),
                )
                pet_art.paint_heart(p, centre, 8.0, 1.0 - f * f)
            for em in self._emotes:
                f = em["age"] / em["duration"]
                alpha = min(1.0, f * 5.0) * (1.0 - f * f)
                eb_size = max(7.0, min(11.0, body.height() * 0.34))
                cx_e = min(max(head_x + em["dx"], eb_size * 0.8), self.width() - eb_size * 0.8)
                cy_e = max(eb_size * 0.7, body.top() + 1.0 - 6.0 * f)
                pet_art.paint_emote(p, em["kind"], QtCore.QPointF(cx_e, cy_e), eb_size, alpha=alpha, dark=dark)
        finally:
            p.end()
