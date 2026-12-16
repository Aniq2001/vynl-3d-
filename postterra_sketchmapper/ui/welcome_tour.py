"""The welcome tour: Khubaib shows a new user the basics, once, on their first start.

Who is new is decided once, first thing in ``gui.main()`` (:func:`judge`), before the theme or the window can write a
setting, and kept in the setting ``welcome/state``:

* **new**: nothing shows that the app was used here before. The tour pops up when the window is up, and the state
  becomes **shown** at once (closing the app half way does not bring it back), **done** at Finish, **skipped** at
  Skip tour.
* **existing**: the settings hold anything but the key every first call writes, the old "Vynl 3D" settings hold
  anything, or there is app data from before. Existing users never see it pop up, not even after an update.

Help › Welcome tour opens it for anyone at any time.

The tour is a small card in a top corner of the free part of the 3D view (:class:`CoachCard`), with Khubaib's own
drawing on it, and a thin ring round the button it talks about (:class:`Ring`). It never blocks the window: the card
is a child widget (no dialog, no darkened screen, it can be dragged away), its buttons never take the keyboard, and
clicks pass through the ring. While it is up, a "Try it" line ticks itself when the user does the thing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion, store
from . import theme as th

STATE_KEY = "welcome/state"
NEW, EXISTING, SHOWN, DONE, SKIPPED = "new", "existing", "shown", "done", "skipped"
STATES = (NEW, EXISTING, SHOWN, DONE, SKIPPED)
_FIRST_CALL_KEYS = {store._MIGRATED}  # store.settings() writes it on its very first call (the start card makes it)
_DATA_MARKERS = {".migrated"}  # store.app_data_dir() writes it on its very first call
_ASK = object()

MARGIN = 16  # px between the card and the edge of the free view
CARD_W, MIN_W = 440, 300  # the card's width: as wide as this when there is room, never narrower than MIN_W
PICTURE_H = 132  # Khubaib's height on the card (px)
POLL_MS = 400  # how often the "Try it" line and the ring look again


# =========================================================================== who is new
def old_settings():
    """The settings from before the app was renamed (Vynl 3D); None for a test profile (POSTTERRA_HOME)."""
    if store._home() is not None:
        return None
    return QtCore.QSettings(store._OLD_ORG, store._OLD_APP)


def _profile_dirs() -> list:
    """The app data folders to look in (made by nothing here: looking must not make them)."""
    home = store._home()
    if home is not None:
        return [home / "data"]
    return [store._data_dir_for(store.APP), store._data_dir_for(store._OLD_APP)]


data_dirs = _profile_dirs


def _settings_used(s) -> bool:
    return s is not None and any(k not in _FIRST_CALL_KEYS and not k.startswith("welcome/") for k in s.allKeys())


def _folder_used(folder) -> bool:
    try:
        return any(child.name not in _DATA_MARKERS for child in Path(folder).iterdir())
    except OSError:  # not there (or not readable): nothing from before
        return False


def used_before(s, old=None, folders=()) -> bool:
    """Whether anything shows the app was used here before: a setting, an old Vynl 3D setting, or app data."""
    return _settings_used(s) or _settings_used(old) or any(_folder_used(f) for f in folders)


def state(s=None) -> str:
    """The remembered state (one of STATES), or "" before the first judgement."""
    value = str((store.settings() if s is None else s).value(STATE_KEY, "") or "")
    return value if value in STATES else ""


def set_state(value: str, s=None) -> None:
    s = store.settings() if s is None else s
    s.setValue(STATE_KEY, value)
    s.sync()


def judge(s=None, old=_ASK, data_dirs=None) -> str:
    """New or existing user, decided on the first start that has the tour and then remembered: the state."""
    s = store.settings() if s is None else s
    kept = state(s)
    if kept:
        return kept
    old = old_settings() if old is _ASK else old
    folders = _profile_dirs() if data_dirs is None else data_dirs
    value = EXISTING if used_before(s, old, folders) else NEW
    set_state(value, s)
    return value


def should_pop(s=None) -> bool:
    return state(s) == NEW


# =========================================================================== the steps
@dataclass(frozen=True)
class Step:
    key: str
    title: str
    words: str
    try_text: str = ""  # what to try (the line ticks itself when it is done)
    done_text: str = ""
    action: str = ""  # the label of a button that does the step for them
    do: Callable | None = None  # do(win)
    target: Callable | None = None  # target(win) -> the widget the ring goes round, or None
    begin: Callable | None = None  # begin(win) -> what the "Try it" check compares with
    tried: Callable | None = None  # tried(win, begun, tour) -> bool


def _camera(win):
    cam = win.plotter.camera
    return tuple(float(v) for v in tuple(cam.position) + tuple(cam.focal_point))


def _moved(win, begun, _tour) -> bool:
    return bool(np.max(np.abs(np.subtract(_camera(win), begun))) > 1e-6)


def _changes(win):
    """Changes with each change of the design (a new undo step)."""
    prj = win.project
    return getattr(prj, "_rev", None), len(getattr(prj, "_undo", ()) or ())


def _changed_with(*modes):
    def tried(win, _begun, tour) -> bool:
        return tour.changed_since_poll and getattr(win, "click_mode", "") in modes
    return tried


def _tool_button(key):
    """The visible rail button of the tool (or the tray panel) *key*."""
    def find(win):
        action = getattr(win, "tool_actions", {}).get(key) or getattr(win, "tray_actions", {}).get(key)
        if action is None:
            return None
        for b in win.findChildren(QtWidgets.QToolButton):
            if b.defaultAction() is action and b.isVisible():
                return b
        return None
    return find


def _workflow_button(win):
    dock = getattr(win, "dock", None)
    if dock is None:
        return None
    buttons = dock.findChildren(QtWidgets.QPushButton)
    for start in ("Open a scan", "Import 3D model"):
        for b in buttons:
            if b.text().startswith(start) and b.isVisible():
                return b
    return None


def _top_bar(name):
    def find(win):
        bar = getattr(win, "top_bar", None)
        return getattr(bar, name, None) if bar is not None else None
    return find


def _trigger(mode):
    def do(win):
        act = win.tool_actions.get(mode)
        if act is not None:
            act.trigger()
    return do


def steps() -> tuple:
    """The tour, in order. Khubaib speaks; the words stay short enough to read at a glance."""
    return (
        Step("hello", "Hi, I'm Khubaib! 👋",
             "Welcome to PostTerra SketchMapper! I'll show you the basics in a few quick steps: moving around, "
             "drawing, Push/Pull, materials, the map and saving. Skip any time: Help › Welcome tour brings me "
             "back."),
        Step("look", "Move around the 3D view",
             "Scroll the wheel to zoom where the mouse points. Drag with the middle button to orbit (or left-drag "
             "on empty ground). Right-drag slides the view. Shift+Z shows everything again.",
             "Try it: turn the view a little.", "Nice, you moved the view!",
             begin=_camera, tried=_moved),
        Step("draw", "Draw a building",
             "Pick Rectangle (R) on the tool rail, then click two corners on the ground: a building stands up. "
             "Line (L), Polygon (Shift+L) and Circle (C) draw other shapes.",
             "Try it: draw one now.", "Well done, that's your first building!", "Pick Rectangle",
             do=_trigger("rect"), target=_tool_button("rect"),
             begin=lambda win: len(win.project.buildings),
             tried=lambda win, n, _t: len(win.project.buildings) > n),
        Step("open", "Or start from a scan or a 3D model",
             "Already have data? Open a scan (LAS, LAZ, BIN) to find its buildings, or import a 3D model (OBJ, "
             "GLB, SKP and more) or an AutoCAD drawing from the Start a design card. You can also drop a file on "
             "the window.",
             target=_workflow_button),
        Step("push", "Push/Pull and the main tools",
             "Pick Push/Pull (P) and drag a roof up or a wall out; type a number and press Enter for an exact "
             "size. Select (Space), Move (M), Rotate (Q) and Eraser (E) do what they say. Roof (Shift+R) puts a "
             "gable, hip or any roof on a building, or draws one by hand. Ctrl+Z undoes anything.",
             "Try it: push or pull a face.", "Great, you shaped it!", "Pick Push/Pull",
             do=_trigger("pushpull"), target=_tool_button("pushpull"), tried=_changed_with("pushpull")),
        Step("decorate", "Materials, stickers and ready designs",
             "Paint (B) gives a wall or roof a material: brick, tiles, glass, even the map's satellite photo. "
             "Stickers put signs, pictures and text on walls. Designs has ready doors, windows, roofs and whole "
             "buildings, and the 3D Warehouse has free models.",
             "Try it: paint a wall or a roof.", "Lovely!", "Open Materials",
             do=lambda win: win.open_panel("materials"), target=_tool_button("materials"),
             tried=_changed_with("paint", "place", "design", "warehouse", "preset")),
        Step("map", "Put it on the map",
             "Choose where your design stands on Earth: search for a place or click it on the map. The street map "
             "or satellite photo then shows under your design, and the sun follows the place.",
             "Try it: pick a place.", "It's on the map!", "Choose the place…",
             do=lambda win: win.ask_location(), target=_top_bar("menu_btn"),
             tried=lambda win, _b, _t: bool(win.project.location.is_set())),
        Step("save", "Save your work",
             "Press Ctrl+S and pick the type: PTSM keeps everything to open here again, and from then on Ctrl+S "
             "saves straight to it. Save as (Ctrl+Shift+S) also writes GDB and SLPK for ArcGIS, KMZ for Google "
             "Earth, OBJ and DAE for other 3D apps and SKP for SketchUp.",
             action="Save as…", do=lambda win: win.save_project(), target=_top_bar("menu_btn")),
        Step("ready", "You're ready!",
             "That's the basics. Help › Quick guide lists every key, and Help › Welcome tour shows me again. The "
             "palette button at the top changes the theme (I dress up for festivals too). Have fun designing!",
             target=_top_bar("theme_btn")),
    )


# =========================================================================== Khubaib's picture
_PICTURES: dict = {}


def khubaib_pixmap(outfit: str, height: int, dpr: float) -> QtGui.QPixmap:
    """His own drawing (in the theme's *outfit*), cut out, *height* px tall; an empty pixmap if it can't be read."""
    key = (outfit, int(height), round(float(dpr), 2))
    if key not in _PICTURES:
        pm = QtGui.QPixmap()
        try:
            from .. import khubaib as kb

            rgb, him = kb.cutout(outfit)
            h, w = him.shape
            rgba = np.ascontiguousarray(np.dstack([rgb, np.where(him, 255, 0).astype(np.uint8)]))
            img = QtGui.QImage(rgba.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()
            img = img.scaledToHeight(max(1, round(height * dpr)), Qt.SmoothTransformation)
            pm = QtGui.QPixmap.fromImage(img)
            pm.setDevicePixelRatio(dpr)
        except Exception:  # noqa: BLE001 - never let his picture stop the tour
            pm = QtGui.QPixmap()
        _PICTURES[key] = pm
    return _PICTURES[key]


# =========================================================================== the card
def _no_focus(w):
    w.setFocusPolicy(Qt.NoFocus)
    w.setCursor(Qt.PointingHandCursor)
    return w


class CoachCard(QtWidgets.QWidget):
    """Khubaib's card: his picture, the step's title and words, a "Try it" line and the buttons."""

    nextClicked = QtCore.Signal()
    backClicked = QtCore.Signal()
    skipClicked = QtCore.Signal()
    actClicked = QtCore.Signal()
    moved = QtCore.Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("WelcomeCard")
        self.setAttribute(Qt.WA_StyledBackground, False)
        self.setAutoFillBackground(False)
        self._press = None
        self._fill = QtGui.QColor("#fafaf8")
        self._edge = QtGui.QColor("#d3d1c7")
        self._edge_w = 1.2
        self._text = QtGui.QColor("#2c2c2a")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(16, 14, 14, 12)
        lay.setSpacing(12)
        self.picture = QtWidgets.QLabel()
        self.picture.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self.picture.setAttribute(Qt.WA_TransparentForMouseEvents)
        lay.addWidget(self.picture, 0, Qt.AlignTop)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(5)
        lay.addLayout(col, 1)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(4)
        self.counter = QtWidgets.QLabel()
        self.counter.setObjectName("WelcomeCounter")
        head.addWidget(self.counter, 1)
        self.close_btn = _no_focus(QtWidgets.QToolButton())
        self.close_btn.setObjectName("WelcomeClose")
        self.close_btn.setText("✕")
        self.close_btn.setAutoRaise(True)
        self.close_btn.setToolTip("Close the tour (Help › Welcome tour opens it again)")
        self.close_btn.clicked.connect(self.skipClicked)
        head.addWidget(self.close_btn, 0, Qt.AlignTop)
        col.addLayout(head)
        self.title = QtWidgets.QLabel(wordWrap=True)
        self.title.setObjectName("WelcomeTitle")
        col.addWidget(self.title)
        self.words = QtWidgets.QLabel(wordWrap=True)
        self.words.setObjectName("WelcomeWords")
        col.addWidget(self.words)
        self.try_label = QtWidgets.QLabel(wordWrap=True)
        self.try_label.setObjectName("WelcomeTry")
        col.addWidget(self.try_label)
        col.addSpacing(2)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.act_btn = _no_focus(QtWidgets.QPushButton())
        self.act_btn.clicked.connect(self.actClicked)
        row.addWidget(self.act_btn)
        row.addStretch(1)
        self.skip_btn = _no_focus(QtWidgets.QPushButton("Skip tour"))
        self.skip_btn.setObjectName("WelcomeSkip")
        self.skip_btn.setFlat(True)
        self.skip_btn.clicked.connect(self.skipClicked)
        row.addWidget(self.skip_btn)
        self.back_btn = _no_focus(QtWidgets.QPushButton("Back"))
        self.back_btn.clicked.connect(self.backClicked)
        row.addWidget(self.back_btn)
        self.next_btn = _no_focus(QtWidgets.QPushButton("Next"))
        self.next_btn.setProperty("primary", True)
        self.next_btn.clicked.connect(self.nextClicked)
        row.addWidget(self.next_btn)
        col.addLayout(row)
        self.hide()

    # ---- what it says
    def show_step(self, step: Step, index: int, count: int) -> None:
        self.counter.setText("Welcome" if index == 0 else f"Step {index} of {count - 1}")
        self.title.setText(step.title)
        self.words.setText(step.words)
        self.act_btn.setText(step.action)
        self.act_btn.setVisible(bool(step.action and step.do))
        self.back_btn.setVisible(index > 0)
        last = index == count - 1
        self.skip_btn.setVisible(not last)
        self.next_btn.setText("Show me around" if index == 0 else "Finish" if last else "Next")
        self.close_btn.setToolTip("Close" if last else "Close the tour (Help › Welcome tour opens it again)")
        self.set_tried(step, False)
        self.setAccessibleName(f"Welcome tour. {step.title}. {step.words}")

    def set_tried(self, step: Step, tried: bool) -> None:
        self.try_label.setVisible(bool(step.try_text))
        self.try_label.setText(f"✓ {step.done_text}" if tried else step.try_text)
        self.try_label.setProperty("tried", bool(tried))
        self._restyle_try()

    def set_picture(self, pm: QtGui.QPixmap) -> None:
        self.picture.setPixmap(pm)
        self.picture.setVisible(not pm.isNull())

    # ---- colours
    def colours(self) -> tuple:
        """(the card's fill without its see-through, the words' colour)."""
        fill = QtGui.QColor(self._fill)
        fill.setAlpha(255)
        return fill, QtGui.QColor(self._text)

    def retint(self) -> None:
        p = th.palette()
        contrast = th.is_contrast(th.active())
        self._fill = th.qcolor(p["panel"])
        self._fill.setAlphaF(1.0 if contrast or th.glass_style() == "solid" else 0.97)
        self._edge = th.qcolor(p["glass_edge"] if contrast else p["line"])
        self._edge_w = 2.0 if contrast else 1.2
        self._text = th.qcolor(p["text"])
        self._palette = p
        title_c = p["accent_text"]
        if th.qcolor(title_c).isValid():
            from .appearance import contrast as ratio

            if ratio(th.qcolor(title_c).name(), self.colours()[0].name()) < 4.5:
                title_c = p["text"]
        self.setStyleSheet(
            f"#WelcomeCard QLabel {{ color: {p['text']}; background: transparent; }}"
            f"#WelcomeCard #WelcomeCounter {{ color: {p['muted']}; font-size: 8.5pt; }}"
            f"#WelcomeCard #WelcomeTitle {{ color: {title_c}; font-size: 12.5pt; font-weight: 700; }}"
            f"#WelcomeCard #WelcomeWords {{ font-size: 10pt; }}"
            f"#WelcomeCard #WelcomeSkip {{ color: {p['muted']}; background: transparent; border: none;"
            f" padding: 4px 6px; }}"
            f"#WelcomeCard #WelcomeSkip:hover {{ color: {p['text']}; text-decoration: underline; }}"
            f"#WelcomeCard #WelcomeClose {{ color: {p['muted']}; background: transparent; border: none;"
            f" padding: 0px 2px; }}"
            f"#WelcomeCard #WelcomeClose:hover {{ color: {p['text']}; }}")
        self._restyle_try()
        self.update()

    def _restyle_try(self) -> None:
        p = getattr(self, "_palette", None)
        if p is None:
            return
        tried = bool(self.try_label.property("tried"))
        colour = p["ok_text"] if tried else p["accent_text"]
        if th.qcolor(colour).isValid():
            from .appearance import contrast as ratio

            if ratio(th.qcolor(colour).name(), self.colours()[0].name()) < 4.5:
                colour = p["text"]
        self.try_label.setStyleSheet(f"color: {colour}; font-size: 10pt; font-weight: 600;")

    # ---- size
    def height_for(self, width: int) -> int:
        lay = self.layout()
        lay.activate()
        h = lay.totalHeightForWidth(width) if lay.hasHeightForWidth() else lay.totalSizeHint().height()
        return max(h, PICTURE_H + 26, lay.totalMinimumSize().height())

    # ---- drawing
    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(3, 2, -3, -5)
        radius = th.radius(16)
        for i, a in enumerate((26, 16, 8)):  # a soft shadow under it
            shadow = QtGui.QPainterPath()
            shadow.addRoundedRect(r.translated(0, 1.5 + i), radius + i, radius + i)
            p.fillPath(shadow, QtGui.QColor(0, 0, 0, a))
        path = QtGui.QPainterPath()
        path.addRoundedRect(r, radius, radius)
        p.fillPath(path, self._fill)
        p.setPen(QtGui.QPen(self._edge, self._edge_w))
        p.drawPath(path)
        p.end()

    # ---- dragging it out of the way
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = e.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
        e.accept()

    def mouseMoveEvent(self, e):
        if self._press is not None:
            to = self.mapToParent(e.position().toPoint() - self._press)
            self.move(clamped(QtCore.QRect(to, self.size()), self.parentWidget().rect()).topLeft())
            self.moved.emit()
        e.accept()

    def mouseReleaseEvent(self, e):
        self._press = None
        self.unsetCursor()
        e.accept()

    def mouseDoubleClickEvent(self, e):
        e.accept()  # never a double-click into the 3D view below

    def wheelEvent(self, e):
        e.accept()


def clamped(rect: QtCore.QRect, area: QtCore.QRect) -> QtCore.QRect:
    """*rect* moved (not resized) to lie inside *area* as far as it can."""
    x = min(max(rect.left(), area.left()), area.right() + 1 - rect.width())
    y = min(max(rect.top(), area.top()), area.bottom() + 1 - rect.height())
    return QtCore.QRect(max(x, area.left()), max(y, area.top()), rect.width(), rect.height())


# =========================================================================== the ring
class Ring(QtWidgets.QWidget):
    """A thin ring round the button the step talks about. Clicks pass through it; it covers the button only (never
    a full-window overlay over the 3D view), and it pulses a few times when a step starts, then stays still."""

    PAD = 5

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("WelcomeRing")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self._glow = 0.0
        self._anim = QtCore.QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=700)
        self._anim.setLoopCount(3)
        self._anim.setEasingCurve(QtCore.QEasingCurve.InOutSine)
        self._anim.valueChanged.connect(self._pulse)
        self._anim.finished.connect(lambda: self._pulse(0.0))
        self.hide()

    def around(self, rect: QtCore.QRect) -> QtCore.QRect:
        return rect.adjusted(-self.PAD, -self.PAD, self.PAD, self.PAD)

    def pulse(self) -> None:
        self._anim.stop()
        if motion.enabled():
            self._anim.start()

    def _pulse(self, v):
        import math

        self._glow = math.sin(math.pi * float(v))
        self.update()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = th.palette()
        accent = th.qcolor(pal.get("highlight") or pal["accent"]) if th.is_contrast(th.active()) \
            else th.qcolor(pal["accent"])
        r = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        radius = min(th.radius(10), r.height() / 2)
        glow = QtGui.QColor(accent)
        glow.setAlphaF(0.18 + 0.32 * self._glow)
        p.setPen(QtGui.QPen(glow, 4.0))
        p.drawRoundedRect(r, radius, radius)
        p.setPen(QtGui.QPen(accent, 2.2))
        p.drawRoundedRect(r.adjusted(1.5, 1.5, -1.5, -1.5), radius - 1, radius - 1)
        p.end()


# =========================================================================== the tour
class WelcomeTour(QtCore.QObject):
    """One per window: the card, the ring and the steps."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.steps = steps()
        self.index = 0
        self.is_open = False
        self.tried = False
        self.changed_since_poll = False
        self.user_moved = False
        self._begun = None
        self._changes = None
        self._look = None  # the theme and Khubaib's outfit the card was last drawn in
        self.card = CoachCard(win.plotter.interactor.parentWidget())
        self.card.nextClicked.connect(self.next)
        self.card.backClicked.connect(self.back)
        self.card.skipClicked.connect(self._closed_by_user)
        self.card.actClicked.connect(self.act)
        self.card.moved.connect(self._moved_by_user)
        self.ring = Ring(win)
        self._timer = QtCore.QTimer(self, interval=POLL_MS, timeout=self.poll)

    @property
    def step(self) -> Step:
        return self.steps[self.index]

    # ---- opening and closing
    def start(self, index: int = 0) -> None:
        self.is_open = True
        self.user_moved = False
        bubble = getattr(self.win, "_khubaib_bubble", None)
        if bubble is not None:  # the card speaks for him now
            bubble.close_now()
        self.retint()
        self.go(index)
        self._timer.start()
        for ms in (0, 300, 900):  # the window may still be settling (maximizing, the cards being placed)
            QtCore.QTimer.singleShot(ms, self, self.relayout)

    def close(self) -> None:
        self.is_open = False
        self._timer.stop()
        self.card.hide()
        self.ring.hide()

    def _closed_by_user(self) -> None:
        last = self.index == len(self.steps) - 1
        self.close()
        set_state(DONE if last else SKIPPED)
        if not last:
            self._say("Tour skipped. Help › Welcome tour shows it again any time.")

    def finish(self) -> None:
        self.close()
        set_state(DONE)
        self._say("Welcome tour done. Help › Welcome tour shows it again any time.")

    def _say(self, text: str) -> None:
        bar = getattr(self.win, "statusBar", None)
        if callable(bar):
            try:
                bar().showMessage(text, 8000)
            except RuntimeError:
                pass

    # ---- moving through it
    def go(self, index: int) -> None:
        self.index = max(0, min(int(index), len(self.steps) - 1))
        step = self.step
        self.card.show_step(step, self.index, len(self.steps))
        self.tried = False
        self._changes = self._safe(_changes, None)
        self.changed_since_poll = False
        self._begun = self._safe(step.begin, None) if step.begin else None
        self.relayout()
        self.ring.pulse()

    def next(self) -> None:
        if self.index >= len(self.steps) - 1:
            self.finish()
        else:
            self.go(self.index + 1)

    def back(self) -> None:
        self.go(self.index - 1)

    def act(self) -> None:
        step = self.step
        if step.do is not None:
            QtCore.QTimer.singleShot(0, self, lambda: self._safe(step.do, None))

    def _safe(self, fn, default):
        try:
            return fn(self.win)
        except Exception:  # noqa: BLE001 - a missing part of the window never breaks the tour
            return default

    def _outfit(self) -> str:
        outfit = getattr(self.win, "_outfit", None)
        try:
            return outfit() if callable(outfit) else ""
        except Exception:  # noqa: BLE001
            return ""

    # ---- looking again
    def poll(self) -> None:
        if not self.is_open:
            return
        if self._look != self._now_look():  # the theme changed (by hand or by the festival calendar)
            self.retint()
        changes = self._safe(_changes, None)
        self.changed_since_poll = changes != self._changes
        self._changes = changes
        step = self.step
        if not self.tried and step.tried is not None and self._safe_tried(step):
            self.tried = True
            self.card.set_tried(step, True)
            self.relayout()
        else:
            self.relayout()

    def _safe_tried(self, step) -> bool:
        try:
            return bool(step.tried(self.win, self._begun, self))
        except Exception:  # noqa: BLE001
            return False

    def _now_look(self) -> tuple:
        return th.theme_key(), self._outfit(), round(self.card.devicePixelRatioF(), 2)

    def retint(self) -> None:
        """The card in the theme's colours and Khubaib in its outfit."""
        self._look = self._now_look()
        self.card.retint()
        self.card.set_picture(khubaib_pixmap(self._outfit(), PICTURE_H, self.card.devicePixelRatioF()))
        self.ring.update()

    def _moved_by_user(self) -> None:
        self.user_moved = True

    # ---- where things go
    def relayout(self) -> None:
        if not self.is_open:
            return
        if getattr(self.win, "is_presenting", False):  # Present: the customer sees the design only
            self.card.hide()
            self.ring.hide()
            return
        self._place_card()
        self._place_ring()

    def _place_card(self) -> None:
        card = self.card
        parent = card.parentWidget()
        area = parent.rect()
        try:
            free = self.win.free_view_rect()
        except Exception:  # noqa: BLE001
            free = area
        view = self.win.plotter.interactor.geometry()
        width = max(min(CARD_W, free.width() - 2 * MARGIN), min(MIN_W, area.width() - 2 * MARGIN))
        height = min(card.height_for(width), area.height())
        if card.size() != QtCore.QSize(width, height):
            card.resize(width, height)
        if self.user_moved:
            to = clamped(card.geometry(), area)
        else:
            to = clamped(self._spot(QtCore.QSize(width, height), free, view, area), area)
        if card.geometry() != to:
            card.setGeometry(to)
        if not card.isVisible():
            card.show()
            card.raise_()

    @staticmethod
    def _spot(size: QtCore.QSize, free: QtCore.QRect, view: QtCore.QRect, area: QtCore.QRect) -> QtCore.QRect:
        """Where the card goes: a top corner of the free view, else of the whole view (over a side card), else a
        bottom corner of the free view; always clear of the middle of the free view when it can be."""
        w, h, m = size.width(), size.height(), MARGIN

        def at(x, y):
            return QtCore.QRect(int(x), int(y), w, h)

        spots = (at(free.right() + 1 - m - w, free.top() + m), at(free.left() + m, free.top() + m),
                 at(view.right() + 1 - m - w, view.top() + m), at(view.left() + m, view.top() + m),
                 at(free.right() + 1 - m - w, free.bottom() + 1 - m - h), at(free.left() + m, free.bottom() + 1 - m - h))
        middle = free.center()
        for spot in spots:
            if area.contains(spot) and not spot.contains(middle):
                return spot
        return spots[0]

    def _place_ring(self) -> None:
        step = self.step
        target = self._safe(step.target, None) if step.target else None
        if target is None or not target.isVisible() or target.window() is not self.win.window():
            self.ring.hide()
            return
        rect = QtCore.QRect(target.mapTo(self.win, QtCore.QPoint(0, 0)), target.size())
        to = self.ring.around(rect).intersected(self.win.rect())  # a rail button at the window's edge
        if self.ring.geometry() != to:
            self.ring.setGeometry(to)
        if not self.ring.isVisible():
            self.ring.show()
        self.ring.raise_()


# =========================================================================== the window's side
def tour(win) -> WelcomeTour:
    t = getattr(win, "_welcome_tour", None)
    if t is None:
        t = WelcomeTour(win)
        win._welcome_tour = t
    return t


def is_open(win) -> bool:
    t = getattr(win, "_welcome_tour", None)
    return bool(t is not None and t.is_open)


def open_tour(win) -> WelcomeTour:
    """Help › Welcome tour: from the first step, for anyone."""
    t = tour(win)
    t.start(0)
    return t


def welcome_new_user(win, judged: str) -> bool:
    """At the start (gui.main): a new user gets the tour, once. True when it opened."""
    if judged != NEW:
        return False
    set_state(SHOWN)
    open_tour(win)
    return True


def relayout(win) -> None:
    """The window changed size: the card and the ring follow (MainWindow.resizeEvent)."""
    t = getattr(win, "_welcome_tour", None)
    if t is not None and t.is_open:
        t.relayout()


def retint(win) -> None:
    """The theme changed: the card takes its colours (and Khubaib his outfit)."""
    t = getattr(win, "_welcome_tour", None)
    if t is not None and t.is_open:
        t.retint()
