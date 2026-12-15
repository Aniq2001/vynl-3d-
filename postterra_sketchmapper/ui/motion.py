"""Animations in the liquid glass look: things glide with a gentle spring, pages fade in, and a pill of glass slides
under the chosen button of a switch or the tool rail.

Motion can be switched off (☰ › View › Animations); everything then jumps straight to where it ends. The first
start follows Windows' own "Animation effects" setting.
"""
from __future__ import annotations

import sys
import weakref

import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import store

def _spring_curve() -> QtCore.QEasingCurve:
    """A gentle spring: quick at first, a small overshoot (about 6 %), then settles. (Qt's built-in OutBack curve:
    a Python easing function given to Qt crashes when Qt calls it back.)"""
    curve = QtCore.QEasingCurve(QtCore.QEasingCurve.OutBack)
    curve.setOvershoot(1.25)
    return curve


SPRING = _spring_curve()


def _bouncy_curve() -> QtCore.QEasingCurve:
    """Bounce: overshoots about 18 %, swings back a little and settles (Qt's OutElastic, as for SPRING)."""
    curve = QtCore.QEasingCurve(QtCore.QEasingCurve.OutElastic)
    curve.setAmplitude(1.0)
    curve.setPeriod(0.5)
    return curve


BOUNCY = _bouncy_curve()
SMOOTH = QtCore.QEasingCurve(QtCore.QEasingCurve.OutCubic)
DECEL = QtCore.QEasingCurve(QtCore.QEasingCurve.OutQuart)
SNAPPY = QtCore.QEasingCurve(QtCore.QEasingCurve.OutExpo)
GENTLE = QtCore.QEasingCurve(QtCore.QEasingCurve.InOutCubic)

QWIDGETSIZE_MAX = 16777215

_enabled: bool | None = None


def system_default() -> bool:
    """Windows' "Animation effects" setting (on elsewhere)."""
    if sys.platform != "win32":
        return True
    try:
        import ctypes

        on = ctypes.c_int(1)
        if ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0):  # SPI_GETCLIENTAREAANIMATION
            return bool(on.value)
    except Exception:
        pass
    return True


def enabled() -> bool:
    global _enabled
    if _enabled is None:
        _enabled = store.motion()
    return _enabled


def set_enabled(on: bool, remember: bool = True) -> None:
    """Switch animations on or off; *remember* keeps the choice for the next start."""
    global _enabled
    _enabled = bool(on)
    if remember:
        store.set_motion(_enabled)


def _cancel_anim(anim: QtCore.QPropertyAnimation | None) -> None:
    """Stop *anim* and drop its callback references so stopping never creates parent/child destructor cycles."""
    if anim is None or not shiboken6.isValid(anim):
        return
    slot = getattr(anim, "_motion_slot", None)
    if slot is not None:
        slot[0] = None
        try:
            anim.finished.disconnect()
        except (RuntimeError, TypeError):
            pass
    try:
        anim.stop()
    except RuntimeError:  # already deleted by Qt
        pass


def animate(target: QtCore.QObject, prop: bytes, end, ms: int = 380, curve: QtCore.QEasingCurve | None = None,
            start=None, done=None) -> QtCore.QPropertyAnimation | None:
    """Glide *target*'s property *prop* to *end*. A newer glide of the same property takes over from an older one.
    With motion off the property is set at once and None is returned. *done* runs when it has arrived."""
    if not shiboken6.isValid(target):
        return None
    running = getattr(target, "_motion_anims", None)
    if running is None:
        running = {}
        try:
            target._motion_anims = running
        except AttributeError:
            pass
    old = running.pop(prop, None)
    _cancel_anim(old)
    if not enabled() or ms <= 0:
        target.setProperty(prop.decode(), end)
        if done is not None:
            done()
        return None
    anim = QtCore.QPropertyAnimation(target, prop, target)
    anim.setDuration(ms)
    anim.setEasingCurve(curve if curve is not None else SPRING)
    if start is not None:
        anim.setStartValue(start)
    anim.setEndValue(end)

    target_ref = weakref.ref(target)
    anim_ref = weakref.ref(anim)
    slot = [done]
    anim._motion_slot = slot

    def finished():
        t = target_ref()
        a = anim_ref()
        anims = getattr(t, "_motion_anims", None) if t is not None else None
        if anims is not None and anims.get(prop) is a:
            anims.pop(prop, None)
        cb = slot[0]
        slot[0] = None
        if cb is not None and t is not None and shiboken6.isValid(t):
            cb()

    anim.finished.connect(finished)
    running[prop] = anim
    anim.start(QtCore.QAbstractAnimation.DeleteWhenStopped)
    return anim


def running(target: QtCore.QObject, prop: bytes) -> QtCore.QPropertyAnimation | None:
    """The glide of *target*'s *prop* still under way, or None. Forgets one Qt has already deleted."""
    anims = getattr(target, "_motion_anims", None)
    anim = anims.get(prop) if anims else None
    if anim is not None and not shiboken6.isValid(anim):
        anims.pop(prop, None)
        return None
    return anim


# how the tool bars (the tool rail and the panel tray) move: right-click a bar › Animation
RAIL_EFFECTS = (("glide", "Glide", "The glass pill glides to the tool you pick"),
                ("bounce", "Bounce", "The tool you pick hops like an app in a dock, and the pill lands with a bounce"),
                ("spotlight", "Spotlight", "A soft light follows the mouse along the bar"),
                ("both", "Bounce + spotlight", "The hop and the light together"))


def rail_effect() -> str:
    return store.rail_effect()


def set_rail_effect(name: str) -> None:
    store.set_rail_effect(name)


def bounces() -> bool:
    """Whether the tool bars bounce now (Bounce or both picked, and animations on)."""
    return enabled() and rail_effect() in ("bounce", "both")


def spotlights() -> bool:
    """Whether a light follows the mouse along the tool bars now (Spotlight or both picked, and animations on)."""
    return enabled() and rail_effect() in ("spotlight", "both")


def effect_menu(parent: QtWidgets.QWidget | None = None) -> QtWidgets.QMenu:
    """The "Animation" menu of a tool bar's right-click menu: the four choices, the current one ticked."""
    menu = QtWidgets.QMenu("Animation", parent)
    menu.setToolTipsVisible(True)
    group = QtGui.QActionGroup(menu)
    now = rail_effect()
    for key, text, tip in RAIL_EFFECTS:
        act = menu.addAction(text)
        act.setCheckable(True)
        act.setChecked(key == now)
        act.setToolTip(tip)
        group.addAction(act)
        act.triggered.connect(lambda _=False, k=key: set_rail_effect(k))
    if not enabled():
        menu.addSeparator()
        menu.addAction("Animations are off (View › Animations)").setEnabled(False)
    return menu


def stop(target: QtCore.QObject, prop: bytes) -> None:
    """Stop the glide of *target*'s *prop*, if any (Qt then deletes it, so it is forgotten first)."""
    anims = getattr(target, "_motion_anims", None)
    anim = anims.pop(prop, None) if anims else None
    _cancel_anim(anim)


def stop_all(target: QtCore.QObject) -> None:
    """Stop and forget every running animation on *target* safely."""
    anims = getattr(target, "_motion_anims", None)
    if not anims:
        return
    for prop in list(anims):
        _cancel_anim(anims.pop(prop, None))


def is_running(target: QtCore.QObject, prop: bytes) -> bool:
    """Whether *target*'s property *prop* is gliding right now."""
    anim = running(target, prop)
    return anim is not None and anim.state() == QtCore.QAbstractAnimation.Running


def fade_in(widget: QtWidgets.QWidget, ms: int = 260, rise: int = 0, slide_x: int = 0,
            curve: QtCore.QEasingCurve | None = None) -> None:
    """Fade *widget* in (and optionally lift by *rise* px / shift by *slide_x* px); the fade effect is removed
    when done. Safe to call rapidly: reuses an active fade effect and preserves the true resting position."""
    if not shiboken6.isValid(widget):
        return
    if not enabled() or ms <= 0 or not widget.isVisible():
        rest = getattr(widget, "_motion_rest_pos", None)
        if rest is not None:
            stop(widget, b"pos")
            widget.move(rest)
            delattr(widget, "_motion_rest_pos")
        eff = widget.graphicsEffect()
        if eff is not None and getattr(eff, "_motion_fade", False):
            stop(eff, b"opacity")
            widget.setGraphicsEffect(None)
        return

    existing = widget.graphicsEffect()
    if isinstance(existing, QtWidgets.QGraphicsOpacityEffect) and getattr(existing, "_motion_fade", False):
        effect = existing
        start_opacity = float(effect.opacity())
    else:
        effect = QtWidgets.QGraphicsOpacityEffect(widget)
        effect._motion_fade = True
        effect.setOpacity(0.0)
        widget.setGraphicsEffect(effect)
        start_opacity = 0.0

    def _drop_effect():
        if (shiboken6.isValid(widget) and shiboken6.isValid(effect)
                and widget.graphicsEffect() is effect and not is_running(effect, b"opacity")):
            widget.setGraphicsEffect(None)

    def clean():
        # Defer clearing the graphics effect until after QPropertyAnimation::finished returns,
        # because setGraphicsEffect(None) deletes *effect* synchronously (which owns the animation).
        if shiboken6.isValid(widget):
            QtCore.QTimer.singleShot(0, widget, _drop_effect)

    animate(effect, b"opacity", 1.0, ms=ms, curve=curve or SMOOTH, start=start_opacity, done=clean)
    if rise or slide_x:
        rest = getattr(widget, "_motion_rest_pos", None)
        if rest is None:
            rest = QtCore.QPoint(widget.pos())
            widget._motion_rest_pos = rest

        def clear_rest():
            if shiboken6.isValid(widget) and getattr(widget, "_motion_rest_pos", None) == rest:
                delattr(widget, "_motion_rest_pos")

        animate(widget, b"pos", rest, ms=ms + 80, curve=curve or DECEL,
                start=rest + QtCore.QPoint(int(slide_x), int(rise)), done=clear_rest)


def reveal_panel(widget: QtWidgets.QWidget, ms: int = 200, rise: int = 6, slide_x: int = 0) -> None:
    """Gentle slide + fade reveal for panel pages and cards using a silky OutQuart deceleration curve."""
    fade_in(widget, ms=ms, rise=rise, slide_x=slide_x, curve=DECEL)


def animate_height(widget: QtWidgets.QWidget, target_height: int, ms: int = 200,
                   curve: QtCore.QEasingCurve | None = None, done=None,
                   hide_on_zero: bool = False, restore_max: bool = False) -> QtCore.QPropertyAnimation | None:
    """Smoothly glide *widget*'s ``maximumHeight`` to *target_height* (interruptible).

    When *hide_on_zero* is True and *target_height* is 0, the widget hides once collapsed and restores its maximum
    height so a later plain ``show()`` works. When *restore_max* is True and *target_height* > 0, the cap is lifted
    to ``QWIDGETSIZE_MAX`` on arrival so layouts remain flexible."""
    if not shiboken6.isValid(widget):
        return None
    target_h = max(0, int(target_height))
    if not enabled() or ms <= 0:
        stop(widget, b"maximumHeight")
        if target_h == 0 and hide_on_zero:
            widget.hide()
            widget.setMaximumHeight(QWIDGETSIZE_MAX)
        else:
            if target_h > 0 and not widget.isVisible():
                widget.show()
            widget.setMaximumHeight(QWIDGETSIZE_MAX if restore_max and target_h > 0 else target_h)
        if done is not None:
            done()
        return None

    if target_h > 0 and not widget.isVisible():
        widget.setMaximumHeight(0)
        widget.show()
        start_h = 0
    else:
        cur_max = widget.maximumHeight()
        start_h = widget.height() if cur_max >= QWIDGETSIZE_MAX // 2 else cur_max

    def finished():
        if not shiboken6.isValid(widget):
            return
        if target_h == 0 and hide_on_zero:
            widget.hide()
            widget.setMaximumHeight(QWIDGETSIZE_MAX)
        elif restore_max and target_h > 0:
            widget.setMaximumHeight(QWIDGETSIZE_MAX)
        if done is not None:
            done()

    return animate(widget, b"maximumHeight", target_h, ms=ms, curve=curve or DECEL, start=start_h, done=finished)


def animate_width(widget: QtWidgets.QWidget, target_width: int, ms: int = 200,
                  curve: QtCore.QEasingCurve | None = None, done=None,
                  restore_max: bool = False) -> QtCore.QPropertyAnimation | None:
    """Smoothly glide *widget*'s ``maximumWidth`` to *target_width* (interruptible)."""
    if not shiboken6.isValid(widget):
        return None
    target_w = max(0, int(target_width))
    if not enabled() or ms <= 0:
        stop(widget, b"maximumWidth")
        widget.setMaximumWidth(QWIDGETSIZE_MAX if restore_max and target_w > 0 else target_w)
        if done is not None:
            done()
        return None
    cur_max = widget.maximumWidth()
    start_w = widget.width() if cur_max >= QWIDGETSIZE_MAX // 2 else cur_max

    def finished():
        if not shiboken6.isValid(widget):
            return
        if restore_max and target_w > 0:
            widget.setMaximumWidth(QWIDGETSIZE_MAX)
        if done is not None:
            done()

    return animate(widget, b"maximumWidth", target_w, ms=ms, curve=curve or DECEL, start=start_w, done=finished)


class CollapsibleSection(QtWidgets.QWidget):
    """A clean collapsible card section with a clickable header and smooth interruptible expand/collapse."""

    toggled = QtCore.Signal(bool)

    def __init__(self, title: str, content: QtWidgets.QWidget | None = None, open_: bool = True,
                 ms: int = 190, parent=None):
        super().__init__(parent)
        self.setObjectName("TrayFold")
        self._ms = int(ms)
        self._open = bool(open_)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.header = QtWidgets.QToolButton(self)
        self.header.setObjectName("TrayFoldHeader")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(self._open)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setArrowType(Qt.DownArrow if self._open else Qt.RightArrow)
        self.header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.header.setCursor(Qt.PointingHandCursor)
        self.header.toggled.connect(self._on_toggled)
        root.addWidget(self.header)

        self.body = QtWidgets.QWidget(self)
        self.body.setObjectName("TrayFoldBody")
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(2, 2, 2, 4)
        self.body_layout.setSpacing(6)
        if content is not None:
            self.body_layout.addWidget(content)
        root.addWidget(self.body)

        if not self._open:
            self.body.hide()

    def is_open(self) -> bool:
        return self._open

    def set_open(self, on: bool, animate_change: bool = True) -> None:
        want = bool(on)
        if want == self._open and self.header.isChecked() == want:
            return
        self._animate_next = animate_change
        try:
            self.header.setChecked(want)
        finally:
            self._animate_next = True

    def _on_toggled(self, on: bool) -> None:
        self._open = bool(on)
        self.header.setArrowType(Qt.DownArrow if self._open else Qt.RightArrow)
        ms = self._ms if getattr(self, "_animate_next", True) else 0
        if self._open:
            self.body_layout.activate()
            hint_h = max(1, self.body.sizeHint().height())
            animate_height(self.body, hint_h, ms=ms, curve=DECEL, restore_max=True)
        else:
            animate_height(self.body, 0, ms=ms, curve=DECEL, hide_on_zero=True)
        self.toggled.emit(self._open)


class HoverElevation(QtCore.QObject):
    """Tracks smooth hover (0..1) and press (0..1) progress for a widget, repaints on change without altering layout."""

    def __init__(self, widget: QtWidgets.QWidget, hover_ms: int = 140, press_ms: int = 90):
        super().__init__(widget)
        self._widget = widget
        self._hover = 0.0
        self._press = 0.0
        self._hover_ms = hover_ms
        self._press_ms = press_ms
        widget.setAttribute(Qt.WA_Hover, True)
        widget.installEventFilter(self)

    def _get_hover(self) -> float:
        return self._hover

    def _set_hover(self, v: float) -> None:
        self._hover = float(v)
        if shiboken6.isValid(self._widget):
            self._widget.update()

    hover = QtCore.Property(float, _get_hover, _set_hover)

    def _get_press(self) -> float:
        return self._press

    def _set_press(self, v: float) -> None:
        self._press = float(v)
        if shiboken6.isValid(self._widget):
            self._widget.update()

    press = QtCore.Property(float, _get_press, _set_press)

    def eventFilter(self, obj, e):
        if obj is not self._widget:
            return False
        t = e.type()
        if t == QtCore.QEvent.HoverEnter:
            animate(self, b"hover", 1.0, ms=self._hover_ms, curve=SMOOTH)
        elif t == QtCore.QEvent.HoverLeave:
            animate(self, b"hover", 0.0, ms=self._hover_ms + 40, curve=SMOOTH)
            if self._press > 0.0:
                animate(self, b"press", 0.0, ms=self._press_ms, curve=SNAPPY)
        elif t == QtCore.QEvent.MouseButtonPress:
            animate(self, b"press", 1.0, ms=self._press_ms, curve=SNAPPY)
        elif t == QtCore.QEvent.MouseButtonRelease:
            animate(self, b"press", 0.0, ms=self._press_ms + 30, curve=DECEL)
        return False


class _PillWidget(QtWidgets.QWidget):
    """The sliding glass pill; when ``accent`` is True (tool rail / tray rail), paints a crisp accent edge indicator."""

    def __init__(self, parent: QtWidgets.QWidget, accent: bool = False):
        super().__init__(parent)
        self._accent = bool(accent)
        self.setObjectName("GlassPill")
        self.setProperty("accent", self._accent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def paintEvent(self, e) -> None:
        opt = QtWidgets.QStyleOption()
        opt.initFrom(self)
        p = QtGui.QPainter(self)
        try:
            self.style().drawPrimitive(QtWidgets.QStyle.PE_Widget, opt, p, self)
            if self._accent and self.width() >= 12 and self.height() >= 12:
                from . import theme as th

                p.setRenderHint(QtGui.QPainter.Antialiasing, True)
                p.setPen(Qt.NoPen)
                p.setBrush(th.qcolor(th.palette()["accent"]))
                parent = self.parentWidget()
                horizontal = callable(getattr(parent, "orientation", None)) and parent.orientation() == Qt.Horizontal
                if horizontal:
                    bar_w = max(8.0, self.width() * 0.48)
                    x = (self.width() - bar_w) / 2.0
                    p.drawRoundedRect(QtCore.QRectF(x, self.height() - 3.5, bar_w, 2.5), 1.25, 1.25)
                else:
                    bar_h = max(8.0, self.height() * 0.54)
                    y = (self.height() - bar_h) / 2.0
                    p.drawRoundedRect(QtCore.QRectF(1.5, y, 2.5, bar_h), 1.25, 1.25)
        finally:
            p.end()


class SlidingPill(QtCore.QObject):
    """A rounded pill of glass ("#GlassPill") under whichever of *buttons* is checked; it slides with a spring when
    another one is checked and keeps to its button when the layout moves things. Hidden while none is checked.

    *current*, if given, chooses the button instead (a callable giving one of *buttons*, or None); the owner then
    calls :meth:`slide` when its choice changes."""

    def __init__(self, container: QtWidgets.QWidget, buttons, accent: bool = False, current=None,
                 lively: bool = False):
        super().__init__(container)
        self._container = container
        self._lively = lively  # a tool bar's pill: lands with a bounce when the bars bounce
        self._chooser = current
        self._buttons = list(buttons)
        self.widget = _PillWidget(container, accent=accent)
        self.widget.hide()
        self.widget.lower()
        self._current = None
        for b in self._buttons:
            b.setProperty("pilled", True)
            b.toggled.connect(lambda on, b=b: self._toggled(on, b))
            b.installEventFilter(self)
        container.installEventFilter(self)
        self.snap()

    def _checked(self):
        if self._chooser is not None:
            b = self._chooser()
            return b if b is not None and b.isVisible() else None
        return next((b for b in self._buttons if b.isChecked() and b.isVisible()), None)

    def _toggled(self, on: bool, button=None) -> None:
        if "_buttons" not in self.__dict__:
            return
        if on:
            self.slide(button)
        elif button is self._current:  # its button was switched off: hide, unless another one is checked by then
            QtCore.QTimer.singleShot(0, self, self._after_uncheck)  # dropped if the pill goes first

    def _after_uncheck(self) -> None:
        if "_buttons" in self.__dict__ and self._checked() is None:
            self.widget.hide()
            self._current = None

    def slide(self, button=None) -> None:
        """Glide to *button*, or else the checked one (jumps there if the pill wasn't showing). The button that has
        just been checked is passed in: while a group switches, the old one can still be checked for a moment."""
        b = button if button is not None and button.isChecked() and button.isVisible() else self._checked()
        if b is None:
            self.widget.hide()
            self._current = None
            return
        if not self.widget.isVisible() or self._current is None:
            self.snap(b)
            return
        self._current = b
        if self._lively and bounces():
            animate(self.widget, b"geometry", b.geometry(), ms=540, curve=BOUNCY)
        else:
            animate(self.widget, b"geometry", b.geometry(), ms=280, curve=SPRING)

    def snap(self, button=None) -> None:
        """Put the pill under *button* (or else the checked one) at once."""
        b = button if button is not None and button.isChecked() and button.isVisible() else self._checked()
        self._current = b
        if b is None:
            self.widget.hide()
            return
        stop(self.widget, b"geometry")
        self.widget.setGeometry(b.geometry())
        self.widget.show()
        self.widget.lower()

    def eventFilter(self, obj, e):
        if "_buttons" not in self.__dict__:  # being torn down with its container
            return False
        if e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move, QtCore.QEvent.Show, QtCore.QEvent.Hide,
                        QtCore.QEvent.LayoutRequest):
            b = self._checked()
            moving = running(self.widget, b"geometry") is not None
            if b is not self._current or not moving:
                # with the pill as context: a rail closed before the next turn takes its waiting snap with it
                QtCore.QTimer.singleShot(0, self, self.snap if b is self._current or b is None else self.slide)
        return False
