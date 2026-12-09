"""Animations in the liquid glass look: things glide with a gentle spring, pages fade in, and a pill of glass slides
under the chosen button of a switch or the tool rail.

Motion can be switched off (☰ › View › Animations); everything then jumps straight to where it ends. The first
start follows Windows' own "Animation effects" setting.
"""
from __future__ import annotations

import sys

import shiboken6
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import store

def _spring_curve() -> QtCore.QEasingCurve:
    """A gentle spring: quick at first, a small overshoot (about 6 %), then settles. (Qt's built-in OutBack curve:
    a Python easing function given to Qt crashes when Qt calls it back.)"""
    curve = QtCore.QEasingCurve(QtCore.QEasingCurve.OutBack)
    curve.setOvershoot(1.25)
    return curve


SPRING = _spring_curve()
SMOOTH = QtCore.QEasingCurve(QtCore.QEasingCurve.OutCubic)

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


def animate(target: QtCore.QObject, prop: bytes, end, ms: int = 380, curve: QtCore.QEasingCurve | None = None,
            start=None, done=None) -> QtCore.QPropertyAnimation | None:
    """Glide *target*'s property *prop* to *end*. A newer glide of the same property takes over from an older one.
    With motion off the property is set at once and None is returned. *done* runs when it has arrived."""
    running = getattr(target, "_motion_anims", None)
    if running is None:
        running = {}
        try:
            target._motion_anims = running
        except AttributeError:
            pass
    old = running.pop(prop, None)
    if old is not None:
        try:
            old.stop()
        except RuntimeError:  # already deleted by Qt
            pass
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

    def finished():
        if running.get(prop) is anim:
            running.pop(prop, None)
        if done is not None:
            done()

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


def stop(target: QtCore.QObject, prop: bytes) -> None:
    """Stop the glide of *target*'s *prop*, if any (Qt then deletes it, so it is forgotten first)."""
    anims = getattr(target, "_motion_anims", None)
    anim = anims.pop(prop, None) if anims else None
    if anim is not None and shiboken6.isValid(anim):
        anim.stop()


def is_running(target: QtCore.QObject, prop: bytes) -> bool:
    """Whether *target*'s property *prop* is gliding right now."""
    anim = running(target, prop)
    return anim is not None and anim.state() == QtCore.QAbstractAnimation.Running


def fade_in(widget: QtWidgets.QWidget, ms: int = 260, rise: int = 0) -> None:
    """Fade *widget* in (and lift it by *rise* pixels on the way); the fade effect is removed when it is done."""
    if not enabled() or not widget.isVisible():
        return
    effect = QtWidgets.QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)

    def clean():
        if widget.graphicsEffect() is effect:
            widget.setGraphicsEffect(None)

    animate(effect, b"opacity", 1.0, ms=ms, curve=SMOOTH, start=0.0, done=clean)
    if rise:
        at = widget.pos()
        animate(widget, b"pos", at, ms=ms + 120, start=at + QtCore.QPoint(0, rise))


class SlidingPill(QtCore.QObject):
    """A rounded pill of glass ("#GlassPill") under whichever of *buttons* is checked; it slides with a spring when
    another one is checked and keeps to its button when the layout moves things. Hidden while none is checked.

    *current*, if given, chooses the button instead (a callable giving one of *buttons*, or None); the owner then
    calls :meth:`slide` when its choice changes."""

    def __init__(self, container: QtWidgets.QWidget, buttons, accent: bool = False, current=None):
        super().__init__(container)
        self._container = container
        self._chooser = current
        self._buttons = list(buttons)
        self.widget = QtWidgets.QWidget(container)
        self.widget.setObjectName("GlassPill")
        self.widget.setProperty("accent", bool(accent))
        self.widget.setAttribute(Qt.WA_StyledBackground, True)
        self.widget.setAttribute(Qt.WA_TransparentForMouseEvents, True)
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
        animate(self.widget, b"geometry", b.geometry(), ms=420)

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
