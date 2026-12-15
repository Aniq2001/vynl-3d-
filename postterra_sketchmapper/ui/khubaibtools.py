"""Khubaib in the window: he stands by the origin of every new design and says hi in a speech bubble over his head.

greet_new_design() runs when a new design starts (the app opening, ☰ File › New model…): it puts him in (no undo
step, as SketchUp's figure), turns the view to him and pops the bubble up. ☰ Tools › Add Khubaib puts him into any
design (one undo step); ☰ Tools › "Khubaib says hi in new designs" turns the greeting off and on (remembered).

The bubble is a widget over the 3D view, not part of the model: it follows his head as the view moves, and goes
after a while, on a click, or when he is deleted.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import store

SETTING = "khubaib/new_designs"
SHOW_MS = 20000  # the bubble stays this long unless clicked
INK = QtGui.QColor(22, 22, 26)
TITLE = QtGui.QColor(28, 108, 150)  # his shirt's blue
TEXT = QtGui.QColor(36, 36, 44)


def greets_new_designs() -> bool:
    return str(store.settings().value(SETTING, True)).lower() in ("true", "1")


def set_greets_new_designs(on: bool) -> None:
    s = store.settings()
    s.setValue(SETTING, bool(on))
    s.sync()


class SpeechBubble(QtWidgets.QWidget):
    """A white comic speech bubble whose tail tip sits on a point (his head); click it to close it."""

    PAD, RADIUS, TAIL_H, TAIL_X, MAX_W, SHADOW = 16, 18, 24, 30, 330, 6

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName("KhubaibBubble")
        self.setToolTip("Click to close")
        self.title, self.words = "", ""
        self._grow = 1.0  # 0..1 while popping up
        self._fade = 1.0  # 1..0 while going
        self._anim = None
        self._timer = QtCore.QTimer(self, singleShot=True, timeout=self.close_bubble)
        self.hide()

    # ---- text and size
    def _fonts(self):
        title = QtGui.QFont(self.font())
        title.setPointSizeF(12.5)
        title.setBold(True)
        body = QtGui.QFont(self.font())
        body.setPointSizeF(10.0)
        return title, body

    def _text_rects(self):
        title_f, body_f = self._fonts()
        flags = int(Qt.TextWordWrap)
        tr = QtGui.QFontMetrics(title_f).boundingRect(QtCore.QRect(0, 0, self.MAX_W, 400), flags, self.title)
        br = QtGui.QFontMetrics(body_f).boundingRect(QtCore.QRect(0, 0, self.MAX_W, 1000), flags, self.words)
        return tr, br

    def body_size(self) -> QtCore.QSize:
        tr, br = self._text_rects()
        w = max(tr.width(), br.width(), 140) + 2 * self.PAD
        h = tr.height() + 6 + br.height() + 2 * self.PAD
        return QtCore.QSize(w, h)

    def tip(self) -> QtCore.QPoint:
        """The tail's tip, in the widget's own coordinates."""
        return QtCore.QPoint(self.SHADOW + self.TAIL_X - 14, self.height() - 2)

    def say(self, title: str, words: str, ms: int = SHOW_MS):
        self.title, self.words = title, words
        b = self.body_size()
        self.resize(b.width() + 2 * self.SHADOW, b.height() + self.TAIL_H + 2 * self.SHADOW)
        self._fade = 1.0
        self.setAccessibleName(f"{title} {words}")
        if motion.enabled():
            self._run(0.0, 1.0, 420, QtCore.QEasingCurve.OutBack, "_grow")
        else:
            self._grow = 1.0
        if ms:
            self._timer.start(ms)

    def close_bubble(self):
        """Fade out, then hide."""
        self._timer.stop()
        if not self.isVisible():  # out of sight (or never shown): nothing to fade
            self.close_now()
            return
        if motion.enabled():
            self._run(1.0, 0.0, 260, QtCore.QEasingCurve.InQuad, "_fade", done=self.close_now)
        else:
            self.close_now()

    def close_now(self):
        self._timer.stop()
        if self._anim is not None:
            self._anim.stop()
            self._anim = None
        self.title = self.words = ""
        self.hide()

    @property
    def speaking(self) -> bool:
        return bool(self.title)

    def _run(self, a, b, ms, curve, attr, done=None):
        if self._anim is not None:
            self._anim.stop()
        anim = QtCore.QVariantAnimation(self, startValue=float(a), endValue=float(b), duration=ms)
        anim.setEasingCurve(curve)

        def step(v):
            setattr(self, attr, float(v))
            self.update()

        anim.valueChanged.connect(step)
        if done is not None:
            anim.finished.connect(done)
        setattr(self, attr, float(a))
        self._anim = anim
        anim.start()

    # ---- drawing
    def _shape(self) -> QtGui.QPainterPath:
        s, r = self.SHADOW, self.RADIUS
        body = QtCore.QRectF(s, s, self.width() - 2 * s, self.height() - 2 * s - self.TAIL_H)
        path = QtGui.QPainterPath()
        path.addRoundedRect(body, r, r)
        tail = QtGui.QPainterPath()
        bx = s + self.TAIL_X
        tip = QtCore.QPointF(self.tip())
        tail.moveTo(bx - 2, body.bottom() - 4)
        tail.quadTo(bx - 4, body.bottom() + self.TAIL_H * 0.55, tip.x(), tip.y())
        tail.quadTo(bx + 10, body.bottom() + self.TAIL_H * 0.35, bx + 22, body.bottom() - 4)
        tail.closeSubpath()
        return path.united(tail)

    def paintEvent(self, _e):
        if not self.speaking:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        p.setOpacity(max(0.0, min(1.0, self._fade)))
        g = max(0.05, self._grow)
        tip = QtCore.QPointF(self.tip())
        p.translate(tip)
        p.scale(g, g)
        p.translate(-tip)
        shape = self._shape()
        p.fillPath(shape.translated(2.5, 3.5), QtGui.QColor(0, 0, 0, 40))  # a soft drop shadow
        p.fillPath(shape, QtGui.QColor(255, 255, 255))
        p.strokePath(shape, QtGui.QPen(INK, 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        title_f, body_f = self._fonts()
        tr, br = self._text_rects()
        x, y = self.SHADOW + self.PAD, self.SHADOW + self.PAD
        p.setFont(title_f)
        p.setPen(TITLE)
        p.drawText(QtCore.QRect(x, y, self.MAX_W, tr.height()), int(Qt.TextWordWrap), self.title)
        p.setFont(body_f)
        p.setPen(TEXT)
        p.drawText(QtCore.QRect(x, y + tr.height() + 6, self.MAX_W, br.height()), int(Qt.TextWordWrap), self.words)
        p.end()

    def mousePressEvent(self, e):
        e.accept()
        self.close_bubble()


class KhubaibTools:
    """Mixin for MainWindow."""

    # ---- putting him in
    def greet_new_design(self, delay_ms: int = 200) -> bool:
        """A new design has started: Khubaib stands by the origin and says hi (unless turned off). No undo step.
        Returns True when he was put in."""
        from .. import khubaib as kb

        if not greets_new_designs() or self.project.buildings or self.project.models:
            return False
        try:
            _g, model = kb.add_figure(self.project, position=(*kb.SPOT, 0.0), undo=False)
        except Exception as e:  # never let the greeting stop a new design
            self.statusBar().showMessage(f"Khubaib could not join this design: {e}")
            return False
        self.render_model()
        self._refresh_tray()
        if delay_ms:
            if isinstance(self, QtCore.QObject):
                QtCore.QTimer.singleShot(delay_ms, self, lambda: self._greet(model.id))
            else:
                QtCore.QTimer.singleShot(delay_ms, lambda: self._greet(model.id))
        else:
            self._greet(model.id)
        return True

    def _greet(self, model_id):
        from .. import khubaib as kb

        model = self.project.model(model_id)
        if model is None:
            return
        if self.main_view.kind == "3D" and not self.is_presenting:
            self.frame_khubaib(model)
        from . import welcome_tour

        if welcome_tour.is_open(self):  # the welcome tour's card speaks for him (his picture is on it)
            return
        self.say_hi(*kb.greeting(outfit=self._outfit()), model=model)

    def add_khubaib(self) -> bool:
        """☰ Tools › Add Khubaib: put him beside everything in the design (one undo step), and he says hi."""
        from .. import khubaib as kb

        try:
            g, model = kb.add_figure(self.project)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._after_model_change()
        self.select_group(g.id)
        self.statusBar().showMessage("Khubaib is in the design: 1.77 m tall, always facing you (Ctrl+Z takes him out)")
        if model is not None:
            self.say_hi("Hi again! 👋", "I'm here to show how big things are. Move me or delete me any time.",
                        model=model)
        return True

    def toggle_khubaib_greeting(self, on: bool):
        set_greets_new_designs(on)
        self.statusBar().showMessage("Khubaib will say hi in new designs" if on
                                     else "Khubaib won't join new designs (☰ Tools › Add Khubaib still adds him)")

    # ---- the view
    def frame_khubaib(self, model, distance: float = 10.0):
        """Look at Khubaib and the origin from the front left, as SketchUp opens, with him in the middle of the
        part of the view between the glass cards."""
        feet = np.asarray(model.matrix, float)[:3, 3]
        focal = feet + np.array([1.0, 0.5, 1.2])  # between him and the origin, at chest height
        look = np.array([0.42, -1.0, 0.40])
        look /= np.linalg.norm(look)
        cam = self.plotter.camera
        cam.focal_point, cam.position, cam.up = tuple(focal), tuple(focal + look * distance), (0.0, 0.0, 1.0)
        g, free = self.plotter.interactor.geometry(), self.free_view_rect()
        dx = free.center().x() - g.center().x()
        if dx and g.height() > 0:
            per_px = 2.0 * distance * math.tan(math.radians(cam.view_angle) / 2.0) / g.height()
            right = np.cross(-look, (0.0, 0.0, 1.0))
            right /= np.linalg.norm(right)
            shift = -right * dx * per_px
            cam.focal_point, cam.position = tuple(focal + shift), tuple(focal + look * distance + shift)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # ---- the bubble
    def khubaib_bubble(self) -> SpeechBubble:
        bubble = getattr(self, "_khubaib_bubble", None)
        if bubble is None:
            bubble = SpeechBubble(self.plotter.interactor.parentWidget())
            self._khubaib_bubble = bubble
            self._khubaib_model = None
            self.plotter.renderer.AddObserver("EndEvent", lambda *_: self._place_bubble())
        return bubble

    def say_hi(self, title: str, words: str, model=None, ms: int = SHOW_MS) -> SpeechBubble | None:
        """Khubaib says *title* and *words* over his head (the first of him in the design when *model* is None)."""
        from .. import khubaib as kb

        if model is None:
            found = kb.figures(self.project)
            model = found[0] if found else None
        if model is None:
            return None
        bubble = self.khubaib_bubble()
        self._khubaib_model = model.id
        bubble.say(title, words, ms)
        self._place_bubble()
        return bubble

    def bubble_anchor(self):
        """Where his head is in the 3D view (in the view's parent's coordinates), or None when he can't be seen."""
        from .. import khubaib as kb

        model = self.project.model(getattr(self, "_khubaib_model", None) or -1)
        if model is None or model.source != kb.SOURCE or model.id in self.hidden_models:
            return None
        ren = self.main_view.renderer
        cam = ren.GetActiveCamera()
        x, y, z, _w = kb.head_point(model, kb.worn(model, self._outfit()))  # on the costume's head (if he wears it)
        pos, foc = np.array(cam.GetPosition()), np.array(cam.GetFocalPoint())
        if float(np.dot(np.array([x, y, z]) - pos, foc - pos)) <= 0:
            return None  # behind the camera
        ren.SetWorldPoint(x, y, z, 1.0)
        ren.WorldToDisplay()
        dx, dy, _dz = ren.GetDisplayPoint()
        widget = self.plotter.interactor
        win_w, win_h = ren.GetRenderWindow().GetSize()
        scale = win_w / max(1, widget.width())
        px = QtCore.QPointF(dx / scale, (win_h - dy) / scale) + QtCore.QPointF(widget.geometry().topLeft())
        return px.toPoint()

    def _place_bubble(self):
        """After each frame: keep the bubble's tail on his head, hidden while he is out of sight."""
        bubble = getattr(self, "_khubaib_bubble", None)
        if bubble is None or not bubble.speaking:
            return
        at = None if self.is_presenting else self.bubble_anchor()
        if at is None and self.project.model(getattr(self, "_khubaib_model", None) or -1) is None:
            bubble.close_now()  # he was deleted, or another design was opened
            return
        if at is None or not self.free_view_rect().contains(at):
            bubble.hide()
            return
        bubble.move(at - bubble.tip())
        if not bubble.isVisible():
            bubble.show()
            bubble.raise_()
