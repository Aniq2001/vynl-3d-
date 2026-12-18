"""The start-up card: the PostTerra SketchMapper logo drawing itself, shown as soon as the app starts and while the
heavy 3D libraries load.

The robot arm is sketched first, from its mount along the arm to the pen; then the box it drew fills in, its corners
pop up, and the name slides in under it. A soft shine then sweeps across the card until the main window comes up,
and the card fades out. The 3D libraries load on a helper thread meanwhile (``preload``), so the drawing stays smooth
and costs no start-up time. The logo is the upright one, white on its own blue in every theme (on black in high
contrast); with animations off it is there whole at once.

This module must stay light: it imports only Qt and the app's theme, settings and motion helpers (never vtk, pyvista
or gui), because ``__main__`` shows the card before it imports the rest of the app.
"""
from __future__ import annotations

import copy
import importlib
import math
import re
import sys
import threading
import weakref
import xml.etree.ElementTree as ET
from pathlib import Path

import shiboken6
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets
from PySide6.QtCore import Qt

from . import motion, store
from . import theme as th
from ..qt_env import set_windows_app_id

APP_NAME = "PostTerra SketchMapper"
ICONS = Path(__file__).resolve().parent.parent / "icons"
APP_ICON = ICONS / "app.ico"
LOGO = ICONS / "logo.svg"  # the stacked logo: the arm and its box, POSTTERRA SKETCHMAPPER under them
SVG_NS = "http://www.w3.org/2000/svg"
MIN_SHOW_MS = 600  # the card stays at least this long, so it never just flashes
SIZE = QtCore.QSize(400, 420)  # with the logo
PLAIN_SIZE = QtCore.QSize(360, 200)  # without it (the logo file is missing)
LOGO_RECT = QtCore.QRectF(10, 4, 380, 380 * 1012 / 1005)  # where the logo goes on the card (its 1005 x 1012 picture)
RADIUS = 22
DRAW_MS = 1500  # the logo drawing itself
SHINE_MS = 1400
BAND = 120  # px, the width of the shine band
THINNEST = 0.5  # device pixels: the logo's hair-thin sketch lines are drawn at least this wide
PRELOAD = ("numpy", "pyvista", "pyvista.plotting", "shapely", "pyproj")  # no Qt in them: safe on a helper thread
LATER = ("scipy.spatial", "scipy.ndimage")  # what placing a first window needs: loaded after start (load_later)
LATER_MS = 2500  # when: once the window is up and the card has gone
LINEAR = QtCore.QEasingCurve(QtCore.QEasingCurve.Linear)

# when each part of the logo comes in: (start, end) as shares of the drawing's time
SKETCH = (0.0, 0.6)
BOX = (0.42, 0.7)
DOTS = (0.5, 0.8)
NAME = (0.5, 0.85)
TAGLINE = (0.62, 0.95)
SOFT = 0.15  # the sketch's drawing edge: a soft band this long (share of the arm's length)


def load_later(modules=LATER, then=()) -> threading.Thread:
    """Import *modules*, then run each of *then*, on a helper thread (nothing in them may touch Qt), so the first
    click that needs them does not wait for them. One that fails is skipped: the click that needs it reports it."""
    def work():
        for name in modules:
            try:
                importlib.import_module(name)
            except Exception:
                pass
        for fn in then:
            try:
                fn()
            except Exception:
                pass

    thread = threading.Thread(target=work, name="postterra-load-later", daemon=True)
    thread.start()
    return thread


def wants_card(argv) -> bool:
    """A card for a normal start; none for the window self-test."""
    return "--selftest" not in list(argv)


def _clip(v: float) -> float:
    return 0.0 if v <= 0 else 1.0 if v >= 1 else v


def _part(p: float, span) -> float:
    a, b = span
    return _clip((p - a) / (b - a))


def _out(t: float) -> float:  # ease out: quick, then settling
    return 1 - (1 - t) ** 3


def _even(t: float) -> float:  # smooth start and end, an even pace between: a hand drawing
    return t * t * (3 - 2 * t)


def _pop(t: float) -> float:  # a little past full size, then back
    c = 1.70158
    return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2 if t > 0 else 0.0


class Logo:
    """The logo split into the parts that come in one after another, each drawn once into a picture *rect* big
    (card pixels) at the screen's scale *dpr*."""

    def __init__(self, path: Path, rect: QtCore.QRectF, dpr: float):
        ET.register_namespace("", SVG_NS)
        root = ET.parse(path).getroot()
        q = lambda tag: f"{{{SVG_NS}}}{tag}"  # noqa: E731
        x0, y0, w, h = (float(v) for v in root.get("viewBox").split())
        self.rect, self.dpr = QtCore.QRectF(rect), float(dpr)
        self._view = (x0, y0, w, h)
        self._k = rect.width() / w  # card pixels per logo unit
        back = root.find(q("rect"))
        drawing = root.find(q("g"))
        lines = drawing.find(q("g"))
        if back is None or drawing is None or lines is None:
            raise ValueError("not the PostTerra logo")
        self.background = QtGui.QColor(back.get("fill", "#ffffff"))
        self.ink = QtGui.QColor(lines.get("stroke", "#1747E6"))
        tx, ty = (float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", drawing.get("transform", "0 0"))[:2])

        widths = [float(pl.get("stroke-width", "1")) for pl in lines]
        widen = max(1.0, THINNEST / (min(widths or [1.0]) * self._k * self.dpr))
        sketch = copy.deepcopy(lines)
        for pl in sketch:
            pl.set("stroke-width", f"{float(pl.get('stroke-width', '1')) * widen:.3f}")
        self.sketch = self._layer(root, [self._group(drawing, [sketch])])
        self.box = self._layer(root, [self._group(drawing, drawing.findall(q("polygon")))])
        paths = root.findall(q("path"))
        self.name = self._layer(root, paths[:1])
        self.tagline = self._layer(root, paths[1:])

        pts = [float(v) for pl in lines for v in re.findall(r"-?\d+(?:\.\d+)?", pl.get("points", ""))]
        xs, ys = pts[0::2], pts[1::2]
        self.start = self._card(min(xs) + tx, min(ys) + ty)  # the arm's mount: the sketch starts here
        self.end = self._card(max(xs) + tx, max(ys) + ty)  # past the box: and ends here
        self.dots = []
        for c in drawing.findall(q("circle")):
            centre = self._card(float(c.get("cx")) + tx, float(c.get("cy")) + ty)
            r = max(float(c.get("r", "4")) * self._k, 2.6)
            edge = max(float(c.get("stroke-width", "1")) * self._k, 1.0)
            self.dots.append((centre, r, QtGui.QColor(c.get("fill", "#ffffff")),
                              QtGui.QColor(c.get("stroke", "#1747E6")), edge))
        self.dots.sort(key=lambda d: (d[0].x() - self.start.x()) + (d[0].y() - self.start.y()))
        self._buffer = None

    def _card(self, x: float, y: float) -> QtCore.QPointF:
        x0, y0, _w, _h = self._view
        return QtCore.QPointF(self.rect.left() + (x - x0) * self._k, self.rect.top() + (y - y0) * self._k)

    @staticmethod
    def _group(like, children):
        g = ET.Element(like.tag, dict(like.attrib))
        for c in children:
            g.append(copy.deepcopy(c))
        return g

    def _layer(self, root, children) -> QtGui.QImage:
        doc = ET.Element(root.tag, {k: root.get(k) for k in ("viewBox", "width", "height") if root.get(k)})
        for c in children:
            doc.append(c if c.tag.endswith("}g") else copy.deepcopy(c))
        renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(ET.tostring(doc)))
        img = QtGui.QImage(math.ceil(self.rect.width() * self.dpr), math.ceil(self.rect.height() * self.dpr),
                           QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        img.setDevicePixelRatio(self.dpr)
        p = QtGui.QPainter(img)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            renderer.render(p, QtCore.QRectF(0, 0, self.rect.width(), self.rect.height()))
        finally:
            p.end()
        return img

    def _revealed(self, share: float) -> QtGui.QImage:
        """The sketch drawn as far as *share* of the way from the mount to the pen, with a soft drawing edge."""
        if self._buffer is None or self._buffer.size() != self.sketch.size():
            self._buffer = QtGui.QImage(self.sketch.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
            self._buffer.setDevicePixelRatio(self.dpr)
        buf = self._buffer
        buf.fill(Qt.transparent)
        p = QtGui.QPainter(buf)
        try:
            p.drawImage(QtCore.QPointF(0, 0), self.sketch)
            p.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
            a = self.start - self.rect.topLeft()
            b = self.end - self.rect.topLeft()
            grad = QtGui.QLinearGradient(a, b)
            front = share * (1 + SOFT) - SOFT
            solid, clear = QtGui.QColor(0, 0, 0, 255), QtGui.QColor(0, 0, 0, 0)
            if front > 0:
                grad.setColorAt(0.0, solid)
                grad.setColorAt(min(front, 1.0), solid)
            else:
                grad.setColorAt(0.0, solid if front + SOFT > 0 else clear)
            if front + SOFT < 1:
                grad.setColorAt(_clip(front + SOFT), clear)
                grad.setColorAt(1.0, clear)
            p.fillRect(QtCore.QRectF(0, 0, self.rect.width(), self.rect.height()), grad)
        finally:
            p.end()
        return buf

    def paint(self, p: QtGui.QPainter, progress: float) -> None:
        r = self.rect
        b = _out(_part(progress, BOX))
        if b > 0:  # the box the arm drew: under the sketch lines, as in the logo
            p.setOpacity(b)
            p.drawImage(r.translated(0, (1 - b) * 8), self.box)
            p.setOpacity(1.0)
        s = _even(_part(progress, SKETCH))
        if s >= 1:
            p.drawImage(r, self.sketch)
        elif s > 0:
            p.drawImage(r, self._revealed(s))
        a, z = DOTS
        step = (z - a - 0.12) / max(1, len(self.dots) - 1)
        for k, (centre, rad, fill, stroke, edge) in enumerate(self.dots):
            t = _clip((progress - (a + k * step)) / 0.12)
            if t > 0:
                p.setPen(QtGui.QPen(stroke, edge))
                p.setBrush(fill)
                rr = rad * _pop(t)
                p.drawEllipse(centre, rr, rr)
        for img, span in ((self.name, NAME), (self.tagline, TAGLINE)):
            t = _out(_part(progress, span))
            if t > 0:
                p.setOpacity(t)
                p.drawImage(r.translated(-(1 - t) * 18, 0), img)
                p.setOpacity(1.0)


def _load_logo(rect: QtCore.QRectF, dpr: float) -> Logo | None:
    path = LOGO
    if not Path(path).is_file():
        return None
    try:
        return Logo(Path(path), rect, dpr)
    except Exception:  # a broken logo file: the plain card instead
        return None


class StartCard(QtWidgets.QWidget):
    def __init__(self, theme_name: str, animate: bool, parent=None):
        super().__init__(parent, Qt.SplashScreen | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setObjectName("StartCard")
        self.setAccessibleName(APP_NAME)
        self._animate = bool(animate)
        self._shine = -1.0
        self._shown = QtCore.QElapsedTimer()
        self._closing = False
        name = th._name(theme_name)
        p = th.palette(name)
        screen = QtGui.QGuiApplication.primaryScreen()
        dpr = screen.devicePixelRatio() if screen is not None else 1.0
        self.logo = _load_logo(LOGO_RECT, dpr)
        self.setFixedSize(SIZE if self.logo is not None else PLAIN_SIZE)
        self.edge = th.qcolor(p["glass_edge"])
        self._text = QtGui.QColor(p["text"])
        self._muted = QtGui.QColor(p["muted"])
        if self.logo is not None:
            self.fill = QtGui.QColor("#000000") if name == "contrast" else self.logo.background
            self.edge = QtGui.QColor(255, 255, 255, 90)
            self._muted = QtGui.QColor(255, 255, 255, 200)
        else:
            self.fill = th.qcolor(p["glass_strong"])
        self._progress = 0.0 if (self._animate and self.logo is not None) else 1.0
        self._icon = QtGui.QIcon(str(APP_ICON)).pixmap(64, 64) if APP_ICON.exists() else QtGui.QPixmap()

        self.title = QtWidgets.QLabel(APP_NAME, self)
        self.title.setObjectName("StartCardTitle")
        f = self.title.font()
        f.setPointSizeF(f.pointSizeF() * 1.45)
        f.setWeight(QtGui.QFont.DemiBold)
        self.title.setFont(f)
        self.subtitle = QtWidgets.QLabel("Loading the 3D engine…", self)
        for label, colour in ((self.title, self._text), (self.subtitle, self._muted)):
            label.setAlignment(Qt.AlignHCenter)
            label.setStyleSheet(f"color: {colour.name(QtGui.QColor.HexArgb)}; background: transparent;")
        w = self.width()
        if self.logo is not None:
            self.title.hide()  # the logo says it
            self.subtitle.setGeometry(0, int(LOGO_RECT.bottom()) - 6, w, 22)  # in the logo's own bottom margin
        else:
            self.title.setGeometry(0, 108, w, 34)
            self.subtitle.setGeometry(0, 146, w, 22)

    # ------------------------------------------------------------------ the drawing and the shine (Qt properties, so they can glide)
    def _get_progress(self) -> float:
        return self._progress

    def _set_progress(self, value: float) -> None:
        self._progress = float(value)
        self.update()

    progress = QtCore.Property(float, _get_progress, _set_progress)

    def _get_shine(self) -> float:
        return self._shine

    def _set_shine(self, value: float) -> None:
        self._shine = float(value)
        self.update()

    shine = QtCore.Property(float, _get_shine, _set_shine)

    def _call_later(self, method: str):
        """A callback for an animation's end that holds the card weakly: a strong one (a bound method) keeps the card
        alive until the animation is deleted, and the card is then freed inside the animation's own clean-up."""
        ref = weakref.ref(self)

        def call():
            card = ref()
            if card is not None and shiboken6.isValid(card):
                getattr(card, method)()

        return call

    def _sweep(self):
        if self._closing or not self.isVisible():
            return
        motion.animate(self, b"shine", 1.0, ms=SHINE_MS, curve=motion.SMOOTH, start=0.0,
                       done=self._call_later("_sweep"))

    # ------------------------------------------------------------------ showing and hiding
    def show_card(self) -> None:
        screen = QtGui.QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            self.move(area.center() - self.rect().center())
        moving = self._animate and motion.enabled()
        if moving:
            self.setWindowOpacity(0.0)
        else:
            self._progress = 1.0
        self.show()
        self.raise_()
        self._shown.start()
        if moving:
            motion.animate(self, b"windowOpacity", 1.0, ms=180)
            if self.logo is not None and self._progress < 1.0:
                motion.animate(self, b"progress", 1.0, ms=DRAW_MS, curve=LINEAR, start=0.0,
                               done=self._call_later("_sweep"))
            else:
                self._sweep()

    def preload(self, modules=PRELOAD, timeout_s: float = 30.0) -> None:
        """Import *modules* on a helper thread while the logo draws itself, and come back once both are done (an
        import that fails is left for the app's own import to report). Never before the imports are done, however long
        they take on a busy PC: the app importing the same libraries at the same time gets them half loaded
        ("cannot import name 'global_theme' from 'pyvista'"). After *timeout_s* it stops waiting for the drawing only."""
        done = threading.Event()

        def work():
            for name in modules:
                try:
                    importlib.import_module(name)
                except Exception:
                    pass
            done.set()

        threading.Thread(target=work, name="postterra-preload", daemon=True).start()
        loop = QtCore.QEventLoop()
        clock = QtCore.QElapsedTimer()
        clock.start()

        def check():
            drawing = motion.is_running(self, b"progress")
            if done.is_set() and (not drawing or clock.elapsed() > timeout_s * 1000):
                loop.quit()

        poll = QtCore.QTimer()
        poll.setInterval(15)
        poll.timeout.connect(check)
        poll.start()
        loop.exec()
        poll.stop()

    def finish(self, window: QtWidgets.QWidget) -> None:
        """Go away once *window* is up, but not before MIN_SHOW_MS have passed since the card appeared."""
        shown = self._shown.elapsed() if self._shown.isValid() else MIN_SHOW_MS
        QtCore.QTimer.singleShot(max(0, MIN_SHOW_MS - shown), self, self._fade_out)

    def _fade_out(self):
        if self._closing:
            return
        self._closing = True
        motion.stop(self, b"shine")
        motion.stop(self, b"progress")
        if self._animate and motion.enabled() and self.isVisible():
            motion.animate(self, b"windowOpacity", 0.0, ms=220, done=self._call_later("_close"))
        else:
            self._close()

    def _close(self):
        self.hide()
        self.close()

    def closeEvent(self, e):
        # nothing may still glide on a card that is going: Python frees it later, maybe in the middle of a frame
        self._closing = True
        motion.stop(self, b"shine")
        motion.stop(self, b"progress")
        motion.stop(self, b"windowOpacity")
        super().closeEvent(e)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            r = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
            path = QtGui.QPainterPath()
            path.addRoundedRect(r, RADIUS, RADIUS)
            p.fillPath(path, self.fill)
            if self.logo is not None:
                p.save()
                p.setClipPath(path)
                self.logo.paint(p, self._progress)
                p.restore()
            if self._shine >= 0:
                p.save()
                p.setClipPath(path)
                x = self._shine * (r.width() + 2 * BAND) - BAND
                grad = QtGui.QLinearGradient(x - BAND / 2, 0, x + BAND / 2, 0)
                glow = QtGui.QColor(255, 255, 255, 0)
                grad.setColorAt(0.0, glow)
                glow.setAlpha(56)
                grad.setColorAt(0.5, glow)
                glow.setAlpha(0)
                grad.setColorAt(1.0, glow)
                p.translate(x, r.height() / 2)
                p.shear(-0.55, 0)  # about 30°
                p.translate(-x, -r.height() / 2)
                p.fillRect(QtCore.QRectF(x - BAND / 2, -r.height(), BAND, 3 * r.height()), grad)
                p.restore()
            p.setPen(QtGui.QPen(self.edge, 1.2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
            if self.logo is None and not self._icon.isNull():
                p.drawPixmap(int((self.width() - 64) / 2), 30, self._icon)
        finally:
            p.end()


def show_start_card() -> StartCard:
    """Make the QApplication (if there is none yet), show the card in the saved theme and paint it at once."""
    set_windows_app_id()  # must run before QApplication / first window so Windows taskbar shows our icon
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    if APP_ICON.exists():
        app.setWindowIcon(QtGui.QIcon(str(APP_ICON)))
    name = store.theme()
    th.apply_theme(app, name)
    card = StartCard(name, animate=motion.enabled())
    if APP_ICON.exists():
        card.setWindowIcon(app.windowIcon())
    card.show_card()
    for _ in range(3):
        app.processEvents()
    return card
