"""The festive stage: lanterns, a ketupat or jack-o'-lanterns hanging in the free space of the top band, Halloween bats
flying through it and the Chinese New Year dragon flying over it; and the ground props standing in the status row.

The band runs from the 3D view's left edge to its right edge, and from the top bar's top down to just above the 3D view
(the top bar alone in Present). Nothing here ever covers a control or reaches the 3D view, every piece lets clicks
through, and :meth:`FestiveStage.dirty_region` gives the festive clock only what moved.
"""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import dragon, motion
from . import festive_art as art

HANGING = {"cny": ("lantern", "lantern"), "raya": ("ketupat",), "halloween": ("jack_lantern", "jack_lantern"),
           "sakura": ("blossom_branch", "blossom_branch"), "autumn": ("maple_branch", "maple_branch")}
FLYERS = {"halloween": ("bat", "bat", "bat")}
GROUND = {"cny": ("oranges", "red_packet"), "raya": ("pelita", "pelita"), "gawai": ("rice", "tajau"),
          "halloween": ("jack", "jack"), "christmas": ("tree", "gifts"), "sakura": ("sakura_tree",),
          "autumn": ("maple_tree",)}
BAT_PASS_S = 6.0
BAT_EVERY_S = 20.0
INTO_TOP = 14  # hanging items start this far above the top bar's bottom (with the rows showing)
BOTTOM_GAP = 2  # ... and end at least this far above the band's bottom
CLEAR = 3  # pixels kept clear around every control
PROP_HEIGHT = 22
PROP_GAP = 4


def free_spans(left: int, right: int, blocked: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The gaps in left..right between the (merged) *blocked* x ranges, sorted."""
    spans, x = [], left
    for a, b in sorted(blocked):
        if b <= x:
            continue
        if a > x:
            spans.append((x, min(a, right)))
        x = max(x, b)
        if x >= right:
            break
    if x < right:
        spans.append((x, right))
    return [s for s in spans if s[1] > s[0]]


def place(widths: list[int], spans: list[tuple[int, int]], gap: int = 24) -> list[int]:
    """The left edges of items *widths* wide spread across the widest of *spans* (item i centred at
    ``left + width * (i + 1) / (n + 1)``); the last ones are dropped while they do not fit."""
    if not widths or not spans:
        return []
    left, right = max(spans, key=lambda s: s[1] - s[0])
    width = right - left
    n = len(widths)
    while n and sum(widths[:n]) + gap * (n - 1) > width:
        n -= 1
    return [round(left + width * (i + 1) / (n + 1) - widths[i] / 2) for i in range(n)]


# controls counted whole: their arrows, drop-down button, inner text box and clear button are part of them
WHOLE = (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QLineEdit)


def _inside_whole(w: QtWidgets.QWidget, bar: QtWidgets.QWidget) -> bool:
    p = w.parentWidget()
    while p is not None and p is not bar:
        if isinstance(p, WHOLE):
            return True
        p = p.parentWidget()
    return False


def control_rects(bars, host: QtWidgets.QWidget) -> list[QtCore.QRect]:
    """The controls of *bars* in *host*'s coordinates: every visible leaf widget, and spin boxes, combo boxes and text
    boxes whole; festive overlays aside. The stage keeps clear of these, and the window check tests it does."""
    out = []
    for bar in bars:
        if not bar.isVisibleTo(host):
            continue
        for w in bar.findChildren(QtWidgets.QWidget):
            if w.isWindow() or w.property("festive") or not w.isVisibleTo(host) or _inside_whole(w, bar):
                continue
            if not isinstance(w, WHOLE):
                kids = w.findChildren(QtWidgets.QWidget, options=Qt.FindDirectChildrenOnly)
                if any(not k.isWindow() and k.isVisibleTo(host) for k in kids):
                    continue  # not a leaf: its children are the controls
            out.append(QtCore.QRect(w.mapTo(host, QtCore.QPoint(0, 0)), w.size()))
    return out


def _clock():
    from . import festive

    return festive.clock()


class FestiveStage(QtWidgets.QWidget):
    """The click-through layer over the top band of the main window *host*: *top* is the top bar, *rows* the bars under
    it, *view* the 3D view (see the module text)."""

    def __init__(self, host: QtWidgets.QWidget, top: QtWidgets.QWidget, rows, view: QtWidgets.QWidget):
        super().__init__(host)
        self.setObjectName("FestiveStage")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._top, self._rows, self._view = top, tuple(rows), view
        self._decor = ""
        self._dragon = False
        self._dragon_t0: float | None = None  # clock time the dragon's passes started (None: never)
        self._items: list[tuple[str, QtCore.QRect]] = []
        self._lane: tuple[int, int, int, int] | None = None  # the bats' (x0, x1, y0, y1), stage coordinates
        self._last = QtGui.QRegion()
        self._queued = False
        self._placed_for: list[QtCore.QRect] = []  # the controls (stage coordinates) the items were placed around

    # ------------------------------------------------------------------ geometry
    def _host_pos(self, w: QtWidgets.QWidget) -> QtCore.QPoint:
        return w.mapTo(self.parentWidget(), QtCore.QPoint(0, 0))

    def _rows_on(self) -> bool:
        host = self.parentWidget()
        return any(r.isVisibleTo(host) for r in self._rows)

    def band(self) -> QtCore.QRect:
        """The band in the host's coordinates (see the module text)."""
        v = self._host_pos(self._view)
        t = self._host_pos(self._top)
        top_bottom = t.y() + self._top.height() - 1
        bottom = v.y() - 1 if self._rows_on() else min(v.y() - 1, top_bottom)
        return QtCore.QRect(v.x(), t.y(), max(0, self._view.width()), max(0, bottom - t.y() + 1))

    def _controls(self, origin: QtCore.QPoint) -> list[QtCore.QRect]:
        """The controls of the top bar and the rows (:func:`control_rects`), less *origin*."""
        return [r.translated(-origin) for r in control_rects((self._top, *self._rows), self.parentWidget())]

    @staticmethod
    def _blocked(controls, y0: int, y1: int) -> list[tuple[int, int]]:
        """The x ranges (padded) of the controls that reach into rows y0..y1."""
        return [(c.left() - CLEAR, c.right() + 1 + CLEAR) for c in controls if c.bottom() >= y0 and c.top() <= y1]

    def relayout(self) -> None:
        """Follow the band, stay on top, and place the hanging items and the bats' lane again."""
        self._queued = False
        band = self.band()
        self.setGeometry(band)
        self.raise_()
        controls = self._placed_for = self._controls(band.topLeft())
        top_bottom = self._host_pos(self._top).y() + self._top.height() - 1 - band.top()
        rows = self._rows_on()
        self._items = []
        kinds = HANGING.get(self._decor, ())
        if kinds and band.width() > 0:
            y0 = max(0, top_bottom - INTO_TOP) if rows else 0
            column = band.height() - BOTTOM_GAP - y0
            sizes = []
            for k in kinds:
                nw, nh = art.SIZES[k]
                h = min(nh, column)
                if h >= 0.6 * nh:
                    sizes.append((k, max(1, round(nw * h / nh)), h))
            if sizes:
                tallest = max(h for _k, _w, h in sizes)
                spans = free_spans(0, band.width(), self._blocked(controls, y0, y0 + tallest - 1))
                xs = place([w for _k, w, _h in sizes], spans)
                self._items = [(k, QtCore.QRect(x, y0, w, h)) for (k, w, h), x in zip(sizes, xs)]
        self._lane = None
        if FLYERS.get(self._decor) and band.width() > 0:
            y0 = top_bottom + 1 if rows and top_bottom + 1 < band.height() else 0
            y1 = band.height() - 1
            spans = free_spans(0, band.width(), self._blocked(controls, y0, y1))
            if spans:
                x0, x1 = max(spans, key=lambda s: s[1] - s[0])
                bw, bh = art.SIZES["bat"]
                if x1 - x0 > bw and y1 - y0 + 1 >= bh:
                    self._lane = (x0, x1, y0, y1)
        self.update()

    # ------------------------------------------------------------------ the theme
    def set_theme(self, t) -> None:
        self._decor = getattr(t, "decor", "") or ""
        self._dragon = bool(getattr(t, "dragon", False))
        self.relayout()

    def start_dragon(self, now: float) -> None:
        """The dragon's next pass starts at clock time *now*."""
        self._dragon_t0 = float(now)

    def items(self) -> list[tuple[str, QtCore.QRect]]:
        """The hanging items placed, in the stage's coordinates."""
        return list(self._items)

    def flyer_rects(self, now: float) -> list[QtCore.QRect]:
        """Where the bats are at clock time *now*: in the widest free span of the rows' strip while
        ``now % BAT_EVERY_S < BAT_PASS_S``, nowhere otherwise."""
        kinds = FLYERS.get(self._decor, ())
        if not kinds or self._lane is None:
            return []
        k = now % BAT_EVERY_S
        if k >= BAT_PASS_S:
            return []
        x0, x1, y0, y1 = self._lane
        bw, bh = art.SIZES["bat"]
        f = k / BAT_PASS_S
        out = []
        for i in range(len(kinds)):
            fi = f * 1.4 - 0.2 * i  # they follow one another across
            if not 0.0 <= fi <= 1.0:
                continue
            room = (y1 - y0 + 1 - bh) / 2.0
            y = y0 + room + 0.8 * room * math.sin(2 * math.pi * 1.5 * fi + 1.9 * i)
            out.append(QtCore.QRect(round(x0 + (x1 - x0 - bw) * fi), round(y), bw, bh))
        return out

    def _dragon_at(self, now: float) -> float | None:
        if not self._dragon or self._dragon_t0 is None:
            return None
        return dragon.progress(now - self._dragon_t0)

    def dirty_region(self, now: float | None = None) -> QtGui.QRegion:
        """What moved since the last call (the old places and the new), for the festive clock; never the 3D view."""
        if now is None:
            now = _clock().time()
        new = QtGui.QRegion()
        if motion.enabled():
            for k, r in self._items:
                if k in art.MOVING:
                    new += QtGui.QRegion(r)
            for r in self.flyer_rects(now):
                new += QtGui.QRegion(r.adjusted(-1, -1, 1, 1))
            at = self._dragon_at(now)
            if at is not None:
                new += QtGui.QRegion(dragon.box(QtCore.QRectF(self.rect()), at).toAlignedRect())
        region = (new + self._last) & QtGui.QRegion(self.rect())
        self._last = new
        return region

    def relayout_soon(self) -> None:
        """Place everything again once the bars' queued shows, deletes and layouts have run (one pass however often
        asked): a rebuilt bar shows its new controls a moment later, while the band itself stays put."""
        if not self._queued:
            self._queued = True
            QtCore.QTimer.singleShot(0, self, self._relayout_later)

    # ------------------------------------------------------------------ drawing
    def _relayout_later(self) -> None:
        if self._queued:
            self.relayout()

    def paintEvent(self, e):
        # a bar changed size by itself, or laid its controls out again later (they repaint under the stage, so it
        # paints too): the band can stay put while the controls move
        if self.band() != self.geometry() or self._controls(self.pos()) != self._placed_for:
            self.relayout_soon()
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            bubble = getattr(self.parentWidget(), "_khubaib_bubble", None)  # his speech bubble stays on top of all
            if bubble is not None and bubble.isVisible():
                at = QtCore.QRect(bubble.mapTo(self.parentWidget(), QtCore.QPoint(0, 0)) - self.pos(), bubble.size())
                if at.intersects(self.rect()):
                    p.setClipRegion(QtGui.QRegion(self.rect()) - QtGui.QRegion(at))
            moving = motion.enabled()
            now = _clock().time() if moving else 0.0
            for i, (k, r) in enumerate(self._items):
                art.paint(p, k, QtCore.QRectF(r), now + 0.9 * i if moving else 0.0)
            if moving:
                for i, r in enumerate(self.flyer_rects(now)):
                    art.paint(p, "bat", QtCore.QRectF(r), now + 0.3 * i)
                at = self._dragon_at(now)
                if at is not None:
                    dragon.paint_dragon(p, QtCore.QRectF(self.rect()), at, now)
        finally:
            p.end()


class GroundProps(QtWidgets.QWidget):
    """The festival's props standing side by side in the status row (oranges and a red packet, pelita lamps ...)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("FestiveProps")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._kinds: tuple = ()
        self.setFixedHeight(PROP_HEIGHT)
        self.hide()

    def set_decor(self, decor: str) -> None:
        """Show the props of *decor* (hidden when it has none)."""
        self._kinds = GROUND.get(decor, ())
        self.setFixedWidth(max(1, self._width()))
        self.updateGeometry()
        self.setVisible(bool(self._kinds))
        self.update()

    def moving(self) -> bool:
        return any(k in art.MOVING for k in self._kinds)

    def _width(self) -> int:
        if not self._kinds:
            return 0
        return sum(art.SIZES[k][0] for k in self._kinds) + PROP_GAP * (len(self._kinds) - 1)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(self._width(), PROP_HEIGHT)

    def minimumSizeHint(self) -> QtCore.QSize:
        return self.sizeHint()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            moving = motion.enabled()
            t = _clock().time() if moving else 0.0
            x = 0
            for i, k in enumerate(self._kinds):
                w = art.SIZES[k][0]
                art.paint(p, k, QtCore.QRectF(x, 0, w, PROP_HEIGHT), t + 0.7 * i if moving else 0.0)
                x += w + PROP_GAP
        finally:
            p.end()
