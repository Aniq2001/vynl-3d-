"""The festive stage: lanterns, a ketupat or jack-o'-lanterns hanging in the free space of the top band, Halloween bats
flying through it and the Chinese New Year dragon flying over it; and the ground props standing in the status row.

The band runs from the 3D view's left edge to its right edge, and from the top bar's top down to just above the 3D view
(the top bar alone in Present). Nothing here ever covers a control or reaches the 3D view, and
:meth:`FestiveStage.dirty_region` gives the festive clock only what moved.

They can be played with (while animations are on): the pointer over a hanging item or a prop sets it swinging, and a
click on one sets off the festival's small effect (:data:`BURST_STYLE`; :func:`.festive.celebrate` for the props).
Only an item's own box takes a click: the stage itself lets every click through, and its event filters on the bars'
containers stop a press only when it lands on an item, which never sits on a control.
"""
from __future__ import annotations

import math
import random

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import dragon, motion
from . import festive_art as art
from . import theme as th

HANGING = {"cny": ("lantern", "lantern"), "raya": ("ketupat_small", "ketupat_big", "ketupat"), "halloween": ("jack_lantern", "jack_lantern"),
           "sakura": ("blossom_branch", "blossom_branch"), "autumn": ("maple_branch", "maple_branch"),
           "gawai": ("tassel", "tassel", "tassel")}
FLYERS = {"halloween": ("bat", "bat", "bat"), "gawai": ("hornbill",)}
WAVE = {"bat": 0.8, "hornbill": 0.3}  # how far up and down a flyer weaves (of the room it has)
GROUND = {"cny": ("oranges", "red_packet"), "raya": ("pelita", "pelita"), "gawai": ("rice", "sape", "tajau"),
          "halloween": ("jack", "jack"), "christmas": ("tree", "gifts"), "sakura": ("sakura_tree",),
          "autumn": ("maple_tree",)}
BAT_PASS_S = 6.0
BAT_EVERY_S = 20.0
INTO_TOP = 14  # hanging items start this far above the top bar's bottom (with the rows showing)
BOTTOM_GAP = 2  # ... and end at least this far above the band's bottom
CLEAR = 3  # pixels kept clear around every control
PROP_HEIGHT = 22  # the room the (hidden) props keep in the status row, as they always did ...
PROP_TALL = 28  # ... and their height while a festive theme shows them: fixed, so the row never creeps taller
PROP_GAP = 4
PROP_MARGIN = 4  # room at both ends of the props for their wobble
SWING_DEG, SWING_S, SWING_PERIOD = 12.0, 2.4, 1.1  # a poked item swings this far, settling over SWING_S
EFFECT_S = 1.4  # how long a burst lasts
TWIRL_S = 1.6  # a clicked ketupat spins round twice on its string, slowing, over this long
BURST_STYLE = {"cny": "sparks", "raya": "sparkles", "gawai": "sparkles", "halloween": "glow", "christmas": "sparkles",
               "sakura": "petals", "autumn": "leaves"}
_BURST = {  # style: particles, speed range (px/s), size range, reach (px)
    "sparks": (18, (45.0, 95.0), (1.4, 2.4), 80), "sparkles": (14, (14.0, 44.0), (3.0, 5.4), 56),
    "glow": (8, (10.0, 30.0), (1.2, 2.0), 54), "petals": (9, (25.0, 60.0), (7.0, 10.0), 84),
    "leaves": (8, (25.0, 60.0), (9.0, 13.0), 84), "fireworks": (26, (55.0, 110.0), (1.4, 2.6), 96),
}
SPARK_TONES = ("#ffd166", "#f4a261", "#e63946", "#fff1c1")
SPARKLE_TONES = ("#ffd166", "#fff6d5", "#f2c94c")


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


def _fx():
    from . import festive

    return festive


def _clock():
    return _fx().clock()


def _dark() -> bool:
    """The window's backdrop is dark: the lamps glow."""
    return th.qcolor(th.palette()["backdrop"]).lightness() <= 128


def swing_angle(dt: float, direction: float, amount: float = SWING_DEG) -> float:
    """How far (degrees) an item poked *dt* seconds ago towards *direction* (+1 right, -1 left) has swung: out and
    back, settling to nothing by :data:`SWING_S`."""
    if dt <= 0.0 or dt >= SWING_S:
        return 0.0
    return amount * direction * math.exp(-1.7 * dt) * math.sin(2.0 * math.pi * dt / SWING_PERIOD)


def make_burst(style: str, centre: QtCore.QPointF, now: float, scale: float = 1.0) -> tuple:
    """A burst of *style* (:data:`_BURST`) from *centre* starting at clock time *now*: (style, centre, start,
    particles, scale); *scale* < 1 for a small one."""
    n, (v0, v1), (s0, s1), _r = _BURST[style]
    rng = random.Random(hash((style, round(now, 3), round(centre.x()), round(centre.y()))))
    parts = []
    for i in range(n):
        if style in ("petals", "leaves"):  # mostly sideways, both ways
            a = rng.uniform(-0.8, 0.5) + (0.0 if i % 2 else math.pi)
        elif style == "fireworks":
            a = math.tau * (i + rng.random() * 0.4) / n  # a ring
        else:
            a = rng.random() * math.tau
        parts.append((a, rng.uniform(v0, v1), rng.uniform(s0, s1), i, rng.uniform(-260.0, 260.0)))
    return style, QtCore.QPointF(centre), float(now), parts, float(scale)


def burst_rect(b: tuple) -> QtCore.QRect:
    """All a burst can cover."""
    style, c, _t0, _parts, scale = b
    r = _BURST[style][3] * scale
    return QtCore.QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r).toAlignedRect()


def paint_burst(p: QtGui.QPainter, b: tuple, now: float) -> None:
    """Draw burst *b* at clock time *now* (nothing once it is over)."""
    style, c, t0, parts, scale = b
    dt = now - t0
    if not 0.0 <= dt < EFFECT_S:
        return
    f = dt / EFFECT_S
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    if style == "glow":  # a warm glow swelling and fading, embers rising
        g = QtGui.QRadialGradient(c, (14.0 + 38.0 * f) * scale)
        g.setColorAt(0.0, QtGui.QColor(255, 170, 60, int(170 * (1 - f))))
        g.setColorAt(1.0, QtGui.QColor(255, 120, 20, 0))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QBrush(g))
        p.drawEllipse(c, (14.0 + 38.0 * f) * scale, (14.0 + 38.0 * f) * scale)
    for a, v, size, i, spin in parts:
        if style in ("sparks", "fireworks"):
            def at(d):
                return QtCore.QPointF(c.x() + math.cos(a) * v * d * (1 - 0.3 * d) * scale,
                                      c.y() + (math.sin(a) * v * d * (1 - 0.3 * d) + 35.0 * d * d) * scale)
            col = QtGui.QColor(SPARK_TONES[i % len(SPARK_TONES)])
            col.setAlpha(int(255 * (1 - f) ** 1.3))
            pen = QtGui.QPen(col, size * scale)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            p.setPen(pen)
            p.drawLine(at(max(0.0, dt - 0.07)), at(dt))
        elif style == "sparkles":
            q = QtCore.QPointF(c.x() + math.cos(a) * v * dt * scale, c.y() + math.sin(a) * v * dt * scale)
            r = size * scale * (0.55 + 0.45 * math.sin(dt * 14.0 + i))
            col = QtGui.QColor(SPARKLE_TONES[i % len(SPARKLE_TONES)])
            col.setAlpha(int(255 * math.sin(math.pi * f)))
            star = QtGui.QPolygonF([QtCore.QPointF(q.x(), q.y() - r), QtCore.QPointF(q.x() + 0.28 * r, q.y() - 0.28 * r),
                                    QtCore.QPointF(q.x() + r, q.y()), QtCore.QPointF(q.x() + 0.28 * r, q.y() + 0.28 * r),
                                    QtCore.QPointF(q.x(), q.y() + r), QtCore.QPointF(q.x() - 0.28 * r, q.y() + 0.28 * r),
                                    QtCore.QPointF(q.x() - r, q.y()), QtCore.QPointF(q.x() - 0.28 * r, q.y() - 0.28 * r)])
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(col)
            p.drawPolygon(star)
        elif style == "glow":
            q = QtCore.QPointF(c.x() + math.cos(a) * v * dt * 0.6 * scale, c.y() - v * dt * scale)
            col = QtGui.QColor("#ffb347")
            col.setAlpha(int(230 * (1 - f)))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(q, size * scale, size * scale)
        else:  # petals or leaves, thrown out sideways and fluttering down
            fx = _fx()
            shape, tones = (fx._petal_shape(), fx.PETAL_TONES) if style == "petals" else (fx._leaf_shape(),
                                                                                          fx.LEAF_TONES)
            q = QtCore.QPointF(c.x() + math.cos(a) * v * dt * scale,
                               c.y() + (math.sin(a) * v * dt * 0.5 + 26.0 * dt * dt) * scale)
            col = QtGui.QColor(tones[i % len(tones)])
            col.setAlpha(int(235 * (1 - f) ** 0.8))
            p.save()
            p.translate(q)
            p.rotate(spin * dt)
            p.scale(0.5 * size * scale * (0.5 + 0.5 * abs(math.cos(dt * 5 + i))), 0.5 * size * scale)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(col)
            p.drawPath(shape)
            p.restore()
    p.restore()


def swing_room(height: int) -> int:
    """Pixels kept free beside a hanging item *height* tall, for its swing."""
    return int(math.ceil(0.1 * height)) + 1


class FestiveStage(QtWidgets.QWidget):
    """The click-through layer over the top band of the main window *host*: *top* is the top bar, *rows* the bars under
    it, *view* the 3D view (see the module text)."""

    def __init__(self, host: QtWidgets.QWidget, top: QtWidgets.QWidget, rows, view: QtWidgets.QWidget):
        super().__init__(host)
        self.setObjectName("FestiveStage")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._top, self._view = top, view
        self._rows_src = rows if callable(rows) else tuple(rows)  # a callable: the bars that are rows now
        self._decor = ""
        self._dragon = False
        self._dragon_t0: float | None = None  # clock time the dragon's passes started (None: never)
        self._items: list[tuple[str, QtCore.QRect]] = []
        self._lane: tuple[int, int, int, int] | None = None  # the bats' (x0, x1, y0, y1), stage coordinates
        self._last = QtGui.QRegion()
        self._queued = False
        self._placed_for: list[QtCore.QRect] = []  # the controls (stage coordinates) the items were placed around
        self._pokes: dict[int, tuple[float, float]] = {}  # item -> (when, direction) it was last set swinging
        self._twirls: dict[int, float] = {}  # item -> when it was set spinning on its string
        self._hovered: set[int] = set()  # the items under the pointer at the last frame
        self._bursts: list[tuple] = []  # see make_burst
        self._bats_t0: float | None = None  # clock time the bats were let out by a click (None: their own round)
        self._watched: list = []  # the bars' containers whose presses are checked for a click on an item
        self._took = False  # a press on an item was taken: its release is taken too

    # ------------------------------------------------------------------ geometry
    @property
    def _rows(self) -> tuple:
        """The rows of bars between the top bar and the 3D view (bars move between edges: asked each time)."""
        src = self._rows_src
        return tuple(src()) if callable(src) else src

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
                pads = [swing_room(h) for _k, _w, h in sizes]  # room beside each for its swing
                xs = place([w + 2 * d for (_k, w, _h), d in zip(sizes, pads)], spans)
                self._items = [(k, QtCore.QRect(x + d, y0, w, h)) for (k, w, h), x, d in zip(sizes, xs, pads)]
        self._lane = None
        if FLYERS.get(self._decor) and band.width() > 0:
            y0 = top_bottom + 1 if rows and top_bottom + 1 < band.height() else 0
            y1 = band.height() - 1
            spans = free_spans(0, band.width(), self._blocked(controls, y0, y1))
            if spans:
                x0, x1 = max(spans, key=lambda s: s[1] - s[0])
                bw = max(art.SIZES[k][0] for k in FLYERS[self._decor])
                bh = max(art.SIZES[k][1] for k in FLYERS[self._decor])
                if x1 - x0 > bw and y1 - y0 + 1 >= bh:
                    self._lane = (x0, x1, y0, y1)
        self._watch()
        self.update()

    # ------------------------------------------------------------------ the theme
    def set_theme(self, t) -> None:
        decor = getattr(t, "decor", "") or ""
        if decor != self._decor:  # another festival: what the last one was doing stops
            self._pokes.clear()
            self._twirls.clear()
            self._bursts.clear()
            self._bats_t0 = None
        self._decor = decor
        self._dragon = bool(getattr(t, "dragon", False))
        self.relayout()

    def start_dragon(self, now: float) -> None:
        """The dragon's next pass starts at clock time *now*."""
        self._dragon_t0 = float(now)

    def items(self) -> list[tuple[str, QtCore.QRect]]:
        """The hanging items placed, in the stage's coordinates."""
        return list(self._items)

    def flyer_rects(self, now: float) -> list[QtCore.QRect]:
        """Where the flyers (bats, the hornbill) are at clock time *now* (see :meth:`flyers`)."""
        return [r for _k, r in self.flyers(now)]

    def flyers(self, now: float) -> list[tuple[str, QtCore.QRect]]:
        """The flyers out at clock time *now*, (kind, rect) each: across the widest free span of the rows' strip
        while ``now % BAT_EVERY_S < BAT_PASS_S`` or a pass let out by a click or the welcome runs; none otherwise."""
        kinds = FLYERS.get(self._decor, ())
        if not kinds or self._lane is None:
            return []
        if self._bats_t0 is not None and 0.0 <= now - self._bats_t0 < BAT_PASS_S:
            k = now - self._bats_t0  # let out by a click
        else:
            k = now % BAT_EVERY_S
            if k >= BAT_PASS_S:
                return []
        x0, x1, y0, y1 = self._lane
        f = k / BAT_PASS_S
        out = []
        for i, kind in enumerate(kinds):
            bw, bh = art.SIZES[kind]
            fi = f * 1.4 - 0.2 * i  # they follow one another across
            if not 0.0 <= fi <= 1.0:
                continue
            room = (y1 - y0 + 1 - bh) / 2.0
            y = y0 + room + WAVE.get(kind, 0.8) * room * math.sin(2 * math.pi * 1.5 * fi + 1.9 * i)
            out.append((kind, QtCore.QRect(round(x0 + (x1 - x0 - bw) * fi), round(y), bw, bh)))
        return out

    def _dragon_at(self, now: float) -> float | None:
        if not self._dragon or self._dragon_t0 is None:
            return None
        return dragon.progress(now - self._dragon_t0)

    def dirty_region(self, now: float | None = None) -> QtGui.QRegion:
        """What moved since the last call (the old places and the new), for the festive clock; never the 3D view."""
        if now is None:
            now = _clock().time()
            self._follow_pointer(now)
        self._bursts = [b for b in self._bursts if now - b[2] < EFFECT_S]
        new = self.effects_region(now)
        for i, (k, r) in enumerate(self._items):
            if (k in art.MOVING and motion.enabled()) or self.swing_at(i, now) or self.twirl_at(i, now) != 1.0:
                new += QtGui.QRegion(art.reach(k, QtCore.QRectF(r), SWING_DEG).toAlignedRect())
        if motion.enabled():
            for r in self.flyer_rects(now):
                new += QtGui.QRegion(r.adjusted(-1, -1, 1, 1))
            at = self._dragon_at(now)
            if at is not None:
                new += QtGui.QRegion(dragon.box(QtCore.QRectF(self.rect()), at).toAlignedRect())
        region = (new + self._last) & QtGui.QRegion(self.rect())
        self._last = new
        return region

    # ------------------------------------------------------------------ play
    def _free(self) -> QtGui.QRegion:
        """The stage less its controls (padded): where effects may draw."""
        region = QtGui.QRegion(self.rect())
        for c in self._placed_for:
            region -= QtGui.QRegion(c.adjusted(-CLEAR, -CLEAR, CLEAR, CLEAR))
        return region

    def swing_at(self, i: int, now: float) -> float:
        """The extra swing (degrees) of item *i* at clock time *now*."""
        got = self._pokes.get(i)
        return swing_angle(now - got[0], got[1]) if got else 0.0

    def twirl_at(self, i: int, now: float) -> float:
        """How much of item *i*'s width faces you at clock time *now* as it spins on its string: 1.0 when still."""
        t0 = self._twirls.get(i)
        if t0 is None or not 0.0 < now - t0 < TWIRL_S:
            return 1.0
        f = (now - t0) / TWIRL_S
        return math.cos(2.0 * math.tau * (1.0 - (1.0 - f) ** 2))  # two turns, slowing

    def twirl(self, i: int, now: float) -> None:
        """Set item *i* spinning on its string from clock time *now*, if it is a kind that can."""
        if 0 <= i < len(self._items) and self._items[i][0] in art.TWIRLS:
            self._twirls[i] = float(now)

    def poke(self, i: int, now: float, direction: float) -> None:
        self._pokes[i] = (float(now), 1.0 if direction >= 0 else -1.0)

    def _at(self, pos) -> int | None:
        return next((i for i, (_k, r) in enumerate(self._items) if r.contains(pos)), None)

    def hover(self, pos: QtCore.QPoint | None, now: float) -> None:
        """The pointer is at *pos* (stage coordinates; None: elsewhere): an item it has just come onto swings away from
        the side it came in by."""
        if pos is None or not _fx().reacts():
            self._hovered = set()
            return
        under = {i for i, (_k, r) in enumerate(self._items) if r.contains(pos)}
        for i in under - self._hovered:
            self.poke(i, now, 1.0 if pos.x() < self._items[i][1].center().x() else -1.0)
        self._hovered = under

    def _follow_pointer(self, now: float) -> None:
        g = _clock().pointer()
        if g is None or not self.isVisible():
            self.hover(None, now)
            return
        pos = self.mapFromGlobal(g)
        if self._at(pos) is not None:  # only the window in front, not a dialog over it, counts
            under = QtWidgets.QApplication.widgetAt(g)
            if under is None or under.window() is not self.window():
                pos = None
        self.hover(pos, now)

    def burst(self, style: str, centre: QtCore.QPointF, now: float, scale: float = 1.0) -> None:
        self._bursts.append(make_burst(style, centre, now, scale))

    def bursts(self) -> list[tuple]:
        return list(self._bursts)

    def effects_region(self, now: float) -> QtGui.QRegion:
        """What the bursts still going at *now* cover, never a control."""
        region = QtGui.QRegion()
        for b in self._bursts:
            if 0.0 <= now - b[2] < EFFECT_S:
                region += QtGui.QRegion(burst_rect(b))
        return region & self._free() if not region.isEmpty() else region

    def _effect(self, i: int, now: float, direction: float) -> None:
        k, r = self._items[i]
        self.burst(BURST_STYLE.get(self._decor, "sparkles"), QtCore.QPointF(r.center().x(), r.top() + 0.55 * r.height()),
                   now)
        self._let_flyers_out(now)
        if self._decor in ("sakura", "autumn"):
            _fx().gust(now, direction)
        if self._decor == "gawai":  # a gleam along the beadwork
            fx = _fx()
            for b in self._top.findChildren(fx.BeadStrip, options=Qt.FindDirectChildrenOnly):
                if fx._alive(b) and not b.isHidden():
                    b.shimmer(now)

    def _let_flyers_out(self, now: float) -> None:
        """The bats or the hornbill set off across now, unless they are already on their way (they fly on)."""
        if FLYERS.get(self._decor) and not self.flyers(now):
            self._bats_t0 = float(now)

    def click_at(self, pos: QtCore.QPoint, now: float | None = None) -> bool:
        """A click at *pos* (stage coordinates): True when it lands on an item, which then swings and sets off its
        festival's effect; False (nothing happens) anywhere else or while animations are off."""
        if not _fx().reacts():
            return False
        i = self._at(pos)
        if i is None:
            return False
        if now is None:
            now = _clock().time()
        direction = 1.0 if pos.x() < self._items[i][1].center().x() else -1.0
        self.poke(i, now, direction)
        self.twirl(i, now)
        self._effect(i, now, direction)
        _clock().sync()
        return True

    def celebrate(self, now: float, big: bool = False) -> None:
        """Every item swings and sets off its effect (a click on a prop, or the theme coming on)."""
        for i in range(len(self._items)):
            self.poke(i, now + 0.12 * i, -1.0 if i % 2 else 1.0)
            self.twirl(i, now + 0.12 * i)
            k, r = self._items[i]
            self.burst(BURST_STYLE.get(self._decor, "sparkles"),
                       QtCore.QPointF(r.center().x(), r.top() + 0.55 * r.height()), now + 0.12 * i)
        self._let_flyers_out(now)
        if big and self._decor == "cny":  # fireworks over the band's free space, one after another
            free = self._free()
            h = self.height()
            spots = [QtCore.QPoint(round(self.width() * f), round(h * 0.45)) for f in (0.18, 0.5, 0.82, 0.34, 0.66)]
            spots = [q for q in spots if free.contains(q)][:3]
            for j, q in enumerate(spots):
                self.burst("fireworks", QtCore.QPointF(q), now + 0.35 * j, min(1.0, max(0.4, h / 120.0)))

    def _watch(self) -> None:
        """Check presses on the top bar, the rows and their containers (never a control) for a click on an item."""
        from . import festive

        wanted = []
        for bar in (self._top, *self._rows):
            if not festive._alive(bar):
                continue
            wanted.append(bar)
            for w in bar.findChildren(QtWidgets.QWidget):
                if w.isWindow() or w.property("festive") or isinstance(w, WHOLE) or _inside_whole(w, bar):
                    continue
                if any(not k.isWindow() for k in w.findChildren(QtWidgets.QWidget, options=Qt.FindDirectChildrenOnly)):
                    wanted.append(w)  # a container: its own empty space can lie under an item
        if not self._items:
            wanted = []
        for w in self._watched:
            if w not in wanted and festive._alive(w):
                w.removeEventFilter(self)
        for w in wanted:
            if w not in self._watched:
                w.installEventFilter(self)
        self._watched = wanted

    def eventFilter(self, obj, ev) -> bool:
        t = ev.type()
        if t in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick):
            if ev.button() != Qt.LeftButton or not self.isVisible():
                return False
            if self.click_at(self.mapFromGlobal(ev.globalPosition().toPoint())):
                self._took = True
                ev.accept()
                return True
        elif t == QtCore.QEvent.MouseButtonRelease and self._took:
            self._took = False
            return True
        return False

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
            moving = _fx().reacts()  # animations on and graphics above Low: else all stands still
            clock_now = _clock().time()
            now = clock_now if moving else 0.0
            glow = _dark()
            for i, (k, r) in enumerate(self._items):
                art.paint(p, k, QtCore.QRectF(r), now + 0.9 * i if moving else 0.0, swing=self.swing_at(i, clock_now),
                          glow=glow, twirl=self.twirl_at(i, clock_now))
            if moving:
                for i, (kind, r) in enumerate(self.flyers(now)):
                    art.paint(p, kind, QtCore.QRectF(r), now + 0.3 * i, glow=glow)  # the hornbill: a pale rim
                at = self._dragon_at(now)
                if at is not None:
                    dragon.paint_dragon(p, QtCore.QRectF(self.rect()), at, now)
            if self._bursts:
                p.setClipRegion(self._free(), Qt.IntersectClip)  # effects never draw on a control
                for b in self._bursts:
                    paint_burst(p, b, clock_now)
        finally:
            p.end()


class GroundProps(QtWidgets.QWidget):
    """The festival's props standing side by side in the status row (oranges and a red packet, pelita lamps ...).
    The pointer over one sets it wobbling; a click on one sets off the festival's effects (:func:`.festive.celebrate`)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("FestiveProps")
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self._kinds: tuple = ()
        self._pokes: dict[int, tuple[float, float]] = {}
        self._hovered: int | None = None
        self._bursts: list[tuple] = []
        self._h = PROP_HEIGHT
        self.setFixedHeight(PROP_HEIGHT)
        self.hide()

    def set_decor(self, decor: str) -> None:
        """Show the props of *decor* (hidden when it has none)."""
        kinds = GROUND.get(decor, ())
        if kinds != self._kinds:
            self._pokes.clear()
            self._bursts.clear()
        self._kinds = kinds
        self._h = PROP_TALL if kinds else PROP_HEIGHT  # a status bar counts its hidden widgets' heights too
        self.setFixedHeight(self._h)
        self.setFixedWidth(max(1, self._width()))
        self.updateGeometry()
        self.setVisible(bool(self._kinds))
        self.update()

    def moving(self) -> bool:
        return any(k in art.MOVING for k in self._kinds)

    def _w(self, kind: str) -> int:
        return int(math.ceil(art.SIZES[kind][0] * self._h / PROP_HEIGHT))

    def _width(self) -> int:
        if not self._kinds:
            return 0
        return sum(self._w(k) for k in self._kinds) + PROP_GAP * (len(self._kinds) - 1) + 2 * PROP_MARGIN

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(self._width(), self._h)

    def minimumSizeHint(self) -> QtCore.QSize:
        return self.sizeHint()

    def prop_rects(self) -> list[tuple[str, QtCore.QRectF]]:
        """Each prop and where it stands."""
        out, x = [], PROP_MARGIN
        for k in self._kinds:
            w = self._w(k)
            out.append((k, QtCore.QRectF(x, 0, w, self._h)))
            x += w + PROP_GAP
        return out

    # ------------------------------------------------------------------ play
    def swing_at(self, i: int, now: float) -> float:
        got = self._pokes.get(i)
        return swing_angle(now - got[0], got[1], 0.7 * SWING_DEG) if got else 0.0

    def pluck_at(self, i: int, now: float) -> float:
        """How hard prop *i*'s strings ring at clock time *now* (a sape): 1 just after it is set wobbling, dying away
        to 0 as the wobble settles."""
        got = self._pokes.get(i)
        if not got or not 0.0 <= now - got[0] < SWING_S:
            return 0.0
        return math.exp(-1.5 * (now - got[0]))

    def _at(self, pos: QtCore.QPointF) -> int | None:
        return next((i for i, (_k, r) in enumerate(self.prop_rects()) if r.contains(pos)), None)

    def celebrate(self, now: float) -> None:
        """Every prop wobbles, with a little sparkle."""
        for i, (_k, r) in enumerate(self.prop_rects()):
            self._pokes[i] = (now + 0.1 * i, -1.0 if i % 2 else 1.0)
            self._bursts.append(make_burst("sparkles", QtCore.QPointF(r.center().x(), r.center().y() - 2), now + 0.1 * i,
                                           0.35))

    def busy(self, now: float) -> bool:
        """Something is still wobbling or sparkling."""
        return any(self.swing_at(i, now) for i in self._pokes) or any(now - b[2] < EFFECT_S for b in self._bursts)

    def mouseMoveEvent(self, e):
        fx = _fx()
        i = self._at(e.position()) if fx.reacts() else None
        if i is not None and i != self._hovered:
            r = self.prop_rects()[i][1]
            self._pokes[i] = (_clock().time(), 1.0 if e.position().x() < r.center().x() else -1.0)
            _clock().sync()
        self._hovered = i
        self.setCursor(Qt.PointingHandCursor if i is not None else Qt.ArrowCursor)
        e.ignore()

    def leaveEvent(self, e):
        self._hovered = None
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        fx = _fx()
        i = self._at(e.position()) if e.button() == Qt.LeftButton and fx.reacts() else None
        if i is None:
            e.ignore()
            return
        now = _clock().time()
        r = self.prop_rects()[i][1]
        self._pokes[i] = (now, 1.0 if e.position().x() < r.center().x() else -1.0)
        fx.celebrate(self.window(), now)
        e.accept()
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        try:
            moving = _fx().reacts()  # animations on and graphics above Low: else all stands still
            clock_now = _clock().time()
            t = clock_now if moving else 0.0
            glow = _dark()
            for i, (k, r) in enumerate(self.prop_rects()):
                art.paint(p, k, r, t + 0.7 * i if moving else 0.0, swing=self.swing_at(i, clock_now), glow=glow,
                          pluck=self.pluck_at(i, clock_now))
            self._bursts = [b for b in self._bursts if clock_now - b[2] < EFFECT_S]
            for b in self._bursts:
                paint_burst(p, b, clock_now)
        finally:
            p.end()
