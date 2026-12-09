"""The festive extras stay light: a tick repaints only where the snow or petals moved, they stand still between ticks, the
lights repaint only their own strip, a snow cap is drawn once per place and size, and Balanced graphics keep the
festive things still (only High moves them)."""
import time
from dataclasses import replace

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui import appearance as ap, festive, graphics, theme


def _area(region: QtGui.QRegion) -> int:
    return sum(r.width() * r.height() for r in region)


def _christmas(monkeypatch):
    c = festive.clock()
    monkeypatch.setattr(c, "_active", lambda: True)
    theme.set_active(ap.preset("christmas"))
    return c


def _drawn(win, pointer="clock"):
    """The pixels (window coordinates) where the falling things are drawn at the clock's frame."""
    img = QtGui.QImage(win.width(), win.height(), QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QtGui.QPainter(img)
    festive.paint_falling(p, win.rect(), QtCore.QPoint(0, 0), win.size(),
                          festive.pointer_in(win) if pointer == "clock" else pointer)
    p.end()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), 3]
    ys, xs = np.nonzero(a)
    return list(zip(xs.tolist(), ys.tolist()))


def _falling_theme(falling):
    if falling == "snow":
        return ap.preset("christmas")
    return replace(ap.preset("light"), **{falling: True})


@pytest.mark.parametrize("falling", festive.FALLING)
def test_a_tick_repaints_just_where_things_were_and_are_drawn(qapp, monkeypatch, falling):
    """It was the whole window, 20 times a second. Whatever the painters draw (wind, gusts, a flurry, the pointer's
    push), last frame and this one, lies inside what the tick repaints."""
    c = _christmas(monkeypatch)
    theme.set_active(_falling_theme(falling))
    w = QtWidgets.QWidget()
    w.resize(900, 700)
    w.show()
    qapp.processEvents()

    def on_something_falling():  # the pointer on whatever falls nearest the middle, so it pushes something each frame
        x, y = min(_drawn(w, None), key=lambda q: (q[0] - 450) ** 2 + (q[1] - 350) ** 2)
        return w.mapToGlobal(QtCore.QPoint(x, y))

    monkeypatch.setattr(festive, "_cursor_pos", on_something_falling)
    asked = []
    monkeypatch.setattr(w, "update", lambda *a: asked.append(a))
    try:
        c.register(w, needs=festive.FALLING)
        c.sync()
        festive.flurry(c.time())
        c._tick()
        before = _drawn(w)
        time.sleep(0.06)
        c._tick()
        region = asked[-1][0]
        assert 0 < _area(region) < 0.3 * 900 * 700, _area(region)
        now = _drawn(w)
        assert before and now and set(now) != set(_drawn(w, None))  # the pointer did push something aside
        for x, y in before + now:
            assert region.contains(QtCore.QPoint(x, y)), (x, y)
    finally:
        c.unregister(w)
        theme.set_active(ap.preset("light"))
        c.sync()


def test_a_card_repaints_what_falls_over_it_where_the_window_shows_it(qapp, monkeypatch):
    c = _christmas(monkeypatch)
    win = QtWidgets.QWidget()
    win.resize(900, 700)
    card = QtWidgets.QWidget(win)
    card.setGeometry(600, 100, 250, 400)
    win.show()
    qapp.processEvents()
    asked = []
    monkeypatch.setattr(card, "update", lambda *a: asked.append(a))
    try:
        c.register(win, needs=festive.FALLING)
        c.register(card, needs=festive.FALLING)
        c.sync()
        c._tick()
        before = _drawn(win)
        time.sleep(0.06)
        c._tick()
        region = asked[-1][0]
        assert QtGui.QRegion(card.rect()).contains(region.boundingRect())
        over = [(x, y) for x, y in before + _drawn(win) if card.geometry().contains(QtCore.QPoint(x, y))]
        assert over
        for x, y in over:
            assert region.contains(QtCore.QPoint(x - 600, y - 100)), (x, y)
    finally:
        c.unregister(card)
        c.unregister(win)
        theme.set_active(ap.preset("light"))
        c.sync()


def test_the_snow_stands_still_between_ticks(qapp, monkeypatch):
    """Every widget painted for one tick shows the same flakes, and with the clock stopped the snow does not jump each
    time something repaints (it used to: half a flake here, the other half a few pixels on)."""
    _christmas(monkeypatch)
    w = QtWidgets.QWidget()
    w.resize(400, 300)

    def shot():
        img = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QtGui.QPainter(img)
        festive.paint_window(w, p)
        p.end()
        return img

    try:
        first = shot()
        time.sleep(0.1)
        assert shot() == first
        blank = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32_Premultiplied)
        blank.fill(0)
        assert first != blank
    finally:
        theme.set_active(ap.preset("light"))


def test_the_lights_repaint_their_strip_not_the_whole_bar(qapp, monkeypatch):
    from test_ui_festive import _fake_window

    c = _christmas(monkeypatch)
    win = _fake_window(qapp)
    try:
        festive.retheme(win)
        strip = next(w for w in win.top_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "lights")
        bar, lit = [], []
        monkeypatch.setattr(win.top_bar, "update", lambda *a: bar.append(a))
        monkeypatch.setattr(strip, "update", lambda *a: lit.append(a))
        for _ in range(3):
            c._tick()
        assert bar == [] and len(lit) == 3  # every button on the bar repainted 20 times a second for the bulbs
    finally:
        theme.set_active(ap.preset("light"))
        festive.retheme(win)
        win.close()


def test_a_snow_cap_is_drawn_once_per_place_and_size(qapp, monkeypatch):
    calls = []
    real = festive._draw_snow_cap
    monkeypatch.setattr(festive, "_draw_snow_cap", lambda *a: (calls.append(1), real(*a))[1])
    festive._cap_cache.clear()

    def shot(width, draw=festive.paint_snow_cap):
        img = QtGui.QImage(width + 20, 40, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QtGui.QPainter(img)
        draw(p, QtCore.QRectF(10.5, 6.0, width, 80), 12.0)
        p.end()
        a = img.convertToFormat(QtGui.QImage.Format_ARGB32)
        return np.frombuffer(a.constBits(), np.uint8).reshape(a.height(), a.bytesPerLine() // 4, 4).astype(int)

    first = shot(300)
    for _ in range(3):
        assert np.array_equal(shot(300), first)
    assert len(calls) == 1 and first[..., 3].max() > 200
    assert np.abs(shot(300, real) - first).max() <= 2  # the same cap as drawn straight onto the card
    shot(320)
    assert len(calls) == 2  # a new width is drawn anew


def test_balanced_graphics_keep_the_festive_things_still():
    """Moving snow and lights kept a core busy on built-in graphics: only High moves them."""
    assert graphics.PROFILES["high"].animations
    assert not graphics.PROFILES["balanced"].animations and not graphics.PROFILES["low"].animations


def test_the_lights_wire_is_drawn_once_per_width(qapp, monkeypatch):
    """The wire is one long curve across the whole bar (about 7 ms to draw): drawn once per width, the bulbs on it each
    frame."""
    calls = []
    real = festive._draw_wire
    monkeypatch.setattr(festive, "_draw_wire", lambda *a: (calls.append(1), real(*a))[1])
    host = QtWidgets.QWidget()
    host.resize(400, 40)
    strip = festive.LightsStrip(host)
    strip.setGeometry(0, 30, 400, festive.LightsStrip.HEIGHT)
    for _ in range(3):
        strip.grab()
    assert len(calls) == 1
    strip.resize(500, festive.LightsStrip.HEIGHT)
    strip.grab()
    assert len(calls) == 2


def test_a_restarted_clock_repaints_its_widgets_whole_once(qapp, monkeypatch):
    """Flakes still on screen from before a pause are wiped: after that, ticks repaint only where things moved since
    the frame before."""
    c = _christmas(monkeypatch)
    w = QtWidgets.QWidget()
    w.resize(300, 200)
    w.show()
    qapp.processEvents()
    asked = []
    monkeypatch.setattr(w, "update", lambda *a: asked.append(a))
    try:
        c.register(w, needs=festive.FALLING)
        c.sync()
        assert c.running() and asked == [()]
        c._tick()
        assert len(asked) == 2 and isinstance(asked[1][0], QtGui.QRegion)
    finally:
        c.unregister(w)
        theme.set_active(ap.preset("light"))
        c.sync()
