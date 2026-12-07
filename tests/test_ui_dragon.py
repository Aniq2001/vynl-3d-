"""The Chinese New Year dragon: the user's wave, the flight's timing, a body that snakes behind its head."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui

from postterra_sketchmapper.ui import dragon


def test_flight_timing():
    assert dragon.progress(0.0) == 0.0 and dragon.progress(2.5) == pytest.approx(0.5)
    assert dragon.progress(5.5) is None and dragon.progress(14.9) is None and dragon.progress(-1.0) is None
    assert dragon.progress(15.0) == 0.0 and dragon.progress(17.5) == pytest.approx(0.5)


def test_wave_fills_the_band():
    r = QtCore.QRectF(100, 0, 1600, 160)
    pts = [dragon.wave_point(s, r) for s in np.linspace(0, 1, 50)]
    assert all(r.adjusted(-1, -1, 1, 1).contains(p) for p in pts)
    assert pts[0].x() < 100 + 0.1 * 1600 and pts[-1].x() > 100 + 0.85 * 1600


def test_body_snakes_behind_the_head():
    r = QtCore.QRectF(0, 0, 1600, 160)
    segs = dragon.body(0.5, r)
    assert len(segs) == dragon.N_SEG
    xs = [s[0] for s in segs]
    assert xs == sorted(xs, reverse=True)  # head first, the tail behind it to the left
    gaps = np.hypot(np.diff(xs), np.diff([s[1] for s in segs]))
    assert np.ptp(gaps) < 0.35 * gaps.mean()
    assert gaps.sum() == pytest.approx(dragon.length_for(r), rel=0.15)


def test_dragon_paints_red_and_gold_only_inside_the_band(qapp):
    img = QtGui.QImage(1700, 260, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    band = QtCore.QRectF(50, 40, 1600, 160)
    p = QtGui.QPainter(img)
    box = dragon.paint_dragon(p, band, 0.5, 1.0)
    p.end()
    rgba = img.convertToFormat(QtGui.QImage.Format_RGBA8888)  # kept alive while its bits are read
    px = np.frombuffer(rgba.constBits(), np.uint8).reshape(260, 1700, 4).astype(int)
    drawn = px[..., 3] > 0
    ys, xs = np.nonzero(drawn)
    assert band.contains(QtCore.QPointF(xs.min(), ys.min())) and band.contains(QtCore.QPointF(xs.max(), ys.max()))
    assert box.adjusted(-1, -1, 1, 1).contains(QtCore.QRectF(xs.min(), ys.min(), np.ptp(xs), np.ptp(ys)))
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    assert ((r > 170) & (g < 80) & (b < 80) & drawn).sum() > 500  # red body
    assert ((r > 190) & (g > 140) & (b < 90) & drawn).sum() > 50  # gold belly and mane
