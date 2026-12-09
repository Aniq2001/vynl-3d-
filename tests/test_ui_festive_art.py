"""The festive decorations, drawn in code in the character sheet's flat style."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui

from postterra_sketchmapper.ui import festive_art as art


def _rgba(img: QtGui.QImage) -> np.ndarray:
    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
    # copied: the converted image is freed when this returns, and a view of its bits would read freed memory
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[
        :, :img.width()].copy()


@pytest.mark.parametrize("kind", art.KINDS)
def test_each_decoration_paints_inside_its_box(qapp, kind):
    img = QtGui.QImage(300, 200, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    w, h = art.SIZES[kind]
    p = QtGui.QPainter(img)
    art.paint(p, kind, QtCore.QRectF(100, 60, w, h), 1.3)
    p.end()
    a = _rgba(img)[..., 3]
    inside = np.zeros_like(a, bool)
    inside[59:60 + h + 1, 99:100 + w + 1] = True  # one pixel of soft edge allowed
    assert a[~inside].max() == 0
    assert (a[inside] > 0).mean() > 0.12


@pytest.mark.parametrize("kind", sorted(art.MOVING))
def test_moving_decorations_move(qapp, kind):
    size = QtCore.QSize(*art.SIZES[kind])
    assert not np.array_equal(_rgba(art.picture(kind, size, 1.0, 0.0)), _rgba(art.picture(kind, size, 1.0, 0.7)))


def test_sharp_on_a_200_percent_screen(qapp):
    one = art.picture("lantern", QtCore.QSize(30, 52), 1.0)
    two = art.picture("lantern", QtCore.QSize(30, 52), 2.0)
    assert (two.width(), two.height(), two.devicePixelRatio()) == (60, 104, 2.0)
    f1, f2 = ((_rgba(i)[..., 3] > 0).mean() for i in (one, two))
    assert abs(f1 - f2) < 0.05  # the same lantern, drawn at twice the pixels (not a blank or tiny one)


def test_colours_follow_the_sheet(qapp):
    def mostly(kind, test):
        px = _rgba(art.picture(kind, QtCore.QSize(*art.SIZES[kind]), 2.0)).reshape(-1, 4).astype(int)
        px = px[px[:, 3] > 200]
        return np.mean([test(r, g, b) for r, g, b, _a in px]) > 0.4

    assert mostly("lantern", lambda r, g, b: r > g + 80 and r > b + 80)  # red
    assert mostly("ketupat", lambda r, g, b: g > r + 20 and g > b + 20)  # green
    assert mostly("jack", lambda r, g, b: r > 180 and 80 < g < 170 and b < 80)  # pumpkin orange
    assert mostly("jack_lantern", lambda r, g, b: r > 180 and 80 < g < 170 and b < 80)  # hanging pumpkin


def test_halloween_has_a_hanging_jack_o_lantern(qapp):
    assert "jack_lantern" in art.KINDS and "jack_lantern" in art.MOVING and art.SIZES["jack_lantern"] == (40, 64)


def test_sakura_is_pink(qapp):
    assert {"blossom_branch", "sakura_tree"} <= set(art.KINDS) and "blossom_branch" in art.MOVING
    for kind in ("blossom_branch", "sakura_tree"):
        px = _rgba(art.picture(kind, QtCore.QSize(*art.SIZES[kind]), 2.0)).reshape(-1, 4).astype(int)
        px = px[px[:, 3] > 200]
        pink = np.mean([r > 200 and r > g + 30 and b > g for r, g, b, _a in px])
        assert pink > 0.45, (kind, pink)  # mostly blossom; the rest is the brown branch or trunk


def test_autumn_is_warm(qapp):
    assert {"maple_branch", "maple_tree"} <= set(art.KINDS) and {"maple_branch", "maple_tree"} <= art.MOVING
    for kind in ("maple_branch", "maple_tree"):
        px = _rgba(art.picture(kind, QtCore.QSize(*art.SIZES[kind]), 2.0)).reshape(-1, 4).astype(int)
        px = px[px[:, 3] > 200]
        warm = np.mean([r > 150 and r > b + 60 for r, g, b, _a in px])
        assert warm > 0.45, (kind, warm)  # mostly autumn leaves; the rest is the branch or trunk


def test_swing_tilts_a_hanging_item(qapp):
    def drawn(swing):
        img = QtGui.QImage(200, 200, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QtGui.QPainter(img)
        try:
            art.paint(p, "lantern", QtCore.QRectF(70, 20, 60, 104), 0.0, swing=swing)
        finally:
            p.end()
        return _rgba(img)
    still, tilted = drawn(0.0), drawn(12.0)
    assert (still != tilted).any()
    reach = art.reach("lantern", QtCore.QRectF(70, 20, 60, 104), 12.0)
    ys, xs = np.nonzero(tilted[:, :, 3] > 0)
    assert reach.contains(QtCore.QRectF(xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()))
    assert reach.width() > 60  # the swing needs room beside the item


@pytest.mark.parametrize("kind", ("lantern", "jack_lantern", "pelita", "jack"))
def test_glow_lights_up_round_the_lamps(qapp, kind):
    def covered(glow):
        img = QtGui.QImage(240, 240, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QtGui.QPainter(img)
        try:
            w0, h0 = art.SIZES[kind]
            art.paint(p, kind, QtCore.QRectF(20, 20, w0 * 3, h0 * 3), 0.0, glow=glow)
        finally:
            p.end()
        return int((_rgba(img)[..., 3] > 0).sum())
    assert kind in art.GLOWS and covered(True) > covered(False) * 1.1
