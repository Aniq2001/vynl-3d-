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


def test_twirl_narrows_a_ketupat(qapp):
    def width(twirl):
        img = QtGui.QImage(120, 180, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QtGui.QPainter(img)
        try:
            art.paint(p, "ketupat_big", QtCore.QRectF(20, 10, 72, 150), 0.0, twirl=twirl)
        finally:
            p.end()
        cols = np.nonzero(_rgba(img)[..., 3].max(axis=0) > 0)[0]
        return cols.max() - cols.min()
    assert {"ketupat", "ketupat_small", "ketupat_big"} <= art.TWIRLS
    assert width(0.3) < 0.5 * width(1.0) and width(-1.0) == pytest.approx(width(1.0), abs=2)


def _drawn(kind, t=0.0, **kw):
    w0, h0 = art.SIZES[kind]
    img = QtGui.QImage(w0 * 4, h0 * 4, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QtGui.QPainter(img)
    try:
        art.paint(p, kind, QtCore.QRectF(0, 0, w0 * 4, h0 * 4), t, **kw)
    finally:
        p.end()
    return _rgba(img)


def test_the_hornbill_has_its_bill_and_white_tail(qapp):
    px = _drawn("hornbill", 0.3)
    shown = px[..., 3] > 200
    r, g, b = (px[..., i].astype(int) for i in range(3))
    yellow = shown & (r > 200) & (g > 120) & (b < 90)
    white = shown & (r > 220) & (g > 220) & (b > 210)
    black = shown & (r < 60) & (g < 60) & (b < 60)
    assert yellow.sum() > 40 and white.sum() > 40 and black.sum() > 150
    assert "hornbill" in art.MOVING and (_drawn("hornbill", 0.0) != _drawn("hornbill", 0.2)).any()  # it flaps


def test_the_tassel_hangs_beads(qapp):
    px = _drawn("tassel", 0.0)
    assert (px[..., 3] > 0).sum() > 300 and "tassel" in art.MOVING
    rows = np.nonzero(px[..., 3].max(axis=1) > 0)[0]
    assert rows.min() <= 2 and rows.max() >= px.shape[0] - 12  # from the top down to the tassel's ends


def test_the_sapes_strings_ring_only_when_plucked(qapp):
    still = _drawn("sape", 0.0)
    assert (_drawn("sape", 0.37) == still).all()  # no pluck: still strings
    assert (_drawn("sape", 0.37, pluck=1.0) != still).any() and "sape" in art.PLUCKS


def _pale_round_the_head(px):
    """Pale pixels over the hornbill's front half (x >= 20 of 44: body, neck, head, bill: nothing white there)."""
    part = px[:, 20 * 4:].astype(int)
    r, g, b, a = (part[..., i] for i in range(4))
    return int(((a > 120) & (r > 170) & (g > 170) & (b > 150)).sum())


def test_the_hornbill_has_a_pale_rim_on_dark_backdrops(qapp):
    """Black on the dark Gawai backdrop it is lost: on a dark backdrop (*glow*) a thin pale outline goes round it."""
    assert _pale_round_the_head(_drawn("hornbill", 0.3)) == 0
    assert _pale_round_the_head(_drawn("hornbill", 0.3, glow=True)) > 60
    plain, rimmed = _drawn("hornbill", 0.3)[..., 3] > 120, _drawn("hornbill", 0.3, glow=True)[..., 3] > 120
    assert rimmed.sum() > plain.sum() and (plain & ~rimmed).sum() == 0  # round the bird, never in place of it


@pytest.mark.parametrize("glow", [False, True])
def test_the_hornbill_stays_inside_its_box_all_through_its_wingbeat(qapp, glow):
    """The box clips: a wing tip (or the pale rim) reaching past it would be cut flat. Nothing may touch the edges."""
    for k in range(24):
        px = _drawn("hornbill", k / (1.4 * 24), glow=glow)
        a = px[..., 3]
        ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        assert ring.max() < 30, (k, int(ring.max()))


def test_the_hornbill_still_beats_its_wings(qapp):
    up = _drawn("hornbill", 0.25 / 1.4)[..., 3] > 120  # flap = 1: wings raised
    down = _drawn("hornbill", 0.75 / 1.4)[..., 3] > 120  # flap = -1: wings lowered
    assert (up ^ down).sum() > 400
