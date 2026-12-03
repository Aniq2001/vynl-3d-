"""The liquid glass look: glass colours, the soft backdrop behind the panels, the frosted glass painter and the way
the 3D view's pixels are read for the floating controls."""
from PySide6 import QtCore, QtGui

from postterra_sketchmapper.ui import glass, theme

GLASS_KEYS = ("glass", "glass_strong", "glass_hover", "glass_edge", "glass_line", "backdrop", "blobs")


def _mean(img: QtGui.QImage):
    img = img.convertToFormat(QtGui.QImage.Format_RGB32)
    tot, n = [0, 0, 0], 0
    for y in range(0, img.height(), 3):
        for x in range(0, img.width(), 3):
            c = QtGui.QColor(img.pixel(x, y))
            tot[0] += c.red()
            tot[1] += c.green()
            tot[2] += c.blue()
            n += 1
    return [t / n for t in tot]


def _spread(img: QtGui.QImage) -> float:
    img = img.convertToFormat(QtGui.QImage.Format_RGB32)
    vals = [QtGui.QColor(img.pixel(x, y)).lightness() for y in range(img.height()) for x in range(img.width())]
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


def test_both_palettes_have_the_glass_colours():
    for name in ("light", "dark"):
        p = theme.PALETTES[name]
        for key in GLASS_KEYS:
            assert key in p, (name, key)
        assert len(p["blobs"]) >= 3
        for key in ("glass", "glass_strong", "glass_hover", "glass_edge", "glass_line"):
            assert p[key].startswith("rgba("), (name, key, p[key])  # see-through


def test_the_stylesheet_makes_the_panels_see_through():
    for name in ("light", "dark"):
        qss = theme.stylesheet(name)
        assert theme.PALETTES[name]["glass"] in qss and theme.PALETTES[name]["glass_edge"] in qss
        assert "#GlassSheet" in qss and "#GlassPill" in qss


def test_spin_box_arrows_and_ticks_get_small_drawn_icons():
    from pathlib import Path

    path = theme.control_icon("check", "#ffffff")
    assert "\\" not in path and Path(path).exists()
    down = theme.control_icon("down", theme.PALETTES["light"]["muted"])
    assert f"url({down})" in theme.stylesheet("light")
    assert theme.control_icon("down", "#000000") != down  # one file per colour


def test_menus_and_their_submenus_get_see_through_corners_so_they_can_be_round(qapp):
    from PySide6 import QtWidgets

    menu = QtWidgets.QMenu()
    menu.addAction("Open…")
    sub = menu.addMenu("View")
    assert theme.round_menu(menu) is menu
    for m in (menu, sub):
        assert m.testAttribute(QtCore.Qt.WA_TranslucentBackground)
        assert m.windowFlags() & QtCore.Qt.FramelessWindowHint


def test_a_palette_colour_reads_as_a_qcolor():
    assert theme.qcolor("rgba(255, 255, 255, 50%)").alpha() in (127, 128)
    assert theme.qcolor("rgba(10, 20, 30, 0.25)").getRgb() == (10, 20, 30, 64)
    assert theme.qcolor("#185FA5") == QtGui.QColor("#185FA5")


def test_the_backdrop_fills_the_window_and_follows_the_theme(qapp):
    light = theme.backdrop("light", QtCore.QSize(320, 200))
    dark = theme.backdrop("dark", QtCore.QSize(320, 200))
    assert light.size() == QtCore.QSize(320, 200) and dark.size() == QtCore.QSize(320, 200)
    assert sum(_mean(light)) > sum(_mean(dark)) + 200
    assert _spread(light) > 2  # soft colour blobs, not one flat colour


def test_the_backdrop_is_made_once_per_size_and_theme(qapp):
    a = theme.backdrop("light", QtCore.QSize(200, 100))
    assert theme.backdrop("light", QtCore.QSize(200, 100)).cacheKey() == a.cacheKey()
    assert theme.backdrop("dark", QtCore.QSize(200, 100)).cacheKey() != a.cacheKey()


def test_blur_softens_detail_but_keeps_the_size_and_colour(qapp):
    img = QtGui.QImage(120, 60, QtGui.QImage.Format_RGB32)
    for y in range(60):
        for x in range(120):
            img.setPixel(x, y, 0xFFFFFFFF if (x // 6 + y // 6) % 2 else 0xFF000000)
    soft = glass.blur(img, 12)
    assert soft.size() == img.size()
    assert _spread(soft) < _spread(img) / 3
    assert abs(sum(_mean(soft)) / 3 - sum(_mean(img)) / 3) < 25


def test_blur_of_an_empty_picture_is_empty(qapp):
    assert glass.blur(QtGui.QImage(), 10).isNull()


def test_a_widget_rect_maps_to_render_window_pixels_from_the_bottom():
    # a 100 x 20 widget at (10, 30) in a view drawn at 1.25x into a 1750 x 988 render window
    x0, y0, x1, y1 = glass.render_rect(QtCore.QRect(10, 30, 100, 20), 1.25, (1750, 988))
    assert (x0, x1) == (12, 137)
    assert (y0, y1) == (988 - 63, 988 - 38)  # VTK counts rows from the bottom
    # clipped to the render window
    assert glass.render_rect(QtCore.QRect(-50, -50, 100, 100), 1.0, (200, 100)) == (0, 50, 49, 99)
    assert glass.render_rect(QtCore.QRect(500, 500, 10, 10), 1.0, (200, 100)) is None


def test_the_glass_painter_frosts_the_inside_and_leaves_the_corners_clear(qapp):
    raw = QtGui.QImage(80, 40, QtGui.QImage.Format_RGB32)
    raw.fill(QtGui.QColor("#204080"))
    raw.setPixel(0, 0, QtGui.QColor("#ff0000").rgb())  # the corner shows the scene as it is
    target = QtGui.QImage(80, 40, QtGui.QImage.Format_ARGB32_Premultiplied)
    target.fill(0)
    p = QtGui.QPainter(target)
    glass.paint_glass(p, QtCore.QRectF(0, 0, 80, 40), 14, raw, glass.blur(raw, 8), theme.PALETTES["light"])
    p.end()
    assert QtGui.QColor(target.pixel(0, 0)) == QtGui.QColor("#ff0000")
    centre = QtGui.QColor(target.pixel(40, 20))
    assert centre.lightness() > QtGui.QColor("#204080").lightness() + 40  # white frost over the blue scene
    assert centre.blue() >= centre.red()  # but still tinted by what is behind


def test_the_glass_painter_without_a_picture_still_draws_frosted_glass(qapp):
    target = QtGui.QImage(60, 30, QtGui.QImage.Format_ARGB32_Premultiplied)
    target.fill(0)
    p = QtGui.QPainter(target)
    glass.paint_glass(p, QtCore.QRectF(0, 0, 60, 30), 12, None, None, theme.PALETTES["dark"])
    p.end()
    assert QtGui.QColor.fromRgba(target.pixel(30, 15)).alpha() > 150
