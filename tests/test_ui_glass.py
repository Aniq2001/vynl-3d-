"""The liquid glass look: glass colours, the soft backdrop behind the panels, the frosted glass painter and the way
the 3D view's pixels are read for the floating controls."""
from PySide6 import QtCore, QtGui

from postterra_sketchmapper.ui import glass, theme
from dataclasses import replace
from PySide6 import QtCore, QtGui
from postterra_sketchmapper.ui import appearance as ap, glass, theme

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


def test_a_redrawn_icon_gets_a_new_file_so_an_old_drawing_is_never_reused(monkeypatch):
    before = theme.control_icon("close", "#123456")
    monkeypatch.setitem(theme.CONTROL_STROKES, "close", (((2, 2), (30, 30)),))
    theme.control_icon.cache_clear()
    try:
        assert theme.control_icon("close", "#123456") != before
    finally:
        monkeypatch.undo()
        theme.control_icon.cache_clear()
    assert theme.control_icon("close", "#123456") == before


def test_menus_and_their_submenus_get_see_through_corners_so_they_can_be_round(qapp):
    from PySide6 import QtWidgets

    menu = QtWidgets.QMenu()
    menu.addAction("Open…")
    sub = menu.addMenu("View")
    assert theme.round_menu(menu) is menu
    for m in (menu, sub):
        assert m.testAttribute(QtCore.Qt.WA_TranslucentBackground)
        assert m.windowFlags() & QtCore.Qt.FramelessWindowHint


def test_panel_title_buttons_get_drawn_close_and_float_icons():
    from pathlib import Path

    for kind in ("close", "float"):
        path = theme.control_icon(kind, "#334455")
        assert Path(path).exists() and QtGui.QImage(path).width() == 32
    qss = theme.stylesheet("dark")
    assert "titlebar-close-icon" in qss and "titlebar-normal-icon" in qss


def test_a_selected_row_is_one_rounded_pill_not_a_pill_per_column():
    qss = theme.stylesheet("light")
    assert "QTreeWidget::item:first" in qss and "QTreeWidget::item:last" in qss  # square inner ends meet
    assert "show-decoration-selected: 0" in qss  # no square highlight left of the row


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
    target = QtGui.QImage(80, 40, QtGui.QImage.Format_ARGB32_Premultiplied)
    target.fill(0)
    p = QtGui.QPainter(target)
    glass.paint_glass(p, QtCore.QRectF(0, 0, 80, 40), 14, glass.blur(raw, 8), theme.PALETTES["light"])
    p.end()
    assert QtGui.QColor.fromRgba(target.pixel(0, 0)).alpha() == 0  # the corner is left clear: the live view shows
    centre = QtGui.QColor(target.pixel(40, 20))
    assert centre.lightness() > QtGui.QColor("#204080").lightness() + 40  # white frost over the blue scene
    assert centre.blue() >= centre.red()  # but still tinted by what is behind


def test_the_glass_painter_can_take_its_picture_from_part_of_a_larger_one(qapp):
    big = QtGui.QImage(200, 40, QtGui.QImage.Format_RGB32)
    big.fill(QtGui.QColor("#000000"))
    for y in range(40):
        for x in range(100, 200):
            big.setPixel(x, y, QtGui.QColor("#ff0000").rgb())  # the right half is red
    target = QtGui.QImage(60, 30, QtGui.QImage.Format_ARGB32_Premultiplied)
    target.fill(0)
    p = QtGui.QPainter(target)
    glass.paint_glass(p, QtCore.QRectF(0, 0, 60, 30), 10, big, theme.PALETTES["dark"],
                      source=QtCore.QRectF(120, 5, 60, 30))
    p.end()
    centre = QtGui.QColor(target.pixel(30, 15))
    assert centre.red() > 2 * centre.green() + 40  # from the red part only, not the whole picture squeezed in


class _FakeRenderWindow:
    """Stands in for VTK's render window: 400 x 200 pixels whose red value is the column (x) number // 2."""

    def __init__(self):
        self.reads = []

    def AddObserver(self, *_):
        return 1

    def GetSize(self):
        return (400, 200)

    def GetPixelData(self, x0, y0, x1, y1, front, arr, right):
        self.reads.append((x0, y0, x1, y1))
        w, h = x1 - x0 + 1, y1 - y0 + 1
        arr.SetNumberOfValues(w * h * 3)
        for row in range(h):
            for col in range(w):
                i = (row * w + col) * 3
                arr.SetValue(i, (x0 + col) // 2)
                arr.SetValue(i + 1, 0)
                arr.SetValue(i + 2, 0)


def test_glass_can_read_a_larger_area_so_a_growing_control_stays_frosted(qapp):
    host = _host(400, 200)
    chip = _child(host, QtCore.QRect(20, 150, 80, 30))
    plotter = type("P", (), {"ren_win": _FakeRenderWindow()})()
    backdrop = glass.GlassBackdrop(plotter, host, lambda: theme.PALETTES["light"])
    backdrop.attach(chip, 12, area=lambda: QtCore.QRect(0, 120, 400, 80))
    backdrop._after_render()
    raw, soft = backdrop.pictures(chip)
    assert raw is not None and raw.size() == QtCore.QSize(400, 80) and soft.size() == raw.size()
    assert plotter.ren_win.reads == [(0, 0, 399, 79)]  # the strip along the bottom, rows counted from the bottom
    assert backdrop.covered(chip) == QtCore.QRectF(0, 120, 400, 80)


def _host(w, h):
    from PySide6 import QtWidgets

    host = QtWidgets.QWidget()
    host.resize(w, h)
    host.show()
    QtWidgets.QApplication.processEvents()
    return host


def _child(host, rect):
    from PySide6 import QtWidgets

    child = QtWidgets.QLabel("hint", host)
    child.setGeometry(rect)
    child.show()
    return child


def test_the_glass_painter_without_a_picture_still_draws_frosted_glass(qapp):
    target = QtGui.QImage(60, 30, QtGui.QImage.Format_ARGB32_Premultiplied)
    target.fill(0)
    p = QtGui.QPainter(target)
    glass.paint_glass(p, QtCore.QRectF(0, 0, 60, 30), 12, None, theme.PALETTES["dark"])
    p.end()
    assert QtGui.QColor.fromRgba(target.pixel(30, 15)).alpha() > 150


class _EventWindow(_FakeRenderWindow):
    """The fake render window, also running its start and end observers (highest priority first) on render()."""

    def __init__(self):
        super().__init__()
        self.observers = {}
        self.renders = 0

    def AddObserver(self, event, fn, priority=0.0):
        self.observers.setdefault(event, []).append((priority, fn))
        return len(self.observers[event])

    def render(self):
        self.renders += 1
        for event in ("StartEvent", "EndEvent"):
            for _, fn in sorted(self.observers.get(event, []), key=lambda t: -t[0]):
                fn(self, event)


def _change_the_scene():
    from vtkmodules.vtkRenderingCore import vtkCamera

    vtkCamera().Azimuth(10)  # any VTK change takes the next number of VTK's one change counter


def test_the_scene_clock_tells_when_nothing_changed_since_the_last_render():
    rw = _EventWindow()
    clock = glass.SceneClock(rw)
    assert clock.changed()  # nothing drawn yet
    rw.render()
    assert not clock.changed()
    assert not clock.changed()  # asking is no change
    _change_the_scene()
    assert clock.changed() and clock.changed()  # changed until the next render
    rw.render()
    assert not clock.changed()


def test_glass_reads_again_only_when_the_scene_or_the_control_changed(qapp):
    host = _host(400, 200)
    chip = _child(host, QtCore.QRect(20, 150, 80, 30))
    rw = _EventWindow()
    backdrop = glass.GlassBackdrop(type("P", (), {"ren_win": rw})(), host, lambda: theme.PALETTES["light"])
    backdrop.attach(chip, 12)
    backdrop.max_fps = 1e9  # read at every render here (the shared rate has its own test)
    rw.render()
    assert len(rw.reads) == 1
    rw.render()
    assert len(rw.reads) == 1  # the same picture would be read again
    chip.setGeometry(QtCore.QRect(40, 150, 80, 30))
    rw.render()
    assert len(rw.reads) == 2  # the control moved
    _change_the_scene()
    rw.render()
    assert len(rw.reads) == 3


def test_a_card_that_skipped_a_frame_catches_up_from_the_last_frame_without_drawing_again(qapp):
    host = _host(400, 200)
    card = _child(host, QtCore.QRect(10, 10, 120, 180))
    rw = _EventWindow()
    backdrop = glass.GlassBackdrop(type("P", (), {"ren_win": rw})(), host, lambda: theme.PALETTES["dark"])
    backdrop.attach(card, 22, blur_radius=26, style="liquid", max_fps=0.5)
    rw.render()
    _change_the_scene()
    rw.render()
    assert len(rw.reads) == 1  # too soon after the first read
    backdrop._read_again()  # the plotter here has no render(): reading must not draw again
    assert len(rw.reads) == 2 and rw.renders == 2


def test_liquid_pictures_are_small_and_the_painter_stretches_them_over_the_card(qapp):
    raw = QtGui.QImage(160, 320, QtGui.QImage.Format_RGB32)
    raw.fill(QtGui.QColor("#2050a0"))
    deep, lens, lum = glass.liquid_pictures(raw, 32)
    assert deep.width() <= 160 // 32 + 1 and lens.size() == QtCore.QSize(40, 80)
    assert 0.0 < lum < 1.0
    target = QtGui.QImage(160, 320, QtGui.QImage.Format_ARGB32_Premultiplied)
    target.fill(0)
    p = QtGui.QPainter(target)
    glass.paint_liquid_glass(p, QtCore.QRectF(0, 0, 160, 320), 22, deep, lens, theme.PALETTES["dark"])
    p.end()
    assert QtGui.QColor.fromRgba(target.pixel(0, 0)).alpha() == 0  # the corner is left clear: the live view shows
    centre = QtGui.QColor(target.pixel(80, 160))
    assert centre.alpha() == 255 and centre.blue() > centre.red()  # the blue scene, darkened by the tint
    assert centre.lightness() < QtGui.QColor("#2050a0").lightness()


def test_the_liquid_pictures_carry_the_tint_of_light_or_dark_glass(qapp):
    raw = QtGui.QImage(160, 320, QtGui.QImage.Format_RGB32)
    raw.fill(QtGui.QColor("#2050a0"))
    dark = glass.liquid_pictures(raw, 32, light=False)
    light = glass.liquid_pictures(raw, 32, light=True)
    for img in (dark[0], dark[1]):
        assert QtGui.QColor(img.pixel(img.width() // 2, img.height() - 1)).lightness() <             QtGui.QColor("#2050a0").lightness()  # darkened by the dark tint
    mid = lambda img: QtGui.QColor(img.pixel(img.width() // 2, img.height() - 1)).lightness()
    assert mid(light[0]) > mid(dark[0]) + 60
    top, low = (QtGui.QColor(light[1].pixel(20, y)).lightness() for y in (0, light[1].height() - 1))
    assert top > low  # the sheen from the top


def test_all_the_glass_reads_at_most_max_fps_times_a_second_and_catches_up_when_the_view_stops(qapp):
    host = _host(400, 200)
    chip = _child(host, QtCore.QRect(20, 150, 80, 30))
    card = _child(host, QtCore.QRect(250, 10, 120, 180))
    rw = _EventWindow()
    backdrop = glass.GlassBackdrop(type("P", (), {"ren_win": rw})(), host, lambda: theme.PALETTES["dark"])
    backdrop.attach(chip, 12)
    backdrop.attach(card, 22, blur_radius=26, style="liquid")
    backdrop.max_fps = 0.5
    rw.render()
    assert len(rw.reads) == 2  # both, in the same frame
    _change_the_scene()
    rw.render()
    assert len(rw.reads) == 2  # too soon: both wait
    backdrop._read_again()  # the view stopped: both catch up from the last frame, without drawing again
    assert len(rw.reads) == 4 and rw.renders == 2


def test_read_pixels_turns_vtk_rows_so_the_top_row_comes_first(qapp):
    class Rows:  # 4 x 3 pixels: green is the row number counted from the bottom, as VTK counts
        def GetPixelData(self, x0, y0, x1, y1, front, arr, right):
            w, h = x1 - x0 + 1, y1 - y0 + 1
            arr.SetNumberOfValues(w * h * 3)
            for row in range(h):
                for col in range(w):
                    i = (row * w + col) * 3
                    arr.SetValue(i, 10 * col)
                    arr.SetValue(i + 1, 100 + y0 + row)
                    arr.SetValue(i + 2, 0)

    img = glass.read_pixels(Rows(), 0, 5, 3, 7)
    assert img.size() == QtCore.QSize(4, 3)
    assert [QtGui.QColor(img.pixel(0, y)).green() for y in range(3)] == [107, 106, 105]  # top row first
    assert [QtGui.QColor(img.pixel(x, 0)).red() for x in range(4)] == [0, 10, 20, 30]


def _paint(t, deep_colour="#ff0000", size=120):
    theme.set_active(t)
    try:
        img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        deep = QtGui.QImage(size, size, QtGui.QImage.Format_RGB888)
        deep.fill(QtGui.QColor(deep_colour))
        p = QtGui.QPainter(img)
        glass.paint_liquid_glass(p, QtCore.QRectF(0, 0, size, size), 20, deep, deep, theme.palette())
        p.end()
        return img
    finally:
        theme.set_active(ap.preset("light"))

def _dist(c, hexcol):
    q = QtGui.QColor(hexcol)
    return abs(c.red() - q.red()) + abs(c.green() - q.green()) + abs(c.blue() - q.blue())

def test_solid_glass_ignores_the_picture(qapp):
    t = replace(ap.preset("light"), glass_style="solid")
    assert _dist(_paint(t).pixelColor(60, 60), ap.palette_for(t)["panel"]) < 30

def test_see_through_zero_hides_the_picture(qapp):
    t = replace(ap.preset("light"), see_through=0)
    assert _dist(_paint(t).pixelColor(60, 60), ap.palette_for(t)["panel"]) < 60

def test_roundness_zero_paints_square_corners(qapp):
    assert _paint(replace(ap.preset("light"), roundness=0.0)).pixelColor(1, 1).alpha() > 200
    assert _paint(ap.preset("light")).pixelColor(1, 1).alpha() == 0


def test_switching_the_glass_off_drops_the_old_pictures_so_the_cards_turn_solid(qapp):
    # high contrast switches the glass off: a picture read under the light theme must not stay painted under the
    # white text of high contrast
    host = _host(400, 200)
    card = _child(host, QtCore.QRect(10, 10, 120, 180))
    backdrop = glass.GlassBackdrop(type("P", (), {"ren_win": _FakeRenderWindow()})(), host,
                                   lambda: theme.PALETTES["light"])
    backdrop.attach(card, 22, blur_radius=26, style="liquid")
    backdrop.max_fps = 1e9  # read at every render here (the shared rate has its own test)
    backdrop._after_render()
    assert backdrop.pictures(card)[0] is not None
    backdrop.enabled = False
    assert backdrop.pictures(card) == (None, None)
    backdrop.enabled = True
    backdrop._after_render()
    assert backdrop.pictures(card)[0] is not None  # back on: it reads the view again
