"""Dialogs, menus, drop-down lists and tooltips in liquid glass (ui/windowglass.py): one filter on the application,
installed with the theme."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui import windowglass as wg
from dataclasses import replace
from postterra_sketchmapper.ui import appearance as ap, theme


@pytest.fixture
def glassy(qapp):
    th.apply_theme(qapp, "light")
    yield wg.installed()
    th.apply_theme(qapp, "light")


def _dialog(cls=QtWidgets.QDialog):
    d = cls()
    lay = QtWidgets.QVBoxLayout(d)
    lay.setContentsMargins(11, 11, 11, 11)
    lay.addWidget(QtWidgets.QLabel("Name the new layer"))
    lay.addWidget(QtWidgets.QPushButton("Create"))
    d.resize(360, 200)
    return d


def test_the_theme_installs_one_filter_and_says_which_theme_is_on(qapp, glassy):
    assert glassy is not None and glassy.theme == "light" and th.current_theme() == "light"
    th.apply_theme(qapp, "dark")
    assert wg.installed() is glassy and glassy.theme == "dark" and th.current_theme() == "dark"


def test_a_dialog_is_a_glass_sheet_over_the_colour_field(qapp, glassy):
    d = _dialog()
    d.show()
    QtWidgets.QApplication.processEvents()
    m = d.layout().contentsMargins()
    assert (m.left(), m.top(), m.right(), m.bottom()) == (11 + wg.GROW,) * 4  # the controls stay on the sheet
    img = d.grab().toImage()
    field = th.backdrop("light", d.size())
    corner = img.pixelColor(2, 2)
    assert corner == field.pixelColor(2, 2)  # outside the sheet: the colour field, as behind the main window's cards
    inside = img.pixelColor(d.width() // 2, d.height() - 20)
    assert inside != field.pixelColor(d.width() // 2, d.height() - 20)  # the sheet's white glass over it
    rim = img.pixelColor(d.width() // 2, int(wg.INSET))  # the bright edge along the sheet's top
    assert rim.lightness() > field.pixelColor(d.width() // 2, int(wg.INSET)).lightness() + 5
    d.close()
    d.show()  # shown again: the margins grow only once
    assert d.layout().contentsMargins().left() == 11 + wg.GROW
    d.close()


def test_a_dialog_that_keeps_a_control_under_a_qt_method_name_still_paints(qapp, glassy):
    class Sticker(QtWidgets.QDialog):  # as the text sticker dialog: its font size spin box is self.size
        def __init__(self):
            super().__init__()
            self.size = QtWidgets.QSpinBox(self)

    d = _dialog(Sticker)
    img = d.grab().toImage()
    assert img.pixelColor(2, 2) == th.backdrop("light", QtWidgets.QWidget.size(d)).pixelColor(2, 2)


def test_a_dialog_that_lays_its_own_glass_gets_only_the_colour_field(qapp, glassy):
    d = _dialog()
    d.setProperty("glass", "backdrop")
    d.show()
    QtWidgets.QApplication.processEvents()
    assert d.layout().contentsMargins().left() == 11
    img = d.grab().toImage()
    x, y = d.width() // 2, d.height() - 6
    assert img.pixelColor(x, y) == th.backdrop("light", d.size()).pixelColor(x, y)
    d.close()


def test_the_dark_theme_gives_dark_glass(qapp, glassy):
    th.apply_theme(qapp, "dark")
    d = _dialog()
    img = d.grab().toImage()
    assert img.pixelColor(d.width() // 2, d.height() - 20).lightness() < 90


def test_a_menu_is_see_through_glass_over_what_lies_under_it(qapp, glassy):
    owner = QtWidgets.QWidget()
    owner.setObjectName("RedOwner")
    owner.setStyleSheet("#RedOwner { background: rgb(220, 30, 30); }")
    owner.setAttribute(Qt.WA_StyledBackground, True)
    owner.resize(500, 400)
    owner.show()
    QtWidgets.QApplication.processEvents()
    menu = QtWidgets.QMenu(owner)
    for text in ("Copy", "Paste", "Delete"):
        menu.addAction(text)
    menu.popup(owner.mapToGlobal(QtCore.QPoint(60, 60)))
    QtWidgets.QApplication.processEvents()
    assert menu.testAttribute(Qt.WA_TranslucentBackground) and menu.windowFlags() & Qt.FramelessWindowHint
    assert wg.popup_kind(menu) == "menu" and wg.owner_window(menu) is owner
    img = menu.grab().toImage()
    c = img.pixelColor(menu.width() - 12, menu.height() // 2)
    assert c.red() > c.green() + 40 and c.red() > c.blue() + 40  # the red window shows through, frosted
    corner = img.pixelColor(0, 0)
    assert corner.alpha() < 40  # round corners: clear outside
    menu.hide()
    owner.close()


def test_a_snapshot_reaching_past_the_window_shows_the_colour_field_there(qapp, glassy):
    owner = QtWidgets.QWidget()
    owner.resize(200, 150)
    owner.show()
    pop = QtWidgets.QFrame(owner, Qt.Popup)
    pop.resize(120, 80)
    pop.move(owner.mapToGlobal(QtCore.QPoint(150, 100)))  # half of it hangs past the window's corner
    img = wg.snapshot_behind(pop, "light", owner)
    dpr = img.devicePixelRatio()
    assert img.width() == round(120 * dpr) and img.height() == round(80 * dpr)
    field = th.backdrop("light", QtCore.QSize(120, 80))
    assert img.pixelColor(int(100 * dpr), int(70 * dpr)) == field.pixelColor(100, 70)
    owner.close()


def test_title_bars_are_left_alone_off_windows(qapp, glassy, monkeypatch):
    called = []
    monkeypatch.setattr(wg, "set_title_bar", lambda *a, **k: called.append(a))
    w = QtWidgets.QWidget()
    w.show()
    glassy._title_bar(w)
    assert called == [] or QtGui.QGuiApplication.platformName() == "windows"
    w.close()


def test_sheet_pictures_follow_the_theme(glassy):
    size = QtCore.QSize(300, 200)
    a = glassy.sheet_pictures(size)[0]
    theme.set_active(ap.preset("ocean"))  # a light-based theme: the filter draws in its own base, kept in step by apply()
    try:
        b = glassy.sheet_pictures(size)[0]
        mid = (a.width() // 2, a.height() // 2)  # the pictures are kept small
        assert a.pixelColor(*mid) != b.pixelColor(*mid)
    finally:
        theme.set_active(ap.preset("light"))


def test_a_tooltips_corners_show_the_window_under_it(qapp, glassy):
    """Not black where Windows keeps the tooltip's window from being see-through."""
    w = QtWidgets.QLabel()  # (a picture: a style sheet's colour would go to the tooltip too)
    red = QtGui.QPixmap(600, 300)
    red.fill(QtGui.QColor(200, 30, 30))
    w.setPixmap(red)
    w.resize(600, 300)
    w.show()
    w.activateWindow()  # a tooltip has no parent on Windows: it opens over the active window
    QtWidgets.QApplication.processEvents()
    QtWidgets.QToolTip.showText(w.mapToGlobal(QtCore.QPoint(100, 80)), "The hint of an entry", w)
    tip = next(t for t in qapp.topLevelWidgets() if wg.popup_kind(t) == "tip")
    tip.move(w.mapToGlobal(QtCore.QPoint(100, 80)))
    tip.show()  # (off screen no mouse keeps it open)
    img = QtGui.QImage(tip.size(), QtGui.QImage.Format_RGB32)
    img.fill(Qt.black)
    tip.render(img)
    for x in (0, tip.width() - 1):
        for y in (0, tip.height() - 1):
            c = img.pixelColor(x, y)
            assert c.red() > 150 and c.green() < 80, (x, y, c.name())
    QtWidgets.QToolTip.hideText()
    w.close()
