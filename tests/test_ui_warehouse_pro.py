"""Tests for the 3D Warehouse window: light/dark/festive themes, favourites, recents, filters, sorting,
density switching, scale presets, sidebar gliding, and 3D orbit preview."""
import time

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper import warehouse as wh
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import motion
from postterra_sketchmapper.ui import warehouse_pro as wp
from postterra_sketchmapper.ui.warehouse_window import SKETCHUP_PAGE, WarehouseWindow, _TileDelegate

from test_ui_warehouse import Host, settle, web_pages  # noqa: E402
from test_warehouse import FakeFetcher  # noqa: E402


@pytest.fixture
def pro_window(qapp, tmp_path):
    settings = QtCore.QSettings(str(tmp_path / "wh_prefs.ini"), QtCore.QSettings.IniFormat)
    prefs = wp.WarehousePrefs(settings=settings)
    f = FakeFetcher(web_pages())
    w = wh.Warehouse(tmp_path / "wh", f, library=tmp_path / "models")
    h = Host(Project(), w)
    h._wh_downloads = tmp_path / "Downloads"
    h._wh_downloads.mkdir(exist_ok=True)
    win = WarehouseWindow(h, prefs=prefs)
    h._wh_window = win
    win.show()
    QTest.qWait(10)
    yield h, win, prefs
    h._wh_stop_work()
    h.watch_downloads(False)
    win.close()
    win.deleteLater()
    h.designs_panel.deleteLater()
    h.deleteLater()
    QtWidgets.QApplication.processEvents()


def test_favorites_persist_and_filter_across_grid_and_inspector(pro_window, tmp_path):
    _h, win, prefs = pro_window
    win.open_place("designs:Church")
    first = win.browser.current()
    assert first is not None and not prefs.is_favorite(first.key)

    win.preview_stage.fav_btn.click()
    assert prefs.is_favorite(first.key)
    assert win.preview_stage.fav_btn.text() == "★"
    assert "★ Favorites (1)" in win.browser.filter_buttons["favorites"].text()

    win.browser.set_filter("favorites")
    assert win.browser.shown() == [first.key]

    reloaded = wp.WarehousePrefs(settings=QtCore.QSettings(str(tmp_path / "wh_prefs.ini"), QtCore.QSettings.IniFormat))
    assert reloaded.is_favorite(first.key)

    # Clicking the tile's top-right star unstars it
    idx = win.browser.list.model().index(0, 0)
    srect = _TileDelegate.star_rect(win.browser.list.visualRect(idx), compact=False)
    ev = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress,
        srect.center(),
        srect.center(),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    assert win.browser.eventFilter(win.browser.list.viewport(), ev)
    assert not prefs.is_favorite(first.key)
    assert win.browser.shown() == []


def test_smart_placement_filters_and_sorting(pro_window):
    _h, win, _prefs = pro_window
    win.open_place("designs:Church")
    total = len(win.browser._found)
    assert total > 50

    win.browser.set_filter("wall")
    wall_keys = [it.key for it in win.browser._found]
    assert wall_keys and len(wall_keys) < total

    win.browser.set_filter("ground")
    ground_keys = [it.key for it in win.browser._found]
    assert ground_keys and set(wall_keys).isdisjoint(ground_keys)

    win.browser.set_filter("all")
    win.browser.set_sort_mode("za")
    names = [it.name.lower() for it in win.browser._found[:12]]
    assert names == sorted(names, reverse=True)

    win.browser.set_sort_mode("az")
    names_az = [it.name.lower() for it in win.browser._found[:12]]
    assert names_az == sorted(names_az)


def test_density_switcher_and_responsive_grid_sizing(pro_window):
    _h, win, prefs = pro_window
    win.open_place("designs:Modern")

    win.density_buttons["compact"].click()
    assert prefs.density == "compact" and win.browser.icon_side == 86

    win.density_buttons["gallery"].click()
    assert prefs.density == "gallery" and win.browser.icon_side == 136
    assert win.browser.list.gridSize().height() >= win.browser.icon_side + 70

    win.density_buttons["standard"].click()
    assert prefs.density == "standard" and win.browser.icon_side == 108


def test_interactive_3d_orbit_preview_and_turntable(pro_window, monkeypatch):
    monkeypatch.setattr(motion, "enabled", lambda: True)
    _h, win, _prefs = pro_window
    win.open_place("designs:Modern")
    assert win.preview_stage.spin_btn.isVisible()
    assert win.preview_stage.reset_btn.isVisible()

    assert win.preview_stage.set_orbit_angles(az_deg=25.0, el_deg=30.0, zoom=1.15)
    pm = win.d_picture.pixmap()
    assert pm is not None and not pm.isNull() and pm.width() > 200

    win.preview_stage.spin_btn.setChecked(True)
    assert win.preview_stage._spin_timer.isActive()
    win.preview_stage.reset_view()
    assert not win.preview_stage._spin_timer.isActive()


def test_quick_scale_presets_and_recents_tracking(pro_window):
    h, win, prefs = pro_window
    win.open_place("designs:Modern")
    cur = win.browser.current()
    assert cur is not None and win.scale_bar.isVisible()

    win.scale_buttons[1.25].click()
    assert "(125%)" in win.d_facts.text()

    win.place_btn.click()
    assert h.click_mode == "design"
    assert h.designs_panel.scale_for(cur.ident) == pytest.approx(1.25)
    assert prefs.recents()[0] == cur.key

    win.show()
    win.browser.set_filter("recent")
    assert win.browser.shown()[0] == cur.key


def test_studio_theme_supports_light_and_dark_palettes(pro_window):
    _h, win, _prefs = pro_window
    dark_pal = QtGui.QPalette()
    dark_pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#141922"))
    dark_pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#f1f5f9"))
    win.setPalette(dark_pal)
    win._apply_studio_theme()
    assert win._studio_palette.dark is True
    assert "#0e131a" in win.styleSheet()

    light_pal = QtGui.QPalette()
    light_pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#f5f7fa"))
    light_pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#0f172a"))
    win.setPalette(light_pal)
    win._apply_studio_theme()
    assert win._studio_palette.dark is False
    assert "#f2f5f9" in win.styleSheet()


def test_card_hover_animation_eases_and_respects_motion_setting(pro_window, monkeypatch):
    _h, win, _prefs = pro_window
    win.open_place("designs:Modern")
    key = win.browser.shown()[0]

    monkeypatch.setattr(motion, "enabled", lambda: True)
    win.browser._set_hovered_key(key)
    assert win.browser._hover_timer.isActive()
    QTest.qWait(180)
    assert win.browser._hover_level(key, True) == pytest.approx(1.0, abs=0.05)

    monkeypatch.setattr(motion, "enabled", lambda: False)
    win.browser._set_hovered_key(None)
    assert not win.browser._hover_timer.isActive()
    assert win.browser._hover_level(key, False) == 0.0


def _wait_until(pred, timeout: float = 1.5) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        if pred():
            return
        QTest.qWait(15)
    assert pred(), "condition did not settle within timeout"


def test_sidebar_active_pill_glides_and_respects_motion_setting(pro_window, monkeypatch):
    _h, win, _prefs = pro_window

    monkeypatch.setattr(motion, "enabled", lambda: True)
    win.open_place("designs:Church")
    assert win.places.is_gliding()
    _wait_until(lambda: not win.places.is_gliding())

    monkeypatch.setattr(motion, "enabled", lambda: False)
    win.open_place("designs:Longhouse")
    assert not win.places.is_gliding()


def test_orbit_reset_glides_smoothly_and_snaps_when_motion_disabled(pro_window, monkeypatch):
    _h, win, _prefs = pro_window
    win.open_place("designs:Modern")

    monkeypatch.setattr(motion, "enabled", lambda: True)
    assert win.preview_stage.set_orbit_angles(az_deg=110.0, el_deg=45.0, zoom=1.4)
    win.preview_stage.reset_view()
    assert win.preview_stage._glide_timer.isActive()
    _wait_until(lambda: not win.preview_stage._glide_timer.isActive())
    assert win.preview_stage._el == pytest.approx(22.0, abs=0.5)
    assert win.preview_stage._zoom == pytest.approx(1.0, abs=0.02)

    monkeypatch.setattr(motion, "enabled", lambda: False)
    assert win.preview_stage.set_orbit_angles(az_deg=85.0, el_deg=40.0, zoom=1.3)
    win.preview_stage.reset_view()
    assert not win.preview_stage._glide_timer.isActive()
    assert win.preview_stage._el == pytest.approx(22.0)
    assert win.preview_stage._zoom == pytest.approx(1.0)


def test_festive_themes_do_not_bleed_through_warehouse_window(pro_window, qapp):
    from postterra_sketchmapper.ui import appearance, theme

    _h, win, _prefs = pro_window
    assert win.property("glass") == "none"
    assert win.sort_box.view().window().property("glass") == "none"

    try:
        theme.apply(qapp, appearance.preset("christmas"))
        QtWidgets.QApplication.processEvents()
        assert win._studio_palette.dark is True
        assert "#0e131a" in win.styleSheet()

        theme.apply(qapp, appearance.preset("raya"))
        QtWidgets.QApplication.processEvents()
        assert win._studio_palette.dark is False
        assert "#f2f5f9" in win.styleSheet()
    finally:
        theme.apply_theme(qapp, "light")
        QtWidgets.QApplication.processEvents()


def test_sketchup_studio_quick_chips_and_category_starters(pro_window, monkeypatch):
    h, win, _prefs = pro_window
    win.open_place(SKETCHUP_PAGE)
    assert win.su_browser_btn.text() == "Search in my browser"
    assert win.su_browser_btn.property("primary") is True
    assert set(win.su_quick_chips) == set(wp.SKETCHUP_CHIPS)
    assert set(win.su_category_buttons) == {k for k, _lbl, _col in wp.SKETCHUP_CATEGORIES}

    queries, dialogs = [], []
    monkeypatch.setattr(h, "open_sketchup_warehouse", lambda q="": queries.append(q) or "")
    monkeypatch.setattr(h, "bring_in_warehouse_file_dialog", lambda: dialogs.append(1))

    win.su_quick_chips["Palm Tree"].click()
    assert win.su_search.text() == "Palm Tree"
    assert queries[-1] == "Palm Tree"

    win.su_category_buttons["architecture"].click()
    assert win.su_search.text() == "Architecture"
    assert queries[-1] == "Architecture"

    win.su_import_btn.click()
    assert dialogs == [1]


def test_sketchup_studio_watcher_pill_sync_and_theme_switching(pro_window):
    h, win, _prefs = pro_window
    win.open_place(SKETCHUP_PAGE)

    win.set_watch_text(h._wh_downloads, True)
    assert win.watch_box.isChecked()
    assert win.su_folder_label.text() == str(h._wh_downloads)
    assert win.su_watch_pill.property("suWatchState") == "on"
    assert win.su_watcher_status.property("suWatchState") == "on"
    assert "active" in win.su_watch_pill.text().lower()

    win.watch_box.setChecked(False)
    assert win.su_watch_pill.property("suWatchState") == "off"
    assert win.su_watcher_status.property("suWatchState") == "off"
    assert "paused" in win.su_watch_pill.text().lower()

    win.watch_box.setChecked(True)
    assert win.su_watch_pill.property("suWatchState") == "on"

    dark_pal = QtGui.QPalette()
    dark_pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#141922"))
    dark_pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#f1f5f9"))
    win.setPalette(dark_pal)
    assert "#182334" in win.styleSheet()

    light_pal = QtGui.QPalette()
    light_pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#f5f7fa"))
    light_pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#0f172a"))
    win.setPalette(light_pal)
    assert "#f5f9ff" in win.styleSheet()


def test_sketchup_studio_collapses_bento_when_web_opens_and_restores(pro_window, monkeypatch):
    from postterra_sketchmapper.ui import warehouse_web as web

    class FakeWeb(QtWidgets.QWidget):
        downloaded = QtCore.Signal(object)
        note = QtCore.Signal(str)

        def __init__(self, folder, url, parent=None):
            super().__init__(parent)
            self.urls = [url]

        def go(self, url):
            self.urls.append(url)

    _h, win, _prefs = pro_window
    win.open_place(SKETCHUP_PAGE)
    assert win.su_bento.isVisible()
    assert win.su_chips_bar.isVisible()
    assert win.su_note.isVisible()
    assert not win.su_back_btn.isVisible()

    monkeypatch.setattr(web, "available", lambda: True)
    monkeypatch.setattr(web, "WarehouseWeb", FakeWeb)

    assert win.show_web("park bench") is True
    assert win.web is not None and win.web.isVisible()
    assert not win.su_bento.isVisible()
    assert not win.su_chips_bar.isVisible()
    assert not win.su_note.isVisible()
    assert win.su_back_btn.isVisible()

    assert win.show_web("lamp post") is True
    assert "lamp%20post" in win.web.urls[-1]

    win.su_back_btn.click()
    assert not win.web.isVisible()
    assert win.su_bento.isVisible()
    assert win.su_chips_bar.isVisible()
    assert win.su_note.isVisible()
    assert not win.su_back_btn.isVisible()
