"""Automated QA tests for the 4 SketchUp & Floor Plan actions on the main icons panel (`win.rail`):

1. Protractor (3D On-Face) — `tool_actions["protractor"]`
2. Position Texture (4 Pins) — `position_texture_act`
3. Import Image on Face — `import_image_face_act`
4. Floor Plan from a Picture — `floorplan_pic_act`
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import box

from postterra_sketchmapper import features
from postterra_sketchmapper.project import SurfaceTexture
from postterra_sketchmapper.ui import theme as th


def _settle() -> None:
    for _ in range(6):
        QtWidgets.QApplication.processEvents()


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    w.show()
    w.set_short_menu(False)  # these four are on the long tool bar
    _settle()
    yield w
    w.set_short_menu(True)
    w._may_close = lambda: True
    w.close()


def _rail_button_for(win, action: QtGui.QAction) -> QtWidgets.QToolButton:
    matches = [b for b in win.rail.buttons() if b.defaultAction() is action]
    assert len(matches) == 1, f"Expected 1 rail button for {action.text()!r}, found {len(matches)}"
    return matches[0]


def _submenu(win, title: str) -> QtWidgets.QMenu:
    for act in win.main_menu.actions():
        menu = act.menu()
        if menu is not None and menu.title().replace("&", "") == title:
            return menu
    raise AssertionError(f"Submenu {title!r} not found in main_menu")


def _painted_pixels(pixmap: QtGui.QPixmap, min_alpha: int = 100) -> list[QtGui.QColor]:
    assert not pixmap.isNull()
    assert pixmap.width() > 0 and pixmap.height() > 0
    img = pixmap.toImage()
    return [
        img.pixelColor(x, y)
        for x in range(img.width())
        for y in range(img.height())
        if img.pixelColor(x, y).alpha() >= min_alpha
    ]


def _four_actions(win) -> list[tuple[QtGui.QAction, str]]:
    return [
        (win.tool_actions["protractor"], "su-protractor"),
        (win.position_texture_act, "pin-texture"),
        (win.import_image_face_act, "image-face"),
        (win.floorplan_pic_act, "floorplan"),
    ]


def test_all_four_actions_exist_as_visible_rail_buttons_with_valid_svg_pixmaps(win):
    assert features.enabled("floorplan") is True
    rail_buttons = win.rail.buttons()
    rail_actions = [b.defaultAction() for b in rail_buttons]

    for act, expected_icon in _four_actions(win):
        btn = _rail_button_for(win, act)
        assert btn.isVisibleTo(win), f"{act.text()!r} button is not visible on win.rail"
        assert btn.isVisible(), f"{act.text()!r} button should be visible"

        icon_name = act.property("tablerIcon")
        assert icon_name == expected_icon
        svg_path = th.ICON_DIR / f"{icon_name}.svg"
        assert svg_path.is_file(), f"Missing SVG icon file: {svg_path}"

        # Both the rendered button QIcon and theme.icon() must produce non-empty painted pixmaps
        btn_pm = btn.icon().pixmap(24, 24)
        assert _painted_pixels(btn_pm), f"Button icon pixmap for {icon_name!r} is blank"

        themed_ico = th.icon(icon_name, "#2C2C2A")
        assert not themed_ico.isNull()
        assert _painted_pixels(themed_ico.pixmap(24, 24)), f"Themed SVG pixmap for {icon_name!r} is blank"

    # Verify rail placement preserves compact icon button sizing and expected grouping
    assert rail_actions.index(win.tool_actions["protractor"]) == rail_actions.index(win.tool_actions["tape"]) + 1
    paint_idx = rail_actions.index(win.tool_actions["paint"])
    assert rail_actions[paint_idx + 1] is win.position_texture_act
    assert rail_actions[paint_idx + 2] is win.import_image_face_act
    assert rail_actions[paint_idx + 3] is win.floorplan_pic_act


def test_protractor_rail_button_activates_mode_and_checks_shared_action(win):
    protractor_act = win.tool_actions["protractor"]
    assert protractor_act is win.lts_actions["protractor"]
    assert protractor_act.isCheckable()

    tools_menu = _submenu(win, "Tools")
    tools_actions = tools_menu.actions()
    assert tools_actions.count(protractor_act) == 1

    protractor_btn = _rail_button_for(win, protractor_act)
    select_btn = _rail_button_for(win, win.tool_actions["select"])

    QTest.mouseClick(protractor_btn, Qt.LeftButton)
    _settle()

    assert win.click_mode == "protractor"
    assert protractor_btn.isChecked() is True
    assert protractor_act.isChecked() is True
    assert win.lts_actions["protractor"].isChecked() is True
    assert select_btn.isChecked() is False

    # Switching back to Select unchecks the shared Protractor action everywhere
    QTest.mouseClick(select_btn, Qt.LeftButton)
    _settle()

    assert win.click_mode == "select"
    assert protractor_btn.isChecked() is False
    assert protractor_act.isChecked() is False
    assert win.lts_actions["protractor"].isChecked() is False


def test_position_texture_rail_button_invokes_begin_texture_position(win):
    pos_btn = _rail_button_for(win, win.position_texture_act)

    # 1. Safely handles clicking when nothing is selected
    assert win.is_texture_positioning() is False
    QTest.mouseClick(pos_btn, Qt.LeftButton)
    _settle()
    assert win.is_texture_positioning() is False

    # 2. With a textured building selected, enters active 4-pin texture position session
    prj = win.project
    b = prj.add_building(box(0, 0, 8, 6), 4.0)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:32, :32] = (220, 60, 60)
    img[:32, 32:] = (60, 200, 80)
    img[32:, :32] = (60, 90, 220)
    img[32:, 32:] = (230, 200, 50)
    prj.building_textures[b.id] = {"walls": SurfaceTexture(img, 4.0, 4.0, "Checkered")}
    win._after_model_change(select=[b.id])
    _settle()

    QTest.mouseClick(pos_btn, Qt.LeftButton)
    _settle()

    assert win.is_texture_positioning() is True
    assert win._texpos_state is not None
    assert win._texpos_state["target_kind"] == "building"
    assert win._texpos_state["bid"] == b.id
    assert win._texpos_state["pin_state"].fixed_mode is True

    # Cancel cleans up cleanly
    assert win.cancel_texture_position() is True
    assert win.is_texture_positioning() is False


def test_import_image_face_shared_with_file_menu_and_invokes_handler(win, monkeypatch, tmp_path):
    file_menu = _submenu(win, "File")
    file_actions = file_menu.actions()

    # Exact single shared QAction between win.rail and File -> Import Image on Face…
    assert file_actions.count(win.import_image_face_act) == 1
    matching_by_text = [a for a in file_actions if "import image on face" in a.text().lower()]
    assert matching_by_text == [win.import_image_face_act]

    rail_btn = _rail_button_for(win, win.import_image_face_act)
    assert rail_btn.defaultAction() is win.import_image_face_act

    # Clicking the rail button invokes import_image_on_face
    calls = []
    real_import = win.import_image_on_face

    def _spy(path=None):
        calls.append(path)
        return True

    monkeypatch.setattr(win, "import_image_on_face", _spy)
    QTest.mouseClick(rail_btn, Qt.LeftButton)
    _settle()
    assert calls == [None]

    # Triggering via File menu invokes the same shared action
    win.import_image_face_act.trigger()
    _settle()
    assert calls == [None, None]

    # End-to-end check with mocked file dialog enters active image placement mode cleanly
    monkeypatch.setattr(win, "import_image_on_face", real_import)
    img_path = tmp_path / "facade.png"
    Image.fromarray(np.full((32, 64, 3), 180, dtype=np.uint8)).save(img_path)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(img_path), "Images")),
    )

    QTest.mouseClick(rail_btn, Qt.LeftButton)
    _settle()
    assert win.is_placing_image() is True
    win._imgplace_cancel(quiet=True)
    assert win.is_placing_image() is False


def test_floorplan_pic_shared_with_file_menu_and_has_floorplan_svg_icon(win, monkeypatch):
    assert win.floorplan_pic_act.property("tablerIcon") == "floorplan"
    assert (th.ICON_DIR / "floorplan.svg").is_file()

    file_menu = _submenu(win, "File")
    file_actions = file_menu.actions()

    # Exact single shared QAction between win.rail and File -> Floor plan from a picture…
    assert file_actions.count(win.floorplan_pic_act) == 1
    matching_by_text = [a for a in file_actions if "floor plan from a picture" in a.text().lower()]
    assert matching_by_text == [win.floorplan_pic_act]

    rail_btn = _rail_button_for(win, win.floorplan_pic_act)
    assert rail_btn.defaultAction() is win.floorplan_pic_act

    from postterra_sketchmapper.ui import floorplan_dialog

    opened = []
    monkeypatch.setattr(floorplan_dialog, "open_floorplan_dialog", lambda w, *a, **kw: opened.append(w))

    QTest.mouseClick(rail_btn, Qt.LeftButton)
    _settle()
    assert opened == [win]


def test_light_and_dark_theme_retinting_keeps_all_four_icons_valid(win):
    light_pal = th.PALETTES["light"]
    dark_pal = th.PALETTES["dark"]

    def _check_tint(fg_hex: str, active_hex: str) -> dict[str, tuple[int, int, int]]:
        win.rail.retint(fg_hex, active_hex)
        _settle()
        expected_off = QtGui.QColor(fg_hex)
        expected_on = QtGui.QColor(active_hex)
        sample_rgbs: dict[str, tuple[int, int, int]] = {}
        for act, icon_name in _four_actions(win):
            btn = _rail_button_for(win, act)
            ico = btn.icon()
            assert not ico.isNull(), f"{icon_name} icon became null after retint({fg_hex}, {active_hex})"

            off_pixels = _painted_pixels(ico.pixmap(24, 24, QtGui.QIcon.Normal, QtGui.QIcon.Off), min_alpha=150)
            on_pixels = _painted_pixels(ico.pixmap(24, 24, QtGui.QIcon.Normal, QtGui.QIcon.On), min_alpha=150)
            assert off_pixels, f"{icon_name} Off pixmap is empty after retint"
            assert on_pixels, f"{icon_name} On pixmap is empty after retint"

            # Verify pixels actually adopt the requested theme tint
            assert any(
                abs(c.red() - expected_off.red()) <= 12
                and abs(c.green() - expected_off.green()) <= 12
                and abs(c.blue() - expected_off.blue()) <= 12
                for c in off_pixels
            ), f"{icon_name} Off pixels did not match {fg_hex}"
            assert any(
                abs(c.red() - expected_on.red()) <= 12
                and abs(c.green() - expected_on.green()) <= 12
                and abs(c.blue() - expected_on.blue()) <= 12
                for c in on_pixels
            ), f"{icon_name} On pixels did not match {active_hex}"

            first = min(off_pixels, key=lambda c: abs(c.red() - expected_off.red()) + abs(c.blue() - expected_off.blue()))
            sample_rgbs[icon_name] = (first.red(), first.green(), first.blue())
        return sample_rgbs

    light_rgbs = _check_tint(light_pal["text"], light_pal["accent_text"])
    dark_rgbs = _check_tint(dark_pal["text"], dark_pal["accent_text"])

    for _, icon_name in _four_actions(win):
        assert light_rgbs[icon_name] != dark_rgbs[icon_name], f"{icon_name} did not change color between light & dark"
