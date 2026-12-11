"""Help > About: the version and the open-source parts (ui/about_dialog.py). Always on, no feature switch."""
import re
from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets

from postterra_sketchmapper import feedback, open_source
from postterra_sketchmapper.ui import about_dialog


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def menus(win) -> dict:
    return {a.menu().title().replace("&", ""): a.menu() for a in win.main_menu.actions() if a.menu() is not None}


def linked_files(html: str) -> list[Path]:
    return [Path(QtCore.QUrl(h).toLocalFile()) for h in re.findall(r'href="(file:///[^"]+)"', html)]


def test_about_lists_every_open_source_part_with_its_licence():
    html = about_dialog.about_html()
    assert "PostTerra SketchMapper" in html and feedback.app_version() in html
    assert "Made by PostTerra." in html and "Open-source parts" in html
    for name, licence, where in open_source.PARTS:
        assert name in html and licence in html
        if where.startswith("url:"):
            assert where[4:] in html


def test_licence_files_link_to_files_that_exist():
    files = linked_files(about_dialog.about_html())
    assert any(p.name == "LICENSE-openskp.txt" for p in files)
    assert all(p.is_file() for p in files)


def test_the_dialog(qapp):
    dlg = about_dialog.about_dialog(None)
    assert dlg.windowTitle() == "About PostTerra SketchMapper"
    browser = dlg.findChild(QtWidgets.QTextBrowser, "about_text")
    assert "Open-source parts" in browser.toPlainText()
    assert browser.openExternalLinks()


def test_help_menu_has_about(win):
    help_menu = menus(win)["Help"]
    assert "About SketchMapper…" in [a.text() for a in help_menu.actions()]
    win.about_act.trigger()  # synchronous: nothing opens
