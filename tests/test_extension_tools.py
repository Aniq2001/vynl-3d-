"""The tools from SketchUp's Tools and Extensions menus, re-made in ui/extension_tools.py: they are in the window's
☰ menu (Tools, and a new Extensions menu), each picked tool takes the mouse, and the window hooks reach them."""
import pytest


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _menus(win) -> dict:
    return {a.menu().title().replace("&", ""): a.menu() for a in win.main_menu.actions() if a.menu() is not None}


def test_window_has_extension_tools_and_menu(win):
    from postterra_sketchmapper.ui.extension_tools import EXT_LABELS

    menus = _menus(win)
    assert "Extensions" in menus
    titles = list(menus)
    assert titles.index("Extensions") == titles.index("Tools") + 1
    for mode, label in EXT_LABELS.items():
        act = win.tool_actions[mode]
        assert act.text() == label
        act.trigger()
        assert win.click_mode == mode
