"""The owner, 19 December: B (Paint Bucket) brings the right panel up by itself, with the Textures box on it."""
import pytest

from test_paint_textures import win  # noqa: F401


def _press_b(win):
    win.tool_actions["paint"].trigger()  # what the B key and the Paint buttons run


def _up(win):
    return (win.scene_dock.isVisibleTo(win) and win.right_panel.active_page() == "scene"
            and win._ptx_box.isVisibleTo(win.scene_dock))


def test_b_is_the_paint_key(win):  # noqa: F811
    assert win.tool_actions["paint"].shortcut().toString() == "B"


@pytest.mark.parametrize("how", ["closed", "folded"])
def test_b_brings_back_the_panel(win, how):  # noqa: F811
    if how == "closed":
        win.scene_dock.hide()
    else:
        win.toggle_side_panels(win.scene_dock.side)
    assert not win.scene_dock.isVisibleTo(win)
    _press_b(win)
    assert win.click_mode == "paint" and _up(win)
    win.scene_dock.hide()
    _press_b(win)  # B again, already painting
    assert _up(win)


def test_b_turns_the_stickers_page_back_to_the_scene(win):  # noqa: F811
    win.show_sticker_workflow()
    assert win.right_panel.active_page() == "stickers"
    _press_b(win)
    assert _up(win) and win.tabs.currentIndex() != 2


def test_b_takes_the_place_of_another_panel_but_keeps_materials(win):  # noqa: F811
    win.open_panel("shapes")
    assert not win.scene_dock.isVisibleTo(win)
    _press_b(win)
    assert _up(win) and win.current_panel() is None
    win.open_panel("materials")
    _press_b(win)
    assert win.current_panel() == "materials"


def test_other_tools_and_painting_from_code_leave_a_closed_panel_closed(win):  # noqa: F811
    win.scene_dock.hide()
    win.tool_actions["line"].trigger()
    win.set_mode("paint")
    assert not win.scene_dock.isVisibleTo(win)
