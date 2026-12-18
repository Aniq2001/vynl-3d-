"""3D Text as IngeTrazo's (ui/inge_text3d.py)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import batch5 as b5
from test_erase_edges import aim, px


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_letters_follow_the_mouse_then_stand_with_their_back_on_the_wall(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.t3d = {"text": "AB", "family": "Arial", "bold": True, "italic": False, "align": "left", "height": 0.5,
               "depth": 0.1, "colour": (44, 48, 56)}
    win.set_mode("text3d")
    assert win._last_hint == "Click to place the component (Esc cancels)"
    at = px(win, (4, 0, 2))
    win._su_draw_move(*at)
    assert "ig_t3d_preview" in win.plotter.actors
    n = len(prj._undo)
    assert win._text3d_click(*at)
    m = prj.models[-1]
    lo, hi = (np.asarray(v, float) for v in m.bounds())
    assert lo[1] == pytest.approx(-0.1, abs=0.01) and hi[1] == pytest.approx(0.0, abs=0.01)  # back on the wall, out 10 cm
    assert hi[2] - lo[2] == pytest.approx(0.5, rel=0.25)  # standing up
    assert win.click_mode == "select" and len(prj._undo) == n + 1 and "ig_t3d_preview" not in win.plotter.actors


def test_on_open_ground_the_letters_stand_up(win):
    aim(win, (0, -20, 6), (0, 0, 0))
    win.t3d = {"text": "A", "family": "Arial", "bold": True, "italic": False, "align": "left", "height": 1.0,
               "depth": 0.05, "colour": (44, 48, 56)}
    win.set_mode("text3d")
    assert win._text3d_click(*px(win, (0, 0, 0)))
    lo, hi = (np.asarray(v, float) for v in win.project.models[-1].bounds())
    assert lo[2] == pytest.approx(0.0, abs=0.02) and hi[2] > 0.8 and hi[1] - lo[1] < 0.1


def test_edit_from_the_right_click_and_unchanged_does_nothing(win, monkeypatch):
    win.t3d = {"text": "A", "family": "Arial", "bold": True, "italic": False, "align": "left", "height": 1.0,
               "depth": 0.05, "colour": (44, 48, 56)}
    m = win.place_3d_text((0, 0, 0), (0, -1, 0))
    win._set_selection(set(), {m.id})
    menu = QtWidgets.QMenu()
    win._ext_context_items(menu)
    assert any(a.text() == "Edit 3D Text…" for a in menu.actions())
    monkeypatch.setattr(QtWidgets.QDialog, "exec", lambda self: QtWidgets.QDialog.Accepted)
    n = len(win.project._undo)
    assert not win.edit_3d_text()  # the box as it was: nothing
    assert len(win.project._undo) == n
    from postterra_sketchmapper.ui import sketchup_tools as st

    monkeypatch.setattr(st.Text3DDialog, "settings", lambda self: dict(b5.text_of(win.project, m.id), text="B"))
    assert win.edit_3d_text() and b5.text_of(win.project, m.id)["text"] == "B"
