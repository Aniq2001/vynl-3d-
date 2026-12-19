"""The owner, 19 December: "fix the texture bug and it hard to paste texture of the roof if roof not selected".

Paint left and picked again (B) starts with Copy from Map / Face on: a click on a plain roof then "copied" its no
texture, so the copied map was lost and the click after that took paint off. Ctrl+Shift+V asked for a selection."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from shapely.geometry import box

from test_map_texture_copy import _add_geotiff_ground_model

from postterra_sketchmapper import map_piece as mp


@pytest.fixture
def win(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.synchronous = True
    w._may_close = lambda *a: True
    w.gm = _add_geotiff_ground_model(w.project, tmp_path, lock_group=True)
    w.b = w.project.add_building(box(-8, -5, 8, 5), height=6.0, base_z=0.0)
    w.project.build_3d()
    w._after_model_change()
    qapp.processEvents()
    yield w
    w.close()


def _roof(b):
    x, y = b.polygon.centroid.coords[0]
    return {"bid": b.id, "mid": None, "pos": np.array([x, y, b.roof_z]), "normal": np.array([0.0, 0.0, 1.0]),
            "obj": None, "cell": None, "part": None, "roof": False, "face_key": "roof:0"}


def _map(w):
    return {"bid": None, "mid": w.gm.id, "pos": np.array([15.0, 15.0, 0.0]), "normal": np.array([0.0, 0.0, 1.0]),
            "obj": None, "cell": None, "part": 0, "roof": False, "face_key": None}


def _click(w, hit, alt=False):
    iren = w.plotter.iren.interactor
    with mock.patch.object(w, "_model_hit", return_value=hit), mock.patch.object(w, "_alt_held", return_value=alt), \
            mock.patch.object(iren, "GetControlKey", return_value=0), \
            mock.patch.object(iren, "GetShiftKey", return_value=0):
        return w._paint_click(100, 100)


def _b(w):
    """Paint left for another tool, then picked again with its key."""
    w.set_mode("select")
    w.bld_list.clearSelection()
    w.tool_actions["paint"].trigger()


def _face(w, fk="roof:0"):
    return w.project.face_texture_at(w.b.id, face_key=fk)


def test_the_copied_map_pastes_on_a_plain_roof_after_b_again(win):
    _b(win)
    assert _click(win, _map(win)) and win.map_piece_active()
    _b(win)
    assert _click(win, _roof(win.b))  # one click, nothing selected
    assert mp.is_pinned(_face(win)) and not win._ig_default and win.map_piece_active()
    assert _click(win, _roof(win.b)) and mp.is_pinned(_face(win))  # another click never takes it off


def test_b_again_still_copies_a_map_or_a_painted_face(win):
    win.project.set_face_texture(win.b.id, "wall:0:0", np.full((4, 4, 3), 90, np.uint8), 1.0, 1.0, "Mine")
    _b(win)
    assert _click(win, _map(win))
    _b(win)
    wall = dict(_roof(win.b), face_key="wall:0:0", pos=np.array([0.0, -5.0, 3.0]), normal=np.array([0.0, -1.0, 0.0]))
    assert _click(win, wall) and win._custom_texture[0] == "Mine" and _face(win, "wall:0:0").name == "Mine"
    _b(win)
    assert _click(win, _map(win)) and win.map_piece_active()


def test_alt_or_the_eyedropper_on_a_plain_face_still_takes_default(win):
    _b(win)
    _click(win, _map(win))
    _b(win)
    _click(win, _roof(win.b), alt=True)
    assert win._ig_default and _face(win) is None
    _click(win, _map(win), alt=True)
    win.toggle_eyedropper() if not win._sample_pick_mode else None
    _click(win, _roof(win.b))
    assert win._ig_default and _face(win) is None


def test_with_nothing_copied_yet_a_plain_roof_is_not_painted(win):
    _b(win)
    _click(win, _roof(win.b))
    assert _face(win) is None


@pytest.mark.parametrize("choose", ["same preset", "colour"])
def test_a_material_chosen_after_no_texture_paints(win, choose):
    win.choose_material("Brick")
    win.use_no_texture()
    win.choose_material("Brick") if choose == "same preset" else win.use_colour_material((10, 20, 30))
    _click(win, _roof(win.b))
    assert _face(win) is not None and _face(win).name == ("Brick" if choose == "same preset" else "Colour #0a141e")


def test_paste_texture_with_nothing_selected_takes_the_roof_under_the_mouse(win):
    _b(win)
    _click(win, _map(win))
    win.set_mode("select")
    win.bld_list.clearSelection()
    win._last_mouse = (100, 100)
    with mock.patch.object(win, "_model_hit", return_value=_roof(win.b)):
        with mock.patch.object(win, "_mouse_over_view", return_value=False):
            win.paste_texture_to_selection()
            assert _face(win) is None  # the mouse is on a panel: nothing is guessed
        with mock.patch.object(win, "_mouse_over_view", return_value=True):
            assert win.paste_texture_to_selection()
    assert mp.is_pinned(_face(win))
