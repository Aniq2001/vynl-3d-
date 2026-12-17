"""Flip by a click on one of three planes; Paste hangs on the mouse until a click."""
import numpy as np
import pytest
from shapely.geometry import Polygon

from test_click_drags import click, move, no_snap, one, win  # noqa: F401
from test_erase_edges import aim, box_model, px


def el(prj):
    return prj.add_building(Polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]), 3.0)


def test_flip_planes(win):
    prj = win.project
    b = el(prj)
    win._after_model_change(select=[])
    aim(win, (16, -22, 14), (3, 3, 1))
    win.lts_actions["flip"].trigger()
    assert win.click_mode == "flip" and not win._fp_rects
    assert win.click_at(*px(win, (1, 1, 3)))  # a click on a thing selects it
    win._fp_show()
    assert set(win._fp_rects) == {"x", "y", "z"} and "flip_x" in win.plotter.actors
    n = len(prj._undo)
    at = px(win, (3, -0.3, 3.3))  # on the red plane (x = 3), off the others
    win._su_draw_move(*at)
    assert win._fp_on == "x" and "red" in win.statusBar().currentMessage()
    assert win.click_at(*at)
    assert len(prj._undo) == n + 1 and prj.building(b.id).polygon.contains(Polygon([(4.5, 3), (5.5, 3), (5.5, 5)]))
    assert win.click_at(*at, ctrl=True)  # a copy, the first one stays
    assert len(prj.buildings) == 2 and len(prj._undo) == n + 2
    win.set_mode("select")
    assert "flip_x" not in win.plotter.actors


def test_flip_a_copy_upside_down(win):
    prj = win.project
    m = box_model(prj)
    win._after_model_change()
    win._set_selection(set(), {m.id})
    win.set_mode("flip")
    n = len(prj._undo)
    assert win._fp_flip("z", True)
    assert len(prj.models) == 2 and len(prj._undo) == n + 1 and prj.models[1].mirrored and not prj.models[0].mirrored


def test_paste_hangs_on_the_mouse(win):
    prj = win.project
    b = one(win)
    win._after_model_change(select=[b.id])
    aim(win, (10, -35, 40), (10, 3, 0))
    no_snap(win)
    assert win.copy_selection()
    n, redo = len(prj._undo), len(prj._redo)
    win.paste_act.trigger()
    assert len(prj.buildings) == 2 and win._drag_held() is not None and "click where" in win.statusBar().currentMessage()
    move(win, px(win, (14, 2, 0)))
    move(win, px(win, (15, 3, 0)))
    assert np.allclose(prj.buildings[1].polygon.bounds[:2], (15, 3), atol=0.1)
    win.escape_pressed()
    assert len(prj.buildings) == 1 and len(prj._undo) == n and len(prj._redo) == redo and win.click_mode == "select"
    win.paste_act.trigger()
    move(win, px(win, (14, 2, 0)))
    click(win, px(win, (15, 3, 0)))
    assert len(prj.buildings) == 2 and len(prj._undo) == n + 1 and win._drag is None and win.click_mode == "select"
    assert np.allclose(prj.buildings[1].polygon.bounds[:2], (15, 3), atol=0.1)
    assert np.allclose(prj.building(b.id).polygon.bounds, (0, 0, 10, 6))
    assert set(win._selection()[0]) == {prj.buildings[1].id}
    win.undo()
    assert len(prj.buildings) == 1
    assert win.paste_selection() and win._drag is None and len(prj.buildings) == 2  # scripts: at once
