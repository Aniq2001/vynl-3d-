"""Doors and windows stay on their wall while they are moved, and go off it with Alt (ui/shape_tools.py, opening_fit.py):
in Select and in Move, with the key as Qt gives it, and as the view shows it on the way."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import designs as ds, opening_fit, solid
from postterra_sketchmapper.loaders import MeshPart
from test_face_editing import box_model, event, win  # noqa: F401 (win is a fixture)
from test_more_drawing import look, made, px, said  # noqa: F401 (made is a fixture)

S = (0.0, -1.0, 0.0)


def prj_bounds(prj, gid):
    pts = prj._items_points(*prj.group_items(gid))
    return pts.min(axis=0), pts.max(axis=0)


@pytest.fixture(params=["movebld", "select"])
def moving(win, monkeypatch, request):  # noqa: F811
    """A building with a south wall at y = 0, another one further back, and drag(group, (to, alt), ...): the group
    pressed on its front and the mouse taken to each *to* (None: kept still) with the Alt key down or up. It gives how
    far the group was moved each time; the view has to show it there."""
    prj = win.project
    win.snap.setCurrentIndex(max(0, win.snap.findData(0.0)))
    prj.add_building(box(0, 0, 8, 5), 3, base_z=0.0)
    prj.add_building(box(10, 2, 16, 5), 3, base_z=0.0)
    held, view = {"alt": False}, {}  # view: where the drags are seen from (look)
    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers",
                        staticmethod(lambda: Qt.AltModifier if held["alt"] else Qt.NoModifier))

    def window(x=3.0, z=1.0, cut=False):
        """1 x 1 m, standing 10 cm out of the wall."""
        name = f"Win{len(prj.groups)}"
        v, f, _ = solid.Solid.from_prism(box(20, 20, 21, 20.1), 0, 1).triangles()
        m = prj._add_geo_model(name, [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name=name)], "x")
        prj.make_component([], [m.id], name, glue="vertical", cut_opening=cut)
        a, axis = prj.glue_matrix(name, (x, 0, z), S)
        g = prj.place_component(name, a, glue_axis=axis)
        prj.move_items([], prj.group_items(g.id)[1], 0, -.1, 0)
        prj.group(g.id).matrix[1, 3] = 0.0
        return shown(g)

    def design(key, x=3.0, z=1.5):
        return shown(ds.place_in_wall(prj, key, prj.buildings[0].id, (x, 0, z), S)[1])

    def shown(g):
        win._after_model_change()
        win.plotter.camera.is_set = True  # (else the first drawing turns to a view of its own, in the middle of a drag)
        return g.id

    def bounds(gid):
        return prj_bounds(prj, gid)

    def drag(gid, *steps):
        win.set_mode("select")
        win.select_group(gid)
        look(win, **{k: v for k, v in view.items() if k != "parallel"})
        if "parallel" in view:
            win.plotter.camera.SetParallelProjection(True)
            win.plotter.camera.SetParallelScale(view["parallel"])
        if request.param != "select":
            win.set_mode(request.param)
        at, hi = bounds(gid)
        x, y = px(win, ((at[0] + hi[0]) / 2, at[1], (at[2] + hi[2]) / 2))
        held["alt"], moves = steps[0][1], []
        event(win, x, y)
        assert win._begin_select_move(x, y) if request.param == "select" else win._begin_drag(x, y)
        for to, alt in steps:
            if alt != held["alt"]:  # (Qt still says the old thing while the key's own event is handled)
                kind = QtCore.QEvent.KeyPress if alt else QtCore.QEvent.KeyRelease
                win._nudge_keys.eventFilter(win.plotter.interactor, QtGui.QKeyEvent(kind, Qt.Key_Alt, Qt.NoModifier))
                held["alt"] = alt
            if to is not None:
                x, y = px(win, to)
                event(win, x, y)
                win._drag_update(x, y)
            assert (set(win._drag["ids"]), set(win._drag["mids"])) == prj.group_items(gid), "the window is what is held"
            moves.append(bounds(gid)[0] - at)
            assert np.allclose(win._drag["last"], moves[-1], atol=1e-6)
            fast = win._drag.get("_gpu_session")
            if fast is not None and fast.active:
                assert np.allclose(fast._last_mat[:3, 3], moves[-1], atol=1e-6), "the view shows it somewhere else"
        win._end_drag()
        held["alt"] = False
        return np.array(moves)

    def wall(gid):
        """(the number of the building it is on, how deep in the wall), or None."""
        w = opening_fit.wall_of(prj, prj.group(gid))
        return None if w is None else ([b.id for b in prj.buildings].index(w[0]), round(float(w[2]), 6))

    def undo():
        prj.undo()
        win._after_model_change()

    return SimpleNamespace(win=win, prj=prj, window=window, design=design, drag=drag, wall=wall, undo=undo, view=view)


def test_a_window_stays_on_its_wall(moving):
    for gid in (moving.window(), moving.window(5, cut=True), moving.design("window_casement", 1.2)):
        moves = moving.drag(gid, ((3, -2, 1), False), ((6, 0, 2), False), ((4, -1, 1.5), False), ((3.5, 9, 6), False))
        assert np.abs(moves[:, 1]).max() < 1e-9 and np.abs(moves).max() > .3
        assert "along its wall" in said(moving.win) and "hold Alt to move it freely" in said(moving.win)
        moving.undo()


def test_a_window_follows_the_mouse_along_its_wall(moving):
    """Also one that cuts its opening (its hole goes with it, and the mouse is over the hole), and one in a recess (the
    mouse is over the recess, then past it)."""
    for gid, x in ((moving.window(.5), 1), (moving.window(2.7, cut=True), 3.2),
                   (moving.design("window_casement", 5.8), 5.8)):
        for alt in (False, True):
            moves = moving.drag(gid, *(((x + .1 + .15 * i, 0, 1.5 + .05 * i), alt) for i in range(6)))
            assert np.abs(moves[:, 1]).max() < 1e-6 and moving.wall(gid) == (0, 0)
            steps = np.diff(moves, axis=0)
            assert np.allclose(steps, steps[0], atol=.02) and steps[0][0] > .1 and steps[0][2] > .02
            moving.undo()


def test_a_door_is_not_pushed_into_its_own_opening(moving):
    gid = moving.design("door_panel", 3, 0)
    moves = moving.drag(gid, *(((3 + .1 * i, 0, 1), True) for i in range(1, 9)))
    assert np.abs(moves[:, 1]).max() < 1e-6 and np.all(np.diff(moves[:, 0]) > .05) and moving.wall(gid) == (0, 0)


def test_alt_moves_a_window_off_its_wall(moving):
    gid = moving.window()
    move, = moving.drag(gid, ((3.5, -4, 0), True))  # over open ground
    assert move[1] < -.5 and moving.wall(gid) is None


def test_alt_pressed_and_let_go_in_a_move(moving):
    """At once, with the mouse still too."""
    gid = moving.window()
    moves = moving.drag(gid, ((3.5, -4, 0), False), (None, True), (None, False), ((4, -4, 0), True), ((4, -3, 0), False))
    assert np.all(moves[[1, 3], 1] < -.5) and np.abs(moves[[0, 2, 4], 1]).max() < 1e-9


def test_a_window_held_with_alt_sits_on_another_wall(moving):
    gid = moving.window()
    move, = moving.drag(gid, ((13, 2, 1.5), True))
    assert move[1] == pytest.approx(2, abs=1e-6) and moving.wall(gid) == (1, 0)
    move, = moving.drag(gid, ((14, 2, 1.5), False))  # and it is glued to that one now
    assert abs(move[1]) < 1e-9 and move[0] > .3 and moving.wall(gid) == (1, 0)


def test_a_window_held_with_alt_over_another_one_is_on_the_wall_beside_it(moving):
    gid, other = moving.window(), moving.window(5.5)
    move, = moving.drag(gid, ((6, -.1, 1.0), True))
    assert abs(move[1]) < 1e-6 and moving.wall(gid) == (0, 0)
    beside = prj_bounds(moving.prj, other)[0][0] - prj_bounds(moving.prj, gid)[1][0]
    assert move[0] > 1 and -1e-3 < beside < .01  # (models don't overlap: it stops at the other one)


def test_a_window_held_with_alt_over_a_crate_stops_at_it(moving):
    prj, gid = moving.prj, moving.window()
    for x, y0, y1 in ((4, -3, -2), (6, -.4, 0)):  # a crate, and one against the wall
        crate = box_model(prj, box(x, y0, x + 1.5, y1), 0, 2)
        moving.win._after_model_change()
        move, = moving.drag(gid, ((x + .7, y0, 1.2), True))
        assert np.abs(move).max() > .3 and move[1] < 1e-6  # (not into the wall behind it)
        lo, hi = prj_bounds(prj, gid)
        a, b = crate.bounds()
        assert np.any(hi < np.add(a, 2e-3)) or np.any(lo > np.subtract(b, 2e-3)), "it is in the crate"
        moving.undo()


def test_a_building_that_is_not_shown_does_not_catch_the_window(moving):
    prj, gid = moving.prj, moving.window()
    b = prj.add_building(box(-20, -8, 30, -6), 10, base_z=0.0)
    prj.add_layer("Off")
    prj.building(b.id).layer = "Off"
    prj.set_layer_visible("Off", False)
    assert b.id in prj.hidden_items()[0]
    moving.win._after_model_change()
    move, = moving.drag(gid, ((5, 0, 1.5), True))
    assert abs(move[1]) < 1e-6 and moving.wall(gid) == (0, 0)


def test_seen_from_the_top_a_window_keeps_its_height(moving):
    """The mouse looks along the wall there: a pixel across it would be metres up or down."""
    gid = moving.window()
    moving.view.update(eye=(4, -1, 40), at=(4, -.9, 0))
    moves = moving.drag(gid, *(((4 + .3 * i, -.1 - .1 * (i % 3), 2), False) for i in range(6)))
    assert np.abs(moves[:, 1]).max() < 1e-9 and np.abs(moves[:, 2]).max() < .05 and moves[-1][0] > 1


@pytest.mark.parametrize("eye", [(-6, -2, 1.7), (-12, -2.5, 1.7), (-6, -2.5, 9), (15, -1, 3)])
def test_seen_along_the_street_a_window_follows_the_mouse(moving, eye):
    """6 to 11 degrees to the wall: a pixel is some centimetres of wall there. It nearly stood still."""
    gid = moving.window(4)
    moving.view.update(eye=eye, at=(4.5, -.1, 1.5))
    moves = moving.drag(gid, *(((4.5 + .5 * i, -.1, 1.5), False) for i in range(1, 5)))
    assert np.allclose(moves, [(.5 * i, 0, 0) for i in range(1, 5)], atol=.1)


def test_seen_from_nearly_above_a_window_slides_level_under_the_mouse(moving):
    gid = moving.window()
    moving.view.update(eye=(0, -2, 12), at=(3.5, -.1, 1.5))
    moves = moving.drag(gid, *(((3.5 + .5 * i, -.1, 1.5), False) for i in range(1, 5)))
    assert np.allclose(moves, [(.5 * i, 0, 0) for i in range(1, 5)], atol=.06) and np.abs(moves[:, 2]).max() < 1e-9


def test_a_window_slides_in_parallel_projection_far_from_the_middle_of_the_view(moving):
    gid = moving.window()
    moving.view.update(eye=(4, -16, 40), at=(4, -15.9, 0), parallel=25)
    moves = moving.drag(gid, *(((3.5 + .5 * i, -.1, 1.5), False) for i in range(1, 5)))
    assert np.allclose(moves[:, 0], [.5, 1, 1.5, 2], atol=.08)
    assert np.abs(moves[:, 1:]).max() < 1e-6


def test_a_big_door_stays_out_of_its_own_recess_with_alt(moving):
    """An opening of 3 m or more both ways is no doorway, but it is this one's own."""
    prj = moving.prj
    b = prj.add_building(box(-14, 0, -2, 6), 8, base_z=0.0)
    moving.view.update(eye=(-6, -20, 5), at=(-8, 0, 2))
    for key in ("ch_timber_porch", "ch_fluted_porch"):
        gid = ds.place_in_wall(prj, key, b.id, (-8, 0, 0), S)[1].id
        moving.win._after_model_change()
        moving.win.plotter.camera.is_set = True
        at = sum(prj_bounds(prj, gid)) / 2
        moves = moving.drag(gid, ((at[0] + .01, 0, at[2]), False), (None, True), ((at[0] + .3, 0, at[2]), True))
        assert np.abs(moves[:, 1]).max() < 1e-6, key
        moving.undo(), moving.undo()


def test_a_window_at_the_back_of_a_niche_stays_there_with_alt(moving):
    """Niches 30 cm deep: pressing Alt took it out to the front of the wall, into the air."""
    prj, bid = moving.prj, moving.prj.buildings[0].id
    for x in (.5, 4.5):
        prj.draw_on_face(bid, (x + 1.2, 0, 1.2), S, [(x, 0, .3), (x + 2.5, 0, .3), (x + 2.5, 0, 2.7), (x, 0, 2.7)])
        prj.push_pull_face(bid, (x + 1.2, 0, 1.2), S, -.3)
    gid = moving.window(1)
    prj.move_items([], prj.group_items(gid)[1], 0, .3, 0)
    moving.win._after_model_change()
    assert moving.wall(gid) == (0, 0)
    moves = moving.drag(gid, ((1.6, .2, 1.5), False), (None, True), ((1.9, .2, 1.6), True), ((5.6, .2, 1.5), True),
                        ((3.7, 0, 1.5), True))
    assert np.abs(moves[:4, 1]).max() < 1e-6 and moves[3][0] > 3  # in its own niche, and in the other one
    assert moves[4][1] == pytest.approx(-.3, abs=1e-6)  # on the wall between them


@pytest.mark.parametrize("eye", [(-20, -.1, 1.5), (28, -.1, 1.5)])
def test_in_an_exact_side_view_a_window_goes_up_and_down(moving, eye):
    """The wall is a line there: it did not move at all."""
    gid = moving.window(4)
    moving.view.update(eye=eye, at=(4.5, -.1, 1.5), parallel=5)
    moves = moving.drag(gid, *(((4.5, -.1 - .3 * i, 1.5 + .4 * i), False) for i in (1, 2, -1)))
    assert np.allclose(moves, [(0, 0, .4), (0, 0, .8), (0, 0, -.4)], atol=.03)


def test_in_the_front_view_a_window_is_raised_whatever_the_3d_view_looks_at(moving, monkeypatch):
    gid, win = moving.window(), moving.win
    moving.view.update(eye=(4, -1, 40), at=(4, -.9, 0))
    front = SimpleNamespace(GetActiveCamera=lambda: SimpleNamespace(
        GetParallelProjection=lambda: 1, GetDirectionOfProjection=lambda: (0, 1, 0), GetPosition=lambda: (4, -50, 1)))
    d = {"pos": np.array((3.5, -.1, 1.5))}
    monkeypatch.setattr(win, "_renderer_at", lambda x, y: front)
    at = win._freemove_on_wall(d, 5, 5, np.array((3.8, -50, 2.4)), np.array((0., 1, 0)), np.array(S))
    assert gid and np.allclose(at, (3.8, -.1, 2.4))


def test_a_skylight_seen_along_its_slope_slides_level(moving):
    """From the street a few pixels were metres up the roof."""
    n = np.array((0, -np.sin(np.radians(25)), np.cos(np.radians(25))))
    pos, eye = np.array((4., 2.4, 7.12)), np.array((4., -12, 1.7))
    moving.view.update(eye=tuple(eye), at=tuple(pos))
    look(moving.win, **moving.view)
    d = {"pos": pos}
    for right, up in ((0, 0), (0, .3), (1, .3), (1, -.2)):
        ray = pos + (right, 0, up) - eye
        at = moving.win._freemove_on_wall(d, 5, 5, eye, ray / np.linalg.norm(ray), n)
        assert np.allclose(at, pos + (right, 0, 0), atol=.03)


def test_the_snap_step_rounds_a_move_along_the_wall(moving):
    gid, snap = moving.window(), moving.win.snap
    snap.setCurrentIndex(snap.findData(.5))
    for view in ({}, {"eye": (4, -1, 40), "at": (4, -.9, 0)}):
        moving.view.update(view)
        moves = moving.drag(gid, *(((3.5 + dx, -.1, 1.5), False) for dx in (.33, .62, 1.13, 1.41)))
        assert np.allclose(moves[:, 0], (.5, .5, 1, 1.5)) and np.abs(moves[:, 1:]).max() < 1e-9
        moving.undo()


def test_along_a_long_street_front_it_does_not_stop_half_way(moving):
    prj = moving.prj
    prj.add_building(box(-60, 0, -5, 5), 3, base_z=0.0)
    gid = moving.window(-50)
    moving.view.update(eye=(-60, -2.6, 1.7), at=(-45, -.1, 1.5))
    moves = moving.drag(gid, *(((-49.5 + dx, -.1, 1.5), False) for dx in (5, 15, 25, 35)))
    assert np.allclose(moves[:, 0], (5, 15, 25, 35), atol=1.2)


def test_a_window_with_a_surround_stays_out_of_the_next_ones_opening(moving):
    """A frame drawn round it, 8 cm proud of the wall, made it look like a window in a niche."""
    prj, bid = moving.prj, moving.prj.buildings[0].id
    gid, _next = moving.design("window_casement", 2), moving.design("window_casement", 6)
    lo, hi = prj_bounds(prj, gid)
    ring = [(lo[0] - .15, 0, lo[2] - .15), (hi[0] + .15, 0, lo[2] - .15), (hi[0] + .15, 0, hi[2] + .15),
            (lo[0] - .15, 0, hi[2] + .15)]
    prj.draw_on_face(bid, (lo[0] - .1, 0, lo[2] - .1), S, ring)
    prj.push_pull_face(bid, (lo[0] - .1, 0, lo[2] - .1), S, .08)
    moving.win._after_model_change()
    moves = moving.drag(gid, *(((x, 0, 1.5), True) for x in (4.2, 5.8, 6, 6.3)))
    assert np.abs(moves[:, 1]).max() < 1e-6


def test_a_glued_block_goes_up_its_wall_and_off_it(moving):
    """A component of drawn blocks only: no model in it."""
    prj = moving.prj
    block = prj.add_building(box(3, -.2, 4, 0), 1, base_z=1.0)
    prj.make_component([block.id], [], "Block", glue="vertical")
    g = next(g for g in prj.groups if prj.group_items(g.id)[0])
    moving.win._after_model_change()
    moving.win.plotter.camera.is_set = True
    for alt in (False, True):
        move, = moving.drag(g.id, ((4.5, 0, 2), alt))
        assert abs(move[1]) < 1e-6 and move[0] > .5 and move[2] > .3 and moving.wall(g.id)[0] == 0
        moving.undo()


def test_a_window_off_its_wall_sits_on_the_wall_it_is_moved_to(moving):
    gid = moving.window()
    moving.drag(gid, ((3.5, -4, 0), True))
    moving.drag(gid, ((5, 0, 1.8), False))
    assert moving.wall(gid) == (0, 0)


def test_alt_with_free_3d_off(moving, monkeypatch):
    monkeypatch.setattr(moving.win, "_free_3d", False)
    gid = moving.window()
    moves = moving.drag(gid, ((3.8, 0, 1.6), True), ((4, 0, 2), True))
    assert np.abs(moves[:, 1]).max() < 1e-6 and moves[1][2] > .3 and moving.wall(gid) == (0, 0)


def test_alt_still_lifts_other_things(moving):
    crate = box_model(moving.prj, box(3, -4, 4, -3), 0, 1)
    moving.win._after_model_change()
    moving.win.plotter.camera.is_set = True
    g = moving.prj.make_group([], [crate.id])
    moves = moving.drag(g.id, ((3.5, -4, 2), True), ((5, -4, 1.5), True))
    assert np.abs(moves[:, :2]).max() < 1e-9 and moves[0][2] > .5


# ------------------------------------------------- "models cannot overlap" (overlap.py): a window is meant to be in it
@pytest.mark.parametrize("kind", ["cut", "on the wall", "window_casement", "door_panel"])
def test_a_window_in_its_wall_is_not_stopped_by_the_wall(moving, kind):
    win, prj = moving.win, moving.prj
    gid = moving.design(kind, 1.5) if "_" in kind else moving.window(1.5, cut=kind == "cut")
    win.set_mode("select")
    win.select_group(gid)
    look(win)
    at = prj_bounds(prj, gid)[0]
    assert win.nudge_selection(Qt.Key_Right, 5)
    a = prj_bounds(prj, gid)[0] - at
    assert np.abs(a).max() == pytest.approx(.5) and "overlap" not in said(win)
    win._last_drag = None
    assert win._freemove_typed("1,0,0")
    assert np.allclose(prj_bounds(prj, gid)[0] - at - a, (1, 0, 0), atol=1e-6)


@pytest.mark.parametrize("way", ["Ctrl+D", "Ctrl+V"])
@pytest.mark.parametrize("at, n", [((6, 0), S), ((0, 4), (-1.0, 0, 0)), ((12, 4), (1.0, 0, 0)), ((6, 8), (0, 1.0, 0))],
                         ids=["south", "west", "east", "north"])
def test_the_copy_of_a_window_is_right_beside_it(moving, at, n, way):
    """It came inside the house for a south or a west wall, and out behind it with the wall in its way."""
    from postterra_sketchmapper import designs as ds

    win, prj = moving.win, moving.prj
    b = prj.add_building(box(40, 0, 52, 8), 3.0)
    gid = ds.place_in_wall(prj, "window_casement", b.id, (at[0] + 40, at[1], 1.5), n)[1].id
    win._after_model_change()
    taken = [prj_bounds(prj, gid)]
    win.select_group(gid)
    if way == "Ctrl+V":
        win.copy_selection()
    for _ in range(3):  # to the right, and to the left when that is off the wall
        assert win.duplicate_selection() if way == "Ctrl+D" else win.paste_selection()
        copy, = win.selected_models
        new = next(g for g in prj.groups if copy in prj.group_items(g.id)[1])
        found = opening_fit.wall_of(prj, new)
        assert found is not None and found[0] == b.id and np.allclose(found[1], n)
        lo, hi = prj_bounds(prj, new.id)
        assert all(np.any(lo > d - 1e-6) or np.any(hi < c + 1e-6) for c, d in taken)  # not on one that is there
        assert min(np.abs(lo - c).max() for c, _d in taken) < 2 * (hi - lo).max()
        taken.append((lo, hi))


def _balcony(moving):
    from postterra_sketchmapper import designs as ds

    prj = moving.prj
    a = prj.add_building(box(40, 0, 48, 5), 6.0)
    b = prj.add_building(box(54, 0, 60, 5), 6.0)
    gid = ds.place_on_wall(prj, "balcony_glass", a.id, (48, 2.5, 3), (1.0, 0, 0))[0].id
    moving.win._after_model_change()
    return a.id, b.id, gid


def test_another_building_does_not_go_into_a_balcony(moving):
    win, prj = moving.win, moving.prj
    _a, b, gid = _balcony(moving)
    out = float(prj_bounds(prj, gid)[1][0])
    assert out > 48.5
    win._set_selection({b}, set())
    assert win._freemove_typed("-5.9,0,0") and "overlap" in said(win)
    assert prj.building(b).polygon.bounds[0] == pytest.approx(54)
    win._last_drag = None
    assert win._freemove_typed(f"{out - 54:.3f},0,0")  # as far as the balcony
    assert prj.building(b).polygon.bounds[0] == pytest.approx(out, abs=.002)
    n = len(prj.buildings)
    win.new_h.setValue(6.0)
    win._create_building(box(48, 0, 50, 5))
    assert len(prj.buildings) == n


def test_a_building_is_not_held_by_its_own_balcony(moving):
    win, prj = moving.win, moving.prj
    a, _b, _gid = _balcony(moving)
    win._set_selection({a}, set())
    assert win._freemove_typed("2,0,0") and "overlap" not in said(win)
    assert prj.building(a).polygon.bounds[0] == pytest.approx(42)


def test_a_balcony_slid_along_its_wall_stops_at_a_building_before_it(moving):
    win, prj = moving.win, moving.prj
    _a, _b, gid = _balcony(moving)
    wing = prj.add_building(box(48, 5, 53, 9), 6.0)
    prj.add_building(box(40, 5, 48, 9), 6.0)
    win._after_model_change()
    win.select_group(gid)
    was = prj_bounds(prj, gid)
    assert win._freemove_typed("0,3,0") and "overlap" in said(win)
    assert np.allclose(prj_bounds(prj, gid), was) and wing is not None


def test_a_door_off_its_wall_does_not_go_into_another_building(moving):
    win, prj = moving.win, moving.prj
    other = prj.add_building(box(2, -14, 8, -9), 3.0)
    gid = moving.design("door_panel", 3)
    win._after_model_change()
    win.select_group(gid)
    mids = prj.group_items(gid)[1]
    prj.move_items([], mids, 0, -4, 0)  # in the yard
    win._after_model_change()
    win.select_group(gid)
    win._last_drag = None
    was = prj_bounds(prj, gid)
    assert win._freemove_typed("0,-7,0") and "overlap" in said(win)
    assert np.allclose(prj_bounds(prj, gid), was) and other is not None
    win._last_drag = None
    assert win._freemove_typed("0,4,0") and "overlap" not in said(win)  # and back on its wall


def test_a_window_is_not_put_on_another_one(moving):
    from postterra_sketchmapper import overlap

    prj = moving.prj
    moving.window(1.5, cut=True)
    other = moving.window(5.0, cut=True)
    mids = prj.group_items(other)[1]
    assert overlap.check_new_items(prj, [], mids, allow_stack=False) == (True, 0.0, None)
    prj.move_items([], mids, -3.2, 0, 0)  # onto the first one: that is an overlap
    assert not overlap.check_new_items(prj, [], mids, allow_stack=False)[0]


def test_what_does_not_stick_to_a_wall_is_still_stopped_by_it(moving):
    from postterra_sketchmapper import overlap

    prj = moving.prj
    m = box_model(prj, box(3, -.5, 4, .5), 0, 1)
    assert not overlap.check_new_items(prj, [], [m.id], allow_stack=False)[0]
    gid = moving.window()
    mids = prj.group_items(gid)[1]
    prj.move_items([], mids, 0, .05, 0)
    assert overlap.check_new_items(prj, [], mids, allow_stack=False)[0]
    opening_fit.unglue(prj, [], mids)
    assert not overlap.check_new_items(prj, [], mids, allow_stack=False)[0]
