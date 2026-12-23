"""The hole a ready-made door or window is set in goes with it (door_holes.py): moved, turned, scaled, copied, taken off
the wall and put on another one, in the project and with the mouse."""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
import shapely
from shapely import affinity
from shapely.geometry import box

from postterra_sketchmapper import designs as ds, door_holes, roofs, wall_hole
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.roofs import RoofSpec
from test_face_editing import win  # noqa: F401 (a fixture)
from test_more_drawing import made  # noqa: F401 (a fixture)
from test_window_on_wall import event, look, moving, prj_bounds, px  # noqa: F401 (moving is a fixture)

S, W = (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 12, 6), 3.2, base_z=0.0)
    p.add_building(box(0, 20, 12, 26), 3.2, base_z=0.0)
    return p


def put(prj, key="door_panel", x=3.0, z=1.6, k=0):
    b = prj.buildings[k]
    return ds.place_in_wall(prj, key, b.id, (x, b.polygon.bounds[1], z), S)[1].id


def move(prj, gid, *d, **kw):
    prj.move_items(*prj.group_items(gid), *d, **kw)


def holes(prj, k=0, n=S):
    """[x0, x1, z0, z1, how deep] of every pocket in the walls and the roof of building *k* that face *n*: along the
    wall, from low to high."""
    b, n, out = prj.buildings[k], np.asarray(n, float), []
    front = float((_solid_of(b).vertices @ n).max())
    along = np.cross((0.0, 0.0, 1.0), n)
    for s in (_solid_of(b), None if b.roof is None else b.roof.solid):
        if s is None:
            continue
        assert s.is_closed()
        for f in range(len(s.faces)):
            P = s.vertices[s.faces[f][0]]
            deep = front - float(P[0] @ n)
            if s.normal(f) @ n > .999 and 1e-6 < deep < 1.5:
                a = P @ along
                out.append((a.min(), a.max(), P[:, 2].min(), P[:, 2].max(), deep))
    return [tuple(round(float(c), 6) for c in h) for h in sorted(out)]


def hole_of(prj, gid):
    """The hole that the door or window *gid* needs in a wall that faces south."""
    from postterra_sketchmapper.room_ops import wall_designs

    key, vals = next((k, v) for g, k, v in wall_designs(prj) if g.id == gid)
    m = prj.group(gid).matrix
    P = m[:3, 3] + ds.opening_shape(key, vals) @ m[:3, [0, 2]].T
    k = np.linalg.norm(m[:3, 1])
    return tuple(round(float(c), 6) for c in (P[:, 0].min(), P[:, 0].max(), P[:, 2].min(), P[:, 2].max(),
                                              vals["depth"] * k))


def plain(prj, k=0):
    """Is building *k* its six faces again?"""
    return len(_solid_of(prj.buildings[k]).faces) == 6 and holes(prj, k) == []


# ---------------------------------------------------------------------------------------------- along the wall
@pytest.mark.parametrize("key", ["door_panel", "window_casement", "window_round", "window_lancet"])
def test_the_hole_goes_along_the_wall_with_the_door(prj, key):
    gid = put(prj, key)
    volume, faces = prj.buildings[0].solid.volume(), len(prj.buildings[0].solid.faces)
    was = holes(prj)
    assert was == [hole_of(prj, gid)]
    move(prj, gid, 4.0, 0.0)
    assert holes(prj) == [hole_of(prj, gid)] and holes(prj)[0][0] == pytest.approx(was[0][0] + 4)
    s = prj.buildings[0].solid
    assert s.volume() == pytest.approx(volume) and len(s.faces) == faces, "the wall is whole where the door was"
    assert len(prj.building_mesh.faces) and prj.building_mesh.vertices[:, 0].max() == pytest.approx(12)


def test_a_window_goes_up_with_its_hole(prj):
    gid = put(prj, "window_casement")
    move(prj, gid, 0.35, 0.0, 0.4)
    assert holes(prj) == [hole_of(prj, gid)]


def test_one_undo_puts_the_door_and_the_wall_back(prj):
    gid = put(prj)
    was, steps = holes(prj), len(prj._undo)
    move(prj, gid, 4.0, 0.0)
    now = holes(prj)
    assert len(prj._undo) == steps + 1
    prj.undo()
    assert holes(prj) == was == [hole_of(prj, gid)]
    prj.redo()
    assert holes(prj) == now == [hole_of(prj, gid)] != was


def test_the_steps_of_a_drag_do_not_add_up(prj):
    gid = put(prj)
    other = put(prj, "window_casement", 9.5)
    was, base = prj.building(prj.buildings[0].id), prj.item_pose(*prj.group_items(gid))
    for dx, dy in ((.1, 0), (1, 0), (3, 0), (0, -4), (0, 20), (2, 0)):
        move(prj, gid, dx, dy, checkpoint=False, base=base)
    assert holes(prj) == sorted([hole_of(prj, gid), hole_of(prj, other)]) and plain(prj, 1)
    move(prj, gid, 0, 0, checkpoint=False, base=base)
    assert prj.buildings[0].solid.faces == was.solid.faces, "back where it was, nothing has changed"
    assert np.array_equal(prj.buildings[0].solid.vertices, was.solid.vertices)


def test_the_holes_of_the_others_stay(prj):
    gids = [put(prj, "window_casement", x) for x in (1.5, 4.0, 6.5)]
    for d in (5.0, -4.5):  # past the last one, then back into the gap
        move(prj, gids[1], d, 0.0)
        assert holes(prj) == sorted(hole_of(prj, g) for g in gids)


def test_doors_moved_together_take_all_their_holes(prj):
    a, b = put(prj, "door_panel", 2.0), put(prj, "window_casement", 5.0)
    (_, ma), (_, mb) = prj.group_items(a), prj.group_items(b)
    prj.move_items([], ma | mb, 3.0, 0.0)  # the door comes to where the window was
    assert holes(prj) == sorted([hole_of(prj, a), hole_of(prj, b)])


# ---------------------------------------------------------------------------------------------- off it, on another one
def test_off_the_wall_the_wall_is_whole_again(prj):
    gid = put(prj)
    move(prj, gid, 0.0, -3.0)
    assert plain(prj)
    move(prj, gid, 1.0, 3.0)
    assert holes(prj) == [hole_of(prj, gid)], "and back in it there is a hole again"


def test_the_door_put_in_another_building(prj):
    gid = put(prj)
    move(prj, gid, 2.0, 20.0)
    assert plain(prj) and holes(prj, 1) == [hole_of(prj, gid)]


def test_the_door_turned_onto_the_next_wall(prj):
    gid = put(prj)
    prj.rotate_items(*prj.group_items(gid), -90, origin=(0.0, 0.0))
    move(prj, gid, 0.0, 6.0)
    assert holes(prj) == []
    west = holes(prj, 0, W)
    assert len(west) == 1 and west[0][1] - west[0][0] == pytest.approx(1.0) and west[0][4] == pytest.approx(.2)


def test_a_mirrored_door_has_its_hole(prj):
    gid = put(prj, "door_panel", 3.0)
    prj.mirror_items(*prj.group_items(gid), (6, 0), (6, 6), keep_original=False)
    assert holes(prj) == [hole_of(prj, gid)] and holes(prj)[0][0] == pytest.approx(8.5)


def test_a_scaled_window_has_a_hole_of_its_size(prj):
    gid = put(prj, "window_casement", 6.0)
    was = holes(prj)[0]
    prj.scale_items(*prj.group_items(gid), 0.5, origin=(6.0, 0.0))
    now = holes(prj)
    assert now == [hole_of(prj, gid)] and now[0][1] - now[0][0] == pytest.approx((was[1] - was[0]) / 2)


def test_the_house_moved_with_its_door(prj):
    gid = put(prj)
    was = prj.buildings[0].solid
    bids, mids = prj.group_items(gid)
    prj.move_items({prj.buildings[0].id}, mids, 5.0, 1.0)
    now = prj.buildings[0].solid
    assert now.faces == was.faces and np.allclose(now.vertices - was.vertices, (5, 1, 0))
    b = prj.buildings[0].polygon.bounds
    assert b[:2] == pytest.approx((5, 1)) and holes(prj) == [hole_of(prj, gid)]


def test_a_door_without_a_hole_gets_one_where_it_is_put(prj):
    """As in designs saved when the hole still stayed behind: the door is in the wall, where nobody sees it."""
    gid = put(prj)
    b = prj.buildings[0]
    prj.buildings[0] = Project.add_building(Project(), box(0, 0, 12, 6), 3.2, base_z=0.0)
    prj.buildings[0].id = b.id
    prj._rebuild()
    assert plain(prj)
    move(prj, gid, 2.0, 0.0)
    assert holes(prj) == [hole_of(prj, gid)]


def test_a_door_on_the_end_of_its_wall_leaves_the_corner_whole(prj):
    """It hangs over the corner: what is on the wall is cut, and the building keeps its outline."""
    gid = put(prj, "door_panel", 3.0)
    move(prj, gid, -2.8, 0.0)  # from -0.3 to 0.7 m
    b = prj.buildings[0]
    assert b.polygon.equals(box(0, 0, 12, 6)) or b.polygon.symmetric_difference(box(0, 0, 12, 6)).area < 1e-9
    (x0, x1, z0, z1, deep), = holes(prj)
    assert 0 < x0 < .03 and x1 == pytest.approx(.7) and deep == pytest.approx(.2)
    move(prj, gid, 2.8, 0.0)
    assert holes(prj) == [hole_of(prj, gid)] and len(prj.buildings[0].solid.faces) == 11
    move(prj, gid, -3.6, 0.0)  # more than half of it past the corner
    assert plain(prj)


def test_a_thin_wall_is_cut_right_through_and_closed(prj):
    prj.add_building(box(0, 40, 12, 40.15), 3.2, base_z=0.0)
    gid = put(prj, "door_panel", 3.0, k=2)
    volume = prj.buildings[2].solid.volume()
    assert volume == pytest.approx((12 * 3.2 - 2.2) * .15)
    move(prj, gid, 5.0, 0.0)
    assert prj.buildings[2].solid.volume() == pytest.approx(volume) and prj.buildings[2].solid.is_closed()
    assert len(prj.buildings[2].solid.faces) == 10
    move(prj, gid, 0.0, -3.0)
    assert plain(prj, 2)


def test_a_line_drawn_on_the_wall_does_not_stop_the_hole(prj):
    b = prj.buildings[0]
    prj.split_face(b.id, (6.0, 0.0, 1.0), S, (6.0, 0.0, 0.0), (6.0, 0.0, 3.2))
    gid = put(prj, "door_panel", 3.0)
    move(prj, gid, 3.0, 0.0)  # half on one part of the wall and half on the other
    assert holes(prj) == [hole_of(prj, gid)]
    move(prj, gid, 3.0, 0.0)
    assert holes(prj) == [hole_of(prj, gid)]


def test_a_door_that_reaches_into_the_gable(prj):
    b = prj.buildings[0]
    prj.set_roof(b.id, RoofSpec("gable", pitch=45.0, overhang=0.3))
    whole = roofs.whole(prj.buildings[0]).volume()
    vals = {"width": 1.0, "height": 1.4, "depth": 0.2}
    g = ds.place_in_wall(prj, "window_casement", b.id, (0.0, 2.5, 3.2), W, vals)[1]
    walls, roof = len(prj.buildings[0].solid.faces), len(prj.buildings[0].roof.solid.faces)
    assert whole - roofs.whole(prj.buildings[0]).volume() == pytest.approx(.28, abs=1e-6)
    move(prj, g.id, 0.0, 1.0)
    b = prj.buildings[0]
    assert whole - roofs.whole(b).volume() == pytest.approx(.28, abs=1e-6)
    assert (len(b.solid.faces), len(b.roof.solid.faces)) == (walls, roof)
    prj.change_roof(b.id, pitch=40.0)
    assert prj.last_recut == (1, 0) and len(prj.buildings[0].roof.solid.zones) == 1, "the new roof has the hole too"
    move(prj, g.id, -4.0, 0.0)
    b = prj.buildings[0]
    assert len(b.solid.faces) == 6 and not b.roof.solid.zones and not b.solid.zones
    prj.change_roof(b.id, pitch=45.0)
    assert roofs.whole(prj.buildings[0]).volume() == pytest.approx(whole)


def test_a_locked_building_is_left_alone(prj):
    gid = put(prj)
    prj.add_layer("Fixed")
    prj.move_to_layer([prj.buildings[0].id], [], "Fixed")
    prj.set_layer_locked("Fixed", True)
    assert prj.locked_items()[0] == {prj.buildings[0].id}
    was = holes(prj)
    move(prj, gid, 4.0, 0.0)
    assert holes(prj) == was


def test_the_paint_of_the_wall_stays(prj):
    b = prj.buildings[0]
    gid = put(prj)
    prj.set_face_texture(b.id, prj.face_key_at(b.id, (9, 0, 1), S), np.full((8, 8, 3), 90, np.uint8), 1.0)
    paint = prj.building_face_textures[b.id][prj.face_key_at(b.id, (9, 0, 1), S)]
    for d in ((4.0, 0.0), (0.0, -3.0), (0.0, 23.0)):
        move(prj, gid, *d)
        front = prj.face_key_at(b.id, (9.8, 0, 1), S)
        assert prj.building_face_textures[b.id][front].image is paint.image
        assert [k for k in prj.building_face_textures[b.id] if k != front] == [], "only the wall is painted"
    assert not prj.building_face_textures.get(prj.buildings[1].id)


# ---------------------------------------------------------------------------------------------- copies
def test_a_copy_in_the_wall_has_a_hole_of_its_own(prj):
    gid = put(prj)
    prj.copy_items(*prj.group_items(gid), 2.5, 0.0)
    new = prj.groups[-1].id
    assert new != gid and holes(prj) == sorted([hole_of(prj, gid), hole_of(prj, new)])
    prj.undo()
    assert holes(prj) == [hole_of(prj, gid)]


def test_a_row_of_copies(prj):
    gid = put(prj, "window_casement", 1.5)
    prj.array_items(*prj.group_items(gid), 1, 5, 2.0, 0.0)
    assert len(holes(prj)) == 5 and holes(prj) == sorted(hole_of(prj, g.id) for g in prj.groups)


def test_a_copy_moved_away_from_the_door_it_was_made_on(prj):
    """As Move does with Ctrl: the copy is made on the door itself, then moved. The door keeps its hole."""
    gid = put(prj)
    was = holes(prj)
    prj.copy_items(*prj.group_items(gid), 0.0, 0.0)
    new = prj.groups[-1].id
    assert holes(prj) == was
    base = prj.item_pose(*prj.group_items(new))
    for dx in (.5, 1.5, 4.0):
        move(prj, new, dx, 0.0, checkpoint=False, base=base)
    assert holes(prj) == sorted([hole_of(prj, gid), hole_of(prj, new)])


def test_a_pasted_window_has_its_hole(prj):
    from postterra_sketchmapper.ui.clipboard_tools import duplicate_items

    gid = put(prj, "window_casement")
    duplicate_items(prj, *prj.group_items(gid), offset=(3.0, 0.0, 0.0))
    assert holes(prj) == sorted(hole_of(prj, g.id) for g in prj.groups) and len(prj.groups) == 2


def test_a_copy_of_the_house_with_its_door(prj):
    gid = put(prj)
    was = prj.buildings[0].solid
    prj.copy_items({prj.buildings[0].id}, prj.group_items(gid)[1], 30.0, 0.0)
    now = prj.buildings[-1].solid
    assert now.faces == was.faces and np.allclose(now.vertices - was.vertices, (30, 0, 0))


# ---------------------------------------------------------------------------------------------- with the mouse
def test_dragged_with_the_mouse_the_hole_is_under_the_door(moving, monkeypatch):
    """All the way, not only when it is let go: the door is set in the wall, and nobody would see it."""
    prj, seen = moving.prj, []
    real = moving.win._drag_update
    gid = moving.design("door_panel", 2.0, 0)

    def step(*a):
        out = real(*a)
        if moving.win._drag.get("last") is not None:
            x0, x1, z0, *rest = hole_of(prj, gid)
            seen.append((holes(prj), (x0, x1, max(z0, .01), *rest)))  # (the mouse went down a little: the foot stays)
        return out

    monkeypatch.setattr(moving.win, "_drag_update", step)
    moves = moving.drag(gid, *(((2.0 + .3 * i, 0, 1), False) for i in range(1, 9)))
    steps = np.diff(moves[:, 0])
    assert np.allclose(steps, .3, atol=.03), "it does not catch on its own hole"
    assert len(seen) >= 8 and all(h == [want] for h, want in seen)
    assert holes(prj) == [seen[-1][1]]
    moving.undo()
    assert holes(prj) == [hole_of(prj, gid)] and prj_bounds(prj, gid)[0][0] == pytest.approx(1.5, abs=.06)


def test_a_distance_typed_after_the_drag(moving):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("window_casement", 2.0, 1.5)
    x = prj_bounds(prj, gid)[0][0]
    moving.drag(gid, ((3, 0, 1.5), False), ((4, 0, 1.5), False))
    assert win_._freemove_typed("3, 0, 0")
    assert prj_bounds(prj, gid)[0][0] == pytest.approx(x + 3) and holes(prj) == [hole_of(prj, gid)]
    prj.undo()
    assert prj_bounds(prj, gid)[0][0] == pytest.approx(x) and holes(prj) == [hole_of(prj, gid)]


def test_dragged_off_with_alt_and_onto_the_wall_behind(moving):
    prj = moving.prj
    gid = moving.design("window_casement", 3.0, 1.5)
    moving.drag(gid, ((3, -3, 1.5), True), ((13, 2, 1.5), True))
    assert moving.wall(gid) == (1, 0) and plain(prj) and holes(prj, 1) == [hole_of(prj, gid)]


def test_a_typed_distance_that_is_refused_leaves_the_hole_with_the_door(moving):
    """Two windows would be on each other: it goes back, and so does the wall."""
    prj, win_ = moving.prj, moving.win
    gid, other = moving.design("window_casement", 1.5, 1.5), moving.design("window_casement", 6.0, 1.5)
    moving.drag(gid, ((2.5, 0, 1.5), False), ((3.5, 0, 1.5), False))
    now, was = holes(prj), sorted([hole_of(prj, gid), hole_of(prj, other)])
    assert now == was
    assert win_._typed_after_drag("4.4") and holes(prj) == was, "on the other window"
    assert win_._typed_after_drag("1.5")
    assert holes(prj) == sorted([hole_of(prj, gid), hole_of(prj, other)]) != was


@pytest.mark.parametrize("to", [5.0, 14.5])
def test_the_frame_round_the_door_goes_along(moving, to, monkeypatch):
    """On its own wall, and onto that of another house (all is drawn again there)."""
    prj, win_ = moving.prj, moving.win
    prj.add_building(box(11, 0, 19, 1.5), 3.2, base_z=0.0)
    gid = moving.design("window_casement", 2.0, 1.5)
    x, y = 0.0, 0.0
    real = win_._end_drag

    def look_first():
        nonlocal x, y
        x = win_.plotter.actors["model_highlight"].GetBounds()[0]  # (where the graphics card draws it)
        y = prj_bounds(prj, gid)[0][0]
        return real()

    monkeypatch.setattr(win_, "_end_drag", look_first)
    moving.drag(gid, ((3, 0, 1.5), False), ((to, 0, 1.5), to > 8), ((to + .5, 0, 1.5), to > 8))
    assert x == pytest.approx(y - .05, abs=.01) and y > to - 1
    assert holes(prj, 0 if to < 8 else 2) == [hole_of(prj, gid)]


@pytest.mark.parametrize("how", ["delete", "cut"])
def test_deleting_the_door_closes_its_hole(moving, how):
    prj, win_ = moving.prj, moving.win
    gid, other = moving.design("door_panel", 2.0, 0), moving.design("window_casement", 6.0, 1.5)
    win_.set_mode("select")
    win_.select_group(gid)
    win_.delete_selection() if how == "delete" else win_.cut_selection()
    assert prj.group(gid) is None and holes(prj) == [hole_of(prj, other)]
    prj.undo()
    assert holes(prj) == sorted([hole_of(prj, gid), hole_of(prj, other)])


def test_the_house_deleted_with_its_door(prj):
    gid = put(prj)
    prj.remove_items({prj.buildings[0].id}, prj.group_items(gid)[1], holes=True)
    assert len(prj.buildings) == 1 and plain(prj)


def test_a_row_of_windows_made_again(prj):
    from postterra_sketchmapper import copy_rows

    gid = put(prj, "window_casement", 1.5)
    prj.array_items(*prj.group_items(gid), 1, 4, 1.5, 0.0)
    row, = copy_rows._all(prj)
    for s in ({"cols": 3, "dx": 2.0}, {"cols": 6, "dx": 1.8}, {"cols": 2, "dx": 4.0}):
        copy_rows.change(prj, row["id"], **s)
        assert len(prj.groups) == s["cols"] and holes(prj) == sorted(hole_of(prj, g.id) for g in prj.groups), s


@pytest.mark.parametrize("t", [0.249, 0.262, 0.275, 0.5])
@pytest.mark.parametrize("key", ["window_rose", "window_star"])
def test_a_hole_over_the_eaves_of_a_turned_house_closes_too(key, t):
    """Pulling its back out with a boolean said no here now and then (the last digits didn't meet)."""
    p = Project()
    p.new_scene()
    ground = affinity.rotate(box(0, 0, 14, 7), 30, origin=(0, 0))
    p.add_building(ground, 2.56, base_z=0.0)
    house = p.buildings[0]
    p.set_roof(house.id, RoofSpec("gable", pitch=48.0, overhang=.3, turn=False))
    was = [(len(s.faces), s.volume()) for s in door_holes._solids(p.buildings[0]).values()]
    ring = np.asarray(ground.exterior.coords)
    a, b = ring[0], ring[1]
    n = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a) * (1 if ground.exterior.is_ccw else -1)
    gid = ds.place_in_wall(p, key, house.id, (*(a + (b - a) * t), 1.6), (*n, 0.0))[1].id
    assert all(s.volume() < v - .01 for s, (_f, v) in zip(door_holes._solids(p.buildings[0]).values(), was)), "both"
    move(p, gid, *(n * 4), 0.0)
    now = door_holes._solids(p.buildings[0]).values()
    assert all(s.is_closed() for s in now)
    assert [len(s.faces) for s in now] == [f for f, _v in was]
    assert [s.volume() for s in now] == pytest.approx([v for _f, v in was], abs=1e-6)


def test_the_end_of_the_house_is_no_side_of_the_hole():
    """A wide door hanging over the wall's end, the ground and the eaves: the whole end wall is in its outline."""
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 7, 14), 2.78, base_z=0.0)
    p.set_roof(p.buildings[0].id, RoofSpec("gable", pitch=48.0, overhang=.3, turn=False))
    was = [(len(s.faces), s.volume()) for s in door_holes._solids(p.buildings[0]).values()]
    gid = put(p, "door_shutter", 3.5, 1.3)
    for d in ((-2.2, 0, -.1), (4.4, 0, .05)):
        move(p, gid, *d)
        assert sum(s.volume() for s in door_holes._solids(p.buildings[0]).values()) < sum(v for _f, v in was) - .3
    move(p, gid, 0.0, -4.0, 0.0)
    now = door_holes._solids(p.buildings[0]).values()
    assert [len(s.faces) for s in now] == [f for f, _v in was]
    assert [s.volume() for s in now] == pytest.approx([v for _f, v in was], abs=1e-6)


@pytest.mark.parametrize("size", [(.3, .3, 2.0), (.3, 5.0, 1.5), (1.0, .1, .5)])
def test_a_post_smaller_than_the_door_stays_as_it_is(prj, size):
    """All of its sides are in the door's outline: they are no hole."""
    w, d, h = size
    prj.add_building(box(20, 0, 20 + w, d), h, base_z=0.2)
    gid = put(prj, "door_shutter")
    was = prj.buildings[2].solid
    g = prj.group(gid).matrix[0, 3]
    move(prj, gid, 20 + w / 2 - g, 0.0)
    move(prj, gid, 0.0, -5.0)
    move(prj, gid, 0.0, 5.0)
    prj.remove_items(*prj.group_items(gid), holes=True)
    now = _solid_of(prj.buildings[2])
    assert len(now.faces) == 6 and now.volume() == pytest.approx(_solid_of(prj.buildings[2]).volume())
    assert now.volume() == pytest.approx(w * d * h) and now.is_closed() and (was is None or len(was.faces) == 6)


@pytest.mark.parametrize("ground, second, gone", [
    (box(0, 0, 8, .15), None, 2.2 * .15),  # right through a thin wall
    (box(0, 0, 8, .3), (3.3, .3, (0.0, 1.0)), 2.2 * (.2 * 2 - .7 * .1)),  # two that meet inside it
    (box(0, 0, 8, 8), (0.0, .55, (-1.0, 0.0)), 2.2 * (.2 * 2 - .15 * .15)),  # two that meet at the house's corner
])
def test_a_hole_takes_no_more_than_there_is(ground, second, gone):
    p = Project()
    p.new_scene()
    b = p.add_building(ground, 3.2, base_z=0.0)
    house, key = _solid_of(b).volume(), "door_panel"
    vals = ds.BY_KEY[key].values(None)
    assert (vals["width"], vals["height"], vals["depth"]) == (1.0, 2.2, 0.2)
    for x, y, n in [(3.0 if second is None or second[1] == .3 else .55, 0.0, (0.0, -1.0))] + [second] * bool(second):
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 3] = (-n[1], n[0], 0), (-n[0], -n[1], 0), (x, y, .02)
        door = door_holes.Door(None, ds.opening_shape(key, vals), vals["depth"], m)
        b, left = door_holes.Walls().cut(b, [(door, m)])
        assert left == []
    s = _solid_of(b)
    assert s.is_closed() and house - s.volume() == pytest.approx(gone, abs=1e-6)


def drawn(win_, y=0.0):
    """[x0, x1, z0, z1] of each opening in the south walls (at *y*) that the view shows now."""
    out = []
    for a in win_.plotter.renderer.actors.values():
        mesh = a.GetMapper().GetInput() if hasattr(a, "GetMapper") and a.GetMapper() is not None else None
        if mesh is None or a in win_.model_actors and getattr(
                win_.model_objs[win_.model_actors.index(a)], "building_ids", None) is None:
            continue
        name = next((n for n, x in win_.plotter.renderer.actors.items() if x is a), "")
        if a not in win_.model_actors and not name.startswith("cut_preview"):
            continue
        mesh = pv.wrap(mesh)
        if not mesh.n_points:
            continue
        P, F = np.asarray(mesh.points, float), mesh.regular_faces
        deep = F[np.all((P[F][:, :, 1] > y + .05) & (P[F][:, :, 1] < y + .6), axis=1)]
        for piece in ([deep] if len(deep) else []):
            q = P[np.unique(piece)]
            out.append(tuple(np.round([q[:, 0].min(), q[:, 0].max(), q[:, 2].min(), q[:, 2].max()], 3)))
    return out


def over_ground(hole):
    return hole[0], hole[1], max(hole[2], wall_hole.EDGE), hole[3]  # a cm of wall stays where it would go under it


def test_dragging_a_door_draws_its_wall_and_nothing_else(moving, monkeypatch):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("door_panel", 2.0, 0)
    made_again, seen = [], []
    real, step = win_._render_model_now, win_._drag_update

    def counted():
        made_again.append(win_._drag is not None and win_._drag.get("last") is not None)
        return real()

    def stepped(x, y):
        out = step(x, y)
        if win_._drag.get("last") is not None:
            seen.append((drawn(win_), over_ground(hole_of(prj, gid))))
        return out

    monkeypatch.setattr(win_, "_render_model_now", counted)
    monkeypatch.setattr(win_, "_drag_update", stepped)
    moving.drag(gid, ((3, 0, 1.0), False), ((4, 0, 1.0), False), ((5, 0, 1.0), False))
    assert len(seen) >= 3 and not any(made_again), "the rest of the scene stays as it is drawn"
    for shown, hole in seen:
        assert len(shown) == 1 and shown[0] == pytest.approx(hole, abs=2e-3)
    assert getattr(win_, "_live", None) is None
    assert drawn(win_) == [pytest.approx(over_ground(hole_of(prj, gid)), abs=2e-3)]
    win_.project.undo()
    win_._after_model_change()
    assert drawn(win_) == [pytest.approx(over_ground(hole_of(prj, gid)), abs=2e-3)]


def test_a_door_dragged_onto_another_wall_is_drawn_right_too(moving):
    """Two walls change then: all of it is drawn again, as it was before."""
    prj, win_ = moving.prj, moving.win
    b = prj.buildings[0]
    x1 = b.polygon.bounds[2]
    prj.add_building(box(x1 + 1, 0, x1 + 9, 6), 3.2, base_z=0.0)
    win_._after_model_change()
    gid = moving.design("door_panel", 2.0, 0)
    moving.drag(gid, ((3, 0, 1.0), False), ((x1 + 4, 0, 1.0), True), ((x1 + 5, 0, 1.0), True))
    assert prj_bounds(prj, gid)[0][0] > x1
    assert drawn(win_) == [pytest.approx(over_ground(hole_of(prj, gid)), abs=2e-3)] and plain(prj, 0)
    assert getattr(win_, "_live", None) is None


# ---------------------------------------------------------------------- what else is there: copies, paint, locks, twins
def where(prj, gid):
    lo, hi = prj_bounds(prj, gid)
    return round((lo[0] + hi[0]) / 2, 3)


def middles(prj, k=0):
    return [round((h[0] + h[1]) / 2, 3) for h in holes(prj, k)]


@pytest.mark.parametrize("how", ["flip", "row", "paste", "upside down"])
def test_a_copy_of_the_house_with_its_window_leaves_the_house_alone(prj, how):
    """The copy lies over the house, or along its wall, and has its own hole already."""
    from postterra_sketchmapper import quick_ops
    from postterra_sketchmapper.ui.clipboard_tools import paste_snapshot, snapshot_selection

    gid, bid = put(prj, "window_casement", z=2.3), prj.buildings[0].id
    mids, was, wall = prj.group_items(gid)[1], holes(prj), prj.buildings[0].solid
    if how == "flip":
        new = prj.mirror_items([bid], mids, (6, 2), (6, 4), keep_original=True)
    elif how == "row":
        new = prj.copy_items({bid}, mids, 4.0, 0.0)
    elif how == "paste":
        new = paste_snapshot(prj, snapshot_selection(prj, [bid], mids), offset=(1.5, 0, 0))
    else:
        new = prj.copy_items({bid}, mids, 0.0, 0.0)
        quick_ops.flip_z(prj, *new)
    assert prj.buildings[0].solid is wall and holes(prj) == was
    assert len(holes(prj, -1)) == 1
    prj.move_items(*new, 0.0, -30.0)
    assert holes(prj) == was and len(holes(prj, -1)) == 1


def test_a_row_of_houses_changed_leaves_each_its_own_hole(prj):
    from postterra_sketchmapper import copy_rows

    gid, bid = put(prj, "window_casement"), prj.buildings[0].id
    prj.array_items({bid}, prj.group_items(gid)[1], 1, 3, 14.0, 0.0)
    row, = copy_rows._all(prj)
    copy_rows.change(prj, row["id"], dx=4.0)
    assert [len(holes(prj, k)) for k in range(len(prj.buildings))] == [1, 0, 1, 1]


@pytest.mark.parametrize("key", ["door_panel", "window_casement"])
@pytest.mark.parametrize("cuts", [(6.0,), (4.0, 8.0)])
def test_each_part_of_a_wall_keeps_its_own_paint(prj, key, cuts):
    bid = prj.buildings[0].id
    for x in cuts:
        prj.split_face(bid, (x, 0, 1), S, (x, 0, 0), (x, 0, 3.2))
    gid = put(prj, key, 2.0)
    ends = [0.0, *cuts, 12.0]
    spots = [((a + b) / 2, 0, 3.0) for a, b in zip(ends, ends[1:])]
    for k, p in enumerate(spots[:-1] if len(cuts) == 2 else spots):  # (one with no paint at all)
        prj.set_face_texture(bid, prj.face_key_at(bid, p, S), np.full((8, 8, 3), 40 * (k + 1), np.uint8), 1.0)

    def paint():
        out = []
        for p in spots:
            f = _solid_of(prj.building(bid)).face_at(np.array(p), np.array(S), tol=1e-3)
            t = prj.building_face_textures.get(bid, {}).get(f"solid:{f}")
            out.append(None if t is None else int(t.image[0, 0, 0]))
        return out

    was = paint()
    assert was == ([40, 80] if len(cuts) == 1 else [40, 80, None])
    for dx in (0.5, 4.0, 3.5, -4.2, -3.8):
        move(prj, gid, dx, 0.0)
        assert paint() == was and middles(prj) == [where(prj, gid)], dx


@pytest.mark.parametrize("lock", ["tag", "model"])
def test_a_locked_door_keeps_its_hole(prj, lock):
    door, window = put(prj, "door_panel", 3.0), put(prj, "window_casement", 8.0)
    mids = prj.group_items(door)[1] | prj.group_items(window)[1]
    if lock == "tag":
        prj.add_layer("Doors")
        prj.move_to_layer([], prj.group_items(door)[1], "Doors")
        prj.set_layer_locked("Doors", True)
    else:
        prj.set_model_locked(prj.group_items(door)[1])
    was = np.array(prj.group(door).matrix)
    prj.move_items([], mids, 1.0, 0.0, checkpoint=False, base=prj.item_pose([], mids))
    assert middles(prj) == [3.0, 9.0] and where(prj, door) == pytest.approx(3.0, abs=.01)
    assert np.allclose(prj.group(door).matrix, was), "its place is where the door is"


@pytest.mark.parametrize("twin", ["with its window", "a plain block"])
def test_a_hidden_house_in_the_same_place_is_not_touched(prj, twin):
    from postterra_sketchmapper.ui.clipboard_tools import paste_snapshot, snapshot_selection

    bid = prj.buildings[0].id
    if twin == "a plain block":
        prj.add_building(box(0, 0, 12, 6), 3.2, base_z=0.0)
        gid, seen = put(prj, "window_casement", k=2), 2
        hide = ([bid], [])
    else:
        old = put(prj, "window_casement")
        hide = ([bid], prj.group_items(old)[1])
        paste_snapshot(prj, snapshot_selection(prj, *hide), offset=(0, 0, 0))
        gid, seen = next(g.id for g in prj.groups if g.id != old), 2
    prj.add_layer("Before")
    prj.move_to_layer(*hide, "Before")
    prj.set_layer_visible("Before", False)
    was = holes(prj)
    move(prj, gid, 4.0, 0.0)
    assert holes(prj) == was and middles(prj, seen) == [7.0]


def test_a_house_hidden_with_hide_is_not_touched(moving):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("window_casement", 2.0, 1.5)
    mids = prj.group_items(gid)[1]
    bid = prj.buildings[0].id
    win_._set_selection({bid}, set(mids))
    win_.copy_selection()
    win_.paste_in_place()
    win_._hide({bid}, set(mids), "{n} hidden")
    new = next(g.id for g in prj.groups if g.id != gid)
    was = holes(prj)
    moving.drag(new, ((3, 0, 1.5), False), ((5, 0, 1.5), False))
    assert holes(prj) == was and holes(prj, -1) == [hole_of(prj, new)]


@pytest.mark.parametrize("k", [1.3, 0.8])
def test_a_window_made_its_own_size_has_a_hole_of_that_size(prj, k):
    from postterra_sketchmapper import more_editing

    gid = put(prj, "window_casement")
    second = put(prj, "window_casement", 10.0)
    prj.scale_items(*prj.group_items(gid), k)
    was = holes(prj)
    assert more_editing.own_scale(prj, gid)
    assert holes(prj) == was == sorted([hole_of(prj, gid), hole_of(prj, second)])
    move(prj, gid, 3.5, 0.0)
    assert holes(prj) == [hole_of(prj, gid), hole_of(prj, second)]
    assert holes(prj)[0][1] - holes(prj)[0][0] == pytest.approx(1.2 * k)
    third = put(prj, "window_casement", 2.0, k=1)  # (one put in now is as big as it says)
    lo, hi = prj_bounds(prj, third)
    assert holes(prj, 1) == [hole_of(prj, third)] and hi[0] - lo[0] < 1.4


@pytest.mark.parametrize("size", [0.6, 1.6])
def test_a_window_swapped_for_another_gets_its_hole(prj, size):
    from postterra_sketchmapper import more_editing

    gid = put(prj, "window_casement")
    b = prj.buildings[1]
    sizes = {"width": size, "height": size}
    other = ds.place_in_wall(prj, "window_casement", b.id, (9, 20, 1.6), S, values=sizes)[1].id
    steps = len(prj._undo)
    more_editing.swap_components(prj, [gid], prj.group(other).definition)
    assert holes(prj) == [hole_of(prj, gid)] and len(prj._undo) == steps + 1
    move(prj, gid, 3.0, 0.0)
    assert holes(prj) == [hole_of(prj, gid)] and holes(prj)[0][1] - holes(prj)[0][0] == pytest.approx(size)
    prj.remove_items(*prj.group_items(gid), holes=True)
    assert plain(prj)


def test_the_windows_of_the_other_copies_take_their_holes_along(prj):
    """Two windows as one component, twice on a wall: one moved inside a copy moves in the other too."""
    a, b = put(prj, "window_casement", 1.5), put(prj, "window_round", 3.5)
    mids = prj.group_items(a)[1] | prj.group_items(b)[1]
    pair = prj.make_component([], mids, "Pair")[1].id
    prj.copy_items(set(), prj.group_items(pair)[1], 6.0, 0.0)
    was = holes(prj)
    assert middles(prj) == [1.5, 3.5, 7.5, 9.5]
    inner = next(g.id for g in prj.groups if g.parent == pair and where(prj, g.id) == pytest.approx(3.5, abs=.01))
    move(prj, inner, 1.0, 0.0)
    prj.sync_definition(pair)
    assert middles(prj) == [1.5, 4.5, 7.5, 10.5]
    prj.undo()
    assert holes(prj) == was


def test_windows_spaced_evenly_keep_their_holes(prj):
    from postterra_sketchmapper import smart_automation

    a, b = put(prj, "window_casement", 3.0), put(prj, "window_casement", 9.0)
    steps = len(prj._undo)
    mids = sorted(prj.group_items(a)[1] | prj.group_items(b)[1])
    smart_automation.run_align_space(prj, [], mids, gap_m=1.0, axis="X")
    assert len(prj._undo) == steps + 1
    assert holes(prj) == [hole_of(prj, a), hole_of(prj, b)] and where(prj, b) == pytest.approx(middles(prj)[1], abs=.02)


# ------------------------------------------------------------------------------------ walls that share more than that
def volume(prj, k=0):
    return _solid_of(prj.buildings[k]).volume()


def flat_faces(prj, k=0):
    """Do all faces of building *k* look the way a house of upright walls and level floors does?"""
    n = np.abs(_solid_of(prj.buildings[k]).normals())
    return bool(np.all(n.max(axis=1) > 1 - 1e-6))


def hollow(t, floor=0.1, partition=None):
    """A house drawn as a block and pushed down inside: walls *t* thick, and a slab."""
    p = Project()
    p.new_scene()
    room = box(t, t, 10 - t, 6 - t)
    if partition is not None:
        room = room.difference(box(partition - .05, 0, partition + .05, 6))
    if floor:
        bid = p.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0).id
        p.offset_face(bid, (5, 3, 3.0), (0, 0, 1), t)
        p.push_pull_face(bid, (5, 3, 3.0), (0, 0, 1), floor - 3.0)
    else:
        p.add_building(box(0, 0, 10, 6).difference(room), 3.0, base_z=0.0)
    return p


@pytest.mark.parametrize("t", [0.1, 0.15, 0.2, 0.3])
@pytest.mark.parametrize("key, x", [("door_panel", 3.0), ("window_casement", 0.7), ("window_casement", 0.75),
                                    ("window_round", 5.0)])
def test_the_wall_of_a_hollow_house_closes_whole(key, x, t):
    """The hole goes into the room, and into the slab or the wall round the corner beside it."""
    p = hollow(t)
    was, faces = volume(p), len(_solid_of(p.buildings[0]).faces)
    gid = put(p, key, x, z=1.5)
    one = was - volume(p)
    assert one > .05
    move(p, gid, 3.0, 0.0)
    assert flat_faces(p) or key == "window_round"
    there = volume(p)
    move(p, gid, 0.0, -5.0)
    s = _solid_of(p.buildings[0])
    assert s.volume() == pytest.approx(was, abs=1e-6) and len(s.faces) == faces and s.is_closed()
    q = hollow(t)
    put(q, key, x + 3.0, z=1.5)
    assert there == pytest.approx(volume(q), abs=1e-6), "as if it had been put there at first"


def test_a_window_over_the_end_of_an_inner_wall():
    p = hollow(0.15, floor=0.0, partition=5.0)
    was, faces = volume(p), len(_solid_of(p.buildings[0]).faces)
    gid = put(p, "window_casement", 2.5)
    for dx in (2.5, 2.5, -2.3, -2.9):
        move(p, gid, dx, 0.0)
        assert flat_faces(p)
    move(p, gid, 0.0, -5.0)
    assert volume(p) == pytest.approx(was, abs=1e-6) and len(_solid_of(p.buildings[0]).faces) == faces


@pytest.mark.parametrize("a, b, gap", [("door_panel", "door_glass", 1.0), ("door_panel", "door_panel", 1.0),
                                       ("window_casement", "window_casement", 1.2)])
@pytest.mark.parametrize("who", [0, 1])
def test_a_door_leaves_the_one_it_touches_as_it_was(prj, a, b, gap, who):
    was = volume(prj)
    ids = [put(prj, a, 3.0), put(prj, b, 8.0)]
    first = prj.group(ids[0]).matrix[0, 3]
    move(prj, ids[1], first + gap - prj.group(ids[1]).matrix[0, 3], 0.0)
    move(prj, ids[who], (-1.4, 3.0)[who], 0.0)
    assert flat_faces(prj) and holes(prj) == sorted(hole_of(prj, g) for g in ids)
    for g in ids:
        prj.remove_items(*prj.group_items(g), holes=True)
    assert plain(prj) and volume(prj) == pytest.approx(was, abs=1e-6)


def test_doors_side_by_side_go_one_at_a_time(prj):
    ids = [put(prj, "door_glass", 3.0 + k) for k in range(4)]
    for g in (ids[3], ids[1], ids[0], ids[2]):
        left = volume(prj)
        prj.remove_items(*prj.group_items(g), holes=True)
        assert volume(prj) == pytest.approx(left + 1.0 * 2.3 * .15, abs=1e-6)
    assert plain(prj)


@pytest.mark.parametrize("t", [0.3, 0.35])
def test_doors_on_both_sides_of_one_wall(t):
    N = (0.0, 1.0, 0.0)
    p = Project()
    p.new_scene()
    bid = p.add_building(box(0, 0, 12, t), 3.2, base_z=0.0).id
    a = put(p, "door_panel", 3.0)
    b = ds.place_in_wall(p, "door_panel", bid, (8, t, 1), N)[1].id
    was = p.buildings[0].solid.volume()
    move(p, b, 3.0 - 8.0, 0.0)
    move(p, a, 3.0, 0.0)
    assert holes(p) == [hole_of(p, a)] and len(holes(p, 0, N)) == 1 and volume(p) == pytest.approx(was, abs=1e-6)


@pytest.mark.parametrize("deep", [0.1, 0.3])
def test_a_recess_made_by_hand_stays_when_a_window_was_over_it(prj, deep):
    bid = prj.buildings[0].id
    prj.cut_shape(bid, (8.5, 0, 1.5), S, [(8, 0, 1), (9, 0, 1), (9, 0, 2), (8, 0, 2)], -deep)
    was = volume(prj)
    gid = put(prj, "window_casement", 3.0, z=1.5)
    one = was - volume(prj)
    for dx in (5.5, -2.0, 1.2, -4.0):  # over all of it, past it, over a side of it, away
        move(prj, gid, dx, 0.0)
    assert volume(prj) == pytest.approx(was - one, abs=1e-6) and len(holes(prj)) == 2
    move(prj, gid, 0.0, -3.0)
    assert volume(prj) == pytest.approx(was, abs=1e-6) and holes(prj) == [(8, 9, 1, 2, deep)]


@pytest.mark.parametrize("d", [0.005, 0.01, 0.019, -0.01])
def test_a_wall_with_a_small_step_in_it_stays_flat(prj, d):
    bid = prj.buildings[0].id
    prj.cut_shape(bid, (7.5, 0, 1.6), S, [(6, 0, .3), (9, 0, .3), (9, 0, 2.9), (6, 0, 2.9)], d)
    was = volume(prj)
    gid = put(prj, "window_casement", 3.0)
    for dx in (3.2, 1.3, 1.6):
        move(prj, gid, dx, 0.0)
        assert flat_faces(prj)
    move(prj, gid, 0.0, -3.0)
    assert flat_faces(prj) and volume(prj) == pytest.approx(was, abs=1e-6)


def test_a_leaning_wall_closes_too(prj):
    from postterra_sketchmapper.project import _with_solid

    b = prj.buildings[0]
    s = _solid_of(b)
    V = s.vertices.copy()
    V[(V[:, 1] < .001) & (V[:, 2] > 3), 1] += .02
    prj.buildings[0] = _with_solid(b, type(s)(V, s.faces))
    was = volume(prj)
    gid = ds.place_in_wall(prj, "window_casement", b.id, (3, .01, 1.6), S)[1].id
    one = was - volume(prj)
    assert one > .3
    move(prj, gid, 3.0, 0.0)
    assert volume(prj) == pytest.approx(was - one, abs=.02)
    move(prj, gid, 0.0, -3.0)
    assert volume(prj) == pytest.approx(was, abs=1e-6) and len(_solid_of(prj.buildings[0]).faces) == 6


@pytest.mark.parametrize("deep", [0.4, 1.0])
def test_a_hole_made_deeper_by_hand_stays_that_deep(prj, deep):
    bid = prj.buildings[0].id
    gid = put(prj, "door_panel")
    prj.push_pull_face(bid, (3, .2, 1), S, .2 - deep)
    was = volume(prj)
    move(prj, gid, 4.0, 0.0)
    (h,) = holes(prj)
    assert h[4] == pytest.approx(deep) and volume(prj) == pytest.approx(was, abs=1e-6)


@pytest.mark.parametrize("turned", [0, 30])
def test_a_doorway_into_the_room_stays_a_doorway(turned):
    from shapely import affinity

    a = np.radians(turned)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    n = R @ np.array(S)
    p = Project()
    p.new_scene()
    bid = p.add_building(affinity.rotate(box(0, 0, 10, 6), turned, origin=(0, 0)), 3.0, base_z=0.0).id
    p.offset_face(bid, tuple(R @ (5, 3, 3.0)), (0, 0, 1), .3)
    p.push_pull_face(bid, tuple(R @ (5, 3, 3.0)), (0, 0, 1), -2.9)
    gid = ds.place_in_wall(p, "door_panel", bid, tuple(R @ (3, 0, 1.6)), tuple(n))[1].id
    p.push_pull_face(bid, tuple(R @ (3, .2, 1)), tuple(n), -.1)

    def way(x):  # what stands in the doorway at x, on both sides of where the wall ends
        s = _solid_of(p.buildings[0])
        return [s.face_at(R @ (x, y, 1), k * n, tol=.01) is not None for y in (0, .2, .3) for k in (1, -1)]

    was, there = volume(p), way(3)
    move(p, gid, *(R @ (4.0, 0, 0))[:2])
    assert not any(way(7)) and volume(p) == pytest.approx(was, abs=1e-6)
    assert any(there) == (turned == 0)  # (Push/Pull just as far as the other side left a skin there)


@pytest.mark.parametrize("apart", [0, 1e-6, -1e-7, -3e-6, -5e-5, -4e-4, 4e-4])
@pytest.mark.parametrize("wall", [None, .2, .15, .1])
@pytest.mark.parametrize("keys", [("door_panel", "door_panel"), ("door_glass", "door_panel"),
                                  ("window_casement", "door_glass"), ("door_glass", "window_casement")])
def test_doors_brought_side_by_side_have_a_hole_each(keys, wall, apart):
    """Of any depth, in any wall, and a hair *apart* or over each other, as they are when they were dragged there."""
    p = Project()
    p.new_scene()
    bid = p.add_building(box(0, 0, 14, 6), 3.0, base_z=0.0).id
    if wall:
        p.offset_face(bid, (7, 3, 3.0), (0, 0, 1), wall)
        p.push_pull_face(bid, (7, 3, 3.0), (0, 0, 1), -2.9)
    empty = volume(p)
    first, second = (ds.place_in_wall(p, k, bid, (x, 0, 1.6 if k.startswith("win") else 1), S)[1].id
                     for k, x in zip(keys, (3, 7)))
    was = volume(p)
    gap = hole_of(p, second)[0] - hole_of(p, first)[1]
    move(p, second, apart - gap, 0.0)
    assert volume(p) == pytest.approx(was, abs=2e-3)
    for gid, dx in ((first, -1.5), (second, 2.0)):
        move(p, gid, dx, 0.0)
        assert volume(p) == pytest.approx(was, abs=2e-3) and (wall or len(holes(p)) == 2)
        p.undo()
    p.remove_items([], p.group_items(first)[1], holes=True)
    p.remove_items([], p.group_items(second)[1], holes=True)
    assert volume(p) == pytest.approx(empty, abs=1e-5)


def test_lines_that_meet_behind_a_window_are_whole_again(prj):
    bid = prj.buildings[0].id
    prj.split_face(bid, (3, 0, 1), S, (0, 0, 1), (12, 0, 1))
    prj.split_face(bid, (3, 0, 2), S, (6, 0, 1), (6, 0, 3.2))
    was = len(_solid_of(prj.building(bid)).faces)
    gid = put(prj, "window_casement", 3.0)
    for dx in (3.0, 3.0):
        move(prj, gid, dx, 0.0)
    move(prj, gid, 0.0, -3.0)
    s = _solid_of(prj.building(bid))
    assert len(s.faces) == was and holes(prj) == []
    front = sorted(round(s.area(f), 6) for f in range(len(s.faces)) if s.normal(f) @ np.array(S) > .999)
    assert front == [12.0, 13.2, 13.2]


# ---------------------------------------------------------------------------------- in the window: Scale, marks, views
def drag_chosen(moving, gid, *points, end=None):
    """All that is selected, held by the door *gid* and dragged to the *points* on the wall."""
    win_, mode = moving.win, moving.win.click_mode
    lo, hi = prj_bounds(moving.prj, gid)
    look(win_)
    x, y = px(win_, ((lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2))
    event(win_, x, y)
    assert win_._begin_select_move(x, y) if mode == "select" else win_._begin_drag(x, y)
    for p in points:
        x, y = px(win_, p)
        event(win_, x, y)
        win_._drag_update(x, y)
    (end or win_._end_drag)()


@pytest.mark.parametrize("key, z", [("window_casement", 1.5), ("door_panel", 0)])
@pytest.mark.parametrize("factor", [0.7, 1.3])
def test_the_scale_tool_keeps_a_door_on_its_wall(moving, key, z, factor):
    prj, win_ = moving.prj, moving.win
    gid = moving.design(key, 4.0, z)
    w, h = np.diff(np.array(hole_of(prj, gid)[:4]).reshape(2, 2)).ravel()
    win_.select_group(gid)
    win_.set_mode("scalebld")
    mids = prj.group_items(gid)[1]
    lo, hi = prj_bounds(prj, gid)
    for spot in ((lo + hi) / 2, np.array([hi[0], lo[1], hi[2]])):  # its middle; near a corner: the opposite one is held
        assert win_._begin_item_drag({"mid": next(iter(mids)), "bid": None, "pos": spot})
        d, win_._drag = win_._drag, None
        prj.scale_items(d["ids"], d["mids"], factor, origin=d["origin"], checkpoint=False, base=d["base"])
        assert prj.group(gid).matrix[1, 3] == pytest.approx(0, abs=1e-9)
        x0, x1, z0, z1, deep = hole_of(prj, gid)
        assert (x1 - x0, z1 - z0) == pytest.approx((w * factor, h * factor), abs=2e-3)
        assert holes(prj) == [pytest.approx((x0, x1, max(z0, wall_hole.EDGE), z1, .2 * factor), abs=2e-3)]
        prj.undo()


@pytest.mark.parametrize("grip", [(1, -1, 1), (-1, -1, 1), (1, 1, 1), (1, 0, 0), (0, -1, 0)])
def test_the_green_grips_keep_a_window_on_its_wall(moving, grip):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("window_casement", 4.0, 1.5)
    win_.select_group(gid)
    win_.set_mode("scalebld")
    win_._grip_refresh(force=True)
    lo, hi, frame, pad, _keys = win_._grip_box
    st = {"key": grip, "lo": lo, "hi": hi, "frame": frame, "pad": pad, "target": win_._grip_target, "f": None,
          "base": win_._grip_items_pose(win_._grip_target), "wall": win_._grip_wall(win_._grip_target, frame)}
    f = np.where(np.array(grip) != 0, 1.4, 1.0)
    win_._grip_apply(st, f, win_._grip_anchor(st), all(grip))
    assert prj.group(gid).matrix[1, 3] == pytest.approx(0, abs=1e-9)
    assert holes(prj) == [pytest.approx((*hole_of(prj, gid)[:4], .2 * f[1]), abs=2e-3)]


@pytest.mark.parametrize("keys", [("window_casement", "window_casement"), ("door_panel", "window_casement")])
@pytest.mark.parametrize("mode", ["select", "movebld"])
def test_several_dragged_together_stay_on_their_wall(moving, keys, mode):
    prj, win_ = moving.prj, moving.win
    gids = [moving.design(k, x, 0 if k.startswith("door") else 1.5) for k, x in zip(keys, (2.0, 4.5))]
    win_.set_mode(mode)
    win_._set_selection(set(), set().union(*(prj.group_items(g)[1] for g in gids)))
    was = [where(prj, g) for g in gids]
    drag_chosen(moving, gids[0], (2.6, 0, 1.0), (3.0, 0, 1.0), (3.4, 0, 1.0))
    assert [where(prj, g) - x for g, x in zip(gids, was)] == [pytest.approx(where(prj, gids[0]) - was[0])] * 2
    assert where(prj, gids[0]) - was[0] > .5
    assert all(prj.group(g).matrix[1, 3] == pytest.approx(0, abs=1e-9) for g in gids)
    assert holes(prj) == [pytest.approx(over_ground(hole_of(prj, g)) + (.2,), abs=2e-3) for g in gids]


def test_the_marks_go_with_the_door_at_each_step(moving, monkeypatch):
    prj, win_ = moving.prj, moving.win
    x1 = prj.buildings[0].polygon.bounds[2]
    other = prj.add_building(box(x1 + 3, 0, x1 + 9, 6), 3.2, base_z=0.0).id
    win_._after_model_change()
    gid = moving.design("door_panel", 2.0, 0)
    step, off = win_._drag_update, []

    def stepped(x, y):
        step(x, y)
        if win_._drag.get("last") is None:
            return
        assert win_._drag.get("_gpu_session") is not None, "drawn the quick way"
        lo, hi = prj.group_bounds(gid)
        want = np.column_stack([np.asarray(lo) - .08, np.asarray(hi) + .08]).ravel()
        off.append(np.abs(np.array(win_.plotter.actors["group_highlight"].GetBounds()) - want).max())
        x0, y0, x9, y9 = prj.building(other).polygon.bounds
        off.append(np.abs(np.array(win_.highlight_actor.GetBounds()[:4]) - np.array([x0, x9, y0, y9])).max())

    monkeypatch.setattr(win_, "_drag_update", stepped)
    win_.set_mode("movebld")
    win_._set_selection({other}, set(prj.group_items(gid)[1]))
    drag_chosen(moving, gid, (2.5, 0, 1.0), (3.0, 0, 1.0), (3.5, 0, 1.0))
    assert len(off) >= 6 and max(off) < 5e-3


@pytest.mark.parametrize("view", ["section box", "see-through", "by tag"])
def test_the_view_stays_as_it_is_while_a_door_is_dragged(moving, monkeypatch, view):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("door_panel", 2.0, 0)
    cut = {"on": view == "section box", "lo": [-1, -1, -1], "hi": [30, 30, 2]}
    monkeypatch.setattr(win_, "section_box", lambda: cut)
    monkeypatch.setattr(win_, "_ml_by_tag", view == "by tag")
    if view == "see-through":
        real = win_._render_model_now

        def glassy():
            real()
            for o, a in zip(win_.model_objs, win_.model_actors):
                if getattr(o, "building_ids", None) is not None:
                    a.GetProperty().SetOpacity(.35)

        monkeypatch.setattr(win_, "_render_model_now", glassy)
        win_.render_model()
    step, seen = win_._drag_update, []

    def stepped(x, y):
        step(x, y)
        seen.append(win_._drag.get("_gpu_session"))
        assert getattr(win_, "_live", None) is None

    monkeypatch.setattr(win_, "_drag_update", stepped)
    moving.drag(gid, ((3, 0, 1.0), False), ((4, 0, 1.0), False))
    assert seen and not any(seen) and middles(prj) == [where(prj, gid)]


def test_the_picture_on_the_wall_opens_and_closes_with_the_drag(moving, monkeypatch):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("door_panel", 2.0, 0)
    st = prj.add_sticker(np.full((8, 16, 4), 200, np.uint8), (4, 0, 1.6), S, 7.0, 3.0)
    win_.render_all()
    step, seen = win_._drag_update, []

    def covers(x):
        V, F = np.asarray(st.decal.vertices), np.asarray(st.decal.faces)
        t = V[F][:, :, [0, 2]]
        return bool(shapely.union_all(shapely.polygons(t)).covers(shapely.Point(x, 1.0)))

    def stepped(x, y):
        step(x, y)
        if win_._drag.get("last") is not None:
            seen.append((covers(2.0), covers(where(prj, gid))))

    monkeypatch.setattr(win_, "_drag_update", stepped)
    moving.drag(gid, ((4, 0, 1.0), False), ((5, 0, 1.0), False))
    assert seen[-1] == (True, False) and covers(2.0) and not covers(where(prj, gid))


def test_past_the_next_house_the_drag_is_quick_again(moving, monkeypatch):
    prj, win_ = moving.prj, moving.win
    x1 = prj.buildings[0].polygon.bounds[2]
    prj.add_building(box(x1 + 1, 0, x1 + 9, 6), 3.2, base_z=0.0)
    win_._after_model_change()
    gid = moving.design("door_panel", 2.0, 0)
    step, seen = win_._drag_update, []

    def stepped(x, y):
        step(x, y)
        if win_._drag.get("last") is None:
            return
        a = next(a for o, a in zip(win_.model_objs, win_.model_actors) if o.model_id in prj.group_items(gid)[1])
        seen.append((win_._drag.get("_gpu_session") is not None, round((a.GetBounds()[0] + a.GetBounds()[1]) / 2, 2),
                     round(where(prj, gid), 2), len(drawn(win_))))

    monkeypatch.setattr(win_, "_drag_update", stepped)
    moving.drag(gid, ((3, 0, 1.0), False), ((x1 + 3, 0, 1.0), False), ((x1 + 4, 0, 1.0), False),
                ((x1 + 5, 0, 1.0), False), ((x1 + 5.5, 0, 1.0), False))
    assert [row[0] for row in seen].count(False) == 1 and seen[-1][0], "one full drawing, where it changes houses"
    assert all(abs(shown - at) < .02 and n == 1 for _quick, shown, at, n in seen)


# ------------------------------------------------------------------------------------------ how much work it is
def test_many_windows_are_moved_with_one_rebuild(monkeypatch):
    p = Project()
    p.new_scene()
    for k in range(6):
        p.add_building(box(20 * k, 0, 20 * k + 12, 6), 3.2, base_z=0.0)
    gids = [ds.place_in_wall(p, "window_casement", p.buildings[k].id, (20 * k + x, 0, 1.6), S)[1].id
            for k in range(6) for x in (3, 6)]
    mids = set().union(*(p.group_items(g)[1] for g in gids))
    calls, real = [], Project._rebuild
    monkeypatch.setattr(Project, "_rebuild", lambda self, **k: (calls.append(1), real(self, **k))[1])
    p.move_items([], mids, 2.0, 0.0)
    assert calls == [1] and [middles(p, k) for k in range(6)] == [[20 * k + 5, 20 * k + 8] for k in range(6)]
    p.remove_items([], mids, holes=True)
    assert calls == [1, 1] and all(plain(p, k) for k in range(6))


def test_a_drag_leaves_the_rebuild_for_the_end(moving, monkeypatch):
    prj, win_ = moving.prj, moving.win
    gid = moving.design("window_casement", 2.0, 1.5)
    calls, real = [], Project._rebuild
    monkeypatch.setattr(Project, "_rebuild",
                        lambda self, **k: (calls.append(win_._drag is not None), real(self, **k))[1])
    moving.drag(gid, ((3, 0, 2.0), False), ((4, 0, 2.0), False), ((5, 0, 2.0), False))
    assert not any(calls) and calls and middles(prj) == [where(prj, gid)]


def test_windows_of_many_houses_dragged_at_once_change_their_walls_at_the_end(moving, monkeypatch):
    prj, win_ = moving.prj, moving.win
    first = len(prj.buildings)
    houses = [prj.add_building(box(10 * k, 8, 10 * k + 8, 14), 3.0, base_z=0.0).id for k in range(6)]
    win_._after_model_change()
    gids = [moving.design("window_casement", 2.0, 1.5)]
    gids += [ds.place_in_wall(prj, "window_casement", b, (10 * k + 2, 8, 1.5), S)[1].id for k, b in enumerate(houses)]
    win_._after_model_change()
    win_.set_mode("movebld")
    win_._set_selection(set(), set().union(*(prj.group_items(g)[1] for g in gids)))
    step, full = win_._drag_update, []

    def stepped(x, y):
        step(x, y)
        full.append(win_._drag.get("_gpu_session") is None)

    monkeypatch.setattr(win_, "_drag_update", stepped)
    drag_chosen(moving, gids[0], (2.5, 0, 1.6), (3.5, 0, 1.6), (4.5, 0, 1.6))
    assert full and not any(full) and where(prj, gids[0]) > 3.5
    assert [middles(prj, k) for k in (0, *range(first, first + 6))] == [[where(prj, g)] for g in gids]
    prj.undo()
    assert [middles(prj, k) for k in (0, *range(first, first + 6))] == [[where(prj, g)] for g in gids]


@pytest.mark.parametrize("many", [False, True])
def test_esc_in_the_middle_leaves_the_holes_with_the_windows(moving, many):
    prj, win_ = moving.prj, moving.win
    first = len(prj.buildings)
    houses = [prj.add_building(box(10 * k, 8, 10 * k + 8, 14), 3.0, base_z=0.0).id for k in range(6 if many else 0)]
    win_._after_model_change()
    gids = [moving.design("window_casement", 2.0, 1.5)]
    gids += [ds.place_in_wall(prj, "window_casement", b, (10 * k + 2, 8, 1.5), S)[1].id for k, b in enumerate(houses)]
    win_._after_model_change()
    win_._set_selection(set(), set().union(*(prj.group_items(g)[1] for g in gids)))
    drag_chosen(moving, gids[0], (2.5, 0, 1.6), (3.5, 0, 1.6), end=lambda: win_._cancel_active_drag())
    assert win_._drag is None and prj._defer_rebuild is None
    assert [middles(prj, k) for k in (0, *range(first, first + len(houses)))] == [[where(prj, g)] for g in gids]


@pytest.mark.parametrize("how", ["dragged", "moved", "copied"])
def test_only_the_pictures_near_the_wall_are_put_on_again(moving, monkeypatch, how):
    prj, win_ = moving.prj, moving.win
    prj.add_building(box(0, 40, 8, 45), 3.0, base_z=0.0)
    win_._after_model_change()
    gid = moving.design("window_casement", 2.0, 1.5)
    near = prj.add_sticker(np.full((8, 16, 4), 200, np.uint8), (4, 0, 1.6), S, 7.0, 3.0)
    far = prj.add_sticker(np.full((8, 16, 4), 90, np.uint8), (4, 40, 1.6), S, 4.0, 2.0)
    win_._after_model_change()
    was, put_on = far.decal, []
    real = Project._decal_for
    monkeypatch.setattr(Project, "_decal_for", lambda self, st, tm=None: (put_on.append(st), real(self, st, tm))[1])
    mids = prj.group_items(gid)[1]
    if how == "dragged":
        moving.drag(gid, ((3, 0, 1.6), False), ((5, 0, 1.6), False))
    elif how == "moved":
        prj.move_items([], mids, 3.0, 0.0)
    else:
        prj.copy_items([], mids, 3.0, 0.0)
    assert far.decal is was and any(st is near for st in put_on) and not any(st is far for st in put_on)
    V, F = np.asarray(near.decal.vertices), np.asarray(near.decal.faces)
    shown = shapely.union_all(shapely.polygons(V[F][:, :, [0, 2]]))
    assert len(middles(prj)) == 1 + (how == "copied")
    assert not any(shown.covers(shapely.Point(x, 1.5)) for x in middles(prj))


def test_a_whole_front_is_cut_as_one_by_one():
    """All at once is only a quicker way to the same wall: also with windows that touch, and a door at the corner."""
    from postterra_sketchmapper.wall_hole import cut_holes, fill_holes

    p = Project()
    p.new_scene()
    s = _solid_of(p.add_building(box(0, 0, 20, 8), 9.6, base_z=0.0))
    shape, rows = np.array([(-.6, 0), (.6, 0), (.6, 1.4), (-.6, 1.4)], float), []
    for x, z in [(2 + 2 * i, 1 + 3 * k) for i in range(8) for k in range(3)] + [(17.2, 1), (19.6, 5), (17.2, 2)]:
        m = np.eye(4)
        m[:3, 3] = x, 0, z
        rows.append(wall_hole.Hole(shape, .2, m, np.zeros(3)))
    new, _zones, left = cut_holes({"walls": s}, rows)
    one = {"walls": s}
    for h in rows:
        one.update(cut_holes(one, [h])[0])
    a, b = new["walls"], one["walls"]
    assert not left and a.is_closed() and b.is_closed() and len(a.faces) == len(b.faces)
    assert a.volume() == pytest.approx(b.volume(), abs=1e-9)
    assert sorted(np.round([a.area(f) for f in range(len(a.faces))], 6)) == sorted(
        np.round([b.area(f) for f in range(len(b.faces))], 6))
    back = fill_holes(new, rows)["walls"]
    assert back.is_closed() and len(back.faces) == 6 and back.volume() == pytest.approx(s.volume(), abs=1e-6)


def test_a_push_at_an_angle_on_a_gable_end():
    from postterra_sketchmapper.ui.facetools import push_direction_for_angle, push_solid_face

    p = Project()
    p.new_scene()
    b = p.add_building(box(0, 0, 12, 7), 3.0, base_z=0.0)
    p.set_roof(b.id, RoofSpec("gable", pitch=35.0, overhang=.3))
    s = p.buildings[0].roof.solid
    f = int(np.argmax([s.area(k) if abs(s.normal(k)[0]) > .99 else 0 for k in range(len(s.faces))]))
    n = s.normal(f)
    out = push_solid_face(s, s.centroid(f), n, -1.5, direction=push_direction_for_angle(n, 60.0))
    assert out.is_closed() and out.volume() == pytest.approx(118.230, abs=2e-3)


FINE = ["window_star", "window_lancet", "window_twin_lancet", "window_flower_six", "window_flower_twelve",
        "window_trefoil", "window_rose_foiled", "ml_star_grille_window", "ml_horseshoe_arch", "ml_pishtaq_arch",
        "cn_vase_opening", "cn_sunburst_fanlight", "ch_gothic_double_door", "door_pointed"]


@pytest.mark.parametrize("kind", [None, "gambrel"])
@pytest.mark.parametrize("key", FINE)
def test_a_fine_shape_leaves_no_line_in_a_turned_wall(key, kind):
    """Scaled, tilted and turned upside down in a wall at 30 degrees, then taken away: the wall and the roof are as they
    were, with no sliver where two of its many short edges met."""
    from postterra_sketchmapper import turning

    p = Project()
    p.new_scene()
    b = p.add_building(affinity.rotate(box(0, 0, 14, 7), 30, origin=(0, 0)), 4.6, base_z=0.0)
    if kind:
        p.set_roof(b.id, RoofSpec(kind, pitch=35.0, overhang=.3))

    def shape():
        b = p.buildings[0]
        solids = [_solid_of(b), *([b.roof.solid] if b.roof else [])]
        return [len(s.faces) for s in solids], [wall_hole._room(s) for s in solids]

    n = np.array([np.sin(np.pi / 6), -np.cos(np.pi / 6), 0.0])
    faces, room = shape()
    gid = ds.place_in_wall(p, key, b.id, (6 * np.cos(np.pi / 6), 6 * .5, 2.3), tuple(n))[1].id
    mids = p.group_items(gid)[1]
    for k in (0.61, 1.2155):
        o = p.group(gid).matrix[:3, 3]
        p.scale_items([], mids, k, origin=tuple(o[:2]))
        turning.fold_items(p, [], mids, 30.0, tuple(n), tuple(p.group(gid).matrix[:3, 3]))
        p.move_items([], mids, .3 * np.cos(np.pi / 6), .15, .4)
    p.move_items([], mids, *(5 * n))
    assert shape()[0] == faces and shape()[1] == pytest.approx(room, abs=1e-6)
