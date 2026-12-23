"""The hole a ready-made door or window is set in goes with it (door_holes.py): moved, turned, scaled, copied, taken off
the wall and put on another one, in the project and with the mouse."""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from shapely import affinity
from shapely.geometry import box

from postterra_sketchmapper import designs as ds, door_holes, roofs
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.roofs import RoofSpec
from test_face_editing import win  # noqa: F401 (a fixture)
from test_more_drawing import made  # noqa: F401 (a fixture)
from test_window_on_wall import moving, prj_bounds  # noqa: F401 (moving is a fixture)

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
        b = door_holes._with(b, door_holes._Hole(ds.opening_shape(key, vals), vals["depth"], m))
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
    return hole[0], hole[1], max(hole[2], door_holes.EDGE), hole[3]  # a cm of wall stays where it would go under it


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
    assert getattr(win_, "_live", None) is None and drawn(win_) == [pytest.approx(over_ground(hole_of(prj, gid)), abs=2e-3)]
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
