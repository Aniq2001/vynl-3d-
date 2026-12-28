"""A house takes its doors, windows, skylights and lamps along (opening_fit.on_buildings): moved, turned, scaled,
flipped, copied and deleted, in the project and with the mouse. Nothing links them: it is where they are that counts."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box

from postterra_sketchmapper import builtin_plugins, copy_rows, designs as ds, opening_fit, overlap, quick_ops, room_ops
from postterra_sketchmapper import smart_automation, solid, solid_ops, stretch
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.roofs import RoofSpec, whole
from postterra_sketchmapper.ui.clipboard_tools import paste_snapshot, snapshot_selection
from test_click_drags import click, move
from test_erase_edges import aim, px
from test_face_editing import win  # noqa: F401 (a fixture)
from test_more_drawing import made  # noqa: F401 (the fixture that win is made from)

S, E, W = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)


def scene(*houses, height=3.0):
    """Houses with these footprints."""
    prj = Project()
    prj.new_scene()
    for p in houses or (box(0, 0, 10, 6),):
        prj.add_building(p, height, base_z=0.0)
    return prj


def put(prj, key="window_casement", x=7.0, z=1.6, k=0, n=S, at=None):
    """A door or window in the south wall of house *k* (or in another one, *at* a point with the normal *n*)."""
    b = prj.buildings[k]
    return ds.place_in_wall(prj, key, b.id, (x, b.polygon.bounds[1], z) if at is None else at, n)[1].id


def lamp(prj, p, n=S, glue="any", size=.2, name=None):
    """Something of the user's own that sticks to a face, without a hole."""
    name = name or f"Lamp {len(prj.groups)}"
    v, f, _ = solid.Solid.from_prism(box(-size / 2, -size / 2, size / 2, size / 2), 0, size).triangles()
    m = prj._add_geo_model(name, [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name=name)], "x")
    prj.make_component([], [m.id], name, glue=glue)
    a, axis = prj.glue_matrix(name, p, n) if glue != "none" else (np.eye(4), (0, 0, 1))
    a[:3, 3] = p
    g = prj.place_component(name, a, glue_axis=axis)
    prj.remove_models([m.id])
    return g.id


def model_of(prj, gid):
    (mid,), = [prj.group_items(gid)[1]]
    return mid


def where(prj, *gids):
    """{thing: (its place, the place of its model)}"""
    return {g: (prj.group(g).matrix.copy(), prj.model(model_of(prj, g)).matrix.copy()) for g in gids}


def went(before, after, a):
    """Did all of them go where the 4x4 *a* takes them, their axes too?"""
    return all(np.allclose(a @ m, after[g][k], atol=1e-6) for g in before for k, m in enumerate(before[g]))


def shift(*d):
    a = np.eye(4)
    a[:3, 3][:len(d)] = d
    return a


def shapes(prj):
    """All that moves, to see that nothing at all is left of a change."""
    return ([(b.id, _solid_of(b).vertices.tolist(), _solid_of(b).faces) for b in prj.buildings],
            [(m.id, m.matrix.tolist()) for m in prj.models], [(g.id, g.matrix.tolist()) for g in prj.groups],
            [(s.center.tolist(), s.normal.tolist()) for s in prj.stickers])


def pockets(prj, bid):
    """How many faces at the back of a hole the walls of a house have."""
    s = _solid_of(prj.building(bid))
    assert s.is_closed()
    return len(s.faces) - 6


@pytest.fixture
def prj():
    """A house with a door and a window in front, a window on its east wall and a lamp, and an empty one behind."""
    p = scene(box(0, 0, 10, 6), box(0, 20, 10, 26))
    p.things = [put(p, "door_panel", 2.0), put(p), put(p, at=(10.0, 3.0, 1.6), n=E), lamp(p, (4.5, 0.0, 2.2))]
    return p


# ---------------------------------------------------------------------------------------------- it goes along
WAYS = {
    "moved": lambda p, b: p.move_items([b], [], 4, -3, 1),
    "turned": lambda p, b: p.rotate_items([b], [], 30.0),
    "scaled": lambda p, b: p.scale_items([b], [], 1.5),
    "flipped": lambda p, b: p.mirror_items([b], [], (0, 0), (0, 1), keep_original=False),
    "upside down": lambda p, b: quick_ops.flip_z(p, [b], []),
}


@pytest.mark.parametrize("way", WAYS)
def test_a_house_takes_its_doors_and_windows_along(prj, way):
    b, was, all_was, steps = prj.buildings[0], where(prj, *prj.things), shapes(prj), len(prj._undo)
    V, faces = _solid_of(b).vertices, len(_solid_of(b).faces)
    WAYS[way](prj, b.id)
    s = _solid_of(prj.building(b.id))
    assert len(s.vertices) == len(V) and len(s.faces) == faces and s.is_closed(), "no hole was made twice"
    P = np.column_stack([V, np.ones(len(V))])
    a = np.linalg.lstsq(P, np.column_stack([s.vertices, np.ones(len(V))]), rcond=None)[0].T  # what the house did
    assert not np.allclose(a, np.eye(4)) and went(was, where(prj, *prj.things), a)
    assert prj._with_attached([b.id], ()) == {model_of(prj, g) for g in prj.things}, "and they sit on it there"
    now = shapes(prj)
    assert len(prj._undo) == steps + 1
    prj.undo()
    assert shapes(prj) == all_was, "one undo brings all back"
    prj.redo()
    assert shapes(prj) == now


def test_the_steps_of_a_drag_do_not_add_up_and_pick_up_nothing_on_the_way(prj):
    b, other = prj.buildings
    theirs = put(prj, "window_casement", 3.0, k=1)
    was, stays, base = where(prj, *prj.things), where(prj, theirs), prj.item_pose([b.id], [])
    for d in ((1, 0), (0, 20), (0, 19), (3, 5)):  # (right onto the other house)
        prj.move_items([b.id], [], *d, checkpoint=False, base=base)
        assert went(was, where(prj, *prj.things), shift(*d)) and went(stays, where(prj, theirs), np.eye(4))
    assert pockets(prj, b.id) == pockets(prj, other.id) * 3 and len(_solid_of(prj.building(other.id)).faces) == 11


def test_a_deleted_house_leaves_no_doors_behind(prj):
    b, keep = prj.buildings[0], put(prj, "door_panel", 5.0, k=1)
    was = shapes(prj)
    prj.remove_items([b.id], [], holes=True)
    assert [g.id for g in prj.groups] == [keep] and len(prj.models) == 1 and len(prj.buildings) == 1
    prj.undo()
    assert shapes(prj) == was


def test_a_door_alone_still_moves_and_goes_alone(prj):
    b, (door, *others) = prj.buildings[0], prj.things
    was, front = where(prj, *others), pockets(prj, b.id)
    prj.move_items(*prj.group_items(door), 1.0, 0.0)
    assert went(was, where(prj, *others), np.eye(4)) and pockets(prj, b.id) == front
    prj.remove_items([], prj.group_items(door)[1], holes=True)
    assert prj.building(b.id) is not None and len(prj.groups) == 3 and pockets(prj, b.id) < front


def test_a_balcony_goes_too_with_the_picture_and_the_size_on_it(prj):
    b = prj.buildings[0]
    balcony = ds.place_on_wall(prj, "balcony_glass", b.id, (5.0, 0.0, 2.5), S)[1]
    lo, hi = balcony.bounds()
    front = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    st = prj.add_sticker(np.zeros((4, 4, 3), np.uint8), front, S, 0.3, 0.3)
    assert lo[1] < -0.5 and st.model_id == balcony.id
    prj.add_dimension((lo[0], lo[1], lo[2]), (hi[0], lo[1], lo[2]), (0, -1, 0), owner=["m", balcony.id])
    prj.move_items([b.id], [], 5.0, 0.0)
    assert np.allclose(balcony.bounds()[0], lo + (5, 0, 0)) and np.allclose(prj.stickers[-1].center, front + (5, 0, 0))
    assert np.allclose(prj.dimensions[-1]["a"], lo + (5, 0, 0))


# ---------------------------------------------------------------------------------------------- copies
def copied(prj, bids, mids, way):
    if way == "Ctrl-drag":
        return prj.copy_items(bids, mids, 30, 0)
    return paste_snapshot(prj, snapshot_selection(prj, bids, mids), offset=(30, 0, 0))


@pytest.mark.parametrize("way", ["Ctrl-drag", "paste"])
def test_a_copied_house_has_doors_and_windows_of_its_own(prj, way):
    b, was, n, steps = prj.buildings[0], where(prj, *prj.things), len(prj.models), len(prj._undo)
    new_b, new_m = copied(prj, [b.id], [], way)
    assert len(new_b) == 1 and len(new_m) == 4 and len(prj.models) == n + 4 and len(prj._undo) == steps + 1
    new = [g.id for g in prj.groups if g.id not in prj.things]
    twin = dict(zip(prj.things, new))
    now = where(prj, *new)
    assert went(was, {old: now[twin[old]] for old in was}, shift(30))
    assert went(was, where(prj, *prj.things), np.eye(4))
    assert pockets(prj, new_b[0]) == pockets(prj, b.id)
    prj.move_items(new_b, [], 0, 5)
    assert went(now, where(prj, *new), shift(0, 5)), "the copy has them, not the first house"
    assert prj.group(new[0]).definition == prj.group(prj.things[0]).definition, "a copy of the same component"


@pytest.mark.parametrize("way", ["copied", "pasted"])
def test_of_two_houses_in_one_place_each_takes_its_own_doors(prj, way):
    b = prj.buildings[0].id
    if way == "copied":
        (c,), new = prj.copy_items([b], [], 0.0, 0.0)
    else:
        (c,), new = paste_snapshot(prj, snapshot_selection(prj, [b], []), offset=(0, 0, 0))
    old = {model_of(prj, g) for g in prj.things}
    assert prj._with_attached([b], ()) == old and prj._with_attached([c], ()) == set(new)
    assert prj._with_attached([b, c], ()) == old | set(new)
    prj.move_items([c], [], 15.0, 0.0)
    assert prj._with_attached([b], ()) == old and prj._with_attached([c], ()) == set(new)
    assert pockets(prj, b) == pockets(prj, c)


def test_a_window_deleted_from_one_of_two_houses_in_one_place(prj):
    b = prj.buildings[0].id
    (c,), new = prj.copy_items([b], [], 0.0, 0.0)
    prj.remove_items([], [new[1]], holes=True)  # (the copy's window: one hole closes)
    have = [len(prj._with_attached([i], ())) for i in (b, c)]
    assert sorted(have) == [3, 4] and have[0] + have[1] == len(prj.models)
    more = b if have[0] == 4 else c
    assert pockets(prj, more) > pockets(prj, c if more == b else b), "the one with the hole has the window"


def test_a_row_of_houses_made_again_keeps_the_doors_of_each(prj):
    b = prj.buildings[0].id
    new_b, new_m = prj.array_items([b], [], 1, 3, 20.0, 0.0)
    assert len(new_b) == 2 and len(new_m) == 8
    r = copy_rows.row_of(prj, new_b, [])
    made_b, made_m = copy_rows.change(prj, r["id"], cols=4)  # the first two copies come to stand on the old ones
    assert len(made_b) == 3 and len(made_m) == 12 and len(prj.models) == 16
    assert [len(prj._with_attached([i], ())) for i in (b, *made_b)] == [4, 4, 4, 4]


def test_a_row_saved_when_doors_stayed_behind_keeps_its_new_doors(prj):
    b = prj.buildings[0].id
    new_b, new_m = prj.array_items([b], [], 1, 3, 20.0, 0.0)
    prj.remove_models(new_m)  # (as such a row was: houses without doors)
    made_b, made_m = copy_rows.change(prj, copy_rows.row_of(prj, new_b, [])["id"], cols=4)
    assert len(made_b) == 3 and len(made_m) == 12 and [len(prj._with_attached([i], ())) for i in made_b] == [4, 4, 4]


def test_cut_and_pasted_in_another_design(prj):
    b = prj.buildings[0].id
    snap = snapshot_selection(prj, [b], [])
    prj.remove_items([b], [], holes=True)
    assert not prj.models
    other = scene(box(100, 100, 110, 106))
    (c,), new = paste_snapshot(other, snap, offset=(0, 0, 0))
    assert len(new) == 4 and other._with_attached([c], ()) == set(new) and len(other.groups) == 4
    assert {g.definition for g in other.groups} <= {d.name for d in other.definitions}


# ---------------------------------------------------------------------------------------------- whose door is it?
def on(prj, *gids):
    """[numbers of the houses that take the thing along] for each of the things"""
    along = [prj._with_attached([b.id], ()) for b in prj.buildings]
    return [[k for k, mids in enumerate(along) if model_of(prj, g) in mids] for g in gids]


def test_houses_wall_to_wall_have_one_each():
    prj = scene(box(0, 0, 10, 6), box(10, 0, 20, 6), box(20.05, 0, 30, 6), box(0, -8.4, 30, -.4))
    a = put(prj, "door_panel", 9.35)  # its frame reaches the neighbour's wall
    b, c, d = put(prj, "door_panel", 10.65, k=1), put(prj, k=1, x=19.2), put(prj, k=2, x=21.0)
    e, f = lamp(prj, (9.88, 0, 2.5)), lamp(prj, (9.92, 0, 2.5))  # 20 cm wide: most of it left, right of the joint
    assert on(prj, a, b, c, d, e, f) == [[0], [1], [1], [2], [0], [1]]


def test_floors_on_each_other_have_their_own():
    prj = scene(box(0, 0, 10, 6))
    prj.add_building(box(0, 0, 10, 6), 3.0, base_z=3.0)
    prj.add_building(box(0, 0, 10, 6), 3.0, base_z=6.0)
    low, top = put(prj, z=1.6), put(prj, z=7.6, k=2)
    mid, over = put(prj, z=4.6, k=1), lamp(prj, (4.0, 0, 6.02), size=.3)
    assert on(prj, low, mid, top, over) == [[0], [1], [2], [2]]
    prj.move_items([prj.buildings[1].id], [], 0, 0, 10)
    assert on(prj, low, mid, top) == [[0], [1], [2]]


def test_a_house_that_shares_its_front_with_another_one():
    prj = scene(box(0, 0, 10, 6), box(6, 0, 16, 4), height=3.0)  # drawn into each other
    a, b = put(prj, "window_casement", 8.0, k=1), put(prj, "door_panel", 2.0)
    assert on(prj, a, b) == [[1], [0]], "the hole of the window is in the second one"


def test_doors_at_the_corner_and_a_garage_door_as_wide_as_its_wall():
    prj = scene(box(0, 0, 10, 6), box(20, 0, 23, 6), box(23, -1, 24, 6))
    corner = put(prj, "door_panel", 9.4)
    side = put(prj, at=(10.0, 0.8, 1.6), n=E)
    wide = ds.place_in_wall(prj, "door_garage", prj.buildings[1].id, (21.5, 0, 1), S,
                            {"width": 2.75, "height": 2.4})[1].id
    assert on(prj, corner, side, wide) == [[0], [0], [1]]


@pytest.mark.parametrize("turn, far", [(30.0, (0, 0)), (217.0, (0, 0)), (30.0, (200_000.0, 180_000.0)),
                                       (0.0, (500_000.0, 172_000.0))])
def test_a_turned_house_far_from_the_middle(turn, far):
    prj = scene(translate(rotate(box(0, 0, 10, 6), turn, origin=(0, 0)), *far),
                translate(rotate(box(10, 0, 20, 6), turn, origin=(0, 0)), *far))
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    a = np.array([[c, -s, 0, far[0]], [s, c, 0, far[1]], [0, 0, 1, 0], [0, 0, 0, 1]])
    ids = [ds.place_in_wall(prj, key, prj.buildings[k].id, (a @ (x, 0, 1.6, 1))[:3], a[:3, :3] @ S)[1].id
           for key, x, k in (("window_casement", 3.0, 0), ("door_panel", 9.3, 0), ("window_casement", 13.0, 1))]
    was = where(prj, *ids)
    assert on(prj, *ids) == [[0], [0], [1]]
    prj.rotate_items([prj.buildings[0].id], [], 40.0)
    assert on(prj, *ids) == [[0], [0], [1]] and np.allclose(where(prj, ids[2])[ids[2]][0], was[ids[2]][0])


def test_a_window_in_the_gable_and_a_skylight_in_the_roof():
    prj = scene(box(0, 0, 10, 6), box(20, 0, 30, 6))
    b = prj.buildings[0]
    prj.set_roof(b.id, RoofSpec("gable", pitch=40.0, overhang=0.3))
    s = whole(prj.building(b.id))
    N = s.normals()
    slope = next(f for f in range(len(s.faces)) if .3 < N[f][2] < .95 and s.polygon2d(f)[0].area > 5)
    sky = lamp(prj, s.centroid(slope), N[slope], size=.6)
    west = put(prj, "window_casement", at=(0.0, 3.0, 4.2), n=W)
    assert on(prj, sky, west) == [[0], [0]]
    was = where(prj, sky, west)
    prj.move_items([b.id], [], 0, 9, 0)
    assert went(was, where(prj, sky, west), shift(0, 9))


def test_what_was_let_go_or_never_stuck_stays(prj):
    b, door = prj.buildings[0], prj.things[0]
    loose, ground = lamp(prj, (6.0, 0, .5), glue="none"), lamp(prj, (5.0, 3.0, 3.0), n=(0, 0, 1))
    opening_fit.unglue(prj, *prj.group_items(door))
    was = where(prj, door, loose, ground)
    prj.move_items([b.id], [], 5.0, 0.0)
    assert went(was, where(prj, door, loose, ground), np.eye(4))
    assert on(prj, *prj.things[1:]) == [[0]] * 3


# ---------------------------------------------------------------------------------------------- a stretched house
BEVELLED = Polygon([(0, 0), (8, 0), (12, 4), (12, 8), (0, 8)])
SE = (0.5 ** 0.5, -0.5 ** 0.5, 0.0)  # the way its slanted wall looks


@pytest.mark.parametrize("tall", [0.6, 1.2, 2.0])
def test_a_skylight_stays_on_the_roof_of_a_house_made_taller(tall):
    prj = scene()
    b = prj.buildings[0].id
    prj.set_roof(b, RoofSpec("gable", pitch=35.0, overhang=0.3))
    s = whole(prj.building(b))
    f = next(k for k, n in enumerate(s.normals()) if 0.5 < n[2] < 0.95 and n[1] < 0)
    light = lamp(prj, s.centroid(f), s.normals()[f], size=.6)
    stretch.stretch_items(prj, [b], [], (1, 1, tall), (0, 0, 0))
    was = where(prj, light)
    prj.move_items([b], [], 5.0, 0.0)
    assert went(was, where(prj, light), shift(5))


@pytest.mark.parametrize("wide", [1.3, 2.0])
def test_a_window_in_a_slanted_wall_goes_with_a_house_made_wider(wide):
    prj = scene(BEVELLED)
    b, window = prj.buildings[0].id, put(prj, at=(10.0, 2.0, 1.6), n=SE)
    stretch.stretch_items(prj, [b], [], (wide, 1, 1), (0, 0, 0))
    was = where(prj, window)
    prj.move_items([b], [], 0.0, 5.0)
    assert went(was, where(prj, window), shift(0, 5))
    n = np.array([4.0, -4.0 * wide, 0.0]) / np.hypot(4.0, 4.0 * wide)  # square to that wall as it is now
    prj.push_pull_face(b, (8.5 * wide, 5.5, 1.5), n, 1.0)
    assert went(was, where(prj, window), shift(*(n + [0, 5, 0])))


def test_an_opening_of_the_users_own_stays_open_when_the_house_is_stretched():
    def drawn(cut):
        prj = scene(BEVELLED)
        g = prj.group(lamp(prj, (10.0, 2.0, 1.5), SE, size=1.0))
        prj.definition(g.definition).cut_opening = cut
        stretch.stretch_items(prj, [prj.buildings[0].id], [], (2.0, 1, 1), (0, 0, 0))
        prj._rebuild()
        a, b, c = (prj.building_mesh.vertices[prj.building_mesh.faces[:, k]] for k in range(3))
        return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2

    assert drawn(False) - drawn(True) > 1.5


# ---------------------------------------------------------------------------------------------- a flat roof
def slope(prj, b):
    """(middle, normal) of the biggest sloping face of the roof of building *b*."""
    s = prj.building(b).roof.solid
    f = max((k for k, n in enumerate(s.normals()) if 0.2 < n[2] < 0.9999), key=s.area)
    return s.centroid(f), s.normals()[f]


@pytest.mark.parametrize("kind, pitch", [("shed", None), ("butterfly", None), ("gable", 2.0), ("hip", 15.0),
                                         ("gable", 17.5), ("gable", 19.0)])
def test_a_skylight_on_a_flat_slope_goes_with_the_house(kind, pitch):
    prj = scene()
    b = prj.buildings[0].id
    prj.set_roof(b, RoofSpec(kind, **({} if pitch is None else {"pitch": pitch})))
    p, n = slope(prj, b)
    light = lamp(prj, p, n, size=.6)
    was = where(prj, light)
    prj.move_items([b], [], 2.0, -4.0)
    assert went(was, where(prj, light), shift(2, -4))
    assert len(prj.copy_items([b], [], 0.0, 20.0)[1]) == 1
    prj.remove_items([b], [])
    assert prj.group(light) is None


@pytest.mark.parametrize("windows", [0, 1])  # (0: its walls are a plain block)
def test_flipped_upside_down_the_roof_turns_with_what_sits_on_it(windows):
    prj = scene()
    b = prj.buildings[0].id
    prj.set_roof(b, RoofSpec("gable", pitch=30.0, overhang=0.3))
    things = [lamp(prj, *slope(prj, b), size=.6)] + [put(prj) for _ in range(windows)]
    was, before = where(prj, *things), whole(prj.building(b))
    lo, hi = before.bounds
    over = np.diag([1.0, 1.0, -1.0, 1.0])
    over[2, 3] = lo[2] + hi[2]  # about its middle
    assert quick_ops.flip_z(prj, [b], []) == 1
    now = whole(prj.building(b))
    assert went(was, where(prj, *things), over) and now.is_closed()
    assert np.allclose(now.bounds, before.bounds) and now.volume() == pytest.approx(before.volume(), abs=1e-6)
    assert on(prj, *things) == [[0]] * len(things)
    quick_ops.flip_z(prj, [b], [])
    again = prj.building(b)
    assert went(was, where(prj, *things), np.eye(4)) and np.allclose(whole(again).vertices, before.vertices)
    assert (again.base_z, again.roof_z, again.top_z) == pytest.approx((0.0, 3.0, hi[2]))


def test_a_skylight_that_is_deep_in_the_roof_goes_with_the_house_too():
    prj = scene()
    b = prj.buildings[0].id
    prj.set_roof(b, RoofSpec("gable", pitch=35.0, overhang=0.3))
    p, n = slope(prj, b)
    sunk, above = (lamp(prj, p + d * n, n, size=.6) for d in (-0.2, 0.2))
    assert on(prj, sunk, above) == [[0], []], "a roof is made thicker; the other one is in the air"


def test_what_stands_on_a_level_floor_does_not():
    prj = scene(box(0, 0, 10, 6), box(20, 0, 30, 6))
    b, c = (x.id for x in prj.buildings)
    prj.set_roof(c, RoofSpec("shed"))
    up = (0.0, 0.0, 1.0)
    things = [lamp(prj, q, up) for q in ((5, 3, 3.0), (5, -2, 0.0), (25, 3, 0.0), (25, -0.2, 0.0))]
    was = where(prj, *things)
    prj.move_items([b, c], [], 0.0, 1.0)
    assert went(was, where(prj, *things), np.eye(4))


# ---------------------------------------------------------------------------------------------- not on a building
def room(prj, a=(0, 0), b=(10, 6)):
    """A room with a door and a window of its own in its walls."""
    rid = prj.add_room(a, b)[0].id
    return [room_ops.place_in_room_wall(prj, key, rid, k, 2.0)[0].id
            for key, k in (("door_panel", 0), ("window_casement", 1))]


def block_model(prj, p, height=3.0):
    """A block that is an imported 3D model."""
    v, f, _ = solid.Solid.from_prism(p, 0, height).triangles()
    return prj._add_geo_model("House", [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name="House")], "x").id


def stay_when_it_goes(prj, bid, *gids):
    """Do the things stay where they are when the building is moved, copied, cut and deleted?"""
    was, n = where(prj, *gids), len(prj.models)
    prj.move_items([bid], [], 20.0, 0.0)
    ok = went(was, where(prj, *gids), np.eye(4))
    prj.undo()
    ok &= not prj.copy_items([bid], [], 40.0, 0.0)[1] and not snapshot_selection(prj, [bid], [])["models"]
    prj.undo()
    prj.remove_items([bid], [], holes=True)
    ok &= len(prj.models) == n and went(was, where(prj, *gids), np.eye(4))
    prj.undo()
    return bool(ok)


@pytest.mark.parametrize("cupboard", [box(2.4, 0.075, 3.6, 0.675), box(1.4, 0.075, 2.6, 0.675), box(2.4, 0.3, 3.6, 0.9),
                                      box(0, 0, 10, 6), box(-.075, -.075, 10.075, 6.075), box(-.3, -.3, 10.3, 6.3)])
def test_the_doors_of_a_room_are_not_those_of_a_block_by_its_wall(cupboard):
    prj = scene(cupboard, height=2.6)
    things = room(prj)
    if cupboard.bounds[1] != -0.075:  # (else the lamp is on the block just as much)
        things.append(lamp(prj, (5.0, -0.075, 2.0)))
    assert on(prj, *things) == [[]] * len(things)
    assert stay_when_it_goes(prj, prj.buildings[0].id, *things)


@pytest.mark.parametrize("inside", [0.0, 0.075, 0.2])  # (0.075: flush with the walls of the house)
def test_a_house_with_a_room_in_it_has_its_doors(prj, inside):
    prj.add_room((inside, inside), (10 - inside, 6 - inside))
    assert on(prj, *prj.things) == [[0]] * 4


def test_the_wall_of_a_block_round_a_room_is_pushed_without_the_doors_of_the_room():
    prj = scene(box(-.075, -.075, 10.075, 6.075))
    door, _window = room(prj)
    was, bid = where(prj, door), prj.buildings[0].id
    prj.push_pull_face(bid, (8.0, -.075, 1.5), S, 1.0)
    assert prj.building(bid).polygon.bounds[1] == pytest.approx(-1.075)
    assert went(was, where(prj, door), np.eye(4)) and len(room_ops.room_openings(prj, prj.rooms[0])) == 2


@pytest.mark.parametrize("big", [False, True])  # (True: the model has too many triangles to look at them all)
@pytest.mark.parametrize("block", [box(.3, .3, 9.7, 5.7), box(-.3, -.3, 10.3, 6.3)])
def test_a_lamp_on_a_3d_model_is_not_on_the_block_behind_it_or_round_it(block, big, monkeypatch):
    prj = scene(block)
    if big:
        monkeypatch.setattr(opening_fit, "MANY", 5)
    block_model(prj, box(0, 0, 10, 6))
    light = lamp(prj, (5.0, 0.0, 2.0), size=.4)
    assert on(prj, light) == [[]]
    assert stay_when_it_goes(prj, prj.buildings[0].id, light)


def test_a_lamp_on_a_3d_model_before_the_window_of_a_house():
    prj = scene(box(0, .2, 10, 6))
    window = put(prj, x=5.0)
    light = lamp(prj, (5.0, 0.0, 1.6))  # in the air, where the house has a hole
    assert on(prj, window, light) == [[0], [0]]
    block_model(prj, box(3, 0, 7, .15))
    assert on(prj, window, light) == [[0], []], "now it is on the model"


@pytest.mark.parametrize("down", [0.0, 0.02])  # (0.02: its hole is open at the foot of the wall)
def test_a_door_deep_in_its_hole_goes_with_the_house(prj, down):
    b, door = prj.buildings[0], prj.things[0]
    prj.move_items([], [model_of(prj, door)], 0, 0, -down)
    for m in (prj.group(door), prj.model(model_of(prj, door))):
        m.matrix = shift(0, 0.1) @ m.matrix  # (set back by hand)
    was = where(prj, door)
    prj.move_items([b.id], [], 0, -5.0)
    assert went(was, where(prj, door), shift(0, -5))


def test_a_window_deep_in_its_hole_goes_with_the_house_and_so_does_what_hangs_on_it(prj):
    b, window = prj.buildings[0], prj.things[1]
    for m in (prj.group(window), prj.model(model_of(prj, window))):
        m.matrix = shift(0, 0.05) @ m.matrix  # (set back in its hole by hand)
    wreath, bare = lamp(prj, (7.0, 0.06, 1.8)), lamp(prj, (5.0, -0.06, 1.8))
    assert on(prj, window, wreath, bare) == [[0], [0], []], "nothing holds the last one"
    was = where(prj, window, wreath)
    prj.move_items([b.id], [], 0, -5.0)
    assert went(was, where(prj, window, wreath), shift(0, -5))


# ---------------------------------------------------------------------------------------------- found once
def in_place(prj, gid, *d):
    """A drag: the matrices themselves change."""
    prj.group(gid).matrix[:3, 3] += d
    prj.model(model_of(prj, gid)).matrix[:3, 3] += d


def test_what_was_found_is_never_out_of_date(prj):
    b, c = (x.id for x in prj.buildings)
    door, window, side, light = prj.things
    changes = [
        lambda: in_place(prj, light, 0, 20, 0),
        lambda: in_place(prj, light, 0, -20.3, 0),
        lambda: in_place(prj, light, 0, .3, 0),
        lambda: prj.move_items([c], [], 0, -14.05),
        lambda: prj.undo(),
        lambda: prj.redo(),
        lambda: prj.undo(),
        lambda: prj.move_items([], [model_of(prj, door)], 0, 20),
        lambda: opening_fit.unglue(prj, [], [model_of(prj, window)]),
        lambda: prj.undo(),
        lambda: setattr(prj.group(side), "glue_axis", (0.0, 0.0, 0.0)),
        lambda: setattr(prj.definition(prj.group(light).definition), "glue", "none"),
        lambda: setattr(prj.definition(prj.group(light).definition), "glue", "any"),
        lambda: prj.add_room((0.0, 0.0), (10.0, 6.0)),
        lambda: prj.undo(),
        lambda: prj.make_group([], [model_of(prj, window), model_of(prj, light)]),
        lambda: prj.make_component([], [model_of(prj, window), model_of(prj, light)], "Set"),
        lambda: prj.undo(),
        lambda: prj.push_pull_face(b, (5.0, 6.0, 1.5), (0.0, 1.0, 0.0), 1.0),
        lambda: prj.push_pull_face(b, (0.5, 0.0, 1.5), S, 0.3),
        lambda: prj.set_roof(b, RoofSpec("gable", pitch=30.0)),
        lambda: prj.scale_items([b], [], 1.2),
        lambda: prj.remove_items([], [model_of(prj, window)], holes=True),
        lambda: prj.remove_items([b], []),
        lambda: prj.undo(),
        lambda: prj.new_scene(),
    ]
    seen = set()
    for k, change in enumerate(changes):
        change()
        ids = [x.id for x in prj.buildings]
        kept = [opening_fit.on_buildings(prj, [i]) for i in ids]
        prj._things_kept = None
        assert kept == [opening_fit.on_buildings(prj, [i]) for i in ids], f"change {k}"
        seen.add(str(kept))
    assert len(seen) > 6


def test_one_search_is_enough_for_one_action(prj, monkeypatch):
    b, done = prj.buildings[0], []
    seats = opening_fit._Things._seats
    monkeypatch.setattr(opening_fit._Things, "_seats", lambda *a: done.append(1) or seats(*a))
    snapshot_selection(prj, [b.id], [])
    prj.item_pose([b.id], [])
    prj.move_items([b.id], [], 5.0, 0.0)
    assert len(done) == 1
    prj.item_pose([b.id], [])
    assert len(done) == 2, "the design changed"


# ---------------------------------------------------------------------------------------------- locked, hidden, grouped
def lock(prj, what, name="Locked", **flags):
    prj.add_layer(name)
    prj.move_to_layer([what] if isinstance(what, int) else [], [] if isinstance(what, int) else what, name)
    for k, v in flags.items():
        getattr(prj, f"set_layer_{k}")(name, v)


@pytest.mark.parametrize("picked", [False, True])
def test_a_locked_house_keeps_its_doors(prj, picked):
    b, c = prj.buildings
    other = put(prj, k=1)
    lock(prj, b.id, locked=True)
    was, theirs = where(prj, *prj.things), where(prj, other)
    mids = [m.id for m in prj.models] if picked else []
    prj.move_items([b.id, c.id], mids, 5.0, 0.0)
    assert went(was, where(prj, *prj.things), np.eye(4)) and went(theirs, where(prj, other), shift(5))
    prj.move_items([b.id, c.id], mids, 1, 1, checkpoint=False, base=prj.item_pose([b.id, c.id], mids))
    assert went(was, where(prj, *prj.things), np.eye(4)) and went(theirs, where(prj, other), shift(6, 1))
    prj.remove_items([b.id, c.id], mids, holes=True)
    assert went(was, where(prj, *prj.things), np.eye(4)) and prj.group(other) is None, "nor is it left without them"
    assert len(prj.copy_items([b.id], [], 40, 0)[1]) == 4, "a copy of it is another thing"


def test_a_locked_door_stays_and_a_hidden_one_goes(prj):
    b, (door, window, *_) = prj.buildings[0], prj.things
    lock(prj, [model_of(prj, door)], locked=True)
    lock(prj, [model_of(prj, window)], "Away", visible=False)
    was = where(prj, door, window)
    prj.move_items([b.id], [], 5.0, 0.0)
    now = where(prj, door, window)
    assert went({1: was[door]}, {1: now[door]}, np.eye(4)) and went({1: was[window]}, {1: now[window]}, shift(5))


@pytest.mark.parametrize("how", ["layer", "model", "copy", "made on it"])
def test_a_locked_door_is_not_copied_with_its_house(prj, how):
    b, (door, *others) = prj.buildings[0], prj.things
    mid = model_of(prj, door)
    if how in ("layer", "made on it"):
        lock(prj, [mid], locked=True)
    elif how == "model":
        prj.set_model_locked([mid])
    else:
        prj.group(door).locked = True
    if how == "made on it":
        prj.attached[mid] = b.id
    was, n = where(prj, door), len(prj.models)
    snap = snapshot_selection(prj, [b.id], [])
    assert len(snap["models"]) == len(others) and len(snap["groups"]) == len(others)
    new = prj.copy_items([b.id], [], 0.0, 0.0)  # (as the Move tool does it: a copy in place, which is then moved)
    prj.move_items(new[0], [], 0.0, -12.0)
    assert len(new[1]) == len(others) and len(prj.models) == n + len(others)
    assert all(prj.model(m).bounds()[1][1] < -4 for m in new[1]) and went(was, where(prj, door), np.eye(4))
    prj.undo(), prj.undo()
    prj.remove_items([b.id], [], holes=True)
    assert [m.id for m in prj.models] == [mid]


def test_doors_in_a_group_and_a_house_in_a_component(prj):
    b, c = prj.buildings
    door, window, *_ = prj.things
    chair = lamp(prj, (3.0, -4.0, 0.0), glue="none")
    prj.make_group([], [model_of(prj, g) for g in (door, window, chair)])
    was = where(prj, *prj.things, chair)
    prj.move_items([b.id], [], 5.0, 0.0)
    now = where(prj, *prj.things, chair)
    assert went({g: was[g] for g in prj.things}, now, shift(5)) and went({chair: was[chair]}, now, np.eye(4))
    prj.undo()
    prj.make_component([b.id], [model_of(prj, g) for g in prj.things[2:]], "House")
    g = prj.groups[-1]
    bids, mids = prj.group_items(g.id)
    prj.move_items(bids, mids, 5.0, 0.0)  # (the door and the window are not in it)
    assert went({k: was[k] for k in prj.things}, where(prj, *prj.things), shift(5))
    assert np.allclose(prj.building(b.id).polygon.bounds, (5, 0, 15, 6))


def test_a_house_alone_with_its_doors_in_an_open_group_is_not_the_whole_group(prj):
    b, things = prj.buildings[0].id, prj.things
    mids = [model_of(prj, g) for g in things]
    group = prj.make_group([b], mids, "All")
    was, all_was = where(prj, *things), group.matrix.copy()
    prj.move_items([b], [], 5.0, 0.0)  # (as in the open group: only the house is picked)
    assert went(was, where(prj, *things), shift(5)) and np.allclose(prj.group(group.id).matrix, all_was)
    new_b, new_m = prj.copy_items([b], [], 0.0, 40.0)
    assert len(new_m) == 4 and new_b[0] in prj.group(group.id).buildings
    prj.undo()
    assert [g.definition != "" for g in snapshot_selection(prj, [b], [])["groups"]] == [True] * 4
    prj.copy_items([b], mids, 0.0, 80.0)  # (the group itself is picked)
    assert len([g for g in prj.groups if not g.is_component]) == 2
    prj.move_items([b], mids, 5.0, 0.0)
    assert np.allclose(prj.group(group.id).matrix, shift(5) @ all_was)


@pytest.mark.parametrize("do", ["moved", "copied"])
def test_the_other_copy_of_a_component_follows_the_house_in_the_open_one(win, do):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0).id
    door = put(prj, "door_panel", 2.0, k=len(prj.buildings) - 1)
    prj.make_component([b], [model_of(prj, door)], "House")
    (c,), new = prj.copy_items([b], [m.id for m in prj.models], 0.0, 40.0)
    group = next(g for g in prj.groups if g.definition == "House" and b in g.buildings)
    win._after_model_change(select=[])
    assert win.open_group(group.id)
    win._set_selection({b}, set())
    n = len(prj.buildings)
    if do == "moved":
        prj.move_items([b], [], 3.0, 0.0)
    else:
        prj.copy_items([b], [], 12.0, 0.0)
    win._after_model_change()
    copies = [g for g in prj.groups if g.definition == "House"]
    assert len(copies) == 2 and len(prj.buildings) == (n if do == "moved" else n + 2)
    x = [sorted(prj.building(i).polygon.bounds[0] for i in prj.group_items(g.id)[0]) for g in copies]
    assert np.allclose(x, [[3.0]] * 2 if do == "moved" else [[0.0, 12.0]] * 2)
    assert [len(prj.group_items(g.id)[1]) for g in copies] == ([1, 1] if do == "moved" else [2, 2])


def test_a_part_of_another_component_is_not_torn_out_of_it(prj):
    b, window = prj.buildings[0], prj.things[1]
    chair = lamp(prj, (3.0, -4.0, 0.0), glue="none")
    prj.make_component([], [model_of(prj, g) for g in (window, chair)], "Set")
    was = where(prj, window, chair)
    prj.move_items([b.id], [], 5.0, 0.0)
    assert went(was, where(prj, window, chair), np.eye(4))


@pytest.mark.parametrize("do", ["duplicated", "pasted"])
def test_a_copy_beside_a_row_of_houses_takes_only_its_own_things(win, do):  # noqa: F811
    """The copy first stands in the houses next door and goes on from there, not with something of theirs."""
    prj = win.project
    first = len(prj.buildings)
    row = [prj.add_building(box(x, 100, x + 9, 107), 3.2, base_z=0.0).id for x in (0, 9, 18)]
    things = [g for k, b in enumerate(row) for g in (
        put(prj, "door_panel", 9 * k + 1.2, 1.0, k=first + k), put(prj, "window_casement", 9 * k + 3.4, k=first + k),
        ds.place_on_wall(prj, "balcony_glass", b, (9 * k + 6.4, 100.0, 1.4), S)[0].id)]
    was = where(prj, *things)
    win._after_model_change(select=[])
    win._set_selection({row[0]}, set())
    if do == "duplicated":
        assert win.duplicate_selection()
    else:
        assert win.copy_selection() and win.paste_selection()
    assert went(was, where(prj, *things), np.eye(4))
    (new,) = {b.id for b in prj.buildings[first:]} - set(row)
    x0 = prj.building(new).polygon.bounds[0]
    copies = sorted(g.matrix[0, 3] - x0 for g in prj.groups if g.id not in things and g.matrix[1, 3] < 101)
    assert np.allclose(copies, (1.2, 3.4, 6.4), atol=0.01)


def test_a_copy_that_goes_on_top_leaves_the_things_of_the_house_under_it():
    prj = scene(box(0, 0, 10, 6), box(0, 20, 6, 26))
    things = [lamp(prj, (4.5, 0.0, 1.6)), put(prj, x=2.5, k=1)]
    was = where(prj, *things)
    new_b, new_m = prj.copy_items([prj.buildings[1].id], [], 2.0, -20.0)  # (its window comes behind the lamp)
    ok, dz, _name = overlap.check_new_items(prj, new_b, new_m, allow_stack=True)
    assert ok and dz == pytest.approx(3.0) and prj.building(new_b[0]).base_z == pytest.approx(3.0)
    assert went(was, where(prj, *things), np.eye(4))


@pytest.mark.parametrize("what", ["a pipe", "a window"])
@pytest.mark.parametrize("do", ["ground", "surface", "snap", "drape", "random", "align"])
def test_a_component_goes_as_a_whole_when_its_house_is_dropped(do, what):
    """Its own place goes with it: from there the other copies are made again when one of them is changed."""
    if what == "a window" and do == "random":
        pytest.skip("the window goes along, the component doesn't")
    p = scene(box(0, 0, 10, 6))
    b = p.buildings[0].id
    if what == "a pipe":
        part = lamp(p, (4.0, 0.0, 2.0), glue="none")
        p.attach_model(model_of(p, part), b)
    else:
        part = put(p)
    mid = model_of(p, part)
    p.make_component([b], [mid], "House", glue="none")
    group = next(g for g in p.groups if g.definition == "House")
    (c,), _new = p.copy_items([b], [mid], 30.0, 0.0)
    p.move_items([b], [mid], 0.0, 3.0 if do == "align" else 0.0, 2.0)
    before = p.group(group.id).matrix.copy(), p.building(b), p.model(mid).matrix.copy()
    if do == "ground":
        builtin_plugins.drop_selection_to_ground(p, [b], [mid])
    elif do == "surface":
        builtin_plugins.drop_to_surface(p, [b], [mid])
    elif do == "snap":
        smart_automation.run_snap_ground(p, [b], [mid])
    elif do == "drape":
        with_terrain(p).drape_selection([b], [mid])
    elif do == "random":
        builtin_plugins.randomize_selection_transform(p, [b], [mid], seed=4)
    else:
        smart_automation.run_align_space(p, [b, c], [m.id for m in p.models], axis="X")
    a = p.group(group.id).matrix @ np.linalg.inv(before[0])
    assert not np.allclose(a, np.eye(4))
    assert np.allclose(p.model(mid).matrix, a @ before[2])
    assert np.allclose(p.building(b).base_z, before[1].base_z + (0.0 if do in ("random", "align") else -2.0))


def test_a_component_of_two_houses_goes_as_a_whole_when_both_are_dropped():
    p = scene(box(0, 0, 10, 6), box(12, 0, 18, 6))
    put(p)
    bids, mids = [b.id for b in p.buildings], [m.id for m in p.models]
    p.make_component(bids, mids, "Pair", glue="none")
    group = next(g for g in p.groups if g.definition == "Pair")
    copies, _new = p.copy_items(bids, mids, 40.0, 0.0)
    was = p.group(group.id).matrix.copy()
    p.move_items(bids, mids, 0.0, 0.0, 2.0)
    smart_automation.run_snap_ground(p, bids, mids)
    assert np.allclose(p.group(group.id).matrix, was)
    p.push_pull_face(bids[1], (15.0, 0.0, 1.5), S, 0.5)
    p.sync_definition(group.id)
    pair = next(g for g in p.groups if g.definition == "Pair" and g.id != group.id)
    assert [p.building(b).base_z for b in p.group_items(pair.id)[0]] == [0.0, 0.0] and len(copies) == 2
    p.move_each([([bids[0]], mids, 1.0, 0.0, 0.0), ([bids[1]], [], 3.0, 0.0, 0.0)])  # (each its own way)
    assert np.allclose(p.group(group.id).matrix, was)


def test_a_component_with_something_locked_in_it_keeps_its_place_when_it_is_lifted_and_dropped():
    p = scene()
    house_, (tree, car) = p.buildings[0].id, [model_of(p, lamp(p, (x, -3.0, 0.0), glue="none")) for x in (5.0, 8.0)]
    p.make_component([house_], [tree, car], "Plot", glue="none")
    p.copy_items([house_], [tree, car], 40.0, 0.0)
    first, second = sorted((g for g in p.groups if g.definition == "Plot"), key=lambda g: g.id)
    was, there = first.matrix.copy(), second.matrix.copy()
    p.set_model_locked([tree])
    p.move_items([house_], [tree, car], 0.0, 0.0, 2.0)
    smart_automation.run_snap_ground(p, [house_], [tree, car])
    assert p.building(house_).base_z == 0.0 and np.allclose(p.group(first.id).matrix, was)
    p.push_pull_face(house_, (9.0, 0.0, 1.5), S, 0.5)
    p.sync_definition(first.id)
    bids, mids = p.group_items(second.id)
    assert np.allclose(p.group(second.id).matrix, there) and [p.building(b).base_z for b in bids] == [0.0]
    assert all(abs(p.model(m).matrix[2, 3]) < 1e-6 for m in mids)


@pytest.mark.parametrize("roof, pitch", [("hip", 1.0), ("hip", 2.0), ("pyramid", 2.0), ("gable", 2.0)])
def test_a_chimney_on_the_top_of_the_walls_goes_with_its_own_house(roof, pitch):
    """It comes out through a very low roof."""
    p = scene(box(0, 0, 12, 8), height=3.2)
    b = p.buildings[0].id
    chimney = lamp(p, (6.0, 2.0, 3.2), (0.0, 0.0, 1.0), size=0.5)
    p.set_roof(b, RoofSpec(roof, pitch=pitch, overhang=0.6))
    was = where(p, chimney)
    p.move_items([b], [], 0.0, 10.0)
    assert went(was, where(p, chimney), shift(0, 10))


@pytest.mark.parametrize("glue", ["any", "horizontal"])
@pytest.mark.parametrize("roof, pitch", [("gable", 10.0), ("gable", 17.0), ("hip", 5.0), ("shed", 5.0)])
def test_what_stands_on_an_annex_is_not_on_the_low_roof_over_it(roof, pitch, glue):
    p = scene(box(0, 0, 10, 7), height=3.2)
    b = p.buildings[0].id
    p.set_roof(b, RoofSpec(roof, pitch=pitch, overhang=0.6))
    p.set_roof_locked(b, True)
    s = p.building(b).roof.solid
    f = next(f for f in range(len(s.faces)) if s.normal(f)[2] > 0.5 and s.normal(f)[1] < -0.01)
    n, middle = s.normal(f), s.loop_points(f).mean(axis=0)
    at = middle + (0.0, -0.3 - middle[1], (0.3 + middle[1]) * n[1] / n[2])  # on that slope, over the eaves
    top = at[2] - 0.45
    p.add_building(box(0, -4, 10, 0), top, base_z=0.0)
    bench, light = (lamp(p, q, (0.0, 0.0, 1.0), glue=glue, size=0.15) for q in ((5.0, -0.3, top), (2.0, at[1], at[2])))
    was = where(p, bench, light)
    p.move_items([b], [], 0.0, 10.0)
    now = where(p, bench, light)
    assert went({bench: was[bench]}, now, np.eye(4)) and went({light: was[light]}, now, shift(0, 10))
    p.undo()
    p.push_pull_face(b, middle, n, 0.5)
    now = where(p, bench, light)
    assert went({bench: was[bench]}, now, np.eye(4)) and went({light: was[light]}, now, shift(*(0.5 * n)))


def test_what_stands_in_the_attic_stays_when_the_roof_is_pulled_up():
    p = scene(box(0, 0, 10, 7), height=3.2)
    b = p.buildings[0].id
    p.set_roof(b, RoofSpec("gable", pitch=8.0))
    p.set_roof_locked(b, True)
    s = p.building(b).roof.solid
    f = next(f for f in range(len(s.faces)) if s.normal(f)[2] > 0.5 and s.normal(f)[1] < -0.01)
    box_ = lamp(p, (5.0, 1.0, 3.2), (0.0, 0.0, 1.0), size=0.1)
    was = where(p, box_)
    p.push_pull_face(b, s.loop_points(f).mean(axis=0), s.normal(f), 0.4)
    assert went(was, where(p, box_), np.eye(4))


def with_terrain(p):
    """The Drape tool of a window with a flat piece of ground at height 0."""
    from types import SimpleNamespace

    from postterra_sketchmapper.ui.sandbox_tools import SandboxTools

    class Tool(SandboxTools):
        def __init__(self):
            self.project = p

        def terrains(self):
            return [None]

        def _model_mesh(self, _t):
            return np.array([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)], float), np.array(
                [(0, 1, 2), (0, 2, 3)])

        def _after_model_change(self, *_a, **_k):
            pass

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a: None)

    return Tool()


# ---------------------------------------------------------------------------------------------- what else looks at it
def test_sizes_and_middles_are_those_of_the_house(prj):
    b = prj.buildings[0]
    big = lamp(prj, (5.0, 0.0, 2.6), size=1.0)
    lo, hi = prj._pose_bounds(prj.item_pose([b.id], []))
    assert np.allclose(lo, (0, 0, 0)) and np.allclose(hi, (10, 6, 3))
    prj.rotate_items([b.id], [], 180.0)
    assert np.allclose(prj.building(b.id).polygon.bounds, (0, 0, 10, 6)) and on(prj, big) == [[0]]


def test_nothing_is_in_the_way_of_a_house_but_what_is_not_its_own(prj):
    b = prj.buildings[0]
    base = prj.item_pose([b.id], [])
    moving = overlap.colliders_from_pose(prj, base, [b.id], [])
    static = overlap.iter_colliders(prj, ignore_buildings=[b.id])
    assert len(moving) == 5 and [(c.kind, c.item_id) for c in static] == [("building", prj.buildings[1].id)]
    assert overlap.clamp_move_delta(moving, 3.0, -4.0, 0.0, static)[3] is False


def test_a_house_joined_to_another_leaves_its_doors_in_place(prj):
    a = prj.add_building(box(8, 0, 18, 6), 3.0, base_z=0.0)
    window = put(prj, x=15.0, k=2)
    was = where(prj, *prj.things, window)
    solid_ops.solid_op(prj, "union", ("b", prj.buildings[0].id), ("b", a.id))
    assert len(prj.buildings) == 2
    assert went(was, where(prj, *prj.things, window), np.eye(4))


def test_things_put_in_a_row_or_on_the_ground_keep_their_doors(prj):
    up = prj.add_building(box(0, 40, 10, 46), 3.0, base_z=2.0)
    high = put(prj, k=2, z=3.6)
    was = where(prj, *prj.things, high)
    smart_automation.run_snap_ground(prj)
    assert went({high: was[high]}, where(prj, high), shift(0, 0, -2))
    assert went({g: was[g] for g in prj.things}, where(prj, *prj.things), np.eye(4)), "no window falls to the ground"
    was = where(prj, *prj.things, high)
    smart_automation.run_align_space(prj, gap_m=2.0, axis="X")
    assert len({round(b.polygon.bounds[1], 6) for b in prj.buildings}) == 1
    assert on(prj, *prj.things, high) == [[0]] * 4 + [[2]] and up.id == prj.buildings[2].id


# ---------------------------------------------------------------------------------------------- with the mouse
def test_moved_with_the_mouse_copied_on_the_way_and_put_back(win, monkeypatch):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    things = [put(prj, "door_panel", 2.0), put(prj)]
    win._after_model_change(select=[])
    aim(win, (5, -30, 14), (5, 0, 1.5))
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    monkeypatch.setattr(win, "osnap_on", False)
    searches, search = [], opening_fit.on_buildings
    monkeypatch.setattr(opening_fit, "on_buildings", lambda *a: searches.append(a) or search(*a))
    all_was, was, steps = shapes(prj), where(prj, *things), len(prj._undo)

    def house(bid):
        return shift(*(np.array(prj.building(bid).polygon.bounds[:2])))

    win.set_mode("movebld")
    click(win, px(win, (4.5, 0, 2.6)))
    move(win, px(win, (4.5, -2, 2.6)))
    n = len(searches)
    for y in (-3, -4, -5, -6):
        move(win, px(win, (4.5, y, 2.6)))
    assert len(searches) == n, "a step of the drag does not look for the doors again"
    assert house(b.id)[1, 3] < -4 and went(was, where(prj, *things), house(b.id))
    win._ctrl_tapped()  # the house goes back, a copy goes on
    move(win, px(win, (4.5, -9, 2.6)))
    c, new = prj.buildings[-1].id, [g.id for g in prj.groups if g.id not in things]
    now = where(prj, *new)
    assert len(prj.buildings) == 2 and len(new) == 2 and went(was, where(prj, *things), np.eye(4))
    assert house(c)[1, 3] < -7 and went(was, dict(zip(things, now.values())), house(c))
    win._ctrl_tapped()  # and the house itself again
    assert len(prj.buildings) == 1 and len(prj.groups) == 2 and went(was, where(prj, *things), house(b.id))
    win.escape_pressed()
    assert shapes(prj) == all_was and len(prj._undo) == steps


@pytest.mark.parametrize("way", ["Delete", "Cut"])
def test_a_locked_house_keeps_its_doors_when_all_is_deleted_or_cut(win, way):  # noqa: F811
    prj = win.project
    b, c = (prj.add_building(p, 3.0, base_z=0.0) for p in (box(0, 0, 10, 6), box(0, 20, 10, 26)))
    door, window = put(prj, "door_panel", 2.0), put(prj, k=1)
    lock(prj, b.id, locked=True)
    win._after_model_change(select=[])
    win._set_selection({b.id, c.id}, {m.id for m in prj.models})
    (win.delete_selection if way == "Delete" else win.cut_selection)()
    assert [x.id for x in prj.buildings] == [b.id] and prj.group(door) is not None and prj.group(window) is None
    said = win.statusBar().currentMessage()
    assert ("Erased 2 object(s) · 2 locked, kept" if way == "Delete" else "Cut 2 items, 2 locked left") in said


def test_a_new_thing_is_not_hidden_because_a_door_that_went_was(win):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    door = model_of(prj, put(prj, "door_panel", 2.0, k=len(prj.buildings) - 1))
    win._after_model_change(select=[b.id])
    win.set_model_hidden(door, True)
    win.delete_buildings()
    assert prj.model(door) is None and door not in win.hidden_models, "the next model gets its number"


@pytest.mark.parametrize("way", ["Delete", "Cut"])
def test_a_hidden_door_is_still_hidden_when_its_house_comes_back(win, way):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    door, window = (model_of(prj, put(prj, *a, k=len(prj.buildings) - 1)) for a in (("door_panel", 2.0), ()))
    win._after_model_change(select=[b.id])
    win.set_model_hidden(door, True)
    (win.delete_selection if way == "Delete" else win.cut_selection)()
    assert prj.model(door) is None and prj.model(window) is None
    prj.checkpoint()
    lamp(prj, (20.0, 0.0, 1.0), name="Lamp")
    win._after_model_change()
    assert not win.hidden_models
    while prj.building(b.id) is None:
        win.undo()
    assert win.hidden_models == {door} and prj.view_hidden_models == {door}
    win.redo()
    assert not win.hidden_models
    win.undo()
    assert win.hidden_models == {door}
    win.set_model_hidden(door, False)
    win.redo(), win.undo()
    assert not win.hidden_models, "as it was when the house went the last time"


def test_a_saved_design_has_no_links_and_needs_none(prj, tmp_path):
    prj.save(tmp_path / "house.ptsm")
    again = Project.open(tmp_path / "house.ptsm")
    assert again.attached == {} and len(again._with_attached([again.buildings[0].id], ())) == 4
