"""Scale with stretch, as SketchUp's grips (docs/superpowers/specs/2026-12-14-scale-stretch-design.md): the grips of a
box, which axes each stretches, the point the mouse puts the grip at, typed values, and stretching buildings, models,
stickers and rooms in one undo step. The window's part is in tests/test_scale_grips_window.py."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import stretch as st

LO, HI = np.array([0.0, 0.0, 0.0]), np.array([6.0, 4.0, 3.0])


def test_26_grips_8_corners_12_edges_6_faces():
    g = st.grips(LO, HI)
    assert len(g) == 26
    counts = [sum(1 for k in grip.key if k) for grip in g]
    assert (counts.count(1), counts.count(2), counts.count(3)) == (6, 12, 8)
    assert np.allclose(next(x.point for x in g if x.key == (1, 0, 0)), (6.0, 2.0, 1.5))
    assert np.allclose(next(x.point for x in g if x.key == (-1, 1, 1)), (0.0, 4.0, 3.0))


def test_a_face_grip_stretches_its_one_axis_from_the_opposite_face_or_with_ctrl_the_middle():
    key = (1, 0, 0)
    assert np.allclose(st.factors(LO, HI, key, st.anchor(LO, HI, key), (9.0, 2.0, 1.5)), (1.5, 1.0, 1.0))
    mid = st.anchor(LO, HI, key, centre=True)
    assert np.isclose(mid[0], 3.0)
    assert np.allclose(st.factors(LO, HI, key, mid, (7.5, 2.0, 1.5)), (1.5, 1.0, 1.0))
    assert np.allclose(st.factors(LO, HI, (0, 0, -1), st.anchor(LO, HI, (0, 0, -1)), (3, 2, -3.0)), (1, 1, 2))


def test_an_edge_grip_stretches_two_axes_a_corner_all_three_and_shift_turns_that_round():
    edge = (1, 0, 1)
    a = st.anchor(LO, HI, edge)
    assert np.allclose(st.factors(LO, HI, edge, a, (12.0, 2.0, 4.5)), (2.0, 1.0, 1.5))
    assert np.allclose(st.factors(LO, HI, edge, a, (12.0, 2.0, 6.0), uniform=True), (2.0, 2.0, 2.0))
    corner = (1, 1, 1)
    a = st.anchor(LO, HI, corner)
    assert st.default_uniform(corner) and not st.default_uniform(edge)
    assert np.allclose(st.factors(LO, HI, corner, a, (12.0, 8.0, 6.0)), (2.0, 2.0, 2.0))
    # Shift on a corner: the plan axes on their own, the height stays
    assert np.allclose(st.factors(LO, HI, corner, a, (12.0, 6.0, 3.0), uniform=False), (2.0, 1.5, 1.0))


def test_a_grip_never_goes_through_its_anchor():
    key = (1, 0, 0)
    f = st.factors(LO, HI, key, st.anchor(LO, HI, key), (-5.0, 2.0, 1.5))
    assert 0 < f[0] <= st.MIN_FACTOR and f[1] == f[2] == 1.0


def test_with_the_snap_on_the_size_goes_in_whole_steps():
    f = st.snapped(LO, HI, (1, 0, 0), (1.42, 1.0, 1.0), 0.5)  # 6 m wide -> 8.52 m -> 8.5 m
    assert np.allclose(f, (8.5 / 6.0, 1.0, 1.0))
    f = st.snapped(LO, HI, (1, 1, 1), (1.3, 1.3, 1.3), 0.5, uniform=True)  # uniform: the first axis decides
    assert np.allclose(f, (8.0 / 6.0,) * 3)


def test_where_the_mouse_ray_puts_the_grip():
    o, d = np.array([9.0, -10.0, 1.5]), np.array([0.0, 1.0, 0.0])
    p = st.grip_point(LO, HI, (1, 0, 0), st.anchor(LO, HI, (1, 0, 0)), o, d)  # along red through the grip
    assert np.allclose(p, (9.0, 2.0, 1.5))
    p = st.grip_point(LO, HI, (1, 0, 1), st.anchor(LO, HI, (1, 0, 1)), np.array([12.0, -10.0, 4.5]), d)  # its plane
    assert np.allclose(p, (12.0, 2.0, 4.5))
    corner = (1, 1, 1)  # uniform: along the line from the anchor through the grip
    p = st.grip_point(LO, HI, corner, st.anchor(LO, HI, corner), np.array([12.0, 8.0, 20.0]), np.array([0, 0, -1.0]))
    assert np.allclose(p, (12.0, 8.0, 6.0), atol=1e-6)


@pytest.mark.parametrize("text, key, uniform, want", [
    ("2", (1, 0, 0), False, (2, 1, 1)),
    ("2", (1, 1, 1), True, (2, 2, 2)),
    ("2", (1, 0, 0), True, (2, 2, 2)),  # Shift: keeps proportions
    ("2,1.5", (1, 0, 1), False, (2, 1, 1.5)),  # an edge grip: its two axes, red before blue
    ("2,1,1", (0, 0, 1), False, (2, 1, 1)),  # red, green, blue
    ("0.5;1;2", (1, 1, 1), True, (0.5, 1, 2)),
    ("9m", (1, 0, 0), False, (1.5, 1, 1)),  # the new size along the grip's axis
    ("150cm", (0, 0, 1), False, (1, 1, 0.5)),
    ("-1", (1, 0, 0), False, (-1, 1, 1)),  # SketchUp Scale -1 mirror along red
    ("-0.5", (1, 1, 1), True, (-0.5, -0.5, -0.5)),  # uniform negative mirror
    ("-1,1,1", (1, 1, 1), True, (-1, 1, 1)),
    ("-1,1.5", (1, 0, 1), False, (-1, 1, 1.5)),
])
def test_typed_values(text, key, uniform, want):
    assert np.allclose(st.typed(text, LO, HI, key, uniform), want)


@pytest.mark.parametrize("text", ["0", "-0", "1e-9", "nan", "2,1", "abc", "1,2,3,4"])
def test_typed_values_that_make_no_sense_say_so(text):
    with pytest.raises(ValueError):
        st.typed(text, LO, HI, (1, 0, 0), False)


def test_the_status_text_names_the_axes_as_sketchup():
    assert st.describe((1.42, 1.0, 1.0), LO, HI, (1, 0, 0), False) == "Red scale 1.42 · 8.52 m"
    assert st.describe((0.5, 1.0, 1.2), LO, HI, (1, 0, 1), False) == "Red, Blue scale 0.50, 1.20"
    assert st.describe((2.0, 2.0, 2.0), LO, HI, (1, 1, 1), True) == "Scale 2.00"
    assert st.describe((-1.0, 1.0, 1.0), LO, HI, (1, 0, 0), False) == "Red scale -1.00 (Mirrored)"
    assert st.describe((-1.0, -1.0, -1.0), LO, HI, (1, 1, 1), True) == "Scale -1.00 (Mirrored)"
    assert st.describe((-1.0, 1.0, 1.2), LO, HI, (1, 0, 1), False) == "Red, Blue scale -1.00, 1.20 (Mirrored)"


# ------------------------------------------------------------------ stretching things in a project
@pytest.fixture
def prj():
    from postterra_sketchmapper.project import Project

    return Project()


def test_a_building_stretched_along_red_and_up_in_one_undo_step(prj):
    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    undo = len(prj._undo)
    st.stretch_items(prj, [b.id], [], (1.5, 1.0, 2.0), (0.0, 0.0, 0.0))
    nb = prj.building(b.id)
    assert np.allclose(nb.polygon.bounds, (0, 0, 9, 4)) and np.isclose(nb.roof_z, 6.0)
    assert len(prj._undo) == undo + 1
    prj.undo()
    assert np.allclose(prj.building(b.id).polygon.bounds, (0, 0, 6, 4)) and np.isclose(prj.building(b.id).roof_z, 3)


def test_a_shaped_building_and_a_model_stretch_too(prj):
    from postterra_sketchmapper.loaders import MeshPart

    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    prj.split_face(b.id, (3.0, 0.0, 1.5), (0.0, -1.0, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, 3.0))  # now a shaped solid
    part = MeshPart(vertices=np.array([[10, 0, 0], [12, 0, 0], [12, 2, 0], [10, 2, 1.0]], float),
                    faces=np.array([[0, 1, 2], [0, 2, 3]]), color=(200, 200, 200), name="m")
    m = prj._add_geo_model("m", [part], "test")
    st.stretch_items(prj, [b.id], [m.id], (1.0, 2.0, 1.0), (0.0, 0.0, 0.0))
    s = prj.building(b.id).solid
    assert s is not None and np.allclose(s.vertices[:, 1].max(), 8.0)
    lo, hi = prj.model(m.id).bounds()
    assert np.allclose((lo[1], hi[1]), (0.0, 4.0))


def test_a_sticker_on_a_stretched_wall_stretches_along_the_wall(prj):
    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    s = prj.add_sticker(np.zeros((4, 4, 4), np.uint8), (3.0, 0.0, 1.5), (0.0, -1.0, 0.0), 1.0, 1.0)
    s.building_id = b.id
    st.stretch_items(prj, [b.id], [], (1.5, 1.0, 2.0), (0.0, 0.0, 0.0))
    s = prj.stickers[-1]
    assert np.isclose(s.width, 1.5) and np.isclose(s.height, 2.0)
    assert np.allclose(s.center, (4.5, 0.0, 3.0), atol=1e-6)


def test_a_room_stretches_in_its_own_axes_and_keeps_its_walls(prj):
    from postterra_sketchmapper import rooms as rm

    room, _ = prj.add_room((0.0, 0.0), (4.0, 3.0))
    undo = len(prj._undo)
    new = st.stretch_room(prj, room.id, (1.5, 1.0, 1.0), (0.0, 0.0))  # about its west wall
    assert len(prj._undo) == undo + 1
    lo, hi = np.min(new.world_outline(), axis=0), np.max(new.world_outline(), axis=0)
    assert np.allclose((lo, hi), ((0.0, 0.0), (6.0, 3.0)))
    assert np.isclose(new.thickness, room.thickness) and np.isclose(new.height, room.height)
    assert rm.find(prj.rooms, room.id) == new
    up = st.stretch_room(prj, room.id, (1.0, 1.0, 1.5), (0.0, 0.0))
    assert np.isclose(up.height, room.height * 1.5) and np.isclose(up.base_z, room.base_z)
    prj.undo()
    prj.undo()
    assert rm.find(prj.rooms, room.id) == room


def test_a_room_will_not_stretch_into_its_neighbour_or_to_nothing(prj):
    from postterra_sketchmapper import rooms as rm

    room, _ = prj.add_room((0.0, 0.0), (4.0, 3.0))
    prj.add_room((6.0, 0.0), (9.0, 3.0))
    undo = len(prj._undo)
    with pytest.raises(rm.RoomError, match="run into"):
        st.stretch_room(prj, room.id, (2.0, 1.0, 1.0), (0.0, 0.0))
    with pytest.raises(rm.RoomError, match="small"):
        st.stretch_room(prj, room.id, (0.05, 1.0, 1.0), (0.0, 0.0))
    assert len(prj._undo) == undo and rm.find(prj.rooms, room.id) == room


from postterra_sketchmapper import stretch as sg  # noqa: E402


def _turned_house(prj, deg=21.3, roof=True):
    from shapely.affinity import rotate

    from postterra_sketchmapper.roofs import RoofSpec

    b = prj.add_building(rotate(box(30, 10, 50, 22), deg, origin=(0, 0)), 6.0)
    if roof:
        prj.set_roof(b.id, RoofSpec("gable"))
    return prj.building(b.id)


def _in_own_axes(b, deg=21.3):
    from shapely.affinity import rotate

    return rotate(b.polygon, -deg, origin=(0, 0))


@pytest.mark.parametrize("roof", [False, True])
def test_the_box_of_a_turned_building_lies_along_its_walls_and_a_stretch_keeps_its_corners_square(prj, roof):
    b = _turned_house(prj, roof=roof)
    pose = prj.item_pose([b.id], [])
    turn = sg.pose_angle(prj, pose)
    assert turn == pytest.approx(21.3, abs=1e-6)
    lo, hi = prj._pose_bounds(pose, turn)
    assert np.allclose(lo[:2], (30, 10)) and np.allclose(hi[:2], (50, 22))  # as tight as the building itself
    before = None if not roof else (b.roof.solid.vertices @ sg.turned(-turn)[:3, :3].T)
    sg.stretch_items(prj, [b.id], [], (2, 1, 1), (30, 16, 0), turn=turn)
    b = prj.building(b.id)
    own = _in_own_axes(b)
    assert own.bounds == pytest.approx((30, 10, 70, 22)) and own.area == pytest.approx(40 * 12)
    if roof:
        after = b.roof.solid.vertices @ sg.turned(-turn)[:3, :3].T
        assert np.allclose(np.ptp(after[:, 1]), np.ptp(before[:, 1]), atol=1e-6)  # only its own length grew
        assert np.ptp(after[:, 0]) > 1.8 * np.ptp(before[:, 0])
    prj.undo()
    assert _in_own_axes(prj.building(b.id)).bounds == pytest.approx((30, 10, 50, 22))


def test_round_things_and_things_turned_differently_keep_the_plain_box(prj):
    from shapely.geometry import Point

    round_ = prj.add_building(Point(100, 0).buffer(5, 8), 4.0)
    assert sg.pose_angle(prj, prj.item_pose([round_.id], [])) == 0.0
    a, b = _turned_house(prj), prj.add_building(box(200, 0, 210, 5), 3.0)
    assert sg.pose_angle(prj, prj.item_pose([b.id], [])) == 0.0
    assert sg.pose_angle(prj, prj.item_pose([a.id, b.id], [])) == 0.0
