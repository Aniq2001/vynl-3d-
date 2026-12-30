"""The paint of a face stays on that face when the building changes: the door of a small model, set 4 cm into a plain
wall and painted, gave its paint to the whole wall when the roof was pulled up (the owner's video of 29 December). A
plain face is as much a face as a painted one when each face looks for the one it was."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project

PIC = np.full((8, 8, 3), (90, 40, 30), np.uint8)
FRONT, UP = (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)
WALL, ROOF = (1.8, 0.0, 0.3), (1.0, 0.7, 0.61)
DOOR_AREA = 0.2 * 0.4


def house(depth=0.04):
    """A plain block 2.3 x 1.4 x 0.61 m with a door from its foot, *depth* into the front wall."""
    p = Project()
    b = p.add_building(box(0, 0, 2.3, 1.4), 0.61).id
    p.split_face(b, (0.8, 0, 0.2), FRONT, (0.7, 0, 0), (0.7, 0, 0.4), (0.9, 0, 0.4), (0.9, 0, 0))
    if depth:
        p.push_pull_face(b, (0.8, 0, 0.2), FRONT, -depth)
    return p, b


def paint(p, bid, at):
    p.set_face_texture(bid, p.face_key_at(bid, at, FRONT), PIC, 0.9, 0.6, name="DOOR BROWN")


def painted(p, bid):
    """The areas of the painted faces, the smallest first."""
    s = p.building(bid).solid
    return sorted(float(s.polygon2d(int(k.split(":")[1]))[0].area) for k in p.building_face_textures.get(bid, {}))


@pytest.mark.parametrize("depth", (0.0, 0.01, 0.04, 0.14, 0.3))
@pytest.mark.parametrize("up", (0.11, -0.1, 1.5))
def test_pulling_the_roof_leaves_the_paint_on_the_door(depth, up):
    p, b = house(depth)
    paint(p, b, (0.8, depth, 0.2))
    p.push_pull_face(b, ROOF, UP, up)
    assert painted(p, b) == pytest.approx([DOOR_AREA])


def test_a_drag_step_by_step_and_undo():
    p, b = house()
    paint(p, b, (0.8, 0.04, 0.2))
    z = 0.61
    for step in (0.03, 0.05, -0.02, 0.05):
        p.push_pull_face(b, (1.0, 0.7, z), UP, step)
        z += step
        assert painted(p, b) == pytest.approx([DOOR_AREA])
    p.undo()
    assert painted(p, b) == pytest.approx([DOOR_AREA])


@pytest.mark.parametrize("out", (0.1, -0.02, 0.5))
def test_pushing_the_plain_wall_leaves_the_paint_on_the_door(out):
    p, b = house()
    paint(p, b, (0.8, 0.04, 0.2))
    p.push_pull_face(b, WALL, FRONT, out)
    assert painted(p, b) == pytest.approx([DOOR_AREA])


@pytest.mark.parametrize("move", (0.02, -0.06, -0.5))
def test_pushing_the_painted_door_takes_its_paint_along(move):
    p, b = house()
    paint(p, b, (0.8, 0.04, 0.2))
    p.push_pull_face(b, (0.8, 0.04, 0.2), FRONT, move)
    assert painted(p, b) == pytest.approx([DOOR_AREA])


@pytest.mark.parametrize("do", ("roof", "wall"))
def test_a_painted_wall_does_not_paint_its_plain_door(do):
    p, b = house()
    paint(p, b, WALL)
    was = painted(p, b)
    if do == "roof":
        p.push_pull_face(b, ROOF, UP, 0.11)
        assert painted(p, b) == pytest.approx([was[0] + 2.3 * 0.11])
    else:
        p.push_pull_face(b, WALL, FRONT, 0.1)
        assert painted(p, b) == pytest.approx(was)


def test_both_halves_of_a_painted_wall_that_is_cut_stay_painted():
    p, b = house()
    paint(p, b, WALL)
    was = painted(p, b)[0]
    p.split_face(b, WALL, FRONT, (1.5, 0, 0), (1.5, 0, 0.61))
    assert len(painted(p, b)) == 2 and sum(painted(p, b)) == pytest.approx(was)


def test_two_paints_keep_their_own_faces():
    p, b = house()
    paint(p, b, (0.8, 0.04, 0.2))
    p.set_face_texture(b, p.face_key_at(b, WALL, FRONT), PIC[..., ::-1].copy(), 1, 1, name="WALL")
    p.push_pull_face(b, ROOF, UP, 0.11)
    s = p.building(b).solid
    got = {t.name: float(s.polygon2d(int(k.split(":")[1]))[0].area) for k, t in p.building_face_textures[b].items()}
    assert got == pytest.approx({"DOOR BROWN": DOOR_AREA, "WALL": 2.3 * 0.72 - DOOR_AREA})
