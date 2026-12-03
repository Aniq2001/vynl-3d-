"""Project-level modelling: draw, push/pull, move, rotate - with stickers following their building."""
import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import demo_data, modeling
from postterra_sketchmapper.project import Project


def red(w=40, h=20):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = img[..., 3] = 255
    return img


def area(st):
    return trimesh.Trimesh(st.decal.vertices, st.decal.faces, process=False).area


@pytest.fixture
def scene():
    prj = Project()
    prj.new_scene()
    return prj


@pytest.fixture
def house(scene):
    """10 x 6 m, 8 m high, with a 2 x 1 m sticker in the middle of the south wall."""
    b = scene.add_building(box(0, 0, 10, 6), height=8)
    st = scene.add_sticker(red(), center=(5, 0, 4), normal=(0, -1, 0), width=2.0)
    return scene, b, st


# ---------------------------------------------------------------- drawing
def test_drawing_a_building_in_an_empty_scene(scene):
    b = scene.add_building(box(0, 0, 10, 6), height=8)

    assert (b.id, b.base_z, b.height) == (1, 0.0, 8.0)
    assert scene.building_mesh is not None and len(scene.building_mesh.faces) > 0
    scene.undo()
    assert scene.buildings == [] and not scene.building_mesh.faces.size


def test_new_buildings_get_new_ids(scene):
    ids = [scene.add_building(box(i * 20, 0, i * 20 + 5, 5), 3).id for i in range(3)]

    assert ids == [1, 2, 3]


def test_a_drawn_building_stands_on_the_scanned_ground(tmp_path):
    files = demo_data.write_demo_files(tmp_path)
    prj = Project()
    prj.load(files["las"])  # demo ground is at about 120 m

    b = prj.add_building(box(0, -40, 8, -32), height=5)

    assert b.base_z == pytest.approx(120.0, abs=0.5)


# ---------------------------------------------------------------- stickers belong to buildings
def test_a_sticker_remembers_its_building(house):
    _scene, b, st = house

    assert st.building_id == b.id


def test_a_sticker_moved_onto_another_building_belongs_to_it(house):
    scene, _b, st = house
    other = scene.add_building(box(20, 0, 30, 6), height=8)

    scene.update_sticker(st, center=(25, 0, 4))

    assert st.building_id == other.id


def test_deleting_a_building_deletes_its_stickers(house):
    scene, b, _st = house

    scene.remove_buildings([b.id])

    assert scene.stickers == []


# ---------------------------------------------------------------- push / pull
def test_pushing_a_wall_moves_it_and_its_sticker(house):
    scene, b, st = house
    ring, edge = modeling.nearest_edge(b.polygon, (5, 0))

    scene.push_pull_wall(b.id, ring, edge, 3.0)

    assert scene.buildings[0].polygon.bounds == pytest.approx((0, -3, 10, 6))
    assert scene.stickers[0].center == pytest.approx([5, -3, 4])
    assert area(scene.stickers[0]) == pytest.approx(2.0, rel=1e-3)


def test_a_push_pull_drag_always_starts_from_the_original_shape(house):
    scene, b, _st = house
    ring, edge = modeling.nearest_edge(b.polygon, (5, 0))
    scene.checkpoint()
    start = scene.building_pose([b.id])

    for d in (1.0, 2.5, 1.5):
        scene.push_pull_wall(b.id, ring, edge, d, checkpoint=False, base=start)

    assert scene.buildings[0].polygon.area == pytest.approx(10 * 7.5)
    scene.undo()
    assert scene.buildings[0].polygon.area == pytest.approx(60)


def test_push_pull_that_would_remove_the_building_is_refused(house):
    scene, b, _st = house
    ring, edge = modeling.nearest_edge(b.polygon, (5, 0))

    with pytest.raises(ValueError):
        scene.push_pull_wall(b.id, ring, edge, -6.0)

    assert scene.buildings[0].polygon.area == pytest.approx(60)


# ---------------------------------------------------------------- move / rotate
def test_moving_a_building_carries_its_sticker(house):
    scene, b, _st = house

    scene.move_buildings([b.id], 20, 5)

    assert scene.buildings[0].polygon.bounds == pytest.approx((20, 5, 30, 11))
    assert scene.stickers[0].center == pytest.approx([25, 5, 4])
    assert area(scene.stickers[0]) == pytest.approx(2.0, rel=1e-3)


def test_rotating_a_building_turns_its_sticker_too(house):
    scene, b, _st = house

    scene.rotate_buildings([b.id], 90)  # about the building's centre (5, 3)

    assert scene.buildings[0].polygon.bounds == pytest.approx((2, -2, 8, 8))
    st = scene.stickers[0]
    assert st.center == pytest.approx([8, 3, 4])
    assert st.normal == pytest.approx([1, 0, 0], abs=1e-9)
    assert area(st) == pytest.approx(2.0, rel=1e-3)


def test_a_move_drag_is_one_undo_step(house):
    scene, b, _st = house
    scene.checkpoint()
    start = scene.building_pose([b.id])

    for dx in (1, 2, 3):
        scene.move_buildings([b.id], dx, 0, checkpoint=False, base=start)

    assert scene.buildings[0].polygon.bounds[0] == pytest.approx(3)
    scene.undo()
    assert scene.buildings[0].polygon.bounds[0] == pytest.approx(0)
    assert scene.stickers[0].center == pytest.approx([5, 0, 4])


def test_new_scene_clears_everything(house):
    scene, _b, _st = house

    scene.new_scene()

    assert scene.buildings == [] and scene.stickers == [] and scene.data is None
