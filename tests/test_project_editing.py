"""Undo/redo, per-building materials and building ids on model objects."""
import numpy as np
import pytest

from postterra_sketchmapper import demo_data
from postterra_sketchmapper.outlines import WALL
from postterra_sketchmapper.project import Project


@pytest.fixture(scope="module")
def demo_files(tmp_path_factory):
    return demo_data.write_demo_files(tmp_path_factory.mktemp("demo_edit"))


@pytest.fixture
def built(demo_files):
    prj = Project()
    prj.load(demo_files["las"])
    prj.extract_outlines()
    prj.build_3d()
    return prj


def wall_spot(building):
    ring = np.asarray(building.polygon.exterior.coords)
    a, b = ring[0], ring[1]
    d = (b - a) / np.linalg.norm(b - a)
    centre = np.array([*(a + b) / 2, (building.base_z + building.roof_z) / 2])
    return centre, np.array([d[1], -d[0], 0.0]), np.array([*d, 0.0])


def red_image(w=40, h=20):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = img[..., 3] = 255
    return img


# ---------------------------------------------------------------- undo / redo
def test_undo_and_redo_adding_a_sticker(built):
    c, n, _ = wall_spot(built.buildings[0])
    built.add_sticker(red_image(), c, n, 2.0)

    assert built.undo()
    assert built.stickers == []
    assert built.redo()
    assert len(built.stickers) == 1 and len(built.stickers[0].decal.faces) > 0


def test_undo_brings_back_a_deleted_building_and_its_block(built):
    faces = len(built.building_mesh.faces)
    built.remove_buildings([built.buildings[0].id])

    built.undo()

    assert len(built.buildings) == 3
    assert len(built.building_mesh.faces) == faces


def test_undo_restores_a_changed_height(built):
    b = built.buildings[0]
    h = b.height
    built.set_building_height(b.id, h + 5)

    built.undo()

    assert built.buildings[0].height == pytest.approx(h)


def test_a_whole_drag_is_undone_in_one_step(built):
    c, n, along = wall_spot(built.buildings[0])
    st = built.add_sticker(red_image(), c, n, 2.0)

    built.checkpoint()
    for k in (1, 2, 3):
        built.update_sticker(st, center=c + along * k, checkpoint=False)
    built.undo()

    assert np.allclose(built.stickers[0].center, c)


def test_a_new_edit_clears_redo(built):
    c, n, _ = wall_spot(built.buildings[0])
    built.add_sticker(red_image(), c, n, 2.0)
    built.undo()
    assert built.can_redo

    built.set_color(WALL, (10, 20, 30))

    assert not built.can_redo


def test_a_sticker_with_nothing_underneath_is_refused_without_an_undo_step(built):
    with pytest.raises(ValueError):
        built.add_sticker(red_image(), [5000, 5000, 0], [0, -1, 0], 2.0)

    assert built.stickers == []
    built.undo()  # the latest step must still be "Build 3D", not a sticker
    assert built.building_mesh is None


def test_undo_is_empty_after_loading_new_data(built, demo_files):
    built.load(demo_files["obj"], up_axis="y")

    assert not built.can_undo


# ---------------------------------------------------------------- per-building materials
def test_material_can_go_on_selected_buildings_only(built):
    b1 = built.buildings[0]

    built.set_surface_texture("walls", red_image(8, 8), 2.0, name="Brick", building_ids=[b1.id])

    walls = [o for o in built.model_objects() if o.name.startswith("walls")]
    textured = [o for o in walls if o.image is not None]
    plain = [o for o in walls if o.image is None]
    assert len(textured) == 1 and set(textured[0].building_ids) == {b1.id}
    assert len(plain) == 1 and b1.id not in set(plain[0].building_ids)


def test_selected_building_material_overrides_the_global_one(built):
    b1 = built.buildings[0]
    built.set_surface_texture("walls", red_image(8, 8), 2.0, name="Everywhere")
    built.set_surface_texture("walls", red_image(16, 16), 1.0, name="Special", building_ids=[b1.id])

    walls = {o.name: o for o in built.model_objects() if o.name.startswith("walls")}

    assert set(walls["walls_Special"].building_ids) == {b1.id}
    assert b1.id not in set(walls["walls"].building_ids)
    assert walls["walls"].image is not None


def test_clearing_selected_buildings_falls_back_to_the_global_material(built):
    b1 = built.buildings[0]
    built.set_surface_texture("walls", red_image(8, 8), 2.0, name="Everywhere")
    built.set_surface_texture("walls", red_image(16, 16), 1.0, name="Special", building_ids=[b1.id])

    built.clear_surface_texture("walls", building_ids=[b1.id])

    walls = [o for o in built.model_objects() if o.name.startswith("walls")]
    assert len(walls) == 1 and b1.id in set(walls[0].building_ids)


def test_every_model_face_knows_its_building(built):
    built.set_surface_texture("roof", red_image(8, 8), 2.0)
    ids = {b.id for b in built.buildings}

    for o in built.model_objects():
        assert len(o.building_ids) == len(o.faces)
        assert set(o.building_ids) <= ids


def test_per_building_materials_survive_save_and_open(built, tmp_path):
    b1 = built.buildings[0]
    built.set_surface_texture("roof", red_image(16, 16), 1.5, name="Special", building_ids=[b1.id])
    path = tmp_path / "per_building.ptsm"

    built.save(path)
    again = Project.open(path)

    tex = again.building_textures[b1.id]["roof"]
    assert (tex.name, tex.tile_w) == ("Special", 1.5)
    assert tex.image.shape[:2] == (16, 16)
