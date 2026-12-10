"""Small model tools re-made from SketchUp's extensions (quick_ops.py): select by material or tag, the Tag tool,
flip upside down, purge what is unused, remove all paint and stretch a footprint to a floor area."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project
from postterra_sketchmapper import quick_ops as qo


def _cube_part(size=1.0, z0=0.0):
    v = np.array([[x, y, z0 + z] for z in (0, size) for y in (0, size) for x in (0, size)], float)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    return MeshPart(vertices=v, faces=f, color=(200, 200, 200), name="cube")


def _scene():
    prj = Project()
    b1 = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    b2 = prj.add_building(box(10, 0, 14, 4), 3.0, base_z=0.0)
    b3 = prj.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    m1 = prj._add_geo_model("Box", [_cube_part()], "test")
    m2 = prj._add_geo_model("Box 2", [_cube_part()], "test")
    return prj, b1.id, b2.id, b3.id, m1.id, m2.id


def _brick():
    return np.full((4, 4, 3), 150, np.uint8)


# ---------------------------------------------------------------------------------------------- select same
def test_same_material_groups_by_wall_and_roof():
    prj, b1, b2, b3, m1, m2 = _scene()
    prj.set_surface_texture("walls", _brick(), 1.0, name="Brick", building_ids=[b1, b2])
    assert qo.same_material(prj, "building", b1) == ({b1, b2}, set())
    assert qo.same_material(prj, "building", b3) == ({b3}, set())  # the default colours: only the unpainted one
    prj.set_surface_texture("roof", _brick(), 1.0, name="Tiles", building_ids=[b2])
    assert qo.same_material(prj, "building", b1) == ({b1}, set())  # the roof differs now
    prj.set_model_color(m1, (255, 0, 0))
    assert qo.same_material(prj, "model", m1) == (set(), {m1})
    assert qo.same_material(prj, "model", m2) == (set(), {m2})  # in its own colours
    prj.set_model_color(m2, (255, 0, 0))
    assert qo.same_material(prj, "model", m1) == (set(), {m1, m2})


def test_same_tag():
    prj, b1, b2, b3, m1, m2 = _scene()
    prj.add_layer("Trees")
    prj.move_to_layer([b1], [m2], "Trees")
    assert qo.same_tag(prj, "building", b1) == ({b1}, {m2})
    assert qo.same_tag(prj, "model", m1) == ({b2, b3}, {m1})


# ---------------------------------------------------------------------------------------------- Tag tool
def test_tag_items_is_one_undo_step():
    prj, b1, b2, b3, m1, m2 = _scene()
    prj.add_layer("Trees")
    undo = len(prj._undo)
    assert qo.tag_items(prj, {b1, b2}, {m1}, "Trees") == 3
    assert len(prj._undo) == undo + 1
    assert {b.id for b in prj.buildings if b.layer == "Trees"} == {b1, b2}
    assert prj.model(m1).layer == "Trees"
    prj.undo()
    assert all(b.layer == "0" for b in prj.buildings) and prj.model(m1).layer == "0"
    assert qo.tag_items(prj, {b1}, set(), "0") == 0  # already there: no undo step
    assert len(prj._undo) == undo


def test_tag_items_leaves_locked_items_alone():
    prj, b1, b2, b3, m1, m2 = _scene()
    prj.add_layer("Locked")
    prj.add_layer("Trees")
    prj.move_to_layer([b1], [], "Locked")
    prj.set_layer_locked("Locked", True)
    assert qo.tag_items(prj, {b1, b2}, set(), "Trees") == 1
    assert prj.building(b1).layer == "Locked" and prj.building(b2).layer == "Trees"


# ---------------------------------------------------------------------------------------------- flip upside down
def test_flip_z_turns_a_model_upside_down():
    prj, b1, b2, b3, m1, m2 = _scene()
    before, _ = prj.model(m1).world_mesh()
    undo = len(prj._undo)
    assert qo.flip_z(prj, [], [m1]) == 1
    after, _ = prj.model(m1).world_mesh()
    assert np.allclose(after[:, :2], before[:, :2])
    assert np.allclose(after[:, 2], 1.0 - before[:, 2])  # about its middle height (0.5)
    assert len(prj._undo) == undo + 1 and prj.model(m1).mirrored


def test_flip_z_leaves_a_block_alone():
    prj, b1, b2, b3, m1, m2 = _scene()
    poly = prj.building(b1).polygon
    undo = len(prj._undo)
    assert qo.flip_z(prj, [b1], []) == 0
    assert prj.building(b1).polygon.equals(poly) and len(prj._undo) == undo


# ---------------------------------------------------------------------------------------------- purge, remove paint
def test_purge_removes_unused_components_and_empty_tags_only():
    prj, b1, b2, b3, m1, m2 = _scene()
    prj.make_component([b1], [], name="Kiosk", replace_selection=False)
    for name in ("Empty", "Trees", "Now"):
        prj.add_layer(name)
    prj.move_to_layer([b2], [], "Trees")
    prj.set_current_layer("Now")
    undo = len(prj._undo)
    assert qo.purge_unused(prj) == {"components": ["Kiosk"], "tags": ["Empty"]}
    assert [lay.name for lay in prj.layers] == ["0", "Trees", "Now"]
    assert not prj.definitions and len(prj._undo) == undo + 1
    assert qo.purge_unused(prj) == {"components": [], "tags": []} and len(prj._undo) == undo + 1
    prj.undo()
    assert "Empty" in [lay.name for lay in prj.layers] and [d.name for d in prj.definitions] == ["Kiosk"]


def test_remove_all_paint_and_undo():
    prj, b1, b2, b3, m1, m2 = _scene()
    prj.set_surface_texture("walls", _brick(), 1.0, name="Brick", building_ids=[b1])
    prj.set_model_color(m1, (255, 0, 0))
    undo = len(prj._undo)
    assert qo.remove_all_paint(prj) == 2
    assert not prj.building_textures and prj.model(m1).color is None
    assert len(prj._undo) == undo + 1
    assert qo.remove_all_paint(prj) == 0 and len(prj._undo) == undo + 1
    prj.undo()
    assert b1 in prj.building_textures and prj.model(m1).color == (255, 0, 0)


# ---------------------------------------------------------------------------------------------- stretch to area
def test_stretch_to_area_even():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    undo = len(prj._undo)
    nb = qo.stretch_to_area(prj, b.id, 200.0)
    assert abs(nb.area - 200.0) < 1e-6 and len(prj._undo) == undo + 1
    assert np.allclose(nb.polygon.centroid.coords[0], (5.0, 5.0))
    assert nb.height == pytest.approx(3.0)


def test_stretch_to_area_along_x():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    nb = qo.stretch_to_area(prj, b.id, 200.0, axis="x")
    assert np.allclose(nb.polygon.bounds, (-5.0, 0.0, 15.0, 10.0))


def test_stretch_to_area_scales_a_shaped_building_too():
    from postterra_sketchmapper.solid import Solid

    prj = Project()
    b = prj.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    prj.set_building_height(b.id, 3.0)
    solid = Solid.from_prism(box(0, 0, 10, 10), 0.0, 3.0)
    from postterra_sketchmapper.project import _with_solid
    prj.buildings[0] = _with_solid(prj.buildings[0], solid)
    nb = qo.stretch_to_area(prj, b.id, 400.0)
    assert nb.solid is not None and abs(nb.solid.footprint().area - 400.0) < 1e-6


def test_stretch_refuses_bad_areas_and_locked_buildings():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 10), 3.0, base_z=0.0)
    with pytest.raises(ValueError):
        qo.stretch_to_area(prj, b.id, 0.0)
    prj.add_layer("Locked")
    prj.move_to_layer([b.id], [], "Locked")
    prj.set_layer_locked("Locked", True)
    with pytest.raises(ValueError):
        qo.stretch_to_area(prj, b.id, 200.0)
