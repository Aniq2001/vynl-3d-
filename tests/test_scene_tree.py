"""What the scene tree shows and edits: buildings, their materials and stickers, names, hiding."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project


def img(w=8, h=8):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = 255
    return a


@pytest.fixture
def scene():
    prj = Project()
    prj.new_scene()
    a = prj.add_building(box(0, 0, 10, 6), height=8)
    b = prj.add_building(box(20, 0, 30, 6), height=5)
    prj.add_sticker(img(40, 20), center=(5, 0, 4), normal=(0, -1, 0), width=2.0, name="logo")
    return prj, a, b


def test_outline_lists_buildings_with_their_materials_and_stickers(scene):
    prj, a, b = scene
    prj.set_surface_texture("roof", img(), 2.0, name="Roof tiles", building_ids=[a.id])

    out = prj.scene_outline()

    rows = out["buildings"]
    assert [r["id"] for r in rows] == [a.id, b.id]
    assert rows[0]["label"].startswith(f"#{a.id}")
    assert (rows[0]["roof"], rows[0]["walls"]) == ("Roof tiles", "colour")
    assert [s["name"] for s in rows[0]["stickers"]] == ["logo"]
    assert rows[1]["stickers"] == [] and out["other_stickers"] == []


def test_a_material_for_all_buildings_is_marked_as_such(scene):
    prj, _a, _b = scene
    prj.set_surface_texture("walls", img(), 2.0, name="Brick")

    rows = prj.scene_outline()["buildings"]

    assert all(r["walls"] == "Brick (all buildings)" for r in rows)


def test_renaming_a_building_shows_in_the_tree_and_can_be_undone(scene):
    prj, a, _b = scene

    prj.rename_building(a.id, "  Corner shop ")

    assert prj.building(a.id).name == "Corner shop"
    assert prj.scene_outline()["buildings"][0]["label"].startswith("Corner shop")
    prj.undo()
    assert prj.building(a.id).name == ""


def test_hidden_buildings_leave_the_view_but_not_the_export(scene):
    prj, a, b = scene

    shown = prj.model_objects(hidden={a.id})
    ids = set(np.concatenate([o.building_ids for o in shown]).tolist())

    assert a.id not in ids and b.id in ids
    assert prj.sticker_objects(hidden={a.id}) == []
    exported = set(np.concatenate([o.building_ids for o in prj.scene_objects() if o.building_ids is not None]).tolist())
    assert exported == {a.id, b.id}
