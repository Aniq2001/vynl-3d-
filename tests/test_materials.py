"""Materials of the design (materials.py), RAL colours, and their window (ui/material_tools.py)."""
import json
import zipfile

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import materials as mats
from postterra_sketchmapper import ral_colours as ral
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.texturing import preset_texture


def cube(size=1.0):
    V = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float) * size
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2],
                  [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return V, F


BRICK, BW, BH = preset_texture("Brick")


def photo(seed=1):
    return np.random.default_rng(seed).integers(0, 255, (16, 24, 3), np.uint8)


@pytest.fixture
def prj():
    p = Project()
    p.add_building(Polygon(box(0, 0, 10, 8).exterior, [box(3, 3, 6, 5).exterior]), 4.0)
    p.add_building(box(20, 0, 26, 6), 3.0)
    p.set_roof(2, RoofSpec(kind="gable"))
    p.build_3d()
    p.set_face_texture(1, "wall:0:0", BRICK, BW, BH, "Brick")
    p.set_face_texture(1, "wall:0:1", BRICK.copy(), BW, BH, "Brick")  # painted again: the same material
    p.set_surface_texture("roof", mats.colour_picture((10, 20, 200)), 1, 1, "Colour #0a14c8", building_ids=[2])
    V, F = cube(2.0)
    m = np.eye(4)
    m[:3, 3] = (40, 0, 0)
    p.models.append(ModelObject(1, "Crate", [
        MeshPart(V, F, color=(10, 20, 200), name="side"),
        MeshPart(V + 5, F, uv=V[:, :2], image=BRICK, name="part1"),
        MeshPart(V + 9, F, uv=V[:, :2], image=photo(), name="Poster")], m))
    return p


def by_name(p):
    return {m.name: m for m in mats.materials_in(p, areas=True)}


def test_the_same_look_is_one_material_with_its_faces_and_area(prj):
    got = by_name(prj)
    assert set(got) == {"Brick", "Colour #0a14c8", "Poster"}
    brick = got["Brick"]
    assert sorted(brick.buildings[1]) == ["wall:0:0", "wall:0:1"] and brick.models == {1: [1]}
    assert brick.area == pytest.approx(10 * 4 + 8 * 4 + 24.0)  # two walls and the crate part (2 m cube: 24 m²)
    blue = got["Colour #0a14c8"]
    assert blue.rgb == (10, 20, 200) and blue.models == {1: [0]} and blue.area > 24 + 36
    assert got["Poster"].tile is None and got["Poster"].area == pytest.approx(24.0)
    assert all(m.used and not m.kept for m in got.values())


def test_editing_once_changes_every_face_and_undo_brings_it_back(prj):
    steps = len(prj._undo)
    new, n = mats.edit(prj, by_name(prj)["Brick"].key, name="Yellow wall", colour=(250, 220, 10))
    assert n == 3 and len(prj._undo) == steps + 1
    got = by_name(prj)
    assert set(got) == {"Yellow wall", "Colour #0a14c8", "Poster"} and got["Yellow wall"].key == new
    assert {id(t) for t in prj.building_face_textures[1].values()} == {id(prj.building_face_textures[1]["wall:0:0"])}
    part = prj.models[0].parts[1]
    assert part.image is None and part.color == (250, 220, 10)
    prj.undo()
    assert set(by_name(prj)) == {"Brick", "Colour #0a14c8", "Poster"}
    assert prj.models[0].parts[1].image is BRICK and prj.materials == []
    prj.redo()
    assert "Yellow wall" in by_name(prj)


def test_a_new_size_scales_the_picture_on_walls_and_models(prj):
    uv = prj.models[0].parts[1].uv.copy()
    mats.edit(prj, by_name(prj)["Brick"].key, tile=(BW * 2, BH * 4))
    assert prj.building_face_textures[1]["wall:0:0"].tile_w == pytest.approx(BW * 2)
    assert np.allclose(prj.models[0].parts[1].uv, uv / [2, 4])
    assert by_name(prj)["Brick"].faces == 3


def test_renaming_a_models_picture_names_it_and_is_saved(prj, tmp_path):
    mats.edit(prj, by_name(prj)["Poster"].key, name="Shop sign")
    assert "Shop sign" in by_name(prj) and "Poster" not in by_name(prj)
    prj.save(tmp_path / "a.ptsm")
    back = Project.open(tmp_path / "a.ptsm")
    assert set(by_name(back)) == set(by_name(prj)) and not back.has_unsaved_changes
    assert by_name(back)["Shop sign"].models == {1: [2]}
    for wrong, why in (("", "name"), ("brick", "already"), ("Satellite photo", "map")):
        with pytest.raises(ValueError, match=why):
            mats.edit(prj, by_name(prj)["Shop sign"].key, name=wrong)


def test_replace_keeps_the_old_one_until_unused_are_deleted(prj):
    got = by_name(prj)
    assert mats.put_in_place(prj, got["Brick"].key, got["Poster"].key) == 3
    got = by_name(prj)
    assert got["Poster"].faces == 4 and not got["Brick"].used and len(got) == 3
    assert prj.building_face_textures[1]["wall:0:0"].tile_w > 0  # (the poster had no size of its own)
    assert mats.delete_unused(prj) == ["Brick"] and set(by_name(prj)) == {"Poster", "Colour #0a14c8"}
    assert mats.delete_unused(prj) == []
    prj.undo()
    assert "Brick" in by_name(prj)
    prj.undo()
    assert by_name(prj)["Brick"].faces == 3


def test_a_model_painted_one_colour_takes_a_picture(prj):
    prj.set_model_color(1, (1, 2, 3))
    m = by_name(prj)["Colour #010203"]
    assert m.models == {1: [0, 1, 2]}
    mats.edit(prj, m.key, image=BRICK, tile=(1.0, 1.0), name="All brick")
    assert prj.models[0].color is None and all(p.image is BRICK for p in prj.models[0].parts)


def test_component_copies_and_the_component_itself_follow(prj, tmp_path):
    _d, g = prj.make_component([1], [1], "Shop")
    prj.copy_items([1], [1], 0, 30)
    prj.place_component("Shop")
    key = by_name(prj)["Brick"].key
    n0 = by_name(prj)["Brick"].faces
    assert n0 == 9
    mats.edit(prj, key, colour=(9, 9, 9), name="Dark")
    assert by_name(prj)["Dark"].faces == 9 and "Brick" not in by_name(prj)
    d = prj.definition("Shop")
    assert all(t.name == "Dark" for t in d.content["face_textures"][1].values())
    assert not prj.sync_definition(g.id)  # the copies already match it
    prj.place_component("Shop")
    assert by_name(prj)["Dark"].faces == 12
    prj.undo(), prj.undo()
    assert by_name(prj)["Brick"].faces == 9 and prj.definition("Shop").content["face_textures"][1]["wall:0:0"].name == "Brick"


def test_old_projects_open_the_same_and_an_empty_one_has_nothing(prj, tmp_path):
    assert mats.materials_in(Project(), areas=True) == [] and mats.delete_unused(Project()) == []
    prj.save(tmp_path / "old.ptsm")
    with zipfile.ZipFile(tmp_path / "old.ptsm") as z:
        assert "materials" not in json.loads(z.read("project.json"))  # nothing new in the file until it is used
    back = Project.open(tmp_path / "old.ptsm")
    assert back.materials == [] and set(by_name(back)) == set(by_name(prj))


def test_collections_go_out_and_in(prj, tmp_path):
    f = tmp_path / "c.ptmaterials"
    assert mats.save_collection(mats.materials_in(prj), f) == 3
    new = Project()
    assert mats.load_collection(new, f) == (3, 0) and mats.load_collection(new, f) == (0, 3)
    got = by_name(new)
    assert set(got) == {"Brick", "Colour #0a14c8", "Poster"} and not any(m.used for m in got.values())
    assert np.array_equal(got["Brick"].image, BRICK) and got["Brick"].tile == pytest.approx((BW, BH))
    assert mats.load_collection(prj, f) == (0, 3)
    new.save(tmp_path / "n.ptsm")
    assert set(by_name(Project.open(tmp_path / "n.ptsm"))) == set(got)


@pytest.mark.parametrize("make", [
    lambda f: f.write_bytes(b"hello"), lambda f: f.write_bytes(b""),
    lambda f: _zip(f, {"a.txt": "x"}), lambda f: _zip(f, {"materials.json": "[1"}),
    lambda f: _zip(f, {"materials.json": json.dumps({"postterra_materials": 1, "materials": [3, {"name": "x"}]})}),
    lambda f: _zip(f, {"materials.json": json.dumps({"postterra_materials": 1, "materials": [
        {"name": "x", "file": "../../etc"}]})}),
    lambda f: _zip(f, {"materials.json": json.dumps({"postterra_materials": 1, "materials": [
        {"name": "x", "tile": ["a", 1], "colour": "#fff"}]})})])
def test_a_bad_collection_is_refused_in_plain_words(make, tmp_path):
    f = tmp_path / "bad.ptmaterials"
    make(f)
    with pytest.raises(ValueError):
        mats.load_collection(Project(), f)


def _zip(f, files):
    with zipfile.ZipFile(f, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)


def test_typed_colours_and_ral():
    assert mats.rgb_of("#A1B2C3") == mats.rgb_of("161, 178, 195") == mats.rgb_of("rgb(161 178 195)") == (161, 178, 195)
    assert mats.rgb_of("#abc") == (170, 187, 204) and mats.rgb_of("300,1,1") is None and mats.rgb_of("red") is None
    assert 210 <= len(ral.COLOURS) <= 220 and ral.colour("RAL 7016")[0] == 7016 and ral.colour("traffic red")[0] == 3020
    assert ral.search("light gray") == [7035, 9022] and ral.search("zzz") == [] and len(ral.search("")) == len(ral.COLOURS)
    assert "approximate" in ral.NOTE


# ------------------------------------------------------------------------------------------------ the window
@pytest.fixture
def win(qapp, prj):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.project = prj
    w._after_model_change()
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_the_window_lists_changes_selects_and_follows(win, tmp_path, monkeypatch):
    from PySide6 import QtCore

    assert win.run_command("materials")
    box_ = win._mt_window
    assert box_.tree.topLevelItemCount() == 3
    brick = by_name(win.project)["Brick"]
    box_.refresh([brick.key])
    win.mt_select()
    assert set(win._selected_building_ids()) == {1} and win.selected_models == {1}
    assert win.plotter.actors["mt_faces"].GetMapper().GetInput().GetNumberOfCells() == 4 + 12
    win.mt_edit(name="Wall paint", colour=(200, 0, 0))
    assert "mt_faces" not in win.plotter.actors
    texts = {box_.tree.topLevelItem(i).text(0) for i in range(3)}
    assert "Wall paint" in texts and "Brick" not in texts
    win.undo()
    win._mt_follow()
    assert "Brick" in {box_.tree.topLevelItem(i).text(0) for i in range(3)}
    win.mt_paint_with(brick.key)
    assert win.click_mode == "paint" and win._current_material()[0] == "Brick" and win.t_w.value() == pytest.approx(BW, abs=.01)
    win.mt_replace(brick.key, by_name(win.project)["Colour #0a14c8"].key)
    assert box_.buttons["unused"].isEnabled()
    win.run_command("purgematerials")
    assert "Brick" not in by_name(win.project)
    win.run_command(f'materialsave "{tmp_path / "m"}"')
    assert (tmp_path / "m.ptmaterials").is_file()
    win.run_command(f'materialload "{tmp_path / "m.ptmaterials"}"')
    win.run_command("ral 7016")
    assert win._current_material()[0] == "RAL 7016 Anthracite grey"
    win.mt_new("Mine", mats.colour_picture((1, 1, 1)))
    assert by_name(win.project)["Mine"].kept
    with pytest.raises(RuntimeError, match="not a RAL"):
        win.run_command("ral ultra purple 12")
    box_.close()
    win._mt_follow()


def test_the_edit_and_colour_boxes_give_what_was_chosen(win, tmp_path):
    from PIL import Image

    from postterra_sketchmapper.ui.material_boxes import ColourBox, EditMaterialBox

    c = ColourBox(win)
    assert not c.ok.isEnabled()
    c.find.setText("jet bl")
    assert c.choice() == ("RAL 9005 Jet black", (10, 10, 10))
    c.find.setText("#102030")
    assert c.choice() == ("Colour #102030", (16, 32, 48)) and c.ok.isEnabled()
    c.find.setText("nothing like it")
    assert c.choice() is None and not c.ok.isEnabled()
    blue = by_name(win.project)["Colour #0a14c8"]
    e = EditMaterialBox(win, blue)
    assert not e.w.isEnabled()
    e.typed.setText("RAL 3020"), e._colour_typed("RAL 3020")
    assert e.values()["name"] == "RAL 3020 Traffic red"
    Image.fromarray(photo(5)).save(tmp_path / "stone.png")
    e.pick_picture(tmp_path / "stone.png")
    assert np.array_equal(e.values()["image"], photo(5))
    (tmp_path / "x.png").write_bytes(b"no")
    e.pick_picture(tmp_path / "x.png")
    assert "could not be read" in e.note.text()
    old = EditMaterialBox(win, by_name(win.project)["Brick"])
    assert "image" not in old.values() and old.values()["tile"] == pytest.approx((BW, BH))
