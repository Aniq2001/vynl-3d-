"""Groups and components (groups.py, wired into project.py): making, selecting, moving, copying, editing one copy
of a component and seeing the others follow, exploding, Make Unique, undo, save and open."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.loaders import MeshPart


def scene():
    prj = Project()
    prj.new_scene()
    a = prj.add_building(box(0, 0, 4, 3), 3.0)
    b = prj.add_building(box(6, 0, 9, 3), 5.0)
    c = prj.add_building(box(20, 0, 24, 4), 6.0)
    return prj, a.id, b.id, c.id


def add_model(prj, x=0.0, y=-5.0):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    from postterra_sketchmapper.project import ModelObject, _translation
    m = ModelObject(id=prj._next_model_id(), name="Tree", parts=[MeshPart(vertices=v, faces=f, name="p")],
                    matrix=_translation(x, y, 0))
    prj.models.append(m)
    return m.id


def test_make_group_names_it_and_selects_as_one():
    prj, a, b, c = scene()
    g = prj.make_group([a, b], [], "Houses")
    assert g.name == "Houses" and g.buildings == [a, b] and not g.is_component
    assert prj.pick_target("building", a) == g.id
    assert prj.pick_target("building", c) is None
    assert prj.selected_groups([a, b], []) == [g.id]
    assert np.allclose(g.matrix[:3, 3], [0, 0, 0])  # lowest corner of the box
    assert prj.next_group_name() == "Group#1"
    prj.undo()
    assert prj.groups == []


def test_nested_groups_pick_the_level_below_the_open_one():
    prj, a, b, c = scene()
    inner = prj.make_group([a], [], "Inner")
    outer = prj.make_group([a, b], [], "Outer")
    assert inner.parent == outer.id and outer.buildings == [b]
    assert prj.pick_target("building", a) == outer.id
    assert prj.pick_target("building", a, context=outer.id) == inner.id
    assert prj.pick_target("building", b, context=outer.id) is None
    assert prj.pick_target("building", a, context=inner.id) is None
    assert not prj.is_inside("building", c, outer.id)
    assert prj.group_items(outer.id) == ({a, b}, set())


def test_move_and_copy_carry_the_group_axes():
    prj, a, b, c = scene()
    g = prj.make_group([a, b], [], "Pair")
    prj.move_items([a, b], [], 10, 0)
    assert np.allclose(g.matrix[:3, 3], [10, 0, 0])
    new_b, _ = prj.copy_items([a, b], [], 0, 20)
    copy = [x for x in prj.groups if x.id != g.id]
    assert len(copy) == 1 and sorted(copy[0].buildings) == sorted(new_b) and copy[0].name == "Pair"
    assert np.allclose(copy[0].matrix[:3, 3], [10, 20, 0])


def test_delete_drops_the_empty_group():
    prj, a, b, c = scene()
    prj.make_group([a, b], [], "Pair")
    prj.remove_items([a, b], [])
    assert prj.groups == []


def test_component_copies_follow_an_edit():
    prj, a, b, c = scene()
    d, g = prj.make_component([a], [], "Hut", description="Small hut", glue="horizontal")
    assert d.name == "Hut" and g.definition == "Hut" and prj.definition("Hut").description == "Small hut"
    new_b, _ = prj.copy_items([a], [], 0, 10)
    second = [x for x in prj.groups if x.id != g.id][0]
    assert second.definition == "Hut" and len(prj.instances("Hut")) == 2
    # edit inside the first copy: make its building taller, then the copy follows
    prj.set_building_height(a, 9.0)
    assert prj.sync_definition(g.id)
    other = prj.building(second.buildings[0])
    assert other.height == pytest.approx(9.0)
    assert other.polygon.bounds == pytest.approx((0, 10, 4, 13))
    assert not prj.sync_definition(g.id)  # nothing changed since


def test_component_edit_reaches_a_turned_copy():
    prj, a, b, c = scene()
    d, g = prj.make_component([a], [], "Hut")
    prj.copy_items([a], [], 30, 0)
    second = [x for x in prj.groups if x.id != g.id][0]
    prj.rotate_items(second.buildings, [], 90, origin=(30, 0))
    prj.add_building(box(1, 1, 2, 2), 1.0)  # a chimney drawn while the first copy is open
    prj.adopt_items(g.id, {a, b, c}, set())
    assert len(g.buildings) == 2
    prj.sync_definition(g.id)
    assert len(second.buildings) == 2
    chimney = min((prj.building(i) for i in second.buildings), key=lambda x: x.polygon.area)
    x0, y0, x1, y1 = chimney.polygon.bounds  # (1..2, 1..2) turned 90 degrees about (30, 0)
    assert (x0, y0, x1, y1) == pytest.approx((28, 1, 29, 2))


def test_explode_and_make_unique_and_rename():
    prj, a, b, c = scene()
    d, g = prj.make_component([a, b], [], "Pair")
    prj.copy_items([a, b], [], 0, 10)
    second = [x for x in prj.groups if x.id != g.id][0]
    nd = prj.make_unique(second.id)
    assert nd.name == "Pair#1" and second.definition == "Pair#1"
    prj.update_definition("Pair", new_name="Twins", description="two")
    assert g.definition == "Twins" and prj.definition("Twins").description == "two"
    bids, mids, kids = prj.explode(g.id)
    assert sorted(bids) == sorted([a, b]) and prj.group(g.id) is None
    assert prj.definition("Twins") is not None  # still in the model's component list
    assert prj.purge_definitions() == ["Twins"]


def test_place_a_copy_from_the_definition_even_with_no_copy_left():
    prj, a, b, c = scene()
    d, g = prj.make_component([a], [], "Hut", replace_selection=False)
    assert g is None and prj.groups == [] and prj.definition("Hut") is not None
    m, axis = prj.glue_matrix("Hut", (50, 50, 0), (0, 0, 1))
    placed = prj.place_component("Hut", m)
    nb = prj.building(placed.buildings[0])
    assert nb.polygon.bounds == pytest.approx((50, 50, 54, 53))
    prj.update_definition("Hut", glue="vertical")
    with pytest.raises(ValueError, match="vertical"):
        prj.glue_matrix("Hut", (0, 0, 0), (0, 0, 1))


def test_wall_glue_finds_the_wall_and_turns_copies_onto_other_walls():
    prj, a, b, c = scene()
    win = prj.add_building(box(1, -0.2, 2, 0.0), 1.0, base_z=1.0)  # a thin box on the south wall of a
    d, g = prj.make_component([win.id], [], "Window", glue="vertical", cut_opening=True)
    assert np.allclose(g.matrix[:3, 1], [0, 1, 0])  # green into the wall
    assert g.glue_axis == (0.0, -1.0, 0.0)
    m, axis = prj.glue_matrix("Window", (24, 2, 1), (1, 0, 0))  # the east wall of c
    assert np.allclose(m[:3, 1], [-1, 0, 0]) and axis == (0.0, -1.0, 0.0)


def test_models_and_locked_groups():
    prj, a, b, c = scene()
    mid = add_model(prj)
    g = prj.make_group([a], [mid], "Mixed")
    assert prj.pick_target("model", mid) == g.id
    prj.set_group_locked(g.id, True)
    assert prj.locked_items() == ({a}, {mid})
    prj.move_items([a], [mid], 5, 0)
    assert prj.building(a).polygon.bounds[0] == pytest.approx(0)
    with pytest.raises(ValueError, match="locked"):
        prj.explode(g.id)


def test_save_and_open_keep_groups_and_components(tmp_path):
    prj, a, b, c = scene()
    mid = add_model(prj)
    d, g = prj.make_component([a], [mid], "Hut", description="d", face_camera=True)
    prj.copy_items([a], [mid], 0, 10)
    outer = prj.make_group([c], [], "Lone")
    prj.make_component([b], [], "Spare", replace_selection=False)
    path = tmp_path / "x.ptsm"
    prj.save(path)
    back = Project.open(path)
    assert [x.definition for x in back.groups if x.definition] == ["Hut", "Hut"]
    assert back.group(outer.id).name == "Lone"
    hut = back.definition("Hut")
    assert hut.face_camera and hut.description == "d" and len(hut.content["models"]) == 1
    spare = back.definition("Spare")
    assert len(spare.content["buildings"]) == 1
    placed = back.place_component("Spare", np.eye(4))
    assert len(placed.buildings) == 1
