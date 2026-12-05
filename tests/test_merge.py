"""Merge (Ctrl+J, Edit > Merge into one, Scene list right-click): the selected models, groups and component copies
become one model, with a part for each look; buildings among them go into one group with it; one undo step."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, Sticker, _translation
from postterra_sketchmapper.ui.cadtools import CadTools
from postterra_sketchmapper.ui.components import ComponentTools

V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def scene():
    prj = Project()
    prj.new_scene()
    return prj


def add_model(prj, x=0.0, y=0.0, name="Arch", parts=None, layer="0"):
    m = ModelObject(id=prj._next_model_id(), name=name, parts=parts or [MeshPart(vertices=V, faces=F, name="p")],
                    matrix=_translation(x, y, 0), layer=layer)
    prj.models.append(m)
    return m.id


def world_points(prj, mids):
    pts = [v for m in prj.models if m.id in mids for _n, v, *_ in m.world_parts()]
    return np.vstack(pts)[np.lexsort(np.vstack(pts).T[::-1])]


def components_like_the_scene_list(prj, n=5):
    """n copies of one component, each holding one model: the '<Arch> Component - 1 item' rows."""
    first = add_model(prj, 0.0, 0.0)
    d, g = prj.make_component([], [first], "Arch")
    for k in range(1, n):
        prj.copy_items([], [first], 10.0 * k, 0.0)
    return d, [m.id for m in prj.models]


def test_component_copies_become_one_model_in_one_undo_step():
    prj = scene()
    d, mids = components_like_the_scene_list(prj, 5)
    assert len(prj.groups) == 5 and all(g.definition == d.name for g in prj.groups)
    before = world_points(prj, set(mids))
    model, group = prj.merge_items([], mids)
    assert group is None and prj.groups == []  # the copies were taken apart
    assert [m.id for m in prj.models] == [model.id] and model.name == "Arch"
    assert len(model.parts) == 1 and len(model.parts[0].vertices) == 5 * len(V)  # one look: one part
    assert np.allclose(world_points(prj, {model.id}), before)  # nothing moved
    assert np.allclose(model.matrix[:3, 3], [20.5, 0.5, 0.0])  # axes at the middle of the base
    prj.undo()
    assert sorted(m.id for m in prj.models) == sorted(mids) and len(prj.groups) == 5


def test_parts_are_joined_by_look_and_paint_stays_the_colour():
    prj = scene()
    pic = np.zeros((4, 4, 4), np.uint8)
    uv = np.zeros((len(V), 2))
    a = add_model(prj, 0, 0, parts=[MeshPart(vertices=V, faces=F, uv=uv, image=pic, name="glass"),
                                    MeshPart(vertices=V, faces=F, color=(200, 0, 0), name="frame")])
    b = add_model(prj, 5, 0, parts=[MeshPart(vertices=V, faces=F, uv=uv, image=pic, name="glass"),
                                    MeshPart(vertices=V, faces=F, color=(200, 0, 0), name="frame")])
    c = add_model(prj, 9, 0)
    prj.model(c).color = (0, 0, 255)  # painted blue
    model, _ = prj.merge_items([], [a, b, c])
    looks = sorted((p.image is not None, p.color, len(p.vertices)) for p in model.parts)
    assert looks == [(False, (0, 0, 255), 4), (False, (200, 0, 0), 8), (True, None, 8)]
    pictured = next(p for p in model.parts if p.image is not None)
    assert pictured.image is pic and len(pictured.uv) == 8


def test_buildings_and_models_go_into_one_group():
    prj = scene()
    a = prj.add_building(box(0, 0, 4, 3), 3.0)
    b = prj.add_building(box(6, 0, 9, 3), 5.0)
    m1, m2 = add_model(prj, 0, -5, "Tree"), add_model(prj, 3, -5, "Tree")
    model, group = prj.merge_items([a.id, b.id], [m1, m2])
    assert model is not None and group is not None and group.name == "Tree"
    assert prj.group_items(group.id) == ({a.id, b.id}, {model.id})
    assert [g.id for g in prj.groups] == [group.id]  # one row in the Scene list


def test_a_name_is_given_and_kept_unique():
    prj = scene()
    a, b = add_model(prj, 0, 0, "Kiosk"), add_model(prj, 4, 0, "Kiosk")
    add_model(prj, 50, 0, "Stall")
    model, _ = prj.merge_items([], [a, b], name="Stall")
    assert model.name == "Stall 2"


def test_stickers_on_merged_models_stay_on_the_new_one():
    prj = scene()
    a, b = add_model(prj, 0, 0), add_model(prj, 4, 0)
    st = Sticker(name="sign", image=np.zeros((2, 2, 4), np.uint8), center=np.array([4.5, 0.0, 0.5]),
                 normal=np.array([0.0, -1.0, 0.0]), width=0.5, height=0.3, model_id=b)
    prj.stickers.append(st)
    model, _ = prj.merge_items([], [a, b])
    assert [s.model_id for s in prj.stickers] == [model.id]


def test_merging_inside_an_open_group_keeps_the_model_in_it():
    prj = scene()
    a, b, c = add_model(prj, 0, 0), add_model(prj, 4, 0), add_model(prj, 8, 0)
    g = prj.make_group([], [a, b, c], "Row")
    model, group = prj.merge_items([], [a, b], context=g.id)
    assert group is None and sorted(prj.group(g.id).models) == sorted([c, model.id])


def test_merge_refuses_too_little_and_locked_things():
    prj = scene()
    a = add_model(prj, 0, 0)
    with pytest.raises(ValueError, match="two or more"):
        prj.merge_items([], [a])
    b = add_model(prj, 4, 0)
    g = prj.make_group([], [a, b], "Pair")
    prj.set_group_locked(g.id, True)
    with pytest.raises(ValueError, match="locked"):
        prj.merge_items([], [a, b])
    prj.set_group_locked(g.id, False)
    prj.add_layer("Fixed")
    c, d = add_model(prj, 20, 0, layer="Fixed"), add_model(prj, 24, 0, layer="Fixed")
    prj.set_layer_locked("Fixed", True)
    with pytest.raises(ValueError, match="locked layer"):
        prj.merge_items([], [c, d])
    assert len(prj.models) == 4  # nothing changed


# ---------------------------------------------------------------------------------------------- the window part
class _Status:
    def __init__(self):
        self.text = ""

    def showMessage(self, text, *_):
        self.text = text


class Host(ComponentTools, CadTools, QtWidgets.QWidget):
    def __init__(self):
        QtWidgets.QWidget.__init__(self)
        self.project = Project()
        self.project.new_scene()
        self.edit_path = []
        self.selected_models, self.hidden_models = set(), set()
        self.picked_b = set()
        self.status = _Status()
        self.hints = []
        self.changed = 0

    def _selected_building_ids(self):
        return set(self.picked_b)

    def _set_selection(self, bids, mids):
        self.picked_b, self.selected_models = set(bids), set(mids)

    def _after_model_change(self, select=None):
        self.changed += 1

    def _hint(self, text):
        self.hints.append(text)

    def statusBar(self):
        return self.status


@pytest.fixture
def host(qapp):
    h = Host()
    yield h
    h.deleteLater()


def test_merge_selected_merges_and_selects_the_result(host):
    prj = host.project
    _d, mids = components_like_the_scene_list(prj, 4)
    assert not host._can_merge()
    host._set_selection(set(), set(mids))
    assert host._can_merge()
    assert host.merge_selected()
    (model,) = prj.models
    assert host.selected_models == {model.id} and host.changed == 1
    assert host.status.text == "Merged 4 models into one model 'Arch' (Ctrl+Z to undo)"


def test_merge_selected_says_why_it_cannot(host):
    prj = host.project
    a = add_model(prj, 0, 0)
    b = add_model(prj, 4, 0)
    prj.add_layer("Fixed")
    prj.model(b).layer = "Fixed"
    prj.set_layer_locked("Fixed", True)
    host._set_selection(set(), {a, b})
    assert not host.merge_selected()
    assert "locked layer" in host.status.text and host.hints and host.changed == 0


def test_a_group_row_with_several_models_offers_merge(host):
    prj = host.project
    a, b = add_model(prj, 0, 0), add_model(prj, 4, 0)
    g = prj.make_group([], [a, b], "Pair")
    one = prj.make_group([], [add_model(prj, 30, 0)], "Single")
    menu = QtWidgets.QMenu(host)
    host._group_tree_menu(menu, g.id)
    merge = next(x for x in menu.actions() if x.text() == "Merge into one model")
    explode = [x.text() for x in menu.actions()].index("Explode")
    assert [x.text() for x in menu.actions()].index("Merge into one model") == explode - 1
    merge.trigger()
    assert prj.group(g.id) is None and len(prj.models) == 2  # the merged pair and the single one
    single = QtWidgets.QMenu(host)
    host._group_tree_menu(single, one.id)
    assert "Merge into one model" not in [x.text() for x in single.actions()]
