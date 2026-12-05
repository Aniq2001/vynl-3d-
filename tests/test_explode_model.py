"""Explode an imported model: each of its parts becomes a model of its own, in the same place, so the parts can be
moved, painted, hidden or grouped one by one."""
import numpy as np
import pytest

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, Sticker, _rotation_z, _translation

TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def _tet(x, y, z, name):
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], float) + [x, y, z]
    return MeshPart(vertices=v, faces=TET_F.copy(), color=(200, 10, 10), name=name)


def _house(prj, parts=None, matrix=None, layer=None):
    parts = parts if parts is not None else [_tet(-5, 0, 0, "walls"), _tet(3, 1, 0, "roof"), _tet(0, -4, 1, "")]
    m = ModelObject(id=prj._next_model_id(), name="House", parts=parts, source="house.obj",
                    matrix=_translation(100, 50, 2) @ _rotation_z(30.0, (0.0, 0.0)) if matrix is None else matrix)
    if layer is not None:
        m.layer = layer
    m.color = (1, 2, 3)
    prj.models.append(m)
    return m


def _world(m):
    return np.vstack([v for _n, v, *_rest in m.world_parts()])


def _scene():
    prj = Project()
    prj.new_scene()
    return prj


def test_each_part_becomes_a_model_in_the_same_place():
    prj = _scene()
    m = _house(prj)
    before = [np.asarray(v) for _n, v, *_r in m.world_parts()]
    new = prj.explode_model(m.id)
    assert prj.model(m.id) is None and len(new) == 3
    models = [prj.model(i) for i in new]
    assert [x.name for x in models] == ["House - walls", "House - roof", "House - part 3"]
    for x, v in zip(models, before):
        assert len(x.parts) == 1
        assert np.allclose(_world(x), v)  # not moved, not turned
        assert x.layer == m.layer and x.source == "house.obj" and x.color == (1, 2, 3)
        local = np.asarray(x.parts[0].vertices)
        lo, hi = local.min(axis=0), local.max(axis=0)
        assert np.allclose([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]], 0)  # base centre is its own origin
    assert prj.model(new[1]).parts[0].color == (200, 10, 10)


def test_explode_is_one_undo_step():
    prj = _scene()
    m = _house(prj)
    prj.explode_model(m.id)
    prj.undo()
    assert [x.name for x in prj.models] == ["House"] and len(prj.models[0].parts) == 3


def test_a_one_piece_model_cannot_be_exploded():
    prj = _scene()
    m = _house(prj, parts=[_tet(0, 0, 0, "all")])
    with pytest.raises(ValueError, match="one piece"):
        prj.explode_model(m.id)
    assert prj.model(m.id) is not None


def test_a_model_on_a_locked_layer_stays_whole():
    prj = _scene()
    prj.add_layer("Site")
    m = _house(prj, layer="Site")
    prj.set_layer_locked("Site", True)
    with pytest.raises(ValueError, match="locked"):
        prj.explode_model(m.id)
    assert prj.model(m.id) is not None


def test_the_parts_stay_in_the_group_the_model_was_in_and_can_be_grouped_again():
    prj = _scene()
    m = _house(prj)
    b = prj.add_building(__import__("shapely.geometry", fromlist=["box"]).box(0, 0, 4, 3), 3.0)
    g = prj.make_group([b.id], [m.id], "Site")
    new = prj.explode_model(m.id)
    assert sorted(g.models) == sorted(new) and g.buildings == [b.id]
    inner = prj.make_group([], new[:2], "Top", context=g.id)
    assert inner.parent == g.id and sorted(inner.models) == sorted(new[:2]) and g.models == [new[2]]


def test_stickers_go_to_the_part_they_sit_on():
    prj = _scene()
    m = _house(prj, matrix=np.eye(4))
    img = np.zeros((4, 4, 4), np.uint8)
    on_roof = Sticker(name="logo", image=img, center=np.array([3.5, 1.5, 0.5]), normal=np.array([0, 0, 1.0]),
                      width=1.0, height=1.0, model_id=m.id)
    prj.stickers.append(on_roof)
    new = prj.explode_model(m.id)
    assert on_roof.model_id == new[1]  # the roof tetrahedron spans x 3..5, y 1..3


def test_too_many_parts_are_refused_in_plain_words():
    prj = _scene()
    from postterra_sketchmapper.project import MAX_EXPLODE_PARTS
    m = _house(prj, parts=[_tet(i * 3, 0, 0, f"p{i}") for i in range(MAX_EXPLODE_PARTS + 1)])
    with pytest.raises(ValueError, match=f"{MAX_EXPLODE_PARTS + 1:,} parts"):
        prj.explode_model(m.id)
    assert prj.model(m.id) is not None
