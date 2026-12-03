"""Project methods behind the OFFSET and ERASE commands."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.demo_data import write_demo_obj
from postterra_sketchmapper.project import Project


def img():
    a = np.zeros((10, 20, 4), np.uint8)
    a[..., 3] = 255
    return a


@pytest.fixture
def scene(tmp_path):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 10), height=6)
    m = prj.import_model(write_demo_obj(tmp_path / "s.obj"))
    return prj, b.id, m.id


def test_offset_grows_the_walls_and_moves_wall_stickers_out(scene):
    prj, bid, _ = scene
    st = prj.add_sticker(img(), center=(5, 0, 3), normal=(0, -1, 0), width=2)

    prj.offset_buildings([bid], 1.0)

    assert prj.building(bid).area == pytest.approx(144.0)
    assert np.allclose(st.center, (5, -1, 3)) and len(st.decal.faces)
    prj.undo()
    assert prj.building(bid).area == pytest.approx(100.0)


def test_offset_that_leaves_nothing_changes_nothing(scene):
    prj, bid, _ = scene
    undo_steps = len(prj._undo)
    with pytest.raises(ValueError):
        prj.offset_buildings([bid], -6.0)
    assert prj.building(bid).area == pytest.approx(100.0) and len(prj._undo) == undo_steps


def test_erase_buildings_and_models_is_one_undo(scene):
    prj, bid, mid = scene
    prj.remove_items([bid], [mid])
    assert not prj.buildings and not prj.models

    prj.undo()

    assert prj.building(bid) is not None and prj.model(mid) is not None


def test_erase_leaves_locked_layers_alone(scene):
    prj, bid, mid = scene
    prj.add_layer("Fixed")
    prj.move_to_layer([], [mid], "Fixed")
    prj.set_layer_locked("Fixed", True)

    prj.remove_items([bid], [mid])

    assert prj.building(bid) is None and prj.model(mid) is not None
