"""Project.cut_shape: a Cut in one Undo step, saved with the building, keeping the building's own textures."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.project import Project

SOUTH = (0.0, -1.0, 0.0)


def ring(centre, r):
    c = wc.circle_outline(centre, r)
    return np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    return p


def brick():
    img = np.zeros((8, 8, 3), np.uint8)
    img[::2] = (180, 60, 40)
    return img


def test_project_cut_is_one_undo_step_keeps_textures_and_saves(prj, tmp_path):
    prj.set_surface_texture("walls", brick(), 2.0, 2.0, "Brick", building_ids=[1])
    n = len(prj._undo)
    b = prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    assert b.id == 1 and len(prj._undo) == n + 1 and b.roof_z == pytest.approx(6.0)
    bricks = [o for o in prj.model_objects() if "Brick" in o.name]
    assert bricks
    def low_sides(o):  # triangles from the front (y 0) to the bottom (y 0.3) in the lower half of the hole
        T = o.vertices[o.faces]
        return np.any((T[..., 1].min(1) < 0.01) & (T[..., 1].max(1) > 0.29) & (T[..., 2].max(1) < 2.5))

    assert any(low_sides(o) for o in bricks)  # the hole's sides that face up are brick, not roof
    prj.save(tmp_path / "c.ptsm")
    assert len(Project.open(tmp_path / "c.ptsm").building(1).solid.zones) == 1
    prj.undo()
    assert prj.building(1).solid is None
    prj.redo()
    assert len(prj.building(1).solid.zones) == 1


def test_depth_zero_keeps_the_shape_as_its_own_face(prj):
    b = prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), 0.0)
    assert len(b.solid.faces) == 7 and not b.solid.zones
    assert Polygon(b.polygon).area == pytest.approx(80.0)


def test_a_through_cut_from_the_project(prj):
    b = prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), 0.0, through=True)
    assert b.solid.is_closed() and b.solid.zones[0].through and b.roof_z == pytest.approx(6.0)
