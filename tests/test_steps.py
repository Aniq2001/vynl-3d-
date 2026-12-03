"""Which of the four steps are done, and the one-line summary on the Buildings step."""
import numpy as np
import pytest
from shapely.geometry import box

from vynl3d.demo_data import write_demo_files
from vynl3d.loaders import load_file
from vynl3d.project import Project
from vynl3d.steps import STEPS, buildings_summary, done_steps


def img(w=8, h=8):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = 255
    return a


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return write_demo_files(tmp_path_factory.mktemp("demo"))


def opened(path):
    prj = Project()
    prj.set_data(load_file(path), path)
    return prj


def test_the_four_steps():
    assert STEPS == ("Open file", "Buildings", "Stickers", "Export")


def test_fresh_project_has_nothing_done():
    assert done_steps(Project()) == set()


def test_empty_scene_ticks_open_file():
    prj = Project()
    prj.new_scene()
    assert done_steps(prj) == {0}


def test_blocks_tick_buildings():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8)
    assert done_steps(prj) == {0, 1}


def test_a_sticker_ticks_stickers():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8)
    prj.add_sticker(img(40, 20), center=(5, 0, 4), normal=(0, -1, 0), width=2.0)
    assert done_steps(prj) == {0, 1, 2}


def test_a_material_alone_ticks_stickers():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8)
    prj.set_surface_texture("walls", img(), 2.0)
    assert 2 in done_steps(prj)


def test_summary_for_an_outline_file(demo):
    prj = opened(demo["outlines"])
    assert prj.data.layout == "Cloud Mapper"
    assert done_steps(prj) == {0, 1}
    assert buildings_summary(prj) == ("4 buildings read from the file · Cloud Mapper outlines", "ok")


def test_summary_for_one_drawn_building():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8)
    assert buildings_summary(prj) == ("1 building", "ok")


def test_summary_without_data():
    assert buildings_summary(Project()) == ("Open a file or start an empty scene first.", "todo")


def test_summary_for_a_mesh_without_buildings(demo):
    prj = opened(demo["obj"])
    assert done_steps(prj) == {0, 1}  # stickers can go straight on the mesh
    assert buildings_summary(prj) == (
        "No buildings yet: Find outlines, or put stickers straight on the mesh.", "todo")


def test_summary_for_a_point_cloud_without_buildings(demo):
    prj = opened(demo["las"])
    assert done_steps(prj) == {0}
    assert buildings_summary(prj) == ("No buildings yet: Find outlines.", "todo")


def test_summary_for_an_empty_scene():
    prj = Project()
    prj.new_scene()
    assert buildings_summary(prj) == ("No buildings yet: draw one with Rectangle or Polygon.", "todo")


def test_summary_for_outlines_not_built_yet(demo):
    prj = opened(demo["las"])
    prj.add_building(box(0, 0, 10, 6), height=8)
    prj.clear_3d()
    assert 1 not in done_steps(prj)
    assert buildings_summary(prj) == ("1 outline found: Build 3D to make the blocks.", "todo")
