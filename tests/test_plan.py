"""What the Plan (top) view draws: footprints, sticker marks on the walls, wall lengths, the scale bar."""
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.outlines import Building
from postterra_sketchmapper.plan import length_label, main_color, plan_geometry, scale_bar_length
from postterra_sketchmapper.walls import building_walls


def red(w=20, h=10):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0], img[..., 3] = 255, 255
    return img


def sticker(center, normal, width=2.0, height=1.0, building_id=1, image=None):
    return SimpleNamespace(center=np.asarray(center, float), normal=np.asarray(normal, float), width=width,
                           height=height, image=red() if image is None else image, building_id=building_id)


@pytest.fixture
def scene():
    a = Building(polygon=box(0, 0, 10, 6), base_z=0.0, roof_z=8.0, id=1)
    south = [w.index for w in building_walls(a.polygon) if w.name == "South wall"][0]
    prj = SimpleNamespace(buildings=[a], stickers=[sticker((5, -0.01, 4), (0, -1, 0))])
    return prj, a, south


def test_sticker_mark_sits_on_the_south_edge(scene):
    prj, _a, _s = scene
    g = plan_geometry(prj.buildings, prj.stickers, set(), None)
    (_i, p0, p1, rgb), = g.marks
    assert np.allclose(sorted([p0[0], p1[0]]), [4, 6]) and np.allclose([p0[1], p1[1]], [0, 0]) and rgb == (255, 0, 0)
    assert len(g.footprints) == 1 and g.footprints[0][0] == 1 and g.footprints[0][2] == []


def test_selected_building_gets_wall_lengths_and_the_selected_wall_its_name(scene):
    prj, a, south = scene
    g = plan_geometry(prj.buildings, prj.stickers, {a.id}, (a.id, south))
    texts = [t for _p, t in g.labels]
    assert texts.count("10 m") == 1 and texts.count("6.0 m") == 2 and "South wall · 10 m" in texts
    pos = dict((t, p) for p, t in g.labels)["South wall · 10 m"]
    assert np.allclose(pos, (5, -1.2))  # outside the wall, 1.2 m off it
    assert g.selected == {a.id}


def test_no_labels_without_a_selected_building(scene):
    prj, _a, _s = scene
    assert plan_geometry(prj.buildings, prj.stickers, set(), None).labels == []


def test_roof_sticker_is_a_square(scene):
    prj, _a, _s = scene
    g = plan_geometry(prj.buildings, [sticker((5, 3, 8), (0, 0, 1), width=2, height=1)], set(), None)
    assert len(g.roof_marks) == 1 and g.roof_marks[0][2] == 1.0 and np.allclose(g.roof_marks[0][1], (5, 3))
    assert g.marks == []


def test_mark_near_a_corner_stays_on_its_wall(scene):
    prj, _a, _s = scene
    g = plan_geometry(prj.buildings, [sticker((0.5, -0.01, 4), (0, -1, 0), width=4)], set(), None)
    (_i, p0, p1, _rgb), = g.marks
    assert np.allclose(sorted([p0[0], p1[0]]), [0, 4])  # moved along the wall so it does not hang off the corner


def test_sticker_on_no_wall_gets_no_mark(scene):
    prj, _a, _s = scene
    g = plan_geometry(prj.buildings, [sticker((50, 50, 4), (0, -1, 0), building_id=None)], set(), None)
    assert g.marks == [] and g.roof_marks == []


def test_empty_scene_gives_an_empty_plan():
    g = plan_geometry([], [], set(), None)
    assert g.footprints == [] and g.marks == [] and g.labels == []


def test_scale_bar_and_labels():
    assert scale_bar_length(100) == 20 and scale_bar_length(30) == 5 and scale_bar_length(1) == 0.5
    assert scale_bar_length(1e6) == 1000
    assert length_label(22.04) == "22 m" and length_label(6.04) == "6.0 m"


def test_main_colour_ignores_transparent_pixels():
    img = np.zeros((4, 4, 4), np.uint8)
    img[:2, :, :] = (255, 0, 0, 255)  # bottom half transparent black
    assert main_color(img) == (255, 0, 0)
    assert main_color(np.zeros((2, 2, 4), np.uint8)) == (128, 128, 128)
    assert main_color(np.full((2, 2, 3), 7, np.uint8)) == (7, 7, 7)  # no alpha: every pixel counts


def test_selected_wall_of_an_unselected_building_still_gets_its_name(scene):
    # a selected sticker marks its wall (as in mockup 1) without selecting the whole building
    prj, a, south = scene
    texts = [t for _p, t in plan_geometry(prj.buildings, prj.stickers, set(), (a.id, south)).labels]
    assert texts == ["South wall · 10 m"]
