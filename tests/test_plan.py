"""What the Plan (top) view draws: footprints, sticker marks on the walls, wall lengths, the scale bar."""
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper.outlines import Building
from postterra_sketchmapper.plan import (dimension_lines, hatch_lines, length_label, main_color, north_arrow,
                                         plan_geometry, scale_bar_blocks, scale_bar_length)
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


# ---- the architectural plan look: hatching, dimension lines, a striped scale bar and a north arrow
def _square_with_hole():
    return (np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float),
            [np.array([[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]], float)])


def test_hatch_lines_stay_inside_the_footprint_and_out_of_courtyards():
    ext, holes = _square_with_hole()
    poly = Polygon(ext, holes)
    segs = hatch_lines([(ext, holes)], 1.0)
    assert segs
    for a, b in segs:
        mid = Point((a + b) / 2)
        assert poly.buffer(1e-6).contains(mid) and abs(abs(b[0] - a[0]) - abs(b[1] - a[1])) < 1e-6


def test_hatch_lines_are_the_asked_spacing_apart():
    ext = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
    assert 13 <= len(hatch_lines([(ext, [])], 1.0)) <= 15  # 20/sqrt(2) = 14.1 across the diagonal


def test_neighbouring_buildings_are_hatched_in_line():
    # the lines start from one common origin, so the hatching of two buildings side by side lines up
    left = np.array([[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]], float)
    right = left + [5, 0]
    segs = hatch_lines([(left, []), (right, [])], 1.0)
    across = np.array([(a[0] - a[1]) / np.sqrt(2) for a, _b in segs])  # each line's distance across the hatching
    assert len(segs) > 10 and np.allclose(across, np.round(across), atol=1e-6)


def test_a_huge_site_is_hatched_with_at_most_the_line_cap():
    rings = [(np.array([[x, 0], [x + 10, 0], [x + 10, 10], [x, 10], [x, 0]], float), []) for x in range(0, 20000, 20)]
    assert 0 < len(hatch_lines(rings, 0.01)) <= 20000


def test_dimension_lines_sit_outside_the_wall_with_ticks_at_both_ends():
    poly = box(0, 0, 12, 5)
    dims = dimension_lines(poly, building_walls(poly), offset=1.0)
    assert len(dims) == 4
    bottom = min((d for d in dims if d.text == length_label(12.0)), key=lambda d: d.line[0][1])  # south wall
    a, b = bottom.line
    assert np.allclose([a[1], b[1]], [-1, -1]) and np.allclose(sorted([a[0], b[0]]), [0, 12])
    assert len(bottom.ticks) == 2 and bottom.label_pos[1] < -1
    for t0, t1 in bottom.ticks:  # 45 degree strokes, 0.35 of the offset long
        assert abs(abs(t1[0] - t0[0]) - abs(t1[1] - t0[1])) < 1e-9
        assert abs(np.hypot(*(t1 - t0)) - 0.35) < 1e-9
    assert len(bottom.extensions) == 2
    for e0, e1 in bottom.extensions:  # from the wall's end to just past the line
        assert abs(e0[1]) < 1e-9 and e1[1] < -1


def test_plan_geometry_gives_dimensions_for_the_selected_building_only(scene):
    prj, a, _south = scene
    other = Building(polygon=box(20, 0, 30, 6), base_z=0.0, roof_z=8.0, id=2)
    g = plan_geometry([a, other], [], {a.id}, None, dim_offset=2.0)
    assert len(g.dimensions) == 4 and {bid for bid, _d in g.dimensions} == {a.id}
    south = min((d for _b, d in g.dimensions if d.text == "10 m"), key=lambda d: d.line[0][1])
    assert np.allclose([p[1] for p in south.line], [-2, -2])  # the asked offset
    assert plan_geometry([a, other], [], set(), None).dimensions == []


def test_a_closed_courtyard_gets_a_dimension_too():
    poly = box(0, 0, 20, 20).difference(box(5, 5, 15, 15))
    dims = dimension_lines(poly, building_walls(poly), offset=1.0)
    assert all(np.hypot(*(d.line[1] - d.line[0])) > 1 for d in dims)
    assert any(d.text == length_label(10.0) for d in dims)


def test_scale_bar_alternates_black_and_white_blocks():
    assert scale_bar_blocks(200, 4) == [(0, 50, True), (50, 100, False), (100, 150, True), (150, 200, False)]


def test_the_north_arrow_is_half_filled():
    filled, outline = north_arrow(100, 100, 20)
    assert np.allclose(filled.max(axis=0)[1], 110) and filled[:, 0].max() <= 100 + 1e-9
    assert outline[:, 0].min() >= 100 - 1e-9 and np.allclose(outline.max(axis=0)[1], 110)


def test_the_chosen_wall_s_dimension_carries_its_name(scene):
    prj, a, south = scene
    g = plan_geometry(prj.buildings, [], set(), (a.id, south))
    assert [d.text for _b, d in g.dimensions] == ["South wall · 10 m"]
