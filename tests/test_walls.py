"""Building walls named by the way they face, and which wall a sticker is on."""
import time
from types import SimpleNamespace

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper.walls import DIRECTIONS, ROOF, building_walls, nearest_wall, sticker_wall, wall_counts


def test_rectangle_walls_face_the_four_directions():
    ws = building_walls(box(0, 0, 10, 6))
    assert [w.name for w in ws] == ["North wall", "East wall", "South wall", "West wall"]
    assert [round(w.length, 6) for w in ws] == [10, 6, 10, 6]
    assert [w.index for w in ws] == [0, 1, 2, 3]
    assert np.allclose(ws[0].normal, (0, 1)) and np.allclose(ws[1].normal, (1, 0))
    assert [w.direction for w in ws] == [0, 2, 4, 6] and not any(w.courtyard for w in ws)


def test_l_shape_numbers_walls_that_face_the_same_way():
    ws = building_walls(Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]))
    assert sorted(w.name for w in ws) == sorted(["North wall 1", "North wall 2", "East wall 1", "East wall 2",
                                                  "South wall", "West wall"])


def test_courtyard_is_one_wall_at_the_end():
    ws = building_walls(box(0, 0, 20, 20).difference(box(5, 5, 15, 15)))
    assert len(ws) == 5 and ws[-1].name == "Courtyard" and ws[-1].courtyard and round(ws[-1].length) == 40
    assert ws[-1].direction == -1 and len(ws[-1].segments) == 4


def test_round_building_merges_into_eight_walls():
    ws = building_walls(Point(0, 0).buffer(10, 8))  # 32 edges
    assert [w.name for w in ws] == [f"{d} wall" for d in DIRECTIONS]


def test_diagonal_square():
    ws = building_walls(affinity.rotate(box(0, 0, 10, 10), 45))
    assert {w.name for w in ws} == {"North-east wall", "South-east wall", "South-west wall", "North-west wall"}


def test_clockwise_outline_and_repeated_corner_give_the_same_walls():
    cw = Polygon([(0, 0), (0, 6), (0, 6), (10, 6), (10, 0)])  # clockwise, with a corner given twice
    assert [w.name for w in building_walls(cw)] == ["North wall", "East wall", "South wall", "West wall"]


def test_sticker_is_on_the_wall_it_faces():
    ws = building_walls(box(0, 0, 10, 6))
    south = [w.index for w in ws if w.name == "South wall"][0]
    assert sticker_wall(ws, (5, 0, 4), (0, -1, 0)) == south
    assert sticker_wall(ws, (5, 3, 8), (0, 0, 1)) == ROOF
    assert sticker_wall(ws, (50, 50, 4), (0, -1, 0)) is None
    assert sticker_wall(ws, (5, 0, 4), (0, 1, 0)) is None  # faces into the building


def test_sticker_near_a_corner_belongs_to_the_wall_it_faces():
    ws = building_walls(box(0, 0, 10, 6))
    east = [w.index for w in ws if w.name == "East wall"][0]
    assert sticker_wall(ws, (10.02, 0.3, 4), (1, 0, 0)) == east  # the South wall is nearer but faces away


def test_sticker_in_the_courtyard():
    ws = building_walls(box(0, 0, 20, 20).difference(box(5, 5, 15, 15)))
    assert ws[sticker_wall(ws, (10, 5.02, 3), (0, 1, 0))].name == "Courtyard"


def test_wall_counts():
    ws = building_walls(box(0, 0, 10, 6))
    south = [w.index for w in ws if w.name == "South wall"][0]
    stickers = [SimpleNamespace(center=np.array([5.0, 0.0, 4.0]), normal=np.array([0.0, -1.0, 0.0])),
                SimpleNamespace(center=np.array([2.0, 0.0, 2.0]), normal=np.array([0.0, -1.0, 0.0])),
                SimpleNamespace(center=np.array([5.0, 3.0, 6.0]), normal=np.array([0.0, 0.0, 1.0])),
                SimpleNamespace(center=np.array([90.0, 90.0, 6.0]), normal=np.array([1.0, 0.0, 0.0]))]
    counts = wall_counts(ws, stickers)
    assert counts[south] == 2 and counts[ROOF] == 1
    assert set(counts) == {0, 1, 2, 3, ROOF} and sum(counts.values()) == 3  # the stray one is on no wall


def test_many_big_buildings_are_fast():
    polys = [Point(i * 30, 0).buffer(10, 12) for i in range(500)]  # 48 edges each
    t = time.perf_counter()
    [building_walls(p) for p in polys]
    assert time.perf_counter() - t < 0.5


def test_nearest_wall_finds_the_wall_beside_a_click():
    a, b = SimpleNamespace(id=1, polygon=box(0, 0, 10, 5)), SimpleNamespace(id=2, polygon=box(20, 0, 30, 5))
    hit = nearest_wall([a, b], (5, -0.3), 1.0)
    assert hit is not None and hit[0] == 1 and building_walls(a.polygon)[hit[1]].name == "South wall"
    assert nearest_wall([a, b], (15, 2.5), 1.0) is None  # between the two, too far from both
    assert nearest_wall([a, b], (5, -0.3), 1.0, skip={1}) is None  # hidden buildings are left out


def test_nearest_wall_is_quick_in_a_big_scene():
    blds = [SimpleNamespace(id=i, polygon=Point(i % 25 * 40, i // 25 * 40).buffer(12, 12)) for i in range(500)]
    t = time.perf_counter()
    for _ in range(10):
        hit = nearest_wall(blds, (12.2, 0.0), 1.0)
    assert hit is not None and hit[0] == 0
    assert (time.perf_counter() - t) / 10 < 0.02, "a click in the plan must not test every wall of the scene"
