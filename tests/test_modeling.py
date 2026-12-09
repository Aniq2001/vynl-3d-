"""Geometry behind the modelling tools: push/pull, snapping, picking rays, sun position."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import modeling


# ---------------------------------------------------------------- push / pull
def test_pushing_a_wall_out_grows_the_building():
    rect = box(0, 0, 10, 6)
    ring, edge = modeling.nearest_edge(rect, (5, 0))  # the south wall (y = 0)

    grown = modeling.push_pull_polygon(rect, ring, edge, distance=2.0)

    assert grown.area == pytest.approx(80.0)
    assert grown.bounds == pytest.approx((0, -2, 10, 6))
    assert len(grown.exterior.coords) - 1 == 4  # still a clean rectangle


def test_pulling_a_wall_in_shrinks_the_building():
    ring, edge = modeling.nearest_edge(box(0, 0, 10, 6), (5, 0))
    shrunk = modeling.push_pull_polygon(box(0, 0, 10, 6), ring, edge, distance=-2.0)

    assert shrunk.area == pytest.approx(40.0)
    assert shrunk.bounds == pytest.approx((0, 2, 10, 6))


def test_pulling_a_wall_through_the_whole_building_is_refused():
    with pytest.raises(ValueError):
        modeling.push_pull_polygon(box(0, 0, 10, 6), 0, modeling.nearest_edge(box(0, 0, 10, 6), (5, 0))[1], -7.0)


def test_pushing_a_courtyard_wall_makes_the_courtyard_smaller():
    ring_building = box(0, 0, 30, 30).difference(box(10, 10, 20, 20))
    ring, edge = modeling.nearest_edge(ring_building, (15, 10.0))
    assert ring == 1

    out = modeling.push_pull_polygon(ring_building, ring, edge, 2.0)

    assert Polygon(out.interiors[0]).area == pytest.approx(80.0)


def test_nearest_edge_finds_the_wall_under_a_point():
    rect = box(0, 0, 10, 6)

    ring, edge = modeling.nearest_edge(rect, (5, 6.01))
    p, q, n = modeling.edge_geometry(rect, ring, edge)

    assert np.allclose(n, [0, 1])  # north wall, normal pointing out
    assert {tuple(p), tuple(q)} == {(10.0, 6.0), (0.0, 6.0)}


# ---------------------------------------------------------------- drawing helpers
def test_rectangle_from_two_corners_in_any_order():
    r = modeling.rectangle((4, 5), (1, 1))

    assert r.bounds == (1, 1, 4, 5)
    assert r.area == pytest.approx(12)


def test_snapping_to_grid_and_to_nearby_corners():
    assert modeling.snap_point((1.26, 3.74), grid=0.5) == pytest.approx((1.5, 3.5))
    corners = np.array([[10.0, 10.0]])
    assert modeling.snap_point((10.3, 9.8), grid=0.5, vertices=corners, radius=0.5) == pytest.approx((10, 10))
    assert modeling.snap_point((1.26, 3.74), grid=0) == pytest.approx((1.26, 3.74))


def test_rotating_points_about_a_centre():
    pts = modeling.rotate_xy(np.array([[1.0, 0.0]]), 90, origin=(0, 0))

    assert pts[0] == pytest.approx([0, 1])


# ---------------------------------------------------------------- picking maths
def test_ray_hits_a_horizontal_plane():
    hit = modeling.ray_plane_z(origin=(0, 0, 10), direction=(1, 0, -1), z=0)

    assert hit == pytest.approx([10, 0, 0])
    assert modeling.ray_plane_z(origin=(0, 0, 10), direction=(1, 0, 1), z=0) is None  # pointing away


def test_a_ray_meets_a_level_plane_at_exactly_its_height():
    """A click on the ground puts a building exactly on it, whatever the camera: a shophouse's roof at 7.2 m, not
    7.200000000000002 (the height worked out along the ray kept its rounding)."""
    rng = np.random.default_rng(3)
    for z in (0.0, 1.7, -2.25):
        for _ in range(200):
            o = rng.uniform(-50.0, 50.0, 3) + (0.0, 0.0, 80.0)
            d = rng.normal(size=3)
            d[2] = -abs(d[2]) - 0.05  # down towards the plane
            hit = modeling.ray_plane_z(o, d, z)
            assert hit is not None and hit[2] == z, (o, d, hit)


def test_closest_point_on_a_vertical_line_to_a_ray():
    # vertical line through (0,0), ray passing at height 7 heading along y
    t = modeling.line_ray_param(line_point=(0, 0, 0), line_dir=(0, 0, 1),
                                ray_origin=(0, -10, 7), ray_dir=(0, 1, 0))

    assert t == pytest.approx(7)


# ---------------------------------------------------------------- shadows
def test_shadow_of_a_block_with_the_sun_45_degrees_up_in_the_south():
    sun = np.array([0, -1, 1]) / np.sqrt(2)  # from the south, 45° high

    shadow = modeling.shadow_polygon(box(0, 0, 10, 10), height=10, sun_vec=sun)

    assert shadow.bounds == pytest.approx((0, 0, 10, 20))  # 10 m tall -> 10 m long shadow to the north
    assert shadow.area == pytest.approx(200)


def test_shadow_of_an_l_shape_is_the_swept_footprint():
    l_shape = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    sun = np.array([-1, 0, 1]) / np.sqrt(2)  # from the west: shadow goes east

    shadow = modeling.shadow_polygon(l_shape, height=2, sun_vec=sun)

    assert shadow.bounds == pytest.approx((0, 0, 12, 10))
    assert shadow.contains(l_shape.buffer(-0.01))


def test_no_shadow_when_the_sun_is_down():
    assert modeling.shadow_polygon(box(0, 0, 5, 5), 10, np.array([0, 1, -0.2])).is_empty


# ---------------------------------------------------------------- sun
def test_sun_is_overhead_at_the_equator_at_noon_on_the_equinox():
    _vec, elevation, _az = modeling.sun_direction(latitude=0, day_of_year=80, solar_hour=12)

    assert elevation == pytest.approx(90, abs=1.0)


def test_summer_noon_sun_height_at_40_degrees_north():
    vec, elevation, azimuth = modeling.sun_direction(latitude=40, day_of_year=172, solar_hour=12)

    assert elevation == pytest.approx(73.4, abs=0.5)
    assert azimuth == pytest.approx(180, abs=1.0)  # due south
    assert vec[1] < 0 and vec[2] > 0  # +Y is north, so the sun is towards -Y


def test_sun_rises_in_the_east_and_sets_in_the_west():
    morning, el_m, _ = modeling.sun_direction(latitude=40, day_of_year=80, solar_hour=7)
    evening, el_e, _ = modeling.sun_direction(latitude=40, day_of_year=80, solar_hour=17)

    assert morning[0] > 0.5 and evening[0] < -0.5
    assert el_m == pytest.approx(el_e, abs=0.5)


def test_sun_is_below_the_horizon_at_midnight():
    _vec, elevation, _ = modeling.sun_direction(latitude=40, day_of_year=172, solar_hour=0)

    assert elevation < 0


def test_southern_hemisphere_noon_sun_is_to_the_north():
    vec, _el, _az = modeling.sun_direction(latitude=-33.9, day_of_year=172, solar_hour=12)

    assert vec[1] > 0
