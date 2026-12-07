"""SketchUp's Sandbox tools as geometry (postterra_sketchmapper.sandbox)."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import sandbox as sb


def _normals(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


def test_from_scratch_is_a_level_grid_facing_up():
    V, F = sb.grid_terrain(10, 0, 0, 6, 2.5, 1.0)  # corners in any order
    assert len(V) == 11 * 7 and len(F) == 10 * 6 * 2
    assert np.allclose(V[:, 2], 2.5) and (_normals(V, F)[:, 2] > 0).all()
    assert np.allclose(V.min(0)[:2], (0, 0)) and np.allclose(V.max(0)[:2], (10, 6))


def test_a_huge_grid_gets_wider_cells():
    V, F = sb.grid_terrain(0, 0, 1000, 500, 0.0, 1.0)
    assert len(F) <= 2 * sb.MAX_CELLS * sb.MAX_CELLS
    assert sb.grid_spacing(1000, 500, 1.0) == pytest.approx(1000 / sb.MAX_CELLS)


def test_smoove_is_a_smooth_bump():
    V, F = sb.grid_terrain(0, 0, 40, 40, 0.0, 1.0)
    V2 = sb.smoove(V, (20, 20), 8.0, 3.0)
    assert sb.terrain_height(V2, F, (20, 20)) == pytest.approx(3.0)
    assert sb.terrain_height(V2, F, (24, 20)) == pytest.approx(1.5)  # halfway out: half as high
    assert sb.terrain_height(V2, F, (28, 20)) == pytest.approx(0.0)
    assert sb.terrain_height(V2, F, (5, 5)) == pytest.approx(0.0)
    assert np.allclose(sb.smoove(V, (20, 20), 8.0, -2.0)[:, 2].min(), -2.0)
    assert np.allclose(sb.falloff([0, 5, 10, 20], 10), [1, 0.5, 0, 0])


def test_heights_are_nan_off_the_terrain():
    V, F = sb.grid_terrain(0, 0, 10, 10, 1.0)
    z = sb.heights(V, F, [(5, 5), (20, 5)])
    assert z[0] == pytest.approx(1.0) and np.isnan(z[1])


def test_stamp_levels_a_pad_and_slopes_round_it():
    V, F = sb.grid_terrain(0, 0, 40, 30, 0.0, 1.0)
    V = sb.smoove(V, (20, 15), 12.0, 4.0)
    pad = box(17, 12, 23, 18)
    V2, F2 = sb.stamp(V, F, pad, 2.0, offset=2.0)
    for p in [(17.2, 12.2), (20, 15), (22.9, 17.9)]:
        assert sb.terrain_height(V2, F2, p) == pytest.approx(2.0)
    old = sb.terrain_height(V, F, (5, 5))
    assert sb.terrain_height(V2, F2, (5, 5)) == pytest.approx(old)  # far away: as it was
    edge = sb.terrain_height(V, F, (26, 15))  # 3 m out: past the slope
    assert sb.terrain_height(V2, F2, (26, 15)) == pytest.approx(edge, abs=0.05)
    mid = sb.terrain_height(V2, F2, (24, 15))  # 1 m out: between the pad and the old ground
    assert min(2.0, sb.terrain_height(V, F, (24, 15))) - 1e-6 <= mid <= max(2.0, sb.terrain_height(V, F, (24, 15)))
    assert (_normals(V2, F2)[:, 2] > 0).all()
    assert np.allclose(V2.min(0)[:2], (0, 0)) and np.allclose(V2.max(0)[:2], (40, 30))  # same outline


def test_stamp_an_l_shaped_footprint_into_a_slope():
    V, F = sb.grid_terrain(0, 0, 30, 30, 0.0, 1.0)
    V[:, 2] = V[:, 0] * 0.2  # a slope up to the east
    L = Polygon([(10, 10), (20, 10), (20, 14), (14, 14), (14, 20), (10, 20)])
    V2, F2 = sb.stamp(V, F, L, 3.0, offset=1.5)
    for p in [(11, 11), (19, 13), (11, 19)]:
        assert sb.terrain_height(V2, F2, p) == pytest.approx(3.0)
    assert sb.terrain_height(V2, F2, (18, 18)) == pytest.approx(18 * 0.2, abs=0.05)  # the notch keeps its slope


def test_from_contours_rings_and_open_lines():
    rings = [([(0, 0), (30, 0), (30, 30), (0, 30), (0, 0)], 0.0),
             ([(10, 10), (20, 10), (20, 20), (10, 20), (10, 10)], 5.0)]
    V, F = sb.contour_terrain(rings, 1.0)
    assert sb.terrain_height(V, F, (15, 15)) == pytest.approx(5.0)
    assert sb.terrain_height(V, F, (5, 15)) == pytest.approx(2.5)
    assert (_normals(V, F)[:, 2] > 0).all()
    lines = [([(0, 0), (30, 0)], 0.0), ([(0, 10), (30, 10)], 2.0), ([(0, 20), (30, 20)], 4.0)]
    V, F = sb.contour_terrain(lines, 1.0)
    assert sb.terrain_height(V, F, (15, 15)) == pytest.approx(3.0)
    assert np.isnan(sb.terrain_height(V, F, (15, 25)))
    V3, F3 = sb.contour_terrain([([(0, 0, 1.0), (10, 0, 2.0), (10, 10, 3.0)], None),
                                 ([(0, 10), (0, 5)], 1.0)], 1.0)
    assert sb.terrain_height(V3, F3, (10, 5)) == pytest.approx(2.5)


def test_lowest_under_a_footprint():
    V, F = sb.grid_terrain(0, 0, 20, 20, 0.0, 1.0)
    V[:, 2] = V[:, 1] * 0.5  # rising to the north
    assert sb.lowest_under(V, F, box(5, 4, 8, 10)) == pytest.approx(2.0)
    assert np.isnan(sb.lowest_under(V, F, box(50, 50, 60, 60)))
