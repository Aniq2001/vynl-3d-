"""Follow Me (sweep round a footprint, lathe round an axis) and 3D Text geometry (postterra_sketchmapper.sketchup_shapes)."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from postterra_sketchmapper import sketchup_shapes as ss

SQUARE = [(0, 0), (10, 0), (10, 6), (0, 6)]


@pytest.mark.parametrize("key", sorted(ss.SWEEP_PROFILES))
def test_every_sweep_profile_makes_a_closed_outward_solid(key):
    V, F = ss.sweep_ring(SQUARE, 5.0, ss.SWEEP_PROFILES[key]["pts"])
    assert len(F) and ss.is_closed(F)
    assert ss.mesh_volume(V, F) > 0


def test_sweep_goes_out_of_the_building_and_mitres_the_corners():
    V, F = ss.sweep_ring(SQUARE, 5.0, ss.SWEEP_PROFILES["eaves"]["pts"])  # 0.6 m out, 0.22 m deep
    assert np.allclose(V.min(0), [-0.6, -0.6, 4.78]) and np.allclose(V.max(0), [10.6, 6.6, 5.0])
    # a ring of 0.6 x 0.22 round the square, corners mitred: (outer area - inner area) x depth
    assert ss.mesh_volume(V, F) == pytest.approx((11.2 * 7.2 - 60.0) * 0.22, rel=1e-6)


def test_sweep_ignores_the_closing_point_and_straight_through_corners():
    ring = SQUARE + [(0, 3), (0, 0)]  # a corner in the middle of a side, and the start again
    V1, F1 = ss.sweep_ring(SQUARE, 0.0, ss.SWEEP_PROFILES["band"]["pts"])
    V2, F2 = ss.sweep_ring(ring[::-1][::-1], 0.0, ss.SWEEP_PROFILES["band"]["pts"])
    assert len(V1) == len(V2) and ss.mesh_volume(V1, F1) == pytest.approx(ss.mesh_volume(V2, F2))


def test_courtyards_get_it_on_the_courtyard_side():
    court = box(0, 0, 20, 20).difference(box(5, 5, 15, 15))
    V, F = ss.sweep_footprint(court, 3.0, ss.SWEEP_PROFILES["eaves"]["pts"])
    assert ss.is_closed(F)
    inside = V[(np.abs(V[:, 0] - 10) < 6) & (np.abs(V[:, 1] - 10) < 6)]
    assert inside[:, 0].min() == pytest.approx(5.0) and inside[:, 0].max() == pytest.approx(15.0)
    assert np.isclose(inside[:, 0], 5.6).any()  # 0.6 m into the courtyard, never into the building
    assert not (np.abs(inside[:, 0] - 4.4) < 1e-6).any()


def test_a_sharp_corner_is_clamped():
    spike = [(0, 0), (10, 0), (0, 0.5)]
    V, F = ss.sweep_ring(spike, 0.0, [(0, 0), (1, 0), (1, 1), (0, 1)])
    assert np.abs(V[:, :2]).max() < 20  # the mitre at the 3-degree point stays short


def test_lathe_dome_is_a_hemisphere():
    V, F = ss.lathe(ss.LATHE_PROFILES["dome"]["pts"], radius=2.0, height=2.0, segments=96)
    assert ss.is_closed(F)
    assert ss.mesh_volume(V, F) == pytest.approx(2 / 3 * math.pi * 8, rel=0.01)
    assert V[:, 2].max() == pytest.approx(2.0) and np.hypot(V[:, 0], V[:, 1]).max() == pytest.approx(2.0)


@pytest.mark.parametrize("key", sorted(ss.LATHE_PROFILES))
def test_every_lathe_profile_is_closed_with_single_poles(key):
    p = ss.LATHE_PROFILES[key]
    V, F = ss.lathe(p["pts"], 1.5, 1.5 * p["ratio"], segments=24)
    assert ss.is_closed(F) and ss.mesh_volume(V, F) > 0
    assert np.sum(np.hypot(V[:, 0], V[:, 1]) < 1e-12) == 2  # one point at the bottom, one at the top


def test_drum_volume_and_spire_point():
    V, F = ss.lathe(ss.LATHE_PROFILES["drum"]["pts"], 1.0, 3.0, segments=200)
    assert ss.mesh_volume(V, F) == pytest.approx(math.pi * 3.0, rel=0.002)
    V, F = ss.lathe(ss.LATHE_PROFILES["spire"]["pts"], 1.0, 8.0)
    top = V[np.argmax(V[:, 2])]
    assert np.allclose(top, [0, 0, 8.0])


def test_place_matrix_puts_text_on_a_wall():
    m = ss.place_matrix((5, 0, 2), right=(1, 0, 0), up=(0, 0, 1))
    pts = ss.transform([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], m)
    assert np.allclose(pts, [[5, 0, 2], [6, 0, 2], [5, 0, 3], [5, -1, 2]])  # x right, y up, z out of the face


def test_text_letters_keep_their_holes(qapp):
    polys = ss.text_polygons("HOBA 8", "Arial", 2.0)
    assert sorted(len(p.interiors) for p in polys) == [0, 1, 1, 2, 2]  # H, O / A, B / 8
    u = unary_union(polys)
    x0, y0, x1, y1 = u.bounds
    assert y1 == pytest.approx(2.0, abs=0.06) and y0 > -0.1  # capitals 2 m tall on the baseline
    assert 8 < x1 - x0 < 12


def test_text_mesh_is_a_solid_of_area_times_depth(qapp):
    polys = ss.text_polygons("PostTerra", "Arial", 1.0, bold=True)
    V, F = ss.text_mesh(polys, 0.25)
    assert ss.is_closed(F, V)
    assert ss.mesh_volume(V, F) == pytest.approx(unary_union(polys).area * 0.25, rel=1e-6)
    V, F = ss.text_mesh(polys, 0.0)  # flat: one face, facing +z
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    assert (n[:, 2] > 0).all() and np.allclose(V[:, 2], 0)


def test_text_lines_go_down_and_centre(qapp):
    polys = ss.text_polygons("AB\nCD", "Arial", 1.0, align="center")
    x0, y0, x1, y1 = unary_union(polys).bounds
    assert x0 < 0 < x1 and abs(x0 + x1) < 0.2  # centred on x = 0
    assert y0 < -1.2  # the second line under the first
    assert ss.text_polygons("  \n", "Arial", 1.0) == []


def test_unknown_font_still_writes(qapp):
    polys = ss.text_polygons("A", "No Such Font 123", 1.0)
    assert len(polys) == 1 and len(polys[0].interiors) == 1
