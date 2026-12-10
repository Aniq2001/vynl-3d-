"""Roofs as pieces of their own (roofs.py) and the closed solid between two piecewise-flat surfaces they are made
of (Solid.from_layers): every piece is closed and faces outwards."""
import pytest
from shapely.geometry import box

from postterra_sketchmapper.solid import FaceError, Solid


def _ok(s):
    assert s.is_closed() and s.volume() > 0


# =========================================================================== Solid.from_layers
def test_from_layers_flat_slab():
    O = box(0, 0, 4, 2)
    s = Solid.from_layers(O, [(O, (0, 0, 3.0))], [(O, (0, 0, 2.8))])
    _ok(s)
    assert abs(s.volume() - 1.6) < 1e-6


def test_from_layers_bottom_step_makes_vertical_faces():
    O, F = box(0, 0, 6, 4), box(1, 1, 5, 3)
    ring = O.difference(F)
    s = Solid.from_layers(O, [(O, (0, 0, 3.0))], [(F, (0, 0, 2.0)), (ring, (0, 0, 2.5))])
    _ok(s)
    assert abs(s.volume() - (24 * 0.5 + 8 * 0.5)) < 1e-6
    west = [f for f in range(len(s.faces)) if s.normal(f)[0] < -0.99 and abs(s.centroid(f)[0] - 1.0) < 1e-6]
    assert west and all(2.0 - 1e-6 <= z <= 2.5 + 1e-6 for f in west for z in s.loop_points(f)[:, 2])


def test_from_layers_sloped_gable_slab():
    O = box(0, 0, 10, 6)
    south, north = box(0, 0, 10, 3), box(0, 3, 10, 6)
    top = [(south, (0, 0.5, 6.2)), (north, (0, -0.5, 9.2))]
    bottom = [(south, (0, 0.5, 6.0)), (north, (0, -0.5, 9.0))]
    _ok(Solid.from_layers(O, top, bottom))


def test_from_layers_refuses_inside_out():
    O = box(0, 0, 2, 2)
    with pytest.raises(FaceError, match="underside comes through its top"):
        Solid.from_layers(O, [(O, (0, 0, 1.0))], [(O, (0, 0, 2.0))])
