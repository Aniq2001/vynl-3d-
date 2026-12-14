"""The face tools on a building whose roof is a piece of its own (roofs.py): Push/Pull, Line, Paint, Cut, doors,
windows and traced ornaments find their face in the walls or in the roof, and a shape across the eave line is cut
into both, in one undo step."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import roofs
from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec

WEST = (-1.0, 0.0, 0.0)
T = math.tan(math.radians(30.0))
SLAB = roofs.THICKNESS / math.cos(math.radians(30.0))  # the roof's thickness, upright
SOUTH_SLOPE = (0.0, -math.sin(math.radians(30.0)), math.cos(math.radians(30.0)))


def _house(locked=False):
    """A 10 x 6 x 6 m house with a 30 deg gable roof flush on its walls: ridge along x, gable ends at x = 0 and 10.
    *locked*: the roof locked to its walls (a free roof is pushed and pulled on its own: tests/test_free_roof.py)."""
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable", overhang=0.0))
    if locked:
        prj.set_roof_locked(b.id, True)
    return prj, b.id


def _disk(cy, cz, r):
    """A circle drawn on the west gable end (x = 0), in world points."""
    c = wc.circle_outline((cy, cz), r)
    return np.column_stack([np.zeros(len(c)), c[:, 0], c[:, 1]]), Polygon(c).area


def test_a_cut_in_the_gable_triangle_goes_into_the_roof():
    prj, bid = _house()
    walls = prj.building(bid).solid
    pts, _area = _disk(3.0, 6.9, 0.5)
    nb = prj.cut_shape(bid, (0.0, 3.0, 6.9), WEST, pts, -0.3)
    assert nb.solid is walls  # the walls are as they were
    assert len(nb.roof.solid.zones) == 1 and nb.roof.parametric  # a Cut doesn't make the roof hand-made


def test_a_rose_window_across_the_eave_is_cut_into_both():
    prj, bid = _house()
    before = roofs.whole(prj.building(bid)).volume()
    steps = len(prj._undo)
    pts, area = _disk(3.0, 6.0, 1.0)
    nb = prj.cut_shape(bid, (0.0, 3.0, 6.0), WEST, pts, -0.3)
    assert len(prj._undo) == steps + 1
    assert len(nb.solid.zones) == 1 and len(nb.roof.solid.zones) == 1 and nb.roof.parametric
    whole = roofs.whole(nb)
    assert whole.is_closed() and before - whole.volume() == pytest.approx(area * 0.3, abs=1e-6)
    F, eave = roofs.walls_top(nb.solid, nb.polygon, nb.roof_z)  # the notch at the walls' top is no new top
    assert F.area == pytest.approx(60.0) and eave == pytest.approx(6.0) and nb.roof.fits(F, eave)


def test_roof_cuts_come_back_after_a_rebuild():
    prj, bid = _house()
    pts, _area = _disk(3.0, 6.0, 1.0)
    prj.cut_shape(bid, (0.0, 3.0, 6.0), WEST, pts, -0.3)
    nb = prj.change_roof(bid, pitch=35.0)
    assert prj.last_recut == (1, 0) and len(nb.roof.solid.zones) == 1 and len(nb.solid.zones) == 1
    assert roofs.whole(nb).is_closed()


def test_push_pull_of_a_locked_gable_triangle_pushes_the_end_wall():
    prj, bid = _house(locked=True)
    nb = prj.push_pull_face(bid, (0.0, 3.0, 6.5), WEST, 1.0)
    assert nb.polygon.bounds[0] == pytest.approx(-1.0)
    assert nb.roof.parametric and nb.roof.solid.vertices[:, 0].min() == pytest.approx(-1.0)  # refitted
    assert roofs.whole(nb).is_closed()


def test_push_pull_of_a_locked_hand_made_gable_pushes_the_wall_and_the_gable():
    prj, bid = _house(locked=True)
    prj.roof_face_edit(bid, lambda s: s)  # hand-made from here on
    nb = prj.push_pull_face(bid, (0.0, 3.0, 6.5), WEST, 1.0)
    assert nb.polygon.bounds[0] == pytest.approx(-1.0) and nb.roof.spec.kind == "custom"
    assert nb.roof.solid.vertices[:, 0].min() == pytest.approx(-1.0) and not prj.last_roof_note
    assert roofs.whole(nb).is_closed()


def test_push_pull_of_a_locked_slope_is_a_roof_hand_edit():
    prj, bid = _house(locked=True)
    walls = prj.building(bid).solid
    z = 6.0 + 1.5 * T + SLAB
    nb = prj.push_pull_face(bid, (5.0, 1.5, z), SOUTH_SLOPE, 0.3)
    assert nb.solid is walls and nb.roof.spec.kind == "custom" and nb.roof.spec.from_kind == "gable"


def test_line_on_a_roof_slope_is_a_roof_hand_edit():
    prj, bid = _house()
    walls = prj.building(bid).solid
    z0, z1 = 6.0 + SLAB, 6.0 + 3 * T + SLAB  # the slope's foot and the ridge, on its top
    nb = prj.split_face(bid, (5.0, 1.5, 6.0 + 1.5 * T + SLAB), SOUTH_SLOPE, (3.0, 0.0, z0), (3.0, 3.0, z1))
    assert nb.solid is walls and nb.roof.spec.kind == "custom"


def test_paint_kind_of_a_gable_triangle_is_walls_and_a_slope_roof():
    prj, bid = _house()
    assert prj.surface_kind_at(bid, (0.0, 3.0, 6.5), WEST) == "walls"
    assert prj.surface_kind_at(bid, (5.0, 1.5, 6.0 + 1.5 * T + SLAB), SOUTH_SLOPE) == "roof"


def test_door_design_still_fits_on_a_gable_end_wall():
    prj, bid = _house()
    corners, _axes, _vals = ds.opening_place(prj, "door_panel", bid, (0.0, 3.0, 1.0), WEST)
    assert np.allclose(corners[:, 0], 0.0) and corners[:, 2].max() < 6.0
    nb, _g, _m = ds.place_in_wall(prj, "door_panel", bid, (0.0, 3.0, 1.0), WEST)
    assert nb.solid is not None and nb.solid.volume() < 360.0  # pushed into the walls
    assert not nb.roof.solid.zones and nb.roof.parametric


def test_a_window_in_the_gable_triangle_is_cut_into_the_roof_and_comes_back():
    prj, bid = _house()
    vals = {"width": 0.6, "height": 0.6, "depth": 0.2}
    nb, _g, _m = ds.place_in_wall(prj, "window_casement", bid, (0.0, 3.0, 6.9), WEST, vals)
    assert nb.solid is None and len(nb.roof.solid.zones) == 1 and nb.roof.parametric
    nb = prj.change_roof(bid, pitch=40.0)
    assert prj.last_recut == (1, 0) and len(nb.roof.solid.zones) == 1


def test_a_line_across_the_eave_is_refused():
    prj, bid = _house()
    with pytest.raises(ValueError, match="eave"):
        prj.split_face(bid, (0.0, 3.0, 6.0), WEST, (0.0, 0.0, 5.0), (0.0, 3.0, 6.0 + 3 * T))


@pytest.mark.parametrize("click_z", [5.6, 6.4], ids=["clicked below the eave", "clicked above the eave"])
def test_a_rose_window_across_the_eave_is_cut_whole_wherever_it_is_clicked(click_z):  # final review 3
    prj, bid = _house()
    before = roofs.whole(prj.building(bid)).volume()
    pts, area = _disk(3.0, 6.3, 1.0)
    nb = prj.cut_shape(bid, (0.0, 3.0, click_z), WEST, pts, -0.3)
    assert len(nb.solid.zones) == 1 and len(nb.roof.solid.zones) == 1
    assert before - roofs.whole(nb).volume() == pytest.approx(area * 0.3, abs=1e-6)


def test_a_window_cut_in_the_gable_triangle_has_sides_in_the_walls_colour():  # final review 4
    from postterra_sketchmapper.outlines import WALL

    prj, bid = _house()
    pts, _area = _disk(3.0, 6.9, 0.5)
    nb = prj.cut_shape(bid, (0.0, 3.0, 6.9), WEST, pts, -0.3)
    s, kinds = nb.roof.solid, nb.roof.kinds()
    inside = [f for f, face in enumerate(s.faces)
              if 1e-6 < s.vertices[face[0], 0].max() <= 0.3 + 1e-6]  # the window's sides and back
    assert inside and all(kinds[f] == WALL for f in inside), [int(kinds[f]) for f in inside]


def test_a_window_poking_above_the_eaves_of_a_long_wall_is_cut_up_to_them():  # final review: as before roof pieces
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    roof = prj.set_roof(b.id, RoofSpec("gable", overhang=0.4)).roof
    c = wc.circle_outline((5.0, 5.8), 0.5)
    pts = np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])
    steps = len(prj._undo)
    nb = prj.cut_shape(b.id, (5.0, 0.0, 5.8), (0.0, -1.0, 0.0), pts, -0.3)
    assert len(nb.solid.zones) == 1 and nb.roof.solid is roof.solid and len(prj._undo) == steps + 1
