"""Round Corner (solid_ops.rounded_footprint / round_building): a block's corners round in its footprint and it stays a
block; roof edges and shaped buildings are rounded with the Solid Tools engine; one undo step; too big a radius and
locked buildings are refused."""
import math

import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import solid_ops as so
from postterra_sketchmapper.project import Project, _solid_of, _with_solid
from postterra_sketchmapper.solid import Solid

L_SHAPE = Polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)])  # 5 outside corners, 1 inside corner
FILLET = 1 - math.pi / 4  # the area a round corner of radius 1 takes off a right angle


def _shaped(prj, poly, height):
    b = prj.add_building(poly, height, base_z=0.0)
    i = next(k for k, x in enumerate(prj.buildings) if x.id == b.id)
    prj.buildings[i] = _with_solid(b, Solid.from_prism(poly, 0.0, height))
    return prj.buildings[i]


def test_rounded_rectangle_area():
    p = so.rounded_footprint(box(0, 0, 10, 6), 1.0, "round")
    assert p.area == pytest.approx(60 - (4 - math.pi), rel=2e-3)
    assert p.bounds == pytest.approx((0, 0, 10, 6))


def test_cut_off_rectangle_area():
    p = so.rounded_footprint(box(0, 0, 10, 6), 1.0, "bevel")
    assert p.area == pytest.approx(60 - 2) and len(p.exterior.coords) - 1 == 8


def test_inside_corners_are_filled():
    p = so.rounded_footprint(L_SHAPE, 0.5, "round")
    assert p.area == pytest.approx(20 - 4 * FILLET * 0.25, rel=2e-3)


def test_rounded_block_stays_a_block():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    out = so.round_building(prj, b.id, 1.0)
    r = prj.building(b.id)
    assert out.id == b.id and r.solid is None
    assert r.polygon.area == pytest.approx(60 - (4 - math.pi), rel=2e-3)


def test_round_roof_edge_volume():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    so.round_building(prj, b.id, 0.5, which="roof")
    r = prj.building(b.id)
    assert r.solid is not None and r.solid.is_closed()
    removed = 180.0 - _solid_of(r).volume()
    assert removed == pytest.approx(FILLET * 0.25 * 32, rel=0.05)
    assert r.polygon.area == pytest.approx(60.0)  # the walls' foot is not touched


def test_round_corners_of_a_shaped_building():
    prj = Project()
    b = _shaped(prj, L_SHAPE, 3.0)
    so.round_building(prj, b.id, 0.5)
    r = prj.building(b.id)
    assert r.solid is not None and r.solid.is_closed()
    removed = 60.0 - r.solid.volume()
    assert removed == pytest.approx(4 * FILLET * 0.25 * 3.0, rel=0.05)  # 5 outside corners cut, 1 inside filled


def test_round_both_on_a_block():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    so.round_building(prj, b.id, 0.5, style="bevel", which="both")
    r = prj.building(b.id)
    assert r.solid is not None and r.solid.is_closed()
    assert r.polygon.area == pytest.approx(60 - 4 * 0.125, rel=1e-3)
    assert _solid_of(r).volume() < (60 - 0.5) * 3.0 - 0.5


def test_radius_too_big_is_refused():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 2), 3.0, base_z=0.0)
    undo = len(prj._undo)
    with pytest.raises(ValueError, match="too big"):
        so.round_building(prj, b.id, 1.0)
    assert len(prj._undo) == undo and prj.building(b.id).polygon.area == pytest.approx(20.0)


def test_locked_items_are_left_alone():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    prj.add_layer("Locked")
    prj.move_to_layer([b.id], [], "Locked")
    prj.set_layer_locked("Locked", True)
    with pytest.raises(ValueError, match="locked"):
        so.round_building(prj, b.id, 1.0)
    assert prj.building(b.id).polygon.area == pytest.approx(60.0)


def test_round_is_one_undo_step():
    prj = Project()
    b = _shaped(prj, L_SHAPE, 3.0)
    undo = len(prj._undo)
    so.round_building(prj, b.id, 0.5, which="both")
    assert len(prj._undo) == undo + 1
    prj.undo()
    assert prj.building(b.id).solid.volume() == pytest.approx(60.0)


def test_roof_tighter_than_its_corners_is_refused():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    so.round_building(prj, b.id, 1.0)
    undo = len(prj._undo)
    with pytest.raises(ValueError, match="smaller radius"):
        so.round_building(prj, b.id, 1.0, which="roof")
    assert len(prj._undo) == undo and prj.building(b.id).solid is None
    so.round_building(prj, b.id, 0.5, which="roof")
    assert _solid_of(prj.building(b.id)).is_closed()


# ---------------------------------------------------------------------------------------------- review fixes 12-10
def _two_kiosks(prj):
    import numpy as np

    k = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    _d, g = prj.make_component([k.id], [], name="Kiosk", replace_selection=True)
    m = np.eye(4)
    m[0, 3] = 10.0
    g2 = prj.place_component("Kiosk", matrix=m)
    return g, g2, next(iter(prj.group_items(g2.id)[0]))


def test_round_corner_on_a_component_copy_makes_it_unique_first():
    prj = Project()
    g, g2, bid = _two_kiosks(prj)
    undo = len(prj._undo)
    so.round_building(prj, bid, 0.5)
    assert len(prj._undo) == undo + 1
    assert prj.group(g2.id).definition != "Kiosk" and len(prj.instances("Kiosk")) == 1
    assert prj.building(bid).area < 16.0 - 0.1


def test_stretch_on_a_component_copy_makes_it_unique_first():
    from postterra_sketchmapper import quick_ops as qo

    prj = Project()
    g, g2, bid = _two_kiosks(prj)
    undo = len(prj._undo)
    qo.stretch_to_area(prj, bid, 32.0)
    assert len(prj._undo) == undo + 1
    assert prj.group(g2.id).definition != "Kiosk" and len(prj.instances("Kiosk")) == 1


def test_flip_upside_down_on_a_component_copy_makes_it_unique_first():
    from postterra_sketchmapper import quick_ops as qo

    prj = Project()
    g, g2, bid = _two_kiosks(prj)
    i = next(k for k, x in enumerate(prj.buildings) if x.id == bid)
    prj.buildings[i] = _with_solid(prj.buildings[i], _solid_of(prj.buildings[i]))
    undo = len(prj._undo)
    assert qo.flip_z(prj, [bid], []) == 1
    assert len(prj._undo) == undo + 1
    assert prj.group(g2.id).definition != "Kiosk" and len(prj.instances("Kiosk")) == 1
