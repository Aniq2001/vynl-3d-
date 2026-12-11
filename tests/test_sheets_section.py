"""Section cuts for drawing sheets: plane segments, loops, regions."""
import numpy as np

from postterra_sketchmapper.sheets.scene import GeomItem, gather
from postterra_sketchmapper.sheets.section import chain_loops, cut, plane_segments
from sheets_fixtures import box_mesh, design_box, design_courtyard, design_wall_with_windows

Z_UP = (0.0, 0.0, 1.0)


def _proj_plan(anchor=(0.0, 0.0, 0.0), scale=100):
    from postterra_sketchmapper.sheets.linework import Projection
    return Projection.plan(np.array(anchor, float), scale)


def _item(V, F, key=("m", 1)):
    return GeomItem(key=key, name="x", tris=np.asarray(V)[np.asarray(F)], edges=None, base_z=0.0)


def test_box_plan_cut_is_one_mass_region():
    scene = gather(design_box())
    c = cut(scene.items, (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.regions) == 1
    r = c.regions[0]
    assert abs(r.polygon.area - 6000) < 1e-3
    assert r.thin is False
    assert len(c.lines) == 1


def test_courtyard_region_has_a_hole():
    scene = gather(design_courtyard())
    c = cut(scene.items, (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.regions) == 1
    assert abs(c.regions[0].polygon.area - 27200) < 1e-3
    assert len(c.regions[0].polygon.interiors) == 1


def test_wall_cut_through_the_windows_gives_three_thin_piers():
    scene = gather(design_wall_with_windows())
    c = cut(scene.items, (0, 0, 1.5), Z_UP, _proj_plan())
    assert len(c.regions) == 3
    assert all(r.thin for r in c.regions)


def test_a_corner_exactly_on_the_plane_still_closes():
    V, F = box_mesh(0, 0, 0, 10, 6, 1.2)
    for z in (1.2 - 1e-12, 1.2):
        segs = plane_segments(V[F], (0, 0, z), Z_UP)
        loops, opens = chain_loops(segs)
        assert len(loops) == 1 and not opens
        assert len(loops[0]) == 4


def test_an_open_surface_gives_a_line_but_no_region():
    V = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    c = cut([_item(V, F)], (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.lines) == 1
    assert c.regions == []


def test_vertical_section():
    from postterra_sketchmapper.sheets.linework import Projection
    V, F = box_mesh(0, 0, 0, 10, 6, 6)
    proj = Projection.side(np.array([5.0, 3.0, 0.0]), (1.0, 0.0), 100)
    c = cut([_item(V, F)], (5, 0, 0), (1.0, 0.0, 0.0), proj)
    assert len(c.regions) == 1
    x0, y0, x1, y1 = c.regions[0].polygon.bounds
    assert abs((x1 - x0) - 60) < 1e-6 and abs((y1 - y0) - 60) < 1e-6
    assert abs(c.regions[0].polygon.area - 3600) < 1e-6


def test_two_items_do_not_merge():
    V, F = box_mesh(0, 0, 0, 5, 5, 3)
    V2, F2 = box_mesh(5, 0, 0, 10, 5, 3)
    c = cut([_item(V, F, ("m", 1)), _item(V2, F2, ("m", 2))], (0, 0, 1.2), Z_UP, _proj_plan())
    assert sorted(r.key for r in c.regions) == [("m", 1), ("m", 2)]


def test_empty_input():
    assert plane_segments(np.zeros((0, 3, 3)), (0, 0, 0), Z_UP).shape == (0, 2, 3)
    loops, opens = chain_loops(np.zeros((0, 2, 3)))
    assert loops == [] and opens == []
    c = cut([], (0, 0, 0), Z_UP, _proj_plan())
    assert c.lines == [] and c.regions == []
