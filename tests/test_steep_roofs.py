"""Steep faces off the ground are roof (Solid.roof_faces): a spire's faces get the roof colour and keep the tower's
eaves as its roof height; a wall leaning in from the ground stays a wall; a window recess stays wall; doors and
windows can't go on a spire; the 3D outline export lists the spire as roof; the Paint Bucket paints a spire
as roof and a map photo is laid on it from above."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import export as exp
from postterra_sketchmapper import roofs
from postterra_sketchmapper import outlines as ol
from postterra_sketchmapper.outlines import Building
from postterra_sketchmapper.project import Project, SurfaceTexture
from postterra_sketchmapper.solid import Solid


def _spire_solid(pitch=78.0):
    poly = box(0, 0, 6, 6)
    return poly, Solid.from_roof(poly, 0.0, ds.roof_facets(poly, "roof_pyramid", {"pitch": pitch}, 20.0))


def _steep(s):
    return [f for f in range(len(s.faces)) if s.vertices[s.faces[f][0], 2].max() > 20.5]


def test_a_steep_spire_counts_as_roof():
    _poly, s = _spire_solid()
    roof = s.roof_faces()
    assert len(roof) == len(s.faces) and _steep(s) and all(roof[f] for f in _steep(s))
    assert s.heights()[1] == pytest.approx(20.0)  # the eaves, not the tip


def test_a_battered_wall_from_the_ground_stays_a_wall():
    lo, hi = [(0, 0), (6, 0), (6, 6), (0, 6)], [(0.5, 0.5), (5.5, 0.5), (5.5, 5.5), (0.5, 5.5)]
    V = [(x, y, 0.0) for x, y in lo] + [(x, y, 10.0) for x, y in hi]
    F = [[[3, 2, 1, 0]], [[4, 5, 6, 7]]] + [[[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i]] for i in range(4)]
    s = Solid(V, F)
    roof = s.roof_faces()
    assert s.is_closed() and roof.tolist() == [False, True, False, False, False, False]
    assert s.heights()[1] == pytest.approx(10.0)


def test_a_leaning_wall_split_by_a_line_stays_a_wall():
    prj = Project(); prj.new_scene()
    bid = prj.add_building(box(0, 0, 12, 8), 9.0).id
    prj.move_edge(bid, (0, 0, 9), (12, 0, 9), (0, 0.5, 0))  # the front wall leans back about 3°
    prj.line_round(bid, 3.0)
    b = prj.building(bid)
    assert b.roof_z == pytest.approx(9.0) and not any(b.solid.roof_faces()[f] for f in range(len(b.solid.faces))
                                                      if b.solid.normal(f)[2] < 0.3)
    prj.line_round(bid, 7.0)  # the wall still reaches 7 m
    assert ds.apply_roof(prj, "roof_hip", bid).top_z > 10.0  # the roof goes on at the wall top, not at the line


def test_a_spire_split_by_a_line_is_still_roof():
    prj = Project(); prj.new_scene()
    bid = prj.add_building(box(0, 0, 6, 6), 20.0).id
    b = ds.apply_roof(prj, "roof_spire", bid, {"sides": 4})
    s0 = s = roofs.whole(b)  # the walls and the spire, a roof piece of its own on them
    f = s.face_at((3.0, 1.0, 23.33), s.normal(next(g for g in _steep(s) if s.normal(g)[1] < -0.5)))
    z = 0.5 * (s.vertices[s.faces[f][0], 2].min() + 30.0)  # halfway up the face (the spire stands on a 0.1 m foot)
    s = s.split_face(f, (1.5, 1.5, z), (4.5, 1.5, z))  # a line across a face of the spire, 5 m up
    roof = s.roof_faces()
    assert len(_steep(s)) == 5 and all(roof[g] for g in _steep(s)) and b.roof_z == pytest.approx(20.0)
    assert s.heights()[1] == pytest.approx(s0.heights()[1])  # the split leaves the eaves where they were


def test_a_round_window_recess_leaves_the_roof_height():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12, 8), 9.0)
    b = ds.place_in_wall(prj, "window_round", b.id, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0),
                         {"width": 2.5, "height": 2.5, "depth": 0.5})[0]
    assert b.roof_z == pytest.approx(9.0)


def test_a_spire_is_drawn_in_the_roof_colour():
    _poly, s = _spire_solid()
    b = Building(polygon=box(0, 0, 6, 6), base_z=0.0, roof_z=20.0, id=1, top_z=s.heights()[2], solid=s)
    bm = ol.extrude_buildings([b])
    high = bm.vertices[bm.faces].mean(axis=1)[:, 2] > 20.5
    assert high.any() and (bm.kinds[high] == ol.ROOF).all()


def test_windows_are_refused_on_a_spire_face():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 6, 6), 20.0)
    _poly, s = _spire_solid()
    prj._face_edit(b.id, lambda _s: s)
    f = _steep(s)[0]
    with pytest.raises(ValueError, match="not a roof"):
        ds.place_in_wall(prj, "window_casement", b.id, s.centroid(f), s.normal(f))


def test_the_3d_outline_export_lists_the_spire_as_roof():
    _poly, s = _spire_solid()
    b = Building(polygon=box(0, 0, 6, 6), base_z=0.0, roof_z=20.0, id=1, top_z=s.heights()[2], solid=s)
    assert len(exp.outline_3d_lines(b)["roof"]) == int(np.sum(s.roof_faces()))


def _spire_project():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 6, 6), 20.0)
    _poly, s = _spire_solid()
    prj._face_edit(b.id, lambda _s: s)
    return prj, b.id, s


def test_the_paint_bucket_paints_a_spire_as_roof():
    prj, bid, s = _spire_project()
    f = _steep(s)[0]
    assert prj.surface_kind_at(bid, s.centroid(f), s.normal(f)) == "roof"
    assert prj.surface_kind_at(bid, (3.0, 0.0, 10.0), (0.0, -1.0, 0.0)) == "walls"
    assert prj.surface_kind_at(bid, (3.0, 3.0, 0.0), (0.0, 0.0, -1.0)) == "floor"


def test_a_map_photo_on_a_spire_is_laid_from_above_and_slate_is_not():
    prj, bid, _s = _spire_project()
    img = np.full((8, 8, 3), 120, np.uint8)
    for name, from_above in (("Satellite photo", True), ("Slate", False)):
        prj.building_textures[bid] = {"roof": SurfaceTexture(img, 6.0, 6.0, name)}
        obj = next(o for o in prj.model_objects() if o.name == f"roof_{name}")
        high = obj.vertices[:, 2] > 20.5
        plan = np.allclose(obj.uv[high], obj.vertices[high, :2] / 6.0)
        assert plan == from_above, name
