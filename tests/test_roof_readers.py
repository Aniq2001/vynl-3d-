"""What else reads a building's shape sees its roof piece too (roofs.py): crosses snap to its ridge, the 3D DXF
outline, component hashes and bounds, shared presets (the roof joined back on) and the shared picture."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import design_church as dc
from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import roofs
from postterra_sketchmapper.export import outline_3d_lines
from postterra_sketchmapper.groups import ComponentDef, content_signature
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def _house():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    return prj, prj.set_roof(b.id, RoofSpec("gable"))


def test_cross_snaps_to_the_roof_pieces_ridge():
    prj, b = _house()
    a = math.radians(30.0)
    n = np.array([0.0, -math.sin(a), math.cos(a)])  # the south slope
    z = 6.0 + 1.5 * math.tan(a) + roofs.THICKNESS / math.cos(a)
    on = dc.snap_to_ridge(prj, sorted(dc.ON_RIDGE)[0], {"bid": b.id, "pos": np.array([5.0, 1.5, z]), "normal": n})
    assert on is not None and on[2] == pytest.approx(b.roof.top(), abs=1e-6) and on[1] == pytest.approx(3.0)


def test_3d_dxf_outline_includes_the_roof():
    _prj, b = _house()
    lines = outline_3d_lines(b)
    pts = [p for ring in lines["roof"] + lines["base"] for p in ring] + [p for e in lines["edges"] for p in e]
    assert max(p[2] for p in pts) == pytest.approx(b.roof.top())


def test_group_hash_changes_with_the_roof():
    prj, b = _house()
    before = content_signature({"buildings": [b]})
    nb = prj.change_roof(b.id, overhang=0.8)  # longer eaves; the ridge and the building's height stay
    assert nb.top_z == pytest.approx(b.top_z) and content_signature({"buildings": [nb]}) != before


def test_group_bounds_take_in_the_roof():
    prj, b = _house()
    pts = prj._items_points({b.id}, set())
    assert pts[:, 2].max() == pytest.approx(b.roof.top()) and pts[:, 0].min() < 0.0  # its eaves overhang


def test_preset_building_arrives_joined():
    _prj, b = _house()
    walls_volume = 10 * 6 * 6.0
    d = ComponentDef(name="house", content={"buildings": [b]})
    (out,) = pu._fitted([d], 256)
    (pb,) = out.content["buildings"]
    assert pb.roof is None and pb.solid is not None and pb.solid.is_closed()
    assert pb.solid.volume() == pytest.approx(walls_volume + b.roof.solid.volume(), rel=1e-9)


def test_shared_triangles_include_the_roof():
    from postterra_sketchmapper.ui.communitytools import building_triangles

    prj, b = _house()
    walls = len(roofs.Solid.from_prism(b.polygon, b.base_z, b.roof_z).triangles()[1])
    roof = len(b.roof.solid.triangles()[1])
    tris, cols = building_triangles(prj, b)
    assert len(tris) == walls + roof and len(cols) == len(tris)


def test_a_dimension_on_the_roof_belongs_to_the_building():
    from postterra_sketchmapper import dimensions as dims

    prj, b = _house()
    a = math.radians(30.0)
    z = 6.0 + 1.5 * math.tan(a) + roofs.THICKNESS / math.cos(a)  # on the south slope, 1.5 m up from the eaves
    assert dims.owner_of(prj, (2.0, 1.5, z), (8.0, 1.5, z)) == ["b", b.id]
