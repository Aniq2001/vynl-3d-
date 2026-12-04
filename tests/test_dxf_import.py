"""DXF import: closed outlines in an AutoCAD drawing become buildings, on layers named after the drawing's layers."""
import math

import numpy as np
import pytest
from shapely.geometry import box

ezdxf = pytest.importorskip("ezdxf")

from postterra_sketchmapper import dxf_import  # noqa: E402
from postterra_sketchmapper.export import export_dxf, export_dxf_3d  # noqa: E402
from postterra_sketchmapper.outlines import Building  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402


def _rect(msp, x, y, w, h, layer="BLDG", **dxfattribs):
    return msp.add_lwpolyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], close=True,
                              dxfattribs={"layer": layer, **dxfattribs})


def _save(doc, tmp_path, name="plan.dxf"):
    path = tmp_path / name
    doc.saveas(path)
    return path


def _doc(units=6):
    doc = ezdxf.new("R2010")
    doc.units = units
    return doc


def test_a_closed_polyline_becomes_a_footprint_on_its_layer(tmp_path):
    doc = _doc()
    _rect(doc.modelspace(), 0, 0, 10, 8)
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert d.unit_scale == 1.0 and d.layers["BLDG"].shapes == 1
    [fp] = dxf_import.footprints(d)
    assert fp.layer == "BLDG" and fp.polygon.area == pytest.approx(80) and fp.base_z is None and fp.height is None


def test_the_drawing_units_are_read_from_the_file(tmp_path):
    doc = _doc(units=4)  # millimetres
    _rect(doc.modelspace(), 0, 0, 10000, 8000)
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert d.unit_scale == pytest.approx(0.001) and d.unit_name == "millimetres"
    [fp] = dxf_import.footprints(d, unit_scale=d.unit_scale)
    assert fp.polygon.area == pytest.approx(80)


def test_a_drawing_without_units_says_so(tmp_path):
    doc = _doc(units=0)
    _rect(doc.modelspace(), 0, 0, 10, 8)
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert d.unit_scale is None and d.unit_name is None


def test_separate_lines_that_close_a_shape_become_one_footprint(tmp_path):
    doc = _doc()
    msp = doc.modelspace()
    for a, b in (((0, 0), (12, 0)), ((12, 0), (12, 6)), ((12, 6), (0, 6)), ((0, 6), (0, 0))):
        msp.add_line(a, b, dxfattribs={"layer": "WALLS"})
    msp.add_line((50, 50), (60, 50), dxfattribs={"layer": "WALLS"})  # a stray line closes nothing
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert d.layers["WALLS"].lines == 5 and d.layers["WALLS"].shapes == 0
    [fp] = dxf_import.footprints(d)
    assert fp.layer == "WALLS" and fp.polygon.area == pytest.approx(72)


def test_an_outline_inside_another_is_a_courtyard(tmp_path):
    doc = _doc()
    msp = doc.modelspace()
    _rect(msp, 0, 0, 30, 30)
    _rect(msp, 10, 10, 10, 10)
    _rect(msp, 13, 13, 4, 4)  # an island inside the courtyard is a building again
    fps = dxf_import.footprints(dxf_import.read_dxf(_save(doc, tmp_path)))
    areas = sorted(round(fp.polygon.area) for fp in fps)
    assert areas == [16, 800]
    big = max(fps, key=lambda fp: fp.polygon.area)
    assert len(big.polygon.interiors) == 1


def test_thickness_gives_the_height_and_elevation_the_base(tmp_path):
    doc = _doc()
    _rect(doc.modelspace(), 0, 0, 10, 10, thickness=12.0, elevation=3.0)
    [fp] = dxf_import.footprints(dxf_import.read_dxf(_save(doc, tmp_path)))
    assert fp.height == pytest.approx(12.0) and fp.base_z == pytest.approx(3.0)


def test_small_shapes_are_left_out(tmp_path):
    doc = _doc()
    msp = doc.modelspace()
    _rect(msp, 0, 0, 10, 10)
    _rect(msp, 20, 0, 0.5, 0.5)  # 0.25 m², a symbol or a text box
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert len(dxf_import.footprints(d, min_area=1.0)) == 1
    assert len(dxf_import.footprints(d, min_area=0.1)) == 2


def test_circles_become_round_footprints(tmp_path):
    doc = _doc()
    doc.modelspace().add_circle((5, 5), 4, dxfattribs={"layer": "SILOS"})
    [fp] = dxf_import.footprints(dxf_import.read_dxf(_save(doc, tmp_path)))
    assert fp.polygon.area == pytest.approx(math.pi * 16, rel=0.01)


def test_blocks_are_placed_where_they_are_inserted_on_the_insert_layer(tmp_path):
    doc = _doc()
    house = doc.blocks.new("HOUSE")
    house.add_lwpolyline([(0, 0), (8, 0), (8, 6), (0, 6)], close=True, dxfattribs={"layer": "0"})
    msp = doc.modelspace()
    msp.add_blockref("HOUSE", (100, 0), dxfattribs={"layer": "HOUSES"})
    msp.add_blockref("HOUSE", (0, 100), dxfattribs={"layer": "HOUSES", "rotation": 90})
    fps = dxf_import.footprints(dxf_import.read_dxf(_save(doc, tmp_path)))
    assert len(fps) == 2 and {fp.layer for fp in fps} == {"HOUSES"}
    centres = sorted((round(fp.polygon.centroid.x), round(fp.polygon.centroid.y)) for fp in fps)
    assert centres == [(-3, 104), (104, 3)]


def test_layer_colour_and_visibility_come_from_the_drawing(tmp_path):
    doc = _doc()
    doc.layers.add("ROADS", color=1)
    off = doc.layers.add("OLD", color=3)
    off.off()
    _rect(doc.modelspace(), 0, 0, 10, 10, layer="ROADS")
    _rect(doc.modelspace(), 20, 0, 10, 10, layer="OLD")
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert d.layers["ROADS"].color == (255, 0, 0) and d.layers["ROADS"].visible
    assert not d.layers["OLD"].visible
    assert [fp.layer for fp in dxf_import.footprints(d)] == ["ROADS"]  # by default only layers that are on
    assert len(dxf_import.footprints(d, layers=["ROADS", "OLD"])) == 2


def test_the_apps_own_3d_outlines_come_back_as_the_same_buildings(tmp_path):
    b = Building(polygon=box(0, 0, 10, 20), base_z=2.0, roof_z=14.0, id=1)
    path = tmp_path / "outlines_3d.dxf"
    export_dxf_3d([b], path)
    d = dxf_import.read_dxf(path)
    [fp] = dxf_import.footprints(d, layers=["ROOF", "BASE"])
    assert fp.polygon.area == pytest.approx(200) and fp.base_z == pytest.approx(2.0)
    assert fp.height == pytest.approx(12.0)


def test_the_apps_own_footprints_come_back_at_their_base_height(tmp_path):
    b = Building(polygon=box(0, 0, 10, 20), base_z=5.0, roof_z=9.0, id=1)
    path = tmp_path / "footprints.dxf"
    export_dxf([b], path)
    [fp] = dxf_import.footprints(dxf_import.read_dxf(path))
    assert fp.polygon.area == pytest.approx(200) and fp.base_z == pytest.approx(5.0) and fp.height is None


def test_the_faces_of_a_3d_model_are_not_outlines(tmp_path):
    doc = _doc()
    msp = doc.modelspace()
    msp.add_3dface([(0, 0, 0), (10, 0, 0), (10, 10, 4), (0, 10, 4)], dxfattribs={"layer": "MESH"})
    msp.add_3dface([(0, 0, 0), (10, 0, 0), (10, 0, 6)], dxfattribs={"layer": "MESH"})
    d = dxf_import.read_dxf(_save(doc, tmp_path))
    assert dxf_import.footprints(d, layers=["MESH"]) == [] and d.layers["MESH"].shapes == 0


def test_a_file_that_is_not_a_drawing_is_reported(tmp_path):
    bad = tmp_path / "broken.dxf"
    bad.write_text("this is not a DXF file")
    with pytest.raises(ValueError, match="broken.dxf"):
        dxf_import.read_dxf(bad)


# ---------------------------------------------------------------------- into the project
def test_importing_adds_buildings_on_new_layers_in_one_undo_step(tmp_path):
    doc = _doc()
    doc.layers.add("BLDG", color=5)
    msp = doc.modelspace()
    _rect(msp, 0, 0, 10, 8)
    _rect(msp, 20, 0, 6, 6, layer="SHEDS", thickness=3.0)
    prj = Project()
    prj.new_scene()
    new = prj.import_dxf(_save(doc, tmp_path), height=7.5)
    assert len(new) == 2 and len(prj.buildings) == 2
    by_layer = {b.layer: b for b in new}
    assert by_layer["BLDG"].height == pytest.approx(7.5) and by_layer["SHEDS"].height == pytest.approx(3.0)
    assert prj.layer("BLDG").color == (0, 0, 255) and prj.layer("SHEDS") is not None
    assert prj.building_mesh is not None and len(prj.building_mesh.faces)
    prj.undo()
    assert prj.buildings == [] and prj.layer("BLDG") is None


def test_real_world_coordinates_are_kept_but_the_buildings_sit_near_the_origin(tmp_path):
    doc = _doc()
    _rect(doc.modelspace(), 500000, 4000000, 10, 8)
    path = _save(doc, tmp_path)
    prj = Project()
    prj.new_scene()
    [b] = prj.import_dxf(path)
    assert abs(b.polygon.centroid.x) < 100 and abs(b.polygon.centroid.y) < 100
    out = tmp_path / "back.dxf"
    prj.export_outlines(out)
    [fp] = dxf_import.footprints(dxf_import.read_dxf(out))
    x0, y0, x1, y1 = fp.polygon.bounds
    assert (x0, y0, x1, y1) == pytest.approx((500000, 4000000, 500010, 4000008))


def test_an_existing_layer_is_reused_whatever_its_case(tmp_path):
    doc = _doc()
    _rect(doc.modelspace(), 0, 0, 10, 8, layer="bldg")
    prj = Project()
    prj.new_scene()
    prj.add_layer("BLDG")
    [b] = prj.import_dxf(_save(doc, tmp_path))
    assert b.layer == "BLDG" and [lay.name for lay in prj.layers].count("BLDG") == 1


def test_nothing_to_import_says_why(tmp_path):
    doc = _doc()
    doc.modelspace().add_line((0, 0), (10, 0))
    prj = Project()
    prj.new_scene()
    with pytest.raises(ValueError, match="no closed outlines"):
        prj.import_dxf(_save(doc, tmp_path))
    assert prj.buildings == [] and not prj.can_undo


def test_the_chosen_unit_overrides_the_file(tmp_path):
    doc = _doc(units=0)
    _rect(doc.modelspace(), 0, 0, 1000, 800)  # drawn in centimetres, but the file doesn't say
    prj = Project()
    prj.new_scene()
    [b] = prj.import_dxf(_save(doc, tmp_path), unit_scale=0.01)
    assert b.polygon.area == pytest.approx(80)
    assert np.isfinite(b.base_z)
