import json

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import export
from postterra_sketchmapper.outlines import Building

OFFSET = np.array([500000.0, 4100000.0, 0.0])


def buildings():
    courtyard = box(0, 0, 30, 30).difference(box(10, 10, 20, 20))
    return [Building(box(0, 0, 10, 5), 1.0, 9.0, id=1), Building(courtyard, 2.0, 14.0, id=2)]


def textured_quad():
    v = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 1], [0, 0, 1]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    img = np.zeros((8, 16, 4), np.uint8)
    img[..., 0] = 255
    img[..., 3] = 200
    return export.SceneObject("sticker", v, f, uv=uv, image=img)


def coloured_box():
    m = trimesh.creation.box(extents=[4, 6, 10])
    m.apply_translation([0, 0, 5])
    return export.SceneObject("building", np.asarray(m.vertices), np.asarray(m.faces), color=(200, 180, 150))


def test_geojson_has_world_coordinates_heights_and_holes(tmp_path):
    p = tmp_path / "o.geojson"
    export.export_geojson(buildings(), p, offset=OFFSET)

    fc = json.loads(p.read_text())
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) == 2
    f0, f1 = fc["features"]
    xs = [c[0] for c in f0["geometry"]["coordinates"][0]]
    assert min(xs) == pytest.approx(500000.0) and max(xs) == pytest.approx(500010.0)
    assert f0["properties"]["height"] == pytest.approx(8.0)
    assert f0["properties"]["area"] == pytest.approx(50.0)
    assert len(f1["geometry"]["coordinates"]) == 2  # exterior + courtyard


def test_dxf_has_one_closed_polyline_per_ring(tmp_path):
    p = tmp_path / "o.dxf"
    export.export_dxf(buildings(), p, offset=OFFSET)

    text = p.read_text()
    lines = [s.strip() for s in text.splitlines()]
    assert lines.count("POLYLINE") == 3
    assert lines[-1] == "EOF"
    assert "500000.000" in text


def test_obj_export_writes_mesh_material_and_texture_in_y_up(tmp_path):
    p = tmp_path / "scene.obj"
    export.export_obj([coloured_box(), textured_quad()], p)

    assert (tmp_path / "scene.mtl").exists()
    mtl = (tmp_path / "scene.mtl").read_text()
    assert "map_Kd" in mtl
    tex = [f for f in tmp_path.iterdir() if f.suffix == ".png"]
    assert len(tex) == 1
    loaded = trimesh.load(p, force="mesh")
    assert loaded.bounds[1][1] == pytest.approx(10.0)  # Z-up height 10 -> Y in file


def test_glb_export_round_trips_with_textures(tmp_path):
    p = tmp_path / "scene.glb"
    export.export_glb([coloured_box(), textured_quad()], p)

    scene = trimesh.load(p)
    geoms = list(scene.geometry.values())
    assert len(geoms) == 2
    assert scene.bounds[1][1] == pytest.approx(10.0)
    textured = [g for g in geoms if g.visual.kind == "texture" and g.visual.uv is not None]
    assert len(textured) == 1


def _block_with_courtyard():
    from shapely.geometry import box

    from postterra_sketchmapper.outlines import Building

    return Building(polygon=box(0, 0, 20, 20).difference(box(5, 5, 15, 15)), base_z=2.0, roof_z=14.0, id=7, name="Hall")


def test_3d_outline_dxf_has_roof_base_and_corner_edges(tmp_path):
    from postterra_sketchmapper.export import export_dxf_3d

    path = tmp_path / "o3d.dxf"
    export_dxf_3d([_block_with_courtyard()], path, offset=(1000, 2000, 100))
    rows = path.read_text().splitlines()
    pairs = list(zip(rows[0::2], rows[1::2]))
    entities = [v for k, v in pairs if k == "0"]
    assert entities.count("POLYLINE") == 4  # roof + base, for the outside and the courtyard
    assert entities.count("LINE") == 8  # one edge per corner, 4 outside + 4 round the courtyard
    layers = [pairs[i + 1][1] for i, (k, v) in enumerate(pairs) if k == "0" and v in ("POLYLINE", "LINE")]
    assert layers.count("ROOF") == 2 and layers.count("BASE") == 2 and layers.count("EDGES") == 8
    zs = {float(v) for k, v in pairs if k in ("30", "31")} - {0.0}
    assert zs == {102.0, 114.0}  # real-world heights: base 2 + 100, roof 14 + 100
    xs = {float(v) for k, v in pairs if k in ("10", "11")} - {0.0}
    assert min(xs) == 1000.0 and max(xs) == 1020.0


def test_3d_outline_geojson_lines_go_from_roof_to_bottom(tmp_path):
    import json

    from postterra_sketchmapper.export import export_geojson_3d

    path = tmp_path / "o3d.geojson"
    export_geojson_3d([_block_with_courtyard()], path)
    feat = json.loads(path.read_text())["features"][0]
    parts = feat["geometry"]["coordinates"]
    assert feat["geometry"]["type"] == "MultiLineString" and len(parts) == 4 + 8
    edges = [p for p in parts if len(p) == 2]
    assert len(edges) == 8 and all(a[:2] == b[:2] and a[2] == 14.0 and b[2] == 2.0 for a, b in edges)
    assert feat["properties"]["height"] == 12.0 and feat["properties"]["name"] == "Hall"


def test_project_exports_3d_outlines(tmp_path):
    from shapely.geometry import box

    from postterra_sketchmapper.project import Project

    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8)
    prj.export_outlines(tmp_path / "a.dxf", three_d=True)
    prj.export_outlines(tmp_path / "a.geojson", three_d=True)
    assert "EDGES" in (tmp_path / "a.dxf").read_text()
    assert '"MultiLineString"' in (tmp_path / "a.geojson").read_text()
