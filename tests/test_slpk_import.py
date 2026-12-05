"""Reading Esri Scene Layer Packages (.slpk): only the most detailed level of the mesh, with its pictures, at its
real place. Packages are made here: our own export, or written by hand like ArcGIS's integrated meshes."""
import gzip
import json
import struct
import zipfile

import numpy as np
import pytest
from PIL import Image

from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, _translation
from postterra_sketchmapper.slpk_import import read_slpk


SCHEMA = {"geometryType": "triangles",
          "header": [{"property": "vertexCount", "type": "UInt32"}, {"property": "featureCount", "type": "UInt32"}],
          "topology": "PerAttributeArray", "ordering": ["position", "normal", "uv0", "color"],
          "vertexAttributes": {"position": {"valueType": "Float32", "valuesPerElement": 3},
                               "normal": {"valueType": "Float32", "valuesPerElement": 3},
                               "uv0": {"valueType": "Float32", "valuesPerElement": 2},
                               "color": {"valueType": "UInt8", "valuesPerElement": 4}},
          "featureAttributeOrder": ["id", "faceRange"],
          "featureAttributes": {"id": {"valueType": "UInt64", "valuesPerElement": 1},
                                "faceRange": {"valueType": "UInt32", "valuesPerElement": 2}}}
CENTRE = (110.35, 1.55, 20.0)



def _georeferenced_project(offset=(450000.0, 170000.0, 10.0), textured=False):
    """EPSG 32649 at *offset*: two buildings and one model."""
    prj = Project()
    prj.new_scene()
    prj.set_location(epsg=32649)
    prj.offset = np.array(offset, float)
    prj.add_building(box(0, 0, 10, 6), 5.0, base_z=0.0)
    prj.add_building(box(20, 0, 30, 8), 9.0, base_z=0.0)
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 3]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    prj.models.append(ModelObject(id=prj._next_model_id(), name="Tree", parts=[MeshPart(vertices=v, faces=f)],
                                  matrix=_translation(40.0, 5.0, 0.0)))
    prj.build_3d()
    if textured:
        img = np.zeros((8, 8, 3), np.uint8)
        img[..., 0] = 200
        prj.set_surface_texture("walls", img, tile_w=2.0)
    return prj

def _gz_json(obj):
    return gzip.compress(json.dumps(obj).encode())


def _geometry(ntri, dx=0.0, region=None, uv_shift=0.0):
    """*ntri* triangles in a row, as offsets (degrees, degrees, metres) from CENTRE; with *region* (u0, v0, u1, v1
    as UInt16) every vertex also carries that atlas region, after its colour (the I3S 1.7 order)."""
    n = ntri * 3
    pos = np.zeros((n, 3), np.float32)
    for i in range(ntri):
        x = dx + i * 1e-5
        pos[3 * i: 3 * i + 3] = [(x, 0, 0), (x + 1e-5, 0, 0), (x, 1e-5, 0)]
    nrm = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    uv = np.tile(np.array([[0, 1], [1, 1], [0, 0]], np.float32), (ntri, 1)) + np.float32(uv_shift)  # v from the top
    col = np.tile(np.array([200, 100, 50, 255], np.uint8), (n, 1))
    reg = b"" if region is None else np.tile(np.array(region, np.uint16), (n, 1)).astype("<u2").tobytes()
    return gzip.compress(struct.pack("<II", n, 1) + pos.tobytes() + nrm.tobytes() + uv.tobytes() + col.tobytes()
                         + reg + struct.pack("<Q", 1) + struct.pack("<II", 0, ntri - 1))


def _jpg(colour=(0, 160, 0)):
    import io
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), colour).save(buf, "JPEG")
    return buf.getvalue()


def _layer(layer_type="IntegratedMesh", schema=True, buffers=None, wkid=4326):
    lay = {"layerType": layer_type, "spatialReference": {"wkid": wkid},
           "store": {"version": "1.7", "profile": "meshpyramids"},
           "geometryDefinitions": [{"geometryBuffers": buffers or [{"offset": 8}]}]}
    if schema:
        lay["store"]["defaultGeometrySchema"] = SCHEMA
    return lay


def _obb():
    return {"center": list(CENTRE), "halfSize": [5, 5, 5], "quaternion": [0, 0, 0, 1]}


def _make_integrated_mesh_slpk(tmp_path, coarse_tris=2, leaf_tris=(8, 8), old_tree=False, texture=_jpg(),
                               texture_name="0.jpg", region=None, uv_shift=0.0, **layer):
    """A root node (the coarse level) whose children are the detailed leaves, each with a picture."""
    path = tmp_path / ("old.slpk" if old_tree else "mesh.slpk")
    entries = {"metadata.json": json.dumps({"I3SVersion": "1.7"}).encode(),
               "3dSceneLayer.json.gz": _gz_json(_layer(**layer))}
    sizes = [coarse_tris, *leaf_tris]
    for i, ntri in enumerate(sizes):
        entries[f"nodes/{i}/geometries/0.bin.gz"] = _geometry(ntri, dx=i * 1e-3, region=region,
                                                                  uv_shift=uv_shift)
        if texture is not None:
            entries[f"nodes/{i}/textures/{texture_name}"] = texture
    kids = list(range(1, len(sizes)))
    if old_tree:
        for i in range(len(sizes)):
            doc = {"id": str(i), "mbs": [*CENTRE, 10], "geometryData": [{"href": "./geometries/0"}],
                   "textureData": [{"href": "./textures/0"}],
                   "children": [{"id": str(k), "href": f"../{k}"} for k in kids] if i == 0 else []}
            entries[f"nodes/{'root' if i == 0 else i}/3dNodeIndexDocument.json.gz"] = _gz_json(doc)
            if i == 0:  # the root's resources live under "root" in this layout
                for name in list(entries):
                    if name.startswith("nodes/0/"):
                        entries[name.replace("nodes/0/", "nodes/root/")] = entries.pop(name)
    else:
        nodes = [{"index": i, "obb": _obb(), "children": kids if i == 0 else [],
                  "mesh": {"geometry": {"definition": 0, "resource": i}, "material": {"definition": 0, "resource": i}}}
                 for i in range(len(sizes))]
        entries["nodepages/0.json.gz"] = _gz_json({"nodes": nodes})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return path


def test_our_own_slpk_comes_back_with_its_texture(tmp_path):
    prj = _georeferenced_project(textured=True)
    prj.export_map(tmp_path / "x.slpk")
    d = read_slpk(tmp_path / "x.slpk")
    assert d.wkid == 4326 and any(p.image is not None for p in d.parts)
    assert sum(len(p.faces) for p in d.parts) == sum(len(o.faces) for o in prj.scene_objects() if len(o.faces))
    allv = np.vstack([p.vertices for p in d.parts])
    real = prj.geo_frame().lonlat(np.vstack([o.vertices for o in prj.scene_objects()]))
    assert np.allclose(allv.min(0)[:2], real.min(0)[:2], atol=1e-6) and np.allclose(allv.max(0)[:2], real.max(0)[:2],
                                                                                      atol=1e-6)


def test_only_the_most_detailed_level_is_read(tmp_path):
    d = read_slpk(_make_integrated_mesh_slpk(tmp_path, coarse_tris=2, leaf_tris=[8, 8]))
    assert sum(len(p.faces) for p in d.parts) == 16 and len(d.parts) == 2
    p = d.parts[0]
    assert p.image is not None and p.image[0, 0, 1] > 120  # the green picture
    assert np.allclose(p.vertices[0], [CENTRE[0] + 1e-3, CENTRE[1], CENTRE[2]], atol=1e-7)  # centre + offset
    assert p.uv[0] == pytest.approx((0.0, 0.0)) and p.uv[2] == pytest.approx((0.0, 1.0))  # v turned to count up


def test_the_older_node_tree_is_read_too(tmp_path):
    d = read_slpk(_make_integrated_mesh_slpk(tmp_path, coarse_tris=2, leaf_tris=[8, 5], old_tree=True))
    assert sorted(len(p.faces) for p in d.parts) == [5, 8]


def test_a_draco_only_package_says_what_it_needs(tmp_path):
    path = _make_integrated_mesh_slpk(tmp_path, schema=False,
                                      buffers=[{"compressedAttributes": {"encoding": "draco",
                                                                         "attributes": ["position", "uv0"]}}])
    with pytest.raises(ValueError, match="Draco"):
        read_slpk(path)


def test_dds_only_pictures_come_in_without_one(tmp_path):
    d = read_slpk(_make_integrated_mesh_slpk(tmp_path, texture=b"DDS " + b"\0" * 124, texture_name="0.bin.dds"))
    assert all(p.image is None for p in d.parts) and "DDS" in " ".join(d.notes)
    assert d.parts[0].color == (200, 100, 50)  # the vertex colour instead


def test_a_point_cloud_package_says_so(tmp_path):
    path = _make_integrated_mesh_slpk(tmp_path, layer_type="PointCloud")
    with pytest.raises(ValueError, match="point cloud"):
        read_slpk(path)


def test_an_slpk_lands_at_its_place_in_a_new_design(tmp_path):
    new = Project()
    r = new.import_geo(_make_integrated_mesh_slpk(tmp_path))
    assert len(r.models) == 1 and new.location.lat == pytest.approx(CENTRE[1], abs=1e-3)
    lo, hi = new.models[0].bounds()
    assert lo[2] == pytest.approx(new.ground_z(), abs=1e-6)  # its lowest point on the ground
    span_deg = (2e-3 + 8e-5) - 1e-3  # from the first leaf's left edge to the second leaf's right edge
    assert hi[0] - lo[0] == pytest.approx(span_deg * 111320 * np.cos(np.radians(1.55)), rel=0.02)


ATLAS_BUFFER = {"offset": 8, "position": {"type": "Float32", "component": 3},
                "normal": {"type": "Float32", "component": 3}, "uv0": {"type": "Float32", "component": 2},
                "color": {"type": "UInt8", "component": 4}, "uvRegion": {"type": "UInt16", "component": 4},
                "featureId": {"type": "UInt64", "component": 1, "binding": "per-feature"},
                "faceRange": {"type": "UInt32", "component": 2, "binding": "per-feature"}}


@pytest.mark.parametrize("uv_shift", [0.0, 2.0])
def test_atlas_regions_put_the_uv_in_their_part_of_the_picture(tmp_path, uv_shift):
    # the left half of the picture (u 0..0.5, all of v); a repeat (uv + 2) lands in the same place
    d = read_slpk(_make_integrated_mesh_slpk(tmp_path, schema=False, buffers=[ATLAS_BUFFER],
                                             region=(0, 0, 32768, 65535), uv_shift=uv_shift))
    p = d.parts[0]
    assert p.uv[0] == pytest.approx((0.0, 0.0), abs=1e-3) and p.uv[1] == pytest.approx((0.5, 0.0), abs=1e-3)
    assert p.uv[2] == pytest.approx((0.0, 1.0), abs=1e-3)
    assert np.allclose(p.vertices[0], [CENTRE[0] + 1e-3, CENTRE[1], CENTRE[2]], atol=1e-7)  # the layout's order


def test_a_package_too_big_comes_in_at_a_coarser_level(tmp_path, monkeypatch):
    from postterra_sketchmapper import slpk_import

    monkeypatch.setattr(slpk_import, "MAX_TRIANGLES", 10)
    d = read_slpk(_make_integrated_mesh_slpk(tmp_path, coarse_tris=2, leaf_tris=[8, 8]))
    assert sum(len(p.faces) for p in d.parts) == 2 and "coarser" in " ".join(d.notes)


def test_a_package_in_an_unknown_coordinate_system_says_so_and_changes_nothing(tmp_path):
    new = Project()
    with pytest.raises(ValueError, match="coordinate system"):
        new.import_geo(_make_integrated_mesh_slpk(tmp_path, wkid=999999))
    assert not new.models and not new.location.is_set and not new.can_undo
