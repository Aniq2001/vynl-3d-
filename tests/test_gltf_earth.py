"""glTF in Earth-centred coordinates (CESIUM_RTC, or EPSG:4978 node translations as 3D Tiles 1.1 writes them): turned
to stand up and put at its place on the map (loaders.load_mesh + geodetect)."""
import base64
import json
import struct

import numpy as np
import pytest
from shapely.geometry import box

pyproj = pytest.importorskip("pyproj")
pytest.importorskip("trimesh")

from postterra_sketchmapper import geodetect  # noqa: E402
from postterra_sketchmapper.geo import GeoFrame  # noqa: E402
from postterra_sketchmapper.loaders import load_mesh  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402

LAT, LON = 1.5577, 110.3466  # Kuching waterfront
FACES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]


def earth_box(path, lat=LAT, lon=LON, h=40.0, size=(20.0, 12.0, 8.0), how="rtc"):
    """A box standing on the ground at (lat, lon), *h* m above the ellipsoid, its sides east / north, written as
    Cesium writes it: Earth-centred offsets from a centre, stored Y up. *how*: "rtc" (CESIUM_RTC), "node" (the
    centre as the node's translation) or "local" (an ordinary model around 0, 0, 0)."""
    sx, sy, sz = size
    enu = np.array([(x, y, z) for z in (0, sz) for y in (0, sy) for x in (0, sx)], float)  # from the SW foot
    centre = np.array(pyproj.Transformer.from_crs(4979, 4978, always_xy=True).transform(lon, lat, h))
    d = enu @ geodetect._enu_rotation(lat, lon) if how != "local" else enu  # east / north / up -> Earth axes
    pos = np.column_stack([d[:, 0], d[:, 2], -d[:, 1]]).astype("<f4")  # glTF is Y up
    idx = np.array(FACES, "<u2").ravel()
    blob = pos.tobytes() + idx.tobytes()
    node = {"mesh": 0}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [node],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                          "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
                         {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96},
                           {"buffer": 0, "byteOffset": 96, "byteLength": 72}],
           "buffers": [{"byteLength": len(blob)}]}
    if how == "rtc":
        doc["extensionsUsed"] = ["CESIUM_RTC"]
        doc["extensions"] = {"CESIUM_RTC": {"center": centre.tolist()}}
    elif how == "node":
        node["translation"] = [centre[0], centre[2], -centre[1]]
    if str(path).endswith(".glb"):
        js = json.dumps(doc).encode()
        js += b" " * (-len(js) % 4)
        body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    else:
        doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
        path.write_text(json.dumps(doc))
    return path


def lonlat_at(lat, lon, east, north):
    return pyproj.Proj(proj="aeqd", lat_0=lat, lon_0=lon, datum="WGS84")(east, north, inverse=True)


def corner(prj, model, frame=None):
    """Longitude, latitude and height of the model's south-west foot."""
    v = np.vstack([p for _n, p, *_r in model.world_parts()])
    i = int(np.argmin(v[:, 0] + v[:, 1] + v[:, 2] * 100))
    return (frame or prj.geo_frame()).lonlat([v[i]])[0], v


# ---------------------------------------------------------------- reading
@pytest.mark.parametrize("name, how", [("rtc.gltf", "rtc"), ("rtc.glb", "rtc"), ("tiles11.glb", "node")])
def test_an_earth_centred_gltf_is_turned_to_stand_up_and_knows_its_place(tmp_path, name, how):
    m = load_mesh(earth_box(tmp_path / name, how=how))
    v = np.vstack([p.vertices for p in m.parts]) + m.offset
    assert v.max(axis=0) - v.min(axis=0) == pytest.approx([20.0, 12.0, 8.0], abs=1e-3)  # upright, sides E / N
    lon, lat = lonlat_at(LAT, LON, 10.0, 6.0)  # its (0, 0, 0) is the box's middle
    assert (m.earth["lat"], m.earth["lon"]) == pytest.approx((lat, lon), abs=1e-9)
    assert m.earth["h"] == pytest.approx(44.0, abs=1e-3)
    assert m.earth["how"] == ("its CESIUM_RTC centre" if how == "rtc" else "its Earth-centred coordinates")
    assert geodetect.rtc_centre(tmp_path / name) is not None or how == "node"


def test_an_ordinary_gltf_or_one_read_z_up_by_choice_is_left_as_it_is(tmp_path):
    assert load_mesh(earth_box(tmp_path / "chair.gltf", how="local")).earth is None
    assert load_mesh(earth_box(tmp_path / "rtc.gltf"), up_axis="z").earth is None  # the user's own choice
    path = earth_box(tmp_path / "odd.gltf")
    doc = json.loads(path.read_text())
    doc["extensions"]["CESIUM_RTC"]["center"] = [1.0, 2.0, 3.0]  # not on the Earth's surface
    path.write_text(json.dumps(doc))
    assert load_mesh(path).earth is None


# ---------------------------------------------------------------- placing
def test_an_earth_centred_model_places_an_empty_design(tmp_path):
    prj = Project()
    prj.new_scene()
    m = prj.import_model(earth_box(tmp_path / "tile.glb"))
    assert prj.location.lat is not None and prj.earth_dz == 0.0
    assert geodetect.ELLIPSOID_NOTE in prj.location_note and "CESIUM_RTC" in prj.location_note
    (lon, lat, h), v = corner(prj, m)
    assert (lon, lat) == pytest.approx((LON, LAT), abs=1e-8) and h == pytest.approx(40.0, abs=1e-3)
    assert v[:, 2].min() == pytest.approx(0.0, abs=1e-6)


def test_tiles_meet_in_a_placed_design_and_the_first_stands_on_its_ground(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(-40, -40, -20, -20), 6.0)
    prj.set_location(lat=1.5574, lon=110.3463, north=20.0, elevation=5.0)  # sea-level ground, turned by hand
    a = prj.import_model(earth_box(tmp_path / "a.glb", h=40.0))
    (lon, lat, _h), va = corner(prj, a)
    assert (lon, lat) == pytest.approx((LON, LAT), abs=1e-8) and va[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert "stands on the design's ground" in prj.location_note and prj.earth_dz == pytest.approx(-35.0, abs=1e-3)
    lon2, lat2 = lonlat_at(LAT, LON, 20.0, 0.0)
    b = prj.import_model(earth_box(tmp_path / "b.glb", lat=lat2, lon=lon2, h=43.0))  # the next tile, 3 m higher
    (lon, lat, _h), vb = corner(prj, b)
    assert (lon, lat) == pytest.approx((lon2, lat2), abs=1e-8) and vb[:, 2].min() == pytest.approx(3.0, abs=1e-3)
    assert "stands on" not in prj.location_note
    prj.set_location(lat=1.5574, lon=110.3463, north=20.0, elevation=8.0)  # the ground height corrected later
    c = prj.import_model(earth_box(tmp_path / "c.glb", h=40.0))
    assert corner(prj, c)[1][:, 2].min() == pytest.approx(0.0, abs=1e-3)  # still level with the first tile
    path = tmp_path / "site.ptsm"
    prj.save(path)
    assert Project.open(path).earth_dz == pytest.approx(prj.earth_dz)


def test_an_earth_centred_tile_goes_to_its_spot_in_a_scan_placed_by_its_coordinate_system(tmp_path):
    e, n = pyproj.Transformer.from_crs(4326, 32649, always_xy=True).transform(LON, LAT)
    prj = Project()
    prj.new_scene()
    prj.offset = np.array([round(e) - 30.0, round(n) - 30.0, 0.0])
    prj.add_building(box(0, 0, 10, 10), 6.0, base_z=0.0)
    prj.set_location(epsg=32649)
    m = prj.import_model(earth_box(tmp_path / "t.gltf"))
    (lon, lat, _h), _v = corner(prj, m)
    assert (lon, lat) == pytest.approx((LON, LAT), abs=1e-7)  # UTM's grid metres are 0.9997 true ones here: ~4 mm


def test_opening_an_earth_centred_mesh_as_the_scan_places_it(tmp_path):
    prj = Project()
    prj.load(earth_box(tmp_path / "mesh.glb", h=36.5))
    assert prj.location.lat is not None and prj.earth_dz == 0.0 and "CESIUM_RTC" in prj.location_note
    v = prj.data.combined()[0] + prj.offset
    i = int(np.argmin(v[:, 0] + v[:, 1] + v[:, 2] * 100))
    lon, lat, h = prj.geo_frame().lonlat([v[i] - prj.offset])[0]
    assert (lon, lat) == pytest.approx((LON, LAT), abs=1e-8) and h == pytest.approx(36.5, abs=1e-3)


def test_a_gltf_1_file_says_what_to_do(tmp_path):
    path = tmp_path / "old.gltf"  # 3D Tiles 1.0 era content: glTF 1.0 with CESIUM_RTC
    path.write_text(json.dumps({"asset": {"version": "1.0"}, "extensions": {"CESIUM_RTC": {"center": [0, 0, 6.4e6]}}}))
    prj = Project()
    prj.new_scene()
    with pytest.raises(ValueError, match="glTF 1.0, and only glTF 2.0 can be read: upgrade it first"):
        prj.import_model(path)
