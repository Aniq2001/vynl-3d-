"""Map formats: where the design is on Earth, and KMZ / File Geodatabase / Scene Layer Package / SketchUp files."""
import gzip
import json
import struct
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from shapely.geometry import Polygon, box

pyproj = pytest.importorskip("pyproj")

from postterra_sketchmapper import features, gis_export, skp, slpk  # noqa: E402
from postterra_sketchmapper.export import SceneObject  # noqa: E402
from postterra_sketchmapper.geo import GeoFrame, Location, LocationError, check_epsg, utm_epsg  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402

KML = "{http://www.opengis.net/kml/2.2}"


@pytest.fixture
def design():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 20, 12), 10.0)
    prj.add_building(Polygon([(30, 0), (50, 0), (50, 20), (40, 20), (40, 10), (30, 10)]), 6.0)
    prj.add_building(box(0, 30, 40, 60).difference(box(10, 40, 30, 50)), 14.0)  # a courtyard
    prj.set_location(lat=51.5079, lon=-0.0877, elevation=12.0)
    return prj


# ---------------------------------------------------------------- location
def test_a_location_is_a_coordinate_system_or_a_latitude_and_longitude():
    assert not Location().is_set and Location().to_dict() is None
    for loc in (Location(epsg=32633), Location(lat=51.5, lon=-0.1, elevation=12.0)):
        assert Location.from_dict(loc.to_dict()) == loc
    assert "EPSG:32633" in Location(epsg=32633).describe()


def test_only_projected_systems_in_metres_are_accepted():
    assert check_epsg("EPSG:32633") == 32633 and check_epsg(27700) == 27700
    for bad in (4326, "hello", 999999):
        with pytest.raises(LocationError):
            check_epsg(bad)
    with pytest.raises(LocationError):
        Project().set_location(lat=95, lon=0)


def test_the_origin_lands_on_the_latitude_and_longitude_with_x_east_and_y_north():
    frame = GeoFrame(Location(lat=51.5, lon=-0.1, elevation=12.0), ground_z=0.0)
    o, east, north = frame.lonlat([[0, 0, 0], [100, 0, 0], [0, 100, 5]])
    assert o == pytest.approx([-0.1, 51.5, 12.0])
    assert east[0] - o[0] == pytest.approx(100 / (111320 * np.cos(np.radians(51.5))), rel=0.01)
    assert north[1] - o[1] == pytest.approx(100 / 111250, rel=0.01) and north[2] == pytest.approx(17.0)
    assert frame.epsg == utm_epsg(51.5, -0.1) == 32630 and frame.north_azimuth((0, 0)) == pytest.approx(0, abs=1e-6)


def test_real_world_coordinates_go_through_their_coordinate_system():
    frame = GeoFrame(Location(epsg=32633), offset=(500000.0, 5000000.0, 100.0))
    p = frame.projected([[10, 20, 3]])[0]
    assert p == pytest.approx([500010, 5000020, 103])
    lon, lat, h = frame.lonlat([[0, 0, 0]])[0]
    assert lon == pytest.approx(15.0, abs=1e-6) and 45.1 < lat < 45.2 and h == pytest.approx(100.0)
    off_meridian = GeoFrame(Location(epsg=32633), offset=(300000.0, 5000000.0, 0.0))
    assert abs(off_meridian.north_azimuth((0, 0))) > 1.0  # grid north is not true north away from 15°E


def test_without_a_location_map_exports_say_what_to_do(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 10), 5.0)
    with pytest.raises(LocationError, match="Location"):
        prj.export_map(tmp_path / "x.kmz")


def test_a_las_file_that_names_its_system_places_the_design(tmp_path):
    laspy = pytest.importorskip("laspy")
    from postterra_sketchmapper.loaders import load_las

    header = laspy.LasHeader(point_format=3, version="1.4")
    header.add_crs(pyproj.CRS.from_epsg(32633))
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.array([500000.0, 500010.0]), np.array([5000000.0, 5000010.0]), np.array([1.0, 2.0])
    las.write(str(tmp_path / "scan.las"))
    pc = load_las(tmp_path / "scan.las")
    assert pc.epsg == 32633
    prj = Project()
    prj.set_data(pc, tmp_path / "scan.las")
    assert prj.location == Location(epsg=32633)


def test_the_location_is_saved_with_the_project(design, tmp_path):
    design.save(tmp_path / "d.ptsm")
    assert Project.open(tmp_path / "d.ptsm").location == design.location


# ---------------------------------------------------------------- KMZ
def test_kmz_holds_a_placed_collada_model_and_the_footprints(design, tmp_path):
    design.export_map(tmp_path / "d.kmz")
    with zipfile.ZipFile(tmp_path / "d.kmz") as z:
        names = z.namelist()
        doc = ET.fromstring(z.read("doc.kml"))
        dae = z.read("models/model.dae")
    assert names[0] == "doc.kml" and "models/model.dae" in names
    loc = doc.find(f".//{KML}Model/{KML}Location")
    lon, lat = float(loc.find(f"{KML}longitude").text), float(loc.find(f"{KML}latitude").text)
    assert lon == pytest.approx(-0.0877, abs=0.001) and lat == pytest.approx(51.5079, abs=0.001)
    assert len(doc.findall(f".//{KML}Folder/{KML}Placemark")) == 3
    assert len(doc.findall(f".//{KML}innerBoundaryIs")) == 1  # the courtyard
    assert b"<up_axis>Y_UP</up_axis>" in dae


# ---------------------------------------------------------------- File Geodatabase
def test_gdb_has_footprints_3d_buildings_and_outlines_in_utm(design, tmp_path):
    pyogrio = pytest.importorskip("pyogrio")
    layers = design.export_map(tmp_path / "d.gdb")
    assert layers == ["Footprints", "Buildings3D", "Outlines3D"]
    # pyogrio cannot open MultiPatch layers for reading (ArcGIS can), so read the other two and count the tables
    info = pyogrio.read_info(tmp_path / "d.gdb", layer="Footprints")
    assert info["features"] == 3 and "32630" in info["crs"] and info["geometry_type"] in ("Polygon Z",
                                                                                         "MultiPolygon Z")
    assert set(info["fields"]) >= {"Name", "Height", "BaseZ", "RoofZ", "Area", "Layer"}
    outlines = pyogrio.read_info(tmp_path / "d.gdb", layer="Outlines3D")
    assert outlines["features"] == 3 and outlines["geometry_type"] == "MultiLineString Z"
    tables = sorted((tmp_path / "d.gdb").glob("a*.gdbtable"))
    assert len(tables) >= 3 + 3  # the system tables and the three layers
    with pytest.raises(FileExistsError):
        design.export_map(tmp_path / "d.gdb")
    assert design.export_map(tmp_path / "d.gdb", overwrite=True) == layers
    (tmp_path / "mine.gdb").mkdir()
    (tmp_path / "mine.gdb" / "notes.txt").write_text("not a geodatabase")
    with pytest.raises(ValueError):
        design.export_map(tmp_path / "mine.gdb", overwrite=True)
    assert (tmp_path / "mine.gdb" / "notes.txt").exists()  # nothing of the user's is deleted


def test_multipatch_geometry_is_a_collection_of_one_polyhedral_surface():
    tris = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 1, 0], [0, 0, 1]]], float)
    wkb = gis_export.multipatch_wkb(tris)
    assert struct.unpack("<BII", wkb[:9]) == (1, 1007, 1)
    assert struct.unpack("<BII", wkb[9:18]) == (1, 1015, 2)
    assert len(wkb) == 18 + 2 * (9 + 4 + 4 * 24)


# ---------------------------------------------------------------- Scene Layer Package
def _slpk(path):
    z = zipfile.ZipFile(path)
    read = lambda name: gzip.decompress(z.read(name)) if name.endswith(".gz") else z.read(name)  # noqa: E731
    return z, read


def test_slpk_is_a_stored_zip_with_a_layer_a_node_page_and_geometry(design, tmp_path):
    img = np.zeros((8, 16, 4), np.uint8)
    img[..., 3] = 255
    img[:, :4, 3] = 0
    sign = SceneObject("Sign", np.array([[2, -0.05, 2], [8, -0.05, 2], [8, -0.05, 5]], float), np.array([[0, 1, 2]]),
                       uv=np.array([[0, 0], [1, 0], [1, 1]], float), image=img)
    objs = design.scene_objects() + [sign]
    n = slpk.export_slpk(objs, design.geo_frame(), tmp_path / "d.slpk", "Test")
    z, read = _slpk(tmp_path / "d.slpk")
    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    meta = json.loads(read("metadata.json"))
    layer = json.loads(read("3dSceneLayer.json.gz"))
    nodes = json.loads(read("nodepages/0.json.gz"))["nodes"]
    assert meta["nodeCount"] == n == len(nodes) == len(objs) + 1 and layer["layerType"] == "3DObject"
    assert layer["spatialReference"]["wkid"] == 4326 and nodes[0]["children"] == list(range(1, n))
    last = nodes[-1]
    buf = read(f"nodes/{last['index']}/geometries/0.bin.gz")
    count, features = struct.unpack("<II", buf[:8])
    assert count == last["mesh"]["geometry"]["vertexCount"] == 3 and features == 1
    pos = np.frombuffer(buf[8:8 + count * 12], "<f4").reshape(-1, 3) + np.array(last["obb"]["center"])
    assert pos[:, :2] == pytest.approx(design.geo_frame().lonlat(sign.vertices)[:, :2], abs=1e-6)
    assert f"nodes/{last['index']}/textures/0.png" in z.namelist()  # see-through: PNG
    q = np.array(last["obb"]["quaternion"])
    assert np.linalg.norm(q) == pytest.approx(1.0)


# ---------------------------------------------------------------- SketchUp
def test_without_the_sketchup_sdk_skp_files_explain_how_to_set_it_up(monkeypatch, tmp_path):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "skp_open", False)  # the old path: the SDK is required
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)
    ready, message = skp.status()
    assert not ready and "SketchUp C SDK" in message and skp.SDK_PAGE in message
    with pytest.raises(skp.SketchUpUnavailable):
        skp.load_skp(tmp_path / "x.skp")


def test_edges_between_flat_neighbouring_triangles_are_soft():
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 2]])
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 1]], float)
    tri = v[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    soft = skp.soft_edges(faces, normals)
    assert soft[0, 2] and soft[1, 0]  # the diagonal of the square
    assert not soft[0, 1] and not soft[2].any()  # the fold up to the third triangle stays a hard edge


@pytest.mark.skipif(not skp.status()[0], reason="needs the SketchUp SDK")
def test_skp_round_trip(design, tmp_path):
    objs = design.scene_objects()
    design.export_3d(tmp_path / "d.skp")
    m = design.import_model(tmp_path / "d.skp")
    lo, hi = m.bounds()
    assert hi[2] - lo[2] == pytest.approx(14.0, abs=1e-3) and m.triangles >= sum(len(o.faces) for o in objs) // 2
