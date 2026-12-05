"""Esri File Geodatabases in (gdb_import.py) and back out (gis_export.export_gdb): outlines become buildings, 3D
shapes (MultiPatch) models, each at its place on the map, with their pictures (gdb_textures.py); this app's own
geodatabase comes back as it went out."""
import io
import math
import shutil
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon, box

pyproj = pytest.importorskip("pyproj")
pyogrio = pytest.importorskip("pyogrio")

from postterra_sketchmapper import gdb_import, gdb_textures, gis_export  # noqa: E402
from postterra_sketchmapper.geo import GeoFrame  # noqa: E402
from postterra_sketchmapper.project import MODEL_GAP, Project  # noqa: E402

OBJ = """o tower
v -2 -2 0
v 2 -2 0
v 2 2 0
v -2 2 0
v 0 0 9
f 1 2 5
f 2 3 5
f 3 4 5
f 4 1 5
f 1 4 3
f 1 3 2
"""


def _design(tmp_path, epsg=True):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 20, 12), 10.0)
    prj.add_building(box(0, 30, 40, 60).difference(box(10, 40, 30, 50)), 14.0)  # a courtyard
    prj.add_layer("Shops")
    prj.set_current_layer("Shops")
    b = prj.add_building(Polygon([(30, 0), (50, 0), (50, 20), (40, 20), (40, 10), (30, 10)]), 6.0)
    prj.rename_building(b.id, "Corner shop")
    prj.set_current_layer("0")
    shed = prj.add_building(box(60, 0, 70, 8), 5.0)  # a shed roof: one roof edge pulled up
    prj.move_edge(shed.id, (60, 8, 5), (70, 8, 5), (0, 0, 2))
    (tmp_path / "tower.obj").write_text(OBJ)
    prj.import_model(tmp_path / "tower.obj", position=(90, 5, 0))
    if epsg:
        prj.offset = np.array([500000.0, 5000000.0, 35.0])
        prj.set_location(epsg=32633)
    else:
        prj.set_location(lat=51.5079, lon=-0.0877, elevation=12.0)
    return prj


def _real(prj, xy, z=0.0):
    """Real-world coordinates (the design's system) of the drawing's points."""
    xy = np.atleast_2d(np.asarray(xy, float))
    return prj.geo_frame().projected(np.column_stack([xy[:, :2], np.full(len(xy), float(z))]))


def _fresh():
    prj = Project()
    prj.new_scene()
    return prj


def _by_name(prj):
    return {b.name or f"#{b.id}": b for b in prj.buildings}


# ---------------------------------------------------------------- this app's own geodatabase
def test_the_apps_own_geodatabase_comes_back_as_the_same_buildings_layers_and_models(tmp_path):
    src = _design(tmp_path)
    layers = src.export_map(tmp_path / "d.gdb")
    assert layers == ["Footprints", "Buildings3D", "Outlines3D", "Models3D"]
    prj = _fresh()
    res = prj.import_gdb(tmp_path / "d.gdb")
    assert prj.location.epsg == 32633 and "Placed on the map from d.gdb" in prj.location_note
    # the plain blocks come back as buildings (their 3D copies left out); the shed roof as a 3D model
    assert len(res.buildings) == 3 and {b.name for b in res.buildings} >= {"Corner shop"}
    assert any("same buildings as the outlines" in n for n in res.notes)
    assert any("shaped roof" in n for n in res.notes)
    assert {lay.name for lay in prj.layers} >= {"0", "Shops"}
    shop = next(b for b in res.buildings if b.name == "Corner shop")
    assert shop.layer == "Shops"
    orig = {round(b.polygon.area, 3): b for b in src.buildings}
    for b in res.buildings:  # the same outline and heights in real-world coordinates
        o = orig[round(b.polygon.area, 3)]
        a = Polygon(_real(src, np.asarray(o.polygon.exterior.coords))[:, :2])
        c = Polygon(_real(prj, np.asarray(b.polygon.exterior.coords))[:, :2])
        assert a.symmetric_difference(c).area < 1e-4
        assert len(b.polygon.interiors) == len(o.polygon.interiors)
        assert _real(prj, [[0, 0]], b.base_z)[0, 2] == pytest.approx(_real(src, [[0, 0]], o.base_z)[0, 2], abs=1e-6)
        assert b.roof_z - b.base_z == pytest.approx(o.roof_z - o.base_z, abs=1e-6)
    names = sorted(m.name for m in res.models)
    assert len(res.models) == 2 and "tower" in names  # the imported model and the shed
    tower = next(m for m in res.models if m.name == "tower")
    assert tower.triangles == 6
    lo, hi = tower.bounds()
    slo, shi = src.models[0].bounds()
    assert _real(prj, [lo[:2]], lo[2])[0] == pytest.approx(_real(src, [slo[:2]], slo[2])[0], abs=1e-6)
    assert _real(prj, [hi[:2]], hi[2])[0] == pytest.approx(_real(src, [shi[:2]], shi[2])[0], abs=1e-6)
    # exported again, the footprints are where they were
    prj.export_map(tmp_path / "again.gdb")
    for gdb in ("d.gdb", "again.gdb"):
        assert pyogrio.read_info(tmp_path / gdb, layer="Footprints")["crs"] == "EPSG:32633"
    a = _footprint_rings(tmp_path / "d.gdb")
    b = _footprint_rings(tmp_path / "again.gdb")
    assert set(b) <= set(a) and len(a) == 4 and len(b) == 3  # the shed is a 3D model now: no footprint


def _footprint_rings(path):
    from pyogrio import raw

    geoms = raw.read(path, layer="Footprints")[2]
    out = []
    for g in geoms:
        sh = gdb_import.Shapes()
        gdb_import.read_wkb(bytes(g), sh)
        out.append(tuple(np.round(sh.polys[0][0], 3).ravel()))
    return out


def test_import_is_one_undo_step(tmp_path):
    _design(tmp_path).export_map(tmp_path / "d.gdb")
    prj = _fresh()
    prj.import_gdb(tmp_path / "d.gdb")
    assert prj.buildings and prj.models and prj.layer("Shops") is not None
    assert prj.undo()
    assert not prj.buildings and not prj.models and prj.layer("Shops") is None and not prj.can_undo
    assert prj.location.epsg == 32633  # the place stays, as after the other imports (Location isn't undone)
    assert prj.redo() and len(prj.buildings) == 3


def test_a_design_already_on_the_map_gets_the_file_where_it_says(tmp_path):
    src = _design(tmp_path, epsg=False)  # placed by latitude / longitude: the file is in UTM
    src.export_map(tmp_path / "d.gdb")
    prj = _fresh()
    prj.set_location(lat=51.5079, lon=-0.0877, elevation=12.0)
    res = prj.import_gdb(tmp_path / "d.gdb")
    assert "placed where the file says on the map" in prj.location_note
    want = {round(b.polygon.area): b for b in src.buildings}
    for b in res.buildings:
        o = want[round(b.polygon.area)]
        assert np.allclose(b.polygon.bounds, o.polygon.bounds, atol=2e-3)  # UTM and back
        assert b.base_z == pytest.approx(o.base_z, abs=1e-3) and b.roof_z == pytest.approx(o.roof_z, abs=1e-3)


def test_a_drawn_design_with_no_place_takes_the_files_and_its_things_go_beside(tmp_path):
    _design(tmp_path).export_map(tmp_path / "d.gdb")
    prj = _fresh()
    prj.add_building(box(-5, -5, 5, 5), 4.0)
    res = prj.import_gdb(tmp_path / "d.gdb")
    assert prj.location.epsg == 32633
    x0 = min([b.polygon.bounds[0] for b in res.buildings] + [m.bounds()[0][0] for m in res.models])
    assert x0 == pytest.approx(5 + MODEL_GAP, abs=1e-6)


def test_a_scan_in_real_coordinates_lines_up_or_keeps_its_numbers_when_far(tmp_path):
    _design(tmp_path).export_map(tmp_path / "d.gdb")
    near = _fresh()
    near.add_building(box(0, 0, 10, 10), 4.0)
    near.offset = np.array([500000.0, 5000000.0, 35.0])  # as a scan in real-world numbers sets it, no system named
    res = near.import_gdb(tmp_path / "d.gdb")
    assert near.location.epsg == 32633 and np.allclose(near.offset, [500000, 5000000, 35])
    assert any(np.allclose(b.polygon.bounds, (0, 0, 20, 12), atol=1e-6) for b in res.buildings)
    far = _fresh()
    far.add_building(box(0, 0, 10, 10), 4.0)
    far.offset = np.array([300000.0, 4000000.0, 0.0])
    res = far.import_gdb(tmp_path / "d.gdb")
    assert not far.location.is_set and np.allclose(far.offset, [300000, 4000000, 0])
    assert any("far from the scan" in n for n in res.notes)
    assert min(b.polygon.bounds[0] for b in res.buildings) >= 10 + MODEL_GAP - 1e-6


# ---------------------------------------------------------------- other programs' geodatabases
def _write(path, layer, geoms, gtype, fields, crs):
    from pyogrio import raw

    names = list(fields)
    data = [np.asarray(fields[n], dtype=object if isinstance(fields[n][0], str) else float) for n in names]
    raw.write(str(path), np.array(geoms, dtype=object), field_data=data, fields=names, layer=layer,
              driver="OpenFileGDB", geometry_type=gtype, crs=crs, append=Path(path).exists())


def _wkb_polygon(rings, z=None):
    def ring(r):
        r = np.asarray(r, float)
        if not np.allclose(r[0], r[-1]):
            r = np.vstack([r, r[:1]])
        if z is None:
            return struct.pack("<I", len(r)) + r[:, :2].astype("<f8").tobytes()
        return struct.pack("<I", len(r)) + np.column_stack([r[:, :2], np.full(len(r), z)]).astype("<f8").tobytes()
    code = 3 if z is None else 1003
    return struct.pack("<BII", 1, code, len(rings)) + b"".join(ring(r) for r in rings)


def _lonlat_square(lon, lat, size_m):
    dlat = size_m / 111320.0
    dlon = size_m / (111320.0 * math.cos(math.radians(lat)))
    return [(lon, lat), (lon + dlon, lat), (lon + dlon, lat + dlat), (lon, lat + dlat)]


def test_other_programs_outlines_in_degrees_with_heights_floors_names_and_what_is_left_out(tmp_path):
    gdb = tmp_path / "city.gdb"
    lon, lat = 110.3440, 1.5580  # Kuching
    squares = [_lonlat_square(lon + k * 0.0003, lat, 15.0) for k in range(3)]
    _write(gdb, "Bldgs", [_wkb_polygon([s]) for s in squares], "Polygon",
           {"BLDG_NAME": ["Shop A", "Shop B", "Shop C"], "HEIGHT": [12.5, float("nan"), float("nan")],
            "NUM_FLOORS": [float("nan"), 4.0, float("nan")]}, "EPSG:4326")
    line = struct.pack("<BII", 1, 2, 2) + np.array([[lon, lat], [lon + 0.001, lat]], "<f8").tobytes()
    _write(gdb, "Roads", [line], "LineString", {"NAME": ["Jalan"]}, "EPSG:4326")
    point = struct.pack("<BI", 1, 1) + np.array([lon, lat], "<f8").tobytes()
    _write(gdb, "Trees", [point, point], "Point", {"KIND": ["rain", "palm"]}, "EPSG:4326")
    prj = _fresh()
    res = prj.import_gdb(gdb, height=7.0)
    assert prj.location.is_set and prj.location.epsg is None  # degrees: placed by latitude and longitude
    by = _by_name(prj)
    assert set(by) == {"Shop A", "Shop B", "Shop C"}
    assert by["Shop A"].roof_z - by["Shop A"].base_z == pytest.approx(12.5)
    assert by["Shop B"].roof_z - by["Shop B"].base_z == pytest.approx(4 * gdb_import.FLOOR_HEIGHT)
    assert by["Shop C"].roof_z - by["Shop C"].base_z == pytest.approx(7.0)
    assert by["Shop A"].polygon.area == pytest.approx(225.0, rel=0.01)
    assert by["Shop A"].polygon.exterior.is_ccw  # walls face outwards
    frame = prj.geo_frame()
    got = frame.lonlat([[by["Shop A"].polygon.bounds[0], by["Shop A"].polygon.bounds[1], 0]])[0]
    assert got[0] == pytest.approx(lon, abs=1e-7) and got[1] == pytest.approx(lat, abs=1e-7)
    notes = " | ".join(res.notes)
    assert "1 line (layer Roads)" in notes and "2 points (layer Trees)" in notes
    assert "had no height in the file: made 7 m tall" in notes and "a floor" in notes


def test_multipatch_layers_become_models_and_chunks_of_one_name_one_model(tmp_path):
    gdb = tmp_path / "cm.gdb"
    x0, y0 = 427927.0, 171946.0  # UTM 49N, as PostTerra CloudMapper writes Kuching
    tris = []
    for cx, cy in ((x0, y0), (x0 + 50, y0)):
        c = np.array([[cx - 5, cy - 5, 10], [cx + 5, cy - 5, 10], [cx + 5, cy + 5, 10], [cx - 5, cy + 5, 10]])
        top = np.array([[c[0], c[1], c[2]], [c[0], c[2], c[3]]])
        walls = []
        for k in range(4):
            a, b = c[k], c[(k + 1) % 4]
            a0, b0 = a - [0, 0, 8], b - [0, 0, 8]
            walls += [[a0, b0, b], [a0, b, a]]
        tris.append(np.vstack([top, np.array(walls)]))
    geoms = [gis_export.multipatch_wkb(tris[0][:4]), gis_export.multipatch_wkb(tris[0][4:]),
             gis_export.multipatch_wkb(tris[1])]
    _write(gdb, "building_part_2", geoms, "GeometryCollection Z", {"Name": ["hall", "hall", "kiosk"]}, "EPSG:32649")
    prj = _fresh()
    res = prj.import_gdb(gdb)
    assert prj.location.epsg == 32649 and not res.buildings
    assert sorted(m.name for m in res.models) == ["hall", "kiosk"]
    hall = next(m for m in res.models if m.name == "hall")
    assert hall.triangles == 10
    lo, hi = hall.bounds()
    assert hi - lo == pytest.approx([10, 10, 8])
    assert _real(prj, [lo[:2]], lo[2])[0] == pytest.approx([x0 - 5, y0 - 5, 2.0])
    assert not any("pictures" in n for n in res.notes)  # plain shapes: nothing to read, nothing lost
    assert all(p.image is None and p.uv is None for m in res.models for p in m.parts)


def test_many_3d_shapes_in_one_layer_come_in_as_one_model(tmp_path, monkeypatch):
    monkeypatch.setattr(gdb_import, "MANY_MODELS", 3)
    gdb = tmp_path / "many.gdb"
    geoms = []
    for k in range(5):
        a = np.array([[k * 10, 0, 0], [k * 10 + 5, 0, 0], [k * 10 + 5, 0, 5]], float) + [500000, 5000000, 0]
        geoms.append(gis_export.multipatch_wkb(a[None]))
    _write(gdb, "City", geoms, "GeometryCollection Z", {"Name": [f"b{k}" for k in range(5)]}, "EPSG:32633")
    res = _fresh().import_gdb(gdb)
    assert len(res.models) == 1 and res.models[0].triangles == 5
    assert any("5 3D shapes: brought in as one model" in n for n in res.notes)


def test_a_real_postterra_cloudmapper_geodatabase(tmp_path):
    p = Path.home() / "Desktop" / "100 Testing" / "100 gdb" / "101_Segi_College_With_LAS.gdb"
    if not p.is_dir():
        pytest.skip("the 100 Testing geodatabases are not on this computer")
    prj = _fresh()
    res = prj.import_gdb(p)
    assert prj.location.epsg == 32649 and len(res.models) == 1 and res.models[0].triangles > 100_000
    lo, hi = res.models[0].bounds()
    assert lo[2] == pytest.approx(0.0, abs=1e-3) and 5 < hi[2] < 100  # the offset's height is kept to the mm
    # its picture: the 7 pieces carry the same JPEG, so one part wears one shared 4096 x 4545 picture
    (part,) = res.models[0].parts
    assert part.image.shape == (4545, 4096, 3) and part.uv.shape == (len(part.vertices), 2)
    assert 0.0 <= part.uv.min() and part.uv.max() <= 1.0 and not res.notes


def test_a_real_arcgis_pro_geodatabase_with_pictures(tmp_path):
    """Written by ArcGIS Pro (a package of PostTerra buildings): no normals, three materials, each with its JPEG."""
    p = (Path.home() / "Documents" / "ArcGIS" / "Packages" / "ALL AI BUILDINGS_a555f4" / "commondata"
         / "postterra_city_jalan_rumbia_3d_one_object5.gdb")
    if not p.is_dir():
        pytest.skip("the ArcGIS Pro package is not on this computer")
    prj = _fresh()
    res = prj.import_gdb(p)
    parts = [q for m in res.models for q in m.parts]
    pictures = [q for q in parts if q.image is not None]
    assert pictures and all(q.uv is not None and len(q.uv) == len(q.vertices) for q in pictures)
    assert sum(len(q.faces) for q in pictures) / sum(len(q.faces) for q in parts) > 0.99
    assert not res.notes


# ---------------------------------------------------------------- finding the geodatabase
def test_the_folder_a_file_in_it_a_folder_around_it_and_a_zip_all_open(tmp_path):
    (tmp_path / "out").mkdir()
    gdb = tmp_path / "out" / "d.gdb"
    _design(tmp_path).export_map(gdb)
    inside = next(gdb.glob("*.gdbtable"))
    assert gdb_import.is_gdb_path(gdb) and gdb_import.is_gdb_path(inside)
    for path in (gdb, inside, tmp_path / "out"):
        assert len(_fresh().import_gdb(path).buildings) == 3
    z = tmp_path / "shared.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in gdb.iterdir():
            zf.write(f, f"from the office/d.gdb/{f.name}")
        zf.writestr("readme.txt", "hello")
    assert gdb_import.is_gdb_path(z)
    assert len(_fresh().import_gdb(z).buildings) == 3
    with zipfile.ZipFile(tmp_path / "two.zip", "w") as zf:
        zf.writestr("a.gdb/gdb", b"x")
        zf.writestr("b.gdb/gdb", b"x")
    with zipfile.ZipFile(tmp_path / "none.zip", "w") as zf:
        zf.writestr("notes.txt", "x")
    (tmp_path / "plain").mkdir()
    shutil.copytree(gdb, tmp_path / "pair" / "a.gdb")
    shutil.copytree(gdb, tmp_path / "pair" / "b.gdb")
    for bad, words in ((tmp_path / "two.zip", "holds 2 geodatabases"), (tmp_path / "none.zip", "has no File"),
                       (tmp_path / "plain", "is not a File Geodatabase"), (tmp_path / "pair", "choose one"),
                       (tmp_path / "missing.gdb", "was not found")):
        with pytest.raises(ValueError, match=words):
            _fresh().import_gdb(bad)
    assert not gdb_import.is_gdb_path(tmp_path / "none.zip") and not gdb_import.is_gdb_path(tmp_path / "plain")


def test_a_geodatabase_with_only_lines_says_what_it_holds_and_import_model_points_to_gdb(tmp_path):
    gdb = tmp_path / "roads.gdb"
    line = struct.pack("<BII", 1, 2, 2) + np.array([[0, 0], [10, 0]], "<f8").tobytes()
    _write(gdb, "Roads", [line], "LineString", {"NAME": ["Jalan"]}, "EPSG:32649")
    prj = _fresh()
    with pytest.raises(ValueError, match="no outlines or 3D shapes.*1 line"):
        prj.import_gdb(gdb)
    assert not prj.can_undo and not prj.location.is_set  # nothing changed
    with pytest.raises(ValueError, match="Import File Geodatabase"):
        prj.import_model(gdb)


# ---------------------------------------------------------------- reading shapes
def test_curves_measures_and_ewkb_are_read(tmp_path):
    # a curve polygon: a whole circle of radius 5 as one circular string (start, far side, start)
    circle = struct.pack("<BII", 1, 8, 3) + np.array([[5, 0], [-5, 0], [5, 0]], "<f8").tobytes()
    curvepoly = struct.pack("<BII", 1, 10, 1) + circle
    sh = gdb_import.Shapes()
    gdb_import.read_wkb(curvepoly, sh)
    ring = sh.polys[0][0]
    assert len(ring) == gdb_import.ARC_SIDES + 1 and Polygon(ring[:, :2]).area == pytest.approx(
        0.5 * 25 * gdb_import.ARC_SIDES * math.sin(2 * math.pi / gdb_import.ARC_SIDES))
    assert np.allclose(np.hypot(ring[:, 0], ring[:, 1]), 5)
    # a compound curve: a line then a half circle, in a multi surface
    line = struct.pack("<BII", 1, 2, 2) + np.array([[-5, 0], [5, 0]], "<f8").tobytes()
    arc = struct.pack("<BII", 1, 8, 3) + np.array([[5, 0], [0, 5], [-5, 0]], "<f8").tobytes()
    compound = struct.pack("<BII", 1, 9, 2) + line + arc
    multi = struct.pack("<BII", 1, 12, 1) + struct.pack("<BII", 1, 10, 1) + compound
    sh = gdb_import.Shapes()
    gdb_import.read_wkb(multi, sh)
    half = Polygon(sh.polys[0][0][:, :2])
    assert half.area == pytest.approx(math.pi * 25 / 2, rel=0.02) and half.exterior.is_ccw
    # measured 3D polygon (ZM) and an EWKB polygon with an SRID
    zm = struct.pack("<BII", 1, 3003, 1) + struct.pack("<I", 4) + np.array(
        [[0, 0, 7, 1], [4, 0, 7, 1], [0, 4, 7, 1], [0, 0, 7, 1]], "<f8").tobytes()
    ewkb = struct.pack("<BII", 1, 0x80000003 | 0x20000000, 32649) + struct.pack("<II", 1, 4) + np.array(
        [[0, 0, 3], [4, 0, 3], [0, 4, 3], [0, 0, 3]], "<f8").tobytes()
    for blob in (zm, ewkb):
        sh = gdb_import.Shapes()
        assert gdb_import.read_wkb(blob, sh) == len(blob)
        assert sh.polys[0][0][:, :2].tolist() == [[0, 0], [4, 0], [0, 4], [0, 0]]
        assert sh.polys[0][0][0, 2] in (7.0, 3.0)


def test_a_tin_is_read_in_one_go_the_same_as_triangle_by_triangle():
    rng = np.random.default_rng(3)
    tris = rng.random((50, 3, 3)) * 100
    one = b"".join(struct.pack("<BIII", 1, 1017, 1, 4)
                   + np.vstack([t, t[:1]]).astype("<f8").tobytes() for t in tris)
    tin = struct.pack("<BII", 1, 1016, 50) + one
    fast = gdb_import.Shapes()
    assert gdb_import.read_wkb(tin, fast) == len(tin)
    assert len(fast.tris) == 1 and np.allclose(fast.tris[0], tris)
    mixed = struct.pack("<BII", 1, 1016, 51) + one + struct.pack("<BIII", 1, 1017, 1, 4) + np.vstack(
        [tris[0], tris[0][:1]]).astype("<f8").tobytes()  # still all alike: one go
    sh = gdb_import.Shapes()
    gdb_import.read_wkb(mixed, sh)
    assert np.allclose(gdb_import.feature_triangles(sh), np.vstack([tris, tris[:1]]))


def test_a_wall_with_a_window_is_triangulated_facing_its_way_with_the_hole_open():
    wall = [np.array([[0, 0, 0], [10, 0, 0], [10, 0, 6], [0, 0, 6], [0, 0, 0]], float),
            np.array([[3, 0, 2], [3, 0, 4], [7, 0, 4], [7, 0, 2], [3, 0, 2]], float)]
    assert not gdb_import.is_flat(wall)
    tri = gdb_import.triangulate(wall)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.allclose(np.linalg.norm(n, axis=1) / 2, np.abs(n[:, 1]) / 2)
    assert (n[:, 1] < 0).all()  # the outline goes anticlockwise seen from -Y: the wall faces -Y
    assert np.sum(np.linalg.norm(n, axis=1)) / 2 == pytest.approx(60 - 8)
    quad = gdb_import.triangulate([np.array([[0, 0, 0], [4, 0, 0], [4, 3, 1], [0, 3, 1]], float)])
    assert len(quad) == 2 and gdb_import.is_flat([np.array([[0, 0, 0], [4, 0, 0], [4, 3, 0.2], [0, 3, 0.2]])])
