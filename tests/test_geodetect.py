"""Finding where a file is on Earth from the file itself (geodetect.py): files beside it that name the system, a
guess from the numbers near where the user worked before, and what opening / importing does with it."""
import numpy as np
import pytest
from shapely.geometry import box

pyproj = pytest.importorskip("pyproj")

from postterra_sketchmapper import geodetect  # noqa: E402
from postterra_sketchmapper.geo import GeoFrame, Location  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402

KUCHING_UTM = (424000.0, 172200.0)  # EPSG:32649, near Kuching


def write_obj(path, x0, y0, z0=10.0, size=(20.0, 12.0, 8.0)):
    """A box in real-world coordinates, Z up (as georeferenced exports are)."""
    sx, sy, sz = size
    v = np.array([[x, y, z] for z in (z0, z0 + sz) for y in (y0, y0 + sy) for x in (x0, x0 + sx)])
    faces = [(1, 2, 4), (1, 4, 3), (5, 7, 8), (5, 8, 6), (1, 5, 6), (1, 6, 2), (3, 4, 8), (3, 8, 7), (1, 3, 7),
             (1, 7, 5), (2, 6, 8), (2, 8, 4)]
    lines = [f"v {a:.3f} {b:.3f} {c:.3f}" for a, b, c in v] + [f"f {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")
    return path


def prj_text(code):
    return pyproj.CRS.from_epsg(code).to_wkt("WKT1_ESRI")


# ---------------------------------------------------------------- what files say
@pytest.mark.parametrize("text, code", [
    ("EPSG:32649", 32649), ("32649", 32649), ("epsg:32649+5773", 32649), (prj_text(32649), 32649),
    (prj_text(3376), 3376), (pyproj.CRS.from_epsg(27700).to_wkt(), 27700),
    ("EPSG:4326", None), (prj_text(2263), None), ("hello", None), ("", None)])
def test_systems_are_read_from_codes_and_prj_files(text, code):
    assert geodetect.epsg_from_text(text) == code  # degrees (4326) and feet (2263) can't place a design


def test_files_beside_it_say_its_system_and_shift(tmp_path):
    obj = write_obj(tmp_path / "site.obj", 0, 0)
    assert geodetect.file_geo(obj) is None and not geodetect.says_z_up(obj)
    (tmp_path / "site.prj").write_text(prj_text(32649))
    g = geodetect.file_geo(obj)
    assert g.epsg == 32649 and "site.prj" in g.how and not np.any(g.origin) and geodetect.says_z_up(obj)
    (tmp_path / "site.prj").unlink()
    (tmp_path / "site.obj.prj").write_text("EPSG:3376")
    (tmp_path / "site_offset.xyz").write_text("424000.0 172200.0 5.5\n")
    g = geodetect.file_geo(obj)
    assert g.epsg == 3376 and list(g.origin) == [424000.0, 172200.0, 5.5] and "offset" in g.how


def test_context_capture_metadata_in_a_folder_above_names_the_system_and_origin(tmp_path):
    tile = tmp_path / "Production_1" / "Data" / "Tile_+000_+000"
    tile.mkdir(parents=True)
    obj = write_obj(tile / "Tile_+000_+000.obj", 0, 0)
    (tmp_path / "Production_1" / "metadata.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<ModelMetadata version="1">\n\t<SRS>EPSG:32649</SRS>\n'
        "\t<SRSOrigin>424000,172200,0</SRSOrigin>\n</ModelMetadata>\n")
    g = geodetect.file_geo(obj)
    assert g.epsg == 32649 and list(g.origin) == [424000.0, 172200.0, 0.0] and "metadata.xml" in g.how
    (tmp_path / "Production_1" / "metadata.xml").write_text(
        "<ModelMetadata><SRS>ENU:1.5583,110.3441</SRS><SRSOrigin>0,0,0</SRSOrigin></ModelMetadata>")
    g = geodetect.file_geo(obj)
    assert g.epsg is None and (g.lat, g.lon) == (1.5583, 110.3441)


# ---------------------------------------------------------------- a guess from the numbers
def test_the_numbers_alone_are_matched_against_the_systems_used_near_the_last_place():
    found = geodetect.guess_systems(*KUCHING_UTM, near=(1.55, 110.34))
    assert found[0].epsg == 32649 and found[0].km < 5
    assert {g.epsg for g in found} >= {29849}  # Timbalai 1948 / UTM 49N lands a few hundred metres away
    assert all(g.km <= 300 for g in found) and 3376 not in {g.epsg for g in found}  # BRSO puts it 350 km off
    london = geodetect.guess_systems(530000.0, 180000.0, near=(51.5, -0.12))
    assert london[0].epsg == 27700 and london[0].km < 5  # British National Grid
    near_london = geodetect.guess_systems(*KUCHING_UTM, near=(51.5, -0.12))  # read as British numbers...
    assert 32649 not in {g.epsg for g in near_london} and all(g.km > 50 for g in near_london)  # ...nothing close


def test_the_hint_is_the_last_place_used_or_a_close_map_view(qapp):
    from postterra_sketchmapper.ui import store

    s = store.settings()
    assert geodetect.hint_place(s) is None
    s.setValue("map/view", "20.000000,0.000000,2")  # the world view: no help
    assert geodetect.hint_place(s) is None
    s.setValue("map/view", "1.55,110.34,15")
    assert geodetect.hint_place(s) == (1.55, 110.34)
    s.setValue("map/last_place", "51.5,-0.12")
    assert geodetect.hint_place(s) == (51.5, -0.12)


# ---------------------------------------------------------------- opening and importing
def test_a_z_up_obj_in_real_world_coordinates_comes_in_standing(tmp_path):
    from postterra_sketchmapper.loaders import load_mesh

    m = load_mesh(write_obj(tmp_path / "plain.obj", *KUCHING_UTM))  # no .prj: told by the numbers
    v = np.vstack([p.vertices for p in m.parts]) + m.offset
    assert v[:, 2].max() - v[:, 2].min() == pytest.approx(8.0) and m.offset[0] == pytest.approx(424010, abs=1)
    y_up = load_mesh(write_obj(tmp_path / "small.obj", 0, 0, z0=0))  # an ordinary model: Y up as before
    v = np.vstack([p.vertices for p in y_up.parts])
    assert v[:, 2].max() - v[:, 2].min() == pytest.approx(12.0)


def test_opening_a_mesh_with_a_prj_places_it_by_itself(tmp_path):
    obj = write_obj(tmp_path / "scan_mesh.obj", *KUCHING_UTM)
    (tmp_path / "scan_mesh.prj").write_text(prj_text(32649))
    prj = Project()
    prj.load(obj)
    assert prj.location == Location(epsg=32649) and "scan_mesh.prj" in prj.location_note
    lon, lat, _h = prj.geo_frame().lonlat([[0, 0, 0]])[0]
    assert (lat, lon) == pytest.approx((1.5578, 110.3168), abs=1e-3)


def test_opening_real_world_coordinates_with_no_system_leaves_a_guess_to_confirm(tmp_path):
    prj = Project()
    prj.load(write_obj(tmp_path / "unknown.obj", *KUCHING_UTM))
    assert not prj.location.is_set and prj.location_guess == {"what": "unknown.obj"}
    prj.load(write_obj(tmp_path / "local.obj", 0, 0))
    assert prj.location_guess is None and not prj.location_note


def test_an_imported_model_with_a_prj_places_an_empty_scene_and_the_next_one_goes_beside_it(tmp_path):
    (tmp_path / "a.prj").write_text(prj_text(32649))
    (tmp_path / "b.prj").write_text(prj_text(32649))
    a = write_obj(tmp_path / "a.obj", *KUCHING_UTM)
    b = write_obj(tmp_path / "b.obj", KUCHING_UTM[0] + 50.0, KUCHING_UTM[1] + 30.0, size=(10.0, 10.0, 5.0))
    prj = Project()
    prj.new_scene()
    ma = prj.import_model(a)
    assert prj.location == Location(epsg=32649) and "a.prj" in prj.location_note
    real = ma.bounds()[0] + prj.offset  # the model's corner keeps its real coordinates
    assert real[:2] == pytest.approx(KUCHING_UTM, abs=1e-6) and real[2] == pytest.approx(10.0)
    mb = prj.import_model(b)  # not 2 m to the side as usual: where its coordinates say
    lo = mb.bounds()[0] + prj.offset
    assert lo == pytest.approx([KUCHING_UTM[0] + 50.0, KUCHING_UTM[1] + 30.0, 10.0], abs=1e-6)
    assert "its place on the map" in prj.location_note


def test_a_model_in_another_system_goes_to_its_place_in_a_design_placed_on_the_map(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 10), 6.0)
    prj.set_location(lat=1.5578, lon=110.3168, north=20.0)  # placed and turned by hand
    t = pyproj.Transformer.from_crs(4326, 3376, always_xy=True)  # the model is in East Malaysia BRSO
    e, n = t.transform(110.3170, 1.5580)
    obj = write_obj(tmp_path / "brso.obj", e - 10.0, n - 6.0)
    (tmp_path / "brso.prj").write_text(prj_text(3376))
    m = prj.import_model(obj)
    centre = m.matrix[:3, 3]
    lon, lat, _h = GeoFrame(prj.location).lonlat([centre])[0]
    assert (lat, lon) == pytest.approx((1.5580, 110.3170), abs=2e-6)  # within about 20 cm
    angle = np.degrees(np.arctan2(m.matrix[1, 0], m.matrix[0, 0]))
    assert angle == pytest.approx(20.0, abs=1.0)  # turned for the drawing's turn (BRSO's grid north is ~true here)


def test_a_model_with_real_world_coordinates_lines_up_with_a_scan_in_the_same_coordinates(tmp_path):
    prj = Project()
    prj.load(write_obj(tmp_path / "scan.obj", *KUCHING_UTM, size=(80.0, 60.0, 4.0)))
    m = prj.import_model(write_obj(tmp_path / "house.obj", KUCHING_UTM[0] + 20.0, KUCHING_UTM[1] + 15.0,
                                   size=(10.0, 8.0, 6.0)))
    lo = m.bounds()[0] + prj.offset
    assert lo[:2] == pytest.approx([KUCHING_UTM[0] + 20.0, KUCHING_UTM[1] + 15.0], abs=1e-6)
    assert "lined up with the scan" in prj.location_note


def test_a_far_away_model_or_an_ordinary_one_is_placed_as_usual(tmp_path):
    prj = Project()
    prj.load(write_obj(tmp_path / "scan.obj", *KUCHING_UTM))
    far = prj.import_model(write_obj(tmp_path / "far.obj", KUCHING_UTM[0] + 90000.0, KUCHING_UTM[1]))
    assert abs(far.matrix[0, 3]) < 1000  # 90 km away: not the same site, so beside the scan as usual
    prj.location_note = ""
    small = prj.import_model(write_obj(tmp_path / "chair.obj", 0, 0, z0=0, size=(1, 1, 1)))
    assert abs(small.matrix[0, 3]) < 1000 and not prj.location_note


def test_a_drawing_in_real_world_coordinates_with_a_prj_is_placed(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    doc = ezdxf.new()
    doc.modelspace().add_lwpolyline([(424000, 172200), (424020, 172200), (424020, 172212), (424000, 172212)],
                                    close=True)
    path = tmp_path / "plan.dxf"
    doc.saveas(path)
    (tmp_path / "plan.prj").write_text(prj_text(32649))
    prj = Project()
    prj.new_scene()
    prj.import_dxf(path, unit_scale=1.0)
    assert prj.location == Location(epsg=32649) and "plan.prj" in prj.location_note
    (tmp_path / "plan.prj").unlink()
    prj2 = Project()
    prj2.new_scene()
    prj2.import_dxf(path, unit_scale=1.0)
    assert not prj2.location.is_set and prj2.location_guess == {"what": "plan.dxf"}


@pytest.mark.parametrize("texts, names", [
    (["101_Segi_College_With_LAS.gdb"], ["Segi College", "Segi"]),
    (["postterra_city_jalan_rumbia_3d_one_object5"], ["Jalan Rumbia", "Rumbia"]),
    (["StPeterChurch_ModelV2.glb"], ["St Peter Church", "Peter Church", "St Peter"]),
    (["185_HSBC_KUCHING"], ["HSBC Kuching", "Kuching"]),
    (["23_Jalan_Tunku_Abdul_Rahman"], ["Jalan Tunku Abdul Rahman", "Tunku Abdul Rahman"]),
    (["building_part_2", "C:/data/203_Flat_Bintulu.gdb"], ["Flat Bintulu", "Bintulu"]),
    (["building_part_2", "model.glb", "115", "133_withLAS_project_1", "Flat", "Untitled", "box.obj"], []),
])
def test_names_to_look_for_on_the_map_come_from_model_and_file_names(texts, names):
    assert geodetect.place_names(*texts) == names
