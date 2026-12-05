"""Google Earth KMZ / KML import (kmz_import.py): 3D models where the file says, outlines as buildings, and a
placemark pin that says where the design is."""
import zipfile

import numpy as np
import pytest
from shapely.geometry import Polygon, box

pytest.importorskip("pyproj")
pytest.importorskip("collada")

from postterra_sketchmapper import kmz_import  # noqa: E402
from postterra_sketchmapper.geo import GeoFrame, Location  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402

WATERFRONT = (110.3466, 1.5577)  # lon, lat


def dae_box(size=(1.0, 1.0, 1.0), unit=1.0):
    """A COLLADA box from (0, 0, 0), Z up, in a unit of *unit* metres (SketchUp writes inches)."""
    sx, sy, sz = size
    v = [(x, y, z) for z in (0, sz) for y in (0, sy) for x in (0, sx)]
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
         (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    pos = " ".join(f"{c:g}" for p in v for c in p)
    tri = " ".join(str(i) for t in f for i in t)
    return ('<?xml version="1.0" encoding="utf-8"?>\n'
            '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
            f'<asset><unit name="u" meter="{unit}"/><up_axis>Z_UP</up_axis></asset>'
            '<library_geometries><geometry id="g"><mesh>'
            f'<source id="p"><float_array id="pa" count="24">{pos}</float_array><technique_common>'
            '<accessor source="#pa" count="8" stride="3"><param name="X" type="float"/>'
            '<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>'
            '<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>'
            f'<triangles count="12"><input semantic="VERTEX" source="#v" offset="0"/><p>{tri}</p></triangles>'
            '</mesh></geometry></library_geometries>'
            '<library_visual_scenes><visual_scene id="s"><node id="n"><instance_geometry url="#g"/></node>'
            '</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>')


def kml(*placemarks, ns="http://www.opengis.net/kml/2.2"):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="{ns}"><Document><name>Site</name>'
            + "".join(placemarks) + "</Document></kml>")


def model_pm(name, href, lon, lat, alt=0.0, heading=0.0, mode="relativeToGround", scale=(1, 1, 1)):
    return (f"<Placemark><name>{name}</name><Model><altitudeMode>{mode}</altitudeMode>"
            f"<Location><longitude>{lon}</longitude><latitude>{lat}</latitude><altitude>{alt}</altitude></Location>"
            f"<Orientation><heading>{heading}</heading><tilt>0</tilt><roll>0</roll></Orientation>"
            f"<Scale><x>{scale[0]}</x><y>{scale[1]}</y><z>{scale[2]}</z></Scale>"
            f"<Link><href>{href}</href></Link></Model></Placemark>")


def polygon_pm(name, rings, alt=None, mode="clampToGround"):
    def text(r):
        return " ".join(f"{lon:.8f},{lat:.8f}" + ("" if alt is None else f",{alt}") for lon, lat in r)

    inner = "".join(f"<innerBoundaryIs><LinearRing><coordinates>{text(r)}</coordinates></LinearRing>"
                    "</innerBoundaryIs>" for r in rings[1:])
    ext = "<extrude>1</extrude>" if alt is not None else ""
    return (f"<Placemark><name>{name}</name><Polygon>{ext}<altitudeMode>{mode}</altitudeMode><outerBoundaryIs>"
            f"<LinearRing><coordinates>{text(rings[0])}</coordinates></LinearRing></outerBoundaryIs>{inner}"
            "</Polygon></Placemark>")


def pin_pm(name, lon, lat):
    return f"<Placemark><name>{name}</name><Point><coordinates>{lon},{lat},0</coordinates></Point></Placemark>"


def write_kmz(path, doc, files=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("doc.kml", doc)
        for name, text in (files or {}).items():
            z.writestr(name, text)
    return path


def ring_at(lon, lat, w, h):
    """A w x h metre rectangle (east, north) with its south-west corner at lon, lat."""
    import pyproj

    aeqd = pyproj.Proj(proj="aeqd", lat_0=lat, lon_0=lon, datum="WGS84")
    return [aeqd(x, y, inverse=True) for x, y in ((0, 0), (w, 0), (w, h), (0, h), (0, 0))]


# ---------------------------------------------------------------- reading
def test_the_kml_is_read_with_its_models_outlines_pins_and_what_is_left_out(tmp_path):
    doc = kml(model_pm("House", "models/house.dae", *WATERFRONT, heading=90),
              polygon_pm("Plot", [ring_at(*WATERFRONT, 30, 20)]),
              pin_pm("Gate", *WATERFRONT),
              "<Placemark><name>Path</name><LineString><coordinates>110.1,1.5 110.2,1.6</coordinates></LineString>"
              "</Placemark><NetworkLink><name>web</name></NetworkLink>",
              ns="http://earth.google.com/kml/2.1")  # an older KML namespace reads the same
    kf = kmz_import.read_kml(write_kmz(tmp_path / "a.kmz", doc))
    assert kf.title == "Site" and kf.document == "doc.kml"
    assert [(m.name, m.href, m.heading, m.mode) for m in kf.models] == [("House", "models/house.dae", 90.0,
                                                                         "relativeToGround")]
    assert kf.shapes[0].name == "Plot" and len(kf.shapes[0].rings) == 1 and kf.pins[0].name == "Gate"
    assert kf.left_out == {"lines": 1, "network links (files on the web)": 1}
    (tmp_path / "b.kml").write_text(kml(pin_pm("Here", 110.3, 1.55)))  # a plain KML file
    assert kmz_import.read_kml(tmp_path / "b.kml").pins[0].lat == 1.55
    (tmp_path / "c.kmz").write_bytes(b"not a zip, not xml")
    with pytest.raises(ValueError, match="not a readable KML"):
        kmz_import.read_kml(tmp_path / "c.kmz")


# ---------------------------------------------------------------- models
def test_the_apps_own_kmz_comes_back_where_it_was(tmp_path):
    a = Project()
    a.new_scene()
    a.add_building(box(0, 0, 20, 12), 9.0)
    a.add_building(Polygon([(30, 0), (50, 0), (50, 25), (40, 25), (40, 10), (30, 10)]), 14.0)
    a.set_location(lat=1.5578, lon=110.3168, north=25.0, elevation=12.0)
    a.export_map(tmp_path / "site.kmz")
    b = Project()
    b.new_scene()
    res = b.import_kmz(tmp_path / "site.kmz")
    assert len(res.models) == 1 and not res.buildings and "2 outlines left out" in res.notes[0]
    assert b.location.lat is not None and b.location.north == pytest.approx(25.0, abs=1e-3)
    assert b.location_note.startswith("Placed on the map from site.kmz")
    va = np.vstack([np.asarray(o.vertices, float) for o in a.scene_objects()])
    vb = np.vstack([np.asarray(o.vertices, float) for o in b.scene_objects()])
    la, lb = a.geo_frame().lonlat(va), b.geo_frame().lonlat(vb)
    assert la.min(axis=0)[:2] == pytest.approx(lb.min(axis=0)[:2], abs=1e-8)  # about 1 mm
    assert la.max(axis=0)[:2] == pytest.approx(lb.max(axis=0)[:2], abs=1e-8)
    assert vb[:, 2].min() == pytest.approx(0.0, abs=1e-6) and vb[:, 2].max() == pytest.approx(14.0)


def test_a_sketchup_style_model_in_inches_stands_where_the_file_says_turned_to_its_heading(tmp_path):
    doc = kml(model_pm("House", "models/house.dae", *WATERFRONT, alt=1.5, heading=90))
    path = write_kmz(tmp_path / "house.kmz", doc, {"models/house.dae": dae_box((400, 200, 120), unit=0.0254)})
    prj = Project()
    prj.new_scene()
    prj.add_building(box(-30, -30, -10, -10), 5.0)
    prj.set_location(lat=1.5576, lon=110.3464)  # a design already on the map, not turned
    res = prj.import_kmz(path)
    m = res.models[0]
    assert m.name == "House" and not res.buildings and not res.notes
    assert "placed where the file says" in prj.location_note and prj.location == Location(lat=1.5576, lon=110.3464)
    v = np.vstack([p for _n, p, *_r in m.world_parts()])
    x0, y0 = (float(c) for c in GeoFrame(prj.location).local_xy(*WATERFRONT))
    # heading 90: the model's +Y (5.08 m) runs east and its +X (10.16 m) south of the KML origin
    assert v[:, 0].min() == pytest.approx(x0, abs=0.01) and v[:, 0].max() == pytest.approx(x0 + 5.08, abs=0.01)
    assert v[:, 1].max() == pytest.approx(y0, abs=0.01) and v[:, 1].min() == pytest.approx(y0 - 10.16, abs=0.01)
    assert v[:, 2].min() == pytest.approx(1.5) and v[:, 2].max() == pytest.approx(1.5 + 3.048)  # 1.5 m up


def test_a_model_in_an_empty_scene_places_the_design_and_absolute_heights_become_the_ground(tmp_path):
    doc = kml(model_pm("Hall", "hall.dae", *WATERFRONT, alt=7.25, heading=-30, mode="absolute", scale=(2, 2, 1)))
    (tmp_path / "hall.dae").write_text(dae_box((10, 6, 4)))
    (tmp_path / "hall.kml").write_text(doc)  # a KML beside its model file
    prj = Project()
    prj.new_scene()
    m = prj.import_kmz(tmp_path / "hall.kml").models[0]
    loc = prj.location
    assert loc.north == pytest.approx(-30.0) and loc.elevation == pytest.approx(7.25)
    lo, hi = m.bounds()
    assert hi - lo == pytest.approx([20.0, 12.0, 4.0], abs=1e-6) and lo[2] == pytest.approx(0.0, abs=1e-6)
    corner = GeoFrame(loc).lonlat([m._to_world([-10.0, -6.0, 0.0])])[0]  # the model's own origin
    assert corner[:2] == pytest.approx(WATERFRONT, abs=1e-8) and corner[2] == pytest.approx(7.25)


def test_a_model_goes_to_its_spot_in_a_scan_placed_by_its_coordinate_system(tmp_path):
    import pyproj

    e, n = pyproj.Transformer.from_crs(4326, 32649, always_xy=True).transform(*WATERFRONT)
    prj = Project()
    prj.new_scene()
    prj.offset = np.array([round(e) - 40.0, round(n) - 25.0, 30.0])  # a scan near it, heights 30 m up
    prj.add_building(box(0, 0, 10, 10), 6.0, base_z=0.0)
    prj.set_location(epsg=32649)
    doc = kml(model_pm("Kiosk", "k.dae", *WATERFRONT, alt=33.0, heading=15, mode="absolute"))
    m = prj.import_kmz(write_kmz(tmp_path / "k.kmz", doc, {"k.dae": dae_box((4, 3, 3))})).models[0]
    origin = m._to_world([-2.0, -1.5, 0.0])
    assert origin[:2] + prj.offset[:2] == pytest.approx([e, n], abs=1e-3) and origin[2] == pytest.approx(3.0)


def test_a_model_too_far_away_goes_beside_the_design_and_unreadable_ones_are_said(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 10), 6.0)
    prj.set_location(lat=1.5576, lon=110.3464)
    doc = kml(model_pm("Far", "a.dae", -0.1276, 51.5072), model_pm("Gone", "missing.dae", *WATERFRONT),
              model_pm("Sneaky", "../../outside.dae", *WATERFRONT))
    res = prj.import_kmz(write_kmz(tmp_path / "x.kmz", doc, {"a.dae": dae_box((2, 2, 2))}))
    assert len(res.models) == 1 and abs(res.models[0].matrix[0, 3]) < 100  # London: beside it, not 10,000 km
    said = " | ".join(res.notes)
    assert "2 3D models couldn't be read" in said and "Gone" in said and "Sneaky" in said
    assert "More than 20 km from the design" in said and "Far" in said
    with pytest.raises(ValueError, match="no 3D models, outlines or placemarks"):
        prj.import_kmz(write_kmz(tmp_path / "e.kmz", kml("<Folder><name>empty</name></Folder>")))
    with pytest.raises(ValueError, match="Google Earth file"):
        prj.import_model(tmp_path / "x.kmz")


# ---------------------------------------------------------------- outlines
def test_outlines_become_buildings_with_their_height_and_holes(tmp_path):
    lon, lat = WATERFRONT
    outer = ring_at(lon, lat, 30, 20)
    hole = ring_at(*ring_at(lon, lat, 10, 5)[2], 8, 6)[::-1]
    doc = kml(polygon_pm("Court house", [outer, hole], alt=15, mode="relativeToGround"),
              polygon_pm("Shed", [ring_at(lon + 0.0004, lat, 6, 4)]),
              "<Placemark><name>Fence</name><LineString><coordinates>110.1,1.5 110.2,1.6</coordinates>"
              "</LineString></Placemark>")
    (tmp_path / "plots.kml").write_text(doc)
    prj = Project()
    prj.new_scene()
    res = prj.import_kmz(tmp_path / "plots.kml", height=4.0)
    court, shed = res.buildings
    assert (court.name, court.height, len(court.polygon.interiors)) == ("Court house", pytest.approx(15.0), 1)
    assert court.polygon.area == pytest.approx(30 * 20 - 8 * 6, rel=1e-3)
    assert shed.name == "Shed" and shed.height == pytest.approx(4.0) and shed.polygon.area == pytest.approx(24, rel=1e-3)
    assert "1 outline had no height in the file: made 4 m tall" in res.notes and "Left out: 1 line" in res.notes
    sw = GeoFrame(prj.location).lonlat([[court.polygon.bounds[0], court.polygon.bounds[1], 0.0]])[0]
    assert sw[:2] == pytest.approx(WATERFRONT, abs=1e-8)
    assert prj.location_note.startswith("Placed on the map from plots.kml")


def test_outlines_in_a_drawn_design_with_no_place_go_beside_it(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 40, 20), 8.0)
    (tmp_path / "p.kml").write_text(kml(polygon_pm("Plot", [ring_at(*WATERFRONT, 12, 10)])))
    b = prj.import_kmz(tmp_path / "p.kml").buildings[0]
    x0, y0, x1, y1 = b.polygon.bounds
    assert x0 == pytest.approx(42.0, abs=0.01) and (y0 + y1) / 2 == pytest.approx(10.0, abs=0.01)
    sw = GeoFrame(prj.location).lonlat([[x0, y0, 0.0]])[0]
    assert sw[:2] == pytest.approx(WATERFRONT, abs=1e-8)  # and the design is placed so it is at its spot


# ---------------------------------------------------------------- a pin
def test_a_pin_places_a_design_with_no_place_at_its_middle(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 20, 10), 6.0)
    (tmp_path / "pin.kml").write_text(kml(pin_pm("Our site", 110.3441, 1.5583), pin_pm("Other", 110.35, 1.56)))
    res = prj.import_kmz(tmp_path / "pin.kml")
    assert not res.models and not res.buildings and "the first, 'Our site', was used" in res.notes[0]
    mid = GeoFrame(prj.location).lonlat([[10.0, 5.0, 0.0]])[0]
    assert mid[:2] == pytest.approx((110.3441, 1.5583), abs=1e-8)
    assert "at the placemark 'Our site'" in prj.location_note


def test_a_pin_never_moves_a_placed_design_by_itself(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 20, 10), 6.0)
    prj.set_location(lat=1.55, lon=110.33, north=12.0, elevation=9.0)
    (tmp_path / "pin.kml").write_text(kml(pin_pm("New site", 110.3441, 1.5583)))
    prj.import_kmz(tmp_path / "pin.kml")
    assert prj.location == Location(lat=1.55, lon=110.33, north=12.0, elevation=9.0)
    offer = prj.location_offer
    assert offer["pin"] == "New site" and offer["what"] == "pin.kml"
    new = offer["location"]
    assert (new.north, new.elevation) == (12.0, 9.0)
    assert GeoFrame(new).lonlat([[10.0, 5.0, 0.0]])[0][:2] == pytest.approx((110.3441, 1.5583), abs=1e-8)
    prj.location = Location(epsg=32649)  # placed by its coordinate system: it stays, and says how far
    prj.offset = np.array([424000.0, 172200.0, 0.0])
    prj.import_kmz(tmp_path / "pin.kml")
    assert prj.location == Location(epsg=32649) and "km from it" in prj.location_note
