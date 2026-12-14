"""The built-in reader for SketchUp 2021+ files (skp_native.py), on small files written here in the same layout."""
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from postterra_sketchmapper import features, skp, skp_native
from postterra_sketchmapper.project import Project

IN2 = 0.0254 ** 2  # square inch in square metres


# ---------------------------------------------------------------- a tiny .skp writer
def rec(tag, payload=b""):
    return struct.pack("<HI", tag, len(payload)) + payload


def ref(i):
    return i.to_bytes(3, "little")


def idbox(i):
    return rec(0x05DC, rec(0x05DE, ref(i)))


def header(i, mat=None, flags=6):
    return rec(0x07D0, idbox(i) + (rec(0x07D1, ref(mat)) if mat else b"") + rec(0x07D3, bytes([flags])))


class Ids:
    def __init__(self):
        self.n = 100

    def __call__(self):
        self.n += 1
        return self.n


def polygon_entities(ids, key, rings, normal=(0, 0, 1), mat=None, placements=b"", groups=b""):
    """An entities record with one face (outer ring + holes, each a list of xyz in inches)."""
    verts, edges, loops = b"", b"", []
    for ring in rings:
        vid = [ids() for _ in ring]
        for v, p in zip(vid, ring):
            verts += rec(0x09C4, idbox(v) + rec(0x09C5, struct.pack("<3d", *p)))
        loop = []
        for k in range(len(ring)):
            e = ids()
            a, b = vid[k], vid[(k + 1) % len(ring)]
            if k % 2:  # store every other edge backwards: the face then uses it reversed
                edges += rec(0x0BB8, header(e) + rec(0x0BB9, ref(b)) + rec(0x0BBA, ref(a)))
                loop.append((e, 1))
            else:
                edges += rec(0x0BB8, header(e) + rec(0x0BB9, ref(a)) + rec(0x0BBA, ref(b)))
                loop.append((e, 0))
        loops.append(loop)
    uses = b"".join(rec(0x1194, rec(0x1195, b"".join(rec(0x0FA0, rec(0x0FA1, ref(e)) + rec(0x0FA2, bytes([r])))
                                                        for e, r in loop))) for loop in loops)
    face = rec(0x0DAC, header(ids(), mat) + rec(0x0DAD, struct.pack("<4d", *normal, 0.0)) + rec(0x0DAE, uses))
    body = header(key) + rec(0x1389, verts) + rec(0x138A, edges) + rec(0x138B, face)
    if groups:
        body += rec(0x138C, groups)
    if placements:
        body += rec(0x138D, placements)
    return rec(0x1388, body)


def placement(ids, of, axes=np.eye(3), origin=(0, 0, 0), mat=None, hidden=False, component=True, scale=1.0):
    """A group (component=False) or component instance of the definition whose entities key is `of`; `scale` is the
    13th value, SketchUp's overall scale kept as 1 / w."""
    values = list(np.asarray(axes, float).ravel()) + list(origin) + [scale]
    body = rec(0x1964, header(ids(), mat, 7 if hidden else 6) + rec(0x1965) +
               rec(0x1966, struct.pack("<13d", *values)) + rec(0x1967, ref(of)))
    return rec(0x1D4C, body) if component else body


def write_skp(path, model_entities, definitions=(), materials=()):
    """definitions: [(name, entities record)], materials: [(id, name, (r, g, b))]."""
    defs = b"".join(rec(0x157C, ent + rec(0x157D, bytes(16)) + rec(0x157E, name.encode())) for name, ent in definitions)
    mats = b"".join(rec(0x32C8, idbox(i) + rec(0x32CC, name.encode())) for i, name, _c in materials)
    data = rec(0x01F4, rec(0x0063, bytes(4)) + rec(0x01F7, rec(0x30D4, rec(0x30D5, mats))) +
               rec(0x01F9, rec(0x1770, rec(0x1771, defs))) + rec(0x01F6, model_entities))
    head = "SketchUp Model".encode("utf-16-le") + b"{24.0.484}"
    with open(path, "wb") as fh:
        fh.write(head)
        with zipfile.ZipFile(fh, "w") as z:
            z.writestr("model.dat", data)
            for _i, name, (r, g, b) in materials:
                z.writestr(f"materials/{name}/material.xml",
                           f'<materialDocument><mat:material name="{name}" colorRed="{r}" colorGreen="{g}" '
                           f'colorBlue="{b}" /></materialDocument>')
    return Path(path)


def square(x0, y0, size, z=0.0):
    return [(x0, y0, z), (x0 + size, y0, z), (x0 + size, y0 + size, z), (x0, y0 + size, z)]


def area_and_normals(parts):
    total, normals = 0.0, []
    for p in parts:
        t = p.vertices[p.faces]
        c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        total += 0.5 * np.linalg.norm(c, axis=1).sum()
        normals.append(c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-30))
    return total, np.vstack(normals)


# ---------------------------------------------------------------- tests
def test_a_face_with_a_hole_comes_in_in_metres(tmp_path):
    ids = Ids()
    model = polygon_entities(ids, 1, [square(0, 0, 100), square(40, 40, 20)[::-1]])
    path = write_skp(tmp_path / "hole.skp", model)
    assert skp_native.can_read(path)
    m = skp_native.load(path)
    area, normals = area_and_normals(m.parts)
    assert area == pytest.approx((100 ** 2 - 20 ** 2) * IN2)
    assert (normals[:, 2] > 0.99).all()  # every triangle faces the way the face does
    v = np.vstack([p.vertices for p in m.parts])
    assert v.max(0)[:2] == pytest.approx([100 * 0.0254] * 2)


def test_a_dented_face_is_cut_into_triangles_inside_it(tmp_path):
    ids = Ids()
    ell = [(0, 0, 0), (60, 0, 0), (60, 20, 0), (20, 20, 0), (20, 60, 0), (0, 60, 0)]
    path = write_skp(tmp_path / "ell.skp", polygon_entities(ids, 1, [ell]))
    area, _n = area_and_normals(skp_native.load(path).parts)
    assert area == pytest.approx((60 * 20 + 20 * 40) * IN2)


def test_groups_and_components_are_placed_scaled_mirrored_and_hidden_ones_left_out(tmp_path):
    ids = Ids()
    tile = polygon_entities(ids, 50, [square(0, 0, 10)], mat=900)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90° about Z (axes are its columns)
    stretch = turn @ np.diag([3.0, 1.0, 1.0])  # 3x along the tile's own X, then turned
    mirror = np.diag([-1.0, 1.0, 1.0])
    copies = (placement(ids, 50, origin=(1000, 0, 0)) +
              placement(ids, 50, axes=stretch, origin=(0, 1000, 0)) +
              placement(ids, 50, axes=mirror, origin=(-1000, 0, 0)) +
              placement(ids, 50, origin=(0, -5000, 0), hidden=True))
    group = placement(ids, 50, origin=(0, 0, 500), component=False)
    model = polygon_entities(ids, 1, [square(0, 0, 1)], placements=copies, groups=group)
    path = write_skp(tmp_path / "copies.skp", model, [("Tile", tile)], [(900, "Red", (200, 10, 20))])
    m = skp_native.load(path)
    area, normals = area_and_normals(m.parts)
    assert area == pytest.approx((1 + 100 + 300 + 100 + 100) * IN2)  # the hidden copy is not there
    assert (normals[:, 2] > 0.99).all()  # the mirrored copy still faces up
    v = np.vstack([p.vertices for p in m.parts]) / 0.0254
    assert v[:, 1].min() > -100  # nothing from the hidden copy at y = -5000
    assert v[:, 0].min() == pytest.approx(-1010) and v[:, 0].max() == pytest.approx(1010)
    assert v[:, 2].max() == pytest.approx(500)  # the group
    turned = v[(v[:, 1] > 900)]  # the stretched copy: 10 wide along -X after the turn, 30 long along +Y
    assert np.ptp(turned[:, 0]) == pytest.approx(10) and np.ptp(turned[:, 1]) == pytest.approx(30)
    red = [p for p in m.parts if p.color == (200, 10, 20)]
    assert red and red[0].name == "Red"


def test_a_copy_scaled_through_its_placements_scale_term_comes_in_that_size(tmp_path):
    # SketchUp can keep a uniform scale in a placement's 13th value (1 / w, 0.01 here), the move then in the scaled
    # units: a 100 inch tile moved 2000 comes in as SketchUp reports it, a 1 inch tile at x = 20 inches
    ids = Ids()
    tile = polygon_entities(ids, 50, [square(0, 0, 100)])
    model = polygon_entities(ids, 1, [square(0, 0, 1)], placements=placement(ids, 50, origin=(2000, 0, 0), scale=0.01))
    m = skp_native.load(write_skp(tmp_path / "scale_term.skp", model, [("Tile", tile)]))
    area, _normals = area_and_normals(m.parts)
    assert area == pytest.approx(2 * IN2)
    v = np.vstack([p.vertices for p in m.parts]) / 0.0254
    assert v[:, 0].min() == pytest.approx(0) and v[:, 0].max() == pytest.approx(21)
    assert v[:, 1].max() == pytest.approx(1)


def test_a_component_with_a_material_paints_its_unpainted_faces(tmp_path):
    ids = Ids()
    tile = polygon_entities(ids, 50, [square(0, 0, 10)])
    model = polygon_entities(ids, 1, [square(0, 0, 1)], placements=placement(ids, 50, origin=(50, 0, 0), mat=901))
    path = write_skp(tmp_path / "paint.skp", model, [("Tile", tile)], [(901, "Blue", (0, 0, 255))])
    parts = {p.name: p for p in skp_native.load(path).parts}
    assert parts["Blue"].color == (0, 0, 255) and len(parts["Blue"].faces) == 2
    assert parts["Default"].color == skp_native.DEFAULT_COLOUR


def test_without_the_sdk_new_skp_files_open_with_the_built_in_reader(monkeypatch, tmp_path):
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)
    ids = Ids()
    path = write_skp(tmp_path / "plain.skp", polygon_entities(ids, 1, [square(0, 0, 100)]))
    prj = Project()
    m = prj.import_model(path)
    assert sum(len(p.faces) for p in m.parts) == 2


def test_an_old_skp_file_without_the_sdk_asks_for_the_sdk_not_a_plain_error(monkeypatch, tmp_path):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "skp_open", False)  # the old path: the SDK is required
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)
    old = tmp_path / "old.skp"
    old.write_bytes(b"\xff\xfeS\x00k\x00e\x00t\x00c\x00h\x00U\x00p\x00" + bytes(200))  # not a ZIP: SketchUp 2020-
    with pytest.raises(skp.SketchUpUnavailable, match="2020 or older"):
        Project().import_model(old)  # not wrapped as "Could not read …", so the window can show the set-up steps


CHURCH = Path.home() / "Downloads" / "Telegram Desktop" / "ST_PETER_CHURCH.skp"


@pytest.mark.skipif(not CHURCH.is_file(), reason="the user's own SketchUp 2024 file is not on this computer")
def test_a_real_sketchup_2024_file_reads(monkeypatch):
    m = skp_native.load(CHURCH)
    v = np.vstack([p.vertices for p in m.parts])
    size = v.max(0) - v.min(0)
    assert sum(len(p.faces) for p in m.parts) > 4_000_000
    assert 80 < size[0] < 110 and 30 < size[1] < 50 and 25 < size[2] < 40  # a church, in metres


# ---------------------------------------------------------------- where the model is on Earth (Add Location)
def attribute_dicts(dicts):
    """Attribute dictionaries as SketchUp keeps them in an ID box: {name: {key: value}}."""
    def value(v):
        if isinstance(v, bool):
            return rec(0x38AA, bytes([v]))
        if isinstance(v, float):
            return rec(0x38A9, struct.pack("<d", v))
        if isinstance(v, int):
            return rec(0x38A7, struct.pack("<i", v))
        return rec(0x38AD, v.encode())
    body = b""
    for name, items in dicts.items():
        kv = b"".join(rec(0x36B6, k.encode()) + rec(0x38A4, value(v)) for k, v in items.items())
        body += rec(0x36B3, rec(0x36B0) + rec(0x36B4, name.encode()) + rec(0x36B5, kv) + rec(0x36B7, bytes(4)))
    return rec(0x05DD, rec(0x36B1, rec(0x36B2, body)))


def with_attributes(entities, key, dicts):
    """The entities record with *dicts* kept on its owner (the model, or a component definition)."""
    old = header(key)
    body = entities[6:]
    assert body.startswith(old)
    new = rec(0x07D0, rec(0x05DC, rec(0x05DE, ref(key)) + attribute_dicts(dicts)) + rec(0x07D3, bytes([6])))
    return rec(0x1388, new + body[len(old):])


def geo(lat, lon, uses=True, ground=5.5):
    return {"GeoReference": {"GeoReferenceNorthAngle": 0.1557, "Latitude": lat, "LocationSource": "Add Location",
                             "Longitude": lon, "ModelTranslationX": -1.385, "ModelTranslationY": 0.2976,
                             "ModelTranslationZ": -ground / 0.0254, "UsesGeoReferencing": uses,
                             "ZValueCentered": True},
            "temp": {"temp": 0}}


def test_the_place_a_sketchup_file_was_given_is_read_from_the_model_not_from_its_components(tmp_path):
    ids = Ids()
    part = with_attributes(polygon_entities(ids, 7, [square(0, 0, 50)]), 7, geo(40.0183, -105.2421))  # Boulder
    model = with_attributes(polygon_entities(ids, 1, [square(0, 0, 100)]), 1, geo(1.55152, 110.35808))
    path = write_skp(tmp_path / "placed.skp", model, definitions=[("Part", part)])
    g = skp_native.geo_location(path)
    assert g["lat"] == pytest.approx(1.55152) and g["lon"] == pytest.approx(110.35808)
    assert g["elevation"] == pytest.approx(5.5) and g["source"] == "Add Location"
    assert skp_native.load(path).parts  # the model still reads as before
    only_part = write_skp(tmp_path / "part.skp", polygon_entities(Ids(), 1, [square(0, 0, 100)]),
                          definitions=[("Part", part)])
    assert skp_native.geo_location(only_part) is None
    unused = write_skp(tmp_path / "unused.skp",
                       with_attributes(polygon_entities(Ids(), 1, [square(0, 0, 100)]), 1,
                                       geo(1.55, 110.35, uses=False)))
    assert skp_native.geo_location(unused) is None


def test_importing_a_placed_sketchup_file_puts_the_design_on_earth(tmp_path):
    pytest.importorskip("pyproj")
    ids = Ids()
    model = with_attributes(polygon_entities(ids, 1, [square(0, 0, 100)]), 1, geo(1.55152, 110.35808))
    path = write_skp(tmp_path / "placed.skp", model)
    prj = Project()
    prj.new_scene()
    m = prj.import_model(path)
    # the 100-inch square stands centred on the drawing's origin, so SketchUp's origin is 1.27 m south-west
    lon, lat, h = prj.geo_frame().lonlat([[-1.27, -1.27, 0.0]])[0]
    assert (lat, lon) == pytest.approx((1.55152, 110.35808), abs=1e-8) and h == pytest.approx(5.5)
    assert "SketchUp's location" in prj.location_note and m.name == "placed"
    first = prj.location
    prj.import_model(path)  # a place already set is kept
    assert prj.location is first


@pytest.mark.skipif(not CHURCH.is_file(), reason="the user's own SketchUp 2024 file is not on this computer")
def test_the_real_sketchup_file_knows_it_is_in_kuching():
    g = skp_native.geo_location(CHURCH)
    assert g["lat"] == pytest.approx(1.55152, abs=1e-5) and g["lon"] == pytest.approx(110.35808, abs=1e-5)
