"""IFC, FBX and web page export, the section cut as a drawing, SVG import (ui/more_files.py and its engines).

The IFC and FBX files are read back here with small readers of our own, written from the formats and not from the
writers, so a wrong count, a missing line or a shifted coordinate shows."""
import base64
import json
import math
import re
import struct
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import (export_nodes, fbx_export, ifc_export, section_export, svg_import, web_export)
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import OLD_COLORS, ModelObject, Project, SurfaceTexture
from postterra_sketchmapper.roofs import RoofSpec

UGLY = "Café's \"東京\" \\ 🏠 </script><b>&amp;"


# =========================================================================== designs
def _cube(size=1.0):
    V = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float) * size - [size / 2, size / 2, 0]
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2],
                  [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return V, F


def _add_model(prj, name="Crate", at=(20.0, 5.0, 0.0), textured=False, matrix=None):
    V, F = _cube(2.0)
    part = MeshPart(V, F, name="part", color=(10, 200, 30))
    if textured:
        img = np.zeros((4, 8, 3), np.uint8)
        img[:2] = (250, 0, 0)
        part = MeshPart(V, F, uv=V[:, :2], image=img, name="part")
    m = np.eye(4) if matrix is None else np.array(matrix, float)
    m[:3, 3] = at
    prj.models.append(ModelObject(prj._next_model_id(), name, [part], m))
    return prj.models[-1]


@pytest.fixture
def design():
    """A block with a courtyard, a block with a gable roof of its own, a shaped solid, and a model."""
    prj = Project()
    prj.title = "Test design"
    court = Polygon(box(0, 0, 10, 8).exterior, [box(3, 3, 6, 5).exterior])
    prj.add_building(court, 4.0, base_z=1.0)
    prj.add_building(box(20, 10, 28, 16), 3.0, base_z=0.0)
    prj.set_roof(2, RoofSpec(kind="gable"))
    prj.add_building(box(40, 0, 44, 4), 5.0, base_z=0.0)
    prj.push_pull_face(3, (44, 2, 2.5), (1, 0, 0), 1.5)  # the east wall pulled out
    prj.rename_building(1, UGLY)
    _add_model(prj)
    assert prj.building(2).roof is not None
    return prj


# =========================================================================== reading IFC
def _args(s):
    """The arguments of a STEP line as nested lists of raw words."""
    out, at = [], 0

    def skip_string(i):
        while True:
            i = s.index("'", i + 1)
            if s[i + 1:i + 2] != "'":
                return i + 1
            i += 1

    stack = [out]
    word = ""
    while at < len(s):
        c = s[at]
        if c == "'":
            end = skip_string(at)
            word += s[at:end]
            at = end
            continue
        if c == "(":
            new = []
            if word:  # a typed value: IFCLABEL('x')
                new.append(word)
                word = ""
            stack[-1].append(new)
            stack.append(new)
        elif c in ",)":
            if word:
                stack[-1].append(word)
                word = ""
            if c == ")":
                stack.pop()
        else:
            word += c
        at += 1
    if word:
        out.append(word)
    return out


def _unstep(s):
    assert s[0] == s[-1] == "'"
    s = s[1:-1].replace("''", "'")
    s = re.sub(r"\\X4\\([0-9A-F]+)\\X0\\", lambda m: bytes.fromhex(m[1]).decode("utf-32-be"), s)
    s = re.sub(r"\\X2\\([0-9A-F]+)\\X0\\", lambda m: bytes.fromhex(m[1]).decode("utf-16-be"), s)
    return s.replace("\\\\", "\\")


class Ifc:
    COUNT = {"IFCPROJECT": 9, "IFCSITE": 14, "IFCBUILDING": 12, "IFCBUILDINGSTOREY": 10, "IFCWALL": 9, "IFCSLAB": 9,
             "IFCBUILDINGELEMENTPROXY": 9, "IFCDOOR": 13, "IFCWINDOW": 13, "IFCPILE": 10, "IFCSPACE": 11, "IFCROOF": 9,
             "IFCTRIANGULATEDFACESET": 5, "IFCSTYLEDITEM": 3, "IFCEXTRUDEDAREASOLID": 4, "IFCMAPCONVERSION": 8,
             "IFCPROJECTEDCRS": 7, "IFCOWNERHISTORY": 8, "IFCPERSON": 8, "IFCRELAGGREGATES": 6,
             "IFCRELCONTAINEDINSPATIALSTRUCTURE": 6, "IFCRELDEFINESBYPROPERTIES": 6, "IFCELEMENTQUANTITY": 6,
             "IFCGEOMETRICREPRESENTATIONCONTEXT": 6, "IFCGEOMETRICREPRESENTATIONSUBCONTEXT": 10,
             "IFCSURFACESTYLERENDERING": 9, "IFCQUANTITYAREA": 5, "IFCSHAPEREPRESENTATION": 4, "IFCMATERIAL": 3,
             "IFCGEOGRAPHICELEMENT": 9, "IFCCOLUMN": 9, "IFCLOCALPLACEMENT": 2, "IFCUNITASSIGNMENT": 1}

    def __init__(self, path):
        raw = path.read_bytes()
        raw.decode("ascii")
        text = raw.decode("ascii")
        assert text.startswith("ISO-10303-21;\nHEADER;") and text.endswith("ENDSEC;\nEND-ISO-10303-21;\n")
        assert "FILE_SCHEMA(('IFC4'));" in text
        self.rows = {}
        for line in text.split("DATA;\n")[1].split("ENDSEC;")[0].splitlines():
            m = re.fullmatch(r"#(\d+)=([A-Z0-9]+)\((.*)\);", line)
            assert m, line
            assert int(m[1]) not in self.rows
            self.rows[int(m[1])] = (m[2], _args(m[3]))
        for n, (kind, args) in self.rows.items():
            assert len(args) == self.COUNT.get(kind, len(args)), (kind, args)
            for ref in self.refs(args):
                assert ref in self.rows, f"#{n} {kind} uses #{ref}, which is not there"
                assert ref < n
        ids = [_unstep(a[0]) for k, a in self.rows.values() if k.startswith(("IFCREL", "IFCPROPERTYSET", "IFCELEMENTQ"))
               or len(a) > 7 and a[0].startswith("'") and len(a[0]) == 24]
        assert len(ids) == len(set(ids)) and ids
        assert all(re.fullmatch(r"[0-3][0-9A-Za-z_$]{21}", i) for i in ids)

    def refs(self, args):
        for a in args:
            if isinstance(a, list):
                yield from self.refs(a)
            elif re.fullmatch(r"#\d+", a):
                yield int(a[1:])

    def all(self, kind):
        return [(n, a) for n, (k, a) in self.rows.items() if k == kind.upper()]

    def get(self, ref):
        return self.rows[int(ref[1:])]

    def xyz(self, ref):
        return np.array([float(c) for c in self.get(ref)[1][0]])

    def origin(self, placement):
        """Where a placement is in the world (nothing is turned)."""
        out = np.zeros(3)
        while placement != "$":
            parent, axes = self.get(placement)[1]
            assert self.get(axes)[1][1:] == ["$", "$"]
            out += self.xyz(self.get(axes)[1][0])
            placement = parent
        return out

    def shapes(self, args):
        """[(kind, args)] of an element's items and the element's own zero."""
        rep = self.get(args[6])[1]
        items = self.get(rep[2][0])[1]
        return [self.get(i) for i in items[3]], self.origin(args[5]), items[2]

    def faces(self, args):
        """(V, F) of an element made of face sets, in the world."""
        V, F, at = [], [], 0
        items, o, kind = self.shapes(args)
        assert kind == "'Tessellation'"
        for k, a in items:
            assert k == "IFCTRIANGULATEDFACESET"
            v = np.array(self.get(a[0])[1][0], float)
            f = np.array(a[3], int)
            assert f.min() == 1 and f.max() == len(v)
            V.append(v + o)
            F.append(f - 1 + at)
            at += len(v)
        return np.vstack(V), np.vstack(F)

    def quantities(self, element):
        out = {}
        for _n, a in self.all("IfcRelDefinesByProperties"):
            if a[4] == [f"#{element}"] and self.get(a[5])[0] == "IFCELEMENTQUANTITY":
                q = self.get(a[5])[1]
                out[_unstep(q[2])] = {_unstep(self.get(r)[1][0]): float(self.get(r)[1][3]) for r in q[5]}
        return out

    def colour_of(self, item):
        style = next(a for _n, a in self.all("IfcStyledItem") if a[0] == item)
        look = self.get(self.get(style[1][0])[1][2][0])[1]
        return [round(float(c) * 255) for c in self.get(look[0])[1][1:]]


def test_ifc_has_every_thing_at_its_place(design, tmp_path):
    counts = ifc_export.export_ifc(design, tmp_path / "a.ifc")
    f = Ifc(tmp_path / "a.ifc")
    assert counts == {"IfcBuildingElementProxy": 4}
    rows = {_unstep(a[7]): (n, a) for n, a in f.all("IfcBuildingElementProxy")}
    assert set(rows) == {"building 1", "building 2", "building 3", "model 1"}
    n, a = rows["building 1"]
    assert _unstep(a[2]) == UGLY
    # the block with the courtyard: an extruded outline with its hole
    ((kind, solid),), o, rep = f.shapes(a)
    assert (kind, rep) == ("IFCEXTRUDEDAREASOLID", "'SweptSolid'") and float(solid[3]) == 4.0
    kind, profile = f.get(solid[0])
    assert kind == "IFCARBITRARYPROFILEDEFWITHVOIDS" and len(profile[3]) == 1

    def ring(ref):
        pts = [f.xyz(p) for p in f.get(ref)[1][0]]
        assert len(pts[0]) == 2 and np.allclose(pts[0], pts[-1])
        return np.array(pts) + o[:2]

    assert Polygon(ring(profile[2]), [ring(profile[3][0])]).symmetric_difference(design.building(1).polygon).area < 1e-9
    assert o[2] == 1.0
    q = f.quantities(n)["PostTerra_Quantities"]
    assert q["Height"] == 4 and q["FootprintArea"] == 74 and q["Volume"] == 74 * 4
    assert q["SurfaceArea"] == pytest.approx(2 * 74 + (36 + 10) * 4)
    # the pushed-out solid and the one with a roof: closed, so they have a volume
    n, a = rows["building 3"]
    V, F = f.faces(a)
    assert np.allclose([V.min(0), V.max(0)], [[40, 0, 0], [45.5, 4, 5]])
    assert f.quantities(n)["PostTerra_Quantities"]["Volume"] == pytest.approx(5.5 * 4 * 5)
    n, a = rows["building 2"]
    V, F = f.faces(a)
    roof = design.building(2).roof.solid
    assert V[:, 2].max() == pytest.approx(roof.vertices[:, 2].max(), abs=1e-5)
    want = 8 * 6 * 3 + roof.volume()
    got = f.quantities(n)["PostTerra_Quantities"].get("Volume")
    assert got is None or got == pytest.approx(want, rel=1e-3)
    assert got is not None or not roof.is_closed()
    # the model, in its own colour
    n, a = rows["model 1"]
    V, F = f.faces(a)
    assert np.allclose([V.min(0), V.max(0)], [[19, 4, 0], [21, 6, 2]])
    assert len(F) == 12 and f.quantities(n)["PostTerra_Quantities"]["Volume"] == pytest.approx(8)
    item = f.get(f.get(f.get(a[6])[1][2][0])[1][3][0])
    assert item[1][2] == ".T."
    assert f.colour_of(f.get(f.get(a[6])[1][2][0])[1][3][0]) == [10, 200, 30]
    # one storey holds them all
    ((_n, held),) = f.all("IfcRelContainedInSpatialStructure")
    assert len(held[4]) == 4 and f.get(held[5])[0] == "IFCBUILDINGSTOREY"


def test_ifc_roof_colour_kept_when_asked(design, tmp_path):
    ifc_export.export_ifc(design, tmp_path / "a.ifc", keep_colours=True)
    f = Ifc(tmp_path / "a.ifc")
    assert not f.all("IfcExtrudedAreaSolid")
    a = next(a for _n, a in f.all("IfcBuildingElementProxy") if a[7] == "'building 1'")
    items = f.get(f.get(a[6])[1][2][0])[1][3]
    assert {tuple(f.colour_of(i)) for i in items} == {design.colors[k] for k in design.colors}
    V, F = f.faces(a)
    assert export_nodes.is_closed(export_nodes.welded(V, F)[1])
    assert export_nodes.volume(V, F) == pytest.approx(74 * 4)


def test_ifc_types_chosen_and_guessed(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 6, 0.2), 3.0, base_z=0)  # a wall by its shape
    prj.add_building(box(0, 0, 6, 5), 0.15, base_z=0)  # a slab
    prj.add_building(box(8, 0, 8.4, 0.4), 3.0, base_z=0)  # a column
    prj.add_building(box(10, 0, 20, 8), 6.0, base_z=0)
    prj.rename_building(4, "Wall Street 9")
    prj.add_building(box(30, 0, 40, 8), 6.0, base_z=0)
    _add_model(prj, "Front door 2")
    _add_model(prj, "Thing")
    for cls in ifc_export.TYPES:  # each class writes a line with the right number of values
        ifc_export.set_types(prj, [("building", 5)], cls)
        counts = ifc_export.export_ifc(prj, tmp_path / "t.ifc")
        f = Ifc(tmp_path / "t.ifc")
        (tag,) = [a for k in (cls.upper(),) for _n, a in f.all(k) if a[7] in ("'building 5'", "'Building 5'")]
        assert counts[cls] == len(f.all(cls))
        assert len(tag) >= 8
    ifc_export.set_types(prj, [("building", 5), ("model", 2)], "IfcWindow")
    assert ifc_export.export_ifc(prj, tmp_path / "t.ifc") == {
        "IfcWall": 1, "IfcSlab": 1, "IfcColumn": 1, "IfcBuildingElementProxy": 1, "IfcDoor": 1, "IfcWindow": 2}
    f = Ifc(tmp_path / "t.ifc")
    ((n, wall),) = f.all("IfcWall")
    assert f.quantities(n)["Qto_WallBaseQuantities"] == {
        "Height": 3, "GrossFootprintArea": 1.2, "NetVolume": 3.6, "Length": 6, "Width": 0.2}
    assert ifc_export.types_from_doc(json.loads(json.dumps(ifc_export.types_to_doc(prj.ifc_types)))) == prj.ifc_types
    assert ifc_export.types_from_doc([["building", "x", "IfcWall"], ["building", 1, "IfcSofa"], 3]) == {}
    assert ifc_export.set_types(prj, [("building", 5)], None) == 1 and ("building", 5) not in prj.ifc_types
    with pytest.raises(ValueError):
        ifc_export.set_types(prj, [("building", 5)], "IfcNonsense")


def test_ifc_storeys_rooms_and_hidden_things(tmp_path):
    prj = Project()
    ground = prj.add_storey("Ground Floor", 3.0)
    first = prj.add_storey("Étage 1", 3.0)
    prj.add_building(box(0, 0, 10, 8), 3.0, storey_id=ground.id, base_z=0)
    prj.add_building(box(0, 0, 10, 8), 3.0, storey_id=first.id, base_z=3)
    slab = prj.add_floor_slab(first.id, box(0, 0, 10, 8))
    prj.add_room((20, 0), (25, 4), base_z=0.0)
    _add_model(prj, "Chair", at=(2, 2, 3.1))
    prj.add_layer("Off")
    _add_model(prj, "Hidden").layer = "Off"
    prj.set_layer_visible("Off", False)
    counts = ifc_export.export_ifc(prj, tmp_path / "s.ifc")
    f = Ifc(tmp_path / "s.ifc")
    assert counts["IfcFurniture"] == 1 and counts["IfcSpace"] == 1 and counts["IfcWall"] >= 1
    assert "Hidden" not in (tmp_path / "s.ifc").read_text()
    floors = {f"#{n}": (_unstep(a[2]), float(a[9])) for n, a in f.all("IfcBuildingStorey")}
    assert set(floors.values()) == {("Ground Floor", 0.0), ("Étage 1", 3.0)}
    where = {_unstep(f.get(e)[1][7]): floors[a[5]][0] for _n, a in f.all("IfcRelContainedInSpatialStructure")
             for e in a[4]}
    assert where["building 1"] == "Ground Floor" and where["building 2"] == "Étage 1" == where["model 1"]
    assert where[f"building {slab.id}"] == "Étage 1"
    a = next(a for _n, a in f.all("IfcSlab") if a[7] == f"'building {slab.id}'")
    assert f.origin(a[5])[2] == pytest.approx(2.85)  # its top is at the level
    ((n, space),) = f.all("IfcSpace")
    room = prj.rooms[0]
    assert f.quantities(n)["Qto_SpaceBaseQuantities"]["NetFloorArea"] == pytest.approx(room.area())
    held = next(a for _n, a in f.all("IfcRelAggregates") if f"#{n}" in a[5])
    assert floors[held[4]][0] == "Ground Floor"


def test_ifc_place_on_earth_and_steady_ids(design, tmp_path):
    design.set_location(lat=1.5533, lon=110.3592, elevation=8.0, north=30.0)
    ifc_export.export_ifc(design, tmp_path / "a.ifc")
    f = Ifc(tmp_path / "a.ifc")
    ((_n, site),) = f.all("IfcSite")
    for part, want in ((site[9], 1.5533), (site[10], 110.3592)):
        d, m, s, u = map(int, part)
        assert d + m / 60 + (s + u / 1e6) / 3600 == pytest.approx(want, abs=1e-8)
    ((_n, conv),) = f.all("IfcMapConversion")
    e, n, h, cx, cy, k = map(float, conv[2:])
    frame = design.geo_frame()
    p = np.array([25.0, 40.0, 2.0])  # a point of the design, moved to the map as a BIM program does it
    turned = np.array([cx * p[0] - cy * p[1], cy * p[0] + cx * p[1]]) * k + (e, n)
    assert np.allclose(turned, frame.projected([p])[0, :2], atol=2e-3) and h + p[2] == pytest.approx(
        frame.projected([p])[0, 2])
    assert f.get(conv[1])[1][0] == f"'EPSG:{frame.epsg}'"
    north = np.array(f.get(f.all("IfcGeometricRepresentationContext")[0][1][5])[1][0], float)
    assert np.allclose(north, [-0.5, math.cos(math.radians(30))], atol=1e-3)

    def ids(path):
        return {a[7]: a[0] for _n, a in Ifc(path).all("IfcBuildingElementProxy")}

    design.add_building(box(60, 0, 70, 10), 3.0)
    ifc_export.export_ifc(design, tmp_path / "b.ifc")
    a, b = ids(tmp_path / "a.ifc"), ids(tmp_path / "b.ifc")
    assert len(b) == len(a) + 1 and a.items() <= b.items()
    assert ifc_export._angle(-0.5) == "(0,-30,0,0)"


def test_nothing_to_export(tmp_path):
    prj = Project()
    for write in (ifc_export.export_ifc, fbx_export.export_fbx, web_export.export_html):
        with pytest.raises(ValueError, match="nothing to export"):
            write(prj, tmp_path / "x")
    assert not list(tmp_path.glob("x*"))


def test_the_buildings_are_there_when_their_3d_model_is_not_built(design, tmp_path):
    design.clear_3d()
    assert design.building_mesh is None
    assert ifc_export.export_ifc(design, tmp_path / "a.ifc") == {"IfcBuildingElementProxy": 4}
    assert design.building_mesh is None
    Ifc(tmp_path / "a.ifc")


# =========================================================================== reading FBX
def read_fbx(data):
    assert data[:23] == b"Kaydara FBX Binary  \x00\x1a\x00"
    (version,) = struct.unpack_from("<I", data, 23)
    assert version == 7400

    def prop(at):
        c = chr(data[at])
        at += 1
        one = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}.get(c)
        if one:
            return struct.unpack_from(one, data, at)[0], at + struct.calcsize(one)
        if c in "SR":
            (n,) = struct.unpack_from("<I", data, at)
            return data[at + 4:at + 4 + n], at + 4 + n
        n, coded, size = struct.unpack_from("<III", data, at)
        raw = data[at + 12:at + 12 + size]
        a = np.frombuffer(zlib.decompress(raw) if coded else raw, {"d": "<f8", "i": "<i4", "l": "<i8", "f": "<f4"}[c])
        assert len(a) == n
        return a, at + 12 + size

    def node(at):
        end, count, size, n = struct.unpack_from("<IIIB", data, at)
        if end == 0:
            assert data[at:at + 13] == b"\x00" * 13
            return None, at + 13
        name = data[at + 13:at + 13 + n].decode()
        at += 13 + n
        stop, props = at + size, []
        for _ in range(count):
            p, at = prop(at)
            props.append(p)
        assert at == stop
        kids = []
        while at < end:
            kid, at = node(at)
            if kid is None:
                break
            kids.append(kid)
        assert at == end
        return SimpleNamespace(name=name, props=props, kids=kids), end

    rows, at = [], 27
    while True:
        n, at = node(at)
        if n is None:
            break
        rows.append(n)
    tail = data[at:]
    assert tail[:16].hex() == "fabcab09d0c8d466b176fb831cf7267e" and tail[-16:].hex() == "f85a8c6adef5d97eece90ce3758f290b"
    assert len(data) % 16 == (4 + 120 + 16) % 16  # the version starts on a 16-byte line
    return {n.name: n for n in rows}


def _kid(n, name):
    return next(k for k in n.kids if k.name == name)


def _p70(n):
    return {p.props[0].decode(): p.props[4:] for p in _kid(n, "Properties70").kids}


def test_fbx_read_back(design, tmp_path):
    design.colors = dict(OLD_COLORS)  # walls, roof and underside each a material of their own
    img = np.zeros((4, 4, 4), np.uint8)
    img[..., 3] = 255
    img[0, 0] = (255, 0, 0, 0)
    design.building_textures[3] = {"walls": SurfaceTexture(img, 2.0, 2.0, "see-through")}
    _add_model(design, "Crate", at=(30, 30, 0), textured=True)
    assert fbx_export.export_fbx(design, tmp_path / "a.fbx") == 5
    f = read_fbx((tmp_path / "a.fbx").read_bytes())
    g = {k: v[0] for k, v in _p70(f["GlobalSettings"]).items()}
    assert g["UnitScaleFactor"] == 100.0  # centimetres in a unit
    assert (g["UpAxis"], g["UpAxisSign"], g["FrontAxis"], g["FrontAxisSign"], g["CoordAxis"], g["CoordAxisSign"]) == (
        2, 1, 1, -1, 0, 1)
    objects = {o.props[0]: o for o in f["Objects"].kids}
    assert len(objects) == len(f["Objects"].kids)
    links = [c.props for c in f["Connections"].kids]
    assert all(c[1] in objects and (c[2] == 0 or c[2] in objects) for c in links)
    counts = {k.props[0].decode(): _kid(k, "Count").props[0] for k in f["Definitions"].kids if k.name == "ObjectType"}
    for kind in ("Geometry", "Model", "Material", "Texture", "Video"):
        assert counts[kind] == sum(o.name == kind for o in objects.values())
    models = {o.props[1].split(b"\x00\x01")[0].decode(): i for i, o in objects.items() if o.name == "Model"}
    assert set(models) == {UGLY, "Building 2", "Building 3", "Crate", "Crate (2)"}

    def mesh(name):
        mid = models[name]
        ((gid,),) = [[c[1]] for c in links if c[2] == mid and objects[c[1]].name == "Geometry"],
        geo = objects[gid[0] if isinstance(gid, list) else gid]
        V = _kid(geo, "Vertices").props[0].reshape(-1, 3) + np.array(_p70(objects[mid])["Lcl Translation"])
        i = _kid(geo, "PolygonVertexIndex").props[0].reshape(-1, 3).copy()
        assert (i[:, 2] < 0).all() and (i[:, :2] >= 0).all()
        i[:, 2] = ~i[:, 2]
        N = _kid(_kid(geo, "LayerElementNormal"), "Normals").props[0].reshape(-1, 3, 3)
        mats = [objects[c[1]] for c in links if c[2] == mid and objects[c[1]].name == "Material"]
        return geo, V, i, N, mats

    V0, F0 = design.building_mesh.vertices, design.building_mesh.faces
    for name, bid in ((UGLY, 1), ("Building 2", 2), ("Building 3", 3)):
        geo, V, i, N, mats = mesh(name)
        mine = V0[F0[design.building_mesh.building_ids == bid]]
        assert np.allclose(np.sort(V[i].reshape(-1, 9), axis=0), np.sort(mine.reshape(-1, 9), axis=0), atol=1e-6)
        t = V[i]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        assert np.allclose(N, n[:, None], atol=1e-6)  # flat walls: the face's own normal at each corner
        which = _kid(_kid(geo, "LayerElementMaterial"), "Materials").props[0]
        assert len(which) == len(i) and which.max() == len(mats) - 1 == 2
    # the pictures are in the file and connected to the materials that show them
    pngs = [_kid(o, "Content").props[0] for o in objects.values() if o.name == "Video"]
    assert len(pngs) == 2 and all(p.startswith(b"\x89PNG") for p in pngs)
    uses = [(objects[c[1]].name, objects[c[2]].name, c[3]) for c in links if c[0] == b"OP"]
    assert sorted(uses) == [("Texture", "Material", b"DiffuseColor")] * 2 + [("Texture", "Material", b"TransparentColor")]
    geo, V, i, N, mats = mesh("Crate (2)")
    uv = _kid(geo, "LayerElementUV")
    got = _kid(uv, "UV").props[0].reshape(-1, 2)[_kid(uv, "UVIndex").props[0]].reshape(-1, 3, 2)
    assert np.allclose(got, (V[i] - (30, 30, 0))[..., :2], atol=1e-6)  # this cube's uv are its x, y
    _geo, V, *_ = mesh("Crate")
    assert np.allclose([V.min(0), V.max(0)], [[19, 4, 0], [21, 6, 2]])


def test_normals_are_smooth_round_a_cylinder_and_crisp_at_its_rim():
    from postterra_sketchmapper.solid import Solid

    v, f, _o = Solid.from_prism(Point(0, 0).buffer(2, quad_segs=12), 0, 3).triangles()
    n = export_nodes.corner_normals(v, f)
    p = v[f]
    side = np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2]) < 1e-9
    out = p[side] * (1, 1, 0)
    out /= np.linalg.norm(out, axis=2, keepdims=True)
    assert ((n[side] * out).sum(axis=2) > 0.9999).all()
    assert np.allclose(np.abs(n[~side][..., 2]), 1)


def test_mirrored_and_broken_models(design, tmp_path):
    flip = np.diag([-1.0, 1, 1, 1])
    _add_model(design, "Mirror", at=(50, 50, 0), matrix=flip)
    V, F = _cube()
    V[0] = np.nan
    design.models.append(ModelObject(design._next_model_id(), "Broken", [MeshPart(V, np.vstack([F, [0, 0, 1]]))],
                                     np.eye(4)))
    design.models.append(ModelObject(design._next_model_id(), "Empty", [MeshPart(np.zeros((0, 3)),
                                                                                 np.zeros((0, 3), int))], np.eye(4)))
    nodes = {n.name: n for n in export_nodes.scene_nodes(design)}
    assert "Empty" not in nodes and len(nodes["Broken"].mesh()[1]) < 12
    assert export_nodes.volume(*nodes["Mirror"].mesh()) == pytest.approx(8)  # its faces still look out
    ifc_export.export_ifc(design, tmp_path / "a.ifc")
    f = Ifc(tmp_path / "a.ifc")
    n = next(n for n, a in f.all("IfcBuildingElementProxy") if a[2] == "'Broken'")
    assert "Volume" not in f.quantities(n)["PostTerra_Quantities"]
    read_fbx((fbx_export.export_fbx(design, tmp_path / "a.fbx"), (tmp_path / "a.fbx").read_bytes())[1])
    web_export.export_html(design, tmp_path / "a.html")


# =========================================================================== the web page
def _web_parts(path):
    page = path.read_text(encoding="utf-8")
    info = json.loads(re.search(r'id="info">(.*?)</script>', page, re.S)[1])
    raw = zlib.decompress(base64.b64decode(re.search(r'id="data">(.*?)</script>', page, re.S)[1]))
    return page, info, raw


def test_web_page_is_one_safe_file(design, tmp_path):
    from lxml import html as lx

    design.title = UGLY
    design.description = "<img src=x onerror=alert(1)> @@DATA@@"
    _add_model(design, "Crate", at=(30, 30, 0), textured=True)
    size = web_export.export_html(design, tmp_path / "a.html")
    assert size == (tmp_path / "a.html").stat().st_size
    page, info, raw = _web_parts(tmp_path / "a.html")
    tree = lx.fromstring(page)
    assert tree.xpath("//title")[0].text == UGLY == tree.xpath("//h1")[0].text
    assert tree.xpath("//header/p")[0].text == design.description
    assert len(tree.xpath("//script")) == 3 and not tree.xpath("//img") and not tree.xpath("//b")
    assert not re.search(r"https?://|//cdn|fetch\(|XMLHttp|import ", page)
    assert "default-src 'none'" in page
    assert info["names"][0] == UGLY and len(info["names"]) == 5
    assert len(info["pictures"]) == 1 and info["pictures"][0].startswith("data:image/jpeg;base64,")
    mid = np.array([22.75, 16.5, 0])  # checked below: the corners are measured from the middle of the design
    got = {}
    for b in info["batches"]:
        pos = np.frombuffer(raw, "<f4", b["v"] * 3, b["pos"]).reshape(-1, 3)
        idx = np.frombuffer(raw, "<u4", b["n"], b["idx"])
        nor = np.frombuffer(raw, np.int8, b["v"] * 4, b["nor"]).reshape(-1, 4)
        assert idx.max() < b["v"] and np.allclose(np.linalg.norm(nor[:, :3] / 127, axis=1), 1, atol=0.02)
        assert sum(n for _i, _at, n in b["spans"]) == b["n"]
        for i, at, n in b["spans"]:
            got.setdefault(i, []).append(pos[idx[at:at + n]])
    middle = (design.scene_bounds()[0] + design.scene_bounds()[1]) / 2
    assert middle[0] == pytest.approx(mid[0], abs=1)
    for i, node in enumerate(export_nodes.scene_nodes(design)):
        V, F = node.mesh()
        p = np.vstack(got[i])
        assert len(p) == F.size
        assert np.allclose(p.max(0) - p.min(0), V.max(0) - V.min(0), atol=1e-4)
    n = info["lines"]["n"]
    assert n % 2 == 0 and n >= 2 * (24 + 12 + 12 + 12)


# =========================================================================== section cut
def _section(prj, origin, normal):
    prj.add_section_plane(origin, normal)


def test_section_cut_at_true_size(design, tmp_path):
    import ezdxf
    from lxml import etree

    with pytest.raises(ValueError, match="no section plane"):
        section_export.export_section(design, tmp_path / "a.svg")
    _section(design, (4.5, 0, 0), (1, 0, 0))  # across the courtyard of the first block
    d = section_export.cut_drawing(design)
    assert len(d.faces) == 2 and not d.lines
    assert all(len(p.exterior.coords) == 5 for _n, p in d.faces)  # plain rectangles, no stray corners
    # looking along +X: what is at high y is on the left, so x on the paper is -y
    assert sorted(p.bounds for _n, p in d.faces) == [pytest.approx((-8, 1, -5, 5)), pytest.approx((-3, 1, 0, 5))]
    for unit, k in (("mm", 1000), ("m", 1)):
        section_export.export_section(design, tmp_path / f"{unit}.dxf", unit)
        doc = ezdxf.readfile(tmp_path / f"{unit}.dxf")
        assert not doc.audit().errors and doc.units == (4 if unit == "mm" else 6)
        rings = doc.modelspace().query('LWPOLYLINE[layer=="CUT"]')
        assert len(rings) == 2 and all(r.closed for r in rings)
        assert sum(Polygon(r.get_points("xy")).area for r in rings) == pytest.approx(24 * k * k, rel=1e-6)
        assert len(doc.modelspace().query("HATCH")) == 2
        section_export.export_section(design, tmp_path / f"{unit}.svg", unit)
        root = etree.parse(str(tmp_path / f"{unit}.svg")).getroot()
        w = float(root.get("width").removesuffix("mm"))
        assert w == pytest.approx(8000 * 1.04, abs=0.1)
        assert float(root.get("viewBox").split()[2]) == pytest.approx(w / 1000 * k, rel=1e-4)
        assert root.find(".//{*}path/{*}title").text == UGLY


def test_level_cut_keeps_holes_and_reads_back_as_svg(design, tmp_path):
    _section(design, (0, 0, 1.5), (0, 0, -1))
    d = section_export.export_section(design, tmp_path / "plan.svg")
    by = {n: p for n, p in d.faces}
    assert by[UGLY].symmetric_difference(design.building(1).polygon).area < 1e-3
    assert len(by[UGLY].interiors) == 1
    assert by["Crate"].area == pytest.approx(4)
    drawing = svg_import.read_svg(tmp_path / "plan.svg")  # our own drawing, brought in again at 1:1
    assert drawing.real_size
    rows = svg_import.footprints(drawing, svg_import.PX)
    assert sorted(p.area for p, _n in rows) == pytest.approx(sorted(p.area for _n, p in d.faces), rel=1e-4)
    assert {n for _p, n in rows} == {n for n, _p in d.faces}


def test_section_that_misses_and_open_surfaces(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 4, 4), 3, base_z=0)
    _section(prj, (100, 0, 0), (1, 0, 0))
    with pytest.raises(ValueError, match="doesn't cut"):
        section_export.export_section(prj, tmp_path / "a.dxf")
    with pytest.raises(ValueError, match="svg or .dxf"):
        section_export.export_section(prj, tmp_path / "a.pdf")
    V = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 1], [-5, 5, 1]], float)
    prj.models.append(ModelObject(1, "Ground", [MeshPart(V, np.array([[0, 1, 2], [0, 2, 3]]))], np.eye(4)))
    prj.update_section_plane(1, origin=(2, 0, 0))
    d = section_export.export_section(prj, tmp_path / "a.dxf")
    assert [n for n, _q in d.lines] == ["Ground"] and len(d.faces) == 1
    q = d.lines[0][1]
    assert abs(q[-1] - q[0]) == pytest.approx([10, 1], abs=1e-3)


def test_sloping_section_is_measured_in_its_own_plane():
    prj = Project()
    prj.add_building(box(0, 0, 4, 4), 4, base_z=0)
    _section(prj, (2, 2, 2), (1, 0, 1))  # corner to corner: 4 by 4 times the square root of 2
    ((_n, p),) = section_export.cut_drawing(prj).faces
    assert p.area == pytest.approx(16 * math.sqrt(2), rel=1e-2)


# =========================================================================== SVG
def _svg(tmp_path, body, head='viewBox="0 0 100 100"'):
    p = tmp_path / "t.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {head}>{body}'
                 "</svg>", encoding="utf-8")
    return p


def _rows(tmp_path, body, head='viewBox="0 0 100 100"', scale=1.0, nest=False):
    d = svg_import.read_svg(_svg(tmp_path, body, head))
    return [p for p, _n in svg_import.footprints(d, scale, nest)], d


@pytest.mark.parametrize("body, area", [
    ('<rect x="10" y="10" width="20" height="30"/>', 600),
    ('<rect x="10" y="10" width="20" height="30" rx="5"/>', 600 - (4 - math.pi) * 25),
    ('<circle cx="50" cy="50" r="20"/>', math.pi * 400),
    ('<ellipse cx="50" cy="50" rx="20" ry="10"/>', math.pi * 200),
    ('<polygon points="0,0 10,0 10,10"/>', 50),
    ('<polyline points="0 0 10 0 10 10 0 10"/>', 100),
    ('<path d="M10 10h20v20h-20z"/>', 400),
    ('<path d="m10,10 20,0 0,20 -20,0"/>', 400),
    ('<path d="M0 0H10V10H0ZM2 2V8H8V2Z"/>', 64),  # the inner one runs the other way round: a hole
    ('<path d="M0 0H10V10H0ZM2 2H8V8H2Z"/>', 100),  # the same way round: filled by the nonzero rule
    ('<path fill-rule="evenodd" d="M0 0H10V10H0ZM2 2H8V8H2Z"/>', 64),
    ('<g style="fill-rule:evenodd"><path d="M0 0H10V10H0ZM2 2H8V8H2Z"/></g>', 64),
    ('<path d="M30 50a20 20 0 1 0 40 0a20 20 0 1 0-40 0z"/>', math.pi * 400),
    ('<path d="M30 50a20 20 0 1040 0a20 20 0 10-40 0z"/>', math.pi * 400),  # flags stuck together
    ('<path d="M30 50A10 10 0 0 1 70 50Z"/>', math.pi * 200),  # a radius too small to reach is made bigger
    ('<path d="M0 0Q50 100 100 0Z"/>', 100 * 100 / 3),
    ('<path d="M0 0Q25 50 50 0T100 0Z"/>', 2 * (50 * 50 / 3)),  # a wave: above and below
    ('<path d="M0 0C0 60 100 60 100 0Z"/>', 3600),
    ('<path d="M0 50C0 20 50 20 50 50S100 80 100 50Z"/>', 1800),
    ('<path d="M1e1 1E1H3e1V30H10Z"/>', 400),
    ('<rect width="50%" height="10"/>', 500),
    ('<g transform="translate(10 5) scale(2)"><rect width="5" height="5" transform="rotate(30 1 2)"/></g>', 100),
    ('<rect width="5" height="5" transform="matrix(2 0 0 3 1 1) skewX(20)"/>', 150),
    ('<defs><rect id="a" width="5" height="5"/></defs><use xlink:href="#a" x="3"/><use href="#a" x="30"/>', 50),
    ('<symbol id="s" viewBox="0 0 10 10"><rect width="10" height="10"/></symbol>'
     '<use href="#s" width="20" height="20"/>', 400),
    ('<svg x="10" y="10" width="20" height="20" viewBox="0 0 10 10"><rect width="5" height="10"/></svg>', 200),
    ('<style>.n{display:none} #b{fill:none}</style><rect class="n" width="9" height="9"/>'
     '<rect id="b" width="3" height="3"/>', 9),
    ('<g display="none"><rect width="9" height="9"/></g><rect width="2" height="2"/>'
     '<rect width="7" height="7" visibility="hidden"/>', 4),
])
def test_svg_shapes_have_the_right_area(tmp_path, body, area):
    rows, d = _rows(tmp_path, body)
    assert sum(p.area for p in rows) == pytest.approx(area, rel=4e-3)
    assert all(p.is_valid for p in rows)


def test_svg_sizes_units_and_the_right_way_up(tmp_path):
    d = svg_import.read_svg(_svg(tmp_path, '<path d="M0 0H20V10H10V20H0Z"/>', 'width="200mm" height="200mm" viewBox="0 0 100 100"'))
    assert d.real_size and d.unit_px == pytest.approx(2 * 96 / 25.4)
    (p, _n), = svg_import.footprints(d, svg_import.PX * 100)  # a drawing at 1:100
    assert p.bounds == pytest.approx((-2, -2, 2, 2)) and p.area == pytest.approx(12)
    assert not p.contains(Point(1, -1)) and p.contains(Point(1, 1))  # the notch is at the bottom right, as drawn
    d = svg_import.read_svg(_svg(tmp_path, '<rect width="1in" height="72pt"/>', ""))
    assert d.size() == pytest.approx((96, 96)) and not d.real_size
    d = svg_import.read_svg(_svg(tmp_path, '<rect width="10" height="10"/>',  # wider than the box: centred
                                 'width="400" height="100" viewBox="0 0 10 10"'))
    assert d.bounds() == pytest.approx((150, -100, 250, 0))


def test_svg_open_lines_text_and_nesting(tmp_path):
    body = ('<g fill="none" stroke="black"><path d="M0 0H50V50H0Z"/><path d="M10 10H40V40H10Z"/>'
            '<path d="M20 20H30V30H20Z"/><path d="M60 60L70 70L80 60"/><line x1="0" y1="0" x2="5" y2="5"/></g>'
            '<text x="5" y="5">Hi</text>')
    rows, d = _rows(tmp_path, body)
    assert svg_import.suggest_nest(d) and d.left_out == {"open lines": 2, "text": 1}
    assert len(rows) == 3
    rows, _d = _rows(tmp_path, body, nest=True)
    assert sorted(p.area for p in rows) == [100, 1600] and sum(len(p.interiors) for p in rows) == 1
    rows, _d = _rows(tmp_path, '<rect width="9" height="9"/><rect width="9" height="9"/>', nest=True)
    assert len(rows) == 1  # drawn twice
    rows, _d = _rows(tmp_path, '<path d="M0 0L10 10L10 0L0 10Z"/>')  # a bow tie: two triangles
    assert len(rows) == 2 and sum(p.area for p in rows) == pytest.approx(50)


def test_svg_that_means_harm(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    p = tmp_path / "bad.svg"

    def bad(text, match):
        p.write_text(text, encoding="utf-8")
        with pytest.raises(svg_import.SvgError, match=match):
            svg_import.read_svg(p)

    bad(f'<!DOCTYPE svg [<!ENTITY x SYSTEM "{secret.as_uri()}">]><svg><title>&x;</title></svg>', "outside entity")
    bad(f'<!DOCTYPE svg [<!ENTITY % x SYSTEM "{secret.as_uri()}"> %x;]><svg/>', "outside entity")
    bad('<!DOCTYPE svg [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><svg><title>&b;</title></svg>', "entities")
    bad("<html/>", "not an SVG")
    bad("<svg><rect></svg>", "not a good SVG")
    bad("", "not a good SVG")
    bad("<svg>" + "<g>" * 500 + "</g>" * 500 + "</svg>", "groups inside")
    bad('<svg><rect width="1e300" height="5" transform="scale(1e30)"/></svg>', "too big")
    copies = "".join(f'<g id="g{i}">' + f'<use href="#g{i - 1}"/>' * 20 + "</g>" for i in range(1, 12))
    bad(f'<svg><rect id="g0" width="1" height="1"/>{copies}</svg>', "too many shapes")
    bad('<svg><g id="a"><use href="#a"/></g></svg>', "too many shapes")
    with pytest.raises(svg_import.SvgError, match="Could not open"):
        svg_import.read_svg(tmp_path / "none.svg")
    p.write_text('<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd" '
                 '[<!ENTITY ns "http://www.w3.org/2000/svg">]><svg xmlns="&ns;"><rect width="3" height="3"/>'
                 '<path d="M0 0L5"/><path d="garbage"/><path d="L1 1 5 5 6 6Z"/><rect width="-3" height="nope"/>'
                 '<use href="http://x/y.svg#z"/></svg>')
    assert len(svg_import.read_svg(p).shapes) == 1  # as Illustrator writes them; broken shapes are left out


def test_svg_into_the_design(tmp_path):
    prj = Project()
    d = svg_import.read_svg(_svg(tmp_path, '<path id="o" d="M0 0H10V10H0ZM2 2V8H8V2Z"><title>Ring</title></path>'
                                           '<circle cx="50" cy="50" r="5"/>'))
    new = svg_import.add_to_project(prj, svg_import.footprints(d, 1.0), 2.5)
    assert [b.name for b in new] == ["Ring", ""] and len(new[0].polygon.interiors) == 1
    assert all(b.height == 2.5 for b in new)
    x0, y0, x1, y1 = np.array([b.polygon.bounds for b in new]).T
    assert min(x0) == pytest.approx(-max(x1), abs=1e-3)  # its middle at 0,0
    prj.push_pull_face(new[0].id, (*np.add(new[0].polygon.exterior.coords[0], 0)[:2], 2.5), (0, 0, 1), 1.0)
    assert prj.building(new[0].id).height == pytest.approx(3.5)
    prj.undo()
    prj.undo()
    assert not prj.buildings
    prj.redo()
    more = svg_import.add_to_project(prj, svg_import.footprints(d, 1.0), 1.0)
    assert min(b.polygon.bounds[0] for b in more) > max(b.polygon.bounds[2] for b in new)
    assert len({b.id for b in prj.buildings}) == 4
    with pytest.raises(svg_import.SvgError, match="no closed shapes"):
        svg_import.add_to_project(prj, [], 1.0)
    with pytest.raises(svg_import.SvgError):
        svg_import.footprints(d, 0)


# =========================================================================== the window
@pytest.fixture
def win(qapp, monkeypatch, tmp_path):
    from PySide6 import QtGui
    from postterra_sketchmapper import cad, gui

    w = gui.MainWindow()
    w.synchronous = True
    w.runs = {name: run for word, (name, run) in w._more_runners.items() if word == name}
    yield w
    w._may_close = lambda *a: True
    w.close()


def _menu(win, title):
    return next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title().replace("&", "") == title)


def test_window_menus_commands_and_dialogs(win, design, tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from postterra_sketchmapper.ui import more_files as mf

    texts = [a.text() for a in _menu(win, "File").actions()]
    assert texts.index("Import SVG drawing…") == 1 + next(i for i, t in enumerate(texts) if t.startswith("Import DXF"))
    assert texts.index("Export other formats") == 1 + texts.index("Export 3D model…")
    assert "Element type (IFC)…" in [a.text() for a in _menu(win, "Edit").actions()]
    for name in ("ifc", "fbx", "webpage"):
        with pytest.raises(RuntimeError, match="nothing to export"):
            win.runs[name](str(tmp_path / "x"))
    with pytest.raises(RuntimeError, match="no section plane"):
        win.runs["sectioncut"]("")
    with pytest.raises(RuntimeError, match="Select a building"):
        win.runs["ifctype"]("wall")

    win._project_opened(design)
    win.runs["ifc"](f'"{tmp_path / "a"}"')
    win.runs["fbx"](str(tmp_path / "a.fbx"))
    win.runs["webpage"](str(tmp_path / "a.html"))
    assert len(Ifc(tmp_path / "a.ifc").all("IfcBuildingElementProxy")) == 4
    read_fbx((tmp_path / "a.fbx").read_bytes())
    _web_parts(tmp_path / "a.html")

    win._refresh_building_list(select=[1])
    win.selected_models = {1}
    win.runs["ifctype"]("slab")
    assert design.ifc_types == {("building", 1): "IfcSlab", ("model", 1): "IfcSlab"}
    with pytest.raises(RuntimeError, match="no element type"):
        win.runs["ifctype"]("banana")
    monkeypatch.setattr(mf.ElementTypeDialog, "exec", lambda self: (self.box.setCurrentIndex(0), 1)[1])
    win.morefiles_element_type()
    assert design.ifc_types == {}
    dlg = mf.ElementTypeDialog(design, [("building", 1)], win)
    assert dlg.box.itemText(0) == "Automatic (Other building element)"
    assert "4 ×" in mf.IfcExportDialog(design, win).summary.text()

    design.add_section_plane((4.5, 0, 0), (1, 0, 0), name="A/B: 1")
    asked = {}

    def ask(_p, _title, name, filters):
        asked["name"] = name
        return str(tmp_path / "cut"), "DXF drawing in metres (*.dxf)"

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(ask))
    win.morefiles_export_section()
    assert asked["name"] == "A_B_ 1" and (tmp_path / "cut.dxf").exists()
    win.runs["sectioncut"](str(tmp_path / "cut.svg"))
    assert (tmp_path / "cut.svg").exists()


def test_window_svg_import_asks_for_the_size(win, tmp_path, monkeypatch):
    from postterra_sketchmapper.ui import more_files as mf

    p = _svg(tmp_path, '<path d="M0 0H800V600H0ZM200 200V400H400V200Z"/>', 'viewBox="0 0 800 600"')
    seen = []

    def run(dlg):
        assert dlg.by_width.isChecked() and "20.00 × 15.00 m" in dlg.summary.text()
        dlg.by_unit.setChecked(True)
        dlg.unit_name.setCurrentIndex(dlg.unit_name.findText("cm"))
        assert "1 shape, 8.00 × 6.00 m" in dlg.summary.text() and not dlg.width_m.isEnabled()
        dlg.height_m.setValue(0.2)
        seen.append(dlg)
        return 1

    monkeypatch.setattr(mf.SvgImportDialog, "exec", run)
    win.runs["svgin"](str(p))
    (b,) = win.project.buildings
    assert seen and b.polygon.area == pytest.approx(44) and len(b.polygon.interiors) == 1
    assert b.height == pytest.approx(0.2) and list(win._selected_building_ids()) == [b.id]
    win.undo()
    assert not win.project.buildings
    monkeypatch.setattr(mf.SvgImportDialog, "exec", lambda dlg: 0)
    win.runs["svgin"](str(p))
    assert not win.project.buildings
    with pytest.raises(RuntimeError, match="no closed shapes"):
        win.runs["svgin"](str(_svg(tmp_path, '<line x2="5" y2="5"/>')))
    d = svg_import.read_svg(_svg(tmp_path, '<rect width="100" height="80"/>', 'width="100mm" viewBox="0 0 100 80"'))
    assert mf.suggested_size(d) == ("paper", 100.0)
    dlg = mf.SvgImportDialog(d, 3.0, win)
    assert dlg.by_paper.isChecked() and "10.00 × 8.00 m" in dlg.summary.text()
