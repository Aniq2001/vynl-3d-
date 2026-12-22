"""Read SketchUp 2021+ files (.skp) without the SketchUp SDK.

A .skp file from SketchUp 2021 or newer is a short header followed by a ZIP archive. In the archive, ``model.dat`` holds
the model as nested records: a 2-byte tag, a 4-byte length, then the payload, which may itself be records. This module
reads what a 3D model needs (vertices, edges, faces with holes, groups and components with their placement, materials,
hidden flags) and skips the rest. Textured materials come in as their colour. Lengths in the file are inches.

Files from SketchUp 2020 and before are not ZIPs; those still need the SketchUp SDK (skp.py).
"""

from __future__ import annotations

import re
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np

INCH = 0.0254
DEFAULT_COLOUR = (200, 200, 200)  # faces with no material (as the SDK reader in skp.py)
_HDR = struct.Struct("<HI")
_XYZ = struct.Struct("<3d")
_TRANSFORM = struct.Struct("<13d")

# record tags in model.dat
T_ROOT, T_MODEL, T_MATERIALS, T_DEFINITIONS = 0x01F4, 0x01F6, 0x01F7, 0x01F9
T_DEF_LIST = (0x1770, 0x1771)  # two wrappers round the list of component definitions
T_DEFINITION, T_DEF_NAME = 0x157C, 0x157E
T_ENTITIES, T_HEADER, T_ID_BOX, T_ID = 0x1388, 0x07D0, 0x05DC, 0x05DE
T_MATERIAL_REF, T_FLAGS = 0x07D1, 0x07D3
T_VERTICES, T_POSITION = 0x1389, 0x09C5
T_EDGES, T_EDGE_START, T_EDGE_END = 0x138A, 0x0BB9, 0x0BBA
T_FACES, T_PLANE, T_LOOPS, T_LOOP = 0x138B, 0x0DAD, 0x0DAE, 0x1195
T_USE_EDGE, T_USE_REVERSED = 0x0FA1, 0x0FA2
T_GROUPS, T_INSTANCES, T_INSTANCE, T_TRANSFORM, T_INSTANCE_OF = 0x138C, 0x138D, 0x1964, 0x1966, 0x1967
T_MAT_TABLE, T_MATERIAL, T_MAT_NAME = (0x30D4, 0x30D5), 0x32C8, 0x32CC
HIDDEN = 0x01  # bit in the flags of a face, group or component
# attribute dictionaries (in an entity's ID box): dictionaries > list > dictionary (name, items: key, value)
T_ATTRIBUTES, T_ATTR_DICTS, T_ATTR_LIST, T_ATTR_DICT = 0x05DD, 0x36B1, 0x36B2, 0x36B3
T_ATTR_NAME, T_ATTR_ITEMS, T_ATTR_KEY, T_ATTR_VALUE = 0x36B4, 0x36B5, 0x36B6, 0x38A4
V_INT, V_DOUBLE, V_BOOL, V_STRING = 0x38A7, 0x38A9, 0x38AA, 0x38AD


class SkpFormatError(RuntimeError):
    """The file is a SketchUp 2021+ file, but laid out in a way this reader doesn't know."""


def can_read(path) -> bool:
    """True for a SketchUp 2021+ file (a ZIP with model.dat inside)."""
    try:
        with zipfile.ZipFile(path) as z:
            return "model.dat" in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def has_textures(path) -> bool:
    """True for a SketchUp 2021+ file with a textured material (its materials/<name>/material.xml says
    hasTexture="1"). This reader brings those in as their colour; skp_open reads their pictures. False when the file
    is older, or its materials can't be read."""
    try:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.startswith("materials/") and name.endswith("/material.xml"):
                    if re.search(rb'\bhasTexture="1"', z.read(name)):
                        return True
    except (OSError, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError):
        pass
    return False


# --------------------------------------------------------------------------- records
def _records(buf, a, b):
    """[(tag, start, end)] of the records filling buf[a:b]."""
    out = []
    unpack = _HDR.unpack_from
    while a < b:
        tag, n = unpack(buf, a)
        a += 6
        out.append((tag, a, a + n))
        a += n
    if a != b:
        raise SkpFormatError("a record runs past its container")
    return out


def _child(buf, a, b, tag):
    unpack = _HDR.unpack_from
    while a < b:
        t, n = unpack(buf, a)
        if t == tag:
            return a + 6, a + 6 + n
        a += 6 + n
    return None


def _need(buf, a, b, *tags):
    for tag in tags:
        r = _child(buf, a, b, tag)
        if r is None:
            raise SkpFormatError(f"record {tag:#06x} is missing")
        a, b = r
    return a, b


def _int(buf, ab) -> int:
    return int.from_bytes(buf[ab[0]:ab[1]], "little")


class _Entities:
    __slots__ = ("faces", "placements")

    def __init__(self):
        self.faces = []  # (material id | None, normal (3,), [[(edge id, reversed)]])
        self.placements = []  # (definition key, 4x4 matrix, material id | None)


class _Reader:
    def __init__(self, buf):
        self.buf = buf
        self.rows = {}  # vertex id -> row in self.xyz
        self.xyz = []
        self.edges = {}  # edge id -> (start row, end row)

    def header(self, a, b):
        """(id, material id | None, flags) from an entity header record."""
        buf = self.buf
        eid = mat = None
        flags = 0
        for tag, x, y in _records(buf, a, b):
            if tag == T_ID_BOX:
                r = _child(buf, x, y, T_ID)
                eid = _int(buf, r) if r else None
            elif tag == T_MATERIAL_REF:
                mat = _int(buf, (x, y))
            elif tag == T_FLAGS and y > x:
                flags = buf[x]
        return eid, mat, flags

    def vertices(self, a, b):
        buf, rows, xyz = self.buf, self.rows, self.xyz
        for _tag, x, y in _records(buf, a, b):
            box = _child(buf, x, y, T_ID_BOX)
            pos = _child(buf, x, y, T_POSITION)
            if box is None or pos is None:
                continue
            vid = _child(buf, *box, T_ID)
            rows[_int(buf, vid)] = len(xyz)
            xyz.append(_XYZ.unpack_from(buf, pos[0]))

    def edge_list(self, a, b):
        buf, rows, edges = self.buf, self.rows, self.edges
        for _tag, x, y in _records(buf, a, b):
            eid = v0 = v1 = None
            for tag, p, q in _records(buf, x, y):
                if tag == T_HEADER:
                    eid = self.header(p, q)[0]
                elif tag == T_EDGE_START:
                    v0 = rows.get(_int(buf, (p, q)))
                elif tag == T_EDGE_END:
                    v1 = rows.get(_int(buf, (p, q)))
            if eid is not None and v0 is not None and v1 is not None:
                edges[eid] = (v0, v1)

    def face_list(self, a, b, out):
        buf = self.buf
        for _tag, x, y in _records(buf, a, b):
            mat, flags, normal, loops = None, 0, None, []
            for tag, p, q in _records(buf, x, y):
                if tag == T_HEADER:
                    _id, mat, flags = self.header(p, q)
                elif tag == T_PLANE:
                    normal = _XYZ.unpack_from(buf, p)
                elif tag == T_LOOPS:
                    for _l, la, lb in _records(buf, p, q):
                        lp = _child(buf, la, lb, T_LOOP)
                        if lp is None:
                            continue
                        loop = []
                        for _u, ua, ub in _records(buf, *lp):
                            e = _child(buf, ua, ub, T_USE_EDGE)
                            r = _child(buf, ua, ub, T_USE_REVERSED)
                            if e is not None:
                                loop.append((_int(buf, e), bool(buf[r[0]]) if r and r[1] > r[0] else False))
                        loops.append(loop)
            if flags & HIDDEN or normal is None or not loops:
                continue
            out.faces.append((mat, normal, loops))

    def placement(self, a, b, out):
        buf = self.buf
        head = _child(buf, a, b, T_HEADER)
        tr = _child(buf, a, b, T_TRANSFORM)
        of = _child(buf, a, b, T_INSTANCE_OF)
        if head is None or tr is None or of is None or tr[1] - tr[0] < _TRANSFORM.size:
            return
        _id, mat, flags = self.header(*head)
        if flags & HIDDEN:
            return
        v = _TRANSFORM.unpack_from(buf, tr[0])
        m = np.eye(4)
        m[:3, :3] = np.reshape(v[:9], (3, 3))  # the three axes are its columns
        m[:3, 3] = v[9:12]
        if abs(v[12]) > 1e-12 and v[12] != 1.0:  # an overall scale kept as 1 / w: a point goes to v[12] * (R p + t)
            m[:3, :] *= v[12]
        out.placements.append((_int(buf, of), m, mat))

    def entities(self, a, b) -> tuple[int | None, _Entities]:
        buf = self.buf
        out = _Entities()
        key = None
        faces_at = []
        for tag, x, y in _records(buf, a, b):
            if tag == T_HEADER:
                key = self.header(x, y)[0]
            elif tag == T_VERTICES:
                self.vertices(x, y)
            elif tag == T_EDGES:
                self.edge_list(x, y)
            elif tag == T_FACES:
                faces_at.append((x, y))
            elif tag == T_INSTANCES:
                for _t, p, q in _records(buf, x, y):
                    inner = _child(buf, p, q, T_INSTANCE)
                    if inner:
                        self.placement(*inner, out)
            elif tag == T_GROUPS:
                for _t, p, q in _records(buf, x, y):
                    self.placement(p, q, out)
        for x, y in faces_at:  # after the edges, wherever they come
            self.face_list(x, y, out)
        return key, out


# --------------------------------------------------------------------------- faces -> triangles
def _basis(normal):
    n = normal / (np.linalg.norm(normal) or 1.0)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return n, u, np.cross(n, u)


class _Mesher:
    """Triangles for each definition, in its own coordinates (inches)."""

    def __init__(self, reader: _Reader):
        self.edges = reader.edges
        self.xyz = np.asarray(reader.xyz, float).reshape(-1, 3)
        self.extra = []  # corners made while repairing a broken face

    def ring(self, loop):
        out = []
        edges = self.edges
        for eid, reversed_ in loop:
            e = edges.get(eid)
            if e is None:
                return None
            out.append(e[1] if reversed_ else e[0])
        return out

    def triangles(self, faces):
        """(K, 3) rows, (K,) material ids (-1 = take the parent's), (K, 3) face normals."""
        xyz = self.xyz
        simple = {}  # corner count -> ([rows], [material], [normal])
        hard = []
        for mat, normal, loops in faces:
            rings = [self.ring(lp) for lp in loops]
            if not rings or any(r is None or len(r) < 3 for r in rings[:1]):
                continue
            rings = [r for r in rings if r is not None and len(r) >= 3]
            m = -1 if mat is None else mat
            if len(rings) == 1:
                s = simple.setdefault(len(rings[0]), ([], [], []))
                s[0].append(rings[0])
                s[1].append(m)
                s[2].append(normal)
            else:
                hard.append((m, normal, rings))
        tris, mats, norms = [], [], []
        for n, (rows, ms, ns) in simple.items():
            r = np.asarray(rows, np.int64)
            ms, ns = np.asarray(ms, np.int64), np.asarray(ns, float)
            if n == 3:
                tris.append(r)
                mats.append(ms)
                norms.append(ns)
                continue
            p = xyz[r]
            e = np.roll(p, -1, axis=1) - p
            turn = np.einsum("fkj,fj->fk", np.cross(e, np.roll(e, -1, axis=1)), ns)
            size = np.linalg.norm(e, axis=2)
            turn /= np.maximum(size * np.roll(size, -1, axis=1), 1e-30)
            convex = (turn > -1e-9).all(1) | (turn < 1e-9).all(1)
            if convex.any():
                k = np.arange(1, n - 1)
                fan = np.stack([np.repeat(r[convex, :1], n - 2, axis=1), r[convex][:, k], r[convex][:, k + 1]], axis=2)
                tris.append(fan.reshape(-1, 3))
                mats.append(np.repeat(ms[convex], n - 2))
                norms.append(np.repeat(ns[convex], n - 2, axis=0))
            for i in np.flatnonzero(~convex):
                hard.append((int(ms[i]), ns[i], [rows[i]]))
        if hard:
            t, m, nn = self.cut(hard)
            tris.append(t)
            mats.append(m)
            norms.append(nn)
        if not tris:
            return np.zeros((0, 3), np.int64), np.zeros(0, np.int64), np.zeros((0, 3))
        return np.vstack(tris), np.concatenate(mats), np.vstack(norms)

    def cut(self, hard):
        """Triangles for faces with holes or dents (constrained Delaunay, no new corners)."""
        import shapely

        xyz = self.xyz
        polys, frames = [], []
        for mat, normal, rings in hard:
            n, u, w = _basis(np.asarray(normal, float))
            o = xyz[rings[0][0]]
            flat = [np.c_[(xyz[r] - o) @ u, (xyz[r] - o) @ w] for r in rings]
            lookup = {}
            for r, f in zip(rings, flat):
                for row, xy in zip(r, map(tuple, f)):
                    lookup.setdefault(xy, row)
            poly = shapely.Polygon(flat[0], flat[1:])
            if not poly.is_valid:  # keep only the area parts of the repaired shape
                pieces = [g for g in shapely.get_parts(shapely.make_valid(poly)) if g.geom_type == "Polygon"]
                poly = shapely.MultiPolygon(pieces) if pieces else shapely.Polygon()
            polys.append(poly)
            frames.append((mat, n, u, w, o, lookup))
        geoms = shapely.constrained_delaunay_triangles(np.asarray(polys, dtype=object))
        parts, owner = shapely.get_parts(geoms, return_index=True)
        tris, mats, norms = [], [], []
        base = len(xyz) + len(self.extra)
        # all asked at once: one question to shapely per triangle took longer than cutting them
        area = shapely.get_type_id(parts) == 3  # only polygons (triangles)
        parts, owner = parts[area], owner[area]
        sizes = shapely.get_num_coordinates(parts).astype(np.int64)
        points = shapely.get_coordinates(parts)[(np.cumsum(sizes) - sizes)[:, None] + np.arange(3)]
        for tri, i in zip(points.tolist(), owner.tolist()):
            mat, n, u, w, o, lookup = frames[i]
            corners = []
            for xy in map(tuple, tri):
                row = lookup.get(xy)
                if row is None:  # a corner the repair made: add it
                    row = lookup[xy] = base
                    self.extra.append(o + xy[0] * u + xy[1] * w)
                    base += 1
                corners.append(row)
            tris.append(corners)
            mats.append(mat)
            norms.append(n)
        if not tris:
            return np.zeros((0, 3), np.int64), np.zeros(0, np.int64), np.zeros((0, 3))
        return np.asarray(tris, np.int64), np.asarray(mats, np.int64), np.asarray(norms, float)

    def finish(self):
        if self.extra:
            self.xyz = np.vstack([self.xyz, np.asarray(self.extra)])
            self.extra = []


def _outward(xyz, tris, norms):
    """Turn triangles round where needed so each faces the way its SketchUp face does."""
    if not len(tris):
        return tris
    p = xyz[tris]
    flip = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), norms) < 0
    tris = tris.copy()
    tris[flip] = tris[flip][:, ::-1]
    return tris


# --------------------------------------------------------------------------- materials
def _materials(z: zipfile.ZipFile, buf, root):
    """material id -> (name, (r, g, b))."""
    out = {}
    try:
        table = _need(buf, *root, T_MATERIALS, *T_MAT_TABLE)
    except SkpFormatError:
        return out
    names = set(z.namelist())
    for tag, x, y in _records(buf, *table):
        if tag != T_MATERIAL:
            continue
        box, nm = _child(buf, x, y, T_ID_BOX), _child(buf, x, y, T_MAT_NAME)
        if box is None or nm is None:
            continue
        mid = _int(buf, _child(buf, *box, T_ID))
        name = bytes(buf[nm[0]:nm[1]]).decode("utf-8", "replace")
        colour = DEFAULT_COLOUR
        xml_name = f"materials/{name}/material.xml"
        if xml_name in names:
            xml = z.read(xml_name).decode("utf-8", "replace")
            rgb = [re.search(rf'\bcolor{c}="(\d+)"', xml) for c in ("Red", "Green", "Blue")]
            if all(rgb):
                colour = tuple(min(255, int(m.group(1))) for m in rgb)
            shown = re.search(r'<mat:material\b[^>]*\bname="([^"]*)"', xml)
            if shown:
                name = shown.group(1)
        out[mid] = (name, colour)
    return out


# --------------------------------------------------------------------------- the model
def read(path):
    """(parts, offset): the model's triangles grouped by material, in metres (Z up)."""
    with zipfile.ZipFile(path) as z:
        if "model.dat" not in z.namelist():
            raise SkpFormatError("there is no model.dat inside")
        buf = z.read("model.dat")
        root = _need(buf, 0, len(buf), T_ROOT)
        materials = _materials(z, buf, root)
    reader = _Reader(buf)
    definitions = {}
    try:
        defs_at = _need(buf, *root, T_DEFINITIONS, *T_DEF_LIST)
        for tag, x, y in _records(buf, *defs_at):
            if tag != T_DEFINITION:
                continue
            ent = _child(buf, x, y, T_ENTITIES)
            if ent is None:
                continue
            key, entities = reader.entities(*ent)
            if key is not None:
                definitions[key] = entities
        _key, model = reader.entities(*_need(buf, *root, T_MODEL, T_ENTITIES))
    except (struct.error, IndexError, TypeError) as e:
        raise SkpFormatError(f"the model data could not be followed ({e})") from e
    reader.buf = buf = None  # the raw data is no longer needed
    return _assemble(reader, definitions, model, materials)


def _assemble(reader, definitions, model, materials):
    from .loaders import MeshPart, _recentre_offset

    mesher = _Mesher(reader)
    tri_cache = {}

    def triangles_of(key, entities):
        if key not in tri_cache:
            tri_cache[key] = mesher.triangles(entities.faces)
        return tri_cache[key]

    # first every definition that is used, so new corners from repairs are known before placing copies
    used, todo = set(), [model]
    while todo:
        ent = todo.pop()
        for key, _m, _mat in ent.placements:
            if key in definitions and key not in used:
                used.add(key)
                todo.append(definitions[key])
    triangles_of("model", model)
    for key in used:
        triangles_of(key, definitions[key])
    mesher.finish()
    xyz = mesher.xyz

    groups_cache = {}

    def groups_of(key):
        """material id (-1: the parent's) -> (corners (n, 3), triangles (k, 3)) for one definition."""
        if key not in groups_cache:
            tris, mats, norms = tri_cache[key]
            tris = _outward(xyz, tris, norms)
            g = {}
            for m in np.unique(mats):
                sel = tris[mats == m]
                rows, inv = np.unique(sel, return_inverse=True)
                g[int(m)] = (xyz[rows], inv.reshape(-1, 3))
            groups_cache[key] = g
        return groups_cache[key]

    out = {}  # material id -> [(corners, triangles)]

    def place(key, entities, matrix, inherited, depth):
        if depth > 64:
            return
        mirrored = np.linalg.det(matrix[:3, :3]) < 0
        for m, (corners, tris) in groups_of(key).items():
            mat = inherited if m == -1 else m
            pts = corners @ matrix[:3, :3].T + matrix[:3, 3]
            out.setdefault(mat, []).append((pts, tris[:, ::-1] if mirrored else tris))
        for child_key, child_matrix, child_mat in entities.placements:
            child = definitions.get(child_key)
            if child is None:
                continue
            place(child_key, child, matrix @ child_matrix, child_mat if child_mat is not None else inherited,
                  depth + 1)

    place("model", model, np.eye(4), -1, 0)
    place = None  # it names itself: all it used would stay in memory until Python's next full collection

    parts = []
    for mat, pieces in out.items():
        verts, faces, base = [], [], 0
        for pts, tris in pieces:
            verts.append(pts)
            faces.append(tris + base)
            base += len(pts)
        name, colour = materials.get(mat, ("Default", DEFAULT_COLOUR))
        parts.append(MeshPart(vertices=np.vstack(verts) * INCH, faces=np.vstack(faces).astype(np.int64),
                              color=tuple(int(c) for c in colour), name=name))
    parts = [p for p in parts if len(p.faces)]
    if not parts:
        return [], np.zeros(3)
    off = _recentre_offset(np.vstack([p.vertices for p in parts]))
    for p in parts:
        p.vertices = p.vertices - off
    return parts, off


def _attr_value(buf, a, b):
    for tag, x, y in _records(buf, a, b):
        raw = bytes(buf[x:y])
        if tag == V_DOUBLE and len(raw) == 8:
            return struct.unpack("<d", raw)[0]
        if tag == V_INT and len(raw) == 4:
            return struct.unpack("<i", raw)[0]
        if tag == V_BOOL and len(raw) == 1:
            return bool(raw[0])
        if tag == V_STRING:
            return raw.decode("utf-8", "replace")
    return None


def attribute_dictionaries(buf, a, b) -> dict:
    """{dictionary name: {key: value}} kept on the entity whose ID box (0x05DC) fills buf[a:b]."""
    found = {}
    at = _child(buf, a, b, T_ATTRIBUTES)
    at = _child(buf, *at, T_ATTR_DICTS) if at else None
    at = _child(buf, *at, T_ATTR_LIST) if at else None
    if not at:
        return found
    for tag, x, y in _records(buf, *at):
        if tag != T_ATTR_DICT:
            continue
        name, items = _child(buf, x, y, T_ATTR_NAME), _child(buf, x, y, T_ATTR_ITEMS)
        if name is None:
            continue
        values, key = {}, None
        for t, i, j in _records(buf, *items) if items else ():
            if t == T_ATTR_KEY:
                key = bytes(buf[i:j]).decode("utf-8", "replace")
            elif t == T_ATTR_VALUE and key is not None:
                values[key] = _attr_value(buf, i, j)
                key = None
        found[bytes(buf[name[0]:name[1]]).decode("utf-8", "replace")] = values
    return found


def geo_location(path) -> dict | None:
    """Where a SketchUp 2021+ file says its model is on Earth (SketchUp's Add Location / Geo-location).

    Returns {"lat", "lon", "elevation", "source"}: the latitude / longitude of SketchUp's origin, and the height
    above sea level of its ground (z = 0) when the file gives one (else None). Returns None when the model isn't
    geo-located. Only the model's own GeoReference counts: copies of components keep the place of the file they
    came from (often SketchUp's Boulder, Colorado placeholder)."""
    try:
        with zipfile.ZipFile(path) as z:
            buf = z.read("model.dat")
        root = _need(buf, 0, len(buf), T_ROOT)
        box = _need(buf, *root, T_MODEL, T_ENTITIES, T_HEADER, T_ID_BOX)
        geo = attribute_dictionaries(buf, *box).get("GeoReference") or {}
    except (OSError, KeyError, zipfile.BadZipFile, SkpFormatError, struct.error):
        return None
    lat, lon = geo.get("Latitude"), geo.get("Longitude")
    if not geo.get("UsesGeoReferencing") or not isinstance(lat, float) or not isinstance(lon, float):
        return None
    if not (-85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
        return None
    z = geo.get("ModelTranslationZ")  # inches; SketchUp moves the model down by its ground height above sea level
    elevation = -z * INCH if isinstance(z, float) and abs(z * INCH) < 9000.0 else None
    return {"lat": lat, "lon": lon, "elevation": elevation, "source": str(geo.get("LocationSource") or "")}


def load(path):
    """A SketchUp 2021+ file as a MeshModel (metres, Z up)."""
    from .loaders import MeshModel

    parts, off = read(path)
    if not parts:
        raise ValueError(f"No faces found in {Path(path).name}")
    return MeshModel(parts=parts, offset=off, source=str(path))
