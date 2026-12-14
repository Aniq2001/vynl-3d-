"""Esri File Geodatabases (.gdb) brought into the design, at their place on the map.

A geodatabase is a folder: choose the folder, any file in it, or a .zip that holds one.

* **Outlines** (polygon layers: footprints, parcels) become buildings. Height: this app's own ``BaseZ`` / ``RoofZ``,
  else a height field (HEIGHT, BLDG_HEIGHT ...), else floors x 3 m, else the height asked for. The base is the
  file's base height or the outline's own height when it has one, else the ground.
* **3D shapes** (MultiPatch layers, as ArcGIS, CityEngine, PostTerra CloudMapper and this app write them) become
  3D models: one per feature, features of the same name together; a layer of more than ``MANY_MODELS`` comes in as
  one model. A 3D shape of a building that is also an outline is left out (this app's own geodatabase has both),
  unless its roof is shaped: then the 3D shape comes in and the outline is left out.
* 3D shapes keep their pictures (textures) and colours (materials): GDAL, which reads the file, leaves them out, so
  gdb_textures reads them from the table files; a model gets a part for each picture. A shape whose pictures can't be
  read comes in plain, as GDAL reads it (the notes say so).
* Lines, points and tables are left out (the notes say so).

Coordinates go through each layer's coordinate system. A design with no place yet takes the file's: a projected
system in metres becomes the design's system (so the file's numbers come back on export); any other system places it
by latitude and longitude. With no system in the file, real-world numbers are kept as the design's offset and the
window asks which system they are in.
"""
from __future__ import annotations

import contextlib
import math
import re
import shutil
import struct
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

GDB_FILTER = "Esri File Geodatabase: any file in the .gdb folder, or a .zip (*.gdbtable *.gdbtablx gdb *.zip)"
MANY_MODELS = 200  # more 3D features than this in one layer come in as one model
FLOOR_HEIGHT = 3.0  # metres a floor, for files that give floors instead of a height
SAME_SITE_KM = 20.0
ARC_SIDES = 24  # arcs in the file are drawn as fine as a circle of this many sides

# field names (lower case, letters and digits only) that say a building's base, roof, height, floors, name, layer
BASE_KEYS = ("basez", "baseelev", "baseelevation", "groundz", "groundelev", "groundlevel", "elevbase", "zmin",
             "minz", "zbase")
ROOF_KEYS = ("roofz", "topz", "roofelev", "roofelevation", "topelev", "elevroof", "zmax", "maxz", "ztop")
HEIGHT_KEYS = ("height", "bldgheight", "buildingheight", "bldght", "hgt", "heightm", "totalheight", "roofheight",
               "measuredheight", "bldghgt", "hoehe", "hauteur", "altura", "tinggi", "ht")
FLOOR_KEYS = ("floors", "numfloors", "nofloors", "floorcount", "storeys", "stories", "numstories", "numstoreys",
              "levels", "buildinglevels", "nooffloors", "numberoffloors", "bldgfloors", "tingkat")
NAME_KEYS = ("name", "bldgname", "buildingname", "nama", "label", "title")
LAYER_KEYS = ("layer",)


@dataclass
class GdbResult:
    models: list  # ModelObjects added
    buildings: list  # Buildings added
    notes: list  # sentences: what was left out, or placed differently


# ---------------------------------------------------------------- finding the geodatabase
def is_gdb_folder(path) -> bool:
    p = Path(path)
    try:
        return p.is_dir() and (any(p.glob("*.gdbtable")) or (p / "gdb").is_file())
    except OSError:
        return False


def gdb_of(path) -> Path | None:
    """The geodatabase folder *path* names: the folder itself or a file in it; else None."""
    p = Path(path)
    if is_gdb_folder(p):
        return p
    if p.is_file() and is_gdb_folder(p.parent):
        return p.parent
    return None


def _zipped_roots(path) -> list[str]:
    """The .gdb folders in a zip (their paths in it)."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
    except (OSError, zipfile.BadZipFile):
        return []
    roots = set()
    for n in names:
        parts = PurePosixPath(n.replace("\\", "/")).parts
        for i, part in enumerate(parts[:-1]):
            if part.lower().endswith(".gdb"):
                roots.add("/".join(parts[:i + 1]))
                break
    return sorted(roots)


def is_gdb_path(path) -> bool:
    """True for what the window brings in as a geodatabase: a .gdb folder, a file in one, or a .zip holding one."""
    p = Path(path)
    if gdb_of(p) is not None or (p.suffix.lower() == ".gdb" and p.is_dir()):
        return True
    return p.suffix.lower() == ".zip" and p.is_file() and bool(_zipped_roots(p))


@contextlib.contextmanager
def opened(path):
    """The geodatabase folder to read; a zipped one is unpacked into a temporary folder for the time being."""
    p = Path(path)
    name = p.name
    if not p.exists():
        raise ValueError(f"{name} was not found.")
    g = gdb_of(p)
    if g is not None:
        yield g
        return
    if p.is_dir():
        inner = sorted(q for q in p.iterdir() if is_gdb_folder(q))
        if len(inner) == 1:
            yield inner[0]
            return
        if inner:
            raise ValueError(f"{name} holds {len(inner)} geodatabases ({', '.join(q.name for q in inner[:4])}): "
                             "choose one of them.")
        raise ValueError(f"{name} is not a File Geodatabase (a .gdb folder with .gdbtable files in it).")
    if p.suffix.lower() != ".zip":
        raise ValueError(f"{name} is not a File Geodatabase: choose the .gdb folder, a file in it, or a .zip of it.")
    roots = _zipped_roots(p)
    if not roots:
        raise ValueError(f"{name} has no File Geodatabase (.gdb folder) in it.")
    if len(roots) > 1:
        raise ValueError(f"{name} holds {len(roots)} geodatabases ({', '.join(PurePosixPath(r).name for r in roots[:4])})"
                         ": unzip it and choose one of them.")
    root = roots[0]
    tmp = Path(tempfile.mkdtemp(prefix="pt_gdb_"))
    try:
        target = tmp / PurePosixPath(root).name
        target.mkdir()
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                n = info.filename.replace("\\", "/")
                if info.is_dir() or not n.startswith(root + "/"):
                    continue
                rel = PurePosixPath(n[len(root) + 1:])
                if len(rel.parts) != 1 or rel.name in ("", ".", ".."):  # a geodatabase is one flat folder
                    continue
                with z.open(info) as src, open(target / rel.name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        if not is_gdb_folder(target):
            raise ValueError(f"{name}: {PurePosixPath(root).name} in it is not a File Geodatabase.")
        yield target
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- reading the shapes (WKB)
def _teach_pyogrio():
    """pyogrio (0.13) stops at layers of 3D surfaces (TIN, PolyhedralSurface: MultiPatch) and curves; it only lacks
    their names, so they are added."""
    try:
        import pyogrio._geometry as g
    except Exception:  # pragma: no cover - depends on the install
        return
    names = {8: "CircularString", 9: "CompoundCurve", 10: "CurvePolygon", 11: "MultiCurve", 12: "MultiSurface",
             13: "Curve", 14: "Surface", 15: "PolyhedralSurface", 16: "TIN", 17: "Triangle"}
    table = getattr(g, "GEOMETRY_TYPES", None)
    if not isinstance(table, dict):  # pragma: no cover
        return
    for code, n in names.items():
        table.setdefault(code, n)
        table.setdefault(1000 + code, f"{n} Z")
        table.setdefault(2000 + code, f"Measured {n}")
        table.setdefault(3000 + code, f"Measured 3D {n}")
    # a layer of mixed 3D shapes (this app's Models3D) is "Unknown" with heights
    for code in (-2147483648, 1000, 2000, 3000):
        table.setdefault(code, "Unknown")


class Shapes:
    """What one feature's geometry holds: polygons (a list of rings, each (n, 3)), triangles ((k, 3, 3) arrays), and
    how many lines and points."""

    __slots__ = ("polys", "tris", "lines", "points", "solid")

    def __init__(self):
        self.polys: list = []
        self.tris: list = []
        self.lines = 0
        self.points = 0
        self.solid = False  # a 3D surface type (TIN, PolyhedralSurface, Triangle) was seen

    @property
    def has_surfaces(self) -> bool:
        return bool(self.polys or self.tris)


def _head(b, i):
    e = "<" if b[i] == 1 else ">"
    (t,) = struct.unpack_from(e + "I", b, i + 1)
    i += 5
    z, m = bool(t & 0x80000000), bool(t & 0x40000000)
    if t & 0x20000000:  # EWKB: an SRID follows
        i += 4
    dim, kind = divmod(t & 0x0FFFFFFF, 1000)
    z = z or dim in (1, 3)
    m = m or dim in (2, 3)
    return e, kind, 2 + z + m, z, i


def _count(b, i, e):
    return struct.unpack_from(e + "I", b, i)[0], i + 4


def _points(b, i, e, nd, z):
    n, i = _count(b, i, e)
    a = np.frombuffer(b, dtype=np.dtype(e + "f8"), count=n * nd, offset=i).reshape(n, nd)
    p = np.zeros((n, 3))
    p[:, :2] = a[:, :2]
    if z:
        p[:, 2] = a[:, 2]
    return p, i + n * nd * 8


def _arc(a, m, c, per_turn) -> np.ndarray:
    """Points of the circle arc from *a* through *m* to *c* (after *a*, ending at *c*); heights go evenly."""
    from .modeling import arc_steps

    ax, ay = a[:2]
    bx, by = m[:2]
    cx, cy = c[:2]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))  # twice the turn a -> m -> c (> 0: anticlockwise)
    if np.allclose(a[:2], c[:2]):  # a whole circle: m is the far side
        ux, uy = (ax + bx) / 2.0, (ay + by) / 2.0
        sweep = 2.0 * math.pi
    elif abs(d) < 1e-12:
        return np.array([m, c], float)
    else:
        s1, s2, s3 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
        ux = (s1 * (by - cy) + s2 * (cy - ay) + s3 * (ay - by)) / d
        uy = (s1 * (cx - bx) + s2 * (ax - cx) + s3 * (bx - ax)) / d
        t0, t2 = math.atan2(ay - uy, ax - ux), math.atan2(cy - uy, cx - ux)
        sweep = (t2 - t0) % (2 * math.pi) if d > 0 else -((t0 - t2) % (2 * math.pi))
    r = math.hypot(ax - ux, ay - uy)
    t0 = math.atan2(ay - uy, ax - ux)
    n = arc_steps(sweep, per_turn)
    f = np.arange(1, n + 1) / n
    t = t0 + sweep * f
    out = np.column_stack([ux + r * np.cos(t), uy + r * np.sin(t), a[2] + (c[2] - a[2]) * f])
    out[-1] = c
    return out


def _arcs(p, per_turn) -> np.ndarray:
    if len(p) < 3:
        return p
    out = [p[:1]]
    for k in range(0, len(p) - 2, 2):
        out.append(_arc(p[k], p[k + 1], p[k + 2], per_turn))
    return np.vstack(out)


def _curve_body(b, i, e, kind, nd, z, per_turn):
    if kind == 2:
        return _points(b, i, e, nd, z)
    if kind == 8:
        p, i = _points(b, i, e, nd, z)
        return _arcs(p, per_turn), i
    if kind == 9:  # a compound curve: lines and arcs end to end
        n, i = _count(b, i, e)
        pieces = []
        for _ in range(n):
            e2, k2, nd2, z2, i = _head(b, i)
            p, i = _curve_body(b, i, e2, k2, nd2, z2, per_turn)
            pieces.append(p if not pieces else p[1:])
        return (np.vstack(pieces) if pieces else np.zeros((0, 3))), i
    raise ValueError(f"a curve of type {kind}")


def _tin_fast(b, i, e, n, sh) -> int | None:
    """A TIN whose triangles are all stored alike (as GDAL writes them): read in one go. The end, or None."""
    if n == 0 or i + 9 > len(b):
        return None
    e2, kind, nd, _z, j = _head(b, i)
    if kind != 17 or e2 != e or j - i != 5:
        return None
    rings, j = _count(b, j, e)
    pts, j = _count(b, j, e)
    if rings != 1 or pts != 4:
        return None
    rec = 13 + 4 * nd * 8
    if i + n * rec > len(b):
        return None
    blk = np.frombuffer(b, np.uint8, count=n * rec, offset=i).reshape(n, rec)
    if not (blk[:, :13] == blk[0, :13]).all():
        return None
    xyz = np.ascontiguousarray(blk[:, 13:]).view(np.dtype(e + "f8")).reshape(n, 4, nd)
    tri = np.zeros((n, 3, 3))
    tri[:, :, :2] = xyz[:, :3, :2]
    if nd >= 3 and _z:
        tri[:, :, 2] = xyz[:, :3, 2]
    sh.tris.append(tri)
    return i + n * rec


def read_wkb(b, sh: Shapes, i: int = 0, per_turn: int = ARC_SIDES) -> int:
    """Add what the WKB geometry at *b[i:]* holds to *sh*; returns where it ends."""
    e, kind, nd, z, i = _head(b, i)
    if kind == 1:
        sh.points += 1
        return i + nd * 8
    if kind in (2, 8, 9):
        _p, i = _curve_body(b, i, e, kind, nd, z, per_turn)
        sh.lines += 1
        return i
    if kind in (3, 17, 10):  # polygon, triangle, curve polygon
        n, i = _count(b, i, e)
        rings = []
        for _ in range(n):
            if kind == 10:
                e2, k2, nd2, z2, i = _head(b, i)
                p, i = _curve_body(b, i, e2, k2, nd2, z2, per_turn)
            else:
                p, i = _points(b, i, e, nd, z)
            rings.append(p)
        if rings and len(rings[0]) >= 3:
            sh.polys.append(rings)
        if kind == 17:
            sh.solid = True
        return i
    if kind in (4, 5, 6, 7, 11, 12, 15, 16):
        n, i = _count(b, i, e)
        if kind in (15, 16):
            sh.solid = True
        if kind == 16:
            end = _tin_fast(b, i, e, n, sh)
            if end is not None:
                return end
        for _ in range(n):
            i = read_wkb(b, sh, i, per_turn)
        return i
    raise ValueError(f"geometry type {kind} isn't known")


# ---------------------------------------------------------------- surfaces
def _open_ring(r) -> np.ndarray:
    r = np.asarray(r, float)
    return r[:-1] if len(r) > 1 and np.allclose(r[0], r[-1]) else r


def _newell(r) -> np.ndarray:
    q = r - r[0]
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    xn, yn, zn = np.roll(x, -1), np.roll(y, -1), np.roll(z, -1)
    return np.array([np.sum((y - yn) * (z + zn)), np.sum((z - zn) * (x + xn)), np.sum((x - xn) * (y + yn))])


def is_flat(rings) -> bool:
    """True when a polygon lies (about) level, as an outline does; a wall or a steep roof doesn't."""
    n = _newell(_open_ring(rings[0]))
    ln = float(np.linalg.norm(n))
    return ln > 0 and abs(n[2]) >= 0.9 * ln


def triangulate(rings) -> np.ndarray:
    """A 3D polygon (outline then holes) as (k, 3, 3) triangles facing the way the polygon does."""
    import shapely
    from shapely.geometry import Polygon

    outer = _open_ring(rings[0])
    if len(outer) < 3:
        return np.zeros((0, 3, 3))
    if len(rings) == 1 and len(outer) == 3:
        return outer[None].copy()
    o = outer[0]
    n = _newell(outer)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return np.zeros((0, 3, 3))
    n = n / ln
    axis = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = np.cross(n, axis)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)  # u x v = n: anticlockwise in (u, v) faces along n

    def flat(r):
        q = np.asarray(r, float) - o
        return np.column_stack([q @ u, q @ v])

    holes = [_open_ring(h) for h in rings[1:]]
    holes = [h for h in holes if len(h) >= 3]
    o2 = flat(outer)
    if not holes and len(outer) == 4:  # a four-sided face (most walls): two triangles when it isn't bent in
        d = np.roll(o2, -1, axis=0) - o2  # each side; the turn at each corner
        c = d[:, 0] * np.roll(d, -1, axis=0)[:, 1] - d[:, 1] * np.roll(d, -1, axis=0)[:, 0]
        if all(x > 0 for x in c) or all(x < 0 for x in c):
            return np.array([[outer[0], outer[1], outer[2]], [outer[0], outer[2], outer[3]]])
    try:
        poly = Polygon(o2, [flat(h) for h in holes])
        if not poly.is_valid:
            poly = poly.buffer(0)
        tris = shapely.constrained_delaunay_triangles(poly)
    except Exception:
        return np.zeros((0, 3, 3))
    look = {}
    for r in [outer, *holes]:
        for (x, y), p in zip(flat(r), r):
            look[(round(x, 6), round(y, 6))] = p
    out = []
    for t in getattr(tris, "geoms", []):
        c2 = np.asarray(t.exterior.coords)[:3]
        if (c2[1, 0] - c2[0, 0]) * (c2[2, 1] - c2[0, 1]) - (c2[1, 1] - c2[0, 1]) * (c2[2, 0] - c2[0, 0]) < 0:
            c2 = c2[::-1]
        out.append([look.get((round(x, 6), round(y, 6)), o + x * u + y * v) for x, y in c2])
    return np.array(out, float).reshape(-1, 3, 3)


def feature_triangles(sh: Shapes) -> np.ndarray:
    parts = list(sh.tris) + [triangulate(p) for p in sh.polys]
    parts = [t for t in parts if len(t)]
    return np.vstack(parts) if parts else np.zeros((0, 3, 3))


# ---------------------------------------------------------------- the layers
@dataclass
class Feature:
    fid: int
    attrs: dict
    shapes: Shapes
    painted: object = None  # gdb_textures.Painted: the 3D shape with its pictures and colours, when it wears any


@dataclass
class GdbLayer:
    name: str
    crs: str | None
    geometry: str | None  # GDAL's name of the layer's geometry type; None for a table
    features: list = field(default_factory=list)
    broken: int = 0  # shapes that couldn't be read
    error: str = ""
    unpainted: int = 0  # 3D shapes whose pictures or colours couldn't be read (they come in plain)
    partial: bool = False  # something of the pictures couldn't be read: not kept in the cache

    @property
    def kind(self) -> str:
        """outlines, 3d, lines, points, table or empty."""
        if self.geometry is None:
            return "table"
        feats = [f for f in self.features if f.shapes.has_surfaces]
        if feats:
            three_d = any(f.shapes.solid or f.shapes.tris or not all(is_flat(p) for p in f.shapes.polys)
                          for f in feats)
            return "3d" if three_d else "outlines"
        if any(f.shapes.lines for f in self.features):
            return "lines"
        if any(f.shapes.points for f in self.features):
            return "points"
        return "empty"


def read_layers(folder) -> list[GdbLayer]:
    """Every layer of the geodatabase folder, its shapes read. Raises ValueError with a sentence for the user."""
    folder = Path(folder)
    try:
        import pyogrio
        from pyogrio import raw
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ValueError("Reading File Geodatabases needs the pyogrio package: run  pip install pyogrio") from e
    _teach_pyogrio()
    try:
        listed = pyogrio.list_layers(str(folder))
    except Exception as e:
        raise ValueError(f"{folder.name} can't be read as a File Geodatabase ({e}).") from e
    out = []
    for lname, gtype in listed:
        lname = str(lname)
        if gtype is None:
            out.append(GdbLayer(lname, None, None))
            continue
        try:
            meta, fids, geoms, fdata = raw.read(str(folder), layer=lname, return_fids=True)
        except Exception as e:
            out.append(GdbLayer(lname, None, str(gtype), error=str(e)))
            continue
        lay = GdbLayer(lname, meta.get("crs") or None, str(gtype))
        fields = [str(f) for f in meta.get("fields", [])]
        for k, g in enumerate(geoms if geoms is not None else []):
            if g is None:
                continue
            sh = Shapes()
            try:
                read_wkb(bytes(g), sh)
            except Exception:
                lay.broken += 1
                continue
            attrs = {f: fdata[j][k] for j, f in enumerate(fields)}
            lay.features.append(Feature(int(fids[k]) if fids is not None else k, attrs, sh))
        out.append(lay)
    _paint(folder, out)
    return out


def _paint(folder, layers):
    """Give the 3D shapes that wear pictures or colours what they wear (read from the table files: GDAL leaves it out).
    Their own reading of the shape replaces GDAL's (the same corners), so the triangles and pictures agree."""
    from . import gdb_textures

    by_name = {lay.name: lay for lay in layers}
    cache = {}
    try:
        found, unread = gdb_textures.read_painted(folder, layers, cache)
    except Exception:  # pictures are a bonus: the shapes still come in
        for lay in layers:
            lay.partial = True
        return
    if cache.get("failed"):  # something couldn't be read
        for lay in layers:
            lay.partial = True
    feats = {(lay.name, f.fid): f for lay in layers for f in lay.features}
    for key, p in found.items():
        f = feats.get(key)
        if f is None:
            continue
        f.painted = p
        f.shapes.polys, f.shapes.tris, f.shapes.solid = [], [p.tris], True
    for lname, n in unread.items():
        if lname in by_name:
            by_name[lname].unpainted = n


# ---------------------------------------------------------------- fields
def _key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _number(attrs, keys) -> float | None:
    norm = {_key(k): v for k, v in attrs.items()}
    for k in keys:
        if k in norm:
            try:
                x = float(norm[k])
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                return x
    return None


def _word(attrs, keys) -> str:
    norm = {_key(k): v for k, v in attrs.items()}
    for k in keys:
        v = norm.get(k)
        if isinstance(v, str) and v.strip() and v.strip().lower() not in ("none", "null", "nan"):
            return v.strip()
    return ""


# ---------------------------------------------------------------- where the file's things go
def _crs(text):
    if not text:
        return None
    try:
        import pyproj

        return pyproj.CRS.from_user_input(text)
    except Exception:
        return None


def _metric_epsg(crs) -> int | None:
    """The EPSG code of a projected system in metres that the design can be drawn in, else None. World Mercator
    systems (Web Mercator, EPSG:3857, as web maps use) are left out: their metres grow away from the equator (1.6 x
    in London), so a design is placed by latitude and longitude instead and keeps true metres."""
    if crs is None or not crs.is_projected:
        return None
    try:
        method = (crs.coordinate_operation.method_name or "").lower()
    except Exception:
        method = ""
    if method.startswith("mercator") or "pseudo mercator" in method:  # not Transverse / Oblique (UTM, RSO Borneo)
        return None
    try:
        code = crs.to_epsg()
    except Exception:
        code = None
    if not code:
        return None
    from .geo import check_epsg

    try:
        return check_epsg(code)
    except Exception:
        return None


def _z_factor(crs) -> float:
    """Metres per unit of the system's heights (taken as its ground unit: feet systems have heights in feet)."""
    try:
        if crs is not None and crs.is_projected and crs.axis_info:
            return float(crs.axis_info[0].unit_conversion_factor or 1.0)
    except Exception:
        pass
    return 1.0


class ToDrawing:
    """File coordinates of one coordinate system -> the drawing's x, y, z (metres)."""

    def __init__(self, prj, crs_text, shift=None):
        from .geo import GeoFrame

        crs = _crs(crs_text)
        self.zf = _z_factor(crs)
        # the design's own coordinates: minus its offset (plus *shift* when they are put beside a scan)
        self.offset = np.asarray(prj.offset, float) - (np.zeros(3) if shift is None else np.asarray(shift, float))
        loc = prj.location
        self.tr = None
        if crs is None or not loc.is_set or (loc.epsg is not None and _metric_epsg(crs) == loc.epsg):
            return
        import pyproj

        self.tr = pyproj.Transformer.from_crs(crs, pyproj.CRS.from_epsg(4326), always_xy=True)
        self.frame = GeoFrame(loc, prj.offset, prj.ground_z())
        self.z0 = float(self.frame.lonlat([[0.0, 0.0, 0.0]])[0][2])  # sea level height of the drawing's z = 0

    def xyz(self, p) -> np.ndarray:
        p = np.asarray(p, float).reshape(-1, 3)
        if self.tr is None:
            return p - self.offset
        lon, lat = self.tr.transform(p[:, 0], p[:, 1])
        x, y = self.frame.local_xy(lon, lat)
        return np.column_stack([np.asarray(x, float), np.asarray(y, float), p[:, 2] * self.zf - self.z0])

    def z(self, value: float) -> float:
        """The drawing's z of a height in the file's system."""
        return float(value) - float(self.offset[2]) if self.tr is None else float(value) * self.zf - self.z0


def _layer_points(lay: GdbLayer) -> np.ndarray:
    pts = []
    for f in lay.features:
        pts += [r for p in f.shapes.polys for r in p]
        pts += [t.reshape(-1, 3) for t in f.shapes.tris]
    return np.vstack(pts) if pts else np.zeros((0, 3))


def _lowest(lay: GdbLayer, pts) -> float | None:
    """The lowest height the layer gives (base fields, else its shapes' heights when they have any)."""
    if lay.kind == "outlines":
        vals = [_number(f.attrs, BASE_KEYS) for f in lay.features]
        vals = [v for v in vals if v is not None]
        if vals:
            return min(vals)
    z = pts[:, 2] if len(pts) else np.zeros(0)
    z = z[np.isfinite(z)]
    return float(z.min()) if len(z) and np.any(np.abs(z) > 1e-6) else None


def _settle_place(prj, layers, name):
    """A design with no place yet takes the file's (call after the checkpoint). Returns a shift for coordinates in
    the design's own system when they go beside a scan rather than where their numbers say (else None)."""
    from .geo import Location
    from .geodetect import has_real_coordinates, location_putting
    from .project import MODEL_GAP

    if prj.location.is_set:
        return None
    with_crs = [lay for lay in layers if lay.crs and _crs(lay.crs) is not None]
    main = with_crs[0] if with_crs else layers[0]
    same = [lay for lay in layers if lay.crs == main.crs]
    pts = np.vstack([_layer_points(lay) for lay in same])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return None
    lows = [v for v in (_lowest(lay, _layer_points(lay)) for lay in same) if v is not None]
    crs = _crs(main.crs)
    zmin = min(lows) * _z_factor(crs) if lows else 0.0
    lo, hi = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
    cx, cy = (lo + hi) / 2.0
    sb = prj.scene_bounds()
    g = prj.ground_z()
    mid_y = 0.0 if sb is None else float(sb[0][1] + sb[1][1]) / 2.0
    right = 0.0 if sb is None else float(sb[1][0]) + MODEL_GAP
    code = _metric_epsg(crs)
    if code is not None or crs is None:
        off = np.asarray(prj.offset, float)
        if has_real_coordinates(off):  # a scan in real-world coordinates, with no system named
            mid_x = 0.0 if sb is None else float(sb[0][0] + sb[1][0]) / 2.0
            if math.hypot(cx - off[0] - mid_x, cy - off[1] - mid_y) > SAME_SITE_KM * 1000.0:
                # too far to be the same coordinates: beside it, and the scan keeps its numbers
                return np.array([right - (lo[0] - off[0]), mid_y - (cy - off[1]), g - (zmin - off[2])])
            # near: the file is taken to be in the same coordinates, lined up with the scan
        elif sb is None and prj.data is None:
            if crs is None and max(abs(cx), abs(cy)) <= 1000.0:
                return None  # small numbers and no system: the drawing's own coordinates
            prj.offset = np.array([round(cx), round(cy), round(zmin, 3)], float)
        else:  # beside what is there, as an imported model goes
            prj.offset = np.array([lo[0] - right, cy - mid_y, zmin - g], float)
        if code is not None:
            prj.location = Location(epsg=code)
            prj.location_note = f"Placed on the map from {name}: {prj.location.describe()}"
        elif has_real_coordinates(prj.offset):
            prj.location_guess = {"what": name}  # real-world numbers but no system: the window asks
        return None
    # degrees, feet, or a system with no EPSG code: placed by latitude and longitude
    import pyproj

    tr = pyproj.Transformer.from_crs(crs, pyproj.CRS.from_epsg(4326), always_xy=True)
    lon0, lat0 = (float(v) for v in tr.transform(cx, cy))
    if not (math.isfinite(lon0) and math.isfinite(lat0)):
        return None
    prj.location = location_putting((0.0, 0.0), lon0, lat0, 0.0, zmin)
    if sb is not None:  # beside what is there
        local = ToDrawing(prj, main.crs).xyz(pts)
        llo, lhi = local[:, :2].min(axis=0), local[:, :2].max(axis=0)
        prj.location = location_putting((right - llo[0], mid_y - (llo[1] + lhi[1]) / 2.0), lon0, lat0, 0.0, zmin)
    prj.location_note = f"Placed on the map from {name}: {prj.location.describe()}"
    return None


# ---------------------------------------------------------------- bringing it in
def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _bbox_iou(a, b) -> np.ndarray:
    """IoU of box *a* (4,) against boxes *b* (n, 4) as (x0, y0, x1, y1)."""
    ix = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(area > 0, inter / np.where(area > 0, area, 1.0), 0.0)


def import_gdb(prj, path, height: float = 6.0) -> GdbResult:
    """Bring a File Geodatabase into *prj* (one undo step when something is added). See the module's notes."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    from . import gdb_textures
    from .loaders import MeshPart
    from .outlines import Building
    from .project import Layer, ModelObject, _translation

    path = Path(path)
    name = path.name
    try:
        h0 = float(height)
    except (TypeError, ValueError):
        h0 = math.nan
    if not (math.isfinite(h0) and h0 > 0):
        raise ValueError("The height must be more than 0.")
    from . import meshcache

    layers = meshcache.gdb_layers(path)  # read_layers, kept on disk for the next time (the "speed" switch)
    notes = []
    kinds = {lay.name: lay.kind for lay in layers}
    own = "Footprints" in kinds  # this app's own geodatabase: its 3D outlines are made from the buildings
    tables = sum(1 for lay in layers if lay.geometry is None)
    for lay in layers:
        k = kinds[lay.name]
        if lay.error:
            notes.append(f"The layer {lay.name} couldn't be read ({lay.error})")
        elif k == "lines" and not (own and lay.name == "Outlines3D"):
            notes.append(f"Left out: {_plural(len(lay.features), 'line')} (layer {lay.name})")
        elif k == "points":
            notes.append(f"Left out: {_plural(len(lay.features), 'point')} (layer {lay.name})")
        if lay.broken:
            notes.append(f"{_plural(lay.broken, 'shape')} in the layer {lay.name} couldn't be read")
    if tables:
        notes.append(f"Left out: {_plural(tables, 'table')} with no shapes")
    usable = [lay for lay in layers if kinds[lay.name] in ("outlines", "3d")]
    if not usable:
        raise ValueError(f"{name} has no outlines or 3D shapes to bring in"
                         + (f" ({'; '.join(notes)})" if notes else "") + ".")

    prj.checkpoint()
    before = prj.scene_bounds()
    placed_before = prj.location.is_set
    shift = _settle_place(prj, usable, name)
    if shift is not None:
        notes.append("The file's coordinates are far from the scan's, so what it holds was put beside the scan: set "
                     "the Location to place them both")
    mappers = {}

    def to_drawing(lay):
        if lay.crs not in mappers:
            mappers[lay.crs] = ToDrawing(prj, lay.crs, shift)
        return mappers[lay.crs]

    layer_names = {x.name.lower(): x.name for x in prj.layers}

    def app_layer(attrs) -> str:
        want = _word(attrs, LAYER_KEYS)
        if not want:
            return prj.current_layer
        if want.lower() not in layer_names:
            prj.layers.append(Layer(want, prj._next_layer_color()))
            layer_names[want.lower()] = want
        return layer_names[want.lower()]

    # outlines -> buildings
    next_id = max((b.id for b in prj.buildings), default=0) + 1
    new_buildings, flat_h, by_floors = [], 0, 0
    for lay in usable:
        if kinds[lay.name] != "outlines":
            continue
        tf = to_drawing(lay)
        for f in lay.features:
            base_f, roof_f = _number(f.attrs, BASE_KEYS), _number(f.attrs, ROOF_KEYS)
            tall, floors = _number(f.attrs, HEIGHT_KEYS), _number(f.attrs, FLOOR_KEYS)
            bname, blayer = _word(f.attrs, NAME_KEYS), app_layer(f.attrs)
            for rings in f.shapes.polys:
                local = [tf.xyz(r) for r in rings]
                if not all(np.all(np.isfinite(r)) for r in local[:1]):
                    continue
                try:
                    poly = Polygon(local[0][:, :2], [h[:, :2] for h in local[1:]
                                                     if len(h) >= 3 and np.all(np.isfinite(h))])
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                except Exception:
                    continue
                zs = np.asarray(rings[0], float)[:, 2]
                for p in (list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]):
                    if p.is_empty or p.area < 0.5:
                        continue
                    c = p.representative_point()
                    if base_f is not None:
                        base = tf.z(base_f)
                    elif np.any(np.abs(zs) > 1e-6):
                        base = tf.z(float(zs.min()))
                    else:
                        base = prj.ground_z((c.x, c.y))
                    if roof_f is not None and tf.z(roof_f) > base + 0.05:
                        roof = tf.z(roof_f)
                    elif tall is not None and tall * tf.zf > 0.05:
                        roof = base + tall * tf.zf
                    elif floors is not None and floors > 0:
                        roof, by_floors = base + floors * FLOOR_HEIGHT, by_floors + 1
                    else:
                        roof, flat_h = base + h0, flat_h + 1
                    new_buildings.append(Building(polygon=orient(p, 1.0), base_z=float(base), roof_z=float(roof),
                                                  id=next_id, name=bname, layer=blayer))
                    next_id += 1

    # 3D shapes -> models (a shape that is also an outline is left out, unless its roof is shaped)
    boxes = np.array([b.polygon.bounds for b in new_buildings], float).reshape(-1, 4)
    names = [b.name.lower() for b in new_buildings]
    dropped = np.zeros(len(new_buildings), bool)
    same, shaped = 0, 0
    groups = []  # (layer, name, triangles, attrs, paint: (texture coordinates, looks) or None)
    looks, look_ids = [], {}  # every material once: one picture is shared by all the shapes that wear it

    def paint_of(p, keep):
        """A painted feature's (texture coordinates, looks numbered in *looks*) for its kept triangles; else None."""
        if p is None:
            return None
        ids = []
        for lk in p.looks:
            key = ("picture", id(lk.image)) if lk.image is not None else ("colour", lk.color)
            if key not in look_ids:
                look_ids[key] = len(looks)
                looks.append(lk)
            ids.append(look_ids[key])
        look = np.append(np.asarray(ids, np.int64), -1)[p.look]
        return (p.uv, look) if keep is None else (p.uv[keep], look[keep])

    def joined(items):
        if all(pt is None for *_x, pt in items):
            return None
        uv = np.vstack([np.full((len(loc), 3, 2), np.nan) if pt is None else pt[0] for _f, _n, loc, pt in items])
        look = np.concatenate([np.full(len(loc), -1, np.int64) if pt is None else pt[1] for _f, _n, loc, pt in items])
        return uv, look

    for lay in usable:
        if kinds[lay.name] != "3d":
            continue
        tf = to_drawing(lay)
        mine = []
        for f in lay.features:
            tri = f.painted.tris if f.painted is not None else feature_triangles(f.shapes)
            if not len(tri):
                continue
            loc = tf.xyz(tri.reshape(-1, 3)).reshape(-1, 3, 3)
            keep = None
            if not np.all(np.isfinite(loc)):
                keep = np.all(np.isfinite(loc), axis=(1, 2))
                loc = loc[keep]
                if not len(loc):
                    continue
            fname = _word(f.attrs, NAME_KEYS)
            if len(boxes):
                v = loc.reshape(-1, 3)
                box = np.array([v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()])
                iou = _bbox_iou(box, boxes)
                named = np.array([bool(fname) and n == fname.lower() for n in names])
                k = int(np.argmax(np.where(named, iou + 1.0, iou)))
                if (named[k] and iou[k] >= 0.5) or iou[k] >= 0.9:
                    b = new_buildings[k]
                    z = v[:, 2]
                    if np.all((np.abs(z - b.base_z) <= 0.05) | (np.abs(z - b.roof_z) <= 0.05)):
                        same += 1  # a plain block: the outline is the same building, and can be edited
                        continue
                    if not dropped[k]:
                        dropped[k], shaped = True, shaped + 1
            mine.append((f, fname, loc, paint_of(f.painted, keep)))
        keys = {}
        for item in mine:
            f, fname = item[0], item[1]
            keys.setdefault(fname.lower() if fname else f"#{f.fid}", []).append(item)
        if len(keys) > MANY_MODELS:
            tri = np.vstack([loc for _f, _n, loc, _p in mine])
            groups.append((lay, lay.name, tri, mine[0][0].attrs, joined(mine)))
            notes.append(f"The layer {lay.name} has {len(keys):,} 3D shapes: brought in as one model")
        else:
            for key, items in keys.items():
                gname = items[0][1] or f"{lay.name} {items[0][0].fid}"
                groups.append((lay, gname, np.vstack([loc for _f, _n, loc, _p in items]), items[0][0].attrs,
                               joined(items)))

    buildings = [b for b, d in zip(new_buildings, dropped) if not d]
    models = []
    for lay, gname, tri, attrs, paint in groups:
        v = tri.reshape(-1, 3)
        lo, hi = v.min(axis=0), v.max(axis=0)
        base = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]])
        if paint is None:
            parts = [MeshPart(vertices=v - base, faces=np.arange(len(v), dtype=np.int64).reshape(-1, 3), name=gname)]
        else:  # a part for each picture (and one for the plain colours)
            parts = gdb_textures.mesh_parts(gname, tri, paint[0], paint[1], looks, base)
        m = ModelObject(id=prj._next_model_id(), name=prj._unique_model_name(gname), parts=parts,
                        matrix=_translation(*base), layer=app_layer(attrs), source=str(path.resolve()))
        prj.models.append(m)
        models.append(m)
    if buildings:
        prj.buildings.extend(buildings)
        prj._rebuild()

    if same:
        notes.append(f"{_plural(same, '3D shape')} left out: the same buildings as the outlines (brought in as "
                     "buildings you can edit)")
    if shaped:
        notes.append(f"{_plural(shaped, 'building')} with a shaped roof came in as 3D models (their outlines left "
                     "out)")
    if flat_h:
        notes.append(f"{_plural(flat_h, 'outline')} had no height in the file: made {h0:g} m tall")
    if by_floors:
        notes.append(f"{_plural(by_floors, 'building')} made {FLOOR_HEIGHT:g} m a floor from the file's floors")
    unpainted = sum(lay.unpainted for lay in usable if kinds[lay.name] == "3d")
    if unpainted:
        notes.append(f"The pictures (textures) of {_plural(unpainted, '3D shape')} couldn't be read: they came in "
                     "plain")
    if placed_before and before is not None and (buildings or models):
        got = prj.scene_bounds()
        mid_before = (before[0][:2] + before[1][:2]) / 2.0
        new_lo = np.min([b.polygon.bounds[:2] for b in buildings] + [m.bounds()[0][:2] for m in models], axis=0)
        new_hi = np.max([b.polygon.bounds[2:] for b in buildings] + [m.bounds()[1][:2] for m in models], axis=0)
        d = float(np.hypot(*((new_lo + new_hi) / 2.0 - mid_before)))
        if got is not None and d > SAME_SITE_KM * 1000.0:
            notes.append(f"What came in is {d / 1000.0:,.0f} km from the rest of the design (where the file says)")
    what = ", ".join(t for t in (_plural(len(buildings), "building") if buildings else "",
                                 _plural(len(models), "3D model") if models else "") if t)
    if placed_before and what:
        prj.location_note = f"From {name}: {what} placed where the file says on the map"
    return GdbResult(models, buildings, notes)
