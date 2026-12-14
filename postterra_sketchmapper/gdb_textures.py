"""Pictures (textures) and colours (materials) on the MultiPatch shapes of an Esri File Geodatabase, read straight from
its files. GDAL, which reads the shapes for gdb_import, leaves them out, so they would come in grey.

A table is a ``.gdbtable`` (its rows) and a ``.gdbtablx`` (where each row starts); ``a00000001.gdbtable`` lists the
tables by name (GDAL's ``filegdbtable.cpp`` and Even Rouault's FGDB spec describe both). A MultiPatch row's shape is
Esri's general multipatch (shape type 54) packed with variable-length integers (varuint: 7 bits a byte, low first;
varint: the same with the first byte's 0x40 bit the sign). Past the corners and their heights it carries what its
flags say, as ArcGIS Pro and PostTerra CloudMapper write it (worked out from both; checked on every row of 300 such
geodatabases, each read to its last byte):

* ``varuint`` type | 0x80000000 heights | 0x08000000 normals | 0x04000000 textures | 0x01000000 materials;
  ``varuint`` points; ``varuint`` the shape's size unpacked; ``varuint`` parts; 4 ``varuint`` box; ``varuint``
  points of each part but the last; ``varuint`` each part's type (0 strip, 1 fan, 2-5 rings, 6 triangles) |
  its material << 16;
* ``varint`` x, y steps of every point (``/ xy scale + origin``), then z steps (``/ z scale + origin``);
* normals: ``varint`` x, y, z steps of every point (``/ 128 - 1``): not needed here, skipped;
* textures: ``varuint`` count, ``varuint`` 2, ``varuint`` count of each part but the last (0: a part without a
  picture), then ``float32`` u, v pairs, v counted down from the picture's top;
* materials: ``varuint`` count, ``varuint`` 3, ``varuint`` where the first starts, ``varuint`` the size of each (with
  textures they start after an ``int32`` of their total size), then each: ``0x01`` r g b, then (a picture)
  ``0x02`` 3 ``uint16`` width, height ``int32`` bytes ``int32`` 3 and the JPEG, then ``0x04 0x01``.

Anything else (measures, curves, a row that doesn't end where the layout says) gives no pictures, and the shape comes in
from GDAL's reading as before.
"""
from __future__ import annotations

import hashlib
import io
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GENERAL_MULTIPATCH = 54
HAS_Z, HAS_M, HAS_CURVES, HAS_NORMALS, HAS_TEXTURES, HAS_MATERIALS = (
    0x80000000, 0x40000000, 0x20000000, 0x08000000, 0x04000000, 0x01000000)
CHUNK = 1 << 20  # variable-length numbers decoded at a time (bounds the memory a huge shape takes)
PALETTE_CELL = 4  # pixels a side of each colour in a picture of colours (many plain colours on one model)
MAX_UV = 1e5  # texture coordinates further out than this are broken (tiled walls go to a few thousand)


# ---------------------------------------------------------------- numbers
def _varuint(b, i: int) -> tuple[int, int]:
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        if not c & 0x80:
            return v, i
        s += 7
        if s > 63:
            raise ValueError("a number too long")


def _varints(a: np.ndarray, i: int, k: int, signed: bool = True) -> tuple[np.ndarray, int]:
    """*k* variable-length numbers from ``a[i:]`` (uint8), decoded together; and where they end."""
    out = np.empty(k, np.int64)
    done = 0
    while done < k:
        m = min(k - done, CHUNK)
        win = a[i:i + m * 10]
        ends = np.flatnonzero(win < 0x80)
        if len(ends) < m:
            raise ValueError("the shape ends too soon")
        ends = ends[:m]
        n = int(ends[-1]) + 1
        b = win[:n].astype(np.int64)
        starts = np.empty(m, np.int64)
        starts[0] = 0
        starts[1:] = ends[:-1] + 1
        lens = ends - starts + 1
        if int(lens.max()) > 9:
            raise ValueError("a number too long")
        pos = np.arange(n, dtype=np.int64) - np.repeat(starts, lens)
        if signed:
            first = pos == 0
            pay = np.where(first, b & 0x3F, b & 0x7F)
            shift = np.where(first, 0, 7 * pos - 1)
        else:
            pay, shift = b & 0x7F, 7 * pos
        vals = np.add.reduceat(pay << shift, starts)
        if signed:
            vals = np.where(b[starts] & 0x40, -vals, vals)
        out[done:done + m] = vals
        done += m
        i += n
    return out, i


def _skip(a: np.ndarray, i: int, k: int) -> int:
    """Where *k* variable-length numbers from ``a[i:]`` end (they aren't decoded)."""
    while k > 0:
        m = min(k, CHUNK)
        ends = np.flatnonzero(a[i:i + m * 10] < 0x80)
        if len(ends) < m:
            raise ValueError("the shape ends too soon")
        i += int(ends[m - 1]) + 1
        k -= m
    return i


# ---------------------------------------------------------------- tables
_FIXED = {0: 2, 1: 4, 2: 4, 3: 8, 5: 8, 10: 16, 11: 16, 13: 8, 14: 8, 15: 8, 16: 10}  # bytes of fixed-size values
_SIZED = (4, 7, 8, 12)  # string, geometry, binary, XML: a varuint length, then the bytes


@dataclass
class GeomField:
    x0: float
    y0: float
    xy_scale: float
    z0: float = 0.0
    z_scale: float = 1.0


class Table:
    """One table's rows, read for their shapes. Raises ValueError for what it can't read."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = f.read(40)
            if len(head) < 40:
                raise ValueError("not a table")
            self.version = struct.unpack_from("<i", head, 0)[0]
            if self.version not in (3, 4):
                raise ValueError(f"table version {self.version}")
            at = struct.unpack_from("<Q", head, 32)[0]
            f.seek(at)
            n = struct.unpack("<I", f.read(4))[0]
            if not 10 <= n <= 10 * 1024 * 1024:
                raise ValueError("bad field list")
            d = f.read(n)
        self.geom_type = d[4]  # 9: MultiPatch
        self.utf8 = bool(d[5] & 1)
        has_m, has_z = bool(d[7] & 0x40), bool(d[7] & 0x80)
        count = struct.unpack_from("<H", d, 8)[0]
        i = 10
        self.fields = []  # (type, nullable)
        self.geom_index, self.geom = -1, None
        for _ in range(count):
            i += 1 + 2 * d[i]  # name
            i += 1 + 2 * d[i]  # alias
            t = d[i]
            i += 1
            if t in (7, 9):
                flags = d[i + 1]
                i += 2
                if t == 9:
                    raise ValueError("a raster field")
                wkt = struct.unpack_from("<H", d, i)[0]
                i += 2 + wkt
                gf = d[i]
                i += 1
                fm, fz = bool(gf & 2), bool(gf & 4)
                x0, y0, xys = struct.unpack_from("<3d", d, i)
                i += 24
                if fm:
                    i += 16
                z0, zs = struct.unpack_from("<2d", d, i) if fz else (0.0, 1.0)
                i += 16 if fz else 0
                i += 8 + 8 * fm + 8 * fz  # tolerances
                i += 32 + 16 * has_z + 16 * has_m + 1  # extent, a zero byte
                grids = struct.unpack_from("<I", d, i)[0]
                i += 4 + 8 * grids
                if xys == 0 or zs == 0:
                    raise ValueError("a zero scale")
                self.geom_index, self.geom = len(self.fields), GeomField(x0, y0, xys, z0, zs)
            elif t == 4:
                flags = d[i + 4]
                default, i = _varuint(d, i + 5)
                i += default
            elif t in (6, 8, 10, 11, 12):
                flags = d[i + 1]
                i += 2
            elif t in _FIXED:
                flags = d[i + 1]
                i += 3 + d[i + 2]
            else:
                raise ValueError(f"field type {t}")
            self.fields.append((t, bool(flags & 1)))
        if self.geom is None:
            raise ValueError("no shapes")
        self.null_bytes = (sum(nl for _t, nl in self.fields) + 7) // 8
        self._offsets()

    def _offsets(self):
        x = self.path.with_suffix(".gdbtablx").read_bytes()
        if self.version == 3:
            blocks, total, size = struct.unpack_from("<IiI", x, 4)
            bitmap = None
            if blocks:
                tr = 16 + size * 1024 * blocks
                words, bits = struct.unpack_from("<II", x, tr)
                if words:
                    bitmap = np.frombuffer(x, np.uint8, (bits + 7) // 8, tr + 16)
        else:
            blocks, size = struct.unpack_from("<QI", x, 4)
            tr = 16 + size * 1024 * blocks
            total, bitmap = 0, None
            if blocks:
                total, section = struct.unpack_from("<QI", x, tr)
                if section == 22 + 32768 + 52 and x[tr + 12:tr + 18] == b"\x01\x00\x01\x00\x00\x00":
                    bitmap = np.frombuffer(x, np.uint8, 32768, tr + 12 + 22)
                elif section:
                    raise ValueError("row numbers not known")  # GDAL can't name the rows rightly either
        if not 4 <= size <= 6:
            raise ValueError("bad row list")
        raw = np.frombuffer(x, np.uint8, size * 1024 * blocks, 16).reshape(-1, size).astype(np.uint64)
        offsets = np.zeros(len(raw), np.uint64)
        for k in range(size):
            offsets |= raw[:, k] << np.uint64(8 * k)
        self.total = int(total)
        if bitmap is not None:
            present = np.unpackbits(bitmap, bitorder="little").astype(bool)
            row_block = np.arange(self.total) // 1024
            row_block = row_block[row_block < len(present)]
            before = np.concatenate([[0], np.cumsum(present)])[row_block]
            at = before * 1024 + np.arange(len(row_block)) % 1024
            ok = present[row_block] & (at < len(offsets))
            full = np.zeros(self.total, np.uint64)
            full[:len(row_block)][ok] = offsets[at[ok]]
            offsets = full
        self.offsets = offsets[:self.total]

    def shape(self, fid: int, f, need=None) -> bytes | None:
        """Row *fid*'s shape (its bytes), from the open table file *f*; None for no row or no shape. With *need*
        (a test of the shape's first bytes), a shape that fails it is None without its whole row being read."""
        if not 1 <= fid <= len(self.offsets):
            return None
        at = int(self.offsets[fid - 1])
        if not at:
            return None
        f.seek(at)
        n = struct.unpack("<i", f.read(4))[0]
        if n <= 0:
            return None
        row = f.read(min(n, 1024))
        while True:
            try:
                i, size = self._shape_at(row)
                if need is not None and not need(row[i:i + min(size, 16)]):
                    return None
                if i + size > len(row) and len(row) < n:
                    row += f.read(n - len(row))
                return bytes(row[i:i + size]) if size else None
            except IndexError:
                if len(row) >= n:
                    raise ValueError("a row too short") from None
                row += f.read(n - len(row))

    def _shape_at(self, row) -> tuple[int, int]:
        """Where row's shape starts and its length (0: none)."""
        i, k = self.null_bytes, 0
        for j, (t, nullable) in enumerate(self.fields):
            if nullable:
                null = (row[k >> 3] >> (k & 7)) & 1
                k += 1
                if null:
                    if j == self.geom_index:
                        return i, 0
                    continue
            if t == 6:
                continue
            if t in _SIZED:
                size, i = _varuint(row, i)
                if j == self.geom_index:
                    if size:
                        row[i]  # noqa: B018 - an IndexError while the row is only partly read
                    return i, size
                i += size
            else:
                i += _FIXED[t]
        return i, 0


def tables(folder, cache: dict | None = None) -> dict:
    """Lower-case table name -> its .gdbtable file, from the geodatabase's list of tables (a00000001)."""
    folder = Path(folder)
    t = Table.__new__(Table)  # the list has no shapes: read its rows' names directly
    out = {}
    path = folder / "a00000001.gdbtable"
    try:
        data = path.read_bytes()
        at = struct.unpack_from("<Q", data, 32)[0]
        n = struct.unpack_from("<I", data, at)[0]
        d = data[at + 4:at + 4 + n]
        utf8 = bool(d[5] & 1)
        count = struct.unpack_from("<H", d, 8)[0]
        i, fields = 10, []
        for _ in range(count):
            nl = d[i]
            name = d[i + 1:i + 1 + 2 * nl].decode("utf-16-le", "replace")
            i += 1 + 2 * nl
            i += 1 + 2 * d[i]
            ty = d[i]
            i += 1
            if ty == 4:
                flags = d[i + 4]
                default, i = _varuint(d, i + 5)
                i += default
            elif ty in (6, 8, 10, 11, 12):
                flags = d[i + 1]
                i += 2
            elif ty in _FIXED:
                flags = d[i + 1]
                i += 3 + d[i + 2]
            else:
                return out
            fields.append((name.lower(), ty, bool(flags & 1)))
        t.path, t.version = path, struct.unpack_from("<i", data, 0)[0]
        t._offsets()
        null_bytes = (sum(nl for _n, _t, nl in fields) + 7) // 8
        for r, off in enumerate(t.offsets):
            off = int(off)
            if not off:
                continue
            size = struct.unpack_from("<i", data, off)[0]
            if size <= 0:
                continue
            row = data[off + 4:off + 4 + size]
            i, k, name = null_bytes, 0, None
            for fname, ty, nullable in fields:
                if nullable:
                    null = (row[k >> 3] >> (k & 7)) & 1
                    k += 1
                    if null:
                        continue
                if ty == 6:
                    continue
                if ty in _SIZED:
                    m, i = _varuint(row, i)
                    if fname == "name":
                        name = (row[i:i + m].decode("utf-8", "replace") if utf8 or ty != 4
                                else row[i:i + m].decode("utf-16-le", "replace"))
                    i += m
                else:
                    i += _FIXED[ty]
            if name:
                file = folder / f"a{r + 1:08x}.gdbtable"
                if file.is_file():
                    out.setdefault(name.lower(), file)
    except (OSError, ValueError, IndexError, struct.error):
        _failed(cache)
    return out


# ---------------------------------------------------------------- what a shape wears
@dataclass(eq=False)
class Look:
    """A material: its colour, and its picture (H, W, 3) when it has one."""

    color: tuple | None = None
    image: np.ndarray | None = None


@dataclass
class Painted:
    """A MultiPatch shape with what it wears: triangles (k, 3, 3) in the file's coordinates, their corners' texture
    coordinates (k, 3, 2; u, v from the picture's bottom left, NaN where a triangle has no picture) and each
    triangle's Look (an index into *looks*, -1 for none)."""

    tris: np.ndarray
    uv: np.ndarray
    look: np.ndarray
    looks: list = field(default_factory=list)

    @property
    def textured(self) -> bool:
        return any(lk.image is not None for lk in self.looks)


def wears_something(head: bytes) -> bool:
    """True when a shape's first bytes say it is a general multipatch with materials."""
    try:
        t, _ = _varuint(head, 0)
    except IndexError:
        return False
    return (t & 0xFF) == GENERAL_MULTIPATCH and bool(t & HAS_MATERIALS)


def _failed(cache: dict | None):
    """Note that something couldn't be read, so what came out isn't kept (meshcache): it may read next time."""
    if cache is not None:
        cache["failed"] = True  # no picture's digest is a str


def _picture(data: bytes, cache: dict):
    """A material's picture as an (H, W, 3) array (the same array for the same bytes); None if it can't be read."""
    key = hashlib.sha1(data).digest()
    if key not in cache:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as im:
                cache[key] = np.asarray(im.convert("RGB"))
        except Exception:
            cache[key] = None
            _failed(cache)
    return cache[key]


def _record(r: bytes, cache: dict) -> Look:
    look, j = Look(), 0
    while j < len(r):
        tag = r[j]
        j += 1
        if tag == 1:
            look.color = tuple(int(c) for c in r[j:j + 3])
            j += 3
        elif tag == 2:
            size = struct.unpack_from("<i", r, j + 5)[0]
            if not 0 < size <= len(r) - (j + 13):
                break
            look.image = _picture(r[j + 13:j + 13 + size], cache)
            j += 13 + size
        else:  # 0x04 0x01 ends each record as written so far; one byte each, else stop
            j += 1
    if look.image is None and look.color is None:
        look.color = (200, 200, 200)
    return look


def _ring_triangles(pts: np.ndarray, rings: list) -> np.ndarray:
    """A polygon (lists of point indices: outline, then holes) as triangles of those indices."""
    from .gdb_import import triangulate

    if not rings or len(rings[0]) < 3:
        return np.zeros((0, 3), np.int64)
    tri = triangulate([pts[r] for r in rings])
    where = {}
    for r in rings:
        for idx in r:
            where.setdefault(tuple(pts[idx]), idx)
    allidx = np.concatenate(rings)
    out = np.empty((len(tri), 3), np.int64)
    for k, t in enumerate(tri):
        for c in range(3):
            idx = where.get(tuple(t[c]))
            if idx is None:  # a point made by the triangulation: the nearest corner's picture spot
                idx = int(allidx[np.argmin(np.sum((pts[allidx] - t[c]) ** 2, axis=1))])
            out[k, c] = idx
    return out


def painted(blob: bytes, geom: GeomField, cache: dict) -> Painted | None:
    """What the multipatch shape *blob* wears; None when it wears nothing, or isn't laid out as known."""
    a = np.frombuffer(blob, np.uint8)
    t, i = _varuint(blob, 0)
    if (t & 0xFF) != GENERAL_MULTIPATCH or not t & HAS_MATERIALS or t & (HAS_M | HAS_CURVES):
        return None
    n, i = _varuint(blob, i)
    if n == 0:
        return None
    _size, i = _varuint(blob, i)
    nparts, i = _varuint(blob, i)
    if not 0 < nparts <= n:
        return None
    _box, i = _varints(a, i, 4, signed=False)
    counts, i = _varints(a, i, nparts - 1, signed=False)
    counts = np.append(counts, n - counts.sum())
    types, i = _varints(a, i, nparts, signed=False)
    if (counts < 0).any():
        return None
    xy, i = _varints(a, i, 2 * n)
    pts = np.empty((n, 3))
    pts[:, :2] = np.cumsum(xy.reshape(n, 2), axis=0) / geom.xy_scale + [geom.x0, geom.y0]
    if t & HAS_Z:
        z, i = _varints(a, i, n)
        pts[:, 2] = np.cumsum(z) / geom.z_scale + geom.z0
    else:
        pts[:, 2] = 0.0
    if t & HAS_NORMALS:
        i = _skip(a, i, 3 * n)
    uv = np.full((n, 2), np.nan)
    textured = np.zeros(nparts, bool)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    if t & HAS_TEXTURES:
        ntex, i = _varuint(blob, i)
        dim, i = _varuint(blob, i)
        tc, i = _varints(a, i, nparts - 1, signed=False)
        tc = np.append(tc, ntex - tc.sum())
        if dim < 2 or (tc < 0).any() or i + ntex * dim * 4 > len(blob):
            return None
        coords = np.frombuffer(blob, "<f4", ntex * dim, i).reshape(-1, dim)[:, :2].astype(np.float64)
        i += ntex * dim * 4
        at = 0
        for p in range(nparts):
            got = coords[at:at + tc[p]]
            # (a picture repeats past 0..1, as tiled walls do; numbers past MAX_UV are taken as broken)
            if tc[p] == counts[p] and tc[p] and np.isfinite(got).all() and np.abs(got).max() <= MAX_UV:
                uv[starts[p]:starts[p] + counts[p]] = got
                textured[p] = True
            at += int(tc[p])
        uv[:, 1] = 1.0 - uv[:, 1]  # the file counts v down from the picture's top
    nmat, i = _varuint(blob, i)
    _kind, i = _varuint(blob, i)
    offs, i = _varints(a, i, nmat + 1, signed=False)
    offs = np.cumsum(offs)
    if nmat == 0 or i + int(offs[-1]) != len(blob) or (np.diff(offs) < 0).any():
        return None  # not laid out as known: the shape comes in plain
    looks = [_record(blob[i + int(offs[k]):i + int(offs[k + 1])], cache) for k in range(nmat)]

    pieces, mats = [], []
    rings, ring_mat = [], -1

    def close_rings():
        if rings:
            pieces.append(_ring_triangles(pts, rings))
            mats.append(ring_mat)
            rings.clear()

    for p in range(nparts):
        kind, mat = int(types[p]) & 0xF, int(types[p]) >> 16
        mat = mat if mat < nmat else -1
        s, c = int(starts[p]), int(counts[p])
        idx = np.arange(s, s + c, dtype=np.int64)
        if kind in (2, 4) or (kind in (3, 5) and not rings):
            close_rings()
            rings.append(idx)
            ring_mat = mat
            continue
        if kind in (3, 5):
            rings.append(idx)
            continue
        close_rings()
        if kind == 6:
            tri = idx[:c - c % 3].reshape(-1, 3)
        elif kind == 0 and c >= 3:  # a strip: every other triangle turned back to face the same way
            k = np.arange(c - 2)
            odd = k % 2 == 1
            tri = np.column_stack([np.where(odd, k + 1, k), np.where(odd, k, k + 1), k + 2]) + s
        elif kind == 1 and c >= 3:
            k = np.arange(1, c - 1)
            tri = np.column_stack([np.full(len(k), s), k + s, k + 1 + s])
        else:
            continue
        pieces.append(tri)
        mats.append(mat)
    close_rings()
    pieces = [(pc, m) for pc, m in zip(pieces, mats) if len(pc)]
    if not pieces:
        return None
    idx = np.vstack([pc for pc, _m in pieces])
    look = np.concatenate([np.full(len(pc), m, np.int64) for pc, m in pieces])
    tuv = uv[idx]
    lost = np.isnan(tuv).any(axis=(1, 2))
    tuv[lost] = np.nan
    return Painted(tris=pts[idx], uv=tuv, look=look, looks=looks)


def read_painted(folder, layers, cache: dict | None = None) -> tuple[dict, dict]:
    """{(layer name, fid): Painted} for the MultiPatch features of *layers* (gdb_import's GdbLayers) that wear
    pictures or colours, and {layer name: how many shapes said they do but couldn't be read}."""
    cache = {} if cache is None else cache
    names = tables(folder, cache)
    out, unread = {}, {}
    for lay in layers:
        if not lay.features:
            continue
        path = names.get(lay.name.lower())
        if path is None:
            continue
        try:
            table = Table(path)
        except (OSError, ValueError, IndexError, struct.error):
            _failed(cache)
            continue
        if table.geom_type != 9:
            continue
        with open(table.path, "rb") as f:
            for feat in lay.features:
                try:
                    blob = table.shape(feat.fid, f, need=wears_something)
                except (OSError, ValueError, IndexError, struct.error) as e:
                    if isinstance(e, OSError):
                        _failed(cache)
                    unread[lay.name] = unread.get(lay.name, 0) + 1
                    continue
                if blob is None:
                    continue
                try:
                    p = painted(blob, table.geom, cache)
                except (ValueError, IndexError, struct.error):
                    p = None
                if p is None:
                    unread[lay.name] = unread.get(lay.name, 0) + 1
                else:
                    out[(lay.name, feat.fid)] = p
    return out, unread


# ---------------------------------------------------------------- parts for the app
def mesh_parts(name: str, tris: np.ndarray, uv: np.ndarray, look: np.ndarray, looks: list, base) -> list:
    """MeshParts of triangles (k, 3, 3) wearing *looks*: one part for each material's picture, the rest in one part
    of its colour (or, with many colours, one part painted from a small picture of them)."""
    from .loaders import MeshPart

    base = np.asarray(base, float)
    parts = []

    def part(sel, **kw):
        v = tris[sel].reshape(-1, 3) - base
        return MeshPart(vertices=v, faces=np.arange(len(v), dtype=np.int64).reshape(-1, 3), **kw)

    has_pic = np.array([lk.image is not None for lk in looks] + [False], bool)
    pic = has_pic[look] & ~np.isnan(uv).any(axis=(1, 2))
    for m in sorted({int(x) for x in look[pic]}):
        sel = pic & (look == m)
        parts.append(part(sel, uv=uv[sel].reshape(-1, 2), image=looks[m].image))
    rest = ~pic
    if rest.any():
        colours = np.array([looks[m].color if m >= 0 and looks[m].color is not None else (200, 200, 200)
                            for m in look[rest]], np.uint8).reshape(-1, 3)
        plain = look[rest] < 0
        uniq, which = np.unique(colours, axis=0, return_inverse=True)
        which = which.reshape(-1)
        if len(uniq) == 1:
            parts.append(part(rest, color=None if plain.all() else tuple(int(c) for c in uniq[0])))
        else:  # a picture of the colours, each triangle on its colour's square
            side = int(np.ceil(np.sqrt(len(uniq))))
            img = np.zeros((side * PALETTE_CELL, side * PALETTE_CELL, 3), np.uint8)
            for k, c in enumerate(uniq):
                r, q = divmod(k, side)
                img[r * PALETTE_CELL:(r + 1) * PALETTE_CELL, q * PALETTE_CELL:(q + 1) * PALETTE_CELL] = c
            r, q = np.divmod(which, side)
            u = (q + 0.5) / side
            v = 1.0 - (r + 0.5) / side  # v counted up from the picture's bottom
            spot = np.repeat(np.column_stack([u, v]), 3, axis=0)
            parts.append(part(rest, uv=spot, image=img))
    for k, p in enumerate(parts):
        p.name = name if len(parts) == 1 else f"{name} {k + 1}"
    return parts
