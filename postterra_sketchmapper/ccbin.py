"""Read (and write) CloudCompare ``.bin`` files (the "CCB2" format): saved outlines and point clouds.

CloudCompare / Cloud Mapper save outlines as *polylines*. Each polyline points into a small
"vertices" point cloud by index. This module rebuilds that tree and gives back plain numpy
polylines in real-world coordinates.

Supported objects: groups, point clouds (with colours, normals and scalar fields) and polylines.
Meshes, images, labels and plugin objects stop the reader with a clear message, because the
format has no sizes to skip unknown objects with.

Byte layout follows CloudCompare's own ``fromFile`` code (ccObject, ccHObject, ccPointCloud,
ccPolyline, ccScalarField, ccColorScale). Raw fields are little-endian; fields written through
``QDataStream`` (names, metadata, polyline style) are big-endian, and QDataStream writes floats
as 8-byte doubles.
"""
from __future__ import annotations

import datetime as _dt
import math
import struct
import uuid as _uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Class IDs (CloudCompare ccObject.h)
HIERARCHY_OBJECT = 0x1
POINT_CLOUD = 0x101
MESH = 0x201
POLY_LINE = 0x801
MATERIAL_SET = 0x1000006
RGB_COLOR_ARRAY = 0x10000012
RGBA_COLOR_ARRAY = 0x400000012
NORMALS_ARRAY = 0x20000012
NORMAL_INDEXES_ARRAY = 0x40000012
TEX_COORDS_ARRAY = 0x80000012
_CUSTOM_BIT = 0x80
# arrays that can be stored as objects of their own: class id -> (components, bytes per component)
_ARRAY_LAYOUTS = {TEX_COORDS_ARRAY: (2, 4), NORMALS_ARRAY: (3, 4), NORMAL_INDEXES_ARRAY: (1, 4),
                  RGB_COLOR_ARRAY: (3, 1), RGBA_COLOR_ARRAY: (4, 1)}

_TYPE_NAMES = {
    POINT_CLOUD: "point cloud", MESH: "mesh", POLY_LINE: "polyline", 0x205: "mesh group",
    0x203: "sub-mesh", 0x800001: "facet", 0x1001: "image", 0x2001: "sensor", 0x23: "2D label",
    0x43: "viewport", 0x63: "viewport label", 0x2000002: "clipping box", 0x4000003: "transformation buffer",
}

# Bigger point clouds are thinned out while reading (polyline vertex clouds never are)
DEFAULT_MAX_CLOUD_POINTS = 3_000_000
_CHUNK_ROWS = 1 << 20


class CCBinError(ValueError):
    """The file is not a CloudCompare BIN, or holds something this reader can't read."""


@dataclass
class CCNode:
    """One object of the CloudCompare tree."""

    class_id: int
    unique_id: int
    name: str
    meta: dict = field(default_factory=dict)
    visible: bool = True
    children: list = field(default_factory=list)
    parent: "CCNode | None" = field(default=None, repr=False)
    # point clouds
    points: np.ndarray | None = field(default=None, repr=False)  # (N, 3) local (shifted) coords
    point_count: int = 0  # number of points in the file (before thinning)
    stride: int = 1  # every stride-th point was kept
    colors: np.ndarray | None = field(default=None, repr=False)  # (N, 3) uint8
    scalar_fields: dict = field(default_factory=dict, repr=False)
    # clouds and polylines
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    scale: float = 1.0
    # polylines (and meshes: vertex_cloud_id)
    vertex_cloud_id: int = 0
    indices: np.ndarray | None = field(default=None, repr=False)
    closed: bool = False
    color: tuple = (255, 255, 255)
    width: float = 0.0
    # meshes
    triangles: np.ndarray | None = field(default=None, repr=False)  # (M, 3) vertex indexes
    tri_materials: np.ndarray | None = field(default=None, repr=False)  # (M,) material index or -1
    tri_texcoords: np.ndarray | None = field(default=None, repr=False)  # (M, 3) indexes into the UV array
    texcoords_id: int = 0
    materials_id: int = 0
    # arrays stored as objects (texture coordinates, normals...)
    array: np.ndarray | None = field(default=None, repr=False)
    # material sets
    materials: list = field(default_factory=list, repr=False)  # dicts: name, texture, diffuse (RGBA 0..1)
    textures: dict = field(default_factory=dict, repr=False)  # texture file name -> PNG bytes

    @property
    def is_cloud(self) -> bool:
        return self.class_id == POINT_CLOUD

    @property
    def is_polyline(self) -> bool:
        return self.class_id == POLY_LINE

    @property
    def is_mesh(self) -> bool:
        return self.class_id == MESH

    @property
    def is_group(self) -> bool:
        return self.class_id == HIERARCHY_OBJECT

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def global_points(self) -> np.ndarray | None:
        """Cloud points in real-world coordinates (``local / scale - shift``)."""
        if self.points is None:
            return None
        return self.points.astype(np.float64) / self.scale - self.shift


@dataclass
class Polyline:
    name: str
    points: np.ndarray  # (N, 3) float64
    closed: bool
    color: tuple
    meta: dict
    group: list  # names of the objects above it, root first
    group_meta: list  # their metadata, same order
    key: int  # identity of this polyline in the tree
    parent_key: int  # identity of the object it sits under (a group or another polyline)


# =========================================================================== low-level reading
class _Reader:
    def __init__(self, f, size: int):
        self.f = f
        self.size = size

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise CCBinError("The file ends too early (it may be damaged or still being copied).")
        return b

    def skip(self, n: int):
        if self.f.tell() + n > self.size:
            raise CCBinError("The file ends too early (it may be damaged or still being copied).")
        self.f.seek(n, 1)

    def rows(self, count: int, row_bytes: int, stride: int) -> bytes:
        """Read *count* fixed-size rows, keeping every *stride*-th one."""
        if stride <= 1:
            return self.read(count * row_bytes)
        out = []
        chunk = max(1, _CHUNK_ROWS // stride) * stride
        done = 0
        while done < count:
            n = min(chunk, count - done)
            block = np.frombuffer(self.read(n * row_bytes), np.uint8).reshape(n, row_bytes)
            out.append(block[::stride].tobytes())
            done += n
        return b"".join(out)

    # raw little-endian fields
    def _s(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def u8(self):
        return self._s("<B")

    def bool(self):
        return self._s("<B") != 0

    def u16(self):
        return self._s("<H")

    def i32(self):
        return self._s("<i")

    def u32(self):
        return self._s("<I")

    def u64(self):
        return self._s("<Q")

    def f64(self):
        return self._s("<d")

    def vec3d(self):
        return np.array(struct.unpack("<3d", self.read(24)))

    # QDataStream fields (big-endian; floats are written as 8-byte doubles)
    def q_i8(self):
        return self._s(">b")

    def q_u8(self):
        return self._s(">B")

    def q_bool(self):
        return self._s(">B") != 0

    def q_i16(self):
        return self._s(">h")

    def q_u16(self):
        return self._s(">H")

    def q_i32(self):
        return self._s(">i")

    def q_u32(self):
        return self._s(">I")

    def q_i64(self):
        return self._s(">q")

    def q_u64(self):
        return self._s(">Q")

    def q_f64(self):
        return self._s(">d")

    def q_string(self) -> str:
        n = self.q_u32()
        if n == 0xFFFFFFFF:
            return ""
        if n > self.size:
            raise CCBinError("Damaged text field in the file.")
        return self.read(n).decode("utf-16-be", errors="replace")

    def q_bytes(self) -> bytes:
        n = self.q_u32()
        return b"" if n == 0xFFFFFFFF else self.read(n)

    def q_variant(self, key: str = ""):
        t = self.q_u32()
        self.q_u8()  # "is null" flag (Qt >= 4.2)
        if t == 0:
            return None
        if t == 1:
            return self.q_bool()
        if t == 2:
            return self.q_i32()
        if t == 3:
            return self.q_u32()
        if t in (4, 32):  # LongLong, Long
            return self.q_i64()
        if t in (5, 35):  # ULongLong, ULong
            return self.q_u64()
        if t in (6, 38):  # Double, Float (floats are stored as doubles)
            return self.q_f64()
        if t == 7:
            return chr(self.q_u16())
        if t in (8, 28):  # QVariantMap, QVariantHash
            return {self.q_string(): self.q_variant(key) for _ in range(self.q_u32())}
        if t == 9:
            return [self.q_variant(key) for _ in range(self.q_u32())]
        if t == 10:
            return self.q_string()
        if t == 11:
            return [self.q_string() for _ in range(self.q_u32())]
        if t == 12:
            return self.q_bytes()
        if t == 14:
            return _julian_to_date(self.q_i64())
        if t == 15:
            return _ms_to_time(self.q_u32())
        if t == 16:
            d, tm = _julian_to_date(self.q_i64()), _ms_to_time(self.q_u32())
            spec = self.q_i8()
            if spec == 2:  # Qt::OffsetFromUTC
                self.q_i32()
            elif spec == 3:  # Qt::TimeZone
                self.q_bytes()
            return f"{d}T{tm}" if d and tm else (d or tm)
        if t == 30:
            return str(_uuid.UUID(bytes=self.read(16)))
        if t == 33:
            return self.q_i16()
        if t in (34, 40):  # Char, SChar
            return self.q_i8()
        if t == 36:
            return self.q_u16()
        if t == 37:
            return self.q_u8()
        if t in (67, 0x1003):  # QColor (Qt 5 / Qt 6 id)
            self.q_i8()
            _a, r, g, b, _pad = (self.q_u16() for _ in range(5))
            return "#{:02x}{:02x}{:02x}".format(r >> 8, g >> 8, b >> 8)
        if t in (1024, 65536):  # a type registered by a plugin: its name comes first
            type_name = self.q_bytes().rstrip(b"\0").decode("latin-1")
            if type_name == "LasVlr":  # LAS variable length records (qLASIO's LasVlr << operator)
                for _ in range(self.q_u64()):
                    self.skip(2 + 16 + 2)
                    self.skip(32 + self.q_u16())
                self.skip(272 * self.q_u64())
                return "(LAS records)"
            raise CCBinError(f"Metadata '{key}' is a '{type_name}' from a CloudCompare plugin, "
                             "which this reader doesn't know.")
        raise CCBinError(f"Metadata '{key}' has a value type ({t}) this reader doesn't know.")

    def q_image(self) -> bytes | None:
        """A QImage written by QDataStream: a flag, then a PNG file with no length in front."""
        if self.q_i32() == 0:
            return None
        sig = self.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise CCBinError("A texture in the file isn't stored as PNG, which this reader expects.")
        parts = [sig]
        while True:
            head = self.read(8)
            length, ctype = struct.unpack(">I4s", head)
            parts += [head, self.read(length + 4)]
            if ctype == b"IEND":
                return b"".join(parts)


def _julian_to_date(jd: int):
    if jd <= 0:
        return ""
    try:
        return _dt.date.fromordinal(jd - 1721425).isoformat()
    except (ValueError, OverflowError):
        return ""


def _ms_to_time(ms: int):
    if ms == 0xFFFFFFFF:
        return ""
    s = ms // 1000
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


# =========================================================================== object readers
def _type_name(cid: int) -> str:
    return _TYPE_NAMES.get(cid, f"object of type {cid:#x}")


class _Context:
    def __init__(self, version: int, flags: int, max_cloud_points: int | None):
        self.version = version
        self.flags = flags
        self.max_cloud_points = max_cloud_points
        self.coord_size = 8 if flags & 1 else 4
        self.scalar_size = 4 if flags & 2 else 8


def _read_class_id(r: _Reader, version: int) -> int:
    return r.u64() if version >= 34 else r.u32()


def _object_header(r: _Reader, ctx: _Context):
    """ccObject: unique ID, name, flags, metadata."""
    uid = r.u32()
    if ctx.version >= 22:
        name = r.q_string()
    else:
        name = r.read(256).split(b"\0")[0].decode("latin-1")
    r.u32()  # object flags
    meta = {}
    if ctx.version >= 30:
        for _ in range(r.u32()):
            key = r.q_string()
            meta[key] = r.q_variant(key)
    return uid, name, meta


def _hobject_state(r: _Reader, ctx: _Context) -> bool:
    """ccHObject's display state. Returns the 'visible' flag."""
    visible = r.bool()
    r.bool()  # locked visibility
    r.bool()  # colours shown
    r.bool()  # normals shown
    r.bool()  # scalar field shown
    if r.bool():  # colour overridden
        r.skip(3)
    if r.bool():  # GL transformation enabled
        r.skip(16 * 4)
    if ctx.version >= 24:
        r.bool()  # show name in 3D
    return visible


def _array_data(r: _Reader, comps: int, item: int, stride: int | None, what: str) -> bytes | None:
    """A generic array: component count, element count, data. stride=None skips the data."""
    n_comp = r.u8()
    count = r.u32()
    if n_comp != comps:
        raise CCBinError(f"Damaged {what} in the file.")
    if stride is None:
        r.skip(count * comps * item)
        return None
    return r.rows(count, comps * item, stride)


def _array_object(r: _Reader, ctx: _Context, comps: int, item: int, stride: int | None, what: str):
    """A ccArray saved as its own (leaf) object."""
    _object_header(r, ctx)
    data = _array_data(r, comps, item, stride, what)
    if r.u32() != 0:  # children
        raise CCBinError(f"Damaged {what} in the file.")
    if ctx.version >= 23:
        r.u32()  # selection behaviour
    if ctx.version >= 45:
        r.skip(16 * 4)  # transformation history
    return data


def _skip_color_scale(r: _Reader, ctx: _Context):
    r.q_string()  # name
    r.q_string()  # uuid
    r.bool()  # relative
    r.f64()  # absolute min
    r.f64()  # absolute range
    r.bool()  # read-only
    for _ in range(r.u32()):
        r.q_f64()  # step position
        r.skip(11)  # QColor
    if ctx.version >= 40:
        for _ in range(r.u32()):
            r.q_f64()
            if ctx.version >= 54:
                r.q_string()


def _scalar_field(r: _Reader, ctx: _Context, stride: int | None):
    v = ctx.version
    if v < 55:
        name = r.read(256).split(b"\0")[0].decode("utf-8", errors="replace")
    else:
        name = r.read(r.u16()).decode("utf-8", errors="replace")
    if v < 26:
        r.bool()
    data = _array_data(r, 1, ctx.scalar_size, stride, f"scalar field '{name}'")
    r.skip(6 * 8)  # display / saturation / log-saturation ranges
    if v < 27:
        r.bool()
    r.bool()  # log scale
    if v < 27:
        r.bool()
    else:
        r.skip(3)  # symmetrical, NaN in grey, always show 0
    if v < 27:
        r.u32()
    elif r.bool():
        _skip_color_scale(r, ctx)
    r.u32()  # colour ramp steps
    offset = r.f64() if v >= 42 else 0.0
    values = None
    if data is not None:
        values = np.frombuffer(data, "<f4" if ctx.scalar_size == 4 else "<f8").astype(np.float64) + offset
    return name, values


def _read_cloud(r: _Reader, node: CCNode, ctx: _Context, full: bool):
    node.visible = _hobject_state(r, ctx)
    node.shift = r.vec3d()
    node.scale = r.f64() if ctx.version >= 33 else 1.0
    if not node.scale:
        node.scale = 1.0
    if r.bool():  # per-point visibility
        _array_data(r, 1, 1, None, "visibility array")
    if ctx.version >= 24:
        r.u8()  # point size

    comps = r.u8()
    count = r.u32()
    if comps != 3:
        raise CCBinError(f"Damaged point cloud '{node.name}'.")
    node.point_count = count
    limit = ctx.max_cloud_points
    stride = 1 if full or not limit or count <= limit else math.ceil(count / limit)
    node.stride = stride
    dtype = "<f8" if ctx.coord_size == 8 else "<f4"
    node.points = np.frombuffer(r.rows(count, 3 * ctx.coord_size, stride), dtype).reshape(-1, 3)

    if r.bool():  # colours
        cid = _read_class_id(r, ctx.version)
        if cid == RGB_COLOR_ARRAY:
            comps_c = 3
        elif cid == RGBA_COLOR_ARRAY:
            comps_c = 4
        else:
            raise CCBinError(f"Damaged colours in point cloud '{node.name}'.")
        data = _array_object(r, ctx, comps_c, 1, stride, "colours")
        node.colors = np.frombuffer(data, np.uint8).reshape(-1, comps_c)[:, :3]
    if r.bool():  # normals (compressed indexes)
        if _read_class_id(r, ctx.version) != NORMAL_INDEXES_ARRAY:
            raise CCBinError(f"Damaged normals in point cloud '{node.name}'.")
        _array_object(r, ctx, 1, 4, None, "normals")

    for _ in range(r.u32()):
        name, values = _scalar_field(r, ctx, stride)
        if values is not None:
            node.scalar_fields[name] = values
    if ctx.version < 27:
        r.bool()
    r.bool()  # colour scale shown
    r.i32()  # displayed scalar field

    if ctx.version >= 41 and r.u32():
        raise CCBinError(f"Point cloud '{node.name}' is a structured scan (grid); "
                         "save it unstructured or export it as LAS/E57.")
    if ctx.version >= 44 and r.bool():
        raise CCBinError(f"Point cloud '{node.name}' has full-waveform data, which isn't supported.")


def _read_polyline(r: _Reader, node: CCNode, ctx: _Context):
    node.visible = _hobject_state(r, ctx)
    if ctx.version < 28:
        raise CCBinError("This BIN file is too old for its polylines to be read.")
    node.vertex_cloud_id = r.u32()
    n = r.u32()
    node.indices = np.frombuffer(r.read(4 * n), "<u4").astype(np.int64)
    if ctx.version >= 39:
        node.shift = r.vec3d()
        node.scale = r.f64() or 1.0
    node.closed = r.q_bool()
    node.color = (r.q_u8(), r.q_u8(), r.q_u8())
    r.q_bool()  # 2D mode
    r.q_bool()  # foreground
    if ctx.version >= 31:
        node.width = r.q_f64()


def _read_mesh(r: _Reader, node: CCNode, ctx: _Context):
    node.visible = _hobject_state(r, ctx)
    r.bool()  # show wireframe
    if ctx.version >= 29:
        r.skip(3)  # triangle normals shown, materials shown, stippling
    node.vertex_cloud_id = r.u32()
    r.u32()  # per-triangle normals array id
    node.texcoords_id = r.u32()
    node.materials_id = r.u32()
    node.triangles = np.frombuffer(_array_data(r, 3, 4, 1, "triangles"), "<u4").reshape(-1, 3).astype(np.int64)
    if r.bool():
        node.tri_materials = np.frombuffer(_array_data(r, 1, 4, 1, "material indexes"), "<i4").astype(np.int64)
    if r.bool():
        node.tri_texcoords = np.frombuffer(_array_data(r, 3, 4, 1, "texture indexes"),
                                           "<i4").reshape(-1, 3).astype(np.int64)
    if ctx.version < 29:
        r.bool()  # materials shown
    if r.bool():
        _array_data(r, 3, 4, None, "normal indexes")
    if ctx.version < 29:
        r.skip(2)  # triangle normals shown, stippling


def _read_material_set(r: _Reader, node: CCNode, ctx: _Context):
    node.visible = _hobject_state(r, ctx)
    count = r.u32()
    for _ in range(count):
        mtl = {"name": r.q_string(), "texture": ""}
        if ctx.version < 37:
            png = r.q_image()
            if png is not None:
                mtl["texture"] = f"{mtl['name']}.png"
                node.textures[mtl["texture"]] = png
        else:
            mtl["texture"] = r.q_string()
        colors = np.frombuffer(r.read(5 * 16), "<f4").reshape(5, 4)  # diffuse front/back, ambient, specular, emission
        mtl["diffuse"] = tuple(float(c) for c in colors[0])
        r.q_f64()  # shininess front
        r.q_f64()  # shininess back
        node.materials.append(mtl)
    if count and ctx.version >= 37:
        for _ in range(r.q_u32()):
            filename = r.q_string()
            png = r.q_image()
            if png is not None:
                node.textures[filename] = png


def _read_object(r: _Reader, cid: int, ctx: _Context, parent: CCNode | None, full: bool) -> CCNode:
    if cid & _CUSTOM_BIT:
        raise CCBinError("The file contains an object made by a CloudCompare plugin, which can't be read here. "
                         "In CloudCompare, select only the outlines, clouds and meshes and save those as BIN.")
    uid, name, meta = _object_header(r, ctx)
    node = CCNode(cid, uid, name, meta, parent=parent)
    if cid == POINT_CLOUD:
        _read_cloud(r, node, ctx, full)
    elif cid == POLY_LINE:
        _read_polyline(r, node, ctx)
    elif cid == MESH:
        _read_mesh(r, node, ctx)
    elif cid == MATERIAL_SET:
        _read_material_set(r, node, ctx)
    elif cid in _ARRAY_LAYOUTS:
        comps, item = _ARRAY_LAYOUTS[cid]
        keep = cid == TEX_COORDS_ARRAY
        data = _array_data(r, comps, item, 1 if keep else None, "array")
        if keep:
            node.array = np.frombuffer(data, "<f4").reshape(-1, comps)
    elif cid == HIERARCHY_OBJECT:
        node.visible = _hobject_state(r, ctx)
    else:
        raise CCBinError(f"'{name}' is a {_type_name(cid)}, which can't be read here yet. In CloudCompare, "
                         "select only the outlines, clouds and meshes and save those as BIN.")

    for _ in range(r.u32()):
        ccid = _read_class_id(r, ctx.version)
        # the vertices of a polyline or mesh are read in full, whatever their size
        node.children.append(_read_object(r, ccid, ctx, node, full=cid in (POLY_LINE, MESH)))
    if ctx.version >= 23:
        r.u32()  # selection behaviour
    if ctx.version >= 45:
        r.skip(16 * 4)  # transformation history
    return node


# =========================================================================== public API
def is_cc_bin(path) -> bool:
    """True when *path* starts with CloudCompare's "CCB" signature."""
    try:
        with open(path, "rb") as f:
            return f.read(3) == b"CCB"
    except OSError:
        return False


def read_cc_bin(path, max_cloud_points: int | None = DEFAULT_MAX_CLOUD_POINTS) -> CCNode:
    """Read the whole object tree of a CloudCompare BIN file.

    Point clouds with more than *max_cloud_points* points are thinned out evenly while reading
    (``node.stride`` says by how much). Polyline vertex clouds are always read in full.
    Pass None to keep every point.
    """
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f, size)
        head = r.read(4)
        if head[:3] != b"CCB":
            raise CCBinError(f"{path.name} is not a CloudCompare BIN file.")
        flags = head[3] - 48
        if not 0 <= flags <= 8:
            raise CCBinError(f"{path.name} has an unknown BIN header.")
        version = r.u32()
        if not 20 <= version <= 1000:
            raise CCBinError(f"{path.name} has an unknown BIN version ({version}).")
        ctx = _Context(version, flags, max_cloud_points)
        root = _read_object(r, _read_class_id(r, version), ctx, None, full=False)
    root.meta.setdefault("_bin_version", version)
    return root


def _find_cloud(poly: CCNode, by_id: dict) -> CCNode | None:
    """The polyline's vertex cloud: its parent or children first, like CloudCompare does."""
    uid = poly.vertex_cloud_id
    for n in [poly.parent, *poly.children]:
        if n is not None and n.is_cloud and n.unique_id == uid:
            return n
    cands = by_id.get(uid, [])
    return cands[0] if cands else None


def _ancestors(n: CCNode) -> list:
    out, p = [], n.parent
    while p is not None:
        out.append(p)
        p = p.parent
    return out[::-1]


def polylines_of(root: CCNode) -> list:
    """All polylines in the tree with their points in real-world coordinates."""
    by_id: dict = {}
    for n in root.walk():
        if n.is_cloud:
            by_id.setdefault(n.unique_id, []).append(n)
    out = []
    for n in root.walk():
        if not n.is_polyline or n.indices is None or len(n.indices) == 0:
            continue
        cloud = _find_cloud(n, by_id)
        if cloud is None or cloud.points is None or cloud.stride != 1:
            continue
        idx = n.indices[n.indices < len(cloud.points)]
        if len(idx) < 2:
            continue
        anc = _ancestors(n)
        out.append(Polyline(name=n.name, points=cloud.global_points()[idx], closed=n.closed, color=n.color,
                            meta=dict(n.meta), group=[a.name for a in anc], group_meta=[dict(a.meta) for a in anc],
                            key=id(n), parent_key=id(n.parent) if n.parent is not None else 0))
    return out


def scan_clouds(root: CCNode) -> list:
    """Point clouds that aren't the vertices of a polyline or mesh (the scans), biggest first."""
    clouds = [n for n in root.walk() if n.is_cloud and n.points is not None
              and not (n.parent is not None and (n.parent.is_polyline or n.parent.is_mesh))]
    return sorted(clouds, key=lambda n: n.point_count, reverse=True)


@dataclass
class CCMesh:
    name: str
    vertices: np.ndarray  # (N, 3) float64
    triangles: np.ndarray  # (M, 3)
    uv: np.ndarray | None  # (K, 2) texture coordinates, indexed by tri_texcoords
    tri_texcoords: np.ndarray | None  # (M, 3)
    tri_materials: np.ndarray | None  # (M,) index into materials, -1 = none
    materials: list  # dicts: name, texture (file name), diffuse (RGBA 0..1)
    textures: dict  # texture file name -> PNG bytes
    vertex_colors: np.ndarray | None = None  # (N, 3) uint8


def meshes_of(root: CCNode) -> list:
    """All triangle meshes in the tree, with their vertices in real-world coordinates."""
    by_id: dict = {}
    for n in root.walk():
        by_id.setdefault(n.unique_id, []).append(n)

    def find(owner: CCNode, uid: int, test):
        if not uid:
            return None
        for n in [owner.parent, *owner.children, *by_id.get(uid, [])]:
            if n is not None and n.unique_id == uid and test(n):
                return n
        return None

    out = []
    for n in root.walk():
        if not n.is_mesh or n.triangles is None or len(n.triangles) == 0:
            continue
        cloud = find(n, n.vertex_cloud_id, lambda c: c.is_cloud)
        if cloud is None or cloud.points is None or cloud.stride != 1:
            continue
        tri = n.triangles
        if tri.max() >= len(cloud.points):
            continue
        tc = find(n, n.texcoords_id, lambda c: c.class_id == TEX_COORDS_ARRAY)
        mats = find(n, n.materials_id, lambda c: c.class_id == MATERIAL_SET)
        out.append(CCMesh(name=n.name, vertices=cloud.global_points(), triangles=tri,
                          uv=None if tc is None else tc.array, tri_texcoords=n.tri_texcoords,
                          tri_materials=n.tri_materials, materials=[] if mats is None else mats.materials,
                          textures={} if mats is None else mats.textures, vertex_colors=cloud.colors))
    return out


def describe(root: CCNode, max_lines: int = 400) -> str:
    """Readable outline of the tree (for debugging)."""
    lines = []

    def rec(n: CCNode, depth: int):
        if len(lines) >= max_lines:
            return
        kind = {POINT_CLOUD: f"cloud {n.point_count} pts", POLY_LINE:
                f"polyline {0 if n.indices is None else len(n.indices)} pts{' closed' if n.closed else ''}",
                MESH: f"mesh {0 if n.triangles is None else len(n.triangles)} triangles",
                MATERIAL_SET: f"materials {len(n.materials)}, textures {len(n.textures)}",
                HIERARCHY_OBJECT: "group"}.get(n.class_id, _type_name(n.class_id))
        meta = {k: v for k, v in n.meta.items() if not k.startswith("_")}
        lines.append(f"{'  ' * depth}{n.name!r} [{kind}]{'' if n.visible else ' (hidden)'}"
                     f"{'  ' + repr(meta) if meta else ''}")
        for c in n.children:
            if not (c.is_cloud and n.is_polyline):
                rec(c, depth + 1)

    rec(root, 0)
    return "\n".join(lines)


# =========================================================================== writing (tests and demo files)
class _Writer:
    def __init__(self, f):
        self.f = f
        self.next_id = 1

    def raw(self, fmt, *v):
        self.f.write(struct.pack(fmt, *v))

    def q_string(self, s: str):
        b = s.encode("utf-16-be")
        self.raw(">I", len(b))
        self.f.write(b)

    def q_variant(self, v):
        if isinstance(v, bool):
            self.raw(">IBB", 1, 0, v)
        elif isinstance(v, int) and -2 ** 31 <= v < 2 ** 31:
            self.raw(">IBi", 2, 0, v)
        elif isinstance(v, int):
            self.raw(">IBq", 4, 0, v)
        elif isinstance(v, float):
            self.raw(">IBd", 6, 0, v)
        else:
            self.raw(">IB", 10, 0)
            self.q_string(str(v))

    def header(self, name: str, meta: dict) -> int:
        uid = self.next_id
        self.next_id += 1
        self.raw("<I", uid)
        self.q_string(name)
        self.raw("<I", 0)  # flags
        self.raw("<I", len(meta))
        for k, v in meta.items():
            self.q_string(k)
            self.q_variant(v)
        return uid

    def state(self, visible=True):
        self.raw("<8B", visible, 0, 0, 0, 0, 0, 0, 0)  # visible ... colour override, GL trans, name in 3D

    def end(self, children=()):
        self.raw("<I", len(children))
        for kind, item in children:
            self.obj(kind, item)
        self.raw("<I", 0)  # selection behaviour

    def obj(self, kind, item):
        if kind == "group":
            name, meta, children = item
            self.raw("<Q", HIERARCHY_OBJECT)
            self.header(name, meta)
            self.state()
            self.end(children)
        elif kind == "polyline":
            name, meta, pts, closed, color, *rest = item
            children = rest[0] if rest else ()
            pts = np.asarray(pts, np.float64)
            shift = np.zeros(3)
            if np.abs(pts).max() > 1e4:  # big coordinates go into the global shift, like CloudCompare
                shift = -np.round(pts.mean(0))
            self.raw("<Q", POLY_LINE)
            self.header(name, meta)
            self.state()
            cloud_pos = self.f.tell()  # vertex cloud id is patched in below
            self.raw("<I", 0)
            self.raw("<I", len(pts))
            self.raw(f"<{len(pts)}I", *range(len(pts)))
            self.raw("<4d", *shift, 1.0)
            self.raw(">B3BBBd", closed, *color, 0, 0, 0.0)
            self.raw("<I", 1 + len(children))  # the vertices first, then any child polylines / groups
            self.raw("<Q", POINT_CLOUD)
            vid = self.header("vertices", {})
            here = self.f.tell()
            self.f.seek(cloud_pos)
            self.raw("<I", vid)
            self.f.seek(here)
            self.state(visible=False)
            self.raw("<4d", *shift, 1.0)
            self.raw("<BB", 0, 0)  # no visibility array, point size
            self.raw("<BI", 3, len(pts))
            self.f.write((pts + shift).astype("<f4").tobytes())
            self.raw("<BBI", 0, 0, 0)  # no colours, no normals, no scalar fields
            self.raw("<Bi", 0, -1)
            self.raw("<I", 0)  # vertices: no children
            self.raw("<I", 0)  # selection behaviour
            for child in children:
                self.obj(*child)
            self.raw("<I", 0)  # (polyline) selection behaviour
        else:
            raise ValueError(kind)


def write_cc_bin(path, tree) -> None:
    """Write groups and polylines as a CloudCompare BIN (version 3.9, float coordinates).

    *tree* is ``("group", (name, meta, children))`` where each child is another group or
    ``("polyline", (name, meta, points (N, 3), closed, (r, g, b)[, children]))``.
    """
    with open(path, "wb") as f:
        f.write(b"CCB2")
        f.write(struct.pack("<I", 39))
        _Writer(f).obj(*tree)
