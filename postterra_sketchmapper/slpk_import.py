"""Reading Esri Scene Layer Packages (.slpk, I3S): the surfaces of a 3D object or integrated mesh layer, with their
pictures, in the layer's real-world coordinates.

A package holds the same place at several levels of detail; only the most detailed one is read (the nodes without
children). A package too big for that comes in at the most detailed level that fits, and says so.

Both node layouts are read: node pages (I3S 1.7 and later, ``nodepages/<k>.json.gz``) and the older tree of
``nodes/<id>/3dNodeIndexDocument.json.gz``. Geometry compressed with Draco only, point clouds and building
(BIM) layers are not read; each says so in plain words. Pictures in JPEG or PNG come in; GPU formats (DDS, KTX2) do
not, and those parts keep their colour instead.
"""
from __future__ import annotations

import gzip
import io
import json
import posixpath
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .loaders import MeshPart

MAX_TRIANGLES = 4_000_000  # more than this at the most detailed level: a coarser level instead
WKID_ALIASES = {102100: 3857, 102113: 3857}  # Esri's own numbers for Web Mercator
_TYPES = {"UInt8": "u1", "Int8": "i1", "UInt16": "<u2", "Int16": "<i2", "UInt32": "<u4", "Int32": "<i4",
          "UInt64": "<u8", "Int64": "<i8", "Float32": "<f4", "Float64": "<f8"}
_ORDER = ("position", "normal", "uv0", "color", "uvRegion", "featureId", "faceRange")  # I3S 1.7 buffer order
_PER_FEATURE = {"featureId", "faceRange", "id"}
_MESH_LAYERS = {"3dobject", "integratedmesh"}


@dataclass
class SlpkData:
    wkid: int  # the coordinate system of the vertices (4326: longitude, latitude, metres)
    parts: list  # loaders.MeshPart, one per node, in real-world coordinates
    notes: list = field(default_factory=list)  # things the user should know (pictures left out, coarser level)
    name: str = ""


@dataclass
class _Layout:
    buffer: int  # which geometries/<buffer> file holds this layout
    header: int  # bytes before the first attribute
    count_at: int | None  # byte offset of the vertex count in the header (None: the node says it)
    attributes: list  # [(name, numpy dtype, values per vertex)] per vertex, in file order


class _Package:
    """Entries of the package by name (with or without .gz, any slashes)."""

    def __init__(self, z: zipfile.ZipFile):
        self.z = z
        self.names = {}
        for n in z.namelist():
            key = n.replace("\\", "/").lstrip("/")
            key = key[2:] if key.startswith("./") else key
            self.names.setdefault(key.lower(), n)

    def raw(self, name: str) -> bytes | None:
        for cand in (name + ".gz", name):
            real = self.names.get(cand.lower())
            if real is not None:
                data = self.z.read(real)
                return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        return None

    def json(self, name: str):
        data = self.raw(name)
        return None if data is None else json.loads(data.decode("utf-8-sig"))

    def files_in(self, folder: str) -> list:
        """Names (as in the package) of the files directly in *folder*."""
        prefix = folder.rstrip("/").lower() + "/"
        return sorted(real for key, real in self.names.items()
                      if key.startswith(prefix) and "/" not in key[len(prefix):])


def _wkid(layer: dict) -> int:
    sr = layer.get("spatialReference") or {}
    wkid = int(sr.get("latestWkid") or sr.get("wkid") or 4326)
    return WKID_ALIASES.get(wkid, wkid)


def _layouts(layer: dict, name: str) -> list:
    """One layout per geometry definition (node pages) — or one from the default schema (older packages)."""
    schema = (layer.get("store") or {}).get("defaultGeometrySchema")
    from_schema = None
    if schema:
        header, count_at = 0, None
        for h in schema.get("header") or []:
            if h.get("property") == "vertexCount":
                count_at = header
            header += np.dtype(_TYPES[h.get("type", "UInt32")]).itemsize
        attrs = []
        for a in schema.get("ordering") or []:
            spec = (schema.get("vertexAttributes") or {}).get(a)
            if spec:
                attrs.append((a, np.dtype(_TYPES[spec["valueType"]]), int(spec["valuesPerElement"])))
        from_schema = _Layout(0, header, count_at, attrs)
    out, draco = [], False
    for definition in layer.get("geometryDefinitions") or []:
        found = None
        for k, buf in enumerate(definition.get("geometryBuffers") or []):
            if "compressedAttributes" in buf:
                draco = True
                continue
            names = [a for a in _ORDER if a in buf and a not in _PER_FEATURE]
            if names:
                attrs = [(a, np.dtype(_TYPES[buf[a].get("type", "Float32")]), int(buf[a].get("component", 1)))
                         for a in names]
                head = int(buf.get("offset", 0))
                found = _Layout(k, head, 0 if head >= 4 else None, attrs)
            elif from_schema is not None:
                found = _Layout(k, from_schema.header, from_schema.count_at, from_schema.attributes)
            if found is not None:
                break
        out.append(found)
    if not out:
        out = [from_schema]
    if all(lay is None for lay in out):
        if draco:
            raise ValueError(f"{name} stores its surfaces compressed with Draco only, which can't be read here. "
                             "In ArcGIS Pro, make the package again with I3S version 1.6 (uncompressed).")
        raise ValueError(f"{name} doesn't say how its surfaces are stored.")
    return out


def _vertices(data: bytes, layout: _Layout, count: int | None) -> dict:
    n = struct.unpack_from("<I", data, layout.count_at)[0] if layout.count_at is not None else count
    if n is None:
        raise ValueError("a node doesn't say how many points it has")
    pos, out = layout.header, {}
    for a, dt, k in layout.attributes:
        size = n * k * dt.itemsize
        if pos + size > len(data):
            raise ValueError("a node's surfaces are cut short")
        out[a] = np.frombuffer(data, dt, n * k, pos).reshape(n, k)
        pos += size
    return out


def _picture(data: bytes):
    """(RGB/RGBA array or None, the format's name when it can't be read)."""
    from PIL import Image

    if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n":
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            mode = "RGBA" if ("A" in im.getbands() or "transparency" in im.info) else "RGB"
            return np.asarray(im.convert(mode)).copy(), None
    if data[:4] == b"DDS ":
        return None, "DDS"
    if data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        return None, "KTX2"
    return None, "unknown"


def _atlas(uv: np.ndarray, region: np.ndarray) -> np.ndarray:
    """uv inside each vertex's atlas region; a triangle is first moved to its own repeat of the picture."""
    tri = uv.reshape(-1, 3, 2)
    tri = np.clip(tri - np.floor(tri.min(axis=1, keepdims=True)), 0.0, 1.0).reshape(-1, 2)
    r = region.astype(float) / 65535.0
    if not np.any(r[:, 2:] > r[:, :2]):
        return uv
    return np.column_stack([r[:, 0] + tri[:, 0] * (r[:, 2] - r[:, 0]), r[:, 1] + tri[:, 1] * (r[:, 3] - r[:, 1])])


@dataclass
class _Node:
    key: str  # id in the package
    depth: int
    children: list
    centre: tuple | None
    geometry: str | None  # the geometry file (without .gz)
    textures: str | None  # the folder with its picture(s), and the wanted name stem
    texture_stem: str
    vertex_count: int | None
    layout: int  # geometry definition
    material: int | None


def _centre(doc: dict):
    obb = doc.get("obb")
    if obb and obb.get("center"):
        return tuple(float(v) for v in obb["center"][:3])
    mbs = doc.get("mbs")
    return tuple(float(v) for v in mbs[:3]) if mbs else None


def _paged_nodes(pkg: _Package, layouts: list) -> list | None:
    nodes, k = [], 0
    while True:
        page = pkg.json(f"nodepages/{k}.json")
        if page is None:
            break
        nodes += page.get("nodes") or []
        k += 1
    if not nodes:
        return None
    by_index = {int(n.get("index", i)): n for i, n in enumerate(nodes)}
    depth = {}
    kids = {int(c) for n in by_index.values() for c in n.get("children") or []}
    roots = [i for i in by_index if i not in kids] or [min(by_index)]  # parentIndex is optional
    stack = [(r, 0) for r in roots]
    while stack:
        i, d = stack.pop()
        if i in depth or i not in by_index:
            continue
        depth[i] = d
        stack += [(int(c), d + 1) for c in by_index[i].get("children") or []]
    out = []
    for i, n in by_index.items():
        mesh = n.get("mesh") or {}
        geo, mat = mesh.get("geometry") or {}, mesh.get("material") or {}
        definition = int(geo.get("definition", 0))
        lay = layouts[definition] if definition < len(layouts) else None
        res = geo.get("resource")
        out.append(_Node(
            key=str(i), depth=depth.get(i, 0), children=[str(int(c)) for c in n.get("children") or []],
            centre=_centre(n),
            geometry=f"nodes/{res}/geometries/{lay.buffer}.bin" if res is not None and lay is not None else None,
            textures=f"nodes/{mat['resource']}/textures" if mat.get("resource") is not None else None,
            texture_stem="0", vertex_count=geo.get("vertexCount"), layout=definition,
            material=mat.get("definition")))
    return out


def _tree_nodes(pkg: _Package) -> list:
    docs = {}
    for key, real in pkg.names.items():
        parts = key.split("/")
        if len(parts) == 3 and parts[0] == "nodes" and parts[2] in ("3dnodeindexdocument.json",
                                                                     "3dnodeindexdocument.json.gz"):
            folder = real.replace("\\", "/").rsplit("/", 1)[0]
            docs[folder] = pkg.json(folder + "/3dNodeIndexDocument.json")
    by_id = {str(d.get("id", f)): (f, d) for f, d in docs.items() if d}
    depth = {}
    root = next((i for i, (f, _d) in by_id.items() if f.lower().endswith("/root")), None)
    stack = [(root, 0)] if root is not None else [(i, 0) for i in by_id]
    while stack:
        i, d = stack.pop()
        if i in depth or i not in by_id:
            continue
        depth[i] = d
        stack += [(str(c.get("id")), d + 1) for c in by_id[i][1].get("children") or []]
    out = []
    for i, (folder, d) in by_id.items():
        geo = (d.get("geometryData") or [{}])[0].get("href")
        tex = (d.get("textureData") or [{}])[0].get("href")
        out.append(_Node(
            key=i, depth=depth.get(i, 0), children=[str(c.get("id")) for c in d.get("children") or []],
            centre=_centre(d), geometry=posixpath.normpath(f"{folder}/{geo}") + ".bin" if geo else None,
            textures=posixpath.dirname(posixpath.normpath(f"{folder}/{tex}")) if tex else None,
            texture_stem=posixpath.basename(tex) if tex else "0", vertex_count=None, layout=0, material=None))
    return out


class _TooBig(Exception):
    pass


def _levels(nodes: list):
    """Cuts through the tree, most detailed first: every leaf, then each depth up (with the leaves above it)."""
    meshes = [n for n in nodes if n.geometry]
    if not meshes:
        return
    seen = set()
    deepest = max(n.depth for n in meshes)
    for d in range(deepest, -1, -1):
        if d == deepest:
            cut = [n for n in meshes if not n.children]
        else:
            cut = [n for n in meshes if n.depth == d or (not n.children and n.depth < d)]
        key = tuple(sorted(n.key for n in cut))
        if cut and key not in seen:
            seen.add(key)
            yield cut


def _read_nodes(pkg: _Package, z: zipfile.ZipFile, layer: dict, layouts: list, nodes: list, name: str):
    """(MeshParts, {picture format: count} of pictures that can't be read); _TooBig past MAX_TRIANGLES."""
    parts, total, unreadable = [], 0, {}
    for n in sorted(nodes, key=lambda x: (x.depth, len(x.key), x.key)):
        data = pkg.raw(n.geometry)
        lay = layouts[n.layout] if n.layout < len(layouts) else None
        if data is None or lay is None or n.centre is None:
            continue
        try:
            attrs = _vertices(data, lay, n.vertex_count)
        except ValueError as e:
            raise ValueError(f"{name}: {e}.") from e
        pos = attrs.get("position")
        if pos is None or len(pos) < 3:
            continue
        count = len(pos) - len(pos) % 3
        total += count // 3
        if total > MAX_TRIANGLES:
            raise _TooBig()
        vertices = np.asarray(pos[:count], float) + np.asarray(n.centre, float)
        image = None
        if n.textures:
            files = pkg.files_in(n.textures)
            files.sort(key=lambda f: (not posixpath.basename(f.replace("\\", "/")).startswith(n.texture_stem), f))
            for f in files:
                image, fmt = _picture(z.read(f))
                if image is not None:
                    break
                unreadable[fmt] = unreadable.get(fmt, 0) + 1
        uv = None
        if image is not None and "uv0" in attrs:
            uv = np.asarray(attrs["uv0"][:count], float)
            if "uvRegion" in attrs:
                uv = _atlas(uv, np.asarray(attrs["uvRegion"][:count]))
            uv = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])  # I3S counts v from the top of the picture
        else:
            image = None
        colour = None
        if "color" in attrs:
            rgb = np.asarray(attrs["color"][:count, :3], float)
            if len(rgb) and not np.all(rgb >= 254):
                colour = tuple(int(round(c)) for c in rgb.mean(axis=0))
        if colour is None:
            colour = _material_colour(layer, n.material)
        parts.append(MeshPart(vertices=vertices, faces=np.arange(count, dtype=np.int64).reshape(-1, 3), uv=uv,
                              image=image, color=colour, name=f"node {n.key}"))
    return parts, unreadable


def _material_colour(layer: dict, material: int | None):
    mats = layer.get("materialDefinitions") or []
    if material is None or not (0 <= int(material) < len(mats)):
        return None
    f = ((mats[int(material)] or {}).get("pbrMetallicRoughness") or {}).get("baseColorFactor")
    return tuple(int(round(float(c) * 255)) for c in f[:3]) if f else None


def read_slpk(path) -> SlpkData:
    path = Path(path)
    name = path.name
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        raise ValueError(f"{name} is not a scene layer package: {e}") from e
    with z:
        pkg = _Package(z)
        layer = pkg.json("3dSceneLayer.json")
        if layer is None:
            raise ValueError(f"{name} is not a scene layer package (it has no 3dSceneLayer.json).")
        kind = str(layer.get("layerType", "3DObject"))
        if kind.lower() == "pointcloud":
            raise ValueError(f"{name} holds a point cloud, not surfaces. Only 3D object and integrated mesh "
                             "packages can be brought in.")
        if kind.lower() == "building":
            raise ValueError(f"{name} is a building (BIM) scene layer. In ArcGIS Pro, share its 3D object layers "
                             "as a package instead.")
        if kind.lower() not in _MESH_LAYERS:
            raise ValueError(f"{name} holds a {kind} layer. Only 3D object and integrated mesh packages can be "
                             "brought in.")
        layouts = _layouts(layer, name)
        nodes = _paged_nodes(pkg, layouts)
        if nodes is None:
            nodes = _tree_nodes(pkg)
        notes: list = []
        parts = unreadable = None
        for k, cut in enumerate(_levels(nodes)):
            if all(n.vertex_count is not None for n in cut) and                     sum(int(n.vertex_count) for n in cut) // 3 > MAX_TRIANGLES:
                continue  # the node pages say it is too big: no need to read it
            try:
                parts, unreadable = _read_nodes(pkg, z, layer, layouts, cut, name)
            except _TooBig:
                continue
            if k:
                tris = sum(len(p.faces) for p in parts)
                notes.append(f"The package is very detailed: it came in at a coarser level ({tris:,} triangles).")
            break
        if parts is None:
            if not any(n.geometry for n in nodes):
                raise ValueError(f"{name} has no surfaces.")
            raise ValueError(f"{name} is too big to bring in (more than {MAX_TRIANGLES:,} triangles even at its "
                             "coarsest level). Cut out a smaller area in ArcGIS first.")
        if not parts:
            raise ValueError(f"{name} has no surfaces that can be read.")
        if unreadable:
            kinds = ", ".join(k for k in sorted(unreadable) if k != "unknown") or "an unknown format"
            notes.append(f"Some pictures are stored as {kinds}, which can't be read here: those parts show their "
                         "colour instead.")
        return SlpkData(_wkid(layer), parts, notes, str(layer.get("name") or path.stem))
