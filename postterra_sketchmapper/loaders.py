"""Load LAS/LAZ, BIN, OBJ (and friends) into simple numpy-based containers.

Everything is returned Z-up, in *local* coordinates: ``original = local + offset``.
Projected coordinates (UTM etc.) are recentred so the 3D viewer keeps precision.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .other_models import EXTS as OWN_EXTS  # IFC and more: our own readers, in metres and Z up

POINT_EXTS = {".las", ".laz", ".bin", ".xyz", ".pts"}
MESH_EXTS = {".obj", ".ply", ".stl", ".glb", ".gltf", ".off", ".dae"}
SUPPORTED_EXTS = POINT_EXTS | MESH_EXTS


def _importable(*modules) -> bool:
    import importlib.util

    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except (ImportError, ValueError):
        return False


def collada_available() -> bool:
    """True when the Collada (.dae) reader/writer (pycollada) is installed."""
    return _importable("collada")


# 3D models that Project.import_model can bring in on this install
MODEL_EXTS = {".obj", ".stl", ".ply", ".glb", ".gltf", ".off"}
if _importable("lxml", "networkx"):  # trimesh's 3MF reader needs both
    MODEL_EXTS.add(".3mf")
if collada_available():
    MODEL_EXTS.add(".dae")
MODEL_EXTS.add(".skp")  # SketchUp: all versions open built in (skp_native.py 2021+, skp_open.py older); SDK optional

BIN_LAYOUTS = {
    "xyzi_f4": (np.float32, 4),  # KITTI / Velodyne
    "xyz_f4": (np.float32, 3),
    "xyz_f8": (np.float64, 3),
    "xyzi_f8": (np.float64, 4),
}


@dataclass
class PointCloud:
    points: np.ndarray  # (N, 3) float64, local, Z-up
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    classification: np.ndarray | None = None
    colors: np.ndarray | None = None  # (N, 3) uint8
    return_number: np.ndarray | None = None
    number_of_returns: np.ndarray | None = None
    source: str = ""
    epsg: int | None = None  # the coordinate system the file says it is in (LAS/LAZ), if it says

    def xy_bounds(self) -> tuple:
        """(x min, y min, x max, y max) of the points. Worked out once for each points array: a scan's points are
        never changed in place (a new array replaces them), and the map under the design asks after every edit
        (on 5 million points each ask took a fifth of a second)."""
        return self._summary()[0]

    def xy_middle(self) -> np.ndarray:
        """The mean (x, y) of the points, worked out once as :meth:`xy_bounds`."""
        return self._summary()[1].copy()

    def _summary(self) -> tuple:
        kept = self.__dict__.get("_kept_summary")
        if kept is None or kept[0] is not self.points:
            p = self.points
            if len(p):
                bounds = (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
                middle = np.asarray(p[:, :2].mean(axis=0), float)  # as ground_z always worked it out, to the bit
            else:
                bounds, middle = (0.0, 0.0, 0.0, 0.0), np.zeros(2)
            kept = (p, bounds, middle)
            self.__dict__["_kept_summary"] = kept
        return kept[1], kept[2]


@dataclass
class MeshPart:
    vertices: np.ndarray  # (N, 3) float64, local, Z-up
    faces: np.ndarray  # (M, 3) int
    uv: np.ndarray | None = None  # (N, 2)
    image: np.ndarray | None = None  # (H, W, 3|4) uint8
    color: tuple | None = None  # RGB 0..255
    name: str = ""
    # the part as it looked before it was first painted (its texture from the file): No texture brings it back
    # (design_materials.remembered / unpainted); None when never painted
    orig: "MeshPart | None" = field(default=None, repr=False, compare=False)


@dataclass
class MeshModel:
    parts: list
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    source: str = ""
    # a glTF in Earth-centred coordinates (CESIUM_RTC / 3D Tiles), turned to east / north / up metres: where its
    # (0, 0, 0) is, {lat, lon, h (above the WGS 84 ellipsoid), how}; None for other models
    earth: dict | None = None
    # what the reader has to say about the file, shown when it is imported ("65 items of the file could not be
    # read"); "" when nothing
    note: str = ""

    def combined(self):
        """All parts merged into one (vertices, faces) pair."""
        verts, faces, base = [], [], 0
        for p in self.parts:
            verts.append(p.vertices)
            faces.append(p.faces + base)
            base += len(p.vertices)
        if not verts:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
        return np.vstack(verts), np.vstack(faces).astype(np.int64)


@dataclass
class OutlineFile:
    """Outlines saved in a CloudCompare / Cloud Mapper BIN, plus the scan and mesh saved with them."""

    lines: list  # ccbin.Polyline, local coordinates
    buildings: list  # outlines.Building made from the lines, local coordinates
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cloud: PointCloud | None = None
    mesh: MeshModel | None = None
    layout: str = ""  # "Cloud Mapper", "PostTerra" or "Polylines"
    source: str = ""


# --------------------------------------------------------------------------- helpers
def _recentre_offset(xyz: np.ndarray) -> np.ndarray:
    """Offset that brings large projected XY coordinates near the origin."""
    if len(xyz) == 0 or np.abs(xyz[:, :2]).max() <= 1e4:
        return np.zeros(3)
    return np.array([np.round(xyz[:, 0].mean()), np.round(xyz[:, 1].mean()), 0.0])


def y_up_to_z_up(v: np.ndarray) -> np.ndarray:
    return np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])


def z_up_to_y_up(v: np.ndarray) -> np.ndarray:
    return np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])


# --------------------------------------------------------------------------- point clouds
def load_las(path) -> PointCloud:
    import laspy

    las = laspy.read(str(path))
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)
    off = _recentre_offset(xyz)
    dims = set(las.point_format.dimension_names)

    colors = None
    if {"red", "green", "blue"} <= dims:
        rgb = np.column_stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)])
        if rgb.size and rgb.max() > 255:
            rgb = rgb // 257
        colors = rgb.astype(np.uint8) if rgb.any() else None

    return PointCloud(
        points=xyz - off,
        offset=off,
        classification=np.asarray(las.classification).astype(np.uint8) if "classification" in dims else None,
        colors=colors,
        return_number=np.asarray(las.return_number) if "return_number" in dims else None,
        number_of_returns=np.asarray(las.number_of_returns) if "number_of_returns" in dims else None,
        source=str(path),
        epsg=_las_epsg(las.header),
    )


def _las_epsg(header) -> int | None:
    try:
        from .geo import epsg_of_las_header
    except Exception:
        return None
    return epsg_of_las_header(header)


def _plausible(arr: np.ndarray, stride: int) -> bool:
    if not np.isfinite(arr).all() or np.abs(arr[:, :3]).max() > 1e8:
        return False
    if stride == 4:
        inten = arr[:, 3]
        if inten.min() < 0 or inten.max() > 65535:
            return False
    return True


def detect_bin_layout(path) -> str:
    size = Path(path).stat().st_size
    for name, (dtype, stride) in BIN_LAYOUTS.items():
        item = np.dtype(dtype).itemsize * stride
        if size == 0 or size % item:
            continue
        arr = np.fromfile(path, dtype=dtype).reshape(-1, stride)
        if _plausible(arr, stride):
            return name
    raise ValueError(
        f"Could not work out the layout of {Path(path).name}. "
        "Pick it manually (float32 XYZI / XYZ, float64 XYZ / XYZI)."
    )


def load_bin(path, layout: str = "auto") -> PointCloud:
    if layout == "auto":
        layout = detect_bin_layout(path)
    if layout not in BIN_LAYOUTS:
        raise ValueError(f"Unknown BIN layout {layout!r}")
    dtype, stride = BIN_LAYOUTS[layout]
    raw = np.fromfile(path, dtype=dtype)
    if raw.size % stride:
        raise ValueError(f"File size does not match layout {layout}")
    xyz = raw.reshape(-1, stride)[:, :3].astype(np.float64)
    off = _recentre_offset(xyz)
    return PointCloud(points=xyz - off, offset=off, source=str(path))


def _text_heading(path, code: str) -> tuple:
    """(lines to skip before the points, how many lines hold just a count: 0, 1, or 2 for "more than one")."""
    def number(word):
        try:
            float(word)
            return True
        except ValueError:
            return False

    skip = counts = 0
    count = None
    with open(path, encoding=code) as f:
        for line in f:
            words = line.split("//", 1)[0].split()
            if len(words) == 1 and number(words[0]):
                counts, count = counts + 1, float(words[0])
            elif words and all(number(w) for w in words):
                break
            elif words and skip + 1 > 20:  # not a heading: let the reader say what is wrong
                return 0, 0
            skip += 1
        if count is not None:  # another scan may follow the first one's points: its count line stands right there
            for _ in range(int(min(max(count - 1.0, 0.0), 1e12))):
                if not f.readline():
                    break
            for line in f:
                if line.split():
                    counts += len(line.split()) == 1
                    break
    return skip, min(counts, 2)


def _colour_column(arr, pts: bool) -> int | None:
    """The column where red, green, blue start in a text scan's numbers, or None: colours are whole numbers from 0 to
    255. With seven columns or more one of them is the intensity, before the colours (as .pts files have it) or
    after them: the column that goes least with its neighbours."""
    def colours(at):
        c = arr[:, at:at + 3]
        return bool(c.shape[1] == 3 and c.min() >= 0 and c.max() <= 255 and np.all(c == np.floor(c)))

    if arr.shape[1] < 6:
        return None
    if arr.shape[1] == 6:
        return 3 if colours(3) else None
    first, second = colours(3), colours(4)
    if first and second and not pts:
        before = float(np.abs(arr[:, 3] - arr[:, 4]).mean())
        after = float(np.abs(arr[:, 5] - arr[:, 6]).mean())
        return 4 if before >= after else 3
    return 4 if second else 3 if first and not pts else None


def load_xyz_text(path) -> PointCloud:
    """A scan as text (.xyz, .pts): x y z, then nothing, r g b, or an intensity and r g b. Lines with one number
    (a .pts file's number of points, once or before each of its scans) and a line of column names are left out."""
    with open(path, "rb") as f:
        code = "utf-8-sig" if f.read(3) == b"\xef\xbb\xbf" else "latin-1"  # latin-1: no byte is wrong
    skip, counts = _text_heading(path, code)
    if counts > 1:  # several scans in one file: their count lines are between the points
        with open(path, encoding=code) as f:
            arr = np.loadtxt((line for line in f if len(line.split(None, 2)) > 1), comments="//", ndmin=2)
    else:
        arr = np.loadtxt(path, comments="//", ndmin=2, skiprows=skip, encoding=code)
    if arr.size == 0 or arr.shape[1] < 3:
        raise ValueError(f"{Path(path).name} has no valid XYZ points.")
    xyz = arr[:, :3].astype(np.float64)
    at = _colour_column(arr, Path(path).suffix.lower() == ".pts")
    colors = None if at is None else arr[:, at:at + 3].astype(np.uint8)
    off = _recentre_offset(xyz)
    return PointCloud(points=xyz - off, offset=off, colors=colors, source=str(path))


# --------------------------------------------------------------------------- meshes
def lowest_row_first(img):
    """The same picture, its lowest row first in memory as the graphics card wants it: the view then shows this very
    memory (gui.make_texture) and keeps no copy of its own."""
    return np.ascontiguousarray(img[::-1])[::-1]


def _material_image(visual):
    mat = getattr(visual, "material", None)
    if mat is None:
        return None
    img = getattr(mat, "image", None)
    if img is None:
        img = getattr(mat, "baseColorTexture", None)
    if img is None:
        return None
    img = img.convert("RGBA") if img.mode not in ("RGB", "RGBA") else img
    return lowest_row_first(np.asarray(img))


def _take_looks(scene) -> dict:
    """name -> (uv, picture, colour) of the meshes of a trimesh *scene*, taken off them: scene.dump() copies a mesh's
    material for every object that shows it, with all its pictures unpacked. Parts that show the same picture get the
    same array, and so one texture on the graphics card."""
    import hashlib

    from trimesh import Trimesh
    from trimesh.visual import ColorVisuals

    looks, by_image, by_pixels = {}, {}, {}
    for name, g in scene.geometry.items():
        if not isinstance(g, Trimesh):
            continue
        vis, uv, img = g.visual, None, None
        if getattr(vis, "kind", None) == "texture" and getattr(vis, "uv", None) is not None:
            mat = getattr(vis, "material", None)
            pil = getattr(mat, "image", None)
            pil = getattr(mat, "baseColorTexture", None) if pil is None else pil
            if pil is not None:
                if id(pil) not in by_image:  # (some files are read once for each material: then the pixels tell)
                    a = _material_image(vis)
                    look = a.shape, hashlib.blake2b(np.ascontiguousarray(a), digest_size=16).digest()
                    by_image[id(pil)] = pil, by_pixels.setdefault(look, a)
                uv, img = np.asarray(vis.uv, dtype=np.float64), by_image[id(pil)][1]
        looks[name] = uv, img, _material_color(g)
        g.visual = ColorVisuals()
    return looks


def _material_color(geom):
    vis = geom.visual
    try:
        if vis.kind == "texture":
            mat = vis.material
            c = getattr(mat, "diffuse", None)
            if c is None:
                c = getattr(mat, "baseColorFactor", None)
            if c is not None:
                return tuple(int(x) for x in np.asarray(c)[:3])
        elif vis.kind in ("face", "vertex"):
            return tuple(int(x) for x in vis.main_color[:3])
    except Exception:
        pass
    return None


_UNIT_METRES = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048,
                "meter": 1.0}


def _file_head(path, size: int = 65536) -> str:
    with open(path, "rb") as fh:
        return fh.read(size).decode("utf-8", "ignore")


def _declared_up_axis(path) -> str | None:
    """Which way is up ('y' / 'z') when a Collada file says so (SketchUp writes Z_UP), else None."""
    import re

    try:
        m = re.search(r"<up_axis>\s*([XYZ])_UP\s*</up_axis>", _file_head(path))
    except OSError:
        return None
    return {"Y": "y", "Z": "z"}.get(m.group(1)) if m else None


def declared_unit_scale(path) -> float | None:
    """Metres per file unit when the file says (Collada <unit meter=...>, 3MF unit=..., which defaults to
    millimetres), else None. Handy as the default unit_scale for Project.import_model."""
    import re
    import zipfile

    ext = Path(path).suffix.lower()
    try:
        if ext == ".dae":
            m = re.search(r"<unit\b[^>]*\bmeter\s*=\s*[\"']([0-9.eE+-]+)[\"']", _file_head(path))
            return float(m.group(1)) if m and float(m.group(1)) > 0 else None
        if ext == ".3mf":
            with zipfile.ZipFile(path) as z:
                name = next((n for n in z.namelist() if n.lower().endswith(".model")), None)
                if name is None:
                    return None
                with z.open(name) as fh:
                    head = fh.read(65536).decode("utf-8", "ignore")
            m = re.search(r"<model\b[^>]*\bunit\s*=\s*[\"'](\w+)[\"']", head)
            return _UNIT_METRES.get(m.group(1).lower() if m else "millimeter")
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return None


_AT_ONCE = 1 << 17  # faces looked at in one go


def _mixed(h):
    """64-bit numbers stirred so that near ones come out far apart (splitmix64)."""
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def _drawn_order_sums(rows):
    """(size, centre) of all corners of the faces in *rows*, a piece at a time: the same sums, added in the same order,
    as over one array of them all, which takes 72 bytes a face."""
    lo = hi = total = None
    n = 0
    for _pi, V, F in rows:
        for a in range(0, len(F), _AT_ONCE):
            T = V[F[a:a + _AT_ONCE]].reshape(-1, 3)
            low, high = T.min(axis=0), T.max(axis=0)
            lo = low if lo is None else np.minimum(lo, low)
            hi = high if hi is None else np.maximum(hi, high)
            total = T.sum(axis=0) if total is None else np.vstack([total[None], T]).sum(axis=0)
            n += len(T)
    return float(np.linalg.norm(hi - lo)) or 1.0, total / n


def drop_back_twins(parts: list, keep_empty: bool = False) -> list:
    """*parts* with each face that comes twice (a two-sided export writes it again, reversed, with its back material:
    SketchUp's Collada, Sketchfab's glTF) kept once: the textured copy, else the one facing out of the model, else the
    first. Both copies drawn fight for the same pixels (speckled patches of the back colour on Oggy's purple roof,
    owner 14 Dec). Faces that come once stay; a part left with no faces goes.

    Each face gets a number from its corners, the same whichever comes first and whichever way round they go. Only
    faces that share theirs are looked at closely, so a big model needs little more memory than it has."""
    rows = [(pi, np.asarray(p.vertices, float), np.asarray(p.faces)) for pi, p in enumerate(parts) if len(p.faces)]
    if not rows:
        return parts
    size, centre = _drawn_order_sums(rows)
    unit = size * 1e-6
    starts = np.cumsum([0] + [len(F) for _pi, _V, F in rows])
    number, at = np.empty(starts[-1], np.uint64), 0
    for _pi, V, F in rows:
        c = np.round((V - centre) / unit).astype(np.int64).view(np.uint64)
        corner = _mixed(_mixed(_mixed(c[:, 0] + np.uint64(0x9E3779B97F4A7C15)) + c[:, 1]) + c[:, 2])
        del c
        for a in range(0, len(F), _AT_ONCE):
            t = corner[F[a:a + _AT_ONCE]]
            number[at:at + len(t)] = t[:, 0] + t[:, 1] + t[:, 2]
            at += len(t)
    s = np.sort(number)
    shared = np.unique(s[1:][s[1:] == s[:-1]])
    del s
    if not len(shared):
        return parts
    k = np.minimum(np.searchsorted(shared, number), len(shared) - 1)
    twins = np.flatnonzero(shared[k] == number)
    del k
    # a second number, made another way (two different faces do not share both), and which copy is the one to keep
    second, score, at = np.empty(len(twins), np.uint64), np.empty(len(twins)), 0
    for j, (pi, V, F) in enumerate(rows):
        mine = twins[np.searchsorted(twins, starts[j]):np.searchsorted(twins, starts[j + 1])] - starts[j]
        textured = parts[pi].uv is not None and parts[pi].image is not None
        for a in range(0, len(mine), _AT_ONCE):
            T = V[F[mine[a:a + _AT_ONCE]]]
            c = np.round((T - centre) / unit).astype(np.int64).view(np.uint64)
            t = _mixed(_mixed(_mixed(c[:, :, 2] ^ np.uint64(0xD6E8FEB86659FD93)) ^ c[:, :, 0]) ^ c[:, :, 1])
            second[at:at + len(t)] = t[:, 0] + t[:, 1] + t[:, 2]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            out = np.einsum("ij,ij->i", n, T.mean(axis=1) - centre)
            score[at:at + len(t)] = (2.0 if textured else 0.0) + (out >= 0)
            at += len(t)
    first_number = number[twins]
    del number
    best = np.lexsort((-score, second, first_number))  # per face: best score first, then the first written
    x, y = first_number[best], second[best]
    first = np.ones(len(best), bool)
    first[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    if first.all():
        return parts
    keep = np.ones(starts[-1], bool)
    keep[twins] = False
    keep[twins[best[first]]] = True
    where = {pi: j for j, (pi, _V, _F) in enumerate(rows)}
    out_parts = []
    for pi, p in enumerate(parts):
        if pi not in where:
            out_parts.append(p)
            continue
        j = where[pi]
        kept = np.asarray(p.faces)[keep[starts[j]:starts[j + 1]]]
        if len(kept) or keep_empty:  # (*keep_empty*: a saved model keeps its parts in order)
            out_parts.append(MeshPart(vertices=p.vertices, faces=kept, uv=p.uv, image=p.image, color=p.color,
                                      name=p.name))
    return out_parts


def load_mesh(path, up_axis: str = "auto"):
    ext = Path(path).suffix.lower()
    if ext == ".skp":  # SketchUp (Z up, metres): skp.py picks the built-in reader; the SDK is the last try
        from .skp import load_skp

        return load_skp(path)
    if ext in OWN_EXTS:
        from .other_models import read

        return read(path)
    auto = up_axis == "auto"
    if up_axis == "auto":
        up_axis = "y" if ext in (".obj", ".gltf", ".glb", ".dae") else "z"
        if ext == ".dae":  # Collada says which way is up
            up_axis = _declared_up_axis(path) or up_axis
        if ext == ".obj":  # a georeferenced export (a .prj, offset file or ContextCapture metadata beside it) is Z up
            from .geodetect import says_z_up

            up_axis = "z" if says_z_up(path) else up_axis
    if ext in (".gltf", ".glb"):
        from .geodetect import gltf_json

        doc = gltf_json(path)
        version = str((doc.get("asset") or {}).get("version", "2")) if isinstance(doc, dict) else "2"
        if version.startswith("1"):  # older Cesium / 3D Tiles content (often with CESIUM_RTC)
            raise RuntimeError("it is glTF 1.0, and only glTF 2.0 can be read: upgrade it first (for example with "
                               "Cesium's gltf-pipeline), then import it")

    import trimesh  # only here: it brings scipy and networkx, and .skp and our own readers need none of it

    scene = trimesh.load_scene(str(path))
    looks = _take_looks(scene)
    geoms = scene.dump(concatenate=False)

    parts, clouds = [], []
    for i, g in enumerate(geoms):
        if isinstance(g, trimesh.PointCloud):
            clouds.append(np.asarray(g.vertices, dtype=np.float64))
            continue
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        v = np.asarray(g.vertices, dtype=np.float64)
        uv, img, color = looks[g.metadata["name"]]
        parts.append(MeshPart(vertices=v, faces=np.asarray(g.faces, dtype=np.int64), uv=uv, image=img,
                              color=color, name=f"part{i}"))
    # a mesh and its look hold each other: hundreds of MB would stay until Python's next full collection
    for mesh in [*geoms, *scene.geometry.values()]:
        vars(mesh).clear()
    geoms = scene = g = None

    if auto and ext == ".obj" and up_axis == "y" and parts:
        mean = np.mean([p.vertices[:: max(1, len(p.vertices) // 2000)].mean(axis=0) for p in parts], axis=0)
        if abs(mean[1]) > 1e4 > abs(mean[2]):  # Y is a northing and Z a height: real-world coordinates, Z up
            up_axis = "z"
    convert = y_up_to_z_up if up_axis == "y" else (lambda a: a)

    if not parts and clouds:  # e.g. a PLY point cloud
        xyz = convert(np.vstack(clouds))
        off = _recentre_offset(xyz)
        return PointCloud(points=xyz - off, offset=off, source=str(path))
    if not parts:
        raise ValueError(f"No triangles found in {Path(path).name}")

    for p in parts:
        p.vertices = convert(p.vertices)
    earth = None
    if ext in (".gltf", ".glb") and up_axis == "y":  # 3D Tiles / Cesium content: Earth-centred, turned to stand up
        from .geodetect import to_local_enu

        earth = to_local_enu(path, parts)
    off = _recentre_offset(np.vstack([p.vertices for p in parts]))
    for p in parts:
        p.vertices = p.vertices - off
    parts = drop_back_twins(parts)  # a two-sided export: each face once
    return MeshModel(parts=parts, offset=off, source=str(path), earth=earth)


# --------------------------------------------------------------------------- CloudCompare BIN
def _png_to_array(png: bytes) -> np.ndarray | None:
    import io

    from PIL import Image

    try:
        with Image.open(io.BytesIO(png)) as im:
            return np.asarray(im.convert("RGBA")).copy()
    except Exception:
        return None


def _cc_mesh_parts(mesh, offset) -> list:
    """Split a CloudCompare mesh into one MeshPart per material (textured parts get per-corner UVs)."""
    V = mesh.vertices - offset
    F = mesh.triangles
    mat = mesh.tri_materials if mesh.tri_materials is not None and len(mesh.tri_materials) == len(F) \
        else np.full(len(F), -1)
    tex_ok = mesh.uv is not None and mesh.tri_texcoords is not None and len(mesh.tri_texcoords) == len(F)
    parts = []
    for mi in np.unique(mat):
        sel = mat == mi
        mtl = mesh.materials[mi] if 0 <= mi < len(mesh.materials) else None
        color = tuple(int(round(c * 255)) for c in mtl["diffuse"][:3]) if mtl else None
        png = mesh.textures.get(mtl["texture"]) if mtl and mtl.get("texture") else None
        image = _png_to_array(png) if png is not None and tex_ok else None
        name = f"{mesh.name}_{mtl['name']}" if mtl else mesh.name
        faces = F[sel]
        if image is not None:
            tc = mesh.tri_texcoords[sel]
            good = ((tc >= 0) & (tc < len(mesh.uv))).all(axis=1)
            faces, tc = faces[good], tc[good]
            key = faces.ravel() * (len(mesh.uv) + 1) + tc.ravel()  # one vertex per (position, UV) pair
            uniq, inv = np.unique(key, return_inverse=True)
            vi, ti = uniq // (len(mesh.uv) + 1), uniq % (len(mesh.uv) + 1)
            parts.append(MeshPart(vertices=V[vi], faces=inv.reshape(-1, 3).astype(np.int64),
                                  uv=mesh.uv[ti].astype(np.float64), image=image, color=color, name=name))
        else:
            used, inv = np.unique(faces.ravel(), return_inverse=True)
            if color is None and mesh.vertex_colors is not None:
                color = tuple(int(c) for c in np.median(mesh.vertex_colors[used], axis=0))
            parts.append(MeshPart(vertices=V[used], faces=inv.reshape(-1, 3).astype(np.int64), color=color,
                                  name=name))
    return parts


def _cc_point_cloud(node, offset, source) -> PointCloud:
    sf = node.scalar_fields

    def field_of(*names, dtype=np.uint8):
        for n in names:
            if n in sf and len(sf[n]) == len(node.points):
                return np.nan_to_num(sf[n]).astype(dtype)
        return None

    return PointCloud(points=node.global_points() - offset, offset=offset,
                      classification=field_of("Classification"),
                      colors=None if node.colors is None else np.ascontiguousarray(node.colors),
                      return_number=field_of("Return Number", "Return number"),
                      number_of_returns=field_of("Number Of Returns", "Number of returns"),
                      source=str(source))


def load_cc_bin(path):
    """Load a CloudCompare / Cloud Mapper BIN.

    Saved outlines give an OutlineFile (with the scan and the mesh from the same file, if any).
    A file with only a mesh gives a MeshModel, one with only points a PointCloud.
    """
    from .ccbin import meshes_of, polylines_of, read_cc_bin, scan_clouds
    from .outlines import outlines_from_polylines

    root = read_cc_bin(path)
    lines, meshes, clouds = polylines_of(root), meshes_of(root), scan_clouds(root)
    sample = [p.points for p in lines] + [m.vertices[::max(1, len(m.vertices) // 10000)] for m in meshes]
    if clouds:
        sample.append(clouds[0].global_points()[::max(1, clouds[0].point_count // 10000)])
    if not sample:
        raise ValueError(f"{Path(path).name} has no outlines, meshes or points that can be shown.")
    off = _recentre_offset(np.vstack(sample))

    cloud = _cc_point_cloud(clouds[0], off, path) if clouds else None
    mesh = None
    if meshes:
        parts = [part for m in meshes for part in _cc_mesh_parts(m, off)]
        mesh = MeshModel(parts=parts, offset=off, source=str(path)) if parts else None
    if lines:
        local = [replace(p, points=p.points - off) for p in lines]
        buildings, layout = outlines_from_polylines(local, offset=off, cloud=cloud)
        return OutlineFile(lines=local, buildings=buildings, offset=off, cloud=cloud, mesh=mesh, layout=layout,
                           source=str(path))
    if mesh is not None:
        return mesh
    return cloud


# --------------------------------------------------------------------------- entry point
def load_file(path, up_axis: str = "auto", bin_layout: str = "auto"):
    """Load any supported file. Returns a PointCloud, a MeshModel or (CloudCompare BIN with outlines) an
    OutlineFile."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".las", ".laz"):
        return load_las(path)
    if ext == ".bin":
        from .ccbin import is_cc_bin

        if is_cc_bin(path):
            return load_cc_bin(path)
        return load_bin(path, bin_layout)
    if ext in (".xyz", ".pts"):
        return load_xyz_text(path)
    if ext in MESH_EXTS:
        return load_mesh(path, up_axis)
    raise ValueError(f"Unsupported file type: {ext}")
