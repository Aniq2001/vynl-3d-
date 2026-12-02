"""Load LAS/LAZ, BIN, OBJ (and friends) into simple numpy-based containers.

Everything is returned Z-up, in *local* coordinates: ``original = local + offset``.
Projected coordinates (UTM etc.) are recentred so the 3D viewer keeps precision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

POINT_EXTS = {".las", ".laz", ".bin", ".xyz", ".pts"}
MESH_EXTS = {".obj", ".ply", ".stl", ".glb", ".gltf", ".off", ".dae"}
SUPPORTED_EXTS = POINT_EXTS | MESH_EXTS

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


@dataclass
class MeshPart:
    vertices: np.ndarray  # (N, 3) float64, local, Z-up
    faces: np.ndarray  # (M, 3) int
    uv: np.ndarray | None = None  # (N, 2)
    image: np.ndarray | None = None  # (H, W, 3|4) uint8
    color: tuple | None = None  # RGB 0..255
    name: str = ""


@dataclass
class MeshModel:
    parts: list
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    source: str = ""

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
        if rgb.max() > 255:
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
    )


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


def load_xyz_text(path) -> PointCloud:
    arr = np.loadtxt(path, comments="//", ndmin=2, usecols=None)
    xyz = arr[:, :3].astype(np.float64)
    colors = None
    if arr.shape[1] >= 6 and arr[:, 3:6].max() <= 255:
        colors = arr[:, 3:6].astype(np.uint8)
    off = _recentre_offset(xyz)
    return PointCloud(points=xyz - off, offset=off, colors=colors, source=str(path))


# --------------------------------------------------------------------------- meshes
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
    return np.asarray(img)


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


def load_mesh(path, up_axis: str = "auto"):
    import trimesh

    ext = Path(path).suffix.lower()
    if up_axis == "auto":
        up_axis = "y" if ext in (".obj", ".gltf", ".glb", ".dae") else "z"

    scene = trimesh.load_scene(str(path))
    geoms = scene.dump(concatenate=False) if hasattr(scene, "dump") else [scene]

    parts, clouds = [], []
    for i, g in enumerate(geoms):
        if isinstance(g, trimesh.PointCloud):
            clouds.append(np.asarray(g.vertices, dtype=np.float64))
            continue
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        v = np.asarray(g.vertices, dtype=np.float64)
        uv = img = None
        if getattr(g.visual, "kind", None) == "texture" and getattr(g.visual, "uv", None) is not None:
            uv = np.asarray(g.visual.uv, dtype=np.float64)
            img = _material_image(g.visual)
            if img is None:
                uv = None
        parts.append(MeshPart(vertices=v, faces=np.asarray(g.faces, dtype=np.int64), uv=uv, image=img,
                              color=_material_color(g), name=f"part{i}"))

    convert = y_up_to_z_up if up_axis == "y" else (lambda a: a)

    if not parts and clouds:  # e.g. a PLY point cloud
        xyz = convert(np.vstack(clouds))
        off = _recentre_offset(xyz)
        return PointCloud(points=xyz - off, offset=off, source=str(path))
    if not parts:
        raise ValueError(f"No triangles found in {Path(path).name}")

    for p in parts:
        p.vertices = convert(p.vertices)
    off = _recentre_offset(np.vstack([p.vertices for p in parts]))
    for p in parts:
        p.vertices = p.vertices - off
    return MeshModel(parts=parts, offset=off, source=str(path))


# --------------------------------------------------------------------------- entry point
def load_file(path, up_axis: str = "auto", bin_layout: str = "auto"):
    """Load any supported file. Returns a PointCloud or a MeshModel."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".las", ".laz"):
        return load_las(path)
    if ext == ".bin":
        return load_bin(path, bin_layout)
    if ext in (".xyz", ".pts"):
        return load_xyz_text(path)
    if ext in MESH_EXTS:
        return load_mesh(path, up_axis)
    raise ValueError(f"Unsupported file type: {ext}")
