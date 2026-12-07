"""Compact models: smaller project files, and models light enough to open and turn on slower PCs, with the textures
locked (every texture picture kept exactly as it is).

Three things make a project smaller:

* **Packing** (no visible change). Points that are exactly alike (place and texture position) are merged, each model
  part's points are numbered in the order its triangles use them, stored on a 0.5 mm grid as steps from the point
  before, the triangle corners as steps too, the texture positions as 32-bit numbers, and all of it split into byte
  planes so that zip packs it well. A point comes back within 0.25 mm of where it was; a texture position within a
  ten-thousandth of a pixel.
* **Simplifying** (optional). Big parts lose triangles where that does not change their shape. Points are only taken
  away, never moved: every point that stays keeps its exact place and texture position, and the edges of the part
  and of its texture pieces stay as they are, so no cracks open and the pictures stay where they were. *tolerance*
  is how far the surface may move at most; *keep* the share of triangles to aim for (the tolerance wins).
* **Leaving out** components that have no copy in the model, and (in a copy) the link to the scan, so the copy opens
  without loading millions of scan points.

Textures are locked by default: every texture is written pixel for pixel as it was (PNG). Unlocked, a texture larger
than *texture_size* is scaled down, and textures without see-through parts are saved as JPEG.
"""
from __future__ import annotations

import copy
import io
from dataclasses import dataclass, replace

import numpy as np

GRID = 0.0005  # m: points are stored on this grid
MIN_SIMPLIFY = 5000  # parts with fewer triangles are never simplified
HEAVY_TRIS = 2_000_000  # more triangles than this in the models: the window suggests making the model compact
TEXTURE_SIZES = (1024, 2048, 4096)
JPEG_QUALITY = 90

# key: (name, share of triangles to aim for, how far the surface may move at most in metres)
LEVELS = {
    "light": ("Light", 0.75, 0.01),
    "medium": ("Medium", 0.5, 0.02),
    "strong": ("Strong", 0.25, 0.05),
}


@dataclass
class CompactOptions:
    simplify: bool = True
    keep: float = 0.5  # share of the triangles of each big part to aim for
    tolerance: float = 0.02  # m: the surface never moves further than this
    lock_textures: bool = True  # every texture kept exactly as it is
    texture_size: int = 2048  # unlocked textures: their longest side at most
    purge: bool = True  # leave out components with no copy in the model
    leave_scan: bool = True  # a compact copy opens without the scan's points

    @classmethod
    def level(cls, key: str, **changes) -> "CompactOptions":
        _name, keep, tolerance = LEVELS[key]
        return cls(keep=keep, tolerance=tolerance, **changes)

    def saving(self) -> dict:
        """What a compact project remembers for its later saves (it stays compact)."""
        return {"lock_textures": bool(self.lock_textures), "texture_size": int(self.texture_size)}


@dataclass
class CompactReport:
    triangles_before: int = 0
    triangles_after: int = 0
    parts: int = 0
    parts_simplified: int = 0
    textures: int = 0
    components_left_out: int = 0
    file_size: int = 0  # bytes of the written copy (0: compacted in place)

    def text(self, lock_textures: bool = True) -> str:
        tri = (f"{self.triangles_after:,} of {self.triangles_before:,} triangles"
               if self.triangles_after != self.triangles_before else f"{self.triangles_after:,} triangles")
        bits = [tri]
        if self.textures:
            word = "texture" if self.textures == 1 else "textures"
            bits.append(f"{self.textures} {word} " + ("locked (unchanged)" if lock_textures else "shrunk"))
        if self.components_left_out:
            bits.append(f"{self.components_left_out} unused component(s) left out")
        if self.file_size:
            bits.insert(0, f"{self.file_size / 2**20:.1f} MB")
        return " · ".join(bits)


# ---------------------------------------------------------------------------------------------- geometry
def weld(V: np.ndarray, F: np.ndarray, UV: np.ndarray | None = None):
    """Merge points that are exactly alike (place and texture position) and drop triangles that become flat
    (two corners on one point). Nothing moves: (vertices, faces, uv) with fewer points."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(V):
        return V.reshape(0, 3), F, (None if UV is None else np.asarray(UV, np.float64).reshape(0, 2))
    cols = V if UV is None else np.hstack([V, np.asarray(UV, np.float64)])
    cols = np.ascontiguousarray(cols + 0.0)  # + 0.0 turns -0.0 into 0.0, so they count as alike
    rows = cols.view(np.dtype((np.void, cols.dtype.itemsize * cols.shape[1]))).ravel()
    _, first, inv = np.unique(rows, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    F2 = inv[F]
    F2 = F2[(F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 2] != F2[:, 0])]
    return V[first], F2, (None if UV is None else np.asarray(UV, np.float64)[first])


def _drop_unused(V, F, UV):
    used = np.unique(F)
    if len(used) == len(V):
        return V, F, UV
    new = np.full(len(V), -1, np.int64)
    new[used] = np.arange(len(used))
    return V[used], new[F], (None if UV is None else UV[used])


def _in_use_order(V, F, UV):
    """Points numbered in the order the triangles first use them (unused points left out): the corner numbers
    then mostly grow by small steps, which pack much better."""
    flat = F.ravel()
    _, first_use = np.unique(flat, return_index=True)
    order = flat[np.sort(first_use)]
    new = np.full(len(V), -1, np.int64)
    new[order] = np.arange(len(order))
    return V[order], new[F], (None if UV is None else UV[order])


def simplify(V, F, UV=None, keep: float = 0.5, tolerance: float = 0.02):
    """Fewer triangles where that does not change the shape (see the module text): about *keep* of them, the
    surface moved at most *tolerance* metres; points are only taken away, so every point left keeps its exact place
    and texture position. Small parts come back unchanged."""
    V, F, UV = weld(V, F, UV)
    if len(F) < MIN_SIMPLIFY or keep >= 1.0:
        return V, F, UV
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkDecimatePro

    mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3, np.int64), F]).ravel())
    if UV is not None:
        mesh.active_texture_coordinates = UV
    dec = vtkDecimatePro()
    dec.SetInputData(mesh)
    dec.SetTargetReduction(float(np.clip(1.0 - keep, 0.0, 0.99)))
    dec.PreserveTopologyOff()
    dec.SplittingOff()  # no new points
    dec.BoundaryVertexDeletionOff()  # the part's edges and its texture seams stay exactly as they are
    dec.SetFeatureAngle(30.0)
    dec.SetErrorIsAbsolute(1)
    dec.SetAbsoluteError(float(tolerance))
    dec.AccumulateErrorOn()
    dec.Update()
    out = pv.wrap(dec.GetOutput())
    cells = np.asarray(out.faces)
    if not len(cells):
        return V, F, UV
    if len(cells) % 4 or not np.all(cells.reshape(-1, 4)[:, 0] == 3):
        out = out.triangulate()
        cells = np.asarray(out.faces)
    F2 = cells.reshape(-1, 4)[:, 1:].astype(np.int64)
    V2 = np.asarray(out.points, np.float64)
    UV2 = None
    if UV is not None:
        tc = out.active_texture_coordinates
        if tc is None or len(tc) != len(V2):  # never lose the texture: keep the part as it was
            return V, F, UV
        UV2 = np.asarray(tc, np.float64)
    return _drop_unused(V2, F2, UV2)


def _planes(a: np.ndarray) -> np.ndarray:
    """The bytes of *a* as byte planes (all first bytes, then all second bytes, ...): zip packs these far better."""
    a = np.ascontiguousarray(a)
    return a.view(np.uint8).reshape(-1, a.dtype.itemsize).T.copy()


def _unplanes(p: np.ndarray, dtype) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(p, np.uint8).T).view(dtype).ravel()


def pack_part(V, F, UV, i: int) -> dict:
    """The arrays of one part for a compact project file (keys end in the part's number *i*)."""
    V, F, UV = weld(V, F, UV)
    if len(F):
        V, F, UV = _in_use_order(V, F, UV)
    origin = V.min(0) if len(V) else np.zeros(3)
    q = np.round((V - origin) / GRID).astype(np.int64)
    if len(q) and q.max() >= 2**31 - 1:  # more than 1000 km across: kept as plain numbers
        out = {f"v{i}": V, f"f{i}": F}
        if UV is not None:
            out[f"uv{i}"] = UV
        return out
    steps = np.diff(q, axis=0, prepend=np.zeros((1, 3), np.int64)).astype(np.int32)
    corners = np.diff(F.ravel(), prepend=0).astype(np.int32)
    out = {f"h{i}": np.array([len(V), len(F), UV is not None], np.int64),
           f"o{i}": np.array([*origin, GRID], np.float64),
           f"q{i}": _planes(steps), f"c{i}": _planes(corners)}
    if UV is not None:
        out[f"t{i}"] = _planes(np.asarray(UV, np.float32))
    return out


def part_arrays(data: dict, i: int):
    """(vertices, faces, uv) of part *i* of a model file: compact (pack_part) or plain."""
    if f"h{i}" not in data:
        return data[f"v{i}"], data[f"f{i}"], data.get(f"uv{i}")
    n, m, has_uv = (int(x) for x in data[f"h{i}"])
    o = np.asarray(data[f"o{i}"], np.float64)
    q = np.cumsum(_unplanes(data[f"q{i}"], np.int32).reshape(n, 3).astype(np.int64), axis=0)
    V = q * o[3] + o[:3]
    F = np.cumsum(_unplanes(data[f"c{i}"], np.int32).astype(np.int64)).reshape(m, 3)
    UV = _unplanes(data[f"t{i}"], np.float32).reshape(n, 2).astype(np.float64) if has_uv else None
    return V, F, UV


# ---------------------------------------------------------------------------------------------- pictures
def image_bytes(img: np.ndarray, saving: dict | None = None) -> tuple[bytes, str]:
    """A texture picture for the project file: (bytes, extension). Locked (the default): every pixel as it was, as
    PNG (an alpha channel that is opaque everywhere is left out; the picture reads back the same). Unlocked: scaled
    down to *texture_size* at most, and saved as JPEG unless it has see-through parts."""
    from PIL import Image

    a = np.ascontiguousarray(np.asarray(img, np.uint8))
    if a.ndim == 3 and a.shape[2] == 4 and bool((a[..., 3] == 255).all()):
        a = np.ascontiguousarray(a[..., :3])
    locked = saving is None or saving.get("lock_textures", True)
    im = Image.fromarray(a)
    buf = io.BytesIO()
    if locked:
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), ".png"
    size = int(saving.get("texture_size", 2048))
    if max(im.size) > size:
        f = size / max(im.size)
        im = im.resize((max(1, round(im.size[0] * f)), max(1, round(im.size[1] * f))), Image.LANCZOS)
    if im.mode in ("RGB", "L"):
        im.save(buf, format="JPEG", quality=JPEG_QUALITY)
        return buf.getvalue(), ".jpg"
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), ".png"


# ---------------------------------------------------------------------------------------------- whole projects
def _all_parts(prj) -> list:
    """Every model part in the project (models and the components' own models), each once."""
    seen, out = set(), []
    models = list(prj.models) + [m for d in prj.definitions for m in d.content.get("models", [])]
    for m in models:
        for p in m.parts:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def model_triangles(prj) -> int:
    """Triangles in the models placed in the scene (copies count each time: that is what has to be drawn)."""
    return int(sum(len(p.faces) for m in prj.models for p in m.parts))


def texture_count(prj) -> int:
    seen = {id(p.image) for p in _all_parts(prj) if p.image is not None}
    seen |= {id(t.image) for t in prj.textures.values()}
    seen |= {id(t.image) for ov in prj.building_textures.values() for t in ov.values()}
    return len(seen)


def plan(prj, options: CompactOptions, progress=None) -> dict:
    """The compact version of every model part: {id(part): new part}. Reads the project, changes nothing (it can
    run in the background). *progress*(done, total) after each part."""
    from .loaders import MeshPart

    parts = _all_parts(prj)
    new = {}
    for k, p in enumerate(parts):
        if options.simplify:
            V, F, UV = simplify(p.vertices, p.faces, p.uv, options.keep, options.tolerance)
        else:
            V, F, UV = weld(p.vertices, p.faces, p.uv)
        new[id(p)] = MeshPart(vertices=V, faces=F, uv=UV, image=p.image, color=p.color, name=p.name)
        if progress is not None:
            progress(k + 1, len(parts))
    return new


def _swap_parts(m, new: dict):
    return replace(m, parts=[new.get(id(p), p) for p in m.parts])


def _swap_definition(d, new: dict):
    from .groups import content_signature

    content = dict(d.content, models=[_swap_parts(m, new) for m in d.content.get("models", [])])
    return replace(d, content=content, signature=content_signature(content))


def _report(prj, before: int, new: dict, left_out: int) -> CompactReport:
    parts = _all_parts(prj)
    return CompactReport(triangles_before=before, triangles_after=model_triangles(prj), parts=len(parts),
                         parts_simplified=sum(1 for p in new.values() if len(p.faces) >= MIN_SIMPLIFY),
                         textures=texture_count(prj), components_left_out=left_out)


def compact_copy(prj, options: CompactOptions, new: dict | None = None):
    """A compact copy of the project to save (the project itself is left as it is): (copy, report)."""
    new = plan(prj, options) if new is None else new
    before = model_triangles(prj)
    clone = copy.copy(prj)
    clone.models = [_swap_parts(m, new) for m in prj.models]
    used = prj.used_definitions() if options.purge else None
    defs = [d for d in prj.definitions if used is None or d.name in used]
    clone.definitions = [_swap_definition(d, new) for d in defs]
    clone.compact = options.saving()
    if options.leave_scan:
        clone.source = None
    return clone, _report(clone, before, new, len(prj.definitions) - len(defs))


def save_compact_copy(prj, path, options: CompactOptions, progress=None) -> CompactReport:
    """Write a compact copy of the project to *path*; the open project stays as it is."""
    import os

    clone, report = compact_copy(prj, options, plan(prj, options, progress))
    clone.save(path)
    report.file_size = os.path.getsize(path)
    return report


def apply(prj, options: CompactOptions, new: dict) -> CompactReport:
    """Make the open project compact with a plan from plan() (one undo step); its later saves stay compact."""
    before = model_triangles(prj)
    prj.checkpoint()
    for m in prj.models:
        m.parts = [new.get(id(p), p) for p in m.parts]
        m._bounds_cache = None
    left_out = 0
    if options.purge:
        used = prj.used_definitions()
        left_out = sum(1 for d in prj.definitions if d.name not in used)
        prj.definitions = [d for d in prj.definitions if d.name in used]
    prj.definitions = [_swap_definition(d, new) for d in prj.definitions]
    prj.compact = options.saving()
    return _report(prj, before, new, left_out)
