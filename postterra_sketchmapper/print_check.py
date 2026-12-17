"""Is it ready for a 3D printer? (no Qt; ui/measure_make_dialogs.py shows it): closed or not, its size in millimetres
at the print scale against the printer's bed, walls thinner than a given value, and steep undersides that need
supports. And the same shapes written as STL or 3MF in millimetres, standing on the bed.

A print scale of 100 means 1:100 (1 m becomes 10 mm). The design itself is never changed.
"""
from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .csg import mesh_volume
from .model_report import mesh_closed, triangle_areas

BEDS = (("220 × 220 × 250 mm", (220.0, 220.0, 250.0)), ("256 × 256 × 256 mm", (256.0, 256.0, 256.0)),
        ("180 × 180 × 180 mm", (180.0, 180.0, 180.0)), ("300 × 300 × 400 mm", (300.0, 300.0, 400.0)),
        ("350 × 350 × 400 mm", (350.0, 350.0, 400.0)), ("120 × 68 × 155 mm (resin)", (120.0, 68.0, 155.0)))
OPPOSITE = 0.6  # the far side of a thin wall faces away at least this much (so a sharp edge isn't a thin wall)
BED_GAP = 0.05  # mm: an underside this close to the bed lies on it
MAX_CHECK = 300000  # triangles


@dataclass
class Body:
    """One building or model to print: its mesh in metres, where it stands."""

    kind: str
    id: int
    name: str
    V: np.ndarray
    F: np.ndarray
    closed: bool


@dataclass
class Check:
    bodies: list
    scale: float  # 1 : scale
    size: tuple  # mm, (x, y, z)
    bed: tuple
    fits: bool
    open: list  # names of what isn't closed
    surface: float  # mm²
    volume: float | None  # mm³, None when something isn't closed
    thin_area: float = 0.0  # mm²
    thinnest: float | None = None  # mm
    over_area: float = 0.0  # mm²
    thin_triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))  # metres, where they are
    over_triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))

    @property
    def over_share(self) -> float:
        return self.over_area / self.surface if self.surface > 0 else 0.0

    @property
    def ready(self) -> bool:
        return not self.open and self.fits and self.thin_area <= 0


def bodies_of(prj, bids, mids) -> list:
    """The buildings (walls and roof piece as one shell where they meet cleanly, else two closed shells) and models."""
    from . import lines3d
    from .model_report import _shells
    from .roofs import whole

    bids, mids = {int(i) for i in bids}, {int(i) for i in mids}
    out = []
    for b in prj.buildings:
        if b.id not in bids:
            continue
        V, F, _faces = whole(b).triangles()
        F = np.asarray(F, np.int64)
        if not mesh_closed(V, F):
            Vs, Fs, k = [], [], 0
            for s in _shells(b):
                v, f, _faces = s.triangles()
                Vs.append(v)
                Fs.append(np.asarray(f, np.int64) + k)
                k += len(v)
            V, F = np.vstack(Vs), np.vstack(Fs)
        out.append(Body("building", b.id, (b.name or "").strip() or f"Building {b.id}", np.asarray(V, float), F,
                        mesh_closed(V, F)))
    for m in prj.models:
        if m.id in mids and not lines3d.is_lines(m):  # free lines have no body
            V, F = m.world_mesh()
            F = np.asarray(F, np.int64).reshape(-1, 3)
            if len(F):
                out.append(Body("model", m.id, m.name, np.asarray(V, float), F, mesh_closed(V, F)))
    return out


def size_mm(bodies, scale: float) -> tuple:
    P = np.vstack([b.V[np.unique(b.F)] for b in bodies])
    return tuple(float(v) for v in np.ptp(P, axis=0) * 1000.0 / float(scale))


def fits_bed(size, bed) -> bool:
    """On the bed as it stands, or turned a quarter round."""
    a, b = sorted(size[:2]), sorted(bed[:2])
    return a[0] <= b[0] + 1e-6 and a[1] <= b[1] + 1e-6 and size[2] <= bed[2] + 1e-6


def scale_to_fit(bodies, bed) -> int:
    """The smallest whole N for which a print at 1:N fits the bed (at least 1)."""
    if not bodies:
        raise ValueError("Select a building or a model first.")
    x, y, z = size_mm(bodies, 1.0)
    a, b = sorted((x, y)), sorted(bed[:2])
    n = max(a[0] / b[0], a[1] / b[1], z / bed[2])
    return max(1, int(math.ceil(n - 1e-9)))


def _samples(T, step: float, most: int = 150000) -> tuple:
    """(points, triangle of each): the middle of each triangle and points spread over the bigger ones, about *step*
    apart, never on an edge."""
    n = len(T)
    longest = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(axis=1)
    k = np.clip(np.ceil(longest / max(step, 1e-12)), 1, 24).astype(int)
    while int((k * (k + 1) // 2).sum()) > most and k.max() > 1:
        k = np.maximum(1, k // 2)
    pts, of = [], []
    for kk in np.unique(k):
        sel = np.flatnonzero(k == kk)
        i, j = np.array([(a, b) for a in range(kk) for b in range(kk - a)], float).T
        w = np.column_stack([(i + 1 / 3) / kk, (j + 1 / 3) / kk])
        w = np.column_stack([1 - w.sum(axis=1), w])
        pts.append(np.einsum("sk,nkd->nsd", w, T[sel]).reshape(-1, 3))
        of.append(np.repeat(sel, len(w)))
    return (np.vstack(pts), np.concatenate(of)) if n else (np.zeros((0, 3)), np.zeros(0, np.int64))


def _ray_caster(V, F):
    """cast(p, q) -> (triangle, point) of the first triangle between p and q, or None."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import reference, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator

    V, F = np.ascontiguousarray(V, np.float64), np.asarray(F, np.int64)
    pts, cells, mesh, loc = vtkPoints(), vtkCellArray(), vtkPolyData(), vtkStaticCellLocator()
    pts.SetData(numpy_to_vtk(V, deep=True))
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(F.ravel().copy(), deep=True))
    mesh.SetPoints(pts)
    mesh.SetPolys(cells)
    loc.SetDataSet(mesh)
    loc.BuildLocator()
    t, sub, cell = reference(0.0), reference(0), reference(0)
    x, pc = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

    def cast(p, q):
        if not loc.IntersectWithLine(p, q, 0.0, t, x, pc, sub, cell):
            return None
        return int(cell), np.array(x)

    cast.mesh = mesh  # kept alive as long as the caster
    return cast


def thin_walls(V, F, limit: float, step: float | None = None) -> tuple:
    """(bool for each triangle: part of a wall thinner than *limit*, the least thickness found or None). A ray goes
    straight in from points over each triangle until it meets the far side."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    thin = np.zeros(len(F), bool)
    if not len(F) or limit <= 0:
        return thin, None
    if mesh_volume(V, F) < 0:
        F = F[:, ::-1]
    origin = V.mean(axis=0)
    V = V - origin
    T = V[F]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    length = np.linalg.norm(N, axis=1)
    good = length > 1e-14
    N = N / np.where(good, length, 1.0)[:, None]
    size = float(np.ptp(V, axis=0).max())
    P, of = _samples(T, step if step else max(4 * limit, size / 40))
    keep = good[of]
    P, of = P[keep], of[keep]
    eps = min(1e-6 * max(size, 1e-9), limit * 1e-3)
    least = None
    cast = _ray_caster(V, F)
    for p, f in zip(P, of.tolist()):
        n = N[f]
        hit = cast(p - eps * n, p - (limit + eps) * n)
        if hit is None or hit[0] == f:
            continue
        g, q = hit
        if float(N[g] @ -n) < OPPOSITE:
            continue
        d = float((p - q) @ n)
        if 0 < d < limit * (1 - 1e-6):
            thin[f] = thin[g] = True
            least = d if least is None else min(least, d)
    return thin, least


def steep_undersides(V, F, angle: float, floor: float) -> np.ndarray:
    """Bool for each triangle: it hangs over more than *angle* degrees from upright and isn't on the bed (*floor*)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    if not len(F):
        return np.zeros(0, bool)
    if mesh_volume(V, F) < 0:
        F = F[:, ::-1]
    T = V[F]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n = np.linalg.norm(N, axis=1)
    down = -N[:, 2] / np.where(n > 0, n, 1.0)
    return (n > 1e-14) & (down > math.sin(math.radians(angle)) + 1e-6) & ~(T[:, :, 2] <= floor).all(axis=1)


def check_bodies(bodies, scale: float, bed, thin_mm: float = 1.0, angle: float = 45.0) -> Check:
    """Everything the window shows, worked out without changing anything."""
    if not bodies:
        raise ValueError("Select a building or a model first.")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("The print scale must be more than 0.")
    if sum(len(b.F) for b in bodies) > MAX_CHECK:
        raise ValueError(f"That is more than {MAX_CHECK:,} faces: select less at a time.")
    mm = 1000.0 / scale  # millimetres on the print for a metre of the design
    size = size_mm(bodies, scale)
    areas = [triangle_areas(b.V, b.F) for b in bodies]
    closed = [b.closed for b in bodies]
    out = Check(bodies, scale, size, tuple(bed), fits_bed(size, bed), [b.name for b in bodies if not b.closed],
                float(sum(a.sum() for a in areas)) * mm * mm,
                float(sum(abs(mesh_volume(b.V, b.F)) for b in bodies)) * mm ** 3 if all(closed) else None)
    floor = min(float(b.V[np.unique(b.F), 2].min()) for b in bodies) + BED_GAP / mm
    thin_t, over_t = [], []
    for b, a in zip(bodies, areas):
        over = steep_undersides(b.V, b.F, angle, floor)
        out.over_area += float(a[over].sum()) * mm * mm
        over_t.append(b.V[b.F[over]])
        for sel in _bodies_pieces(b.V, b.F):  # a piece that crosses another isn't a thin wall of it
            thin, least = thin_walls(b.V, b.F[sel], thin_mm / mm)
            out.thin_area += float(a[sel][thin].sum()) * mm * mm
            thin_t.append(b.V[b.F[sel][thin]])
            if least is not None:
                out.thinnest = least * mm if out.thinnest is None else min(out.thinnest, least * mm)
    out.thin_triangles = np.concatenate(thin_t) if thin_t else out.thin_triangles
    out.over_triangles = np.concatenate(over_t) if over_t else out.over_triangles
    return out


def _bodies_pieces(V, F) -> list:
    """The separate pieces of a mesh; a hollow stays with the shell round it."""
    from .cut_list import _pieces

    pieces = _pieces(V, F)
    if len(pieces) < 2:
        return pieces
    if any(mesh_volume(V, F[sel]) < 0 for sel in pieces):  # a hollow inside: its walls are between two pieces
        return [np.arange(len(F))]
    return pieces


# ---------------------------------------------------------------------------------------------- the file
def save_print(bodies, path, scale: float) -> Path:
    """STL or 3MF in millimetres at 1:*scale*, the middle of the bed at 0, 0 and the lowest point at 0."""
    from . import export as exp

    path = Path(path)
    if path.suffix.lower() not in (".stl", ".3mf"):
        raise ValueError("Save it as an .stl or .3mf file.")
    if not bodies:
        raise ValueError("Select a building or a model first.")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("The print scale must be more than 0.")
    P = np.vstack([b.V[np.unique(b.F)] for b in bodies])
    lo, hi = P.min(axis=0), P.max(axis=0)
    at = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    objs = []
    for b in bodies:
        F = b.F[:, ::-1] if mesh_volume(b.V, b.F) < 0 else b.F
        used, inv = np.unique(F, return_inverse=True)
        V, F = _joined_corners((b.V[used] - at) * 1000.0 / scale, inv.reshape(-1, 3))
        objs.append(exp.SceneObject(name=b.name, vertices=V, faces=F))
    exp.export_mesh(objs, path)
    if path.suffix.lower() == ".3mf":
        _say_millimetres(path)
    return path


def _joined_corners(V, F) -> tuple:
    """Corners in the same place are one (a slicer reads a 3MF's shape by its corner numbers); specks go."""
    _u, first, inv = np.unique(np.round(V, 5), axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F


def _say_millimetres(path: Path) -> None:
    """The exporter writes 3MF in metres: these numbers are millimetres, so the file says so."""
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    name = "3D/3dmodel.model"
    if files[name].count(b'unit="meter"') != 1:
        raise ValueError("The 3MF file could not be written in millimetres.")
    files[name] = files[name].replace(b'unit="meter"', b'unit="millimeter"', 1)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in files.items():
            z.writestr(n, data)
