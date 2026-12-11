"""Ground (a triangle mesh) from surveyed points or from a height map (GeoTIFF or ESRI ASCII grid).

Pure: no Qt. Every (V, F) here is in the file's own coordinates (float64 V, int64 F, faces turned up); the UI
shifts it to the design's coordinates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..sandbox import _up

BUDGETS = {"low": 500_000, "balanced": 1_000_000, "high": 2_000_000}
BLOCK = 64  # cells per side of a thinning block (grows for very big maps so the coarsest still fits)
_NODATA_TAG = 42113  # GDAL_NODATA (ASCII)
_HEIGHT_MODES = ("F", "I", "I;16", "I;16L", "I;16B", "I;16S", "I;16N")


@dataclass
class Dem:
    """A height map: heights (rows, cols) float32 with NaN where there is no data; *transform* is
    (x0, dx, y0, dy): cell (r, c)'s centre is at (x0 + c*dx, y0 + r*dy); *epsg* when the file names one."""

    z: np.ndarray
    transform: tuple[float, float, float, float]
    epsg: int | None = None


# ---------------------------------------------------------------------------------------------- points
def ground_from_points(xyz, max_edge=None):
    """(V, F): Delaunay triangles over the points' X, Y; triangles with a side (in plan) longer than *max_edge* are
    dropped (gaps and the outside of a concave site)."""
    from scipy.spatial import Delaunay

    V = np.asarray(xyz, np.float64).reshape(-1, 3)
    if len(V) < 3:
        return V, np.zeros((0, 3), np.int64)
    xy = V[:, :2]
    try:
        F = Delaunay(xy - xy.mean(axis=0)).simplices.astype(np.int64)
    except Exception:  # all in a line, or too few distinct points
        return V, np.zeros((0, 3), np.int64)
    if max_edge is not None and len(F):
        lim = float(max_edge) ** 2
        a, b, c = xy[F[:, 0]], xy[F[:, 1]], xy[F[:, 2]]
        longest = np.maximum.reduce([((a - b) ** 2).sum(1), ((b - c) ** 2).sum(1), ((c - a) ** 2).sum(1)])
        F = F[longest <= lim]
    return V, _up(V, F)


# ---------------------------------------------------------------------------------------------- reading
def is_height_map(path) -> bool:
    """True for an ESRI ASCII grid, or an image with one band of float or 16-bit (or 32-bit integer) samples."""
    path = Path(path)
    if path.suffix.lower() == ".asc":
        return True
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            return im.mode in _HEIGHT_MODES
    except Exception:
        return False


def read_dem(path) -> Dem:
    path = Path(path)
    if path.suffix.lower() == ".asc":
        return _read_asc(path)
    return _read_tiff(path)


def _read_tiff(path: Path) -> Dem:
    from PIL import Image

    from ..photo_ground import read_geotiff

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        if im.mode not in _HEIGHT_MODES:
            raise ValueError(f"{path.name} is not a height map (it has {im.mode} pixels).")
        tags = getattr(im, "tag_v2", None)
        nodata = tags.get(_NODATA_TAG) if tags is not None else None
        z = np.asarray(im)
        if z.dtype != np.float32:
            z = z.astype(np.float32)
        elif not z.flags.writeable:
            z = z.copy()
    if nodata is not None:
        try:
            nd = float(str(nodata).strip().strip("\x00"))
            if math.isnan(nd):
                pass
            else:
                z[z == np.float32(nd)] = np.nan
        except ValueError:
            pass
    wf, epsg = read_geotiff(path)
    if wf is None:
        from ..photo_ground import photo_place

        place = photo_place(path)
        wf, epsg = place.wf, place.epsg
    if wf is None:
        transform = (0.0, 1.0, float(z.shape[0] - 1), -1.0)  # no place: one unit per cell, north up
    else:
        a, _d, _b, e, c, f = (float(v) for v in wf)  # rotation terms are not kept (north-up maps only)
        transform = (c, a, f, e)
    return Dem(z=z, transform=transform, epsg=epsg)


def _read_asc(path: Path) -> Dem:
    head: dict[str, float] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        line = fh.readline()
        first = None
        while line:
            parts = line.split()
            if parts and parts[0][:1].isalpha():
                if len(parts) >= 2:
                    head[parts[0].lower()] = float(parts[1])
                line = fh.readline()
                continue
            first = line
            break
        ncols, nrows = int(head["ncols"]), int(head["nrows"])
        cs = float(head["cellsize"])
        z = np.empty(nrows * ncols, np.float32)
        n = 0
        line = first
        while line is not None and n < z.size:
            vals = np.array(line.split(), np.float32)
            k = min(len(vals), z.size - n)
            z[n:n + k] = vals[:k]
            n += k
            line = fh.readline() or None
    if n < z.size:
        raise ValueError(f"{path.name} has fewer heights than its header says.")
    z = z.reshape(nrows, ncols)
    if "nodata_value" in head:
        z[z == np.float32(head["nodata_value"])] = np.nan
    if "xllcenter" in head:
        x0 = head["xllcenter"]
    else:
        x0 = head["xllcorner"] + cs / 2
    if "yllcenter" in head:
        y_bottom = head["yllcenter"]
    else:
        y_bottom = head["yllcorner"] + cs / 2
    epsg = None
    from ..geodetect import epsg_from_text

    for side in (path.with_suffix(".prj"), path.with_name(path.name + ".prj")):
        try:
            if side.is_file():
                epsg = epsg_from_text(side.read_text(encoding="utf-8", errors="replace")[:100_000])
        except Exception:
            epsg = None
        if epsg:
            break
    return Dem(z=z, transform=(x0, cs, y_bottom + (nrows - 1) * cs, -cs), epsg=epsg or None)


# ---------------------------------------------------------------------------------------------- thinning
def budget_for_level(level) -> int:
    """Triangles a height map may make at a graphics level ("auto" or None: the level Automatic chose, else
    balanced)."""
    level = str(level or "auto").lower()
    if level not in BUDGETS:
        level = "balanced"
        try:
            from ..ui import graphics

            p = getattr(graphics, "_current", None)
            if p is not None and p.level in BUDGETS:
                level = p.level
        except Exception:
            pass
    return BUDGETS[level]


def _nodes(a: int, b: int, s: int) -> np.ndarray:
    """Node indices from a to b (both kept) every s."""
    return np.append(np.arange(a, b, s), b)


def _count(h: np.ndarray, w: np.ndarray, s: np.ndarray) -> int:
    return int((2 * -(-h // s) * -(-w // s)).sum())


def dem_ground(dem: Dem, budget_triangles: int, centre_xy=None):
    """(V, F): the height map as triangles, at most about *budget_triangles*. The map is cut into square blocks;
    each keeps every 1st, 2nd, 4th... node, finest near *centre_xy* (the map's middle when None). Along a seam
    between blocks of different steps the finer block uses the coarser one's nodes, so there are no cracks. Cells with
    a no-data corner are left out."""
    z = np.asarray(dem.z)
    rows, cols = z.shape
    x0, dx, y0, dy = (float(v) for v in dem.transform)
    if rows < 2 or cols < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    budget = max(2, int(budget_triangles))
    cells_r, cells_c = rows - 1, cols - 1

    B = BLOCK
    while math.ceil(cells_r / B) * math.ceil(cells_c / B) * 2 > budget // 2 and B < 1 << 16:
        B *= 2
    nbr, nbc = math.ceil(cells_r / B), math.ceil(cells_c / B)
    br0 = np.arange(nbr) * B
    bc0 = np.arange(nbc) * B
    br1 = np.minimum(br0 + B, cells_r)
    bc1 = np.minimum(bc0 + B, cells_c)
    R0, C0 = np.meshgrid(br0, bc0, indexing="ij")
    R1, C1 = np.meshgrid(br1, bc1, indexing="ij")
    H, W = R1 - R0, C1 - C0

    if centre_xy is None:
        cr, cc = cells_r / 2, cells_c / 2
    else:
        cc = (float(centre_xy[0]) - x0) / dx if dx else cells_c / 2
        cr = (float(centre_xy[1]) - y0) / dy if dy else cells_r / 2
    dist = np.hypot(np.maximum(0, np.maximum(R0 - cr, cr - R1)), np.maximum(0, np.maximum(C0 - cc, cc - C1)))
    kmax = int(math.log2(B))

    def steps(r: float) -> np.ndarray:
        k = np.floor(np.log2(1.0 + dist / r)).astype(np.int64)
        return (1 << np.clip(k, 0, kmax)).astype(np.int64)

    ones = np.ones_like(H)
    if _count(H, W, ones) <= budget:
        S = ones
    else:
        lo, hi = 1e-6, float(max(rows, cols)) * 4  # steps(lo) is all coarsest; steps(hi) near all finest
        if _count(H, W, steps(hi)) <= budget:
            lo = hi
        for _ in range(50):
            mid = math.sqrt(lo * hi)
            if _count(H, W, steps(mid)) <= budget:
                lo = mid
            else:
                hi = mid
        S = steps(lo)

    flat = z.reshape(-1)
    tris = []
    for i in range(nbr):
        for j in range(nbc):
            s = int(S[i, j])
            rr = _nodes(int(R0[i, j]), int(R1[i, j]), s)
            cs = _nodes(int(C0[i, j]), int(C1[i, j]), s)
            ids = rr[:, None] * cols + cs[None, :]
            a, b, c, d = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()
            ok = ~(np.isnan(flat[a]) | np.isnan(flat[b]) | np.isnan(flat[c]) | np.isnan(flat[d]))
            if not ok.any():
                continue
            a, b, c, d = a[ok], b[ok], c[ok], d[ok]
            tris.append(np.column_stack([a, b, c, a, c, d]).reshape(-1, 3))
    if not tris:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    F = np.concatenate(tris)
    del tris

    # seams: nodes only the finer block has are moved onto the nearest node of the coarser one
    src, dst = [], []

    def seam(a0: int, a1: int, s1: int, s2: int, fixed: int, along_rows: bool):
        if s1 == s2:
            return
        fine = _nodes(a0, a1, min(s1, s2))
        coarse = _nodes(a0, a1, max(s1, s2))
        k = np.clip(np.searchsorted(coarse, fine), 1, len(coarse) - 1)
        lo_, hi_ = coarse[k - 1], coarse[k]
        near = np.where(fine - lo_ <= hi_ - fine, lo_, hi_)
        move = near != fine
        if along_rows:  # a vertical seam at column *fixed*
            src.append(fine[move] * cols + fixed)
            dst.append(near[move] * cols + fixed)
        else:  # a horizontal seam at row *fixed*
            src.append(fixed * cols + fine[move])
            dst.append(fixed * cols + near[move])

    for i in range(nbr):
        for j in range(nbc):
            if j + 1 < nbc:
                seam(int(R0[i, j]), int(R1[i, j]), int(S[i, j]), int(S[i, j + 1]), int(C1[i, j]), True)
            if i + 1 < nbr:
                seam(int(C0[i, j]), int(C1[i, j]), int(S[i, j]), int(S[i + 1, j]), int(R1[i, j]), False)
    if src:
        src_a, dst_a = np.concatenate(src), np.concatenate(dst)
        order = np.argsort(src_a)
        src_a, dst_a = src_a[order], dst_a[order]
        if len(src_a):
            Ff = F.reshape(-1)
            pos = np.clip(np.searchsorted(src_a, Ff), 0, len(src_a) - 1)
            hit = src_a[pos] == Ff
            Ff[hit] = dst_a[pos[hit]]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        F = F[~np.isnan(flat[F]).any(axis=1)]

    used, inv = np.unique(F, return_inverse=True)
    F = inv.reshape(-1, 3).astype(np.int64)
    r, c = np.divmod(used, cols)
    V = np.column_stack([x0 + c * dx, y0 + r * dy, flat[used].astype(np.float64)])
    return V, _up(V, F)
