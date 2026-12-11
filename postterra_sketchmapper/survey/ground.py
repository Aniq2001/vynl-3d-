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
_ASC_KEYS = {"ncols", "nrows", "xllcorner", "xllcenter", "yllcorner", "yllcenter", "cellsize", "dx", "dy",
             "nodata_value"}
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

    from ..photo_ground import photo_place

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
    place = photo_place(path)  # the same rules as a photo: a world file beside it wins, EPSG checked by pyproj
    if place.wf is None:
        transform = (0.0, 1.0, float(z.shape[0] - 1), -1.0)  # no place: one unit per cell, north up
    else:
        a, d, b, e, c, f = (float(v) for v in place.wf)
        if d or b:
            raise ValueError(f"{path.name} is turned (not north up); only north-up height maps can be read.")
        transform = (c, a, f, e)
    return Dem(z=z, transform=transform, epsg=place.epsg)


def _read_asc(path: Path) -> Dem:
    head: dict[str, float] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        line = fh.readline()
        first = None
        while line:
            parts = line.split()
            if parts and parts[0].lower() in _ASC_KEYS:
                if len(parts) >= 2:
                    head[parts[0].lower()] = float(parts[1])
                line = fh.readline()
                continue
            if not parts:
                line = fh.readline()
                continue
            first = line
            break
        missing = [k for k in ("ncols", "nrows") if k not in head]
        if "cellsize" not in head and "dx" not in head:
            missing.append("cellsize")
        if missing or ("xllcorner" not in head and "xllcenter" not in head) \
                or ("yllcorner" not in head and "yllcenter" not in head):
            raise ValueError(f"{path.name} is not a usable ESRI ASCII grid (its header lacks "
                             f"{', '.join(missing) or 'the lower-left corner'}).")
        ncols, nrows = int(head["ncols"]), int(head["nrows"])
        cs = float(head.get("cellsize", head.get("dx", 0.0)))
        cs_y = float(head.get("cellsize", head.get("dy", cs)))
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
        y_bottom = head["yllcorner"] + cs_y / 2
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
    return Dem(z=z, transform=(x0, cs, y_bottom + (nrows - 1) * cs_y, -cs_y), epsg=epsg or None)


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
    between blocks of different steps the finer block uses the coarser one's nodes, so there are no cracks. No-data is never
    covered: blocks holding some keep every cell (budget allowing), and any cell whose footprint holds no-data is left
    out."""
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

    ax, ay = abs(dx) or 1.0, abs(dy) or 1.0  # distances in metres (cells need not be square)
    if centre_xy is None:
        cr, cc = cells_r / 2, cells_c / 2
    else:
        cc = (float(centre_xy[0]) - x0) / dx if dx else cells_c / 2
        cr = (float(centre_xy[1]) - y0) / dy if dy else cells_r / 2
    dist = np.hypot(ay * np.maximum(0, np.maximum(R0 - cr, cr - R1)),
                    ax * np.maximum(0, np.maximum(C0 - cc, cc - C1)))
    kmax = int(math.log2(B))

    # blocks holding no-data keep every cell, so only the no-data cells themselves drop out (when the budget allows)
    nan = np.isnan(z)
    has_nan = np.zeros(H.shape, bool)
    if nan.any():
        for i in range(nbr):
            for j in range(nbc):
                has_nan[i, j] = nan[R0[i, j]:R1[i, j] + 1, C0[i, j]:C1[i, j] + 1].any()
    force = has_nan.copy()

    def steps(r: float, kmin: int = 0) -> np.ndarray:
        k = np.floor(np.log2(1.0 + dist / r)).astype(np.int64)
        s = (1 << np.clip(k, kmin, kmax)).astype(np.int64)
        s[force] = 1
        return s

    if force.any() and _count(H, W, steps(1e-9, kmax)) > budget:
        force[:] = False  # too much no-data to keep it all fine: thin it too (no-data is still never covered)
    scale = max(rows * ay, cols * ax) * 4
    if _count(H, W, steps(scale * 1e6)) <= budget:
        S = steps(scale * 1e6)
    else:
        for kmin in range(kmax + 1):  # the centre blocks stay finest unless that alone breaks the budget
            lo, hi = scale * 1e-12, scale * 1e6
            if _count(H, W, steps(lo, kmin)) <= budget:
                break
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            if _count(H, W, steps(mid, kmin)) <= budget:
                lo = mid
            else:
                hi = mid
        S = steps(lo, kmin)

    flat = z.reshape(-1)
    tris = []
    for i in range(nbr):
        for j in range(nbc):
            s = int(S[i, j])
            r0, r1, c0, c1 = int(R0[i, j]), int(R1[i, j]), int(C0[i, j]), int(C1[i, j])
            rr = _nodes(r0, r1, s)
            cs = _nodes(c0, c1, s)
            ids = rr[:, None] * cols + cs[None, :]
            a, b, c, d = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()
            if has_nan[i, j]:  # leave out every cell whose footprint (not just its corners) holds no-data
                P = np.zeros((r1 - r0 + 2, c1 - c0 + 2), np.int32)
                P[1:, 1:] = nan[r0:r1 + 1, c0:c1 + 1].cumsum(0).cumsum(1)
                ra, rb, ca, cb = rr[:-1] - r0, rr[1:] - r0 + 1, cs[:-1] - c0, cs[1:] - c0 + 1
                cnt = (P[rb][:, cb] - P[ra][:, cb] - P[rb][:, ca] + P[ra][:, ca]).ravel()
                ok = cnt == 0
                if not ok.any():
                    continue
                a, b, c, d = a[ok], b[ok], c[ok], d[ok]
            tris.append(np.column_stack([a, b, c, a, c, d]).reshape(-1, 3))
    if not tris:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    F = np.concatenate(tris)
    del tris

    # seams: nodes only the finer block has are moved onto the nearest node of the coarser one (no cracks). That
    # reshapes the finer block's strip of cells along the seam, so within a coarse span whose strip (or seam) holds
    # no-data nothing is moved: the triangles there could otherwise be stretched over no-data.
    src, dst = [], []

    def seam(a0: int, a1: int, s1: int, s2: int, fixed: int, before: int, after: int, along_rows: bool):
        """A seam at *fixed* between a block from *before* to *fixed* (step s1) and one from *fixed* to *after*
        (step s2), running a0..a1."""
        if s1 == s2:
            return
        sf = min(s1, s2)
        fine = _nodes(a0, a1, sf)
        coarse = _nodes(a0, a1, max(s1, s2))
        k = np.clip(np.searchsorted(coarse, fine), 1, len(coarse) - 1)
        lo_, hi_ = coarse[k - 1], coarse[k]
        near = np.where(fine - lo_ <= hi_ - fine, lo_, hi_)
        move = near != fine
        if s1 < s2:  # the finer block is before the seam: its last strip of cells
            b0, b1 = int(_nodes(before, fixed, s1)[-2]), fixed
        else:
            b0, b1 = fixed, int(_nodes(fixed, after, s2)[1])
        strip = nan[a0:a1 + 1, b0:b1 + 1] if along_rows else nan[b0:b1 + 1, a0:a1 + 1].T
        line = strip.any(axis=1)
        if line.any():
            cum = np.concatenate([[0], np.cumsum(line)])
            move &= (cum[hi_ - a0 + 1] - cum[lo_ - a0]) == 0
        if along_rows:  # a vertical seam at column *fixed*
            src.append(fine[move] * cols + fixed)
            dst.append(near[move] * cols + fixed)
        else:  # a horizontal seam at row *fixed*
            src.append(fixed * cols + fine[move])
            dst.append(fixed * cols + near[move])

    for i in range(nbr):
        for j in range(nbc):
            if j + 1 < nbc:
                seam(int(R0[i, j]), int(R1[i, j]), int(S[i, j]), int(S[i, j + 1]), int(C1[i, j]),
                     int(C0[i, j]), int(C1[i, j + 1]), True)
            if i + 1 < nbr:
                seam(int(C0[i, j]), int(C1[i, j]), int(S[i, j]), int(S[i + 1, j]), int(R1[i, j]),
                     int(R0[i, j]), int(R1[i + 1, j]), False)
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
