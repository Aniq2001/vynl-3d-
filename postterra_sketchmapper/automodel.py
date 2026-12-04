"""One click from a scan to a 3D model, without AI: fixed rules and measurements, the same result every time.

1. Settings from the scan itself: the point spacing sets the raster cell, gap filling and outline simplification.
2. Building outlines (outlines.outlines_from_points with those settings).
3. Roofs, split by the planes found in the scan (not by height): every part of the roof goes to the plane it
   lies on, the parts are outlined and simplified together, and where two sloping parts meet the line between
   them is moved to where their planes cross. One building model comes out of it, with ridges, hips, valleys,
   flat terraces and, where neighbouring parts stand at different heights (a tower on a podium), a wall between.
4. Colours: each roof gets a picture of its scan points seen from above, the walls the colour of their points.
5. Ground and trees: the terrain as a coloured surface, and a simple tree at every treetop in the vegetation.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import MultiPolygon, Polygon

from .loaders import MeshPart
from .outlines import Building, OutlineParams, building_candidates, ndimage, outlines_from_points, scan_ground
from .solid import Solid

PLANE_DIST = 0.15  # a roof point within this of a plane belongs to it (m)
FLAT_DEG = 3.0  # planes flatter than this (degrees) are made level: flat roofs and terraces
MIN_FACET = 2.0  # m²: smaller roof parts join their neighbours
SNAP_CELLS = 2.5  # sloping parts whose planes cross within this many cells of a shared corner meet exactly there
VEG_CLASSES = (3, 4, 5)


@dataclass
class AutoResult:
    buildings: list
    params: OutlineParams
    roof_images: dict = field(default_factory=dict)  # building id -> (image, tile_w, tile_h)
    wall_colours: dict = field(default_factory=dict)  # building id -> (r, g, b)
    terrain: MeshPart | None = None
    trees: list = field(default_factory=list)  # MeshParts (trunks, crowns)
    report: dict = field(default_factory=dict)


# =========================================================================== 1. settings
def point_spacing(xy: np.ndarray) -> float:
    """Typical distance between neighbouring points seen from above (m)."""
    xy = np.asarray(xy, float)[:, :2]
    if len(xy) < 10:
        return 1.0
    if len(xy) > 2_000_000:
        xy = xy[np.random.default_rng(0).choice(len(xy), 2_000_000, replace=False)]
        thin = len(xy) / 2_000_000
    else:
        thin = 1.0
    cells = np.floor(xy - xy.min(0)).astype(np.int64)
    _, counts = np.unique(cells[:, 0] * 10_000_000 + cells[:, 1], return_counts=True)
    density = float(np.median(counts)) / thin  # points per m² where there are points
    return float(1.0 / math.sqrt(max(density, 1e-6)))


def auto_params(pc) -> OutlineParams:
    """Outline settings that suit this scan's point spacing."""
    s = point_spacing(pc.points)
    cell = float(np.clip(round(2.0 * s / 0.05) * 0.05, 0.25, 2.0))
    return OutlineParams(cell_size=cell, gap_fill=max(1.0, 3.0 * cell), simplify=max(0.3, 0.8 * cell),
                         min_area=max(20.0, 30.0 * cell * cell), ground_cell=max(1.0, 2.0 * cell))


# =========================================================================== 4. roof planes
def fit_planes(points: np.ndarray, dist: float = PLANE_DIST, max_planes: int = 6, seed: int = 0,
               min_share: float = 0.06, min_points: int = 25) -> list:
    """Planes z = a·x + b·y + c found in *points* (RANSAC, largest first); steep ones (walls) are skipped. A plane
    needs at least *min_points* points and *min_share* of them all."""
    P = np.asarray(points, float)
    rng = np.random.default_rng(seed)
    if len(P) > 6000:
        P = P[rng.choice(len(P), 6000, replace=False)]
    n_all = len(P)
    min_pts = max(min_points, int(min_share * n_all))
    remaining = np.arange(n_all)
    planes = []
    while len(planes) < max_planes and len(remaining) >= min_pts:
        Q = P[remaining]
        idx = rng.integers(0, len(Q), size=(400, 3))
        if len(Q) > 40:  # half the tries take three points close together: small roof faces get found too
            from scipy.spatial import cKDTree

            k_nb = 30
            _, nb = cKDTree(Q[:, :2]).query(Q[idx[200:, 0], :2], k=k_nb)
            pick = rng.integers(1, k_nb, size=(200, 2))
            idx[200:, 1] = nb[np.arange(200), pick[:, 0]]
            idx[200:, 2] = nb[np.arange(200), pick[:, 1]]
        a, b, c = Q[idx[:, 0]], Q[idx[:, 1]], Q[idx[:, 2]]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n, axis=1)
        ok = length > 1e-9
        n[ok] /= length[ok, None]
        n *= np.where(n[:, 2] < 0, -1.0, 1.0)[:, None]
        ok &= n[:, 2] > 0.3
        d = np.abs(Q @ n.T - np.einsum("ij,ij->i", a, n))
        counts = np.where(ok, (d < dist).sum(0), 0)
        k = int(np.argmax(counts))
        if counts[k] < min_pts:
            break
        inl = d[:, k] < dist
        abc = None
        for _ in range(3):  # least squares on the inliers, then the inliers of that plane
            A = np.column_stack([Q[inl, 0], Q[inl, 1], np.ones(inl.sum())])
            abc = np.linalg.lstsq(A, Q[inl, 2], rcond=None)[0]
            cos = 1.0 / math.sqrt(1.0 + abc[0] ** 2 + abc[1] ** 2)
            res = np.abs(Q[:, 2] - (Q[:, 0] * abc[0] + Q[:, 1] * abc[1] + abc[2])) * cos
            inl = res < dist
            if inl.sum() < 3:
                break
        if inl.sum() < min_pts:
            break
        if not any(_same_plane(abc, q, Q[inl]) for q in planes):
            planes.append(abc)
        remaining = remaining[~inl]
    return planes


def _same_plane(p, q, pts) -> bool:
    zp = pts[:, 0] * p[0] + pts[:, 1] * p[1] + p[2]
    zq = pts[:, 0] * q[0] + pts[:, 1] * q[1] + q[2]
    return float(np.median(np.abs(zp - zq))) < 0.2


def slope_deg(abc) -> float:
    return math.degrees(math.atan(math.hypot(abc[0], abc[1])))


def _plane_res(P, planes) -> np.ndarray:
    """Distance (m, square to the plane) from each point to each plane: shape (points, planes)."""
    A = np.asarray(planes, float).reshape(-1, 3)
    z = P[:, :1] * A[:, 0] + P[:, 1:2] * A[:, 1] + A[:, 2]
    return np.abs(P[:, 2:3] - z) / np.sqrt(1.0 + A[:, 0] ** 2 + A[:, 1] ** 2)


def _fit_plane(P, dist: float = PLANE_DIST, start=None) -> np.ndarray:
    """Least-squares plane z = a·x + b·y + c through the points of *P* that lie on it (within 2·*dist*), starting
    from the plane *start* when given (else from all the points). Planes flatter than FLAT_DEG are made level, at
    the height of their points."""
    P = P[~np.isnan(P[:, 2])]
    if start is not None:
        abc = np.asarray(start, float)
        use = _plane_res(P, [abc])[:, 0] < 2 * dist
    else:
        abc = np.array([0.0, 0.0, float(np.median(P[:, 2]))]) if len(P) else np.zeros(3)
        use = np.ones(len(P), bool)
    for _ in range(3):
        if use.sum() < 3:
            break
        A = np.column_stack([P[use, 0], P[use, 1], np.ones(use.sum())])
        abc = np.linalg.lstsq(A, P[use, 2], rcond=None)[0]
        res = _plane_res(P, [abc])[:, 0]
        use = res < 2 * dist
        if use.sum() < 0.5 * len(P) and start is None:
            use = res <= np.median(res)
    if slope_deg(abc) < FLAT_DEG:
        on = P[use, 2] if use.any() else P[:, 2]
        abc = np.array([0.0, 0.0, float(np.median(on)) if len(on) else float(abc[2])])
    return abc


def _fill_nearest(lab: np.ndarray) -> np.ndarray:
    """Every 0 cell takes the label of the nearest labelled cell."""
    empty = lab == 0
    if empty.any() and not empty.all():
        _, (ri, ci) = ndimage.distance_transform_edt(empty, return_indices=True)
        lab = lab[ri, ci]
    return lab


def _neighbour_pairs(lab: np.ndarray) -> list:
    """(i, j), i < j, for every two labels that touch side by side."""
    pairs = []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        d = a != b
        pairs.append(np.column_stack([np.minimum(a[d], b[d]), np.maximum(a[d], b[d])]))
    both = np.vstack(pairs)
    return [tuple(map(int, p)) for p in np.unique(both, axis=0)] if len(both) else []


def _merge_alike(lab, abc, XYZ, dist):
    """Join touching pieces when one plane fits each one's points about as well as its own plane does (85 % as many
    points on it): one roof face split in two, or two flat parts at nearly the same height. Returns
    (labels renumbered 1..n, planes with [0] unused)."""
    abc = list(abc)
    changed = True
    while changed:
        changed = False
        gone = set()
        for i, j in _neighbour_pairs(lab):
            if not i or not j or i in gone or j in gone:
                continue
            mi, mj = lab == i, lab == j
            Pi, Pj = XYZ[mi], XYZ[mj]
            Pi, Pj = Pi[~np.isnan(Pi[:, 2])], Pj[~np.isnan(Pj[:, 2])]
            if len(Pi) and len(Pj):
                q = _fit_plane(np.vstack([Pi, Pj]), dist, start=abc[i] if len(Pi) >= len(Pj) else abc[j])
                # each piece keeps (nearly) all its points on the joined plane: a small lower roof is not swallowed
                # by the big one beside it just because the big one has most of the points
                if any((_plane_res(Pk, [q]) < 2 * dist).sum() < 0.85 * (_plane_res(Pk, [abc[k]]) < 2 * dist).sum()
                       for Pk, k in ((Pi, i), (Pj, j))):
                    continue
            else:
                q = abc[i] if len(Pi) else abc[j]
            lab = np.where(mj, i, lab)
            abc[i] = q
            gone.add(j)
            changed = True
    ids = [int(i) for i in np.unique(lab) if i]
    lut = np.zeros(max(ids) + 1 if ids else 1, np.int64)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[lab], [None] + [np.asarray(abc[i], float) for i in ids]


def _majority(lab: np.ndarray, n: int, passes: int = 2) -> np.ndarray:
    """Smooth ragged edges: a cell takes the label most of its 3×3 neighbourhood has, when that beats its own."""
    for _ in range(passes):
        counts = np.stack([ndimage.uniform_filter((lab == i).astype(np.float32), 3, mode="nearest")
                           for i in range(1, n + 1)])
        own = np.take_along_axis(counts, (lab - 1)[None], 0)[0]
        lab = np.where(counts.max(0) > own + 1e-6, counts.argmax(0) + 1, lab)
    return lab


def _drop_small(lab: np.ndarray, min_cells: int, inside: np.ndarray) -> np.ndarray:
    """Pieces with fewer than *min_cells* cells on the footprint go to their neighbours."""
    out = lab.copy()
    for i in np.unique(lab):
        comp, n = ndimage.label(lab == i)
        small = np.bincount(comp[inside], minlength=n + 1) < min_cells
        small[0] = False
        out[small[comp]] = 0
    return lab if not out.any() else _fill_nearest(out)


def _label_polygons(lab: np.ndarray) -> tuple:
    """The exact outlines of each label's cells, in cell units (cell (row r, column c) is the square
    [c, c+1] × [r, r+1]), as a polygon coverage: ([polygons], [labels]). Every grid point along an edge is a
    vertex, so neighbours share their edges vertex for vertex."""
    ny, nx = lab.shape
    boxes = {}
    for r in range(ny):
        row = lab[r]
        cut = np.flatnonzero(row[1:] != row[:-1]) + 1
        for a, b in zip(np.r_[0, cut].tolist(), np.r_[cut, nx].tolist()):
            boxes.setdefault(int(row[a]), []).append((a, r, b, r + 1))
    polys, ids = [], []
    for i, bx in sorted(boxes.items()):
        bx = np.array(bx, float)
        merged = shapely.union_all(shapely.box(bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]))
        for g in shapely.get_parts(merged):
            if isinstance(g, Polygon) and g.area > 0:
                polys.append(shapely.transform(shapely.segmentize(g, 1.0), np.round))
                ids.append(i)
    return polys, ids


def _snap_meeting_corners(polys, ids, planes, reach: float, near) -> list:
    """Where two neighbouring roof pieces meet along the line their planes cross (most of the corners they share,
    on and near the footprint, are within *reach* of it), move their shared corners onto that line, or onto the
    point where three or more such planes meet: ridges, hips and valleys come out straight and at one height on
    both sides. Neighbours whose planes don't cross near their edge (a flat roof beside a taller one) keep it:
    a step. *near(xy)* says which corners count (an (n, 2) array → booleans)."""
    where = {}
    for g, i in zip(polys, ids):
        for ring in [g.exterior, *g.interiors]:
            for xy in map(tuple, np.asarray(ring.coords)[:-1, :2].tolist()):
                where.setdefault(xy, set()).add(i)
    keys = [k for k, here in where.items() if len(here) >= 2]
    if not keys:
        return polys
    is_near = dict(zip(keys, near(np.asarray(keys, float))))
    shared = {}
    for xy, ok in is_near.items():
        if ok:
            for pair in itertools.combinations(sorted(where[xy]), 2):
                shared.setdefault(pair, []).append(xy)
    lines = {}
    for (i, j), xys in shared.items():
        d = np.asarray(planes[i], float) - np.asarray(planes[j], float)
        g = math.hypot(d[0], d[1])
        if g > 0.05:
            r = d / g  # the line a·x + b·y + c = 0 as a signed distance
            if float(np.median(np.abs(np.asarray(xys) @ r[:2] + r[2]))) <= reach:
                lines[(i, j)] = r
    moved = {}
    for x, y in keys:
        rows = [lines[pair] for pair in itertools.combinations(sorted(where[(x, y)]), 2) if pair in lines]
        if not rows:
            continue
        R = np.array(rows)
        # out past the footprint a corner may go any distance: it only sets where the line crosses the outline
        limit = 2 * reach if is_near[(x, y)] else np.inf
        p = None
        if len(R) > 1 and np.linalg.matrix_rank(R[:, :2], tol=0.2) == 2:  # three or more planes: their point
            sol = np.linalg.lstsq(R[:, :2], -R[:, 2], rcond=None)[0]
            if math.hypot(sol[0] - x, sol[1] - y) <= min(limit, 2 * reach):
                p = (float(sol[0]), float(sol[1]))
        if p is None:  # onto the nearest line
            r = R[int(np.argmin(np.abs(R[:, 0] * x + R[:, 1] * y + R[:, 2])))]
            t = r[0] * x + r[1] * y + r[2]
            if abs(t) <= limit:
                p = (x - t * r[0], y - t * r[1])
        if p is not None:
            moved[(x, y)] = p
    out = []
    for g in polys:
        rings = [[moved.get(xy, xy) for xy in map(tuple, np.asarray(r.coords)[:, :2].tolist())]
                 for r in [g.exterior, *g.interiors]]
        out.append(shapely.make_valid(Polygon(rings[0], rings[1:])))
    return out


def _claim_loose_cells(pieces, abc, have, XYZ, min_cells: int, dist: float = PLANE_DIST, fit: float = 0.6):
    """Cells on no plane: each goes to its nearest piece when that piece's plane passes within *fit* of its point
    (the roof carries on under a little clutter). Where the nearest roof would be wrong there, the cells that lie
    together in big enough patches become parts of their own: on a plane when one fits them, else flat at their
    own height (balustrades, plant rooms, roofs too rough for a plane). Changes *pieces* and *abc* in place."""
    loose = have & (pieces == 0)
    if not loose.any():
        return
    _, (ri, ci) = ndimage.distance_transform_edt(pieces == 0, return_indices=True)
    li, lj = np.nonzero(loose)
    k = pieces[ri[li, lj], ci[li, lj]]
    A = np.array([np.zeros(3)] + [np.asarray(q, float) for q in abc[1:]])
    P = XYZ[li, lj]
    ok = np.abs(P[:, 2] - (A[k, 0] * P[:, 0] + A[k, 1] * P[:, 1] + A[k, 2])) < fit
    pieces[li[ok], lj[ok]] = k[ok]
    rough = np.zeros_like(loose)
    rough[li[~ok], lj[~ok]] = True
    lab, _n = ndimage.label(rough)
    sizes = np.bincount(lab.ravel())
    for r in np.flatnonzero(sizes >= min_cells):
        if r:
            m = lab == r
            Pm = XYZ[m]
            q = _fit_plane(Pm, dist)
            if (_plane_res(Pm, [q])[:, 0] < 2 * dist).mean() < 0.6:
                q = np.array([0.0, 0.0, float(np.median(Pm[:, 2]))])
            pieces[m] = len(abc)
            abc.append(q)


def _roof_kind(n_flat: int, n_sloped: int) -> str:
    if not n_sloped:
        return "flat" if n_flat <= 1 else "stepped"
    if n_flat:
        return "mixed"
    return {1: "shed", 2: "gable", 3: "hip", 4: "hip"}.get(n_sloped, "complex")


def _main_direction(poly: Polygon) -> float:
    """The angle (radians) of the footprint's main wall direction: the one most of its outline runs along or at
    right angles to."""
    xy = np.asarray(poly.exterior.coords)[:, :2]
    d = np.diff(xy, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    if len(length) == 0 or length.sum() <= 0:
        return 0.0
    ang = np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi / 2)
    diff = np.abs((ang[:, None] - ang[None, :] + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    close = diff < np.radians(5.0)
    k = int(np.argmax((length[None, :] * close).sum(1)))
    off = (ang[close[k]] - ang[k] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(ang[k] + np.average(off, weights=length[close[k]]))


class _Frame:
    """World x, y ↔ a frame turned to a footprint's main direction, about the footprint's centre."""

    def __init__(self, footprint: Polygon):
        angle = _main_direction(footprint)
        self.c, self.s = math.cos(angle), math.sin(angle)
        x0, y0, x1, y1 = footprint.bounds
        self.cx, self.cy = (x0 + x1) / 2, (y0 + y1) / 2

    def to(self, xy):
        xy = np.asarray(xy, float)
        dx, dy = xy[:, 0] - self.cx, xy[:, 1] - self.cy
        return np.column_stack([self.c * dx + self.s * dy, -self.s * dx + self.c * dy])

    def back(self, xy):
        xy = np.asarray(xy, float)
        x, y = xy[:, 0], xy[:, 1]
        return np.column_stack([self.c * x - self.s * y + self.cx, self.s * x + self.c * y + self.cy])

    def plane_back(self, abc) -> tuple:
        """A plane z = a·x' + b·y' + c in the frame as (a, b, c) in world x, y."""
        a, b, c = (float(v) for v in abc)
        A, B = a * self.c - b * self.s, a * self.s + b * self.c
        return (A, B, c - A * self.cx - B * self.cy)


def roof_facets(footprint: Polygon, pts: np.ndarray, base_z: float, cell: float, dist: float = PLANE_DIST):
    """The roof over *footprint* from the scan points on it: (kind, facets, flat_z).

    *facets* = [(polygon, (a, b, c))] are roof pieces covering the footprint, each on its plane z = a·x + b·y + c,
    ready for Solid.from_facets; None when the whole roof is one flat face at height *flat_z*.

    The highest point in each *cell* → planes found among them (RANSAC) → each cell to the plane it lies on →
    pieces (touching cells on one plane), each refitted → small and stray bits join their neighbours, touching
    pieces on the same plane join, ragged edges are smoothed → the outlines, simplified together so neighbours
    keep sharing their edges → corners where sloping pieces meet move onto the line their planes cross along."""
    pts = np.asarray(pts, float)
    flat_z = float(np.median(pts[:, 2])) if len(pts) else base_z + 3.0
    if len(pts) < 30 or footprint.is_empty:
        return "flat", None, flat_z
    # work turned to the building's main direction: its walls run along the raster's rows and columns, so the
    # edges between roof parts come out straight instead of stair-stepped
    frame = _Frame(footprint)
    fp = shapely.transform(footprint, frame.to)
    pts = np.column_stack([frame.to(pts[:, :2]), pts[:, 2]])
    margin = 4
    x0, y0, x1, y1 = fp.bounds
    ox, oy = x0 - margin * cell, y0 - margin * cell
    nx = int(math.ceil((x1 - x0) / cell)) + 2 * margin
    ny = int(math.ceil((y1 - y0) / cell)) + 2 * margin
    L = pts - [ox, oy, 0.0]  # local coordinates keep the plane maths well conditioned far from the origin
    ix = np.clip((L[:, 0] / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip((L[:, 1] / cell).astype(np.int64), 0, ny - 1)
    key = iy * nx + ix
    order = np.lexsort((-L[:, 2], key))
    first = order[np.unique(key[order], return_index=True)[1]]
    xyz = np.full((ny * nx, 3), np.nan)
    xyz[key[first]] = L[first]
    cx, cy = np.meshgrid((np.arange(nx) + 0.5) * cell, (np.arange(ny) + 0.5) * cell)
    inside = shapely.contains_xy(fp, cx.ravel() + ox, cy.ravel() + oy)
    # the cells along the outline see wall tops and whatever is beyond the eaves: they take the nearest roof
    # plane later instead of finding planes of their own
    core = fp.buffer(-cell)
    if core.is_empty or core.area < 0.3 * fp.area:
        core = fp
    have = shapely.contains_xy(core, cx.ravel() + ox, cy.ravel() + oy) & ~np.isnan(xyz[:, 2])
    if have.sum() < 12:
        return "flat", None, flat_z
    P = xyz[have]
    min_cells = max(6, int(round(MIN_FACET / (cell * cell))))

    planes = fit_planes(P, dist, max_planes=12, min_share=0.02, min_points=min_cells)
    loose = _plane_res(P, planes).min(1) >= 2 * dist if planes else np.ones(len(P), bool)
    if loose.sum() >= 3 * min_cells:  # smaller roof parts the first search left out: dormers, porches
        more = fit_planes(P[loose], dist, max_planes=8, min_share=0.0, min_points=max(2 * min_cells, 12), seed=1)
        planes += [q for q in more if not any(_same_plane(q, p, P[loose]) for p in planes)]
    if not planes:
        return "flat", None, flat_z
    res = _plane_res(P, planes)
    best = res.argmin(1)
    lab = np.zeros(ny * nx, np.int64)
    lab[np.flatnonzero(have)] = np.where(res[np.arange(len(P)), best] < 2 * dist, best + 1, 0)
    lab = lab.reshape(ny, nx)
    XYZ = xyz.reshape(ny, nx, 3)

    pieces = np.zeros((ny, nx), np.int64)
    abc = [None]
    for k in range(1, len(planes) + 1):
        comp, n = ndimage.label(lab == k)
        if not n:
            continue
        sizes = np.bincount(comp.ravel())
        for c in np.flatnonzero(sizes >= min_cells):
            if c:
                m = comp == c
                # a thin stripe is where the plane only passes through some other surface, not a roof face of it
                if ndimage.binary_erosion(m, iterations=2).sum() < min_cells // 2:
                    continue
                pieces[m] = len(abc)
                abc.append(_fit_plane(XYZ[m], dist, start=planes[k - 1]))
    if len(abc) == 1:
        return "flat", None, flat_z
    _claim_loose_cells(pieces, abc, have.reshape(ny, nx), XYZ, min_cells, dist)
    inside2d = inside.reshape(ny, nx)
    pieces = _fill_nearest(pieces)
    pieces, abc = _merge_alike(pieces, abc, XYZ, dist)
    pieces = _drop_small(_majority(pieces, len(abc) - 1), min_cells, inside2d)
    pieces, abc = _merge_alike(pieces, abc, XYZ, dist)  # also renumbers 1..n

    def world(i):
        a, b, c = abc[i]
        return frame.plane_back((a, b, c - a * ox - b * oy))

    ids_inside = np.unique(pieces.ravel()[inside])
    if len(ids_inside) == 1:
        i = int(ids_inside[0])
        if slope_deg(abc[i]) < FLAT_DEG:
            return "flat", None, float(abc[i][2])
        return "shed", [(footprint, world(i))], flat_z

    polys, ids = _label_polygons(pieces)
    polys = shapely.coverage_simplify(polys, 1.0)
    polys = [shapely.transform(g, lambda c: c * cell) for g in polys]
    zone = shapely.affinity.translate(fp, -ox, -oy).buffer(2 * cell)
    polys = _snap_meeting_corners(polys, ids, abc, SNAP_CELLS * cell,
                                  lambda xy: shapely.contains_xy(zone, xy[:, 0], xy[:, 1]))
    facets = []
    for g, i in zip(polys, ids):
        g = shapely.make_valid(shapely.transform(g, lambda c: frame.back(c + [ox, oy])))
        try:
            part = g.intersection(footprint)
        except shapely.errors.GEOSException:  # rounding in the turn back left it touching itself
            part = shapely.set_precision(g, 1e-6).buffer(0).intersection(footprint)
        for q in shapely.get_parts(part):
            if isinstance(q, Polygon) and q.area > 1e-4:
                facets.append((q, world(i), i))
    used = {i for _q, _w, i in facets}
    sloped = sum(slope_deg(abc[i]) >= FLAT_DEG for i in used)
    kind = _roof_kind(len(used) - sloped, sloped)
    if len(used) == 1 and kind == "flat":
        return "flat", None, float(abc[used.pop()][2])
    return kind, [(q, w) for q, w, _i in facets], flat_z


def top_surface(pts, cell: float, colours=None) -> tuple:
    """The highest point in each *cell* × *cell* square: the roof as seen from above, without the walls and
    whatever is under the eaves (handheld and drone scans see those too). Returns (points, colours)."""
    if len(pts) == 0:
        return pts, colours
    ix = np.floor((pts[:, 0] - pts[:, 0].min()) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - pts[:, 1].min()) / cell).astype(np.int64)
    key = ix * (int(iy.max()) + 1) + iy
    order = np.lexsort((-pts[:, 2], key))
    first = np.unique(key[order], return_index=True)[1]
    sel = order[first]
    return pts[sel], (colours[sel] if colours is not None else None)


def _parts(geom, min_area) -> list:
    if geom is None or geom.is_empty:
        return []
    geoms = geom.geoms if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms") else [geom]
    return [g for g in geoms if isinstance(g, Polygon) and g.area >= min_area]


# =========================================================================== 5. colours
def ortho_image(pts, colours, bounds, cell, max_px: int = 512) -> np.ndarray:
    """RGB picture of coloured points seen from above over *bounds*; row 0 is the north edge."""
    x0, y0, x1, y1 = bounds
    cell = max(cell, (x1 - x0) / max_px, (y1 - y0) / max_px)
    w, h = max(2, int(math.ceil((x1 - x0) / cell))), max(2, int(math.ceil((y1 - y0) / cell)))
    col = np.clip(((pts[:, 0] - x0) / cell).astype(int), 0, w - 1)
    row = np.clip(((y1 - pts[:, 1]) / cell).astype(int), 0, h - 1)
    img = np.zeros((h, w, 3), np.float64)
    cnt = np.zeros((h, w))
    np.add.at(img, (row, col), np.asarray(colours, float)[:, :3])
    np.add.at(cnt, (row, col), 1)
    have = cnt > 0
    img[have] /= cnt[have, None]
    if have.any() and not have.all():
        _, (ri, ci) = ndimage.distance_transform_edt(~have, return_indices=True)
        img = img[ri, ci]
    return np.clip(img, 0, 255).astype(np.uint8)


def tiled_for_world_uv(img: np.ndarray, x0: float, y0: float, w: float, h: float) -> np.ndarray:
    """Roll a picture of [x0, x0+w] × [y0, y0+h] so that UVs of x/w, y/h (as roofs use) show it in place."""
    rows, cols = img.shape[:2]
    sx = (x0 / w) % 1.0
    sy = (y0 / h) % 1.0
    return np.roll(np.roll(img, int(round(sx * cols)), axis=1), -int(round(sy * rows)), axis=0)


# =========================================================================== 6. ground and trees
def terrain_part(ground, pc, max_cells: int = 250) -> MeshPart | None:
    g = ground.grid
    dtm = ground.dtm
    step = max(1, int(math.ceil(max(dtm.shape) / max_cells)))
    z = dtm[::step, ::step]
    nx, ny = z.shape
    if nx < 2 or ny < 2:
        return None
    cell = g.cell * step
    xs = g.origin[0] + (np.arange(nx) * step + 0.5) * g.cell
    ys = g.origin[1] + (np.arange(ny) * step + 0.5) * g.cell
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), z.ravel()])
    i = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    F = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    x0, y0, x1, y1 = xs[0], ys[0], xs[-1], ys[-1]
    uv = np.column_stack([(V[:, 0] - x0) / max(x1 - x0, 1e-9), (V[:, 1] - y0) / max(y1 - y0, 1e-9)])
    image, colour = None, (150, 160, 120)
    if pc.colors is not None:
        pts, cols = pc.points, pc.colors
        if pc.classification is not None and np.count_nonzero(pc.classification == 2) > 100:
            sel = pc.classification == 2
        else:
            sel = pts[:, 2] - ground.sample(pts[:, :2]) < 0.3
        if sel.sum() > 100:
            image = ortho_image(pts[sel], cols[sel], (x0, y0, x1, y1), max(cell / 2, 0.5), max_px=1024)
    return MeshPart(vertices=V, faces=F, uv=uv if image is not None else None, image=image,
                    color=None if image is not None else colour, name="Terrain")


def tree_parts(pc, ground, buildings, max_trees: int = 2000) -> tuple:
    """(trunks, crowns, count): a simple tree at each treetop of the vegetation (or ([], [], 0))."""
    pts, cls = pc.points, pc.classification
    hag = pts[:, 2] - ground.sample(pts[:, :2])
    if cls is not None and np.isin(cls, VEG_CLASSES).sum() >= 50:
        veg = np.isin(cls, VEG_CLASSES) & (hag > 2.0)
    elif pc.number_of_returns is not None and pc.return_number is not None:
        nr, rn = np.asarray(pc.number_of_returns), np.asarray(pc.return_number)
        veg = (nr > 1) & (rn < nr) & (hag > 2.0)
    else:
        return [], [], 0
    if buildings and veg.any():
        roofs = shapely.union_all([b.polygon.buffer(1.0) for b in buildings])
        veg[veg] &= ~shapely.contains_xy(roofs, pts[veg, 0], pts[veg, 1])
    if veg.sum() < 20:
        return [], [], 0
    P, H = pts[veg], hag[veg]
    cell = 0.5
    x0, y0 = P[:, :2].min(0)
    ix, iy = ((P[:, 0] - x0) / cell).astype(int), ((P[:, 1] - y0) / cell).astype(int)
    chm = np.zeros((ix.max() + 1, iy.max() + 1))
    np.maximum.at(chm, (ix, iy), H)
    chm = ndimage.grey_closing(chm, size=3)
    peaks = (chm == ndimage.maximum_filter(chm, size=int(4.0 / cell) | 1)) & (chm >= 3.0)
    pi, pj = np.nonzero(peaks)
    order = np.argsort(-chm[pi, pj])[:max_trees]
    tops = [(x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell, float(chm[i, j])) for i, j in zip(pi[order], pj[order])]
    crown_colour = (70, 120, 60)
    if pc.colors is not None:
        crown_colour = tuple(int(c) for c in np.median(pc.colors[veg], axis=0)[:3])
    trunks, crowns = _tree_meshes(tops, ground)
    return ([MeshPart(*trunks, color=(110, 85, 60), name="Trunks")],
            [MeshPart(*crowns, color=crown_colour, name="Crowns")], len(tops))


def _tree_meshes(tops, ground):
    sphere_v, sphere_f = _ball()
    tv, tf, cv, cf = [], [], [], []
    k = np.arange(6)
    ang = k * np.pi / 3
    for x, y, h in tops:
        g = float(ground.sample([[x, y]])[0])
        r = float(np.clip(0.3 * h, 1.0, 6.0))
        trunk_h = 0.4 * h
        tr = max(0.12, 0.06 * r)
        ring = np.column_stack([x + tr * np.cos(ang), y + tr * np.sin(ang)])
        v = np.vstack([np.column_stack([ring, np.full(6, g)]), np.column_stack([ring, np.full(6, g + trunk_h)])])
        f = np.vstack([np.column_stack([k, (k + 1) % 6, 6 + (k + 1) % 6]), np.column_stack([k, 6 + (k + 1) % 6, 6 + k])])
        tf.append(f + sum(len(a) for a in tv))
        tv.append(v)
        ch = h - trunk_h * 0.8
        v = sphere_v * np.array([r, r, ch / 2]) + np.array([x, y, g + h - ch / 2])
        cf.append(sphere_f + sum(len(a) for a in cv))
        cv.append(v)
    return (np.vstack(tv), np.vstack(tf)), (np.vstack(cv), np.vstack(cf))


def _ball(rings: int = 5, sides: int = 8):
    """A low-poly unit ball (outward faces)."""
    v = [(0.0, 0.0, 1.0)]
    for i in range(1, rings):
        t = np.pi * i / rings
        for j in range(sides):
            p = 2 * np.pi * j / sides
            v.append((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
    v.append((0.0, 0.0, -1.0))
    f = [(0, 1 + j, 1 + (j + 1) % sides) for j in range(sides)]
    for i in range(rings - 2):
        a, b = 1 + i * sides, 1 + (i + 1) * sides
        for j in range(sides):
            j2 = (j + 1) % sides
            f += [(a + j, b + j, b + j2), (a + j, b + j2, a + j2)]
    last, bottom = 1 + (rings - 2) * sides, len(v) - 1
    f += [(last + j, bottom, last + (j + 1) % sides) for j in range(sides)]
    return np.array(v), np.array(f, np.int64)


# =========================================================================== everything
def auto_model(pc, terrain: bool = True, trees: bool = True, progress=None) -> AutoResult:
    """The whole scan → 3D model run (see the module notes). *progress(text)* hears about each stage."""
    say = progress or (lambda _t: None)
    if pc is None or len(pc.points) == 0:
        raise ValueError("The scan has no points.")
    say("Measuring the scan…")
    p = auto_params(pc)
    spacing = point_spacing(pc.points)
    ground = scan_ground(pc, p)
    say("Finding building outlines…")
    outlines = outlines_from_points(pc, p, ground)
    pts = pc.points
    cand = building_candidates(pc, p, ground)
    bp = pts[cand]
    bcol = pc.colors[cand] if pc.colors is not None else None
    order = np.argsort(bp[:, 0], kind="stable")
    bp = bp[order]
    bcol = bcol[order] if bcol is not None else None
    xs = bp[:, 0]

    def points_in(poly, shrink=0.0):
        x0, y0, x1, y1 = poly.bounds
        lo, hi = np.searchsorted(xs, [x0, x1 + 1e-9])
        sel = np.arange(lo, hi)
        sel = sel[(bp[sel, 1] >= y0) & (bp[sel, 1] <= y1)]
        area = poly.buffer(-shrink) if shrink else poly
        if area.is_empty:
            area = poly
        sel = sel[shapely.contains_xy(area, bp[sel, 0], bp[sel, 1])]
        return sel

    say("Shaping roofs…")
    result = AutoResult(buildings=[], params=p)
    kinds, shaped = {}, 0
    roof_cell = max(0.25, 1.5 * spacing)
    for b in outlines:
        sel = points_in(b.polygon)
        sel = sel[bp[sel, 2] > b.base_z + 1.0]
        kind, facets, roof_z = roof_facets(b.polygon, bp[sel], b.base_z, roof_cell)
        solid = None
        if facets is not None:
            try:
                solid = Solid.from_facets(b.polygon, b.base_z, facets, step=0.05)
            except Exception:
                solid = None
            if solid is None or not solid.is_closed():
                solid, kind = None, "flat"
        bid = len(result.buildings) + 1
        name = f"Building {b.id}"
        if solid is None:
            nb = Building(polygon=b.polygon, base_z=b.base_z, roof_z=max(roof_z, b.base_z + 2.0), id=bid, name=name)
        else:
            base, eaves, highest = solid.heights()
            outline = solid.footprint()
            nb = Building(polygon=b.polygon if outline.is_empty else outline, base_z=base, roof_z=eaves,
                          top_z=highest, id=bid, name=name, solid=solid)
            shaped += 1
        kinds[kind] = kinds.get(kind, 0) + 1
        result.buildings.append(nb)
        if bcol is not None:
            top, top_col = top_surface(bp[sel], roof_cell, bcol[sel])
            _colour_building(result, nb, top, top_col, bp, bcol, points_in(b.polygon.buffer(0.6)), spacing)
    if terrain:
        say("Making the ground…")
        result.terrain = terrain_part(ground, pc)
    n_trees = 0
    if trees:
        say("Finding trees…")
        trunks, crowns, n_trees = tree_parts(pc, ground, result.buildings)
        result.trees = trunks + crowns
    result.report = {"buildings": len(outlines), "blocks": len(result.buildings), "shaped": shaped,
                     "roofs": kinds, "trees": n_trees, "spacing": spacing, "cell": p.cell_size,
                     "terrain": result.terrain is not None, "colours": bcol is not None}
    return result


def _colour_building(result: AutoResult, b: Building, top, top_col, bp, bcol, sel, spacing):
    """The roof's picture from the top surface; the walls' colour from the points along the footprint."""
    if len(top) >= 20:
        x0, y0, x1, y1 = b.polygon.bounds
        w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        img = ortho_image(top, top_col, (x0, y0, x0 + w, y0 + h), max(0.25, spacing))
        result.roof_images[b.id] = (tiled_for_world_uv(img, x0, y0, w, h), w, h)
    if len(sel) < 30:
        return
    pts, cols = bp[sel], bcol[sel]
    ring = b.polygon.exterior
    near = shapely.distance(shapely.points(pts[:, :2]), ring) < 0.6
    wall = near & (pts[:, 2] > b.base_z + 1.0) & (pts[:, 2] < b.roof_z - 0.3)
    if wall.sum() >= 30:
        result.wall_colours[b.id] = tuple(int(c) for c in np.median(cols[wall], axis=0)[:3])
