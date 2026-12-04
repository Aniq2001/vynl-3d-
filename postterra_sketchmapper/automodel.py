"""One click from a scan to a 3D model, without AI: fixed rules and measurements, the same result every time.

1. Settings from the scan itself: the point spacing sets the raster cell, gap filling and outline simplification.
2. Building outlines (outlines.outlines_from_points with those settings).
3. Height levels: where part of a building stands clearly higher than the rest (a tower on a podium), each level
   becomes its own block.
4. Roofs: planes are fitted to each block's roof points (RANSAC, then least squares). When sloping planes fit the
   points clearly better than a flat roof, the roof is made from them: the lowest plane at every point gives
   gable, hip and shed roofs, the highest gives valley roofs.
5. Colours: each roof gets a picture of its scan points seen from above, the walls the colour of their points.
6. Ground and trees: the terrain as a coloured surface, and a simple tree at every treetop in the vegetation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from .loaders import MeshPart
from .outlines import (Building, OutlineParams, _clean, _largest, _mask_to_polygon, building_candidates, ndimage,
                       outlines_from_points, scan_ground)
from .solid import Solid, envelope_facets

PLANE_DIST = 0.15  # a roof point within this of a plane belongs to it (m)
MIN_SLOPE = 5.0  # degrees: flatter planes count as flat roof
LEVEL_GAP = 1.5  # a height gap at least this big (m) separates two roof levels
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
def fit_planes(points: np.ndarray, dist: float = PLANE_DIST, max_planes: int = 6, seed: int = 0) -> list:
    """Planes z = a·x + b·y + c found in *points* (RANSAC, largest first); steep ones (walls) are skipped."""
    P = np.asarray(points, float)
    rng = np.random.default_rng(seed)
    if len(P) > 6000:
        P = P[rng.choice(len(P), 6000, replace=False)]
    n_all = len(P)
    min_pts = max(25, int(0.06 * n_all))
    remaining = np.arange(n_all)
    planes = []
    while len(planes) < max_planes and len(remaining) >= min_pts:
        Q = P[remaining]
        idx = rng.integers(0, len(Q), size=(300, 3))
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


def _envelope_z(points, planes, upper: bool) -> np.ndarray:
    z = np.stack([points[:, 0] * a + points[:, 1] * b + c for a, b, c in planes])
    return z.max(0) if upper else z.min(0)


def roof_shape(poly: Polygon, pts: np.ndarray, base_z: float):
    """('flat', None, z) or (kind, facets, eaves) for the roof over *poly* from its roof points."""
    z = pts[:, 2]
    flat_z = float(np.median(z)) if len(z) else base_z + 3.0
    if len(pts) < 40:
        return "flat", None, flat_z
    flat_rms = float(np.sqrt(np.mean((z - flat_z) ** 2)))
    if flat_rms < 0.25:
        return "flat", None, flat_z
    planes = fit_planes(pts)
    if not planes or all(slope_deg(p) < MIN_SLOPE for p in planes):
        return "flat", None, flat_z
    top = float(np.percentile(z, 99))
    best = None
    for upper in (False, True):
        use = list(planes)
        for _ in range(2):  # planes that win only a sliver of the roof are dropped
            facets = envelope_facets(poly, use, upper)
            share = {}
            for p, abc in facets:
                share[tuple(abc)] = share.get(tuple(abc), 0.0) + p.area
            keep = [q for q in use if share.get(tuple(q), 0.0) >= 0.03 * poly.area]
            if len(keep) == len(use) or not keep:
                break
            use = keep
        rms = float(np.sqrt(np.mean((z - _envelope_z(pts, use, upper)) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, upper, use, facets)
    rms, upper, use, facets = best
    if rms > 0.6 * flat_rms or rms > 0.6:
        return "flat", None, flat_z
    corners = np.vstack([np.asarray(p.exterior.coords)[:, :2] for p, _ in facets])
    zc = _envelope_z(corners, use, upper)
    if zc.min() < base_z + 1.0 or zc.max() > top + 2.0:
        return "flat", None, flat_z
    sloped = sum(slope_deg(p) >= MIN_SLOPE for p in use)
    kind = "valley" if upper else {1: "shed", 2: "gable"}.get(sloped, "hip")
    return kind, facets, float(zc.min())


# =========================================================================== 3. height levels
def level_parts(poly: Polygon, pts: np.ndarray, cell: float, min_part: float) -> list:
    """[(part polygon, roof height)]: one per roof level of the building (most buildings have one)."""
    single = [(poly, None)]  # one level: the height comes from the roof points away from the walls
    if len(pts) < 50:
        return single
    x0, y0, x1, y1 = poly.bounds
    nx, ny = int(math.ceil((x1 - x0) / cell)) + 1, int(math.ceil((y1 - y0) / cell)) + 1
    ix = np.clip(((pts[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    zmax = np.full((nx, ny), -np.inf)
    np.maximum.at(zmax, (ix, iy), pts[:, 2])
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell, indexing="ij")
    inside = shapely.contains_xy(poly, gx, gy) & np.isfinite(zmax)
    zc = zmax[inside]
    if len(zc) < 20 or zc.max() - zc.min() < 2 * LEVEL_GAP:
        return single
    edges = np.arange(zc.min(), zc.max() + 0.5, 0.5)
    hist, _ = np.histogram(zc, edges)
    empty = hist <= max(1, int(0.003 * len(zc)))
    thresholds, run = [], 0
    for i, e in enumerate(empty):
        run = run + 1 if e else 0
        if run * 0.5 >= LEVEL_GAP and (i + 1 >= len(empty) or not empty[i + 1]):
            thresholds.append(float(edges[i + 1]))
    if not thresholds:
        return single
    regions, lower = [], poly
    for thr in thresholds[:3]:
        mask = inside & (zmax >= thr)
        mask = ndimage.binary_opening(mask, iterations=1)
        lab, n = ndimage.label(mask)
        shapes = []
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            comp = lab[sl] == k
            if comp.sum() * cell * cell < min_part:
                continue
            p = _mask_to_polygon(comp, x0 + sl[0].start * cell, y0 + sl[1].start * cell, cell)
            p = _clean(p, max(0.3, 0.8 * cell), True, 15.0, max(1.0, 2 * cell), 25.0)
            if not p.is_empty:
                shapes.append(p.intersection(poly))
        if not shapes:
            break
        upper = shapely.union_all(shapes)
        diff = lower.difference(upper)
        # thin strips left along the higher part's edge join it, rather than becoming blocks of their own
        body = diff.buffer(-1.0, join_style="mitre").buffer(1.0, join_style="mitre").intersection(diff)
        body = shapely.union_all(_parts(body, min_part)) if _parts(body, min_part) else Polygon()
        upper = _largest_union(upper.union(diff.difference(body)))
        regions.append((body, thr))
        lower = upper
    regions.append((lower, None))
    px, py = gx[inside], gy[inside]

    def height(part):
        here = shapely.contains_xy(part, px, py)
        return float(np.median(zc[here])) if here.any() else None

    out = [[part, height(part)] for region, _thr in regions for part in _parts(region, 0.5)]
    out = _merge_parts([o for o in out if o[1] is not None], min_part)
    out = [(orient(part, 1.0), height(part) or h) for part, h in out]
    return out if len(out) > 1 else single


def _merge_parts(parts, min_part, same: float = 1.0) -> list:
    """Join touching parts at about the same height (|Δh| < *same*), and parts too small to stand alone into
    the neighbour they share most edge with."""
    parts = [list(p) for p in parts]
    changed = True
    while changed and len(parts) > 1:
        changed = False
        order = sorted(range(len(parts)), key=lambda i: parts[i][0].area)
        for i in order:
            pi, hi = parts[i]
            best = None
            for j, (pj, hj) in enumerate(parts):
                if j == i or pi.distance(pj) > 0.3:
                    continue
                shared = pi.buffer(0.3).intersection(pj).area
                if (abs(hi - hj) < same or pi.area < min_part) and (best is None or shared > best[0]):
                    best = (shared, j)
            if best is not None:
                j = best[1]
                pj, hj = parts[j]
                joined = shapely.union_all([pi, pj])
                if not isinstance(joined, Polygon):  # a hairline gap between them
                    joined = joined.buffer(0.05, join_style="mitre").buffer(-0.05, join_style="mitre")
                joined = max(_parts(joined, 0.0), key=lambda g: g.area) if _parts(joined, 0.0) else pj
                h = (hi * pi.area + hj * pj.area) / max(pi.area + pj.area, 1e-9)
                parts[j] = [joined, h]
                del parts[i]
                changed = True
                break
    return parts


def _largest_union(geom):
    return shapely.union_all(_parts(geom, 1e-6)) if not geom.is_empty else geom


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
    kinds = {}
    split = 0
    min_part = max(25.0, p.min_area)
    top_cell = max(0.25, 1.5 * spacing)
    for b in outlines:
        sel = points_in(b.polygon)
        top, top_col = top_surface(bp[sel], top_cell, bcol[sel] if bcol is not None else None)
        keep = top[:, 2] > b.base_z + 1.0
        top, top_col = top[keep], (top_col[keep] if top_col is not None else None)
        parts = level_parts(b.polygon, top, p.cell_size, min_part)
        split += len(parts) > 1
        for k, (part, height) in enumerate(parts):
            bid = len(result.buildings) + 1
            name = f"Building {b.id}" + (f" · level {k + 1}" if len(parts) > 1 else "")
            inner = part.buffer(-min(0.5, 0.25 * math.sqrt(part.area)))
            inner = part if inner.is_empty else inner
            here = shapely.contains_xy(inner, top[:, 0], top[:, 1])
            rp = top[here]
            kind, facets, roof_z = roof_shape(part, rp, b.base_z)
            if facets is not None:
                try:
                    solid = Solid.from_roof(part, b.base_z, facets)
                except Exception:
                    solid, kind = None, "flat"
            else:
                solid = None
            if solid is None:
                roof_z = height if height is not None and len(parts) > 1 else roof_z
                roof_z = max(roof_z, b.base_z + 2.0)
                nb = Building(polygon=part, base_z=b.base_z, roof_z=roof_z, id=bid, name=name)
            else:
                base, eaves, highest = solid.heights()
                outline = solid.footprint()
                nb = Building(polygon=part if outline.is_empty else outline, base_z=base, roof_z=eaves,
                              top_z=highest, id=bid, name=name, solid=solid)
            kinds[kind] = kinds.get(kind, 0) + 1
            result.buildings.append(nb)
            if bcol is not None:
                on = shapely.contains_xy(part, top[:, 0], top[:, 1])
                _colour_building(result, nb, top[on], top_col[on], bp, bcol, points_in(part.buffer(0.6)), spacing)
    if terrain:
        say("Making the ground…")
        result.terrain = terrain_part(ground, pc)
    n_trees = 0
    if trees:
        say("Finding trees…")
        trunks, crowns, n_trees = tree_parts(pc, ground, result.buildings)
        result.trees = trunks + crowns
    result.report = {"buildings": len(outlines), "blocks": len(result.buildings), "levels": split,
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
