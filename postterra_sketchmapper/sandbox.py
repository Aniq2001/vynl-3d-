"""SketchUp's Sandbox tools as geometry (pure: no window), used by ui/sandbox_tools.py.

* ``grid_terrain``: From Scratch, a level grid of triangles.
* ``contour_terrain``: From Contours, a surface through closed or open lines at their heights.
* ``smoove``: Smoove, raise or lower the terrain round a point with a smooth (cosine) falloff.
* ``stamp``: Stamp, a level pad under a footprint and a smooth slope out to *offset* metres round it.
* ``terrain_height`` / ``lowest_under``: where the terrain is, for Drape (sitting things on it).

A terrain is (V, F): world vertices and upward-facing triangles."""
from __future__ import annotations

import math

import numpy as np

MAX_CELLS = 160  # a side of a From Scratch grid has at most this many cells (the spacing grows)


def _up(V, F):
    """Turn triangles so they face up."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return F
    a, b, c = V[F[:, 0], :2], V[F[:, 1], :2], V[F[:, 2], :2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    F = F.copy()
    F[cross < 0] = F[cross < 0][:, ::-1]
    return F[np.abs(cross) > 1e-12]


def grid_spacing(width: float, depth: float, spacing: float) -> float:
    return max(float(spacing), max(abs(width), abs(depth)) / MAX_CELLS, 1e-3)


def grid_terrain(x0, y0, x1, y1, z: float, spacing: float = 1.0):
    """(V, F): a level grid over the box (x0, y0)-(x1, y1) at height *z*, cells about *spacing* metres."""
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    s = grid_spacing(x1 - x0, y1 - y0, spacing)
    nx = max(1, int(round((x1 - x0) / s)))
    ny = max(1, int(round((y1 - y0) / s)))
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    V = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, float(z))])
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    a = (i * (ny + 1) + j).ravel()
    b, c, d = a + (ny + 1), a + (ny + 1) + 1, a + 1
    F = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return V, _up(V, F)


def triangulate(points, keep=None):
    """(V, F): the Delaunay triangles of *points* (x, y, z) seen from above; *keep*(centroids) -> bool mask drops
    triangles (e.g. those outside a shape)."""
    from matplotlib.tri import Triangulation

    P = np.asarray(points, float)
    _, first = np.unique(np.round(P[:, :2], 6), axis=0, return_index=True)
    P = P[np.sort(first)]
    if len(P) < 3:
        return P, np.zeros((0, 3), np.int64)
    tri = Triangulation(P[:, 0], P[:, 1])
    F = np.asarray(tri.triangles, np.int64)
    if keep is not None and len(F):
        F = F[np.asarray(keep(P[F].mean(axis=1)), bool)]
    return P, _up(P, F)


def densify(line, step: float) -> np.ndarray:
    """Points along a line (x, y[, z]) no further apart than *step*."""
    L = np.asarray(line, float)
    out = [L[:1]]
    for a, b in zip(L[:-1], L[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b[:2] - a[:2]) / max(step, 1e-6))))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def contour_terrain(lines, step: float = 1.0, hull: bool = False):
    """(V, F): From Contours. *lines* are [(points (N, 2|3), z or None)]: each line at height z (or its own z
    values). The surface covers the lines' outline (their convex hull with *hull*, else the hull pulled in round
    big empty bays)."""
    from shapely.geometry import MultiPoint

    pts = []
    for line, z in lines:
        L = np.asarray(line, float)
        if L.shape[1] == 2 or z is not None:
            L = np.column_stack([L[:, :2], np.full(len(L), float(0.0 if z is None else z))])
        pts.append(densify(L, step))
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    P = np.vstack(pts)
    if hull:
        return triangulate(P)
    try:
        import shapely

        outline = shapely.concave_hull(MultiPoint(P[:, :2]), ratio=0.3)
    except Exception:
        outline = MultiPoint(P[:, :2]).convex_hull
    import shapely

    inside = outline.buffer(1e-6)

    def keep(c):
        return shapely.contains_xy(inside, c[:, 0], c[:, 1])

    return triangulate(P, keep)


def falloff(d, radius):
    """SketchUp's Smoove shape: 1 at the middle, smoothly 0 at *radius* (half a cosine)."""
    t = np.clip(np.asarray(d, float) / max(float(radius), 1e-9), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def smoove(V, centre, radius: float, height: float) -> np.ndarray:
    """Vertices raised (or lowered) by *height* at *centre* (x, y), less further out, none past *radius*."""
    V = np.asarray(V, float).copy()
    d = np.hypot(V[:, 0] - centre[0], V[:, 1] - centre[1])
    V[:, 2] += float(height) * falloff(d, radius)
    return V


def heights(V, F, xy) -> np.ndarray:
    """The terrain's height at plan points *xy* (NaN off the terrain)."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    from .solid_ops import _welded

    xy = np.atleast_2d(np.asarray(xy, float))
    if not len(F):
        return np.full(len(xy), np.nan)
    V, F = _welded(V, F)  # (paint can put a point there twice, one for each picture: Triangulation won't have that)
    tri = Triangulation(V[:, 0], V[:, 1], F)
    z = LinearTriInterpolator(tri, V[:, 2])(xy[:, 0], xy[:, 1])
    return np.ma.filled(z.astype(float), np.nan)


def terrain_height(V, F, xy) -> float:
    return float(heights(V, F, [xy])[0])


def lowest_under(V, F, polygon, step: float = 0.5) -> float:
    """The lowest terrain height under a footprint (along its outline and at the terrain's points inside it);
    NaN when the terrain is not under it."""
    import shapely

    V = np.asarray(V, float)
    rings = [polygon.exterior, *polygon.interiors]
    pts = np.vstack([densify(np.asarray(r.coords)[:, :2], step) for r in rings])
    inside = V[shapely.contains_xy(polygon, V[:, 0], V[:, 1])]
    z = np.concatenate([heights(V, F, pts), inside[:, 2]])
    z = z[np.isfinite(z)]
    return float(z.min()) if len(z) else float("nan")


def stamp(V, F, polygon, z: float, offset: float = 2.0, step: float = 1.0):
    """(V, F): Stamp. The terrain under *polygon* becomes a level pad at *z*; within *offset* metres round it the
    ground slopes smoothly from the pad to where it was. The terrain keeps its outline."""
    import shapely

    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    pad = polygon
    outer = pad.buffer(float(offset), join_style=2) if offset > 0 else pad
    old_h = lambda xy: heights(V, F, xy)  # noqa: E731

    keep = ~shapely.contains_xy(outer, V[:, 0], V[:, 1])
    pts = [V[keep]]
    band = shapely.contains_xy(outer, V[:, 0], V[:, 1]) & ~shapely.contains_xy(pad, V[:, 0], V[:, 1])
    if offset > 0 and band.any():
        B = V[band].copy()
        d = shapely.distance(pad.boundary, shapely.points(B[:, :2]))
        t = np.clip(d / offset, 0.0, 1.0)
        s = t * t * (3 - 2 * t)  # smooth step: level at the pad, joining the old ground at the outer edge
        B[:, 2] = z + (B[:, 2] - z) * s
        pts.append(B)
    for ring in [pad.exterior, *pad.interiors]:
        R = densify(np.asarray(ring.coords)[:, :2], step)
        pts.append(np.column_stack([R, np.full(len(R), float(z))]))
    if offset > 0:
        for ring in [g.exterior for g in getattr(outer, "geoms", [outer])]:
            R = densify(np.asarray(ring.coords)[:, :2], step)
            h = old_h(R)
            ok = np.isfinite(h)
            pts.append(np.column_stack([R[ok], h[ok]]))
    P = np.vstack(pts)
    P = P[np.isfinite(P[:, 2])]
    on_terrain = lambda c: np.isfinite(old_h(c[:, :2]))  # noqa: E731
    P2, F2 = triangulate(P, on_terrain)
    # the pad itself: inside the footprint every point is level
    inside = shapely.contains_xy(pad, P2[:, 0], P2[:, 1])
    P2[inside, 2] = z
    return P2, F2
