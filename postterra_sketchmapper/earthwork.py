"""Cut and fill between two grounds, or a ground and a level (no Qt): for ui/earthwork_tools.py.

A ground is a set of triangles. The two sets are laid over each other in plan and cut into pieces on which both are
flat, so the volumes are exact (no grid of samples): on each piece the difference in height is a plane, and its part
above nothing and its part below nothing are worked out by formula.

Cut is earth to take away (the ground now lies above the wanted one), fill is earth to bring."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely

SLIVER = 1e-9  # m2 in plan: smaller triangles (walls, seams) hold no volume
MAX_PAIRS = 8_000_000  # triangles over triangles: more would take minutes
BLOCK = 200_000  # pairs cut at a time, so that memory stays small
MAX_SQUARES = 10_000
LOOKED_AT = 20_000  # triangles looked at for a second layer


@dataclass
class Result:
    triangles: np.ndarray  # (N, 3, 2) the pieces, in plan
    now: np.ndarray  # (N, 3) heights of the ground now at their corners
    want: np.ndarray  # (N, 3) and of the wanted one
    asked: float  # the area asked for (m2); 0: the ground where the two lie over each other
    figures: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------- triangles
def _area2(T) -> np.ndarray:
    """Twice the signed area in plan."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def triangles(V, F, origin=(0.0, 0.0)) -> np.ndarray:
    """(N, 3, 3) corners of a mesh's triangles, without the upright ones; X, Y from *origin*."""
    T = np.asarray(V, float).reshape(-1, 3)[np.asarray(F, np.int64).reshape(-1, 3)]
    T = T[np.isfinite(T).all(axis=(1, 2))]
    T[:, :, :2] -= np.asarray(origin, float)[:2]
    return T[np.abs(_area2(T)) > 2 * SLIVER]


def _planes(T) -> np.ndarray:
    """(N, 3) a, b, c with z = a x + b y + c."""
    a, u, v = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    px = (u[:, 2] * v[:, 1] - u[:, 1] * v[:, 2]) / det
    py = (u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0]) / det
    return np.column_stack([px, py, a[:, 2] - px * a[:, 0] - py * a[:, 1]])


def _at(planes, xy) -> np.ndarray:
    """Heights (N, 3) of N planes at N triangles' corners."""
    return planes[:, None, 0] * xy[:, :, 0] + planes[:, None, 1] * xy[:, :, 1] + planes[:, None, 2]


def _polygons(xy) -> np.ndarray:
    return shapely.polygons(np.concatenate([xy, xy[:, :1]], axis=1))


def _left_turning(xy) -> np.ndarray:
    """Triangles (N, 3, 2) with their corners counter-clockwise."""
    back = _area2(xy) < 0
    if back.any():
        xy = xy.copy()
        xy[back] = xy[back][:, ::-1]
    return xy


def _keep_left(P, n, a, b) -> tuple:
    """Convex polygons *P* (N, M, 2), *n* corners each, cut along the lines a -> b: the parts on the left."""
    N, M = P.shape[:2]
    rows, k = np.arange(N)[:, None], np.arange(M)
    d = (b - a)[:, None]
    side = d[:, :, 0] * (P[:, :, 1] - a[:, None, 1]) - d[:, :, 1] * (P[:, :, 0] - a[:, None, 0])
    real = k < n[:, None]
    after = np.where(k + 1 < n[:, None], k + 1, 0)
    Q, t = P[rows, after], side[rows, after]
    with np.errstate(divide="ignore", invalid="ignore"):
        met = P + (Q - P) * (side / (side - t))[:, :, None]  # where the side to the next corner meets the line
    out = np.stack([P, met], axis=2).reshape(N, 2 * M, 2)
    use = np.stack([real & (side >= 0), real & ((side > 0) & (t < 0) | (side < 0) & (t > 0))], axis=2).reshape(N, 2 * M)
    m = use.sum(axis=1)
    to = np.cumsum(use, axis=1) - 1
    R = np.zeros((N, max(int(m.max(initial=0)), 1), 2))
    r, c = np.nonzero(use)
    R[r, to[r, c]] = out[r, c]
    return R, m


def _clip(xy, shapes) -> tuple:
    """Triangles (N, 3, 2) cut by convex *shapes* (M, K, 2), corners counter-clockwise: (pieces (L, 3, 2), their
    triangle, their shape)."""
    xy = _left_turning(xy)
    tree = shapely.STRtree(shapely.box(*xy.min(axis=1).T, *xy.max(axis=1).T))
    j, i = tree.query(shapely.box(*shapes.min(axis=1).T, *shapes.max(axis=1).T))
    if len(i) > MAX_PAIRS:
        raise ValueError("These grounds have too many triangles to compare over the whole area. Select a drawn outline "
                         "of the part you need.")
    P, I, J = [np.zeros((0, 3, 2))], [i[:0]], [j[:0]]
    for at in range(0, len(i), BLOCK):
        a, b = i[at:at + BLOCK], j[at:at + BLOCK]
        o = xy[a, :1]  # worked from the triangle's corner: small numbers, small errors
        piece, n, S = xy[a] - o, np.full(len(a), 3), shapes[b] - o
        for k in range(S.shape[1]):
            piece, n = _keep_left(piece, n, S[:, k], S[:, (k + 1) % S.shape[1]])
            go = n > 2
            piece, n, S, a, b, o = piece[go], n[go], S[go], a[go], b[go], o[go]
        for k in range(1, piece.shape[1] - 1):  # a fan of triangles from its first corner
            T = piece[:, [0, k, k + 1]]
            ok = (n > k + 1) & (_area2(T) > 2 * SLIVER)
            P.append(T[ok] + o[ok])
            I.append(a[ok])
            J.append(b[ok])
    return np.concatenate(P), np.concatenate(I), np.concatenate(J)


def _inside(T, area) -> tuple:
    """(pieces (M, 3, 2), their triangle) of the triangles' parts inside polygon *area* (holes and all)."""
    polys = _polygons(T[:, :, :2])
    shapely.prepare(area)
    whole = shapely.contains_properly(area, polys)
    cut = np.flatnonzero(~whole & shapely.intersects(area, polys))
    P, I = [T[whole][:, :, :2]], [np.flatnonzero(whole)]
    if len(cut):
        parts, at = shapely.get_parts(shapely.intersection(polys[cut], area), return_index=True)
        ok = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > SLIVER)
        tris, k = shapely.get_parts(shapely.constrained_delaunay_triangles(parts[ok]), return_index=True)
        P.append(shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3])
        I.append(cut[at[ok][k]])
    return np.concatenate(P), np.concatenate(I)


def _one_layer(T, what):
    """A ground that lies over itself (a closed solid, two grounds in one) has no one height."""
    at = np.arange(0, len(T), max(1, len(T) // LOOKED_AT))
    mid = shapely.points(T[at, :, :2].mean(axis=1))
    p, _t = shapely.STRtree(_polygons(T[:, :, :2])).query(mid, predicate="within")
    a = np.abs(_area2(T[at])) / 2
    if a[np.bincount(p, minlength=len(at)) > 1].sum() > 0.001 * a.sum():
        raise ValueError(f"{what} lies over itself, so it has no one height there. Use a ground with one layer.")


# ------------------------------------------------------------------------------------------------- volumes
def signed_volumes(area, d) -> tuple:
    """((N,) volume above nothing, (N,) volume below nothing, (N,) the plan area of the part above) of N triangles
    with plan *area* and the height differences *d* (N, 3) at their corners."""
    area, d = np.asarray(area, float), np.sort(np.asarray(d, float), axis=1)
    total = area * d.mean(axis=1)
    up = np.where(d[:, 0] >= 0, total, 0.0)
    share = np.where((d[:, 0] >= 0) & (d[:, 2] > 0), 1.0, 0.0)
    one = (d[:, 1] <= 0) & (d[:, 2] > 0)  # only the highest corner is above
    a, b, c = d[one].T
    f = c * c / ((c - a) * (c - b))
    up[one], share[one] = area[one] * f * c / 3, f
    two = (d[:, 0] < 0) & (d[:, 1] > 0)  # only the lowest is below
    a, b, c = d[two].T
    f = a * a / ((a - b) * (a - c))
    up[two], share[two] = total[two] - area[two] * f * a / 3, 1 - f
    return up, up - total, share * area


def work_out(now, want, area=None) -> Result:
    """*now*: (V, F) of the ground as it is; *want*: (V, F) of the wanted one, or a level (a number); *area*: a
    shapely polygon, or None for all the ground there is (with two grounds: where they lie over each other)."""
    if area is not None:
        area = shapely.make_valid(shapely.force_2d(area))
        if area.is_empty or area.area <= SLIVER:
            raise ValueError("The outline has no area.")
        o = np.array(area.centroid.coords[0])
    else:
        V = np.asarray(now[0], float).reshape(-1, 3)
        o = np.nanmean(V[:, :2], axis=0) if len(V) else np.zeros(2)
    A = triangles(*now, o)
    if not len(A):
        raise ValueError("The ground now has no triangles.")
    if area is None:
        pieces, i = A[:, :, :2], np.arange(len(A))
    else:
        local = shapely.transform(area, lambda p: p - o)
        x0, y0, x1, y1 = local.bounds
        A = _near(A, x0, y0, x1, y1)
        pieces, i = _inside(A, local) if len(A) else (np.zeros((0, 3, 2)), np.zeros(0, int))
    if not len(pieces):
        raise ValueError("The ground now does not reach the outline.")
    _one_layer(A, "The ground now")
    z_now = _at(_planes(A)[i], pieces)
    if np.isscalar(want):
        z_want = np.full_like(z_now, float(want))
    else:
        B = triangles(*want, o)
        lo, hi = pieces.min(axis=(0, 1)), pieces.max(axis=(0, 1))
        B = _near(B, *lo, *hi)
        if len(B):
            _one_layer(B, "The wanted ground")
            pieces, k, j = _clip(pieces, _left_turning(B[:, :, :2]))
        if not len(B) or not len(pieces):
            raise ValueError("The two grounds do not lie over each other there.")
        z_now, z_want = _at(_planes(A)[i[k]], pieces), _at(_planes(B)[j], pieces)
    r = Result(pieces + o, z_now, z_want, 0.0 if area is None else float(area.area))
    r.figures = _figures(r)
    return r


def _near(T, x0, y0, x1, y1):
    lo, hi = T[:, :, :2].min(axis=1), T[:, :, :2].max(axis=1)
    return T[(lo[:, 0] <= x1) & (hi[:, 0] >= x0) & (lo[:, 1] <= y1) & (hi[:, 1] >= y0)]


def _figures(r: Result) -> dict:
    d = r.now - r.want
    a = np.abs(_area2(r.triangles)) / 2
    cut, fill, above = signed_volumes(a, d)
    level = np.abs(d).max(axis=1) <= 1e-6
    area = float(a.sum())
    return {"cut": float(cut.sum()), "fill": float(fill.sum()), "net": float(cut.sum() - fill.sum()), "area": area,
            "cut area": float(above[~level].sum()), "fill area": float((a - above)[~level].sum()),
            "deepest cut": float(max(d.max(), 0.0)), "highest fill": float(max(-d.min(), 0.0)),
            "mean now": float((a * r.now.mean(axis=1)).sum() / area),
            "mean want": float((a * r.want.mean(axis=1)).sum() / area),
            "flat": bool(np.ptp(r.want) < 1e-9), "missing": max(r.asked - area, 0.0) if r.asked else 0.0}


# ------------------------------------------------------------------------------------------------- telling it
def report(r: Result, now: str, want: str, where: str, title: str = "") -> str:
    f = r.figures
    net = f["net"]
    out = ["Cut and fill" + (f": {title}" if title else ""), "", f"The ground now: {now}", f"Wanted: {want}",
           f"Where: {where}", "", f"Cut (earth to take away): {f['cut']:,.2f} m³",
           f"Fill (earth to bring): {f['fill']:,.2f} m³",
           f"Net: {abs(net):,.2f} m³ " + ("to take off the site" if net > 0.005 else "to bring to the site" if net < -0.005
                                          else "(they balance)"), "",
           f"Area: {f['area']:,.2f} m² (cut on {f['cut area']:,.2f} m², fill on {f['fill area']:,.2f} m²)",
           f"Deepest cut: {f['deepest cut']:,.3f} m", f"Highest fill: {f['highest fill']:,.3f} m"]
    if f["flat"]:
        out.append(f"Cut and fill would balance at level {f['mean now']:,.3f} m")
    if f["missing"] > max(0.01, 1e-6 * r.asked):
        out += ["", f"Not counted: {f['missing']:,.2f} m² of the outline, where there is no ground to compare."]
    out += ["", "Volumes are in place: earth takes more room once it is dug up, and less once it is pressed."]
    return "\n".join(out)


def by_squares(r: Result, size: float = 5.0) -> list:
    """The same volumes for each square of a grid: [(x, y of its middle, area, cut, fill, mean height now, wanted)]."""
    lo, hi = r.triangles.min(axis=(0, 1)), r.triangles.max(axis=(0, 1))
    while np.prod(np.ceil(hi / size) - np.floor(lo / size)) > MAX_SQUARES:
        size *= 2
    gx = np.arange(np.floor(lo[0] / size), np.ceil(hi[0] / size)) * size
    gy = np.arange(np.floor(lo[1] / size), np.ceil(hi[1] / size)) * size
    X, Y = (g.ravel() for g in np.meshgrid(gx, gy))
    o = np.array([X[0], Y[0]])
    T = r.triangles - o
    x, y = X - o[0], Y - o[1]
    squares = np.stack([x, y, x + size, y, x + size, y + size, x, y + size], axis=1).reshape(-1, 4, 2)
    pieces, i, j = _clip(T, squares)
    now = _at(_planes(np.dstack([T, r.now]))[i], pieces)
    want = _at(_planes(np.dstack([T, r.want]))[i], pieces)
    a = np.abs(_area2(pieces)) / 2
    cut, fill, _up = signed_volumes(a, now - want)
    n = len(X)
    S = [np.bincount(j, w, n) for w in (a, cut, fill, a * now.mean(axis=1), a * want.mean(axis=1))]
    return [(X[k] + size / 2, Y[k] + size / 2, S[0][k], S[1][k], S[2][k], S[3][k] / S[0][k], S[4][k] / S[0][k])
            for k in np.flatnonzero(S[0] > 1e-6)]


def save_csv(r: Result, path, offset=(0.0, 0.0, 0.0), size: float = 5.0) -> int:
    """One row for each grid square (real coordinates), and the totals. Returns how many squares."""
    import csv

    rows = by_squares(r, size)
    o = np.asarray(offset, float)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["E", "N", "Area (m2)", "Cut (m3)", "Fill (m3)", "Mean height now", "Mean height wanted"])
        for x, y, a, c, b, zn, zw in rows:
            w.writerow([f"{x + o[0]:.2f}", f"{y + o[1]:.2f}", f"{a:.3f}", f"{c:.3f}", f"{b:.3f}", f"{zn + o[2]:.3f}",
                        f"{zw + o[2]:.3f}"])
        k = r.figures
        w.writerow(["Total", "", f"{k['area']:.3f}", f"{k['cut']:.3f}", f"{k['fill']:.3f}",
                    f"{k['mean now'] + o[2]:.3f}", f"{k['mean want'] + o[2]:.3f}"])
    return len(rows)


def grid_ground(origin, cell, heights) -> tuple:
    """(V, F) through the middles of a grid's cells; *heights* (nx, ny), NaN where there is none."""
    Z = np.asarray(heights, float)
    nx, ny = Z.shape
    X, Y = np.meshgrid(origin[0] + (np.arange(nx) + 0.5) * cell, origin[1] + (np.arange(ny) + 0.5) * cell, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    k = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)).ravel()
    F = np.concatenate([np.column_stack([k, k + ny, k + ny + 1]), np.column_stack([k, k + ny + 1, k + 1])])
    return V, F[np.isfinite(V[F, 2]).all(axis=1)]
