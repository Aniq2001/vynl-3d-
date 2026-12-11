"""Long profile: the terrain's height along a path seen from above (pure, no window).

* ``sample_profile(V, F, path_xy, step)``: a point every *step* metres along the path, at every path point
  and wherever the path crosses a triangle edge, so the profile is the mesh's own surface (straight between
  samples). Heights are barycentric on the triangle under each point; off the terrain they are NaN.
* ``first_terrain_under(terrains, path_xy)``: which of several terrains the path meets first.
* ``profile_csv(data)``: the profile as CSV text."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-9


@dataclass
class ProfileData:
    chainage: np.ndarray  # (n,) metres along the path
    z: np.ndarray  # (n,) terrain height, NaN off the terrain
    xy: np.ndarray  # (n, 2) plan position
    vertex_chainage: np.ndarray  # (k,) chainage of each path point
    vertex_z: np.ndarray  # (k,) terrain height at each path point


def _path(path_xy):
    P = np.asarray(path_xy, float).reshape(-1, 2)
    seg = np.hypot(*np.diff(P, axis=0).T) if len(P) > 1 else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if len(P) < 2 or cum[-1] <= 0:
        raise ValueError("A profile needs a path of at least two different points.")
    return P, cum


def _candidates(V, F, P, pad):
    """Triangles whose plan box overlaps the box of some path segment."""
    T = V[F][:, :, :2]
    tmin, tmax = T.min(1), T.max(1)
    hit = np.zeros(len(F), bool)
    for a, b in zip(P[:-1], P[1:]):
        lo, hi = np.minimum(a, b) - pad, np.maximum(a, b) + pad
        hit |= np.all(tmin <= hi, 1) & np.all(tmax >= lo, 1)
    return np.flatnonzero(hit)


def _crossings(V, F, cand, P, cum):
    """Chainages where the path crosses an edge of the candidate triangles."""
    if not len(cand):
        return np.zeros(0)
    Fc = F[cand]
    E = np.sort(np.vstack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), axis=1)
    E = np.unique(E, axis=0)
    A, B = V[E[:, 0], :2], V[E[:, 1], :2]
    emin, emax = np.minimum(A, B), np.maximum(A, B)
    out = []
    for i, (p0, p1) in enumerate(zip(P[:-1], P[1:])):
        L = cum[i + 1] - cum[i]
        if L <= 0:
            continue
        lo, hi = np.minimum(p0, p1) - _EPS, np.maximum(p0, p1) + _EPS
        sel = np.flatnonzero(np.all(emin <= hi, 1) & np.all(emax >= lo, 1))
        if not len(sel):
            continue
        a, e = A[sel], B[sel] - A[sel]
        d = p1 - p0
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        ok = np.abs(den) > 1e-15 * L * np.hypot(e[:, 0], e[:, 1])
        w = a[ok] - p0
        s = (w[:, 0] * e[ok, 1] - w[:, 1] * e[ok, 0]) / den[ok]
        u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den[ok]
        good = (s >= -_EPS) & (s <= 1 + _EPS) & (u >= -_EPS) & (u <= 1 + _EPS)
        out.append(cum[i] + np.clip(s[good], 0, 1) * L)
    return np.concatenate(out) if out else np.zeros(0)


def _locate_heights(V, F, cand, xy):
    """Barycentric height at each plan point on the candidate triangle under it (NaN where there is none)."""
    z = np.full(len(xy), np.nan)
    if not len(cand) or not len(xy):
        return z
    T = V[F[cand]]  # (m, 3, 3)
    tmin, tmax = T[:, :, :2].min(1), T[:, :, :2].max(1)
    size = np.median(np.max(tmax - tmin, 1))
    lo = tmin.min(0)
    span = tmax.max(0) - lo
    h = max(size, float(span.max()) / 2000.0, 1e-6)
    nx, ny = (np.floor(span / h).astype(np.int64) + 1).tolist()
    pad = 1e-7 * max(1.0, float(span.max()))  # a point a hair past a triangle's box still finds it
    i0 = np.maximum(np.floor((tmin - pad - lo) / h).astype(np.int64), 0)
    i1 = np.minimum(np.floor((tmax + pad - lo) / h).astype(np.int64), [nx - 1, ny - 1])
    cx, cy = i1[:, 0] - i0[:, 0] + 1, i1[:, 1] - i0[:, 1] + 1
    cnt = cx * cy
    tri = np.repeat(np.arange(len(T)), cnt)
    r = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    gx = i0[tri, 0] + r // cy[tri]
    gy = i0[tri, 1] + r % cy[tri]
    cell = gx * ny + gy
    order = np.argsort(cell, kind="stable")
    cell_sorted, tri_sorted = cell[order], tri[order]
    first = np.searchsorted(cell_sorted, np.arange(nx * ny))
    last = np.searchsorted(cell_sorted, np.arange(nx * ny), side="right")

    g = np.floor((xy - lo) / h).astype(np.int64)
    # a point on a cell's far side may sit on a triangle registered only up to that line: clamp in range
    inside = np.all(g >= -1, 1) & (g[:, 0] <= nx) & (g[:, 1] <= ny)
    g = np.minimum(np.maximum(g, 0), [nx - 1, ny - 1])
    pc = g[:, 0] * ny + g[:, 1]
    pts = np.flatnonzero(inside)
    n = last[pc[pts]] - first[pc[pts]]
    pid = np.repeat(pts, n)
    off = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    cand_t = tri_sorted[np.repeat(first[pc[pts]], n) + off]
    if not len(pid):
        return z
    a, b, c = T[cand_t, 0], T[cand_t, 1], T[cand_t, 2]
    p = xy[pid]
    v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], p - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    good = np.abs(den) > 1e-14
    den = np.where(good, den, 1.0)
    w1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / den
    w2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / den
    w0 = 1.0 - w1 - w2
    hit = good & (w0 >= -_EPS) & (w1 >= -_EPS) & (w2 >= -_EPS)
    if not hit.any():
        return z
    zz = w0 * a[:, 2] + w1 * b[:, 2] + w2 * c[:, 2]
    hp, idx = np.unique(pid[hit], return_index=True)
    z[hp] = zz[hit][idx]
    return z


def _xy_at(P, cum, ch):
    i = np.clip(np.searchsorted(cum, ch, side="right") - 1, 0, len(P) - 2)
    L = cum[i + 1] - cum[i]
    t = np.where(L > 0, (ch - cum[i]) / np.where(L > 0, L, 1.0), 0.0)
    return P[i] + t[:, None] * (P[i + 1] - P[i])


def _terrain(V, F):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    return V, F


def sample_profile(V, F, path_xy, step: float = 1.0) -> ProfileData:
    V, F = _terrain(V, F)
    P, cum = _path(path_xy)
    step = float(step)
    if not step > 0:
        raise ValueError("The profile step must be more than 0.")
    total = cum[-1]
    cand = _candidates(V, F, P, 1e-6) if len(F) else np.zeros(0, np.int64)
    ch = np.concatenate([np.arange(0.0, total, step), cum, _crossings(V, F, cand, P, cum)])
    ch = np.sort(np.clip(ch, 0.0, total))
    keep = np.ones(len(ch), bool)
    keep[1:] = np.diff(ch) > 1e-7
    ch = ch[keep]
    ch[-1] = total
    xy = _xy_at(P, cum, ch)
    xy[np.searchsorted(ch, cum - 1e-7).clip(0, len(ch) - 1)] = P  # path points exactly
    z = _locate_heights(V, F, cand, xy)
    vz = _locate_heights(V, F, cand, P)
    return ProfileData(ch, z, xy, cum.copy(), vz)


def _first_on(V, F, P, cum):
    """Chainage where the path first is over the terrain, or None."""
    if not len(F):
        return None
    cand = _candidates(V, F, P, 1e-6)
    if not len(cand):
        return None
    if np.isfinite(_locate_heights(V, F, cand, P[:1]))[0]:
        return 0.0
    x = _crossings(V, F, cand, P, cum)  # coming onto the terrain from outside crosses one of its edges
    return float(x.min()) if len(x) else None


def first_terrain_under(terrains, path_xy):
    """The key of the first terrain in [(key, V, F), ...] the path meets walking from its start, or None."""
    P, cum = _path(path_xy)
    best, best_key = None, None
    for key, V, F in terrains:
        V, F = _terrain(V, F)
        c = _first_on(V, F, P, cum)
        if c is not None and (best is None or c < best - 1e-9):
            best, best_key = c, key
    return best_key


def _fmt(v):
    return "" if not np.isfinite(v) else f"{v:.3f}"


def profile_csv(data: ProfileData) -> str:
    """CSV text: chainage_m,height_m,x,y,point (point = the path point's number, 1 up, on its rows)."""
    ch = np.asarray(data.chainage, float)
    mark = [""] * len(ch)
    for n, vc in enumerate(np.asarray(data.vertex_chainage, float), 1):
        i = int(np.argmin(np.abs(ch - vc)))
        if abs(ch[i] - vc) < 1e-6 and not mark[i]:
            mark[i] = str(n)
    rows = ["chainage_m,height_m,x,y,point"]
    for i in range(len(ch)):
        rows.append(f"{ch[i]:.3f},{_fmt(data.z[i])},{data.xy[i, 0]:.3f},{data.xy[i, 1]:.3f},{mark[i]}")
    return "\n".join(rows) + "\n"
