"""Long profile: the terrain's height along a path seen from above (pure, no window).

* ``sample_profile(V, F, path_xy, step)``: a point every *step* metres along the path, at every path point
  and wherever the path crosses a triangle edge, so the profile is the mesh's own surface (straight between
  samples). Heights are barycentric on the triangle under each point; off the terrain they are NaN. Where
  faces overlap in plan (a vertical kerb or wall, doubled faces) the point takes the first such triangle.
* ``first_terrain_under(terrains, path_xy)``: which of several terrains the path meets first.
* ``profile_csv(data)``: the profile as CSV text.

The triangles near the path are put once into a uniform grid; each path segment only looks at the grid
cells it runs through, so the cost follows the triangles near the path, not the whole terrain."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-9
_MAX_SIDE = 2000  # grid cells along the longer side at most
_CHUNK = 2_000_000  # (point or segment, triangle) pairs tested at a time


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


def _expand(starts, counts):
    """Flat indices start[i] .. start[i] + count[i] - 1 for every i, and the i each belongs to."""
    owner = np.repeat(np.arange(len(counts)), counts)
    off = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(starts, counts) + off, owner


class _Grid:
    """The terrain's triangles whose plan box meets the box *lo*-*hi*, binned in a uniform grid."""

    def __init__(self, V, F, lo, hi):
        self.V, self.F = V, F
        self.empty = True
        if not len(F):
            return
        T = V[F][:, :, :2]
        tmin, tmax = T.min(1), T.max(1)
        near = np.flatnonzero(np.all(tmin <= hi, 1) & np.all(tmax >= lo, 1))
        if not len(near):
            return
        self.empty = False
        self.tri = near
        tmin, tmax = tmin[near], tmax[near]
        size = float(np.median(np.max(tmax - tmin, 1)))
        self.lo = np.maximum(tmin.min(0), lo)
        span = np.maximum(np.minimum(tmax.max(0), hi) - self.lo, 0.0)
        self.h = h = max(size, float(span.max()) / _MAX_SIDE, 1e-6)
        self.nx, self.ny = nx, ny = (np.floor(span / h).astype(np.int64) + 1).tolist()
        pad = 1e-7 * max(1.0, float(span.max()))  # a point a hair past a triangle's box still finds it
        i0 = np.clip(np.floor((tmin - pad - self.lo) / h).astype(np.int64), 0, [nx - 1, ny - 1])
        i1 = np.clip(np.floor((tmax + pad - self.lo) / h).astype(np.int64), 0, [nx - 1, ny - 1])
        cy = i1[:, 1] - i0[:, 1] + 1
        cnt = (i1[:, 0] - i0[:, 0] + 1) * cy
        r, t = _expand(np.zeros(len(cnt), np.int64), cnt)
        cell = (i0[t, 0] + r // cy[t]) * ny + i0[t, 1] + r % cy[t]
        order = np.argsort(cell, kind="stable")
        self.cell_tri = t[order]  # index into self.tri
        counts = np.bincount(cell, minlength=nx * ny)
        self.first = np.cumsum(counts) - counts
        self.count = counts

    def _cells(self, xy):
        g = np.floor((xy - self.lo) / self.h).astype(np.int64)
        ok = (g[:, 0] >= -1) & (g[:, 1] >= -1) & (g[:, 0] <= self.nx) & (g[:, 1] <= self.ny)
        g = np.clip(g, 0, [self.nx - 1, self.ny - 1])
        return g, ok

    def _pairs(self, cells, owner):
        """(owner, triangle index into self.tri) for every triangle binned in each cell."""
        idx, which = _expand(self.first[cells], self.count[cells])
        return owner[which], self.cell_tri[idx]

    def heights(self, xy):
        """Barycentric height at each plan point on the triangle under it (NaN where there is none)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        z = np.full(len(xy), np.nan)
        if self.empty or not len(xy):
            return z
        g, ok = self._cells(xy)
        pts = np.flatnonzero(ok)
        pid, t = self._pairs(g[pts, 0] * self.ny + g[pts, 1], pts)
        for s in range(0, len(pid), _CHUNK):
            self._bary(xy, z, pid[s:s + _CHUNK], t[s:s + _CHUNK])
        return z

    def _bary(self, xy, z, pid, t):
        tri = self.F[self.tri[t]]
        a, b, c = self.V[tri[:, 0]], self.V[tri[:, 1]], self.V[tri[:, 2]]
        v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], xy[pid] - a[:, :2]
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        good = np.abs(den) > 1e-14
        den = np.where(good, den, 1.0)
        w1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / den
        w2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / den
        w0 = 1.0 - w1 - w2
        hit = good & (w0 >= -_EPS) & (w1 >= -_EPS) & (w2 >= -_EPS) & np.isnan(z[pid])
        if hit.any():
            zz = w0 * a[:, 2] + w1 * b[:, 2] + w2 * c[:, 2]
            hp, i = np.unique(pid[hit], return_index=True)
            z[hp] = zz[hit][i]

    def crossings(self, P, cum):
        """Chainages where the path crosses an edge of the binned triangles."""
        if self.empty:
            return np.zeros(0)
        # sample each segment at most one cell apart: a piece that short only runs through the 3 x 3 cells
        # round its start, so those cells hold every triangle the segment can meet
        L = np.diff(cum)
        n = np.where(L > 0, np.ceil(L / self.h).astype(np.int64) + 1, 0)
        k, seg = _expand(np.zeros(len(n), np.int64), n)
        f = k / np.maximum(n[seg] - 1, 1)
        g, ok = self._cells(P[seg] + f[:, None] * (P[seg + 1] - P[seg]))
        g, seg = g[ok], seg[ok]
        dx, dy = np.meshgrid([-1, 0, 1], [-1, 0, 1])
        gx = (g[:, :1] + dx.ravel()).ravel()
        gy = (g[:, 1:] + dy.ravel()).ravel()
        seg = np.repeat(seg, 9)
        inside = (gx >= 0) & (gy >= 0) & (gx < self.nx) & (gy < self.ny)
        sc = np.unique(seg[inside] * (self.nx * self.ny) + gx[inside] * self.ny + gy[inside])
        seg, t = self._pairs(sc % (self.nx * self.ny), sc // (self.nx * self.ny))
        st = np.unique(seg * len(self.tri) + t)
        seg, t = st // len(self.tri), st % len(self.tri)
        out = []
        for s in range(0, len(seg), _CHUNK // 3):
            out.append(self._cross(P, cum, seg[s:s + _CHUNK // 3], t[s:s + _CHUNK // 3]))
        return np.concatenate(out) if out else np.zeros(0)

    def _cross(self, P, cum, seg, t):
        tri = self.F[self.tri[t]]
        E = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        seg = np.tile(seg, 3)
        A, B = self.V[E[:, 0], :2], self.V[E[:, 1], :2]
        p0, p1 = P[seg], P[seg + 1]
        d, e, w = p1 - p0, B - A, A - p0
        Ls = cum[seg + 1] - cum[seg]
        den = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
        ok = np.abs(den) > 1e-15 * Ls * np.hypot(e[:, 0], e[:, 1])
        den = np.where(ok, den, 1.0)
        s = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
        u = (w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]) / den
        good = ok & (s >= -_EPS) & (s <= 1 + _EPS) & (u >= -_EPS) & (u <= 1 + _EPS)
        return cum[seg[good]] + np.clip(s[good], 0, 1) * Ls[good]


def _xy_at(P, cum, ch):
    i = np.clip(np.searchsorted(cum, ch, side="right") - 1, 0, len(P) - 2)
    L = cum[i + 1] - cum[i]
    t = np.where(L > 0, (ch - cum[i]) / np.where(L > 0, L, 1.0), 0.0)
    return P[i] + t[:, None] * (P[i + 1] - P[i])


def _terrain(V, F):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    return V, F


def _grid(V, F, P):
    pad = 1e-6 * max(1.0, float(np.abs(P).max()))
    return _Grid(V, F, P.min(0) - pad, P.max(0) + pad)


def sample_profile(V, F, path_xy, step: float = 1.0) -> ProfileData:
    V, F = _terrain(V, F)
    P, cum = _path(path_xy)
    step = float(step)
    if not step > 0:
        raise ValueError("The profile step must be more than 0.")
    total = cum[-1]
    grid = _grid(V, F, P)
    ch = np.concatenate([np.arange(0.0, total, step), cum, grid.crossings(P, cum)])
    ch = np.sort(np.clip(ch, 0.0, total))
    keep = np.ones(len(ch), bool)
    keep[1:] = np.diff(ch) > 1e-7
    ch = ch[keep]
    ch[-1] = total
    xy = _xy_at(P, cum, ch)
    xy[np.searchsorted(ch, cum - 1e-7).clip(0, len(ch) - 1)] = P  # path points exactly
    return ProfileData(ch, grid.heights(xy), xy, cum.copy(), grid.heights(P))


def first_terrain_under(terrains, path_xy):
    """The key of the first terrain in [(key, V, F), ...] the path meets walking from its start, or None.

    Touching a terrain (at a corner, say) counts as meeting it. A one-point path gives the first terrain
    under that point. Ties go to the terrain listed first."""
    P = np.asarray(path_xy, float).reshape(-1, 2)
    if not len(P):
        return None
    try:
        P, cum = _path(P)
    except ValueError:  # a single point (or all points the same)
        P, cum = P[:1], None
    best, best_key = None, None
    for key, V, F in terrains:
        V, F = _terrain(V, F)
        grid = _grid(V, F, P)
        if grid.empty:
            continue
        if np.isfinite(grid.heights(P[:1]))[0]:
            c = 0.0
        elif cum is None:
            continue
        else:
            x = grid.crossings(P, cum)  # coming onto the terrain from outside crosses one of its edges
            if not len(x):
                continue
            c = float(x.min())
        if best is None or c < best - 1e-9:
            best, best_key = c, key
            if c == 0.0:
                break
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
