"""The scan point under the mouse, quickly, in a scan of any size (no Qt).

``PointPicker(points)`` sorts the points into a 3D grid once (about 2 s for 10 million points, on a helper thread in
the window). ``pick`` then only looks at the boxes of the grid the mouse's line of sight passes near, the nearest to the
camera first, and stops behind the first surface it meets: a few thousandths of a second however big the scan is.

The points themselves are not copied: the picker keeps one number for each point (its place in the sorted order)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PER_CELL = 300  # points in a box of the grid, about
MAX_CELLS = 60_000  # boxes with points in them, about: every move of the mouse looks at all of them once
CHUNK = 2_000_000
LOOK_AT = 30_000  # points looked at together, the nearest boxes first
MAX_LOOK = 1_500_000  # points looked at for one move of the mouse at most


@dataclass
class ScanHit:
    point: np.ndarray  # (3,) the point itself, exactly as it is in the scan
    index: int  # its number in the scan
    off: float  # how far it is from the line of sight, as a share of the reach (0 under the mouse, 1 at the edge)
    depth: float  # metres along the line of sight


class PointPicker:
    def __init__(self, points):
        self.points = P = np.asarray(points, float).reshape(-1, 3)
        n = len(P)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for i in range(0, n, CHUNK):
            p = P[i:i + CHUNK]
            p = p[np.isfinite(p).all(axis=1)]
            if len(p):
                lo, hi = np.minimum(lo, p.min(axis=0)), np.maximum(hi, p.max(axis=0))
        if not np.isfinite(lo).all():
            lo = hi = np.zeros(3)
        self.lo = lo
        span = np.maximum(hi - lo, 1e-6)
        self.cell = self._cell_size(P, span)
        self.shape = np.minimum(np.floor(span / self.cell).astype(np.int64) + 1, 2 ** 20)
        key = np.empty(n, np.int64)
        for i in range(0, n, CHUNK):
            key[i:i + CHUNK] = self._key(P[i:i + CHUNK])
        if n and key.max() < 2 ** 31:
            key = key.astype(np.int32)
        order = np.argsort(key, kind="stable")
        key = key[order]
        self.order = order.astype(np.uint32 if n < 2 ** 32 else np.int64)
        del order
        first = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]])) if n else np.zeros(0, np.int64)
        if n and key[0] < 0:  # points without numbers (NaN) are never offered
            first = first[1:]
        self.start = first
        self.count = np.diff(np.append(first, n)) if len(first) else np.zeros(0, np.int64)
        keys = key[first].astype(np.int64)
        i = keys // (self.shape[1] * self.shape[2])
        j = keys // self.shape[2] % self.shape[1]
        k = keys % self.shape[2]
        self.mid = self.lo + (np.column_stack([i, j, k]) + 0.5) * self.cell
        self.radius = float(self.cell) * np.sqrt(3.0) / 2.0

    def _key(self, p):
        good = np.isfinite(p).all(axis=1)
        ijk = np.minimum(((np.where(good[:, None], p, self.lo) - self.lo) / self.cell).astype(np.int64),
                         self.shape - 1)
        return np.where(good, (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2], -1)

    def _cell_size(self, P, span) -> float:
        """A box size that leaves about PER_CELL points in each box that has any (tried on a part of the points)."""
        n = len(P)
        want = float(np.clip(n / PER_CELL, 1, MAX_CELLS))
        S = P[::max(1, n // 200_000)]
        S = S[np.isfinite(S).all(axis=1)]
        lo_, hi_ = float(span.max()) / 4000.0, float(span.max()) * 1.01
        for _ in range(14):
            c = float(np.sqrt(lo_ * hi_))
            used = len(np.unique(((S - self.lo) / c).astype(np.int64) @ np.array([1 << 40, 1 << 20, 1]))) if len(S) else 0
            if used > want:
                lo_ = c
            else:
                hi_ = c
        return max(hi_, 1e-6)

    def pick(self, origin, direction, reach0: float, reach1: float, wall: float | None = None,
             keep=None) -> ScanHit | None:
        """The point offered for a line of sight from *origin* along *direction* (length 1), or None.

        The reach is *reach0* + *reach1* x depth metres at each depth (a few pixels on the screen). Of the points
        within it the nearest surface to the camera counts, and on that surface the point nearest to the mouse.
        *wall*: the depth of a model's surface under the mouse; points behind it can't be seen. *keep*(points) says
        which points are shown (a scan box)."""
        if not len(self.start):
            return None
        o, d = np.asarray(origin, float), np.asarray(direction, float)
        rel = self.mid - o
        t = rel @ d
        near = np.einsum("ij,ij->i", rel, rel) - t * t  # squared distance of each box's middle from the line
        r = self.radius + reach0 + reach1 * np.maximum(t + self.radius, 0.0)
        ok = (near <= r * r) & (t > -self.radius)
        if wall is not None:
            wall = wall + max(0.10, 2.0 * (reach0 + reach1 * max(wall, 0.0)))  # a face drawn just before its points
            ok &= t - self.radius <= wall
        cells = np.flatnonzero(ok)
        if not len(cells):
            return None
        cells = cells[np.argsort(t[cells])]
        best = None  # (surface depth, [(depth, off, index)...])
        looked, i = 0, 0
        counts = self.count[cells]
        while i < len(cells) and looked < MAX_LOOK:
            front = t[cells[i]] - self.radius
            if best is not None and front > best[0] + self.slack(reach0, reach1, best[0]):
                break  # everything from here on is behind the surface already met
            j = i + max(1, int(np.searchsorted(np.cumsum(counts[i:]), LOOK_AT, side="right")))
            idx = np.concatenate([self.order[s:s + c] for s, c in zip(self.start[cells[i:j]], counts[i:j])])
            # far away, the few pixels cover whole boxes of points: every so many of them is enough to choose from
            thin = int(np.clip((reach0 + reach1 * max(front, 0.0)) / self.cell, 0.0, 4.0) ** 2)
            if thin > 1:
                idx = idx[::thin]
            looked += len(idx)
            i = j
            P = self.points[idx]
            q = P - o
            z = q @ d
            off2 = np.einsum("ij,ij->i", q, q) - z * z
            reach = reach0 + reach1 * z
            hit = (z > 0) & (off2 <= reach * reach)
            if wall is not None:
                hit &= z <= wall
            if not hit.any():
                continue
            hit = np.flatnonzero(hit)
            if keep is not None:
                hit = hit[np.asarray(keep(P[hit]), bool)]
                if not len(hit):
                    continue
            rows = (z[hit], np.sqrt(np.maximum(off2[hit], 0.0)) / np.maximum(reach[hit], 1e-12), idx[hit])
            best = rows_join(best, rows)
        if best is None:
            return None
        z, off, idx = best[1]
        on = np.flatnonzero(z <= best[0] + self.slack(reach0, reach1, best[0]))
        k = on[int(np.argmin(off[on]))]
        return ScanHit(self.points[idx[k]].copy(), int(idx[k]), float(off[k]), float(z[k]))

    def in_box(self, lo, hi) -> np.ndarray:
        """The numbers of the points between corners *lo* and *hi*."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        half = self.cell / 2 * (1 + 1e-9)
        cells = np.flatnonzero(((self.mid + half >= lo) & (self.mid - half <= hi)).all(axis=1))
        if not len(cells):
            return np.zeros(0, np.int64)
        idx = np.concatenate([self.order[s:s + c] for s, c in zip(self.start[cells], self.count[cells])])
        P = self.points[idx]
        return idx[((P >= lo) & (P <= hi)).all(axis=1)].astype(np.int64)

    @staticmethod
    def slack(reach0, reach1, depth) -> float:
        """How much further than the nearest point a point may be and still count as the same surface (a floor seen at
        a slant runs away from the camera within the few pixels)."""
        return max(0.10, 6.0 * (reach0 + reach1 * max(float(depth), 0.0)))


def rows_join(best, rows):
    if best is not None:
        rows = tuple(np.concatenate([a, b]) for a, b in zip(best[1], rows))
    return float(rows[0].min()), rows
