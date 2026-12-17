"""Which points of a scan show: a box, or a thin slice (no Qt). Only the view changes, never the points.

A ``Region`` is the space between pairs of parallel planes: three pairs make a box (turned or not), one pair a slice."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CHUNK = 1_000_000


@dataclass(frozen=True)
class Region:
    pairs: tuple  # ((nx, ny, nz), low, high): points with low <= n . p <= high
    text: str = ""  # what it is, for messages

    def holds(self, points) -> np.ndarray:
        """Which of *points* are inside (on a face counts)."""
        P = np.asarray(points, float).reshape(-1, 3)
        out = np.ones(len(P), bool)
        for i in range(0, len(P), CHUNK):
            p = P[i:i + CHUNK]
            for n, lo, hi in self.pairs:
                axis = next((k for k in range(3) if abs(n[k]) == 1.0), None)
                v = p @ np.asarray(n) if axis is None else p[:, axis] * n[axis]
                out[i:i + CHUNK] &= (v >= lo - 1e-9) & (v <= hi + 1e-9)
        return out


def _positive(value, what) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{what} must be more than 0.")
    return v


def box(centre, size, angle_deg: float = 0.0) -> Region:
    """A box of *size* (width, depth, height) round *centre*, turned *angle_deg* counter-clockwise seen from above."""
    c = np.asarray(centre, float)[:3]
    w, d, h = (_positive(v, "Each side of the box") for v in size)
    a = math.radians(float(angle_deg))
    if abs(math.remainder(a, math.pi / 2)) < 1e-12 and abs(math.remainder(a, math.pi)) < 1e-12:
        u, v = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    else:
        u, v = (math.cos(a), math.sin(a), 0.0), (-math.sin(a), math.cos(a), 0.0)
    pairs = []
    for n, s in ((u, w), (v, d), ((0.0, 0.0, 1.0), h)):
        m = float(np.dot(n, c))
        pairs.append((n, m - s / 2, m + s / 2))
    return Region(tuple(pairs), f"a box {w:g} × {d:g} × {h:g} m")


def around(lo, hi, margin: float = 0.5) -> Region:
    """The box from corner *lo* to corner *hi* with *margin* metres more on each side."""
    lo, hi = np.asarray(lo, float)[:3] - margin, np.asarray(hi, float)[:3] + margin
    return box((lo + hi) / 2, np.maximum(hi - lo, 1e-3))


def level_slice(z: float, thickness: float) -> Region:
    """The points within half of *thickness* above and below height *z*."""
    t = _positive(thickness, "The thickness")
    return Region((((0.0, 0.0, 1.0), float(z) - t / 2, float(z) + t / 2),), f"a level slice {t:g} m thick")


def upright_slice(a, b, thickness: float) -> Region:
    """The points near the upright plane through plan points *a* and *b*."""
    t = _positive(thickness, "The thickness")
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        raise ValueError("The two points must be apart from each other.")
    n = (-float(d[1]) / length, float(d[0]) / length, 0.0)
    m = float(np.dot(n[:2], a))
    return Region(((n, m - t / 2, m + t / 2),), f"an upright slice {t:g} m thick")
