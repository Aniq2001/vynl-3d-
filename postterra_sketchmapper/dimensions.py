"""Dimensions that stay in the model (the Dimension tool, ui/extension_tools.py): two measured points, where the
dimension line sits (its offset from them), the building or model it measures, and an optional text.

A dimension is a plain dict, kept in Project.dimensions (saved in the project file, part of undo):
``{"a": [x, y, z], "b": [x, y, z], "offset": [dx, dy, dz], "owner": ["b", id] | ["m", id] | None, "text": ""}``.
The line is drawn from a + offset to b + offset, with extension lines back to the points and a short 45° tick at
each end; the label is the length (``text`` replaces it, ``<>`` in the text stands for the length). An owned
dimension moves, turns, scales and mirrors with its building or model and is deleted with it (project.py).
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import numpy as np

OWNER_TOLERANCE = 0.05  # m: a point this close to a building's or model's surface is on it
EXTEND = 1.05  # the extension lines run this share of the offset, a little past the dimension line
TICK_SHARE, TICK_MIN, TICK_MAX = 0.03, 0.05, 0.4  # tick length: 3 % of the length, held between 5 and 40 cm


def _vec(p) -> np.ndarray:
    return np.asarray(p, float).reshape(3)


def make_dimension(a, b, offset, owner=None, text: str = "") -> dict:
    return {"a": [float(c) for c in _vec(a)], "b": [float(c) for c in _vec(b)],
            "offset": [float(c) for c in _vec(offset)],
            "owner": None if owner is None else [str(owner[0]), int(owner[1])], "text": str(text or "")}


def copy_dimension(d: dict) -> dict:
    out = make_dimension(d["a"], d["b"], d["offset"], d.get("owner"), d.get("text", ""))
    if isinstance(d.get("style"), dict) and d["style"]:  # how it looks, when it has a look of its own
        from .dimension_style import clean

        style = clean(d["style"])
        if style:
            out["style"] = style
    return out


def offset_towards(a, b, p) -> np.ndarray:
    """The part of p - a square to the line AB: where the dimension line sits when the mouse is at *p*."""
    a, b, p = _vec(a), _vec(b), _vec(p)
    ab = b - a
    n = float(np.linalg.norm(ab))
    v = p - a
    if n < 1e-12:
        return v
    u = ab / n
    return v - float(np.dot(v, u)) * u


def _side(u: np.ndarray, o: np.ndarray) -> np.ndarray:
    """A unit vector square to *u* towards the offset (any square one when there is no offset)."""
    n = float(np.linalg.norm(o))
    if n > 1e-12:
        return o / n
    w = np.cross(u, (0.0, 0.0, 1.0))
    if np.linalg.norm(w) < 1e-9:
        w = np.cross(u, (1.0, 0.0, 0.0))
    return w / np.linalg.norm(w)


def dimension_geometry(d: dict) -> tuple:
    """(points (N, 3), segments (K, 2)): the two extension lines, the dimension line and its two ticks."""
    a, b, o = _vec(d["a"]), _vec(d["b"]), _vec(d["offset"])
    ab = b - a
    length = float(np.linalg.norm(ab))
    u = ab / length if length > 1e-12 else np.array([1.0, 0.0, 0.0])
    tick = min(max(TICK_SHARE * length, TICK_MIN), TICK_MAX)
    w = u + _side(u, o)
    w = w / np.linalg.norm(w) * tick / 2.0
    pa, pb = a + o, b + o
    pts = np.array([a, a + o * EXTEND, b, b + o * EXTEND, pa, pb, pa - w, pa + w, pb - w, pb + w], float)
    segs = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], np.int64)
    return pts, segs


def label_point(d: dict) -> np.ndarray:
    """Where the label goes: the middle of the dimension line."""
    return (_vec(d["a"]) + _vec(d["b"])) / 2.0 + _vec(d["offset"])


def length(d: dict) -> float:
    return float(np.linalg.norm(_vec(d["b"]) - _vec(d["a"])))


def dimension_text(d: dict, unit_m: float = 1.0, unit_name: str = "m", decimals: int = 2) -> str:
    """The label: the length in the unit (halves round up, as people expect), or the text with <> for it."""
    value = Decimal(repr(length(d) / float(unit_m))).quantize(Decimal(1).scaleb(-int(decimals)), ROUND_HALF_UP)
    shown = f"{value} {unit_name}".strip()
    text = d.get("text") or ""
    if not text:
        return shown
    return text.replace("<>", shown)


# ---------------------------------------------------------------------------------------------- what it measures
def _point_triangle_distance(p: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Distance from point *p* to each triangle (A[i], B[i], C[i]) (closest point by regions, vectorised)."""
    ab, ac, ap = B - A, C - A, p - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(np.abs(denom) > 1e-30, vb / denom, 0.0)
        w = np.where(np.abs(denom) > 1e-30, vc / denom, 0.0)
        q = A + ab * v[:, None] + ac * w[:, None]  # inside the face
        t_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-30, d1 - d3, 1.0), 0, 1)
        t_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-30, d2 - d6, 1.0), 0, 1)
        t_bc = np.clip((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-30, (d4 - d3) + (d5 - d6), 1.0), 0, 1)
    on_ab = A + ab * t_ab[:, None]
    on_ac = A + ac * t_ac[:, None]
    on_bc = B + (C - B) * t_bc[:, None]
    cand = np.stack([q, on_ab, on_ac, on_bc, A, B, C])
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    dist = np.linalg.norm(cand - p, axis=2)
    dist[0] = np.where(inside, dist[0], np.inf)
    return dist.min(axis=0)


def _near(p: np.ndarray, V: np.ndarray, F: np.ndarray, tol: float) -> bool:
    if not len(F):
        return False
    lo, hi = V.min(axis=0) - tol, V.max(axis=0) + tol
    if np.any(p < lo) or np.any(p > hi):
        return False
    return bool(_point_triangle_distance(p, V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]).min() <= tol)


def building_box(b) -> tuple:
    """(lo, hi) corners of a box round building *b*: its footprint and heights, its solid and its roof piece."""
    x0, y0, x1, y1 = b.polygon.bounds
    zs = [float(b.base_z), float(b.roof_z)] + ([float(b.top_z)] if b.top_z is not None else [])
    lo, hi = np.array([x0, y0, min(zs)], float), np.array([x1, y1, max(zs)], float)
    for s in (b.solid, getattr(getattr(b, "roof", None), "solid", None)):
        if s is not None and len(s.vertices):
            lo, hi = np.minimum(lo, s.vertices.min(axis=0)), np.maximum(hi, s.vertices.max(axis=0))
    return lo, hi


def snap_points_of_building(b) -> tuple:
    """(corners (N, 3), edge middles (M, 3)) of building *b*'s walls and roof piece, for the Dimension tool."""
    from .roofs import whole

    s = whole(b)
    V = np.asarray(s.vertices, float).reshape(-1, 3)
    edges = {(min(i, j), max(i, j)) for face in s.faces for loop in face
             for i, j in zip(loop, loop[1:] + loop[:1]) if i != j}
    E = np.array(sorted(edges), np.int64).reshape(-1, 2)
    if not len(E):
        return np.zeros((0, 3)), np.zeros((0, 3))
    return V[np.unique(E)], (V[E[:, 0]] + V[E[:, 1]]) / 2.0


def snap_point(p, corners, middles, tol: float) -> tuple:
    """The corner nearest to *p* within *tol*, else the nearest edge middle within it, else *p* itself:
    (point, "corner" | "middle" | None)."""
    p = _vec(p)
    for P, kind in ((corners, "corner"), (middles, "middle")):
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P):
            d = np.linalg.norm(P - p, axis=1)
            i = int(np.argmin(d))
            if d[i] <= tol:
                return P[i].copy(), kind
    return p, None


def owner_of(prj, a, b, tol: float = OWNER_TOLERANCE):
    """["b", id] or ["m", id] when both points are on that building's or model's surface, else None."""
    from .roofs import whole

    a, b = _vec(a), _vec(b)
    for bld in prj.buildings:
        lo, hi = building_box(bld)  # far ones are skipped before their triangles are made
        if np.any(np.minimum(a, b) < lo - tol) or np.any(np.maximum(a, b) > hi + tol):
            continue
        V, F, _faces = whole(bld).triangles()  # its walls and its roof piece (roofs.py)
        if _near(a, V, F, tol) and _near(b, V, F, tol):
            return ["b", bld.id]
    for m in prj.models:
        lo, hi = m.bounds()
        if np.any(a < lo - tol) or np.any(a > hi + tol) or np.any(b < lo - tol) or np.any(b > hi + tol):
            continue
        V, F = m.world_mesh()
        if _near(a, V, F, tol) and _near(b, V, F, tol):
            return ["m", m.id]
    return None


def transformed(d: dict, a: np.ndarray) -> dict:
    """*d* under the 4×4 transform *a* (its owner moved, turned, scaled or mirrored)."""
    a = np.asarray(a, float)
    lin, t = a[:3, :3], a[:3, 3]
    return dict(d, a=[float(c) for c in lin @ _vec(d["a"]) + t], b=[float(c) for c in lin @ _vec(d["b"]) + t],
                offset=[float(c) for c in lin @ _vec(d["offset"])])
