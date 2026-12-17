"""A ring (torus), and Loft: a skin between two or more outlines or curves at different places, turns and sizes, as a
model (no Qt; the window part is ui/more_drawing.py)."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Polygon

from . import lines3d as ln
from .face_make import COLOUR, face_of, plane_of
from .loaders import MeshPart
from .outlines import triangulate_polygon

MAX_SIDES = 360
MAX_SECTIONS = 200
MAX_TRIANGLES = 400_000
TRY = 64  # points compared when two outlines are lined up


def ring_mesh(radius: float, thickness: float, sides: int = 48, around: int = 24) -> tuple:
    """(V, F) of a ring lying flat round (0, 0, 0): *radius* from its middle to the middle of the tube, *thickness*
    the tube's own radius. It stands on z = 0."""
    R, r = float(radius), float(thickness)
    if not (math.isfinite(R) and math.isfinite(r)) or R <= 0 or r <= 0:
        raise ValueError("Both radii of a ring must be more than 0.")
    if r >= R:
        raise ValueError(f"The tube's radius ({r:g} m) must be smaller than the ring's ({R:g} m), or there is no hole.")
    n, k = (int(min(MAX_SIDES, max(3, c))) for c in (sides, around))
    a, b = 2 * math.pi * np.arange(n) / n, 2 * math.pi * np.arange(k) / k
    A, B = np.meshgrid(a, b, indexing="ij")
    d = R + r * np.cos(B)
    V = np.column_stack([(d * np.cos(A)).ravel(), (d * np.sin(A)).ravel(), (r + r * np.sin(B)).ravel()])
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(k), indexing="ij"))
    p, q = i * k + j, ((i + 1) % n) * k + j
    s, t = ((i + 1) % n) * k + (j + 1) % k, i * k + (j + 1) % k
    return V, np.vstack([np.column_stack([p, q, s]), np.column_stack([p, s, t])]).astype(np.int64)


def add_ring(prj, centre, radius: float, thickness: float, sides: int = 48, around: int = 24, normal=None) -> int:
    """A ring as a model with the middle of its foot at *centre*. One undo step."""
    V, F = ring_mesh(radius, thickness, sides, around)
    prj.checkpoint()
    return prj._add_geo_model("Ring", [MeshPart(vertices=V + np.asarray(centre, float), faces=F, color=COLOUR,
                                                name="ring")], "solid").id


# ---------------------------------------------------------------------------------------------- loft
def _sampled(P, closed, t) -> np.ndarray:
    """Points of the run at the shares *t* (0..1) of its length."""
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    s /= s[-1]
    return np.column_stack([np.interp(t, s, Q[:, k]) for k in range(3)])


def _shares(P, closed) -> np.ndarray:
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]) / ln.run_length(P, closed)
    return s[:-1] if closed else s


def _order(sections, around: bool) -> list:
    """The outlines in the order that makes the shortest way through all of them."""
    c = np.array([_sampled(P, k, np.linspace(0, 1, TRY, endpoint=not k)).mean(axis=0) for P, k in sections])
    far = np.linalg.norm(c[:, None] - c[None], axis=2)
    best = None
    for first in range(len(c)):
        path, left, size = [first], set(range(len(c))) - {first}, 0.0
        while left:
            k = min(left, key=lambda x: (far[path[-1], x], x))
            size += far[path[-1], k]
            path.append(k)
            left.discard(k)
        size += far[path[-1], first] if around else 0.0
        if best is None or size < best[0] - 1e-9:
            best = (size, path)
    return best[1]


def _newell(P) -> np.ndarray:
    return np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0)


def _lined_up(ref, P, closed) -> np.ndarray:
    """*P* started (and turned round) so that it twists least from the outline before it, *ref*."""
    t = np.linspace(0, 1, TRY, endpoint=not closed)
    a = _sampled(ref, closed, t)
    a = a - a.mean(axis=0)
    a /= max(float(np.sqrt((a ** 2).sum(axis=1).mean())), 1e-12)

    def cost(q):
        b = _sampled(q, closed, t)
        b = b - b.mean(axis=0)
        b /= max(float(np.sqrt((b ** 2).sum(axis=1).mean())), 1e-12)
        return float(((a - b) ** 2).sum())

    if not closed:
        return min((P, P[::-1]), key=lambda q: float(((_sampled(ref, False, t) - _sampled(q, False, t)) ** 2).sum()))
    turns = [np.roll(q, -k, axis=0) for q in (P, P[::-1]) for k in range(len(P))]
    return min(turns, key=cost)


def _between(rows, steps: int, around: bool) -> np.ndarray:
    """*steps* - 1 more outlines between each two, on smooth curves through all of them (Catmull-Rom)."""
    n = len(rows)
    if steps < 2 or (n < 3 and not around):
        return rows
    out = []
    for i in range(n if around else n - 1):
        p1, p2 = rows[i], rows[(i + 1) % n]
        p0 = rows[i - 1] if (around or i > 0) else 2 * p1 - p2
        p3 = rows[(i + 2) % n] if (around or i + 2 < n) else 2 * p2 - p1
        for k in range(steps):
            t = k / steps
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    if not around:
        out.append(rows[-1])
    return np.array(out)


def _cap(P, base: int) -> np.ndarray:
    """The triangles that fill the closed outline *P* (its corners numbered from *base*), all turned one way; None
    when it is not flat or crosses itself."""
    plane = plane_of(P, tol=1e-4 * max(1.0, float(np.ptp(P, axis=0).max())))
    if plane is None:
        return None
    Q = plane.flat(P)
    poly = Polygon(Q)
    if not poly.is_valid or poly.area < 1e-9:
        return None
    xy = triangulate_polygon(poly).reshape(-1, 2)
    gap = np.linalg.norm(xy[:, None] - Q[None], axis=2)
    i = gap.argmin(axis=1)
    return None if gap[np.arange(len(i)), i].max() > 1e-6 else i.reshape(-1, 3).astype(np.int64) + base


def loft_mesh(sections, around: bool = False, caps: bool = True, steps: int = 1) -> tuple:
    """(V, F, closed solid?) of the skin through the runs *sections* in the order that fits best. *around*: the last
    one joins the first. *caps*: closed outlines are filled at both ends. *steps*: more than 1 bends the skin
    smoothly through three or more outlines, in that many steps between two."""
    sections = [ln.clean_run(P, c) for P, c in sections]
    if len(sections) < 2:
        raise ValueError("Select two or more outlines or curves at different places first.")
    if len(sections) > MAX_SECTIONS:
        raise ValueError(f"That is more than {MAX_SECTIONS} outlines: select fewer.")
    if len({c for _p, c in sections}) > 1:
        raise ValueError("Some of these are closed outlines and some are open curves: use one kind at a time.")
    if around and len(sections) < 3:
        raise ValueError("A loft that closes on itself needs three or more outlines.")
    closed = sections[0][1]
    runs = [sections[k][0] for k in _order(sections, around)]
    for k in range(1, len(runs)):
        runs[k] = _lined_up(runs[k - 1], runs[k], closed)
    if len({len(P) for P in runs}) == 1:  # corner to corner
        rows = np.array(runs)
    else:  # a point on every outline wherever one of them has a corner
        t = np.sort(np.concatenate([_shares(P, closed) for P in runs]))
        t = t[np.concatenate([[True], np.diff(t) > 1e-6])]
        if closed and 1.0 - t[-1] < 1e-6:
            t = t[:-1]
        rows = np.array([_sampled(P, closed, t) for P in runs])
    if min(float(np.abs(a - b).max()) for a, b in zip(rows[:-1], rows[1:])) < 1e-6:
        raise ValueError("Two of these outlines lie exactly on each other: move one of them away.")
    rows = _between(rows, int(min(64, max(1, steps))), around)
    n, k = rows.shape[:2]
    if 2 * n * k > MAX_TRIANGLES:
        raise ValueError("This loft would be too heavy: use fewer steps or simpler outlines.")
    V = rows.reshape(-1, 3)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n if around else n - 1), np.arange(k if closed else k - 1),
                                           indexing="ij"))
    p, q = i * k + j, i * k + (j + 1) % k
    s, t = ((i + 1) % n) * k + (j + 1) % k, ((i + 1) % n) * k + j
    short = np.linalg.norm(V[p] - V[s], axis=1) <= np.linalg.norm(V[q] - V[t], axis=1)
    one = np.where(short[:, None], np.column_stack([p, q, s]), np.column_stack([p, q, t]))
    two = np.where(short[:, None], np.column_stack([p, s, t]), np.column_stack([q, s, t]))
    F = np.vstack([one, two]).astype(np.int64)
    if closed and not around and caps:
        for row, flip in ((0, True), (n - 1, False)):
            P = rows[row]
            cap = _cap(P, row * k)
            if cap is None:  # not flat: a fan from its middle
                V = np.vstack([V, P.mean(axis=0)])
                e = np.arange(k)
                cap = np.column_stack([e + row * k, (e + 1) % k + row * k, np.full(k, len(V) - 1)])
            # the skin's edge runs the other way round along the cap
            edges = {(int(x), int(y)) for x, y in np.vstack([cap[:, [0, 1]], cap[:, [1, 2]], cap[:, [2, 0]]])}
            ahead = any(((m + row * k), (m + 1) % k + row * k) in edges for m in range(k))
            F = np.vstack([F, cap[:, ::-1] if ahead == flip else cap])
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    solid = closed and (around or caps)
    if solid:
        T = V[F]
        if float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) < 0:
            F = F[:, ::-1]
    else:
        F = F[area > 1e-12]
    return V, F, solid


def outlines_of(prj, ids) -> tuple:
    """(runs, the models they come from) of the selected lines and flat faces."""
    runs, used = [], []
    for m in ln._need_free(prj, ids):
        if ln.is_lines(m):
            runs += ln.runs_of(m)
            used.append(m.id)
            continue
        flat = face_of(m)
        if flat is None:
            raise ValueError(f"'{m.name}' is not an outline: loft works on 3D lines, curves and flat faces.")
        plane, poly = flat
        runs.append((plane.world(np.asarray(poly.exterior.coords)[:-1]), True))
        used.append(m.id)
    return runs, used


def add_loft(prj, ids, around: bool = False, caps: bool = True, steps: int = 1, keep: bool = False) -> dict:
    """A skin through the selected outlines as a new model; they go away unless *keep*. One undo step.
    {"id", "solid", "outlines"}."""
    from .solid_ops import _OneStep

    runs, used = outlines_of(prj, ids)
    V, F, solid = loft_mesh(runs, around, caps, steps)
    with _OneStep(prj):
        m = prj._add_geo_model("Loft", [MeshPart(vertices=V, faces=F, color=COLOUR, name="loft")],
                               "solid" if solid else "surface")
        m.layer = prj.model(used[0]).layer
        if not keep:
            prj.remove_items([], used)
    return {"id": m.id, "solid": solid, "outlines": len(runs)}
