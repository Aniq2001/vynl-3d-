"""Dimensions follow a building that changes shape: its height, a wall pushed or pulled, a corner moved.

A dimension end that sat on a corner (or the middle of an edge) of the building's old shape goes to the same corner (or
middle) of the new shape. Any other end stays where it was put. Moving, turning or scaling a whole building takes its
dimensions along by itself (project.py): a dimension that was changed since the last look is left alone here.

Project keeps the last look in ``_dims_seen`` (look()): buildings and dimensions are replaced, never changed in place
by those edits, so ``is`` tells what changed.
"""
from __future__ import annotations

import numpy as np

from . import dimensions as dims

TOUCH = 0.002  # m: an end this close to a corner or a middle sits on it
MAX_CORNERS = 400  # a shape with more is not searched for one common shift (only compared corner by corner)


def _shape(b) -> tuple:
    return b.polygon, b.solid, getattr(b, "roof", None), float(b.base_z), float(b.roof_z)


def _same(a, b) -> bool:
    (p, s, r, z0, z1), (q, t, u, w0, w1) = _shape(a), _shape(b)
    return p is q and s is t and r is u and z0 == w0 and z1 == w1


def look(prj) -> None:
    """Remember the buildings that have dimensions on them, and those dimensions, as they are now."""
    bids = {d["owner"][1] for d in prj.dimensions if d.get("owner") and d["owner"][0] == "b"}
    prj._dims_seen = ({b.id: b for b in prj.buildings if b.id in bids}, list(prj.dimensions)) if bids else None


def follow(prj) -> None:
    """Move the ends of dimensions on buildings that changed shape since look(), then look again. Never raises."""
    seen = prj.__dict__.get("_dims_seen")
    if seen is None and not prj.dimensions:
        return
    if seen is not None:
        before, known = seen
        same = {id(d) for d in known}
        moved = {}
        for i, d in enumerate(prj.dimensions):
            o = d.get("owner")
            if not o or o[0] != "b" or id(d) not in same or o[1] not in before:
                continue
            bid = o[1]
            if bid not in moved:
                now = prj.building(bid)
                moved[bid] = None if now is None or _same(before[bid], now) else _Moved(before[bid], now)
            if moved[bid] is not None:
                a, b = moved[bid].point(d["a"]), moved[bid].point(d["b"])
                if a is not None or b is not None:
                    prj.dimensions[i] = _with_ends(d, a, b)
    look(prj)


def _with_ends(d: dict, a, b) -> dict:
    a0, b0, off = (np.asarray(d[k], float) for k in ("a", "b", "offset"))
    a, b = a0 if a is None else a, b0 if b is None else b
    if float(np.linalg.norm(b - a)) < 1e-6:  # nothing left to measure: as it was
        return d
    square = dims.offset_towards(a, b, a + off)  # the line stays square to what it measures, as far out as before
    n, n0 = float(np.linalg.norm(square)), float(np.linalg.norm(off))
    if n > 1e-9:
        square = square * (n0 / n)
    return dims.copy_dimension(dict(d, a=a, b=b, offset=square if n > 1e-9 else off))


class _Moved:
    """Where the corners and edge middles of building *old* are on *new*."""

    def __init__(self, old, new):
        from .roofs import whole

        self.P = self.Q = np.zeros((0, 3))  # old corners, and where each is now (a row of NaN: not known)
        try:
            s, t = whole(old), whole(new)
            self.P, self.Q = _corners(s, t, _dragged(old, new))
            self.edges = np.array(sorted({(min(i, j), max(i, j)) for face in s.faces for loop in face
                                          for i, j in zip(loop, loop[1:] + loop[:1]) if i != j}),
                                  np.int64).reshape(-1, 2)
        except Exception:  # noqa: BLE001 - a shape that can't be compared: its dimensions stay where they are
            self.P = self.Q = np.zeros((0, 3))
            self.edges = np.zeros((0, 2), np.int64)

    def point(self, p):
        """The new place of point *p*, or None when it stays."""
        p = np.asarray(p, float)
        if not len(self.P):
            return None
        E = self.edges
        for old, new in ((self.P, self.Q),
                         ((self.P[E[:, 0]] + self.P[E[:, 1]]) / 2.0, (self.Q[E[:, 0]] + self.Q[E[:, 1]]) / 2.0)):
            if not len(old):
                continue
            away = np.linalg.norm(old - p, axis=1)
            i = int(np.argmin(away))
            if away[i] <= TOUCH:
                q = new[i]
                return q.copy() if np.all(np.isfinite(q)) and np.linalg.norm(q - old[i]) > 1e-9 else None
        return None


def _dragged(old, new) -> tuple | None:
    """(the corners of the walls of building *old*, where each is on *new*) when Move on an edge or a corner made *new*
    of *old*, or both of one building: two steps of a drag (edge_things.Stretch.done says where every corner went)."""
    from .project import _solid_of

    s, t = _solid_of(old), _solid_of(new)
    went = [x.kept("moved", lambda: None) for x in (s, t)]
    if went == [None, None]:
        return None
    (a, P), (b, Q) = (w or (x.vertices, x.vertices) for w, x in zip(went, (s, t)))
    if np.array_equal(a, b):
        return P, Q
    return (b, Q) if np.array_equal(s.vertices, b) else None


def _corners(s, t, dragged=None) -> tuple:
    """(corners of solid *s*, where each is on solid *t*; NaN when that can't be told). *dragged*: what is known of them
    already (_dragged)."""
    P, T = np.asarray(s.vertices, float), np.asarray(t.vertices, float)
    if dragged is None:
        Q = _shifted(P, T)
    else:
        from scipy.spatial import cKDTree  # (not at the start of the program: it is slow to load)

        was, now = dragged
        off, i = cKDTree(was).query(P)
        Q, rest = now[i], off >= TOUCH  # (a roof piece has corners of its own)
        Q[rest] = _shifted(P[rest], T[cKDTree(now).query(T)[0] >= TOUCH])
    lost = np.isnan(Q).any(axis=1)
    if lost.any() and len(P) == len(T) and s.faces == t.faces:  # the same corners in the same order (a shaped roof
        Q = T.copy() if dragged is None else np.where(lost[:, None], T, Q)  # stretched)
    return P, Q


def _shifted(P, T) -> np.ndarray:
    """Where the corners *P* are among *T*, when those that are gone all went the same way; NaN for them when not."""
    Q = P.copy()
    if max(len(P), len(T)) > MAX_CORNERS:
        Q[:] = np.nan
        return Q

    def on(A, B):  # which of A are in B
        return (np.linalg.norm(A[:, None] - B[None], axis=2) < TOUCH).any(axis=1) if len(A) and len(B) \
            else np.zeros(len(A), bool)

    gone = ~on(P, T)
    fresh = T[~on(T, P)]
    if not gone.any():
        return Q  # every corner is still there (a recess or a window was added)
    G = P[gone]
    if len(fresh):  # one shift that takes every corner that went to a new one: a height, a wall, a corner
        shifts = fresh - G[0]
        for d in shifts[np.argsort(np.linalg.norm(shifts, axis=1), kind="stable")]:
            if on(G + d, fresh).all():
                Q[gone] = G + d
                return Q
    Q[gone] = np.nan
    return Q
