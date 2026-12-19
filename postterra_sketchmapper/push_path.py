"""What a wall looks like while it is dragged with Push/Pull, quickly (no Qt; the window's side is ui/smooth_push.py).

Working out a wall with a roof on it takes 20 to 35 ms, too long for every mouse move. But between two turning points
(the wall meets the roof's edge, passes another face...) the shape keeps the same faces and its corners run along straight
lines. So it is worked out at a few distances, and between them the corners are placed along those lines. Two ends are
only used together when they have the very same faces and a third place between them, worked out too, lies on the lines.

What is placed so is only for drawing: the distance the mouse rests at, one that snaps to something, and the real change
at the end are always worked out in full."""
from __future__ import annotations

import numpy as np

from .solid import Solid, mark_key

AHEAD = 0.5  # m: how far in front of the mouse the next shape is worked out
NEAR = 0.15  # m: with less than this left in front, the next one is due
SPAN = 1.2  # m: two ends further apart than this are never used together
ON_LINE = 1e-6  # m: the third place is on the lines


def _marked(s: Solid) -> dict:
    """The softened, hidden and hardened lines of *s* by the numbers of their ends."""
    if not s.marks:
        return {}
    V, out = s.vertices, {}
    for i, j in s.edges():
        kind = s.marks.get(mark_key(V[i], V[j]))
        if kind is not None:
            out[(i, j)] = kind
    return out


class _Shape:
    """One distance worked out in full: (V, F, kinds, solid) as Project.face_push_preview gives them."""
    __slots__ = ("t", "got", "V", "F", "K", "solid", "marks")

    def __init__(self, t, got):
        self.t, self.got = t, got
        self.V, self.F, self.K = (np.asarray(x) for x in got[:3])
        self.solid, self.marks = got[3], _marked(got[3])

    def like(self, other) -> bool:
        """The same faces, corner for corner."""
        return (self.V.shape == other.V.shape and self.solid.vertices.shape == other.solid.vertices.shape
                and np.array_equal(self.F, other.F) and np.array_equal(self.K, other.K)
                and self.solid.faces == other.solid.faces and self.marks == other.marks)


def _between(a: _Shape, b: _Shape, t: float) -> tuple:
    k = (t - a.t) / (b.t - a.t)
    return a.V + (b.V - a.V) * k, a.solid.vertices + (b.solid.vertices - a.solid.vertices) * k


class PushPath:
    """The shapes of one drag. *solve(t)* works one out (it may raise ValueError)."""

    def __init__(self, solve):
        self._solve = solve
        self._done: dict = {}  # distance -> _Shape, or None where there is no such shape
        self._spans: list = []  # (a, b): two ends that may be used together
        self._skip = None  # (from, to): a turning point lies in here: no use looking ahead

    def exact(self, t: float) -> tuple:
        """The shape at *t* worked out in full."""
        t = float(t)
        hit = self._done.get(t)
        if hit is None:
            hit = self._keep(t, self._solve(t))
        return hit.got

    def at(self, t: float) -> tuple:
        """(the shape at *t*, whether it was worked out in full)."""
        t = float(t)
        if self._done.get(t) is None:
            for a, b in self._spans:
                if a.t < t < b.t:
                    V, SV = _between(a, b, t)
                    s = Solid(SV, a.solid.faces)
                    if a.marks:
                        s = s.with_marks({mark_key(SV[i], SV[j]): kind for (i, j), kind in a.marks.items()})
                    return (V, a.F, a.K, s), False
        return self.exact(t), True

    def ahead(self, t: float, way: float) -> bool:
        """Work out one shape in front of the mouse, now at *t* and going *way* (+1 or -1), when one is due; for the
        moments with nothing to do. True when another call is of use."""
        t, way = float(t), 1.0 if way > 0 else -1.0
        for a, b in self._spans:
            if a.t <= t <= b.t and (b.t - t if way > 0 else t - a.t) >= NEAR:
                return False
        if self._skip is not None and self._skip[0] <= t <= self._skip[1]:
            return False
        behind = [s for s in self._done.values() if s is not None and (t - s.t) * way > -1e-9
                  and abs(t - s.t) <= SPAN - AHEAD]
        if not behind:
            return False
        near = min(behind, key=lambda s: abs(s.t - t))
        far = next((s for s in self._done.values() if s is not None and AHEAD * 0.9 <= (s.t - near.t) * way
                    <= SPAN), None)
        if far is None:
            return self._look(near.t + way * AHEAD) is not None or self._blocked(near.t, near.t + way * AHEAD)
        if not far.like(near):
            return self._blocked(near.t, far.t)
        start = max((s for s in behind if s.like(far)), key=lambda s: abs(s.t - far.t))  # as long as it can be
        start = start if abs(start.t - far.t) <= SPAN else near
        lo, hi = sorted((start, far), key=lambda s: s.t)
        third = next((s for s in self._done.values() if s is not None and lo.t + 0.01 < s.t < hi.t - 0.01), None)
        if third is None:
            return self._look((lo.t + hi.t) / 2) is not None or self._blocked(near.t, far.t)
        V, SV = _between(lo, hi, third.t)
        if not third.like(lo) or np.abs(V - third.V).max() > ON_LINE or np.abs(SV - third.solid.vertices).max() > ON_LINE:
            return self._blocked(near.t, far.t)
        self._spans.append((lo, hi))
        return False

    def _keep(self, t, got) -> _Shape:
        if len(self._done) > 60:  # a long drag to and fro: the old ones go
            used = {id(s) for span in self._spans[-4:] for s in span}
            self._spans = self._spans[-4:]
            self._done = {k: s for k, s in self._done.items() if id(s) in used}
        shape = self._done[t] = _Shape(t, got)
        return shape

    def _look(self, t: float):
        t = round(t, 9)
        if t not in self._done:
            try:
                self._keep(t, self._solve(t))
            except ValueError:  # (the wall cannot go there)
                self._done[t] = None
        return self._done[t]

    def _blocked(self, a: float, b: float) -> bool:
        self._skip = (min(a, b), max(a, b))
        return False
