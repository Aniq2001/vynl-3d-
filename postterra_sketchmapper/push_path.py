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

STEPS = (0.12, 0.25, 0.5, 1.0)  # m: how far in front the next shape is worked out: longer while that goes well, shorter
# where the shape turns
NEAR = 0.3  # m: with less than this left in front, the next one is due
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
        """The same faces, corner for corner (the triangles inside a face may be cut another way)."""
        return (self.V.shape == other.V.shape and self.solid.vertices.shape == other.solid.vertices.shape
                and self.F.shape == other.F.shape and np.array_equal(self.K, other.K)
                and self.solid.faces == other.solid.faces and self.marks == other.marks
                and (np.array_equal(self.F, other.F) or (_fits(self, other) and _fits(other, self))))


def _fits(a: _Shape, b: _Shape) -> bool:
    """Whether the triangles of *a*, with their corners where *b* has them, cover the very surface of *b*: none turned
    over, and the same area facing each way."""
    def of(V, F):
        return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) / 2

    here, there, own = of(a.V, a.F), of(b.V, a.F), of(b.V, b.F)
    size = np.linalg.norm(there, axis=1)
    return bool((np.einsum("ij,ij->i", here, there) >= 0).all()
                and abs(size.sum() - np.linalg.norm(own, axis=1).sum()) < 1e-6
                and np.abs(there.sum(axis=0) - own.sum(axis=0)).max() < 1e-6)


def _between(a: _Shape, b: _Shape, t: float) -> tuple:
    k = (t - a.t) / (b.t - a.t)
    return a.V + (b.V - a.V) * k, a.solid.vertices + (b.solid.vertices - a.solid.vertices) * k


class PushPath:
    """The shapes of one drag. *solve(t)* works one out (it may raise ValueError)."""

    def __init__(self, solve):
        self._solve = solve
        self._done: dict = {}  # distance -> _Shape, or None where there is no such shape
        self._spans: list = []  # (a, b): two ends that may be used together
        self._step = 1  # which of STEPS is next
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
        if self._done.get(t) is None and abs(t) > 1e-9:  # (at 0 it is the building as it was)
            for a, b in self._spans:
                if a.t < t < b.t:
                    V, SV = _between(a, b, t)
                    s = Solid(SV, a.solid.faces)
                    if a.marks:
                        s = s.with_marks({mark_key(SV[i], SV[j]): kind for (i, j), kind in a.marks.items()})
                    return (V, a.F, a.K, s), False
        return self.exact(t), True

    def ahead(self, t: float, way: float) -> bool:
        """Work out (at most) one shape in front of the mouse, now at *t* and going *way* (+1 or -1), when one is due; for
        the moments with nothing to do. True when another call is of use."""
        t, way = float(t), 1.0 if way > 0 else -1.0
        start = self._done.get(t)
        for _ in range(len(self._spans)):  # on from the end of the stretches that are known already
            at = t if start is None else start.t
            ends = [b if way > 0 else a for a, b in self._spans if a.t <= at <= b.t and (b.t if way > 0 else a.t) != at]
            if not ends:
                break
            start = max(ends, key=lambda s: s.t * way)
        if start is None or (start.t - t) * way >= NEAR:
            return False
        if self._skip is not None and self._skip[0] <= t <= self._skip[1]:
            return False
        step = STEPS[self._step]
        worked = len(self._done)
        far = self._look(start.t + way * step)
        if len(self._done) != worked:
            return True  # (one at a time: the mouse may have moved meanwhile)
        third = None if far is None or not far.like(start) else self._look(start.t + way * step / 2)
        if len(self._done) != worked:
            return True
        if third is not None and third.like(start):
            V, SV = _between(start, far, third.t)
            if max(np.abs(V - third.V).max(), np.abs(SV - third.solid.vertices).max()) <= ON_LINE:
                self._spans.append((start, far) if way > 0 else (far, start))
                self._step = min(self._step + 1, len(STEPS) - 1)
                return True
        if self._step == 0:  # the turning point itself: past it, on again
            self._skip = tuple(sorted((start.t, start.t + way * step)))
            return False
        self._step -= 1
        return True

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
            except Exception:  # the wall cannot go there; nobody asked for this place, so nothing may go wrong here
                self._done[t] = None
        return self._done[t]
