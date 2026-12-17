"""Bend, Taper and Twist of models and buildings (no Qt; the window part is ui/shape_tools.py).

Each works along an axis of the box round the selection, from its low end (which stays) to its high end: Bend rolls
it into an arc, Taper makes it narrower or wider, Twist turns it. Long triangles are cut into steps first, so that the
surface can follow. A building becomes a model."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import lines3d as ln
from .compact import weld

AXES = {"x": 0, "y": 1, "z": 2}
MOST = 600_000  # triangles
ACROSS = 12  # at most so many pieces across a twisted face
SOFT = 40.0  # degrees: folds up to this look round after Bend and Twist, so the steps don't show


def sliced(T, UV, tag, axis: int, cuts) -> tuple:
    """Triangles (n, 3, 3) with texture corners *UV* (n, 3, 2) or None cut at each height of *cuts* along *axis*."""
    for h in cuts:
        d = T[:, :, axis] - h
        d = np.where(np.abs(d) < 1e-7, 0.0, d)
        cross = (d.max(axis=1) > 0) & (d.min(axis=1) < 0)
        if not cross.any():
            continue
        data = T if UV is None else np.concatenate([T, UV], axis=2)
        A, e, g = data[cross], d[cross], tag[cross]
        # turn each triangle so that its lone corner (the one on a side by itself, or the one on the line) is first
        s = np.sign(e)
        on = s == 0
        lone = np.where(on.any(axis=1), on.argmax(axis=1),
                        np.argmax(s == -np.sign(s.sum(axis=1))[:, None], axis=1))
        k = (lone[:, None] + np.arange(3)) % 3
        rows = np.arange(len(A))[:, None]
        A, e = A[rows, k], e[rows, k]

        def at(i, j, A=A, e=e):
            lo = np.where((e[:, i] < e[:, j])[:, None], A[:, i], A[:, j])  # (the same sum from both sides of an edge)
            hi = np.where((e[:, i] < e[:, j])[:, None], A[:, j], A[:, i])
            a, b = np.minimum(e[:, i], e[:, j]), np.maximum(e[:, i], e[:, j])
            return lo + (hi - lo) * (-a / (b - a))[:, None]

        z = e[:, 0] == 0
        new, tags = [], []
        if z.any():
            p = at(1, 2)
            new += [np.stack([A[:, 0], A[:, 1], p], 1)[z], np.stack([A[:, 0], p, A[:, 2]], 1)[z]]
            tags += [g[z]] * 2
        if (~z).any():
            with np.errstate(divide="ignore", invalid="ignore"):
                p, q = at(0, 1), at(0, 2)
            new += [np.stack([A[:, 0], p, q], 1)[~z], np.stack([p, A[:, 1], A[:, 2]], 1)[~z],
                    np.stack([p, A[:, 2], q], 1)[~z]]
            tags += [g[~z]] * 3
        new = np.concatenate(new)
        T = np.concatenate([T[~cross], new[:, :, :3]])
        UV = None if UV is None else np.concatenate([UV[~cross], new[:, :, 3:]])
        tag = np.concatenate([tag[~cross], *tags])
        if len(T) > MOST:
            raise ValueError("That would make too many triangles: use fewer steps, or Simplify first.")
    return T, UV, tag


class Warp:
    """One Bend, Taper or Twist of everything inside the box *lo* .. *hi*."""

    def __init__(self, kind: str, lo, hi, axis: str, amount: float, steps: int = 12, toward: str = ""):
        self.kind, self.lo, self.hi = kind, np.asarray(lo, float), np.asarray(hi, float)
        if axis not in AXES or (toward and toward not in AXES):
            raise ValueError("The direction is x (red), y (green) or z (blue, up).")
        self.a = AXES[axis]
        self.long = float(self.hi[self.a] - self.lo[self.a])
        if self.long < 1e-6:
            raise ValueError(f"It has no length along {axis}: choose another direction.")
        others = [i for i in range(3) if i != self.a]
        self.t = AXES[toward] if toward else (2 if self.a != 2 else 0)
        if self.t == self.a:
            raise ValueError("Bend it towards another direction than the one it lies along.")
        self.o = next(i for i in others if i != self.t)
        self.mid = (self.lo + self.hi) / 2
        self.steps = int(np.clip(steps, 1, 200))
        self.amount = float(amount)
        if not math.isfinite(self.amount):
            raise ValueError("Type a number.")
        if kind == "bend":
            if not 0 < abs(self.amount) <= 360:
                raise ValueError("Type an angle between -360 and 360 degrees (not 0).")
            self.angle = math.radians(self.amount)
            self.radius = self.long / self.angle
            half = (self.hi[self.t] - self.lo[self.t]) / 2
            if abs(self.radius) < half * 0.999:
                most = math.degrees(self.long / half)
                raise ValueError(f"That bend is too tight: its inside would fold over. At most {most:.0f} degrees fit, "
                                 "or bend it towards another side.")
        elif kind == "taper":
            if self.amount < 0:
                raise ValueError("Type the size of the far end in percent: 50 is half, 0 a point, 150 wider.")
        elif kind == "twist":
            if not 0 < abs(self.amount) <= 3600:
                raise ValueError("Type an angle in degrees (not 0, at most ten turns).")
            self.angle = math.radians(self.amount)
        else:
            raise ValueError(f"There is no {kind}.")

    def cuts(self) -> list:
        n = 1 if self.kind == "taper" else self.steps
        return [float(self.lo[self.a] + self.long * k / n) for k in range(1, n)]

    def __call__(self, P) -> np.ndarray:
        P = np.asarray(P, float)
        s = (P[..., self.a] - self.lo[self.a]) / self.long
        out = P.copy()
        if self.kind == "bend":
            r = self.radius - (P[..., self.t] - self.mid[self.t])
            phi = s * self.angle
            out[..., self.a] = self.lo[self.a] + r * np.sin(phi)
            out[..., self.t] = self.mid[self.t] + self.radius - r * np.cos(phi)
            return out
        u, v = P[..., self.t] - self.mid[self.t], P[..., self.o] - self.mid[self.o]
        if self.kind == "taper":
            k = 1.0 + (self.amount / 100.0 - 1.0) * s
            out[..., self.t], out[..., self.o] = self.mid[self.t] + u * k, self.mid[self.o] + v * k
            return out
        way = 1.0 if (self.t + 1) % 3 == self.o else -1.0  # anticlockwise seen from the far end
        c, w = np.cos(self.angle * s), np.sin(self.angle * s) * way
        out[..., self.t] = self.mid[self.t] + u * c - v * w
        out[..., self.o] = self.mid[self.o] + u * w + v * c
        return out

    def part(self, p):
        """One mesh part, in the world."""
        F = np.asarray(p.faces, np.int64)
        T = np.asarray(p.vertices, float)[F]
        UV = None if p.uv is None else np.asarray(p.uv, float)[F]
        tag = np.zeros(len(F), np.int64)
        T, UV, tag = sliced(T, UV, tag, self.a, self.cuts())
        if self.kind == "twist":  # a twisted strip is not flat: about square pieces instead of long splinters
            for i in (self.t, self.o):
                wide = float(self.hi[i] - self.lo[i])
                n = int(np.clip(round(wide * self.steps / self.long), 1, ACROSS))
                T, UV, tag = sliced(T, UV, tag, i, [float(self.lo[i] + wide * k / n) for k in range(1, n)])
        V = self(T).reshape(-1, 3)
        V, F, uv = weld(np.round(V, 9), np.arange(len(V)).reshape(-1, 3), None if UV is None else UV.reshape(-1, 2))
        return replace(p, vertices=V, faces=F, uv=uv)

    def run(self, points, closed) -> tuple:
        """One 3D line, cut at the same steps."""
        P = np.asarray(points, float)
        Q = np.vstack([P, P[:1]]) if closed else P
        out = [Q[0]]
        for a, b in zip(Q, Q[1:]):
            d = b[self.a] - a[self.a]
            if abs(d) > 1e-9:
                ts = sorted((h - a[self.a]) / d for h in self.cuts())
                out += [a + t * (b - a) for t in ts if 1e-6 < t < 1 - 1e-6]
            out.append(b)
        out = self(np.array(out))
        return (out[:-1] if closed else out), closed


def box_of(prj, bids, mids) -> tuple:
    from .roofs import whole

    lo, hi = [], []
    for i in bids:
        a, b = whole(prj.building(i)).bounds
        lo.append(a)
        hi.append(b)
    for i in mids:
        a, b = prj.model(i).bounds()
        lo.append(a)
        hi.append(b)
    if not lo:
        raise ValueError("Select a model or a building first.")
    return np.min(lo, axis=0), np.max(hi, axis=0)


def longest(lo, hi) -> str:
    return "xyz"[int(np.argmax(np.subtract(hi, lo)))]


def apply(prj, bids, mids, kind: str, axis: str = "", amount: float = 0.0, steps: int = 12, toward: str = "",
          unique: bool = True) -> dict:
    """Bend, Taper or Twist the things as one. One undo step. {"models": their ids now, "buildings": how many were}."""
    from .smooth_mesh import _instead_of_building, building_model
    from .solid_ops import _keep_near, _OneStep, _set_model_parts, _unique_for

    models = ln._need_free(prj, mids)
    made = [(int(i), building_model(prj, i)) for i in bids]
    lo, hi = box_of(prj, bids, mids)
    warp = Warp(kind, lo, hi, axis or longest(lo, hi), amount, steps, toward)
    total = sum(m.triangles for m in models if not ln.is_lines(m)) + sum(m.triangles for _i, m in made)
    if total > 200_000:
        raise ValueError(f"That is {total:,} triangles, too many for this (at most 200,000). Simplify it first.")
    new = []  # (worked out before anything changes)
    for m in models:
        if ln.is_lines(m):
            new.append((m, ln.line_parts([warp.run(P, c) for P, c in ln.runs_of(m)], ln._colour(m))))
        else:
            new.append((m, [warp.part(replace(p, vertices=m._to_world(p.vertices))) for p in m.parts if len(p.faces)]))
    walls = [(i, m, [warp.part(p) for p in m.parts]) for i, m in made]
    out = []
    with _OneStep(prj):
        if unique:
            _unique_for(prj, bids, mids)
        for m, parts in new:
            if ln.is_lines(m):
                out += ln.swap_models(prj, [m.id], [parts])
                continue
            m = prj.model(m.id)
            _set_model_parts(prj, m, parts)
            V, F = m.world_mesh()
            _keep_near(prj, "m", m.id, (V, F))
            out.append(m.id)
        for i, m, parts in walls:
            out.append(_instead_of_building(prj, i, m, parts))
        if kind != "taper":
            prj.soft_models = {**{i: SOFT for i in out if not ln.is_lines(prj.model(i))}, **prj.soft_models}
    return {"models": out, "buildings": len(walls)}
