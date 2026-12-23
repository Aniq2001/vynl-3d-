"""The corners and lines of a building's roof piece (roofs.py), moved by hand: any type of roof, one corner or one line
at a time. What is moved is the roof as it is seen from above (Net); the slab under it, its eaves and its gable ends are
made again from that, so the roof keeps its thickness. The roof is then hand-made (it has no pitch or ridge height to
type) and keeps its dormers and cuts. No Qt here; Project.move_roof_line puts the piece on."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from functools import cached_property

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from . import edge_moves, roofs
from .roof_complex import _combine_solids
from .solid import FaceError, Solid

SAME = 1e-3  # m: corners this near each other are one
STEP = 0.021  # m: corners at one place this near in height are one (Solid.from_layers joins them too)
FLAT = 1e-4  # m: a face whose corners are this near its plane is flat
UP = 0.05  # a face whose normal points up more than this is on top
SLANTS = [np.array([[1.0, a], [b, 1.0]]) for a, b in ((0, 0), (0, .3), (0, -.3), (.3, 0), (-.3, 0))]  # Net._folded
TOO_FAR = "The roof can't go that far there: its faces would pass through each other"
TOO_LOW = "The roof can't go lower than the top of its walls there"
TAKEN = "There is a corner of the roof there already"


class _Crossed(FaceError):
    """A face would cross itself, seen from above."""


def _plane(P) -> np.ndarray:
    """(a, b, c) of z = a x + b y + c through the points *P*."""
    P = np.asarray(P, float)
    m = P.mean(axis=0)
    ab = np.linalg.lstsq(P[:, :2] - m[:2], P[:, 2] - m[2], rcond=None)[0]
    return np.array([ab[0], ab[1], m[2] - ab @ m[:2]])


def _is_flat(P) -> bool:
    P = np.asarray(P, float)
    m = P.mean(axis=0)  # (round their middle: exact far from 0,0 too)
    ab = np.linalg.lstsq(P[:, :2] - m[:2], P[:, 2] - m[2], rcond=None)[0]
    return bool(np.abs((P[:, :2] - m[:2]) @ ab + m[2] - P[:, 2]).max() < FLAT)


def _area2(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


class Net:
    """A roof seen from above: its corners P (n, 3) and its faces, each [outer loop, *holes] of corner numbers. Where it
    steps up (a saw-tooth) there are corners at one place at several heights. T (n,): how thick it is at each, straight
    down. *ties*: [corner numbers] that go together, the one shown first (a parapet's outer corner, its inner ones)."""

    def __init__(self, P, faces, T, ties=()):
        self.P, self.T = np.asarray(P, float).reshape(-1, 3), np.asarray(T, float).reshape(-1)
        self.ties = [list(map(int, t)) for t in ties]
        self.faces = [[list(map(int, loop)) for loop in face] for face in faces]

    def polygon(self, face) -> Polygon:
        return Polygon(self.P[face[0], :2], [self.P[h, :2] for h in face[1:]])

    @cached_property
    def corners(self) -> list:
        """[corner numbers]: the corners that move as one, at one place: the lip where a steep slope meets a low one
        (they have one underside) is part of the line there, the foot of a saw-tooth is not."""
        out = [list(t) for t in self.ties]
        left = [i for i in range(len(self.P)) if not any(i in t for t in out)]
        while left:
            here = [i for i in left if np.hypot(*(self.P[i, :2] - self.P[left[0], :2])) < SAME]
            left = [i for i in left if i not in here]
            here.sort(key=lambda i: -self.P[i, 2])
            group = [here[0]]
            low = self.P[:, 2] - self.T
            for i in here[1:]:
                if abs(low[group[-1]] - low[i]) > 0.05 and self.P[group[-1], 2] - self.P[i, 2] > STEP:
                    out.append(group)
                    group = []
                group.append(i)
            out.append(group)
        return out

    @cached_property
    def _corner_of(self) -> dict:
        return {i: k for k, ids in enumerate(self.corners) for i in ids}

    @cached_property
    def lines(self) -> list:
        """[(corner, corner)]: places in *corners*, for each line of the roof."""
        out = set()
        for face in self.faces:
            for loop in face:
                for a, b in zip(loop, loop[1:] + loop[:1]):
                    a, b = self._corner_of[a], self._corner_of[b]
                    if a != b and np.hypot(*(self._at(a) - self._at(b))[:2]) > SAME:
                        out.add((min(a, b), max(a, b)))
        return sorted(out)

    def _at(self, k: int) -> np.ndarray:
        """Where corner *k* is seen (the top of a lip)."""
        return self.P[self.corners[k][0]]

    def handles(self) -> tuple:
        """([point], [(point, point)]): what can be taken hold of."""
        return [self._at(k).copy() for k in range(len(self.corners))], [
            (self._at(a).copy(), self._at(b).copy()) for a, b in self.lines]

    def find(self, a, b) -> list | None:
        """The corners (places in *corners*) of the corner at *a* (when *b* is there too) or of the line from *a* to
        *b*, or a part of it; a point under the roof's edge is the one over it. None when nothing is there."""
        a, b = np.asarray(a, float), np.asarray(b, float)

        def near(p):
            best = None
            for k, ids in enumerate(self.corners):
                here = [i for i in ids if np.hypot(*(self.P[i, :2] - p[:2])) < SAME]
                if here and min(self.P[here, 2] - self.T[here]) - STEP < p[2] < max(self.P[here, 2]) + STEP:
                    d = abs(max(self.P[here, 2]) - p[2])
                    best = (d, k) if best is None or d < best[0] else best
            return None if best is None else best[1]

        ka, kb = near(a), near(b)
        if ka is not None and ka == kb:
            return [ka]
        if ka is not None and kb is not None and (min(ka, kb), max(ka, kb)) in self.lines:
            return [ka, kb]
        for i, j in self.lines:  # a part of a line (one that goes over a wall has a point there)
            p, q = self._at(i), self._at(j)
            d, thick = q - p, max(self.T[self.corners[i][0]], self.T[self.corners[j][0]])
            t = [float(np.clip((v - p) @ d / (d @ d), 0.0, 1.0)) for v in (a, b)]
            if all(np.linalg.norm(v[:2] - (p + s * d)[:2]) < SAME and -thick - STEP < v[2] - (p + s * d)[2] < STEP
                   for v, s in zip((a, b), t)):
                return [i, j]
        return None

    # ------------------------------------------------------------------ moving
    def moved(self, corners, delta) -> "Net":
        """The net with *corners* (places in self.corners) moved by *delta*: a face that bends is folded, and a corner
        taken past a line of the roof gets the faces round it made again."""
        delta = np.asarray(delta, float)
        ids = {i for k in corners for i in self.corners[k]}
        try:
            return self._shifted(ids, delta)
        except _Crossed:
            pass
        out = self
        for k in corners:  # one after the other; one that goes past a line is let go of and put down there
            try:
                out = out._shifted(set(self.corners[k]), delta)
            except _Crossed:
                out = out._taken(self.corners[k], delta)
        return out

    def _shifted(self, ids, delta) -> "Net":
        P = self.P.copy()
        over = [i for i in range(len(P)) if i not in ids  # what stands at the same place goes along on the level
                and any(np.hypot(*(P[i, :2] - P[j, :2])) < SAME for j in ids)]
        P[sorted(ids)] += delta
        P[over, :2] += delta[:2]
        moved = set(ids) | set(over)
        if any(np.hypot(*(P[i, :2] - P[j, :2])) < SAME for i in moved for j in range(len(P)) if j not in moved):
            raise FaceError(TAKEN)
        net = Net(P, self._ends(P, moved), self.T, self.ties)
        faces = []
        for face in net.faces:
            faces += net._folded(face) if moved & {i for loop in face for i in loop} else [face]
        net = Net(P, faces, self.T, self.ties)
        net._check()
        return net

    def _ends(self, P, moved) -> list:
        """The faces once the corners *moved* are at *P*: a ridge's end pulled in from a gable gets a hip there, and a
        hip whose top is pulled out over the eaves is gone (a gable)."""
        place = {i: min(j for j in range(len(P)) if np.hypot(*(self.P[i, :2] - self.P[j, :2])) < SAME)
                 for i in range(len(P))}
        edges = [(a, b) for face in self.faces for loop in face for a, b in zip(loop, loop[1:] + loop[:1])]
        inner = {(place[b], place[a]) for a, b in edges}
        rim = [(a, b) for a, b in edges if (place[a], place[b]) not in inner]
        before, after = {b: a for a, b in rim}, {a: b for a, b in rim}

        def width(Q, a, b, c):  # how far c is to the left of a -> b
            return _area2(Q[a], Q[b], Q[c]) / max(float(np.hypot(*(Q[b] - Q[a])[:2])), 1e-9)

        faces = []
        for face in self.faces:
            loop = face[0]
            top = next((k for k in range(3) if (loop[k - 2], loop[k - 1]) in rim), None) if (
                len(face) == 1 and len(loop) == 3 and moved & set(loop)) else None
            if top is not None and loop[top] not in before and width(P, loop[top - 2], loop[top - 1], loop[top]) < SAME:
                continue
            faces.append(face)
        for m in sorted(moved & set(before) & set(after)):
            p, n = before[m], after[m]
            if abs(width(self.P, p, n, m)) < SAME and width(P, p, n, m) > SAME:
                faces.append([[p, n, m]])
        had, has = ({i for face in rows for loop in face for i in loop} for rows in (self.faces, faces))
        if had - has:
            raise _Crossed(TOO_FAR)  # (all the faces at a corner would be gone, and the corner too)
        return faces

    def _check(self) -> None:
        polys = [self.polygon(face) for face in self.faces]
        if any(not p.is_valid or p.area < 1e-6 for p in polys):
            raise _Crossed(TOO_FAR)
        whole = shapely.union_all(polys)
        if not isinstance(whole, Polygon) or sum(p.area for p in polys) - whole.area > 1e-6 * whole.area:
            raise _Crossed(TOO_FAR)

    def _folded(self, face) -> list:
        """*face* as it is when it is flat, else folded (outwards, as a hip is) into flat ones."""
        poly = self.polygon(face)
        if not poly.is_valid or poly.area < 1e-6 or not poly.exterior.is_ccw:
            raise _Crossed(TOO_FAR)
        if _is_flat(self.P[[i for loop in face for i in loop]]):
            return [face]
        ways = [self._outwards(self._triangles(face, m), set()) for m in SLANTS[:1 if sum(map(len, face)) < 5 else 5]]
        ways = [(self._joined(tris), self._under_it(tris)) for tris in ways]  # the simplest, that changes it least
        return min(ways, key=lambda w: (len(w[0]), round(w[1], 6)))[0]

    def _under_it(self, tris: list) -> float:
        """The room under the triangles *tris*."""
        z = self.P[:, 2] - self.P[tris[0][0], 2] if tris else self.P[:, 2]
        return sum(_area2(*self.P[list(t)]) * float(z[list(t)].sum()) for t in tris) / 6.0

    def _triangles(self, face, slant=((1.0, 0.0), (0.0, 1.0))) -> list:
        """*face* cut into triangles (corner numbers, counter-clockwise), as they come with it slanted by the 2x2
        *slant*."""
        if len(face) == 1 and len(face[0]) == 3:
            return [tuple(face[0])]
        ids = [i for loop in face for i in loop]
        out, Q = [], self.P[ids, :2] @ slant
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.transform(
                self.polygon(face), lambda xy: xy @ slant))):
            row = [ids[int(np.argmin(np.hypot(*(Q - xy).T)))] for xy in np.asarray(t.exterior.coords)[:3]]
            row = row if _area2(*self.P[row]) > 0 else row[::-1]
            if len(set(row)) == 3:
                out.append(tuple(row))
        return out

    def _outwards(self, tris: list, keep: set) -> list:
        """*tris* with every fold between two of them that goes in (a valley) laid the other way where it can be; the
        lines in *keep* stay."""
        tris = [tuple(t) for t in tris]
        for _ in range(4 * len(tris) + 4):
            side = {(t[i], t[(i + 1) % 3]): k for k, t in enumerate(tris) for i in range(3)}
            for (a, b), k in side.items():
                n = side.get((b, a))
                if a > b or n is None or frozenset((a, b)) in keep:
                    continue
                c, d = (next(i for i in tris[m] if i not in (a, b)) for m in (k, n))
                if _area2(*self.P[[c, d, b]]) < 1e-9 or _area2(*self.P[[d, c, a]]) < 1e-9:
                    continue  # laid the other way they would lie over each other
                A, B, C, D = self.P[[a, b, c, d]] - self.P[a]
                if float(np.cross(B, C) @ D) > 1e-9 * max(1.0, float(np.abs([B, C, D]).max())) ** 3:  # d over a, b, c
                    tris[k], tris[n] = (c, d, b), (d, c, a)
                    break
            else:
                return tris
        return tris

    def _joined(self, tris: list) -> list:
        """*tris* as faces: those next to each other on one plane are one face."""
        groups = [[t] for t in tris]
        again = True
        while again:
            again = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    mine, other = ({frozenset((t[k], t[(k + 1) % 3])) for t in g for k in range(3)}
                                   for g in (groups[i], groups[j]))
                    if mine & other and _is_flat(self.P[sorted({v for t in groups[i] + groups[j] for v in t})]):
                        loops = _loops(groups[i] + groups[j])
                        if loops is not None:
                            groups[i] += groups.pop(j)
                            again = True
                            break
                if again:
                    break
        return [_loops(g) for g in groups]

    def _taken(self, group, delta) -> "Net":
        """The net with the one corner *group* taken out, the hole closed, and put in again where it goes to."""
        if len(group) > 1 or sum(np.hypot(*(p - self.P[group[0]])[:2]) < SAME for p in self.P) > 1:
            raise FaceError(TOO_FAR)  # (a step in the roof stays between its neighbours)
        m = group[0]
        at = self.P[m] + delta
        tris, keep = [], set()
        for face in self.faces:
            tris += self._triangles(face)
            keep |= {frozenset(e) for loop in face for e in zip(loop, loop[1:] + loop[:1])}
        ring = {t[(t.index(m) + 1) % 3]: t[(t.index(m) + 2) % 3] for t in tris if m in t}
        loop = [next(iter(ring))]
        while ring.get(loop[-1]) not in (None, loop[0]) and len(loop) <= len(ring):
            loop.append(ring[loop[-1]])
        if ring.get(loop[-1]) != loop[0] or len(loop) != len(ring):
            raise FaceError(TOO_FAR)  # on the roof's edge
        tris = [t for t in tris if m not in t]
        fill = self._triangles([loop])
        if not self.polygon([loop]).is_valid:
            raise FaceError(TOO_FAR)
        return self._put_in(tris + fill, {e for e in keep if m not in e}, m, at)

    def _put_in(self, tris: list, keep: set, m: int, at) -> "Net":
        """The net of *tris* with corner *m* put in at *at*, on the triangle there."""
        P = self.P.copy()
        P[m] = at
        for k, t in enumerate(tris):
            w = np.array([_area2(P[t[(i + 1) % 3]], P[t[(i + 2) % 3]], at) for i in range(3)])  # across from corner i
            if w.min() < -1e-9 * w.sum():
                continue
            if sum(v > 1e-6 * w.sum() for v in w) < 2:
                raise FaceError(TAKEN)
            new = [(t[(i + 1) % 3], t[(i + 2) % 3], m) for i in range(3) if w[i] > 1e-6 * w.sum()]
            rest = tris[:k] + tris[k + 1:]
            if len(new) == 2:  # on a line: the face on its other side is cut too
                i = int(np.argmin(w))
                a, b = t[(i + 1) % 3], t[(i + 2) % 3]
                other = next((o for o in rest if a in o and b in o), None)
                if other is None:
                    raise FaceError(TOO_FAR)
                rest.remove(other)
                c = next(v for v in other if v not in (a, b))
                new += [(c, b, m), (a, c, m)]
                keep = keep - {frozenset((a, b))} | {frozenset((a, m)), frozenset((m, b))}
            net = Net(P, [], self.T, self.ties)
            net.faces = net._joined(net._outwards(rest + new, keep))
            net._check()
            return net
        raise FaceError(TOO_FAR)

    def with_point(self, p) -> tuple:
        """(the net with one more corner at *p*, on the face there; find's answer for that corner)."""
        net = self._with_point(p)
        return net, [k for k, ids in enumerate(net.corners) if len(net.P) - 1 in ids]

    def _with_point(self, p) -> "Net":
        xy = np.asarray(p, float)[:2]
        face = next((f for f in self.faces if self.polygon(f).buffer(-SAME).contains(Point(xy))), None)
        if face is None:
            raise FaceError("Pick a point on the roof.")
        a, b, c = _plane(self.P[face[0]] - [*xy, 0.0])
        thick = _plane(np.column_stack([self.P[face[0], :2] - xy, self.T[face[0]]]))[2]
        net = Net(np.vstack([self.P, [*xy, c]]), self.faces, np.append(self.T, thick), self.ties)
        m = len(self.P)
        others = [f for f in self.faces if f is not face]
        tris = self._triangles(face)
        for k, t in enumerate(tris):
            if all(_area2(self.P[t[i]], self.P[t[(i + 1) % 3]], xy) > -1e-9 for i in range(3)):
                new = [(t[i], t[(i + 1) % 3], m) for i in range(3)
                       if _area2(self.P[t[i]], self.P[t[(i + 1) % 3]], xy) > 1e-7]
                rest = tris[:k] + tris[k + 1:]
                if len(new) == 2:  # on a cut between two of the face's triangles
                    i = next(i for i in range(3) if _area2(self.P[t[i]], self.P[t[(i + 1) % 3]], xy) <= 1e-7)
                    u, v = t[i], t[(i + 1) % 3]
                    o = next(o for o in rest if u in o and v in o)
                    rest.remove(o)
                    w = next(q for q in o if q not in (u, v))
                    new += [(w, v, m), (u, w, m)]
                net.faces = others + [[list(q)] for q in rest + new]
                return net
        raise FaceError("Pick a point on the roof.")

    # ------------------------------------------------------------------ the roof from it
    def solid(self, walls: Polygon, eave: float) -> Solid:
        """The roof with this net on top, sitting on the walls' top *walls* at *eave*."""
        at = np.array([*self.P[:, :2].mean(axis=0), 0.0])  # worked out round its middle: exact far from 0,0 too
        near = Net(self.P - at, self.faces, self.T)
        walls = shapely.transform(walls, lambda xy: xy - at[:2])
        top, unders = [], []
        for face in near.faces:
            ids = [i for loop in face for i in loop]
            top.append((near.polygon(face), _plane(near.P[ids])))
            unders.append(tuple(_plane(near.P[ids] - np.column_stack([np.zeros((len(ids), 2)), self.T[ids]]))))
        whole = shapely.union_all([p for p, _ in top])
        if not isinstance(whole, Polygon):
            raise FaceError(TOO_FAR)
        eave = float(eave)
        seat = (0.0, 0.0, eave)
        bottom, low = [(p, seat) for p in _parts(whole.intersection(walls))], []
        past = whole.difference(walls)
        for (p, (a, b, c)), under in zip(top, unders):
            for q in _parts(p.intersection(walls)):  # an edge of the roof over the walls: a slab there, set into them
                xy = np.asarray(q.exterior.coords)
                z = xy @ (a, b) + c
                if z.min() < eave - SAME:
                    raise FaceError(TOO_LOW)
                if z.min() < eave + STEP:
                    part = _under(q, (a, b, c), eave + 2 * STEP)
                    low += [(r, under) for r in _parts(part)]
            bottom += [(q, under) for q in _parts(p.intersection(past))]
        if low:
            out = shapely.union_all([p for p, _ in low])
            bottom = low + [(q, seat) for q in _parts(whole.intersection(walls).difference(out))] + [
                b for b in bottom if b[1] is not seat]
        try:
            s = Solid.from_layers(whole, top, bottom)
        except FaceError as e:
            raise FaceError(TOO_LOW if "underside" in str(e) else str(e)) from None
        if not s.is_closed() or s.volume() <= 0:
            raise FaceError(TOO_FAR)
        return s.transformed(np.block([[np.eye(3), at[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))

    def transformed(self, a) -> "Net":
        """Moved, turned about the blue axis, scaled or mirrored by the 4x4 *a*."""
        a = np.asarray(a, float)
        faces = self.faces
        if np.linalg.det(a[:2, :2]) < 0:
            faces = [[loop[::-1] for loop in face] for face in faces]
        return Net(self.P @ a[:3, :3].T + a[:3, 3], faces, self.T * abs(float(a[2, 2])), self.ties)

    def to_dict(self) -> dict:
        return {"points": self.P.tolist(), "faces": self.faces, "thick": self.T.tolist(), "ties": self.ties}

    @classmethod
    def from_dict(cls, d) -> "Net":
        return cls(d["points"], d["faces"], d["thick"], d.get("ties") or ())


class Tiers:
    """A roof with smaller ones over it (Multi-Tier): the net of the lowest, and for each one over it (its net, the
    corners of the lowest round the foot of its walls, the height it sits at)."""

    def __init__(self, low: Net, over):
        self.low, self.over = low, [(net, list(map(int, foot)), float(z)) for net, foot, z in over]

    @property
    def nets(self) -> list:
        return [self.low, *(net for net, _foot, _z in self.over)]

    @property
    def P(self) -> np.ndarray:
        return np.vstack([net.P for net in self.nets])

    def handles(self) -> tuple:
        got = [net.handles() for net in self.nets]
        return [p for pts, _ in got for p in pts], [q for _, lines in got for q in lines]

    def find(self, a, b):
        return next(((k, c) for k, net in enumerate(self.nets) for c in [net.find(a, b)] if c is not None), None)

    def moved(self, corners, delta) -> "Tiers":
        k, corners = corners
        nets = self.nets
        nets[k] = nets[k].moved(corners, delta)
        return self._with(nets)

    def _with(self, nets) -> "Tiers":
        return Tiers(nets[0], [(net, foot, z) for net, (_n, foot, z) in zip(nets[1:], self.over)])

    def with_point(self, p) -> tuple:
        """(the roof with one more corner at *p*, on the slope there; find's answer for that corner)."""
        p, nets = np.asarray(p, float), self.nets
        for k, net in enumerate(nets):
            for face in net.faces[:len(net.faces) - (len(self.over) if k == 0 else 0)]:  # (not where another stands)
                ids = [i for loop in face for i in loop]
                if net.polygon(face).contains(Point(p[:2])) and abs(_plane(net.P[ids] - [*p[:2], 0.0])[2] - p[2]) < 0.05:
                    nets[k], corners = net.with_point(p)
                    return self._with(nets), (k, corners)
        raise FaceError("Pick a point on the roof.")

    def _check(self) -> None:
        """The slopes of the lowest stay under the roofs over it."""
        for net, foot, _z in self.over:
            unders = [(net.polygon(face), _plane(net.P[ids] - np.column_stack([np.zeros((len(ids), 2)), net.T[ids]])))
                      for face in net.faces for ids in [[i for loop in face for i in loop]]]
            if not shapely.union_all([p for p, _ in unders]).buffer(SAME).contains(Polygon(self.low.P[foot, :2])):
                raise FaceError(TOO_FAR)
            for face in self.low.faces:
                p, top = self.low.polygon(face), _plane(self.low.P[[i for loop in face for i in loop]])
                if set(face[0]) == set(foot):
                    continue
                for q, under in unders:
                    for r in _parts(p.intersection(q)):
                        xy = np.asarray(r.exterior.coords)
                        if (xy @ (top - under)[:2] + (top - under)[2]).max() > SAME:
                            raise FaceError(TOO_FAR)

    def solid(self, walls: Polygon, eave: float) -> Solid:
        self._check()
        out, more = self.low.solid(walls, eave), []
        for net, foot, z in self.over:
            under = Polygon(self.low.P[foot, :2])
            base = float(self.low.P[foot, 2].min()) - 0.02  # (into the roof under it)
            if not under.is_valid or under.area < 1e-3 or base > z - 0.02:
                raise FaceError(TOO_FAR)
            more += [Solid.from_prism(under, base, z), net.solid(under, z)]
        return _combine_solids(out, more)

    def transformed(self, a) -> "Tiers":
        return Tiers(self.low.transformed(a), [(net.transformed(a), foot, float(a[2][2]) * z + float(a[2][3]))
                                               for net, foot, z in self.over])

    def to_dict(self) -> dict:
        return {"low": self.low.to_dict(), "over": [[net.to_dict(), foot, z] for net, foot, z in self.over]}

    @classmethod
    def from_dict(cls, d) -> "Tiers":
        return cls(Net.from_dict(d["low"]), [(Net.from_dict(net), foot, z) for net, foot, z in d["over"]])


def _parts(g) -> list:
    return [p for p in shapely.get_parts(g) if isinstance(p, Polygon) and p.area > 1e-8]


def _under(p: Polygon, abc, z: float):
    """The part of *p* where the plane *abc* is lower than *z*."""
    g, c = np.asarray(abc[:2], float), float(abc[2])
    size = float(np.hypot(*g))
    if size < 1e-9:
        return p if c < z else Polygon()
    n = g / size
    m = n * (z - c) / size  # on the line where the plane is *z* high
    t, far = np.array([-n[1], n[0]]), 1e4
    return p.intersection(Polygon([m + t * far, m - t * far, m - t * far - n * far, m + t * far - n * far]))


def _tidied(net: Net) -> Net:
    """*net* with its hips going to its corners: over the eaves of a roof that isn't square a hip comes out a little
    beside the corner, as a point of its own on the eave (one hand of a drag would only bend the edge there)."""
    whole = shapely.union_all([net.polygon(face) for face in net.faces])
    ring = np.asarray(whole.exterior.coords)[:-1]
    num = [int(np.argmin(np.hypot(*(net.P[:, :2] - p).T))) for p in ring]
    n, to = len(num), {}
    for k, i in enumerate(num):
        a, p, b = net.P[num[k - 1]], net.P[i], net.P[num[(k + 1) % n]]
        if abs(_area2(a, p, b)) > SAME * float(np.hypot(*(b - a)[:2])):
            continue  # a corner itself
        d, j = min((float(np.hypot(*(q - p)[:2])), j) for q, j in ((a, num[k - 1]), (b, num[(k + 1) % n])))
        if d < 1.0 and abs(net.P[j, 2] - p[2]) < 0.3 and j not in to:
            to[i] = j
    if not to:
        return net
    faces = []
    for face in net.faces:
        loops = []
        for loop in face:
            loop = [to.get(i, i) for i in loop]
            loops.append([i for i, before in zip(loop, loop[-1:] + loop[:-1]) if i != before])
        if len(loops[0]) >= 3:
            faces.append(loops)
    left = sorted({i for face in faces for loop in face for i in loop})
    out = Net(net.P[left], [[[left.index(i) for i in loop] for loop in face] for face in faces], net.T[left])
    ok = all(len(set(loop)) == len(loop) >= 3 for face in out.faces for loop in face) and all(
        _is_flat(out.P[[i for loop in face for i in loop]]) for face in out.faces)
    try:
        out._check()
    except FaceError:
        ok = False
    return out if ok else net


def _loops(tris) -> list | None:
    """[outer loop, *holes] round *tris*, or None when they only touch at a corner."""
    edges = {(t[i], t[(i + 1) % 3]) for t in tris for i in range(3)}
    after = [(a, b) for a, b in edges if (b, a) not in edges]
    if len({a for a, _b in after}) < len(after):
        return None
    after, loops = dict(after), []
    while after:
        a, b = after.popitem()
        loop = [a]
        while b != a:
            loop.append(b)
            b = after.pop(b)
        loops.append(loop)
    return loops if len(loops) == 1 else None


# =========================================================================== a roof piece
def _tops(s: Solid) -> list:
    """[[face]]: the faces of *s* that look up, those joined by a line together (the roof, a roof over it), the lowest
    first."""
    N = s.normals()
    groups = []
    for f in range(len(s.faces)):
        if N[f][2] > UP:
            corners = {i for loop in s.faces[f] for i in loop}
            mine = [g for g in groups if g[1] & corners]
            groups = [g for g in groups if g not in mine] + [
                ([f, *(k for g in mine for k in g[0])], corners.union(*(g[1] for g in mine)))]
    return [sorted(g[0]) for g in sorted(groups, key=lambda g: min(s.vertices[i, 2] for i in g[1]))]


def _tiers_of(s: Solid, walls: Polygon, thickness: float):
    """The Net of the roof *s*, or its Tiers when it has smaller roofs over it; None when it is neither."""
    tops = _tops(s)
    net = _net_of_solid(s, walls, [f for g in tops for f in g], thickness)
    if net is not None or len(tops) < 2:
        return net
    low = _net_of_solid(s, walls, tops[0], thickness)
    if low is None:
        return None
    whole = shapely.union_all([low.polygon(face) for face in low.faces])
    holes, over = [Polygon(ring) for ring in whole.interiors], []
    for g in tops[1:]:
        cap = shapely.union_all([Polygon(s.vertices[s.faces[f][0], :2]).buffer(0) for f in g])
        hole = max(holes, key=lambda h: h.intersection(cap).area, default=None)
        net = None if hole is None else _net_of_solid(s, hole, g, thickness)
        if net is None:
            return None
        foot = [int(np.argmin(np.hypot(*(low.P[:, :2] - p).T))) for p in np.asarray(
            orient(hole, 1.0).exterior.coords)[:-1]]
        top = {i for f in g for loop in s.faces[f] for i in loop}
        z = [float(p[2]) for i, p in enumerate(s.vertices) if i not in top and p[2] < net.P[:, 2].max()
             and hole.exterior.distance(Point(p[:2])) < SAME]
        over.append((net, foot, max(z)))  # the top of the walls it stands on
    if len(over) != len(holes):
        return None
    return Tiers(Net(low.P, low.faces + [[foot] for _net, foot, _z in over], low.T), over)


def _net_of_solid(s: Solid, walls: Polygon, tops: list, thickness: float) -> Net | None:
    """The net of the roof with the faces *tops* of *s* on top, or None when a part of it is over another."""
    faces = [[list(loop) for loop in s.faces[f]] for f in tops]
    if not faces:
        return None
    V = s.vertices
    used = sorted({i for face in faces for loop in face for i in loop})
    num, P = {}, []
    for i in used:  # corners a hair apart in height are one
        k = next((k for k, p in enumerate(P)
                  if np.hypot(*(p[:2] - V[i, :2])) < SAME and abs(p[2] - V[i, 2]) < STEP), None)
        if k is None:
            k = len(P)
            P.append(V[i].copy())
        num[i] = k
    P = np.array(P)
    faces = [[[num[i] for i in loop] for loop in face] for face in faces]
    through = Counter()  # points a line only goes through (where it is over a wall) are no corners
    seen = Counter()
    for face in faces:
        for loop in face:
            for a, b, c in zip(loop[-1:] + loop[:-1], loop, loop[1:] + loop[:1]):
                d = P[c] - P[a]
                seen[b] += 1
                through[b] += bool(np.linalg.norm(np.cross(P[b] - P[a], d)) < SAME * max(np.linalg.norm(d), 1e-9))
    gone = {i for i in seen if through[i] == seen[i]}
    faces = [[[i for i in loop if i not in gone] for loop in face] for face in faces]
    if any(len(loop) < 3 for face in faces for loop in face):
        return None
    left = sorted({i for face in faces for loop in face for i in loop})
    faces = [[[left.index(i) for i in loop] for loop in face] for face in faces]
    net = Net(P[left], faces, np.zeros(len(left)))
    polys = [net.polygon(face) for face in faces]
    if any(not p.is_valid or not p.exterior.is_ccw for p in polys):
        return None
    whole = shapely.union_all(polys)
    if not isinstance(whole, Polygon) or sum(p.area for p in polys) - whole.area > 1e-4 * whole.area:
        return None
    steep = [[] for _ in net.P]  # the slab is as thick square to every slope: straight down it is this much more
    for face in faces:
        ids = [i for loop in face for i in loop]
        a, b, _c = _plane(net.P[ids])
        for i in ids:
            steep[i].append(math.sqrt(1.0 + a * a + b * b))
    steep = np.array([np.mean(v) for v in steep])
    thick = []  # measured where the underside shows: past the walls
    for p, more in zip(net.P, steep):
        if whole.exterior.distance(Point(p[:2])) < SAME and walls.distance(Point(p[:2])) > SAME:
            z = V[np.hypot(*(V[:, :2] - p[:2]).T) < SAME, 2]
            thick.append(float(p[2] - z[z > p[2] - 5.0 * more * thickness].min()) / more)
    return _tidied(Net(net.P, net.faces, steep * (float(np.median(thick)) if thick else float(thickness))))


def _parapet(net: Net) -> Net:
    """*net* of a flat roof with a parapet: the corners inside it go with the outer one next to them."""
    ring = next((face for face in net.faces if len(face) == 2), None)
    if ring is None:
        return net
    ties = {i: [i] for i in ring[0]}
    for i in range(len(net.P)):
        if i not in ties:
            ties[min(ring[0], key=lambda j: float(np.hypot(*(net.P[i, :2] - net.P[j, :2]))))].append(i)
    return Net(net.P, net.faces, net.T, ties.values())


def _home(piece) -> tuple:
    """(*piece* set round 0,0 and square to the axes, the 4x4 there, the 4x4 back), or (piece, None, None) when it
    stands so (roofs.own_frame): the roof is worked on there."""
    way = roofs.own_frame(piece.outline)
    if way is None:
        return piece, None, None
    there, back = way

    def make():
        return piece.set_at(roofs.in_own_frame(piece.outline, there), there), there, back
    return piece.solid.kept(f"roof_home:{_key(piece)}", make)


def _key(piece) -> str:
    return f"{hash(piece.outline.wkb)}:{piece.eave}:{piece.parametric or bool(piece.spec.extra.get('net'))}"


def _read(d: dict):
    return (Tiers if "low" in d else Net).from_dict(d)


def net_of(piece):
    """The Net (or Tiers) of *piece* without its dormers and cuts; None for a roof that has none (one shaped by
    Push/Pull so that it isn't a slab): its corners move as those of any solid."""
    def make():
        home, _there, back = _home(piece)
        if back is None:
            try:
                return _net_of(piece)
            except (FaceError, shapely.errors.ShapelyError):
                return None
        net = net_of(home)
        return None if net is None else net.transformed(back)
    return piece.solid.kept(f"roof_net:{_key(piece)}", make)


def _is_net_of(net, piece, s=None) -> bool:
    """Whether *net* makes the roof *s* again on *piece*'s walls (None: whether it makes one there)."""
    try:
        again = net.solid(piece.outline, piece.eave)
    except FaceError:
        return False
    if s is None:
        return True
    lo, hi = (np.abs(f(again.vertices, axis=0) - f(s.vertices, axis=0)).max() for f in (np.min, np.max))
    return bool(max(lo, hi) < 0.1 and abs(again.volume() - s.volume()) < 0.04 * s.volume())


def _net_of(piece):
    s = piece.solid
    if piece.spec.extra.get("net"):
        net = _read(piece.spec.extra["net"])
        for n in net.nets if isinstance(net, Tiers) else [net]:
            n.P[:, :2] = roofs.evened(n.P[:, :2])
        plain = not s.zones and not piece.spec.extra.get("addons")
        if all(np.linalg.norm(s.vertices - p, axis=1).min() < SAME for p in net.P) and _is_net_of(
                net, piece, s if plain else None):
            return net  # (a wall pushed out under it can make it another roof)
    made = piece.parametric and bool(s.zones or piece.spec.extra.get("addons"))
    if made:  # what it was before the cuts and the dormers in it
        plain = {k: v for k, v in piece.spec.extra.items() if k != "addons"}
        try:
            s = roofs.build(replace(piece.spec, extra=plain), piece.outline, piece.eave).solid
        except FaceError:
            return None
    elif s.zones:
        return None
    elif piece.spec.extra.get("addons"):
        s = roofs.clear_roof_addons(piece).solid
    net = _tiers_of(s, piece.outline, piece.spec.thickness)
    if net is None:
        return None
    if made and any(np.linalg.norm(piece.solid.vertices - p, axis=1).min() >= SAME for p in net.P):
        return None  # (made bigger or smaller: not all of its settings go with that, a mansard's bend stays 1.2 m in)
    if piece.spec.kind == "flat" and piece.spec.parapet:
        net = _parapet(net)
    return net if _is_net_of(net, piece, s) else None


def kept_net(d: dict, a) -> dict | None:
    """RoofSpec.extra["net"] of a roof moved by the 4x4 *a* (roofs._spec_transformed); None when it is tilted."""
    a = np.asarray(a, float)
    if np.abs(a[2, :2]).max() > 1e-9 or np.abs(a[:2, 2]).max() > 1e-9 or a[2, 2] <= 0:
        return None
    return _read(d).transformed(a).to_dict()


def came_from(old, new) -> dict:
    """{face of new.solid: the face of old.solid it was}: for the sloping faces of the roof *old* once a corner or a
    line of it was moved (*new*, from moved): both halves of a folded face, a slope that is much steeper now. The paint
    goes along by it."""
    n0, n1 = net_of(old), net_of(new)
    if n0 is None or n1 is None:
        return {}
    a0, a1 = (n.nets if isinstance(n, Tiers) else [n] for n in (n0, n1))
    if len(a0) != len(a1):
        return {}
    was, now, out = _seen_faces(old.solid, a0), _seen_faces(new.solid, a1), {}
    for f, (k, j) in now.items():
        before, after = a0[k], a1[k]
        polys = [before.polygon(face) for face in before.faces]
        there = Net(np.vstack([before.P, after.P[len(before.P):]]), [], ()).polygon(after.faces[j])  # as it was
        if not there.is_valid or there.area < 1e-6:
            there = after.polygon(after.faces[j])
        over = [p.intersection(there).area if p.is_valid else 0.0 for p in polys]
        mine = [g for g, at in was.items() if at == (k, int(np.argmax(over)))]
        if max(over) > 0 and mine:
            c = new.solid.centroid(f)
            out[f] = min(mine, key=lambda g: float(np.linalg.norm(old.solid.centroid(g) - c)))
    return out


def _seen_faces(s: Solid, nets: list) -> dict:
    """{face of *s*: (net, face of it)} for its faces that are a net's."""
    polys = [(k, j, net.polygon(face), _plane(net.P[[i for loop in face for i in loop]] - [*net.P[0, :2], 0.0]),
              net.P[0]) for k, net in enumerate(nets) for j, face in enumerate(net.faces)]
    N, out = s.normals(), {}
    for f, face in enumerate(s.faces):
        if N[f][2] <= UP:
            continue
        p = Polygon(s.vertices[face[0], :2], [s.vertices[h, :2] for h in face[1:]])
        if not p.is_valid or p.area < 1e-8:
            continue
        at = p.representative_point()
        x0, y0, z0 = s.vertices[face[0][0]]
        z = float(z0 - (N[f][0] * (at.x - x0) + N[f][1] * (at.y - y0)) / N[f][2])
        for k, j, q, (a, b, c), o in polys:
            if abs(a * (at.x - o[0]) + b * (at.y - o[1]) + c - z) < 0.03 and q.is_valid and q.contains(at):
                out[f] = (k, j)
                break
    return out


def _column(s: Solid, p, thickness: float) -> list:
    """The corners of *s* that go with its corner at *p*: those of the slab under it (or over it)."""
    V = s.vertices
    near = np.hypot(*(V[:, :2] - np.asarray(p, float)[:2]).T) < SAME
    out = [int(i) for i in np.flatnonzero(near & (np.abs(V[:, 2] - p[2]) < SAME))]
    more = True
    while more:
        reach = [int(i) for i in np.flatnonzero(near) if i not in out
                 and min(abs(V[i, 2] - V[j, 2]) for j in out) < 2.2 * thickness]
        more = bool(reach)
        out += reach
    return out


def handles(piece) -> tuple:
    """([point], [(point, point)]): the corners and lines of *piece* that can be moved."""
    net = net_of(piece)
    if net is not None:
        return net.handles()
    s = piece.solid
    N, V = s.normals(), s.vertices
    top = [loop for f, face in enumerate(s.faces) if N[f][2] > UP for loop in face]
    lines = {(min(a, b), max(a, b)) for loop in top for a, b in zip(loop, loop[1:] + loop[:1])}
    return [V[i].copy() for i in sorted({i for loop in top for i in loop})], [(V[a].copy(), V[b].copy())
                                                                              for a, b in sorted(lines)]


def moved(piece, a, b, delta, add: bool = False):
    """*piece* with its corner at *a* (*b* the same point) or its line from *a* to *b* moved by *delta*; with *add*, a
    point *a* that is no corner yet becomes one. FaceError when it can't go there."""
    a, b, delta = (np.asarray(v, float) for v in (a, b, delta))
    home, there, back = _home(piece)
    if there is not None:
        a, b, delta = (*(there[:3, :3] @ v + there[:3, 3] for v in (a, b)), there[:3, :3] @ delta)
    try:
        out = _moved(home, a, b, delta, add)
    except shapely.errors.ShapelyError:
        raise FaceError(TOO_FAR) from None
    if back is not None:
        out = replace(out.transformed(back), outline=piece.outline, eave=piece.eave)
    if out.spec.extra.get("net"):  # (known already: it need not be read from the solid again)
        out.solid.kept(f"roof_net:{_key(out)}", lambda: _read(out.spec.extra["net"]))
    return out


def _moved(piece, a, b, delta, add: bool):
    net = net_of(piece)
    if net is not None:
        now, corners = net, net.find(a, b)
        if corners is None and add:
            now, corners = net.with_point(a)
        if corners is not None:
            return _from_net(piece, net, now.moved(corners, delta) if np.any(delta) else now)
    ids = sorted({i for p in (a, b) for i in _column(piece.solid, p, piece.spec.thickness)})
    if not ids:
        raise FaceError("Pick a corner or a line of the roof.")
    return piece.with_solid(edge_moves.moved(piece.solid, ids, delta))


def _carried(zones, old, new) -> list:
    """The shapes cut into the slopes of the net *old* (Solid.zones) on those of *new*: at the same place seen from
    above, up or down with the slope there."""
    def there(net, xy):
        """[plane] at *xy*, of each net of a roof."""
        nets = net.nets if isinstance(net, Tiers) else [net]
        return [next((_plane(n.P[[i for loop in face for i in loop]]) for face in n.faces
                      if n.polygon(face).contains(Point(xy))), None) for n in nets]

    out = []
    for zone in zones:
        q = np.asarray(zone.outline, float)
        if zone.normal[2] > UP:
            mid = np.asarray(Polygon(q[:, :2]).representative_point().coords[0])
            on = q[0, 2] - float(zone.normal[:2] @ (mid - q[0, :2])) / float(zone.normal[2])
            for was, now in zip(there(old, mid), there(new, mid)):
                if was is not None and now is not None and abs(float(was @ (*mid, 1.0)) - on) < 0.05:
                    n = np.array([-now[0], -now[1], 1.0])
                    q = np.column_stack([q[:, :2], q[:, :2] @ now[:2] + now[2]])
                    zone = replace(zone, outline=q, normal=n / np.linalg.norm(n))
                    break
        out.append(zone)
    return out


def _from_net(piece, was, net):
    from . import wallcut

    spec = piece.spec
    extra = {"net": net.to_dict()}
    if spec.extra.get("addons"):
        extra["addons"] = spec.extra["addons"]
    spec = replace(spec, kind="custom", from_kind=spec.from_kind if spec.kind == "custom" else spec.kind, extra=extra)
    s = net.solid(piece.outline, piece.eave)
    if edge_moves.through_itself(s) and not edge_moves.through_itself(piece.solid):
        raise FaceError(TOO_FAR)  # (closed, but it goes through itself)
    if piece.solid.zones:
        s = wallcut.recut(s, _carried(piece.solid.zones, was, net), floor=-math.inf)[0]
    return roofs.apply_addons(replace(piece, spec=spec, solid=s))
