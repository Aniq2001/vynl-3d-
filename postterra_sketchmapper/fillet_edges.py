"""Fillet: round (or bevel) edges of a building's solid in 3D (the window's tool is ui/fillet_part.py).

An edge between two faces is replaced by a strip of flat pieces on the round of the given radius that touches both
faces; the two faces are cut back to where the round touches them. One piece is a flat chamfer. An outside edge loses
material, an inside edge (an inside corner of an L) gains it. Where a strip ends:

* at a corner with one more face (the floor or the roof under an upright corner, the side wall at the end of an eaves
  edge) the strip stops on that face's plane, and that face gets the round in place of its corner;
* where two rounded edges meet on a face they share (two eaves edges at a roof corner) both strips stop on the plane
  through the corner that halves them (a mitre);
* where three rounded edges meet (a box corner) each strip stops square across its edge at the centre of the ball
  that touches all three faces, and k x k triangles on that ball fill the corner (any angles: the ball touches the
  three faces whatever they are).

Rounding in two goes with the same radius and pieces gives what one go gives: the shapes made here are remembered
with the shape and edges they came from, and the next edges are rounded together with those on the shape before.
Anything else (four rounded edges at one corner, more faces at a corner, edges standing out and going in at one
corner, a radius that runs past a face's other edges) is refused with a sentence for the user, and the solid is left
as it was. Straight runs of an edge split by points that belong to its two faces only are rounded as one edge. The
seams of the strip and of a ball corner are softened, so the round reads as one surface. Everything is one new
Solid (solid.py); fillet_building puts it on a building as one undo step.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict

import numpy as np
from shapely.geometry import Polygon

from .solid import FaceError, Solid, _newell, _pairs, face_axes, mark_key

SEGMENTS = 6  # flat pieces of the round, unless the user types another number (12s)
MOST_SEGMENTS = 64
FIND_TOL = 1e-4  # m: an edge's end given as a point is the vertex this near it
FLAT_DEG = 1.0  # faces meeting flatter than this have no edge to round
SMOOTH_DEG = 30.5  # an edge goes on round a corner where the faces beside it turn by no more than this
SAME = 1e-6  # m: two points this near are one (solid.WELD)
HISTORY_KEPT = 256  # rounded shapes remembered with the shape and edges they were made from
_HISTORY: OrderedDict = OrderedDict()  # _key(rounded solid) -> (the solid before, its edges, radius, pieces)
TOO_BIG = "The radius is too big for that edge: the round runs past the faces' other edges. Try a smaller one."


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-15 else v * 0.0


# ---------------------------------------------------------------------------------------------- finding edges
def find_edge(s: Solid, a, b, tol: float = FIND_TOL):
    """(i, j): the edge of *s* from the vertex at point *a* to the one at *b*; else the edge on the line a-b that covers
    most of it (an edge cut shorter by an earlier rounding, or a piece of a longer one); None if there is none."""
    V = s.vertices
    a, b = np.asarray(a, float)[:3], np.asarray(b, float)[:3]
    edges = s.edges()
    have = set(edges)
    ia = np.flatnonzero(np.linalg.norm(V - a, axis=1) <= tol)
    ib = np.flatnonzero(np.linalg.norm(V - b, axis=1) <= tol)
    for i in ia:
        for j in ib:
            if (min(i, j), max(i, j)) in have:
                return int(i), int(j)
    d = b - a
    L2 = float(d @ d)
    if L2 < 1e-12:
        return None
    best = None
    for i, j in edges:
        p, q = V[i], V[j]
        tp, tq = float((p - a) @ d) / L2, float((q - a) @ d) / L2
        off = max(float(np.linalg.norm(a + tp * d - p)), float(np.linalg.norm(a + tq * d - q)))
        size = min(1.0, max(tp, tq)) - max(0.0, min(tp, tq))  # how much of a-b it covers
        if off <= tol and size > 1e-9:
            if best is None or size > best[0]:
                best = (size, (int(i), int(j)) if tp <= tq else (int(j), int(i)))
    return None if best is None else best[1]


# ---------------------------------------------------------------------------------------------- the section
def section(n1, n2, d, r: float, k: int) -> tuple:
    """The section of the round across an edge running along unit *d*, from a point on the edge: (k + 1 offsets from
    the point where the round touches face 1 (normal *n1*, the face whose loop runs along *d*) round to the point
    where it touches face 2, the distance t from the edge to those points)."""
    w1 = _unit(np.cross(n1, d))  # into face 1, away from the edge (a loop runs anticlockwise seen from outside)
    w2 = _unit(np.cross(n2, -d))
    phi = math.acos(float(np.clip(w1 @ w2, -1.0, 1.0)))  # the angle between the two faces, on the side of the round
    if phi < math.radians(FLAT_DEG) or phi > math.radians(180.0 - FLAT_DEG):
        raise FaceError("Those faces are flat with each other there: there is no edge to round.")
    t = r / math.tan(phi / 2)
    c = _unit(w1 + w2) * (r / math.sin(phi / 2))  # the centre of the round
    u1, u2 = (w1 * t - c) / r, (w2 * t - c) / r
    alpha = math.acos(float(np.clip(u1 @ u2, -1.0, 1.0)))  # pi - phi
    out = [w1 * t]
    for j in range(1, k):
        s = j / k
        out.append(c + r * (math.sin((1 - s) * alpha) * u1 + math.sin(s * alpha) * u2) / math.sin(alpha))
    out.append(w2 * t)
    return np.array(out), t


def _onto(points, d, origin, normal) -> np.ndarray:
    """Each point moved along *d* onto the plane through *origin* with *normal*."""
    dn = float(d @ normal)
    if abs(dn) < 0.05:
        raise FaceError("The face at the end of that edge runs along it: the round can't stop there.")
    s = ((origin - points) @ normal) / dn
    return points + s[:, None] * d


# ---------------------------------------------------------------------------------------------- the plan
def _loops_at(s: Solid) -> dict:
    """vertex -> [face, ...], a face once for each time the vertex is in one of its loops."""
    out = {}
    for f, face in enumerate(s.faces):
        for loop in face:
            for v in loop:
                out.setdefault(v, []).append(f)
    return out


def _owner(s: Solid) -> dict:
    """(a, b) -> the face whose loop runs from a to b."""
    out = {}
    for f, face in enumerate(s.faces):
        for loop in face:
            for a, b in _pairs(loop):
                out[(a, b)] = f
    return out


def _after(s: Solid, f: int, v: int, step: int) -> int:
    for loop in s.faces[f]:
        if v in loop:
            return loop[(loop.index(v) + step) % len(loop)]
    raise KeyError(v)


def _chain(s: Solid, i: int, j: int, owner: dict, at: dict) -> dict:
    """The edge i-j grown along its straight line through points that only its two faces have."""
    f1, f2 = owner.get((i, j)), owner.get((j, i))
    if f1 is None or f2 is None or f1 == f2:
        raise FaceError("That edge isn't between two faces of the building.")
    V = s.vertices
    d = _unit(V[j] - V[i])
    chain = [i, j]

    def through(v):
        return sorted(at.get(v, [])) == sorted((f1, f2))

    def straight(p, q):
        return float(np.linalg.norm(np.cross(_unit(V[q] - V[p]), d))) <= 1e-6

    while through(chain[-1]):  # forwards
        nxt = _after(s, f1, chain[-1], 1)
        if nxt in chain or owner.get((nxt, chain[-1])) != f2 or not straight(chain[-1], nxt):
            break
        chain.append(nxt)
    while through(chain[0]):  # backwards
        prv = _after(s, f1, chain[0], -1)
        if prv in chain or owner.get((chain[0], prv)) != f2 or not straight(prv, chain[0]):
            break
        chain.insert(0, prv)
    a, b = chain[0], chain[-1]
    if through(a) or through(b):
        raise FaceError("That edge goes all the way round between two faces: there is no end for the round.")
    return {"chain": chain, "a": a, "b": b, "f1": f1, "f2": f2, "d": _unit(V[b] - V[a])}


def _run(s: Solid, i: int, j: int, owner: dict, at: dict) -> list:
    """The edge i-j and the edges it goes on into: along its straight line between faces on the same two planes (a
    wall split by a line drawn across it), and on round a corner that is rounded already (a turn of at most SMOOTH_DEG
    between the faces beside it, or a softened seam), until a sharp corner. [(a, b)], each the run's way round."""
    f1, f2 = owner.get((i, j)), owner.get((j, i))
    if f1 is None or f2 is None:
        return [(i, j)]
    V, N = s.vertices, s.normals()
    nbrs = {}
    for a, b in s.edges():
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    soft = {k for k, kind in (s.marks or {}).items() if kind == "soft"}
    smooth = math.cos(math.radians(SMOOTH_DEG))
    flat = math.cos(math.radians(FLAT_DEG))

    def offset(f):
        return float(N[f] @ V[s.faces[f][0][0]])

    def same(f, g):
        return float(N[f] @ N[g]) > 1 - 1e-9 and abs(offset(f) - offset(g)) < 1e-6

    def going_on(v, came, c1, c2, forward):
        """(next vertex, its piece, its two faces) where the run goes on at *v*, or None."""
        d = _unit(V[v] - V[came]) if forward else _unit(V[came] - V[v])
        for x in nbrs.get(v, []):
            if x == came:
                continue
            pair = (v, x) if forward else (x, v)
            g1, g2 = owner.get(pair), owner.get(pair[::-1])
            if g1 is None or g2 is None or float(N[g1] @ N[g2]) > flat:
                continue
            u = _unit(V[pair[1]] - V[pair[0]])
            if np.linalg.norm(np.cross(u, d)) < 1e-6 and float(u @ d) > 0 and same(g1, c1) and same(g2, c2):
                return x, pair, (g1, g2)  # straight on
            if len(set(at.get(v, []))) != 3 or float(u @ d) <= 0 or not (g1 == c1 or g2 == c2):
                continue
            o1, o2 = (c2, g2) if g1 == c1 else (c1, g1)  # the faces that turn the corner
            third = [w for w in nbrs.get(v, []) if w not in (came, x)]
            seam = len(third) == 1 and mark_key(V[v], V[third[0]]) in soft
            if float(N[o1] @ N[o2]) >= smooth or seam:
                return x, pair, (g1, g2)  # round a rounded corner
        return None

    out, used = [(i, j)], {i, j}
    for forward in (True, False):
        v, came, faces = (j, i, (f1, f2)) if forward else (i, j, (f1, f2))
        for _ in range(len(V)):
            got = going_on(v, came, *faces, forward)
            if got is None:
                break
            x, pair, faces = got
            if pair in out:
                break
            out.append(pair)
            if x in used:  # all the way round
                break
            used.add(x)
            came, v = v, x
    return out


def _plan(s: Solid, edges, r: float, k: int) -> dict:
    """Where everything goes: the new points, faces and strips (not checked yet)."""
    if not (r > 0 and np.isfinite(r)):
        raise FaceError("Type a radius bigger than 0.")
    k = int(k)
    if not 1 <= k <= MOST_SEGMENTS:
        raise FaceError(f"The round has 1 to {MOST_SEGMENTS} pieces (1: a flat chamfer).")
    V, N = s.vertices, s.normals()
    owner, at = _owner(s), _loops_at(s)
    rows, seen = [], set()
    for pa, pb in edges:
        ij = find_edge(s, pa, pb)
        if ij is None:
            raise FaceError("That line isn't an edge of the building any more.")
        for piece in _run(s, *ij, owner, at):
            e = _chain(s, *piece, owner, at)
            key = frozenset(e["chain"])
            if key in seen:
                continue
            seen.add(key)
            e["Q"], e["t"] = section(N[e["f1"]], N[e["f2"]], e["d"], r, k)
            rows.append(e)
    if not rows:
        raise FaceError("Pick an edge of a building to round.")
    ends = {}
    for n, e in enumerate(rows):
        ends.setdefault(e["a"], []).append(n)
        ends.setdefault(e["b"], []).append(n)
    pts, rep, strips, touched, soft = [V], {}, [], set(), []
    count = len(V)

    def add(P) -> list:
        nonlocal count
        pts.append(np.asarray(P, float))
        ids = list(range(count, count + len(P)))
        count += len(P)
        return ids

    add.points = lambda: np.vstack(pts)

    def put(f, v, ids):
        """Face *f* has the points *ids* in place of vertex *v*."""
        touched.add(f)
        if (f, v) not in rep:
            rep[(f, v)] = ids
            return
        old = rep[(f, v)]  # two rounds meet on this face: they must end on the same point
        allv = np.vstack(pts)
        if len(old) != 1 or len(ids) != 1 or np.linalg.norm(allv[old[0]] - allv[ids[0]]) > SAME * 10:
            raise FaceError("The rounded edges don't meet cleanly at a corner there: round them one at a time.")

    ends_at = {}  # (edge number, vertex) -> the section's points there
    corners = []  # (centre, +1 standing out / -1 going in, the three faces' directions from it) of box corners
    for v, which in ends.items():
        faces_here = at.get(v, [])
        if len(faces_here) != len(set(faces_here)):
            raise FaceError("A face passes twice through a corner of that edge: it can't be rounded there.")
        if len(which) > 3:
            raise FaceError("Four or more rounded edges meet at one corner: round them in two goes.")
        if len(which) == 3:  # a box corner: the strips stop round the ball that touches all three faces
            hs = [rows[n] for n in which]
            here = set(faces_here)
            if len(here) != 3 or len({frozenset((h["f1"], h["f2"])) for h in hs}) != 3 or any(
                    {h["f1"], h["f2"]} - here for h in hs):
                raise FaceError("Three rounded edges meet at a corner with other faces there: round them one at a "
                                "time.")
            bulge = {float((h["Q"][0] + h["Q"][-1]) @ (N[h["f1"]] + N[h["f2"]])) < 0 for h in hs}
            if len(bulge) != 1:
                raise FaceError("At that corner some rounded edges stand out and others go in: round them one at a "
                                "time.")
            sign = 1.0 if bulge.pop() else -1.0
            F3 = sorted(here)
            A = N[F3]
            if abs(float(np.linalg.det(A))) < 1e-6:
                raise FaceError("The three faces at that corner don't make a corner: round its edges one at a time.")
            c = np.linalg.solve(A, np.array([float(N[f] @ V[v]) - sign * r for f in F3]))
            for n, h in zip(which, hs):
                ends_at[n, v] = (_onto(V[v] + h["Q"], h["d"], c, h["d"]), None)
            corners.append((c, sign, [sign * N[f] for f in F3]))
            continue
        if len(which) == 1:
            e = rows[which[0]]
            others = set(faces_here) - {e["f1"], e["f2"]}
            if len(others) != 1:
                raise FaceError("More than three faces meet at an end of that edge: it can only be rounded where "
                                "one more face closes it.")
            E = others.pop()
            ends_at[which[0], v] = (_onto(V[v] + e["Q"], e["d"], V[v], N[E]), E)
            continue
        e, g = rows[which[0]], rows[which[1]]
        if float(np.linalg.norm(np.cross(e["d"], g["d"]))) < 1e-6:  # one straight run: both stop square across it
            if set(faces_here) != {e["f1"], e["f2"], g["f1"], g["f2"]}:
                raise FaceError("More faces meet on that edge's line: round its pieces one at a time.")
            for n, h in zip(which, (e, g)):
                ends_at[n, v] = (_onto(V[v] + h["Q"], h["d"], V[v], e["d"]), None)
            continue
        common = {e["f1"], e["f2"]} & {g["f1"], g["f2"]}
        if len(common) != 1 or set(faces_here) != {e["f1"], e["f2"], g["f1"], g["f2"]}:
            raise FaceError("Two rounded edges meet at a corner with other faces there: round them one at a time.")
        C = common.pop()
        lines = []
        for h in (e, g):
            q = h["Q"][0] if h["f1"] == C else h["Q"][-1]  # where its round touches the shared face
            lines.append((V[v] + q, h["d"]))
        (p1, d1), (p2, d2) = lines
        cr = np.cross(d1, d2)
        if float(np.linalg.norm(cr)) < 1e-6:
            raise FaceError("Two rounded edges meet in a straight line there: round them one at a time.")
        s1 = float(np.cross(p2 - p1, d2) @ cr) / float(cr @ cr)
        X = p1 + s1 * d1  # where the two rounds touch the shared face's corner
        m = _unit(np.cross(N[C], X - V[v]))
        if float(np.linalg.norm(X - V[v])) < 1e-9 or float(np.linalg.norm(m)) < 0.5:
            raise FaceError("The rounded edges don't meet cleanly at a corner there: round them one at a time.")
        for n, h in zip(which, (e, g)):
            ends_at[n, v] = (_onto(V[v] + h["Q"], h["d"], V[v], m), None)

    for n, e in enumerate(rows):
        (Pa, Ea), (Pb, Eb) = ends_at[n, e["a"]], ends_at[n, e["b"]]
        along = (Pb - Pa) @ e["d"]
        if (along < -SAME).any() or along.max() <= 1e-6:  # (a piece may close to a point: a round meeting its like)
            raise FaceError("That edge is too short for that radius: try a smaller one.")
        ia, ib = add(Pa), add(Pb)
        for v, ids in ((e["a"], ia), (e["b"], ib)):
            put(e["f1"], v, [ids[0]])
            put(e["f2"], v, [ids[-1]])
        for v in e["chain"][1:-1]:
            rep[(e["f1"], v)] = rep[(e["f2"], v)] = []
        if Ea is not None:
            put(Ea, e["a"], ia[::-1])
        if Eb is not None:
            put(Eb, e["b"], ib)
        strips += [[[ib[j], ia[j], ia[j + 1], ib[j + 1]]] for j in range(k)]
        if k > 1:
            soft += [(Pa[j], Pb[j]) for j in range(k + 1)]
    for c, sign, dirs in corners:
        tris = _ball_corner(c, r, dirs, k, sign, add)
        strips += [[t] for t in tris]
        if k > 1:
            P = np.vstack(pts)
            soft += [(P[t[i]], P[t[(i + 1) % 3]]) for t in tris for i in range(3)]
    allv = np.vstack(pts)
    faces = [[[w for v in loop for w in rep.get((f, v), [v])] for loop in face] for f, face in enumerate(s.faces)]
    return {"V": allv, "faces": faces, "strips": strips, "touched": touched, "rows": rows, "soft": soft,
            "ends": ends_at}


def _slerp(u, v, s: float) -> np.ndarray:
    a = math.acos(float(np.clip(u @ v, -1.0, 1.0)))
    if a < 1e-12:
        return np.array(u, float)
    return (math.sin((1 - s) * a) * u + math.sin(s * a) * v) / math.sin(a)


def _ball_corner(c, r: float, dirs, k: int, sign: float, add) -> list:
    """The k x k triangles of a box corner: on the ball of radius *r* round *c*, between the points where it touches
    the three faces (*dirs* from the centre). Its three sides are the strips' end sections (each a great circle of the
    ball, in k equal steps), so they join without a gap. Row l runs from the side touching faces 0 and 2 to the side
    touching 1 and 2; row 0 is the strip between faces 0 and 1, row k the point on face 2."""
    d0, d1, d2 = (np.asarray(d, float) for d in dirs)
    rows = []
    for l in range(k + 1):
        left, right, m = _slerp(d0, d2, l / k), _slerp(d1, d2, l / k), k - l
        P = [left] if m == 0 else [_slerp(left, right, j / m) for j in range(m + 1)]
        rows.append(add(c + r * np.array(P)))
    allv = None
    tris = []
    for l in range(k):
        a, b = rows[l], rows[l + 1]
        tris += [[a[j], a[j + 1], b[j]] for j in range(len(a) - 1)]
        tris += [[a[j + 1], b[j + 1], b[j]] for j in range(len(b) - 1)]
    out = []
    for t in tris:
        if allv is None:
            allv = add.points()
        p = allv[t]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        out.append(t if float(n @ (p.mean(axis=0) - c)) * sign > 0 else t[::-1])  # facing out of the building
    return out


def _check_face(V, loops, normal, scale: float):
    """A face changed by the round must still be a flat, simple shape facing the same way."""
    rings = []
    for loop in loops:
        P = V[loop]
        keep = np.ones(len(P), bool)
        keep[1:] = np.linalg.norm(np.diff(P, axis=0), axis=1) > SAME
        if len(P) > 1 and np.linalg.norm(P[-1] - P[0]) <= SAME:
            keep[-1] = False
        rings.append(P[keep])
    outer = rings[0]
    if len(outer) < 3:
        raise FaceError(TOO_BIG)
    n = _newell(outer)
    size = float(np.linalg.norm(n))
    if size < 1e-10 or float(n @ normal) / size < 0.99:
        raise FaceError(TOO_BIG)
    o = outer[0]
    for P in rings:
        if len(P) and float(np.abs((P - o) @ normal).max()) > 1e-6 * max(1.0, scale):
            raise FaceError(TOO_BIG)
    u, v = face_axes(normal)
    flat = [np.column_stack([(P - o) @ u, (P - o) @ v]) for P in rings if len(P) >= 3]
    poly = Polygon(flat[0], flat[1:])
    if not poly.is_valid or poly.area < 1e-8:
        raise FaceError(TOO_BIG)


# ---------------------------------------------------------------------------------------------- what callers use
def preview_lines(s: Solid, edges, r: float, k: int = SEGMENTS) -> list:
    """The lines of the rounded strip, to draw while the radius is chosen: the section at both ends and the lines
    along the strip. [] when the edges can't be rounded (the click says why)."""
    try:
        plan = _plan(s, edges, r, k)
    except FaceError:
        return []
    out = [P for P, _E in plan["ends"].values()]
    for n, e in enumerate(plan["rows"]):
        Pa, Pb = plan["ends"][n, e["a"]][0], plan["ends"][n, e["b"]][0]
        out += [np.array([Pa[j], Pb[j]]) for j in range(len(Pa))]
    return out


def _key(s: Solid) -> str:
    """What a solid is (its points, faces and marked lines), to know it again."""
    h = hashlib.sha1(np.round(s.vertices, 7).tobytes())
    h.update(repr(s.faces).encode())
    h.update(repr(sorted((s.marks or {}).items())).encode())
    return h.hexdigest()


def fillet_solid(s: Solid, edges, r: float, k: int = SEGMENTS) -> Solid:
    """*s* with *edges* ([(point a, point b)] of its edges) rounded by radius *r* in *k* flat pieces (1: a chamfer).
    Raises FaceError, with a sentence for the user, when that can't be done.

    When *s* was itself rounded here with the same radius and pieces (and not changed since), the new edges are
    rounded together with the earlier ones on the shape before: rounding in two goes gives what one go gives (a box
    corner whose third edge is rounded later becomes the same ball corner)."""
    r, k = float(r), int(k)
    edges = [(np.asarray(a, float)[:3].copy(), np.asarray(b, float)[:3].copy()) for a, b in edges]
    past = _HISTORY.get(_key(s))
    if past is not None and abs(past[2] - r) < 1e-9 and past[3] == k:
        before, old, *_ = past
        if all(find_edge(before, a, b) is not None for a, b in edges):
            try:
                return _made(before, old + edges, r, k)
            except FaceError:
                pass  # then on the shape as it is
    return _made(s, edges, r, k)


def _made(s: Solid, edges, r: float, k: int) -> Solid:
    out = _fillet(s, edges, r, k)
    key = _key(out)
    _HISTORY[key] = (s, list(edges), r, k)
    _HISTORY.move_to_end(key)
    while len(_HISTORY) > HISTORY_KEPT:
        _HISTORY.popitem(last=False)
    return out


def _fillet(s: Solid, edges, r: float, k: int) -> Solid:
    plan = _plan(s, edges, float(r), int(k))
    V, N = plan["V"], s.normals()
    lo, hi = s.bounds
    scale = float(np.abs(np.concatenate([lo, hi])).max())
    for f in plan["touched"]:
        _check_face(V, plan["faces"][f], N[f], scale)
    out = Solid._cleaned(V, plan["faces"] + plan["strips"])
    if not out.is_closed():
        raise FaceError("The round couldn't close up there: try a smaller radius, or round the edges one at a time.")
    if out.volume() <= 0:
        raise FaceError(TOO_BIG)
    marks = dict(out.carried_marks(s.marks) or {})
    have = {mark_key(out.vertices[i], out.vertices[j]) for i, j in out.edges()}
    for p, q in plan["soft"]:
        key = mark_key(p, q)
        if key in have:
            marks.setdefault(key, "soft")
    return Solid(out.vertices, out.faces, s.zones, marks or None)


def fillet_building(prj, bid: int, edges, r: float, k: int = SEGMENTS, made=None):
    """Round *edges* of building *bid* (one undo step). Returns the building; see fillet_buildings."""
    fillet_buildings(prj, {int(bid): edges}, r, k, made)
    return prj.building(int(bid))


def fillet_buildings(prj, edges_of: dict, r: float, k: int = SEGMENTS, made=None) -> list:
    """Round the edges of several buildings ({building id: [(point a, point b)]}) by radius *r* in *k* pieces, all in
    one undo step. A plain block becomes faces first; a copy of a component is made unique first, so the other copies
    stay as they were. *made*: {building id: its new Solid} worked out already (the tool's preview). Returns the
    building ids; raises ValueError (FaceError, with a sentence for the user) before anything changes."""
    from .project import _solid_of
    from .solid_ops import _OneStep, _unique_for

    locked = prj.locked_items()[0]
    new = {}
    for bid, edges in edges_of.items():
        b = prj.building(int(bid))
        if b is None:
            raise ValueError("There is no such building.")
        label = f"'{b.name}'" if b.name else f"Building #{b.id}"
        if b.id in locked:
            raise ValueError(f"{label} is locked (its tag or its group): unlock it first.")
        got = (made or {}).get(b.id)
        new[b.id] = got if got is not None else fillet_solid(_solid_of(b), edges, r, k)
    if not new:
        raise ValueError("Pick an edge of a building to round.")
    with _OneStep(prj):
        _unique_for(prj, list(new))
        for bid, s in new.items():
            prj._face_edit(bid, lambda _s, s=s: s)
    return list(new)


def radius_at(a, b, o, ray) -> float | None:
    """The radius the mouse asks for: how far the mouse's ray (from *o* along unit *ray*) passes from the line of the
    edge a-b, measured across the edge. None when the ray runs along the edge."""
    a, b, o, ray = (np.asarray(x, float)[:3] for x in (a, b, o, ray))
    d = _unit(b - a)
    n = np.cross(d, ray)
    if float(np.linalg.norm(n)) < 1e-9:
        return None
    w = o - a
    # the ray's point nearest the edge's line
    dd, dr, rr = 1.0, float(d @ ray), float(ray @ ray)
    wd, wr = float(w @ d), float(w @ ray)
    den = dd * rr - dr * dr
    if abs(den) < 1e-12:
        return None
    sr = (dr * wd - dd * wr) / den
    p = o + sr * ray
    off = (p - a) - ((p - a) @ d) * d
    return float(np.linalg.norm(off))


def parse_segments(text) -> int | None:
    """12s -> 12: the number of pieces of the round; None when *text* isn't that."""
    raw = str(text or "").strip().lower().replace(" ", "")
    if len(raw) < 2 or not raw.endswith("s") or not raw[:-1].isdigit():
        return None
    return int(raw[:-1])
