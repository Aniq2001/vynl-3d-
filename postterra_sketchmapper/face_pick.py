"""Faces and edges of a solid handled one by one: neighbours, deleting them, closing openings, moving them (no Qt; the
window part is ui/face_select.py).

Faces are numbers in ``Solid.faces``; an edge is (i, j), two vertex numbers with i < j."""
from __future__ import annotations

import numpy as np

from .solid import FaceError, Solid, _newell, _pairs

FLAT = 1e-3  # m: an opening whose rim is this flat can be closed with one face
SMALL = 0.25  # a shape on a face with less than this much of the whole surface goes as one when its foot is erased


def edges_of_faces(s: Solid, faces) -> set:
    return {(min(a, b), max(a, b)) for f in faces for loop in s.faces[f] for a, b in _pairs(loop)}


def edge_length(s: Solid, edges) -> float:
    return float(sum(np.linalg.norm(s.vertices[a] - s.vertices[b]) for a, b in edges))


def inside_point(s: Solid, f: int) -> np.ndarray:
    """A point inside face *f* (not in one of its holes)."""
    poly, o, u, v = s.polygon2d(f)
    p = poly.representative_point()
    return o + p.x * u + p.y * v


def find_face(s: Solid, point, normal, tol: float = 0.01) -> int | None:
    """The face through *point* that looks along *normal*."""
    f = s.face_at(point, normal, tol=tol)
    return f if f is not None and float(s.normal(f) @ np.asarray(normal, float)) > 0.9 else None


def find_edge(s: Solid, a, b, tol: float = 1e-4) -> tuple | None:
    ids = []
    for p in (a, b):
        d = np.linalg.norm(s.vertices - np.asarray(p, float), axis=1)
        k = int(np.argmin(d))
        if d[k] > tol:
            return None
        ids.append(k)
    e = (min(ids), max(ids))
    return e if e in s._edge_faces() else None


def grown(s: Solid, faces, edges=()) -> tuple:
    """The faces and edges with their neighbours: the faces across each edge; for edges alone, those that go on from
    their ends."""
    faces, edges = set(faces), set(edges)
    if faces:
        near = s._edge_faces()
        more = {g for e in edges_of_faces(s, faces) for g in near[e]}
        return faces | more, set()
    ends = {v for e in edges for v in e}
    return set(), edges | {e for e in s._edge_faces() if e[0] in ends or e[1] in ends}


def groups_of(s: Solid, faces) -> list:
    """The faces as lists of those that hang together edge to edge."""
    faces = set(faces)
    near = s._edge_faces()
    out = []
    while faces:
        todo = [min(faces)]
        faces.discard(todo[0])
        for f in todo:  # grows while it runs
            for e in edges_of_faces(s, [f]):
                for g in near[e]:
                    if g in faces:
                        faces.discard(g)
                        todo.append(g)
        out.append(todo)
    return out


def flat_groups(s: Solid, faces) -> list:
    """The faces as lists that can be pushed as one: side by side on one plane."""
    faces = sorted(set(faces))
    n = s.normals()
    off = {f: float(n[f] @ s.vertices[s.faces[f][0][0]]) for f in faces}
    near = s._edge_faces()
    out, left = [], set(faces)
    for f0 in faces:
        if f0 not in left:
            continue
        left.discard(f0)
        todo = [f0]
        for f in todo:
            for e in edges_of_faces(s, [f]):
                for g in near[e]:
                    if g in left and n[f0] @ n[g] > 0.99999 and abs(off[f0] - off[g]) < FLAT:
                        left.discard(g)
                        todo.append(g)
        out.append(todo)
    return out


# ---------------------------------------------------------------------------------------------- openings
def _loops(pairs) -> list:
    """Directed edges as closed loops of vertex numbers (what does not close is left out)."""
    after: dict = {}
    for a, b in pairs:
        after.setdefault(a, []).append(b)
    out = []
    while after:
        a = next(iter(after))
        path, seen = [a], {a: 0}
        while True:
            nexts = after.get(path[-1])
            if not nexts:
                after.pop(path[-1], None)
                break
            b = nexts.pop()
            if not nexts:
                del after[path[-1]]
            if b in seen:  # a loop closes; what came before it goes on
                k = seen[b]
                out.append(path[k:])
                for v in path[k + 1:]:
                    del seen[v]
                path = path[:k + 1]
                if path[-1] not in after:
                    if len(path) > 1:
                        continue
                    break
            else:
                seen[b] = len(path)
                path.append(b)
    return [loop for loop in out if len(loop) >= 3]


def open_rims(s: Solid) -> list:
    """The rims of the openings: loops of vertices, turned as the face that would close each one."""
    directed = {}
    for face in s.faces:
        for loop in face:
            for a, b in _pairs(loop):
                directed[a, b] = directed.get((a, b), 0) + 1
    return _loops([(b, a) for (a, b), n in directed.items() if n > directed.get((b, a), 0)])


def _plane_of_loop(V, loop) -> tuple:
    """(unit normal, a point, how far its points are off that plane)."""
    P = V[loop]
    n = _newell(P)
    size = np.linalg.norm(n)
    if size < 1e-12:
        return n, P[0], np.inf
    n = n / size
    c = P.mean(axis=0)
    return n, c, float(np.abs((P - c) @ n).max())


def _as_faces(V, loops) -> list:
    """Flat loops as faces: one inside another, turned the other way, is a hole in it."""
    from shapely.geometry import Polygon

    from .solid import face_axes

    rows = []
    for loop in loops:
        n, c, _far = _plane_of_loop(V, loop)
        rows.append([loop, n, c])
    outer, holes = [], []
    for k, (loop, n, c) in enumerate(rows):
        u, v = face_axes(n)
        here = Polygon(np.column_stack([(V[loop] - c) @ u, (V[loop] - c) @ v]))
        home = None
        for j, (other, m, o) in enumerate(rows):
            if j == k or n @ m > -0.9999 or abs((c - o) @ m) > FLAT:
                continue
            poly = Polygon(np.column_stack([(V[other] - c) @ u, (V[other] - c) @ v]))
            if poly.is_valid and poly.area > here.area and poly.buffer(1e-6).covers(here):
                home = j
                break
        (outer if home is None else holes).append((k, home))
    faces = {k: [list(rows[k][0])] for k, _h in outer}
    for k, home in holes:
        if home in faces:
            faces[home].append(list(rows[k][0]))
    return list(faces.values())


def _with_faces(s: Solid, new, join: bool = True) -> Solid:
    """*s* and the faces *new*; *join*: each becomes one with the faces beside it on its plane."""
    n0 = len(s.faces)
    out = Solid._cleaned(s.vertices, [*[[list(x) for x in f] for f in s.faces], *new])
    if not join or len(out.faces) != n0 + len(new):
        return out
    n = out.normals()
    near = out._edge_faces()
    pairs = set()
    for f in range(n0, len(out.faces)):
        at = out.vertices[out.faces[f][0][0]]
        for e in edges_of_faces(out, [f]):
            if len(near[e]) == 2:
                g = near[e][0] if near[e][1] == f else near[e][1]
                if g != f and n[f] @ n[g] > 0.99999 and abs((out.vertices[e[0]] - at) @ n[g]) < FLAT:
                    pairs.add((min(f, g), max(f, g)))
    if pairs:
        out = out.merged_coplanar(dist=FLAT, pairs=pairs)._strip_collinear()
    return out


def close_openings(s: Solid, rims=None) -> tuple:
    """(the solid with its flat openings closed, how many, how many are not flat and stay)."""
    rims = open_rims(s) if rims is None else rims
    flat = [r for r in rims if _plane_of_loop(s.vertices, r)[2] <= FLAT]
    if not flat:
        return s, 0, len(rims)
    return _with_faces(s, _as_faces(s.vertices, flat)), len(flat), len(rims) - len(flat)


def fill_with_chord(s: Solid, a, b, tol: float = 1e-3) -> tuple:
    """A line drawn from corner *a* to corner *b* of an opening of *s* (SketchUp, the owner's video of 18 December:
    edges drawn again where a block was erased fill it back in): the opening's rim is cut in two along the line, and
    each part that is flat becomes a face. (the new solid or None when no face was made, how many faces)."""
    V = s.vertices
    idx = []
    for p in (a, b):
        d = np.linalg.norm(V - np.asarray(p, float)[:3], axis=1)
        k = int(np.argmin(d)) if len(d) else -1
        if k < 0 or d[k] > tol:
            return None, 0
        idx.append(k)
    ia, ib = idx
    if ia == ib:
        return None, 0
    loops = []
    for rim in open_rims(s):
        if ia not in rim or ib not in rim:
            continue
        i, j = rim.index(ia), rim.index(ib)
        n = len(rim)
        if (j - i) % n in (1, n - 1):
            continue  # the line runs along the rim: it closes nothing
        one = [rim[(i + k) % n] for k in range((j - i) % n + 1)]
        two = [rim[(j + k) % n] for k in range((i - j) % n + 1)]
        loops += [loop for loop in (one, two) if len(loop) >= 3 and _plane_of_loop(V, loop)[2] <= FLAT]
    if not loops:
        return None, 0
    return _with_faces(s, [[list(loop)] for loop in loops]), len(loops)


# ---------------------------------------------------------------------------------------------- deleting
def _sits_on_a_plane(s: Solid, group) -> bool:
    """Is the group of faces a recess or a bump: all round, the faces beside it lie on the one plane of its rim?"""
    gone = set(group)
    n = s.normals()
    near = s._edge_faces()
    rim = [e for e in edges_of_faces(s, group) if any(g not in gone for g in near[e])]
    if not rim:
        return False
    P = s.vertices[sorted({v for e in rim for v in e})]
    beside = {g for e in rim for g in near[e] if g not in gone}
    m = n[min(beside)]
    if np.ptp(P @ m) > FLAT or any(n[g] @ m < 0.99999 for g in beside):
        return False
    return any(abs((s.vertices[v] - P[0]) @ m) > FLAT for f in group for loop in s.faces[f] for v in loop)


def _standing_on(s: Solid, e, near) -> tuple:
    """What stands on (or is pushed into) a face and meets it along edge *e*: (the face it stands on or None, the faces
    of the shape, the holes {(face, loop)} that close when it goes). A hole right through has one on both sides."""
    holes = {(min(a, b), max(a, b)): (f, k) for f, face in enumerate(s.faces) for k, loop in enumerate(face) if k
             for a, b in _pairs(loop)}
    if e not in holes:
        return None, set(), set()
    home, k = holes[e]
    foot = {(min(a, b), max(a, b)) for a, b in _pairs(s.faces[home][k])}
    shape, closes = {g for i in foot for g in near[i] if g != home}, {(home, k)}
    todo = sorted(shape)
    for f in todo:  # grows while it runs: over every edge but back down onto the face it stands on
        for i in edges_of_faces(s, [f]):
            if i in holes and holes[i][0] != f:
                closes.add(holes[i])
                continue
            for g in near[i]:
                if g not in shape:
                    shape.add(g)
                    todo.append(g)
    return home, shape, {(f, k) for f, k in closes if f not in shape}


def _without_shapes(s: Solid, shapes, closes, faces, edges) -> tuple:
    """:func:`without` for whole shapes and the holes they leave, then for the other *faces* and *edges*."""
    kept = [f for f in range(len(s.faces)) if f not in shapes]
    rows = [[loop for k, loop in enumerate(s.faces[f]) if (f, k) not in closes] for f in kept]
    used = sorted({i for face in rows for loop in face for i in loop})
    v = {old: new for new, old in enumerate(used)}
    out = Solid(s.vertices[used], [[[v[i] for i in loop] for loop in face] for face in rows])
    number = {old: new for new, old in enumerate(kept)}
    rest = {number[f] for f in faces if f in number}
    lines = {(v[a], v[b]) for a, b in edges if a in v and b in v} & set(out._edge_faces())
    what = {"faces": 0, "closed": 0, "joined": 0, "open": 0}
    if rest or lines:
        out, what = without(out, rest, lines)
    else:
        out = out._strip_collinear()
    what["faces"] += len(shapes)
    what["closed"] += len(closes)
    return out, what


def without(s: Solid, faces, edges=()) -> tuple:
    """Solid *s* with the faces and edges deleted: (the new solid or None when nothing is left, what happened:
    {"faces", "closed", "joined", "open"}).

    A whole recess or bump that is deleted closes up flat; any other face leaves an opening. An edge between two
    faces on one plane goes and they become one; the edge where a smaller shape meets the face it stands on or is
    pushed into takes that shape, and the face closes; another edge takes its two faces with it. The edges round a
    deleted face only go with it."""
    faces = {int(f) for f in faces}
    loose = set(edges) - edges_of_faces(s, faces)
    n = s.normals()
    near = s._edge_faces()
    small = SMALL * sum(s.area(f) for f in range(len(s.faces))) if loose else 0.0
    joined, pairs, shapes, closes, feet = 0, set(), set(), set(), set()
    for e in loose:
        fs = near.get(e, [])
        if len(fs) == 2 and fs[0] != fs[1] and n[fs[0]] @ n[fs[1]] > 0.99999:
            pairs.add((min(fs), max(fs)))
            joined += 1
            continue
        home, shape, holes = _standing_on(s, e, near)
        if home is None:
            faces |= set(fs)
        elif sum(s.area(f) for f in shape) < small:
            shapes |= shape
            closes |= holes
            feet.add(e)
        else:  # the house itself on its step: only the wall on that line
            faces |= set(fs) - {home}
    if closes:
        return _without_shapes(s, shapes, closes, faces, loose - feet)
    what = {"faces": len(faces), "closed": 0, "joined": joined, "open": 0}
    if len(faces) == len(s.faces):
        return None, what
    out = s
    if faces:
        before = {tuple(sorted(r)) for r in open_rims(s)}
        heal = []
        for group in groups_of(s, faces):
            if _sits_on_a_plane(s, group):
                gone = set(group)
                pairs_in = [(a, b) for f in group for loop in s.faces[f] for a, b in _pairs(loop)
                            if any(g not in gone for g in near[min(a, b), max(a, b)])]
                heal += _as_faces(s.vertices, _loops(pairs_in))
                what["closed"] += 1
        keep = [[list(loop) for loop in face] for f, face in enumerate(s.faces) if f not in faces]
        out = _with_faces(Solid(s.vertices, keep), heal) if heal else Solid(s.vertices, keep)._compact()
        same = {tuple(sorted(r)) for r in open_rims(Solid(s.vertices, keep))} if not heal else set()
        what["open"] = len(open_rims(out)) if heal else len(same - before)
        if not heal:
            out = out._strip_collinear()
    for a, b in loose:
        fs = near.get((a, b), [])
        if len(fs) == 2 and (min(fs), max(fs)) in pairs and not set(fs) & faces:
            healed = out.erase_coplanar_edge(s.vertices[a], s.vertices[b], tol=1e-3)
            out = out if healed is None else healed
    if not out.faces:
        return None, what
    return out, what


# ---------------------------------------------------------------------------------------------- moving and pushing
def vertices_of(s: Solid, faces, edges=()) -> list:
    return sorted({i for f in faces for loop in s.faces[f] for i in loop} | {i for e in edges for i in e})


def moved(s: Solid, ids, delta) -> Solid:
    """Solid.move_vertices, for open shapes too."""
    if len(ids) == len(s.vertices):
        return s.transformed(np.block([[np.eye(3), np.asarray(delta, float).reshape(3, 1)], [np.zeros((1, 3)), 1.0]]))
    return s.move_vertices(ids, delta)


RUN_INTO = "The faces run into each other that way. Try a shorter push, or push them one by one."


def pushed(s: Solid, rows, distance: float) -> Solid:
    """Each group of *rows* [(inside point, normal), ...] (side by side on one plane) pushed or pulled, one after the
    other."""
    for group in rows:
        fs = [find_face(s, p, n) for p, n in group]
        if any(f is None for f in fs):
            raise FaceError(RUN_INTO)
        s = s.push_pull(fs if len(fs) > 1 else fs[0], distance)
    return s
