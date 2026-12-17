"""The separate bodies of a solid that touch each other (the boards of an imported table, a lid in its frame): which
face belongs to which, and Push/Pull on one of them alone. No Qt."""
from __future__ import annotations

import numpy as np

from .solid import FaceError, Solid, _pairs


def edge_uses(s: Solid) -> dict:
    """{(a, b) with a < b: [(face, does it run from a to b)]}."""
    out: dict = {}
    for f, face in enumerate(s.faces):
        for loop in face:
            for a, b in _pairs(loop):
                out.setdefault((min(a, b), max(a, b)), []).append((f, a < b))
    return out


def _neighbours(s: Solid, a: int, b: int, uses) -> list:
    """Pairs of faces that hold the same body between them, going round an edge where more than two meet."""
    e = s.vertices[b] - s.vertices[a]
    e = e / (np.linalg.norm(e) or 1.0)
    x = np.cross(e, (1.0, 0.0, 0.0) if abs(e[0]) < 0.9 else (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(e, x)
    rows = []
    n = s.normals()
    for f, along in uses:
        t = np.cross(n[f], e) * (1.0 if along else -1.0)  # into the face
        angle = float(np.arctan2(t @ y, t @ x)) % (2 * np.pi)
        rows.append((round(angle, 4) % round(2 * np.pi, 4), 0 if along else 1, f))
    rows.sort()
    return [(rows[i][2], rows[(i + 1) % len(rows)][2]) for i in range(len(rows))
            if rows[i][1] == 1 and rows[(i + 1) % len(rows)][1] == 0]


def bodies(s: Solid) -> np.ndarray:
    """For each face the number of the body it is part of (worked out once for a solid)."""
    def make():
        parent = list(range(len(s.faces)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for (a, b), uses in edge_uses(s).items():
            pairs = ([(uses[0][0], uses[1][0])] if len(uses) == 2 else
                     _neighbours(s, a, b, uses) if len(uses) > 2 else [])
            for f, g in pairs:
                parent[find(g)] = find(f)
        return np.unique([find(i) for i in range(len(parent))], return_inverse=True)[1].reshape(-1)
    return s.kept("bodies", make)


def touching(s: Solid) -> bool:
    """Do bodies share an edge (so that "the face on the other side of this edge" has more than one answer)?"""
    return bool(s.kept("touching", lambda: any(len(u) > 2 for u in edge_uses(s).values())
                       and len(np.unique(bodies(s))) > 1))


def push_alone(s: Solid, f: int, *args, **kwargs) -> Solid:
    """Push/Pull on the body face *f* is part of; the others stay as they are. FaceError when it is all one body."""
    mine = bodies(s) == bodies(s)[f]
    if mine.all():
        raise FaceError("Can't push that far: the shape would come apart there. Try a shorter push.")
    ids = np.flatnonzero(mine).tolist()
    body = Solid(s.vertices, [s.faces[i] for i in ids])._compact()
    out = body.push_pull(ids.index(int(f)), *args, **kwargs)
    k = len(out.vertices)
    rest = [[[i + k for i in loop] for loop in s.faces[i2]] for i2 in np.flatnonzero(~mine).tolist()]
    return Solid._cleaned(np.vstack([out.vertices, s.vertices]), [*out.faces, *rest])
