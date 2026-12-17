"""Models and free faces made editable (no Qt; the window part is ui/face_editing.py).

A model is a bag of triangles; the face tools (Push/Pull, Line, Offset, Cut, paint one face) work on a building made
of flat faces (solid.Solid). ``make_editable`` turns the one into the other: triangles that lie flat side by side and
look alike become one face, holes and all, and the result takes the model's name, tag, group and place, its colours
and its pictures. It need not be closed: an open shape (a single face, a house without a floor) stays open.
``to_model`` goes the other way.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from . import lines3d as ln
from .solid import Solid, _newell, _newells, _pairs

AUTO_FACES = 3000  # Push/Pull makes a model editable by itself up to this many faces
MOST_FACES = 12_000  # more than this is never made editable
MOST_TRIANGLES = 60_000
FLAT_ANGLE = 0.2  # degrees: neighbours folding less than this are one face
FLAT_DIST = 5e-4  # m: how far a face's corners may be off its plane
MUDDLE = 0.10  # this share of the edges with three or more faces: the surfaces run through each other
PICTURE_PX = 1024  # longest side of a picture made for one face


class NotEditable(ValueError):
    """Why a model cannot become an editable shape, in plain words."""


@dataclass
class Shape:
    """What a model is as faces."""

    solid: Solid
    part: np.ndarray  # for each face, which of the model's parts it was
    V: np.ndarray  # the triangles it came from, in the world
    F: np.ndarray
    uv: np.ndarray | None  # (triangles, 3, 2)
    tag: np.ndarray  # the part of each triangle

    @property
    def closed(self) -> bool:
        return self.solid.is_closed()


# ---------------------------------------------------------------------------------------------- which way is out
def _turned(V, faces) -> list:
    """The faces (lists of loops), neighbours turned the same way, and out where the surface has an outside."""
    directed: dict = {}
    for f, face in enumerate(faces):
        for loop in face:
            for a, b in _pairs(loop):
                directed.setdefault((a, b), []).append(f)
    n = len(faces)
    near: list = [[] for _ in range(n)]
    for (a, b), fs in directed.items():
        back = directed.get((b, a), [])
        if a < b or not back:
            if len(fs) == 1 and len(back) == 1 and fs[0] != back[0]:
                near[fs[0]].append((back[0], False))
                near[back[0]].append((fs[0], False))
            elif len(fs) == 2 and not back and fs[0] != fs[1]:  # both run it the same way: one is inside out
                near[fs[0]].append((fs[1], True))
                near[fs[1]].append((fs[0], True))
    normals = _newells(V, [face[0] for face in faces]) / 2.0 if n else np.zeros((0, 3))
    area = np.linalg.norm(normals, axis=1)
    middle = np.array([V[face[0]].mean(axis=0) for face in faces]) if n else np.zeros((0, 3))
    flip = np.zeros(n, bool)
    seen = np.zeros(n, bool)
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        group = [start]
        for f in group:  # grows while it runs
            for g, other in near[f]:
                if not seen[g]:
                    seen[g] = True
                    flip[g] = flip[f] ^ other
                    group.append(g)
        ids = np.array(group)
        sign = np.where(flip[ids], -1.0, 1.0)
        size = np.maximum(area[ids], 1e-300)
        c = (middle[ids] * size[:, None]).sum(axis=0) / size.sum()
        out = float((sign * np.einsum("ij,ij->i", normals[ids], middle[ids] - c)).sum())
        most = float((area[ids] * np.linalg.norm(middle[ids] - c, axis=1)).sum())
        if abs(out) > 0.2 * most and most > 1e-12:  # it goes round an inside
            wrong = out < 0
        else:  # a sheet: as most of it was
            wrong = float((sign * area[ids]).sum()) < 0
        if wrong:
            flip[ids] = ~flip[ids]
    return [[loop[::-1] for loop in face] if flip[f] else face for f, face in enumerate(faces)]


# ---------------------------------------------------------------------------------------------- triangles to faces
def _without_twins(faces, part) -> tuple:
    """One of each two faces over the same corners (a surface with a back of its own, or drawn twice)."""
    seen, keep = set(), []
    for k, face in enumerate(faces):
        key = tuple(sorted(tuple(sorted(loop)) for loop in face))
        if key not in seen:
            seen.add(key)
            keep.append(k)
    return (faces, part) if len(keep) == len(faces) else ([faces[k] for k in keep], part[keep])


def _edge_map(s: Solid) -> dict:
    return {(a, b): f for f, face in enumerate(s.faces) for loop in face for a, b in _pairs(loop)}


def _merged(s: Solid, part: np.ndarray) -> tuple:
    """Neighbours on one plane, of one part, become one face. Returns (solid, part of each face)."""
    n = s.normals()
    off = np.array([float(n[f] @ s.vertices[face[0][0]]) for f, face in enumerate(s.faces)])
    cos = math.cos(math.radians(FLAT_ANGLE))
    pairs = {(min(fs), max(fs)) for fs in s._edge_faces().values()
             if len(fs) == 2 and fs[0] != fs[1] and part[fs[0]] == part[fs[1]] and n[fs[0]] @ n[fs[1]] >= cos
             and abs(off[fs[0]] - off[fs[1]]) < FLAT_DIST}
    parent = list(range(len(s.faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f, g in pairs:
        parent[find(g)] = find(f)
    groups: dict = {}
    for f in range(len(s.faces)):
        groups.setdefault(find(f), []).append(f)
    # a surface that curves very gently joins up step by step: only what is flat as a whole becomes one face
    bent = set()
    for root, members in groups.items():
        if len(members) > 1:
            P = s.vertices[sorted({i for f in members for i in s.faces[f][0]})]
            big = n[max(members, key=lambda f: np.linalg.norm(_newell(s.vertices[s.faces[f][0]])))]
            d = (P - P.mean(axis=0)) @ big
            if float(np.ptp(d)) > 2 * FLAT_DIST:
                bent.add(root)
    pairs = {(f, g) for f, g in pairs if find(f) not in bent}
    if not pairs:
        return s, part
    out = s.merged_coplanar(angle_deg=FLAT_ANGLE, dist=FLAT_DIST, pairs=pairs)
    was = {}
    for (a, b), f in _edge_map(s).items():
        was[tuple(s.vertices[a]), tuple(s.vertices[b])] = part[f]
    look = []
    for face in out.faces:
        loop = out.vertices[face[0]]
        ends = zip(map(tuple, loop), map(tuple, np.roll(loop, -1, axis=0)))
        look.append(next((was[e] for e in ends if e in was), 0))
    return out, np.array(look, np.int64)


def shape_of(m, most: int = MOST_FACES) -> Shape:
    """Model *m* as flat faces, in the world. Raises NotEditable with the reason."""
    from .solid_ops import _welded, mesh_of_model

    name = f"'{m.name}'"
    if ln.is_lines(m):
        raise NotEditable("These are 3D lines: Make Face from Lines makes a face of them first.")
    if m.triangles > MOST_TRIANGLES:
        raise NotEditable(f"{name} is too fine for the face tools: {m.triangles:,} triangles (at most "
                          f"{MOST_TRIANGLES:,}). Simplify it first (Tools › Lines, Faces and Curves).")
    V, F, uv, tag = mesh_of_model(m)
    if not len(F) or not np.all(np.isfinite(V)):
        raise NotEditable(f"{name} has no surface to work on.")
    size = float(np.ptp(V, axis=0).max())
    W, G = _welded(V, F, float(np.clip(2e-6 * size, 1e-6, 1e-4)))
    T = W[G]
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2]) & (area > 1e-10)
    if not ok.any():
        raise NotEditable(f"{name} has no surface to work on.")
    G, corner, tag = G[ok], (None if uv is None else np.asarray(uv)[np.asarray(F)[ok]]), tag[ok]
    faces, part = _without_twins([[list(t)] for t in G.tolist()], tag)
    faces = _turned(W, faces)
    s = Solid._cleaned(W, faces)
    if len(s.faces) != len(part):
        raise NotEditable(f"{name} has folded or torn surfaces. Check solid, then Fix solid, may mend it.")
    s, part = _merged(s, part)
    faces, left = _without_twins(s.faces, part)  # a thin back that was cut into other triangles
    if len(faces) != len(s.faces):
        s, part = Solid(s.vertices, _turned(s.vertices, faces))._compact(), left
    s = s._strip_collinear()
    if len(s.faces) > most:
        raise NotEditable(f"{name} has {len(s.faces):,} faces, more than {most:,}: that is too many for the face "
                          "tools. Simplify it first (Tools › Lines, Faces and Curves).")
    uses = np.array([len(f) for f in s._edge_faces().values()])
    odd = int(((uses > 2) & (uses % 2 == 1)).sum())
    if odd > max(3, MUDDLE * len(uses)):
        raise NotEditable(f"The surfaces of {name} run through each other ({odd:,} edges with three or more faces). "
                          "Check solid, then Fix solid, may mend it.")
    return Shape(s, part, W, G, corner, tag)


_kept: dict = {}  # (the parts, the place) -> (the parts, Shape or the reason): pointing at a model asks often


def kept_shape(m, most: int = MOST_FACES) -> Shape:
    """:func:`shape_of`, remembered for as long as the model is the same."""
    key = (tuple(id(p) for p in m.parts), np.asarray(m.matrix).tobytes(), int(most))
    got = _kept.get(key)
    if got is None:
        if len(_kept) >= 8:
            _kept.clear()
        try:
            found = shape_of(m, most)
        except NotEditable as e:
            found = e
        got = _kept[key] = (list(m.parts), found)
    if isinstance(got[1], NotEditable):
        raise NotEditable(str(got[1]))
    return got[1]


# ---------------------------------------------------------------------------------------------- colours and pictures
def swatch(rgb) -> np.ndarray:
    return np.full((8, 8, 3), tuple(int(c) for c in tuple(rgb)[:3]), np.uint8)


def _plain(rgb):
    from .project import SurfaceTexture

    rgb = tuple(int(c) for c in tuple(rgb)[:3])
    return SurfaceTexture(swatch(rgb), 1.0, 1.0, "Colour #%02x%02x%02x" % rgb)


def plain_colour(image) -> tuple | None:
    """The colour of a picture that is one colour all over, else None."""
    if image is None or image.ndim != 3 or not image.size or image.shape[2] > 3 and np.ptp(image[..., 3]):
        return None
    first = image[0, 0]
    return tuple(int(c) for c in first[:3]) if image.size <= 1_000_000 and np.all(image == first) else None


def _mean_colour(image) -> tuple:
    step = max(1, int(math.sqrt(image.shape[0] * image.shape[1] / 10_000)))
    return tuple(int(c) for c in image[::step, ::step, :3].reshape(-1, 3).mean(axis=0))


def _rgb(image) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    return a if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8)


def _tiled(image, K, done: dict):
    """The picture as an ordinary tile of the app (texturing.box_uv), when it lies square on the face: rolled round so
    that it starts where the app starts counting. None when it is turned, skewed or not laid evenly."""
    from .project import SurfaceTexture

    (a, p), (q, d), (c, e) = K  # u = a s + q t + c, v = p s + d t + e
    if abs(a) < 1e-9 or abs(d) < 1e-9 or max(abs(p), abs(q)) > 1e-3 * min(abs(a), abs(d)):
        return None
    h, w = image.shape[:2]
    key = (id(image), round(1 / a, 5), round(1 / d, 5), round(c * w) % w, round(e * h) % h)
    got = done.get(key)
    if got is None:
        u = np.sign(a) * (np.arange(w) + 0.5) / w + c
        v = np.sign(d) * (1.0 - (np.arange(h) + 0.5) / h) + e
        cols = np.minimum(((u % 1.0) * w).astype(int), w - 1)
        rows = np.minimum(((1.0 - v % 1.0) % 1.0 * h).astype(int), h - 1)
        pic = image if (cols == np.arange(w)).all() and (rows == np.arange(h)).all() else image[rows][:, cols]
        got = done[key] = SurfaceTexture(pic, float(abs(1 / a)), float(abs(1 / d)), "Picture")
    return got


def _baked(face, image, st, uv, K, even: bool):
    """A picture of its own for one face, the colours taken from where the model had them."""
    from .picture_spread import _sample, face_picture
    from .project import SurfaceTexture

    h, w = image.shape[:2]

    def colour_at(points):
        q = face.st(points)
        at = np.column_stack([q, np.ones(len(q))]) @ K
        if not even:
            best = np.full(len(q), -np.inf)
            for t, c in zip(st, uv):
                m = np.column_stack([t[1] - t[0], t[2] - t[0]])
                det = np.linalg.det(m)
                if abs(det) < 1e-15:
                    continue
                b = (q - t[0]) @ np.linalg.inv(m).T
                inside = np.minimum(np.minimum(b[:, 0], b[:, 1]), 1 - b.sum(axis=1))
                better = inside > best
                best[better] = inside[better]
                at[better] = c[0] + b[better, :1] * (c[1] - c[0]) + b[better, 1:] * (c[2] - c[0])
        return _sample(image, at[:, 0] % 1.0, at[:, 1] % 1.0)

    px = math.sqrt(max(abs(np.linalg.det(K[:2])) * w * h, 1e-12)) * 1.2
    long = float((face.hi - face.lo).max())
    pic, wide, high = face_picture(face, colour_at, float(np.clip(px, 4.0 / max(long, 1e-6), PICTURE_PX / max(long, 1e-6))))
    return SurfaceTexture(pic, wide, high, "Picture")


def looks_of(m, shape: Shape, b) -> tuple:
    """({"walls", "roof", "floor": texture}, {face key: texture}) that make building *b* look as the model did."""
    from .picture_spread import _Face
    from .solid_ops import _model_palette

    palette = _model_palette(m)
    s = shape.solid
    size = np.linalg.norm(_newells(s.vertices, [f[0] for f in s.faces]), axis=1)
    colours = []
    for colour, image, _name in palette:
        flat = plain_colour(image) if image is not None else None
        colours.append(flat if flat is not None else _mean_colour(_rgb(image)) if image is not None else colour)
    total: dict = {}
    for k, a in zip(shape.part, size):
        total[colours[k]] = total.get(colours[k], 0.0) + a
    main = max(total, key=total.get)
    plain = {main: _plain(main)}
    over, tiles = {}, {}
    pictures = {k: _rgb(p[1]) for k, p in enumerate(palette) if p[1] is not None and plain_colour(p[1]) is None}
    n = s.normals()
    for f, k in enumerate(shape.part):
        k = int(k)
        tex = None
        if k in pictures and shape.uv is not None:
            face = _Face(f"solid:{f}", n[f], s.vertices[s.faces[f][0]], b.base_z)
            if np.all(face.hi - face.lo > 1e-6):
                mine = _triangles_on(shape, f, k)
                if len(mine):
                    st = face.st(shape.V[shape.F[mine]].reshape(-1, 3)).reshape(-1, 3, 2)
                    uv = np.asarray(shape.uv[mine], float)
                    A = np.column_stack([st.reshape(-1, 2), np.ones(3 * len(mine))])
                    K, *_ = np.linalg.lstsq(A, uv.reshape(-1, 2), rcond=None)
                    even = float(np.abs(A @ K - uv.reshape(-1, 2)).max()) < 2e-3 or len(mine) > 400
                    tex = _tiled(pictures[k], K, tiles) if even else None
                    tex = tex if tex is not None else _baked(face, pictures[k], st, uv, K, even)
        if tex is None and colours[k] != main:
            tex = plain.get(colours[k])
            if tex is None:
                tex = plain[colours[k]] = _plain(colours[k])
        if tex is not None:
            over[f"solid:{f}"] = tex
    return {kind: plain[main] for kind in ("walls", "roof", "floor")}, over


def _triangles_on(shape: Shape, f: int, part: int) -> np.ndarray:
    """The model's triangles that lie in face *f*."""
    poly, o, u, v = shape.solid.polygon2d(f)
    n = shape.solid.normal(f)
    c = shape.V[shape.F].mean(axis=1) - o
    near = np.flatnonzero((shape.tag == part) & (np.abs(c @ n) < 4 * FLAT_DIST))
    if not len(near):
        return near
    inside = shapely.intersects_xy(poly.buffer(1e-6), c[near] @ u, c[near] @ v)
    T = shape.V[shape.F[near]]
    way = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flat = np.abs(way @ n) > 0.99 * np.linalg.norm(way, axis=1)
    return near[inside & flat]


# ---------------------------------------------------------------------------------------------- there and back
def _building(prj, m, shape: Shape):
    from .project import _with_solid
    from .outlines import Building

    b = Building(polygon=box(0, 0, 1, 1), base_z=0.0, roof_z=1.0, name=m.name, layer=m.layer,
                 id=max((x.id for x in prj.buildings), default=0) + 1)
    return _with_solid(b, shape.solid)


def _unpainted(m) -> bool:
    """Is the model a flat face as it was drawn, never painted?"""
    from . import face_make

    return str(m.source).startswith(face_make.SOURCE) and m.color is None and all(
        p.image is None and p.color is not None and tuple(int(c) for c in p.color[:3]) == face_make.COLOUR
        for p in m.parts)


def make_editable(prj, mids, most: int = MOST_FACES, unique: bool = True) -> dict:
    """Each model of *mids* becomes a building of flat faces that all face tools work on. One undo step.
    *unique*: copies of a component that hold one become single first (not while one is open for editing: its other
    copies follow by themselves). {"ids": {model id: building id}, "open": ids, "left": [reasons]}."""
    from . import panel_data
    from .solid_ops import _OneStep, _rehome, _unique_for

    rows, left = [], []
    for m in ln._need_free(prj, mids):
        try:
            rows.append((m, kept_shape(m, most)))
        except NotEditable as e:
            left.append(str(e))
    if not rows:
        raise NotEditable(left[0] if left else "Select a model or a face first.")
    built = [(m, shape, _building(prj, m, shape)) for m, shape in rows]  # (raises before anything changes)
    out, is_open = {}, []
    with _OneStep(prj):
        if unique:
            _unique_for(prj, mids=[m.id for m, _s, _b in built])
        for m, shape, b in built:
            b = replace(b, id=max((x.id for x in prj.buildings), default=0) + 1)
            kinds, over = looks_of(m, shape, b)
            prj.buildings.append(b)
            if _unpainted(m):  # a face just drawn: it wears the design's own colours, as any new block
                panel_data.type_new(prj, b.id)
            else:
                prj.building_textures[b.id] = kinds
            if over:
                prj.building_face_textures[b.id] = over
            owner = prj.group(prj.owner_of("model", m.id))
            if owner is not None:
                owner.buildings = list(owner.buildings) + [b.id]
            if ("model", m.id) in prj.ifc_types:
                prj.ifc_types["building", b.id] = prj.ifc_types["model", m.id]
            _rehome(prj, set(), {m.id}, ("b", b.id), shape.solid.triangles()[:2])
            prj.remove_items([], [m.id])
            out[m.id] = b.id
            if not shape.closed:
                is_open.append(b.id)
        prj._rebuild()
    return {"ids": out, "open": is_open, "left": left}


def to_model(prj, bids, unique: bool = True) -> list:
    """The other way: each building becomes a model that looks the same. One undo step. Returns the model ids."""
    from .smooth_mesh import _instead_of_building, building_model
    from .solid_ops import _OneStep, _unique_for

    made = [(int(i), building_model(prj, i)) for i in bids]
    if not made:
        raise ValueError("Select a building or an editable shape first.")
    with _OneStep(prj):
        if unique:
            _unique_for(prj, bids=[i for i, _m in made])
        out = []
        for i, m in made:
            kind = prj.ifc_types.get(("building", i))
            parts = []
            for p in m.parts:
                flat = plain_colour(p.image) if p.image is not None else None
                parts.append(p if flat is None else replace(p, image=None, uv=None, color=flat))
            out.append(_instead_of_building(prj, i, m, _joined_parts(parts)))
            if kind is not None:
                prj.ifc_types["model", out[-1]] = kind
        prj._rebuild()
    return out


def _joined_parts(parts) -> list:
    """Parts of one plain colour become one part."""
    rows: dict = {}
    for p in parts:
        key = ("c", tuple(p.color)) if p.image is None and p.color is not None else ("p", id(p))
        rows.setdefault(key, []).append(p)
    out = []
    for ps in rows.values():
        if len(ps) > 1:
            base = np.cumsum([0] + [len(p.vertices) for p in ps])
            ps = [replace(ps[0], vertices=np.vstack([p.vertices for p in ps]), uv=None,
                          faces=np.vstack([np.asarray(p.faces) + k for p, k in zip(ps, base)]))]
        out += ps
    return out


# ---------------------------------------------------------------------------------------------- one flat face
def polygon_of(s: Solid, f: int) -> Polygon:
    return s.polygon2d(f)[0]
