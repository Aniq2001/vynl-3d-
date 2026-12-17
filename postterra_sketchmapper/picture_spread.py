"""One picture spread across many faces, and a texture that runs on round a building's corners. No Qt.

Both make ordinary textures: a building's face gets a picture of its own (project.building_face_textures), made so
that the app's way of laying pictures on faces (texturing.box_uv: along the wall and up from the building's foot, or
in plan on roofs) shows it just where it belongs; a placed model gets picture places (uv) on the parts that look the
chosen way. Like every texture here they are fixed in the world: a building that is moved afterwards slides under
them, so do this last."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from shapely.geometry.polygon import orient

from .loaders import MeshPart

VIEWS = {"front": "Front", "back": "Back", "left": "Left", "right": "Right", "top": "Top", "view": "As I see it now"}
FITS = {"stretch": "Stretch to fit", "cover": "Fill, cut off what is too much", "width": "Keep its shape, full width"}
FACING = 0.08  # a face is painted when it looks this much (cosine) towards the one who looks
MAX_PX = 2048  # longest side of one face's picture
MIN_PX = 8
MAX_FACES = 4000


# =========================================================================== where the picture comes from
@dataclass
class Look:
    """A way of looking: *right* and *up* of the picture and *ahead*; *eye* for a perspective view, None for a flat
    one (everything seen from the same side)."""

    right: np.ndarray
    up: np.ndarray
    ahead: np.ndarray
    eye: np.ndarray | None = None

    def places(self, P) -> np.ndarray:
        """Where points are in the picture's plane, (n, 2)."""
        P = np.asarray(P, float).reshape(-1, 3)
        if self.eye is None:
            return np.column_stack([P @ self.right, P @ self.up])
        q = P - self.eye
        deep = np.maximum(q @ self.ahead, 1e-6)
        return np.column_stack([q @ self.right / deep, q @ self.up / deep])

    def faces(self, normal, at) -> bool:
        """Does a face looking along *normal* at *at* look at us?"""
        d = self.ahead if self.eye is None else np.asarray(at, float) - self.eye
        d = d / (np.linalg.norm(d) or 1.0)
        return float(np.dot(normal, d)) < -FACING


def look_from(name: str) -> Look:
    """Front (from the south), back, left, right or top, seen flat."""
    right, up, ahead = {"front": ((1, 0, 0), (0, 0, 1), (0, 1, 0)), "back": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
                        "right": ((0, 1, 0), (0, 0, 1), (-1, 0, 0)), "left": ((0, -1, 0), (0, 0, 1), (1, 0, 0)),
                        "top": ((1, 0, 0), (0, 1, 0), (0, 0, -1))}[name]
    return Look(np.array(right, float), np.array(up, float), np.array(ahead, float))


def look_of_camera(position, focal_point, view_up, parallel: bool = False) -> Look:
    p = np.asarray(position, float)
    ahead = np.asarray(focal_point, float) - p
    ahead /= np.linalg.norm(ahead) or 1.0
    right = np.cross(ahead, np.asarray(view_up, float))
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(ahead, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    return Look(right, np.cross(right, ahead), ahead, None if parallel else p)


# =========================================================================== a face and its picture plane
class _Face:
    """A building's face with the way box_uv lays pictures on it: (s, t) in metres, and back to the point."""

    def __init__(self, key, normal, points, base_z):
        n = np.asarray(normal, float)
        self.key, self.n, self.P = key, n / (np.linalg.norm(n) or 1.0), np.asarray(points, float)
        self.wall, self.base = abs(self.n[2]) < 0.5, float(base_z)
        self.d = float(np.mean(self.P @ self.n))
        if self.wall:
            h = np.hypot(self.n[0], self.n[1])
            self.out = np.array([self.n[0] / h, self.n[1] / h])
            self.along = np.array([-self.out[1], self.out[0]])
            self.flat = h
        q = self.st(self.P)
        self.lo, self.hi = q.min(axis=0), q.max(axis=0)

    def st(self, P) -> np.ndarray:
        P = np.asarray(P, float)
        return np.column_stack([P[:, :2] @ self.along, P[:, 2] - self.base]) if self.wall else P[:, :2].copy()

    def point(self, s, t) -> np.ndarray:
        """The points of the face's plane at (s, t)."""
        if not self.wall:
            return np.column_stack([s, t, (self.d - self.n[0] * s - self.n[1] * t) / self.n[2]])
        z = t + self.base
        w = (self.d - self.n[2] * z) / self.flat
        return np.column_stack([np.outer(s, self.along) + np.outer(w, self.out), z])


def faces_of(prj, b) -> list:
    """The faces of a building as _Face, with their keys."""
    out = []
    for key, _kind, n, _c, _lo, _hi, _r in prj._face_records(b):
        if np.linalg.norm(n) < 1e-9:
            continue
        if key.startswith(("solid:", "roof_solid:")):
            s = b.solid if key.startswith("solid:") else b.roof.solid
            P = s.vertices[s.faces[int(key.split(":")[1])][0]]
        elif key.startswith("wall:"):
            ring, e = map(int, key.split(":")[1:])
            poly = orient(b.polygon, 1.0)
            c = np.asarray([poly.exterior, *poly.interiors][ring].coords)[e:e + 2, :2]
            P = np.vstack([np.column_stack([c, np.full(2, z)]) for z in (b.base_z, b.roof_z)])
        else:
            c = np.asarray(b.polygon.exterior.coords)[:-1, :2]
            P = np.column_stack([c, np.full(len(c), b.roof_z if key.startswith("roof") else b.base_z)])
        f = _Face(key, n, P, b.base_z)
        if np.all(f.hi - f.lo > 1e-6):
            out.append(f)
    return out


def _sample(img: np.ndarray, u, v) -> np.ndarray:
    """The picture's colours at u, v (0..1, v up), smoothly; at its edge the edge's colour goes on."""
    h, w = img.shape[:2]
    x, y = np.clip(u * w - 0.5, 0, w - 1), np.clip((1.0 - v) * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    b = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return np.clip(a * (1 - fy) + b * fy + 0.5, 0, 255).astype(np.uint8)


def face_picture(f: _Face, colour_at, px_per_m: float) -> tuple:
    """(picture, its width, its height in metres) of a face: *colour_at* gives the colours of points. The picture is a
    little bigger than the face, and starts where box_uv starts counting, so that it lies in place."""
    size = (f.hi - f.lo) * 1.02 + 1e-4
    lo = (f.lo + f.hi - size) / 2
    cols, rows = (int(np.clip(np.ceil(m * px_per_m), MIN_PX, MAX_PX)) for m in size)
    s = (np.arange(cols) + 0.5) / cols * size[0]
    t = (1.0 - (np.arange(rows) + 0.5) / rows) * size[1]
    s, t = lo[0] + (s - lo[0]) % size[0], lo[1] + (t - lo[1]) % size[1]
    S, T = np.meshgrid(s, t)
    return colour_at(f.point(S.ravel(), T.ravel())).reshape(rows, cols, -1), float(size[0]), float(size[1])


# =========================================================================== spreading a picture
def _window(lo, hi, shape, fit: str) -> tuple:
    """(lo, hi) of the picture in the plane of the look, for faces that fill lo..hi there."""
    size = np.maximum(hi - lo, 1e-9)
    want = shape[1] / shape[0]
    if fit == "width":  # standing on the lower edge
        return lo, lo + (size[0], size[0] / want)
    if fit == "cover":
        w, h = max(size[0], size[1] * want), max(size[1], size[0] / want)
        mid = (lo + hi) / 2
        return mid - (w / 2, h / 2), mid + (w / 2, h / 2)
    return lo, lo + size


def spread(prj, image, look: Look, bids=(), mids=(), fit: str = "stretch", name: str = "Picture",
           every: bool = False, faces: dict | None = None) -> int:
    """Spread *image* over the buildings *bids* and models *mids* as seen by *look* (one undo step). *faces*: only
    these face keys of a building {bid: keys}. *every*: the faces that look away too (the picture goes through).
    Returns how many faces and parts got it."""
    from .export_nodes import picture

    img = picture(image)
    if img is None:
        raise ValueError("That picture can't be used.")
    rgb = img[..., :3]
    chosen, points = [], []
    for bid in bids:
        b = prj.building(int(bid))
        if b is None:
            continue
        keep = None if faces is None or bid not in faces else set(faces[bid])
        for f in faces_of(prj, b):
            if (keep is None or f.key in keep) and (every or look.faces(f.n, f.P.mean(axis=0))):
                chosen.append((int(bid), f))
                points.append(f.P)
    if len(chosen) > MAX_FACES:
        raise ValueError(f"That is {len(chosen):,} faces: at most {MAX_FACES:,} can share a picture.")
    parts = []
    for mid in mids:
        m = prj.model(int(mid))
        for k, p in enumerate(m.parts if m is not None else ()):
            V = p.vertices @ m.matrix[:3, :3].T + m.matrix[:3, 3]
            t = V[p.faces]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            size = np.linalg.norm(n, axis=1)
            n = n * (np.sign(np.linalg.det(m.matrix[:3, :3])) or 1.0) / np.where(size > 1e-15, size, 1.0)[:, None]
            if every:
                seen = size > 1e-15
            elif look.eye is None:
                seen = (n @ look.ahead < -FACING) & (size > 1e-15)
            else:
                d = t.mean(axis=1) - look.eye
                seen = (np.einsum("ij,ij->i", n, d) < -FACING * np.linalg.norm(d, axis=1)) & (size > 1e-15)
            if seen.any():
                parts.append((m, k, V, seen))
                points.append(V[np.unique(p.faces[seen])])
    if not points:
        raise ValueError("None of the selected things has a face that looks that way.")
    P = np.vstack(points)
    if look.eye is not None and ((P - look.eye) @ look.ahead).min() < 1e-3:
        raise ValueError("Part of the selection is behind you: step back so that you see all of it, then try again.")
    q = look.places(P)
    lo, hi = _window(q.min(axis=0), q.max(axis=0), rgb.shape, fit)
    whole = hi - lo

    def colour_at(points3):
        uv = (look.places(points3) - lo) / whole
        return _sample(rgb, uv[:, 0], uv[:, 1])

    made = []
    for bid, f in chosen:
        # as sharp as the picture itself is there
        ends = look.places(f.point(np.array([f.lo[0], f.hi[0], f.lo[0]]), np.array([f.lo[1], f.lo[1], f.hi[1]])))
        px = np.linalg.norm((ends[1:] - ends[0]) / whole * (rgb.shape[1], rgb.shape[0]), axis=1) / (f.hi - f.lo)
        made.append((bid, f.key, *face_picture(f, colour_at, float(np.clip(px.max() * 1.2, 4.0, 400.0)))))
    prj.checkpoint()
    for bid, key, pic, w, h in made:
        prj.set_face_texture(bid, key, pic, w, h, name=name, checkpoint=False, include_merged=False,
                             clear_stickers=False)
    fresh: dict = {}
    for m, k, V, seen in parts:
        p = m.parts[k]
        uv = (look.places(V) - lo) / whole
        mean = tuple(int(c) for c in rgb.reshape(-1, 3)[::max(1, rgb.size // 30000)].mean(axis=0))
        rows = fresh.setdefault(m.id, {})
        rows[k] = [_only(p, seen, uv=uv, image=img, color=mean)] + ([] if seen.all() else [_only(p, ~seen)])
    for mid, rows in fresh.items():
        m = prj.model(mid)
        new = replace(m, parts=[q for k, p in enumerate(m.parts) for q in rows.get(k, [p])])
        prj.models = [new if x.id == mid else x for x in prj.models]
    return len(made) + len(parts)


def _only(p: MeshPart, which, **looks) -> MeshPart:
    """The faces *which* of a part, with new *looks* (uv for its old corners)."""
    used, inv = np.unique(p.faces[which], return_inverse=True)
    uv = looks.pop("uv", p.uv)
    return replace(p, vertices=p.vertices[used], faces=inv.reshape(-1, 3).astype(np.int64),
                   uv=uv[used] if uv is not None else None, **looks)


# =========================================================================== round the walls
def wall_texture(prj, bid: int):
    """The texture most of a building's wall area has now (None: plain walls)."""
    area: dict = {}
    b = prj.building(int(bid))
    for f in faces_of(prj, b) if b is not None else ():
        if f.wall:
            t = prj.face_texture_at(int(bid), face_key=f.key)
            row = area.setdefault(id(t), [0.0, t])
            row[0] += float(np.prod(f.hi - f.lo))
    return max(area.values(), key=lambda r: r[0])[1] if area else None


def wrap_walls(prj, bids, image=None, tile=None, name: str = "", close: bool = True, storey: float | None = None,
               rows: int = 1) -> int:
    """Run a texture on round the corners of the buildings *bids* (one undo step): the picture on each wall goes on
    where the wall before it stopped. *image*, *tile* (metres): what to use, default what is on the walls now.
    *close*: a whole number of pictures goes round, so it also fits where the end meets the start. *storey*: the
    picture's height so that *rows* pictures fill each storey of that height. Returns how many walls changed."""
    from .export_nodes import picture

    jobs = []
    for bid in bids:
        b = prj.building(int(bid))
        if b is None:
            continue
        now = wall_texture(prj, bid) if image is None else None
        img = picture(now.image if now is not None else image)
        if img is None:
            raise ValueError("These walls have no picture yet: paint them first, or choose a picture.")
        w, h = (now.tile_w, now.tile_h) if now is not None else (tile or (1.0, 1.0))
        if not (w > 0 and h > 0 and np.isfinite([w, h]).all()):
            raise ValueError("The picture's size must be more than 0.")
        if storey:
            if not 0.1 < storey < 1000 or not 1 <= rows <= 100:
                raise ValueError("The storey height must be between 0.1 and 1000 m.")
            h = storey / rows
        poly = orient(b.polygon, 1.0)
        rings = [poly.exterior, *poly.interiors]
        turned: dict = {}
        for f in faces_of(prj, b):
            if not f.wall:
                continue
            start = f.point(np.array([f.lo[0]]), np.array([f.lo[1]]))[0, :2]
            middle = f.point((f.lo + f.hi)[:1] / 2, (f.lo + f.hi)[1:] / 2)[0, :2]
            ring = min(rings, key=lambda r: r.distance(_pt(middle)))
            around = ring.project(_pt(start))
            if around > ring.length - 1e-6:
                around = 0.0
            if f.key.startswith("wall:"):  # exactly: a ring can touch itself
                r, e = map(int, f.key.split(":")[1:])
                c = np.asarray(rings[r].coords)[:, :2]
                ring, around = rings[r], float(np.linalg.norm(np.diff(c[:e + 1], axis=0), axis=1).sum())
            tw = ring.length / max(1, round(ring.length / w)) if close else w
            shift = int(round((f.lo[0] - around) / tw % 1.0 * img.shape[1])) % img.shape[1]
            key = (shift, round(tw, 6))
            if key not in turned:
                turned[key] = np.roll(img, shift, axis=1) if shift else img
            jobs.append((int(bid), f.key, turned[key], tw, h, name or (now.name if now is not None else "Wrapped")))
    if not jobs:
        raise ValueError("Select buildings with walls first.")
    prj.checkpoint()
    done: dict = {}
    from .project import SurfaceTexture

    for bid, key, pic, w, h, label in jobs:
        tex = done.setdefault((id(pic), w, h), SurfaceTexture(pic, float(w), float(h), label))  # drawn together
        prj.building_face_textures.setdefault(bid, {})[key] = tex
    return len(jobs)


def _pt(c):
    from shapely.geometry import Point

    return Point(float(c[0]), float(c[1]))
