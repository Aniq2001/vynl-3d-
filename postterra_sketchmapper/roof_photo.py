"""The photo on a roof stays in its place when the roof's lines are moved ("the image on the roof didn't align with the
roof", the owner, 23 December).

A slope painted with a map (map_piece.piece_for_face) holds a picture cut to that slope alone, laid by plan x, y. Moved,
a ridge makes some slopes bigger than their picture, and past its edge the picture began again: a part of the photo from
the other side of the roof, 18 m away. And a slope that became steeper than 60 degrees was laid as a wall is, with the
photo squeezed over it. So after a roof has changed (Project._put_roof) each such slope is looked at:

* its picture still covers it: it is left alone,
* it grew past it: it takes a picture of the whole roof's place. That is cut from the map when the map is still under it
  (told by comparing the two), else put together from the pictures the roof's slopes had,
* it is steep: it keeps the photo as seen straight from above.

A picture moved by hand (Position Texture), a material and the photo on a wall are left as they were. No Qt here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from . import map_piece
from . import map_texture_copy as mtc

FROM_ABOVE = map_piece.OF_ITS_PLACE + ", from above"  # a steep slope's: not squeezed over it as over a wall
MAX_PX = 4096  # the longest side of the picture of a whole roof
MORE = 0.25  # past the old roof the picture is made this much bigger, so a drag does not make a new one at each step
SAME = 14.0  # the roof's picture and the map differ less than this (of 255, the middle one): it is the map's place still
ROWS = 256
KEPT = "_roof_photo"  # Project.__dict__: the last picture made, for the next step of the drag


@dataclass
class _Laid:
    """A picture laid by plan: uv = to_uv (2, 3) of the metres (x, y) in the building's own frame."""

    tex: object
    to_uv: np.ndarray

    @property
    def box(self) -> np.ndarray:
        """((x0, y0), (x1, y1)) the picture covers."""
        a = self.to_uv
        lo = -a[:, 2] / np.diag(a)
        return np.array([lo, lo + 1.0 / np.diag(a)])

    @property
    def sharp(self) -> float:
        """Its pixels a metre."""
        h, w = np.shape(self.tex.image)[:2]
        return float(max(self.to_uv[0, 0] * w, self.to_uv[1, 1] * h))

    def covers(self, need) -> bool:
        lo, hi = self.box
        return bool((need[0] >= lo - 1e-6).all() and (need[1] <= hi + 1e-6).all())

    @property
    def label(self) -> str:
        return str(self.tex.name).split(map_piece.OF_ITS_PLACE)[0]


def _after(a, g) -> np.ndarray:
    """The affine (2, 3) that does *g* and then *a*."""
    return np.column_stack([a[:, :2] @ g[:, :2], a[:, :2] @ g[:, 2] + a[:, 2]])


def _faces(project, b) -> dict:
    """{face key: (plan (n, 2) of its corners, the affine from plan to the metres its picture is laid by)} for the roof
    faces of building *b* that are not upright, both in the building's own frame."""
    if b is None or b.roof is None:
        return {}
    s = b.roof.solid
    V, F, owner = s.triangles()
    T = np.asarray(V, float)[np.asarray(F)]
    st = map_piece._local_st(project, T, np.full(len(T), int(b.id))).reshape(-1, 3, 2)
    inv = np.linalg.inv(map_piece.frame_of(b))
    plan = (T @ inv[:3, :3].T + inv[:3, 3])[..., :2]
    out = {}
    for f in np.unique(owner):
        P, S = plan[owner == f].reshape(-1, 2), st[owner == f].reshape(-1, 2)
        c = P.mean(axis=0)
        A = np.column_stack([P - c, np.ones(len(P))])
        sv = np.linalg.svd(P - c, compute_uv=False)
        if sv[-1] < 1e-3 * max(sv[0], 1e-9):
            continue  # upright: a line seen from above
        g = np.linalg.lstsq(A, S, rcond=None)[0].T
        if np.abs(A @ g.T - S).max() > 1e-3 or abs(np.linalg.det(g[:, :2])) < 1e-6:
            continue
        if np.abs(g[:, :2] - np.eye(2)).max() < 1e-6 and np.abs(P - S).max() < 1e-5:
            g = np.eye(2, 3)
        else:
            g[:, 2] -= g[:, :2] @ c
        out[f"roof_solid:{int(f)}"] = (P, g)
    return out


def _is_level(g) -> bool:
    return bool(np.array_equal(g, np.eye(2, 3)))


def _laid(project, b, textures) -> dict:
    """{id of the picture: _Laid} of the pictures of building *b*'s roof that show their place from above."""
    faces, out = None, {}
    for key, tex in textures.items():
        name = str(getattr(tex, "name", ""))
        if not map_piece.is_pinned(tex) or not name.endswith((map_piece.OF_ITS_PLACE, FROM_ABOVE)):
            continue
        faces = _faces(project, b) if faces is None else faces
        if key not in faces or _is_level(faces[key][1]) != name.endswith(map_piece.OF_ITS_PLACE):
            continue  # (stretched over a steep face, as the photo is over a wall)
        to_uv = _after(np.asarray(tex.pinned, float).reshape(2, 3), faces[key][1])
        a, d = np.diag(to_uv)
        if a > 0 and d > 0 and max(abs(to_uv[0, 1]), abs(to_uv[1, 0])) < 1e-6 * min(a, d) + 1e-9:
            out[id(tex)] = _Laid(tex, to_uv)
    return out


def keep_in_place(project, old_b, old: dict, bid: int) -> None:
    """Building *bid*'s roof has changed from *old_b*'s, whose faces had the pictures *old*: put the photo right on each
    slope of it (see the top of this file)."""
    slot = project.building_face_textures.get(int(bid))
    if not slot or not old:
        return
    was = _laid(project, old_b, old)
    if not was:
        return
    b = project.building(int(bid))
    faces, new, grown, edge = _faces(project, b), {}, {}, set()
    for key, tex in slot.items():
        pic = was.get(id(tex))
        if pic is None:
            continue
        if key not in faces:  # the upright edge of the roof beside a slope that was steep: not its picture
            edge.add(key)
            continue
        P, g = faces[key]
        uv = P @ pic.to_uv[:, :2].T + pic.to_uv[:, 2]
        spare = 0.75 / np.array(np.asarray(tex.image).shape[1::-1], float)
        if (uv < -spare).any() or (uv > 1 + spare).any():
            grown.setdefault(pic.label, []).append(key)
        else:
            new[key] = _on(tex, pic.to_uv, g, pic.label)
    for label, keys in grown.items():
        pics = [p for p in was.values() if p.label == label]
        P = np.vstack([faces[k][0] for k in keys])
        sheet = _whole(project, b, label, pics, np.array([P.min(axis=0), P.max(axis=0)]))
        for k in keys:
            new[k] = _on(sheet.tex, sheet.to_uv, faces[k][1], label)
    if edge or any(new[k] is not slot[k] for k in new):
        project.building_face_textures[int(bid)] = {k: new.get(k, t) for k, t in slot.items() if k not in edge}


def _on(tex, to_uv, g, label):
    """*tex* laid by plan (*to_uv*) on a face whose pictures are laid by *g* of the plan."""
    if _is_level(g):
        name, pinned = label + map_piece.OF_ITS_PLACE, to_uv
    else:
        inv = np.linalg.inv(g[:, :2])
        name, pinned = label + FROM_ABOVE, _after(to_uv, np.column_stack([inv, -inv @ g[:, 2]]))
    pinned = tuple(float(v) for v in np.asarray(pinned).ravel())
    if tex.name == name and tex.pinned is not None and np.allclose(tex.pinned, pinned, rtol=1e-9, atol=1e-9):
        return tex
    return replace(tex, pinned=pinned, name=name)


# --------------------------------------------------------------------------- the picture of the whole roof
def _whole(project, b, label, pics, need) -> _Laid:
    """The photo of the place of the whole roof: all that *pics* cover and the box *need*."""
    sharp = max(p.sharp for p in pics)
    for p in pics:  # one of an earlier change covers it
        if p.sharp > 0.98 * sharp and p.covers(need):
            return p
    key = (int(b.id), label, map_piece.frame_of(b).tobytes(), tuple(sorted(id(p.tex.image) for p in pics)))
    kept = project.__dict__.get(KEPT)
    boxes = np.array([p.box for p in pics])
    lo, hi = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
    if kept is not None and kept[0] == key:
        if kept[2].covers(need):
            return kept[2]
        lo, hi = kept[2].box
    size = hi - lo
    lo = np.where(need[0] < lo - 1e-6, need[0] - MORE * size, lo)
    hi = np.where(need[1] > hi + 1e-6, need[1] + MORE * size, hi)
    w, h = np.maximum(hi - lo, 1e-3)
    sharp = min(sharp, MAX_PX / max(w, h))
    W, H = max(2, math.ceil(w * sharp - 1e-6)), max(2, math.ceil(h * sharp - 1e-6))
    to_uv = np.array([[1.0 / w, 0.0, -lo[0] / w], [0.0, 1.0 / h, -lo[1] / h]])
    image = _from_map(project, b, label, pics, lo, hi, W, H)
    if image is None:
        image = _from_pictures(project, pics, lo, hi, W, H)
    tex = replace(pics[0].tex, image=image, tile_w=float(w), tile_h=float(h), pinned=None)
    sheet = _Laid(tex, to_uv)
    project.__dict__[KEPT] = (key, pics, sheet)  # (*pics* are kept so that their ids stay theirs)
    return sheet


def _from_map(project, b, label, pics, lo, hi, W, H):
    """The picture cut from the map *label* itself, or None: it is gone, or the building stands elsewhere now."""
    fr = map_piece.frame_of(b)
    for m in mtc.find_ground_map_models(project, include_hidden=True):
        s = mtc.sample_from_ground_model(m)
        if s is None or s.image is None or s.label != label or not _still_there(s, fr, pics):
            continue
        s = replace(s, image=mtc._to_rgb_uint8(s.image, bg=mtc.NO_DATA))
        x = lo[0] + (np.arange(W) + 0.5) * (hi[0] - lo[0]) / W
        y = hi[1] - (np.arange(H) + 0.5) * (hi[1] - lo[1]) / H
        plain, out = mtc.plain_colour(project, "roof"), np.empty((H, W, 3), np.uint8)
        for r in range(0, H, ROWS):  # (in strips: the sums take 30 times the picture's own memory)
            X, Y = np.meshgrid(x, y[r:r + ROWS])
            got = map_piece._sample_points(s, fr[0, 0] * X + fr[0, 1] * Y + fr[0, 3],
                                           fr[1, 0] * X + fr[1, 1] * Y + fr[1, 3], plain)
            if got is None:
                return None
            out[r:r + ROWS] = got
        return out
    return None


def _still_there(sample, fr, pics) -> bool:
    """Do the roof's pictures show what map *sample* has there now?"""
    k = (np.arange(16) + 0.5) / 16
    U, T = np.meshgrid(k, k)
    diff = []
    for p in pics:
        lo, hi = p.box
        X, Y = lo[0] + U * (hi[0] - lo[0]), lo[1] + T * (hi[1] - lo[1])
        ours = map_piece._sample_points(SimpleNamespace(image=p.tex.image, world_to_uv=p.to_uv, bounds=None), X, Y,
                                        (0, 0, 0))
        there = map_piece._sample_points(sample, fr[0, 0] * X + fr[0, 1] * Y + fr[0, 3],
                                         fr[1, 0] * X + fr[1, 1] * Y + fr[1, 3], (0, 0, 0))
        if there is None:
            return False
        diff.append(np.abs(ours.astype(int) - there.astype(int)).max(axis=2).ravel())
    return float(np.median(np.concatenate(diff))) < SAME


def _from_pictures(project, pics, lo, hi, W, H) -> np.ndarray:
    """The picture put together from *pics*; where none of them reaches, the colour of a plain roof."""
    out = np.empty((H, W, 3), np.uint8)
    out[...] = mtc.plain_colour(project, "roof")
    x = lo[0] + (np.arange(W) + 0.5) * (hi[0] - lo[0]) / W
    y = hi[1] - (np.arange(H) + 0.5) * (hi[1] - lo[1]) / H
    for p in pics:
        a, c = p.box
        cols = np.flatnonzero((x >= a[0]) & (x <= c[0]))
        rows = np.flatnonzero((y >= a[1]) & (y <= c[1]))
        src = SimpleNamespace(image=p.tex.image, world_to_uv=p.to_uv, bounds=None)
        for r in range(0, len(rows), ROWS):
            part = rows[r:r + ROWS]
            if len(cols):
                X, Y = np.meshgrid(x[cols], y[part])
                out[part[0]:part[-1] + 1, cols[0]:cols[-1] + 1] = map_piece._sample_points(src, X, Y, (0, 0, 0))
    return out
