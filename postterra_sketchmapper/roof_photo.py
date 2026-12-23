"""The photo on a roof stays in its place when the roof's lines are moved ("the image on the roof didn't align with the
roof", the owner, 23 December).

A slope painted with a map (map_piece.piece_for_face) holds a picture cut to that slope alone, laid by plan x, y. Moved,
a ridge makes some slopes bigger than their picture, and past its edge the picture began again: a part of the photo from
the other side of the roof, 18 m away. And a slope that became steeper than 60 degrees was laid as a wall is, with the
photo squeezed over it. So after a roof has changed (Project._put_roof) each such slope is looked at:

* its picture still covers it: it is left alone,
* it grew past it: it takes a picture of the whole roof's place. That is cut from the map when the map is still under it
  (the picture knows where it was cut: map_piece.place_of; in an older file the two are compared), else put together
  from the pictures the roof's slopes had,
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

FROM_ABOVE = map_piece.FROM_ABOVE
MAX_PX = 4096  # the longest side of the picture of a whole roof
MORE = 0.25  # past the old roof the picture is made this much bigger, so a drag does not make a new one at each step
SAME = 14.0  # two pictures of one place differ less than this (of 255, the middle one)
ASIDE = 0.5  # m: and half as much as they do this far aside, or nobody can tell where it was cut
UPRIGHT = 0.05  # |normal z| of the roof's upright edges is less than this
NEAR = 0.02  # m: a building or a map moved less than this stands where it stood
ROWS = 256
KEPT = "_roof_photo"  # Project.__dict__: the last pictures made, for the next step of the drag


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
        return _label(self.tex)


def _label(tex) -> str:
    """The name of the map the picture *tex* was cut from."""
    return str(tex.name).split(map_piece.OF_ITS_PLACE)[0]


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


def _laid(project, b, textures) -> tuple:
    """({id of the picture: _Laid} of the pictures of building *b*'s roof that show their place from above, {id: the
    picture} of those stretched over a steep face, as the photo is over a wall)."""
    faces, out, steep = None, {}, {}
    for key, tex in textures.items():
        name = str(getattr(tex, "name", ""))
        if not map_piece.is_pinned(tex) or not name.endswith((map_piece.OF_ITS_PLACE, FROM_ABOVE)):
            continue
        faces = _faces(project, b) if faces is None else faces
        if key not in faces or _is_level(faces[key][1]) != name.endswith(map_piece.OF_ITS_PLACE):
            if key in faces and name.endswith(map_piece.OF_ITS_PLACE):
                steep[id(tex)] = tex
            continue
        to_uv = _after(np.asarray(tex.pinned, float).reshape(2, 3), faces[key][1])
        a, d = np.diag(to_uv)
        if a > 0 and d > 0 and max(abs(to_uv[0, 1]), abs(to_uv[1, 0])) < 1e-6 * min(a, d) + 1e-9:
            out[id(tex)] = _Laid(tex, to_uv)
    return out, steep


def keep_in_place(project, old_b, old: dict, bid: int) -> None:
    """Building *bid*'s roof has changed from *old_b*'s, whose faces had the pictures *old*: put the photo right on each
    slope of it (see the top of this file)."""
    slot = project.building_face_textures.get(int(bid))
    if not slot or not old:
        return
    was, steep = _laid(project, old_b, old)
    if not was:
        return
    b = project.building(int(bid))
    faces, new, grown, edge = _faces(project, b), {}, {}, set()
    upright = {r[0] for r in project._face_records(b) if r[6] and abs(float(r[2][2])) < UPRIGHT}
    for key, tex in slot.items():
        pic = was.get(id(tex))
        if pic is None:
            if id(tex) in steep and key in faces and _is_level(faces[key][1]):  # it is less steep now
                pics = _of_one_place(tex.cut, None, _label(tex), was.values())
                if pics:
                    grown.setdefault(tuple(id(p) for p in pics), (pics, []))[1].append(key)
            continue
        if key not in faces:
            if key in upright:  # the edge of the roof beside a slope that was steep: not its picture
                edge.add(key)
            continue
        P, g = faces[key]
        uv = P @ pic.to_uv[:, :2].T + pic.to_uv[:, 2]
        spare = 0.75 / np.array(np.asarray(tex.image).shape[1::-1], float)
        if (uv < -spare).any() or (uv > 1 + spare).any():
            pics = _of_one_place(tex.cut, pic, pic.label, was.values())
            grown.setdefault(tuple(id(p) for p in pics), (pics, []))[1].append(key)
        else:
            new[key] = _on(tex, pic.to_uv, g, pic.label)
    for pics, keys in grown.values():
        P = np.vstack([faces[k][0] for k in keys])
        others = [p for p in was.values() if p.label != pics[0].label and p.tex.cut is not None]
        sheet = _whole(project, b, pics, others, np.array([P.min(axis=0), P.max(axis=0)]))
        for k in keys:
            new[k] = _on(sheet.tex, sheet.to_uv, faces[k][1], pics[0].label)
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
def _same_cut(a, b, box) -> bool:
    """Are *a* and *b* (map_piece.place_of) one place of the map, over the *box* of plan metres?"""
    a, b = (np.asarray(v, float).reshape(2, 3) for v in (a, b))
    at = np.array([[x, y, 1.0] for x in np.asarray(box)[:, 0] for y in np.asarray(box)[:, 1]])
    return bool((np.abs(at @ (a - b).T) / np.linalg.norm(b[:, :2], axis=1)).max() < NEAR)


def _of_one_place(cut, own, label, pics) -> list:
    """Those of *pics*, cut from map *label*, that lie as the picture *own* does (None: as one cut at *cut*). One that
    was lined up by hand (in a file of before 23 December: BY_HAND) is no picture for the slopes beside it."""
    out = []
    for p in pics:
        if p.label != label:
            continue
        if p is not own and cut is not None and p.tex.cut is not None:
            if not _same_cut(cut, p.tex.cut, p.box):
                continue
        elif p is not own and own is not None:
            lo, hi = np.maximum(own.box[0], p.box[0]), np.minimum(own.box[1], p.box[1])
            if (hi - lo > 0.1).all() and _differ(own, p, lo, hi) >= SAME:
                continue
        out.append(p)
    return out


def _spots(lo, hi) -> tuple:
    k = (np.arange(16) + 0.5) / 16
    U, T = np.meshgrid(k, k)
    return lo[0] + U * (hi[0] - lo[0]), lo[1] + T * (hi[1] - lo[1])


def _colours(p, X, Y) -> np.ndarray:
    return map_piece._sample_points(SimpleNamespace(image=p.tex.image, world_to_uv=p.to_uv, bounds=None), X, Y,
                                    (0, 0, 0)).astype(int)


def _differ(p, q, lo, hi) -> float:
    """How much the pictures *p* and *q* differ over the box *lo*, *hi*."""
    X, Y = _spots(lo, hi)
    return float(np.median(np.abs(_colours(p, X, Y) - _colours(q, X, Y)).max(axis=2)))


def _whole(project, b, pics, others, need) -> _Laid:
    """The photo of the place of the whole roof: all that *pics* cover and the box *need*. *others*: the roof's pictures
    of other maps, for what lies past the edge of this one."""
    sharp = max(p.sharp for p in pics)
    for p in pics:  # one of an earlier change covers it
        if p.sharp > 0.98 * sharp and p.covers(need):
            return p
    key = (int(b.id), map_piece.frame_of(b).tobytes(), tuple(sorted(id(p.tex.image) for p in pics)))
    made = [v for v in project.__dict__.get(KEPT, ()) if v[0][0] == key[0]]  # (a roof over two maps has two)
    kept = next((v for v in made if v[0] == key), None)
    boxes = np.array([p.box for p in pics])
    lo, hi = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
    if kept is not None:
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
    image = _from_map(project, b, pics, others, lo, hi, W, H)
    if image is None:
        image = _from_pictures(project, others + pics, lo, hi, W, H)
    tex = replace(pics[0].tex, image=image, tile_w=float(w), tile_h=float(h), pinned=None)
    sheet = _Laid(tex, to_uv)
    # (*pics* are kept so that their ids stay theirs)
    project.__dict__[KEPT] = [v for v in made if v is not kept][-1:] + [(key, pics, sheet)]
    return sheet


def _from_map(project, b, pics, others, lo, hi, W, H):
    """The picture cut from the map of *pics* itself, or None: it is gone, or the building stands elsewhere now. Past its
    edge, from the maps of *others*."""
    fr = map_piece.frame_of(b)
    maps = {}
    for m in mtc.find_ground_map_models(project, include_hidden=True):
        s = mtc.sample_from_ground_model(m)
        if s is None or s.image is None:
            continue
        mine = pics if s.label == pics[0].label else [p for p in others if p.label == s.label]
        if mine and s.label not in maps and _still_there(s, fr, mine):
            maps[s.label] = replace(s, image=mtc._to_rgb_uint8(s.image, bg=mtc.NO_DATA))
    own = maps.pop(pics[0].label, None)
    if own is None:
        return None
    x = lo[0] + (np.arange(W) + 0.5) * (hi[0] - lo[0]) / W
    y = hi[1] - (np.arange(H) + 0.5) * (hi[1] - lo[1]) / H
    plain, out = mtc.plain_colour(project, "roof"), np.empty((H, W, 3), np.uint8)
    for r in range(0, H, ROWS):  # (in strips: the sums take 30 times the picture's own memory)
        X, Y = _in_world(fr, *np.meshgrid(x, y[r:r + ROWS]))
        got = map_piece._sample_points(own, X, Y, plain)
        past = ~_on_map(own, X, Y)
        for s in maps.values():
            here = past & _on_map(s, X, Y)
            if here.any():
                got[here] = map_piece._sample_points(s, X[here][None], Y[here][None], plain)[0]
                past &= ~here
        out[r:r + ROWS] = got
    return out


def _in_world(fr, X, Y) -> tuple:
    return fr[0, 0] * X + fr[0, 1] * Y + fr[0, 3], fr[1, 0] * X + fr[1, 1] * Y + fr[1, 3]


def _on_map(sample, X, Y) -> np.ndarray:
    """Which of the world's points (X, Y) are on map *sample*."""
    m = np.asarray(map_piece.place_of(sample, np.eye(4))).reshape(2, 3)
    u, v = (m[k, 0] * X + m[k, 1] * Y + m[k, 2] for k in (0, 1))
    return (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)


def _still_there(sample, fr, pics) -> bool:
    """Is the place the roof's pictures were cut at still the one it stands on, on map *sample*?"""
    now = map_piece.place_of(sample, fr)
    if now is None:
        return False
    if all(p.tex.cut is not None for p in pics):
        return all(_same_cut(p.tex.cut, now, p.box) for p in pics)
    ours, at, on = [], [], []  # a file of before 23 December: do they show what the map has there, and only there?
    for p in pics:
        X, Y = _spots(*p.box)
        ours.append(_colours(p, X, Y))
        at.append(_in_world(fr, X, Y))
        on.append(_on_map(sample, *at[-1]))
    on = np.concatenate(on)
    if not on.any():
        return False

    def differ(dx, dy):
        there = [map_piece._sample_points(sample, X + dx, Y + dy, (0, 0, 0)).astype(int) for X, Y in at]
        return float(np.median(np.abs(np.concatenate(ours) - np.concatenate(there)).max(axis=2)[on]))
    aside = min(differ(dx, dy) for dx, dy in ((ASIDE, 0), (-ASIDE, 0), (0, ASIDE), (0, -ASIDE)))
    return differ(0, 0) < min(SAME, max(0.5 * aside, 1.0))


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
