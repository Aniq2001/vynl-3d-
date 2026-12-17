"""Painting by hand on one surface: a building's face, a sticker, or a model part's picture. No Qt.

A :class:`Surface` is the thing to paint with its picture laid out upright, as one sees it from outside, and the
outline of the face on it. A :class:`Canvas` takes the strokes (round brush, soft edge, see-through; an eraser that
brings back what was there) and keeps each for undo. ``Surface.put`` gives the picture to the design, one undo step.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .picture_spread import faces_of

MAX_SIDE = 2048
MIN_SIDE = 384  # of a plain face's new picture (its longest side)
KEEP_STROKES = 60


# =========================================================================== strokes
class Canvas:
    def __init__(self, image: np.ndarray):
        self.image = np.ascontiguousarray(np.asarray(image, np.uint8)).copy()
        self.clean = self.image.copy()  # what the eraser brings back
        self._undo, self._redo = [], []
        self._now = None  # the stroke being drawn: (before, how much of it, its settings, its box)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def start(self, x: float, y: float, size: float, colour=(0, 0, 0), softness: float = 0.3, opacity: float = 1.0,
              erase: bool = False) -> None:
        """Begin a stroke at pixel (x, y) with a brush *size* pixels wide; *colour* RGB."""
        self.finish()
        r = max(0.5, min(float(size), 4 * MAX_SIDE) / 2)
        self._now = {"before": self.image.copy(), "mask": np.zeros(self.image.shape[:2], np.float32), "at": (x, y),
                     "r": r, "soft": min(1.0, max(0.0, float(softness))), "a": min(1.0, max(0.0, float(opacity))),
                     "colour": np.array([*colour[:3], 255][:self.image.shape[2]], np.float32), "erase": erase,
                     "box": None}
        self.to(x, y)

    def to(self, x: float, y: float) -> tuple | None:
        """Draw on to (x, y). Returns the box (x0, y0, x1, y1) that changed, None when it is off the picture."""
        s = self._now
        if s is None:
            return None
        (px, py), s["at"] = s["at"], (x, y)
        h, w = self.image.shape[:2]
        pad = s["r"] + 2
        x0, x1 = int(max(0, np.floor(min(px, x) - pad))), int(min(w, np.ceil(max(px, x) + pad)))
        y0, y1 = int(max(0, np.floor(min(py, y) - pad))), int(min(h, np.ceil(max(py, y) + pad)))
        if x0 >= x1 or y0 >= y1:
            return None
        X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        dx, dy = x - px, y - py
        length = dx * dx + dy * dy
        t = np.clip(((X - px) * dx + (Y - py) * dy) / length, 0, 1) if length > 1e-12 else 0.0
        d = np.hypot(X - px - t * dx, Y - py - t * dy)
        edge = max(1.0, s["r"] * s["soft"])
        part = np.clip((s["r"] + 0.5 - d) / edge, 0, 1).astype(np.float32)
        part = part * part * (3 - 2 * part) if s["soft"] > 0.05 else part
        m = s["mask"][y0:y1, x0:x1]
        np.maximum(m, part, out=m)  # going over the same place in one stroke does not make it darker
        a = (m * s["a"])[..., None]
        old = s["before"][y0:y1, x0:x1].astype(np.float32)
        new = self.clean[y0:y1, x0:x1].astype(np.float32) if s["erase"] else s["colour"]
        self.image[y0:y1, x0:x1] = np.clip(old * (1 - a) + new * a + 0.5, 0, 255).astype(np.uint8)
        b = s["box"]
        s["box"] = (x0, y0, x1, y1) if b is None else (min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1))
        return x0, y0, x1, y1

    def finish(self) -> bool:
        """End the stroke: from now on it is one step to undo. False when nothing was drawn."""
        s, self._now = self._now, None
        if s is None or s["box"] is None:
            return False
        x0, y0, x1, y1 = s["box"]
        self._step((x0, y0, s["before"][y0:y1, x0:x1].copy(), self.image[y0:y1, x0:x1].copy()))
        return True

    def _step(self, step) -> None:
        self._undo.append(step)
        del self._undo[:-KEEP_STROKES]
        self._redo.clear()

    def replace(self, image, clean=None) -> None:
        """Another picture of the same size (the picture was moved or turned): one step as well."""
        image = np.asarray(image, np.uint8)
        if image.shape != self.image.shape:
            raise ValueError("The picture must keep its size.")
        self.finish()
        was = self.clean
        self.clean = np.array(image if clean is None else clean, np.uint8)
        self._step((0, 0, self.image, image.copy(), was, self.clean))
        self.image = image.copy()

    def undo(self) -> bool:
        self.finish()
        return self._go(self._undo, self._redo, 2)

    def redo(self) -> bool:
        return self._go(self._redo, self._undo, 3)

    def _go(self, a, b, which) -> bool:
        if not a:
            return False
        step = a.pop()
        b.append(step)
        x, y, part = step[0], step[1], step[which]
        self.image[y:y + part.shape[0], x:x + part.shape[1]] = part
        if len(step) > 4:
            self.clean = step[which + 2]
        return True


# =========================================================================== surfaces
@dataclass
class Surface:
    label: str
    kind: str  # "face", "sticker" or "part"
    image: np.ndarray  # upright, row 0 on top
    outline: list  # rings (n, 2) in pixels of the picture
    size: tuple  # metres the picture covers (across, up)
    target: tuple  # (building id, face key), (sticker index,) or (model id, part index)
    source: tuple | None = None  # (picture, its width, its height in metres): what is laid on the face now
    centre: tuple = (0.0, 0.0)  # of the face, in its (s, t)
    lo: tuple = (0.0, 0.0)  # (s, t) of the picture's lower left corner
    uv: np.ndarray | None = None  # a model part's picture places
    mesh: tuple | None = None  # a model part's (triangles, corners)
    _roll: tuple = field(default=(0, 0), repr=False)

    @property
    def pixels_per_metre(self) -> float:
        return self.image.shape[1] / max(self.size[0], 1e-9)

    def placed(self, across: float = 0.0, up: float = 0.0, turn: float = 0.0, scale: float = 1.0) -> np.ndarray:
        """A building face's picture with what is laid on it moved (metres), turned (degrees, left) and made *scale*
        times bigger round the face's middle."""
        if self.source is None:
            return self.image.copy()
        img, tw, th = self.source
        rows, cols = self.image.shape[:2]
        s = self.lo[0] + (np.arange(cols) + 0.5) / cols * self.size[0]
        t = self.lo[1] + (1 - (np.arange(rows) + 0.5) / rows) * self.size[1]
        S, T = np.meshgrid(s, t)
        k = max(1e-3, float(scale))
        a = np.radians(float(turn))
        x, y = S - self.centre[0] - across, T - self.centre[1] - up
        S, T = (x * np.cos(a) + y * np.sin(a)) / k + self.centre[0], (y * np.cos(a) - x * np.sin(a)) / k + self.centre[1]
        return _tiled(img, S / tw, T / th, cols / self.size[0] * tw * k / img.shape[1])

    def lay(self, image) -> None:
        """Take *image* (the size of this one) as what is laid on the face from now on."""
        self.source = (np.roll(np.roll(image, self._roll[0], axis=1), -self._roll[1], axis=0), *self.size)

    def moved_uv(self, across=0.0, up=0.0, turn=0.0, scale=1.0) -> np.ndarray:
        """A model part's picture places after its picture was moved (parts of the picture), turned and scaled."""
        c = (self.uv.min(axis=0) + self.uv.max(axis=0)) / 2
        h, w = self.image.shape[:2]
        p = (self.uv - c - (across, up)) * (w, h)
        a, k = np.radians(float(turn)), max(1e-3, float(scale))
        q = np.column_stack([p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a), p[:, 1] * np.cos(a) - p[:, 0] * np.sin(a)]) / k
        return q / (w, h) + c

    def put(self, prj, image, uv=None) -> None:
        """Give the painted picture to the design (one undo step)."""
        image = np.ascontiguousarray(image).copy()
        if self.kind == "face":
            bid, key = self.target
            if prj.building(bid) is None or not any(r[0] == key for r in prj._face_records(prj.building(bid))):
                raise ValueError("That face is no longer there.")
            now = prj.face_texture_at(bid, face_key=key)
            prj.checkpoint()
            rolled = np.roll(np.roll(image, self._roll[0], axis=1), -self._roll[1], axis=0)
            name = (now.name if now is not None else "") or "Paint"
            prj.set_face_texture(bid, key, rolled, *self.size, name=name if name.endswith("(painted)")
                                 else f"{name} (painted)", checkpoint=False, include_merged=False, clear_stickers=False)
        elif self.kind == "sticker":
            k = self.target[0]
            if not 0 <= k < len(prj.stickers):
                raise ValueError("That sticker is no longer there.")
            prj.checkpoint()
            prj.stickers = [replace(st, image=image) if i == k else st for i, st in enumerate(prj.stickers)]
            prj._refresh_stickers()
        else:
            mid, k = self.target
            m = prj.model(mid)
            if m is None or k >= len(m.parts):
                raise ValueError("That model part is no longer there.")
            prj.checkpoint()
            part = replace(m.parts[k], image=image, uv=m.parts[k].uv if uv is None else np.asarray(uv, float))
            new = replace(m, parts=[part if i == k else p for i, p in enumerate(m.parts)])
            prj.models = [new if x.id == mid else x for x in prj.models]


def _tiled(img, u, v, zoom: float = 1.0) -> np.ndarray:
    """The colours of a repeating picture at u, v (v up), smoothly (made smaller first when it is drawn small)."""
    if zoom < 0.5:
        from PIL import Image

        h, w = img.shape[:2]
        img = np.asarray(Image.fromarray(img).resize((max(1, round(w * zoom)), max(1, round(h * zoom))), Image.BOX))
    h, w = img.shape[:2]
    x, y = (u % 1.0) * w - 0.5, (1 - v % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a, b = img[y0 % h, x0 % w] * (1 - fx) + img[y0 % h, (x0 + 1) % w] * fx, \
        img[(y0 + 1) % h, x0 % w] * (1 - fx) + img[(y0 + 1) % h, (x0 + 1) % w] * fx
    return np.clip(a * (1 - fy) + b * fy + 0.5, 0, 255).astype(np.uint8)


def _window(lo: float, hi: float, px: int) -> tuple:
    """(start, size, whole pixels from 0 to the start) of a picture a little bigger than lo..hi whose pixels fall on
    the pixels of the same picture repeated from 0 on: so nothing is blurred when it goes back on the face."""
    size = (hi - lo) * (1 + 3.0 / max(px - 3, 1)) + 1e-9
    k = int(np.floor(lo / size * px - 1))
    return k / px * size, size, k % px


def _side_name(n) -> str:
    if n[2] > 0.5:
        return "Roof" if n[2] < 0.999 else "Top"
    if n[2] < -0.5:
        return "Underside"
    names = ("East", "North-east", "North", "North-west", "West", "South-west", "South", "South-east")
    return names[int(round(np.degrees(np.arctan2(n[1], n[0])) / 45)) % 8] + " wall"


def face_list(prj, bid: int) -> list:
    """[(label, face key, direction, area)] of a building's faces that can be painted, walls first."""
    b = prj.building(int(bid))
    rows = []
    for f in faces_of(prj, b) if b is not None else ():
        w, h = f.hi - f.lo
        rows.append((f"{_side_name(f.n)} ({w:.1f} × {h:.1f} m)", f.key, f.n, float(w * h), not f.wall))
    count: dict = {}
    out = []
    for label, key, n, area, _flat in sorted(rows, key=lambda r: r[4]):
        count[label] = count.get(label, 0) + 1
        out.append((label if count[label] == 1 else f"{label} #{count[label]}", key, n, area))
    return out


def face_surface(prj, bid: int, key: str) -> Surface:
    """A building's face, its tiles or plain colour drawn out into one picture."""
    b = prj.building(int(bid))
    f = next((x for x in faces_of(prj, b) if x.key == key), None) if b is not None else None
    if f is None:
        raise ValueError("That face is no longer there.")
    tex = prj.face_texture_at(int(bid), face_key=key)
    span = f.hi - f.lo
    img = None
    if tex is not None:
        from .export_nodes import picture

        img = picture(tex.image)
    if img is not None:
        dense = max(img.shape[1] / tex.tile_w, img.shape[0] / tex.tile_h)
        own = abs(tex.tile_w / span[0] - 1) < 0.2 and abs(tex.tile_h / span[1] - 1) < 0.2  # painted before
        cols, rows = (img.shape[1], img.shape[0]) if own else (span * dense).round()
    else:
        cols, rows = span / span.max() * MIN_SIDE
    k = max(1.0, MIN_SIDE / max(cols, rows)) if max(cols, rows) < MIN_SIDE else min(1.0, MAX_SIDE / max(cols, rows))
    exact = img is not None and own and k == 1.0
    cols, rows = max(8, int(round(cols * k))), max(8, int(round(rows * k)))
    (x, w, rx), (y, h, ry) = _window(f.lo[0], f.hi[0], cols), _window(f.lo[1], f.hi[1], rows)
    outline = f.st(f.P if len(f.P) > 2 else f.P)
    if key.startswith("wall:"):
        outline = np.array([f.lo, (f.hi[0], f.lo[1]), f.hi, (f.lo[0], f.hi[1])])
    rings = [np.column_stack([(outline[:, 0] - x) / w * cols, (1 - (outline[:, 1] - y) / h) * rows])]
    label = next((r[0] for r in face_list(prj, bid) if r[1] == key), key)
    s = Surface(label, "face", np.zeros((rows, cols, 3), np.uint8), rings, (float(w), float(h)), (int(bid), key),
                centre=tuple((f.lo + f.hi) / 2), lo=(x, y), _roll=(rx, ry))
    if img is None:
        kind = {"walls": 0, "roof": 1, "floor": 2}[prj._face_key_kind(int(bid), key)]
        s.image[:] = [int(c) for c in prj.colors[kind][:3]]
        s.source = (s.image[:1, :1].copy(), 1.0, 1.0)
        return s
    s.source = (img, float(tex.tile_w), float(tex.tile_h))
    if exact and abs(tex.tile_w - w) < 1e-6 * w and abs(tex.tile_h - h) < 1e-6 * h:
        s.image = np.roll(np.roll(img, -rx, axis=1), ry, axis=0).copy()  # just as it was painted
    else:
        s.image = s.placed()
    return s


def sticker_surface(prj, index: int) -> Surface:
    from .export_nodes import picture

    st = prj.stickers[index]
    img = picture(st.image)
    if img is None:
        raise ValueError("That sticker has no picture to paint on.")
    h, w = img.shape[:2]
    if max(w, h) < 256:  # room to paint on
        from PIL import Image

        k = 256 / max(w, h)
        img = np.asarray(Image.fromarray(img).resize((max(1, round(w * k)), max(1, round(h * k))), Image.BICUBIC))
        h, w = img.shape[:2]
    ring = np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
    return Surface(st.name or f"Sticker {index + 1}", "sticker", img.copy(), [ring], (float(st.width), float(st.height)),
                   (index,))


def part_surface(prj, mid: int, k: int) -> Surface:
    """A model part with a picture: the picture, and where its triangles are on it."""
    m = prj.model(int(mid))
    p = m.parts[k] if m is not None and 0 <= k < len(m.parts) else None
    if p is None or p.image is None or p.uv is None:
        raise ValueError("This part has no picture yet: paint it with a material first.")
    from .export_nodes import picture

    img = picture(p.image)
    V = p.vertices @ m.matrix[:3, :3].T
    t, q = V[p.faces], p.uv[p.faces]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    e, g = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    flat = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]).sum()
    metres = float(np.sqrt(area / flat)) if flat > 1e-12 and area > 0 else 1.0  # about: a picture can be stretched
    return Surface(f"{m.name}, part {k + 1}", "part", img.copy(), part_outline(p.uv, p.faces, img.shape, p.vertices),
                   (metres, metres), (int(mid), int(k)), uv=p.uv.copy(), mesh=(p.faces, p.vertices))


def part_outline(uv, faces, shape, points=None) -> list:
    """The rim of the triangles on the picture, as lines (2, 2) in pixels, moved on to the picture itself. With the
    corners' *points*, surfaces that share a place on the picture (front and back) each keep their rim."""
    h, w = shape[:2]
    uv = np.asarray(uv, float)
    place = np.round(uv if points is None else np.column_stack([uv, points]), 6)
    _u, number = np.unique(place, axis=0, return_inverse=True)
    F = np.asarray(number).reshape(-1)[faces]
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    rim, many = np.unique(e, axis=0, return_counts=True)
    L = np.unique(_u[rim[many == 1]][..., :2], axis=0)[:20_000]
    if not len(L):
        return []
    shift = np.floor(L.reshape(-1, 2).min(axis=0) + 1e-6)
    L = L - shift
    return list(np.stack([L[..., 0] * w, (1 - L[..., 1]) * h], axis=2))


def parts_with_pictures(m) -> list:
    return [k for k, p in enumerate(m.parts) if p.image is not None and p.uv is not None]


__all__ = ["Canvas", "Surface", "face_list", "face_surface", "sticker_surface", "part_surface", "part_outline",
           "parts_with_pictures"]
