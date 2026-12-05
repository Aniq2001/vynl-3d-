"""Facade from a photo: the real design of a building, taken from a photo and put onto a wall of a 3D building.

1. **Find the facade** in the photo: its four corners, from the longest straight edges round it (the roof line, the
   ground line and the building's two corners). When no edges stand out, the whole photo is the facade. The user
   can drag the corners.
2. **Straighten** it: the perspective is taken out and the picture is stretched to the wall's real size, so it is
   seen square-on and every pixel has a size in metres.
3. **Pick out the details**: windows, doors, signboards and balconies, the boxes that stand out from the wall's own
   colour.
4. **Stick it on** in one Undo step: the whole facade as one wall-sized picture (drawn behind other stickers), each
   detail as a sticker at its real place and size, or both.

Everything goes on as stickers, so it moves, turns and goes away with its building, is saved in the project and is
exported like any other sticker. The building's own colours and textures are never changed: a whole-facade picture
covers its wall, and deleting it (or Undo) shows the wall as it was.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from .walls import building_walls, sticker_wall

DETAIL_KINDS = ("window", "door", "sign", "balcony")
KIND_LABELS = {"window": "Window", "door": "Door", "sign": "Signboard", "balcony": "Balcony"}
MODES = ("details", "whole", "both")  # what goes on the wall
STICKER_PREFIX = "Facade"  # names of the stickers this tool makes ("Facade: South wall", "Facade window 2: ...")
EDGE = 0.002  # m: a whole-facade picture stays this far inside its wall, so it never folds round a corner
WORK_PX_PER_M = 20  # details are looked for at 5 cm a pixel
MAX_SIDE = 2048  # longest side of a straightened facade (pixels)
MAX_PHOTO_SIDE = 3200  # bigger photos are made smaller when they are read
MIN_DETAIL = 0.35  # m: smaller boxes are not details


# ------------------------------------------------------------------------------------------------ the wall
@dataclass
class FacadeWall:
    """One wall of a building, as a flat strip: *segments* run from the viewer's left to right (standing outside),
    from *base_z* up to *top_z*."""
    building_id: int
    index: int  # into walls.building_walls()
    name: str
    segments: list = field(repr=False)  # [(a xy, b xy)]
    base_z: float
    top_z: float

    @property
    def lengths(self) -> np.ndarray:
        return np.array([float(np.hypot(*(b - a))) for a, b in self.segments])

    @property
    def length(self) -> float:
        return float(self.lengths.sum())

    @property
    def height(self) -> float:
        return float(self.top_z - self.base_z)

    @property
    def aspect(self) -> float:
        return self.length / max(self.height, 1e-9)

    def at(self, s: float) -> tuple:
        """(xy, outward normal xy) of the point *s* metres along the wall from its left end."""
        lengths = self.lengths
        s = float(np.clip(s, 0.0, lengths.sum()))
        last = len(lengths) - 1
        for k, ((a, b), length) in enumerate(zip(self.segments, lengths)):
            if s <= length or k == last:
                t = (b - a) / max(length, 1e-12)
                return a + t * min(s, length), np.array([t[1], -t[0]])
            s -= length
        raise ValueError("A wall needs at least one edge")

    def point(self, u: float, v: float) -> tuple:
        """(xyz, normal) of a point of the facade picture: *u* 0..1 from left to right, *v* 0..1 from the top."""
        xy, n = self.at(u * self.length)
        return np.array([xy[0], xy[1], self.top_z - v * self.height]), np.array([n[0], n[1], 0.0])


def facade_walls(building) -> list[FacadeWall]:
    """The walls of a building that can take a facade (every wall but the courtyard)."""
    return [FacadeWall(building.id, w.index, w.name, [(np.asarray(a, float), np.asarray(b, float))
                                                      for a, b in w.segments],
                       float(building.base_z), float(building.roof_z))
            for w in building_walls(building.polygon) if not w.courtyard]


# ------------------------------------------------------------------------------------------------ photos
def load_photo(path) -> np.ndarray:
    """A photo as RGB (uint8), turned the way the camera was held, and no bigger than MAX_PHOTO_SIDE."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > MAX_PHOTO_SIDE:
            f = MAX_PHOTO_SIDE / max(im.size)
            im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.Resampling.LANCZOS)
        return np.asarray(im).copy()


def _rgb(image) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8, copy=False)


def _resized(img: np.ndarray, size) -> np.ndarray:
    from PIL import Image

    w, h = int(size[0]), int(size[1])
    if (img.shape[1], img.shape[0]) == (w, h):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.LANCZOS))


def whole_photo(image, inset: float = 0.0) -> np.ndarray:
    """The corners of the whole photo (TL, TR, BR, BL), *inset* of the way in."""
    h, w = np.asarray(image).shape[:2]
    dx, dy = w * inset, h * inset
    return np.array([[dx, dy], [w - dx, dy], [w - dx, h - dy], [dx, h - dy]], float)


# ------------------------------------------------------------------------------------------------ 1. corners
def _longest_runs(A: np.ndarray) -> tuple:
    """Length and end index of the longest run of True along the last axis of *A*."""
    n = A.shape[-1]
    idx = np.arange(n)
    last_false = np.maximum.accumulate(np.where(A, -1, idx), axis=-1)
    run = idx - last_false
    end = run.argmax(axis=-1)
    return np.take_along_axis(run, end[..., None], axis=-1)[..., 0], end


def _line_candidates(strength: np.ndarray, max_slope: float = 0.3, slopes: int = 25) -> list:
    """Straight lines that run down the picture (x = x0 + k (y - yc)), as (score, k, x0) with score the longest
    unbroken stretch over the picture's height. Short gaps (a lamp post, a gutter bracket) are bridged."""
    h, w = strength.shape
    on = strength > 0
    ys, xs = np.nonzero(on)
    if len(xs) == 0:
        return []
    yc = (h - 1) / 2.0
    pad = int(np.ceil(max_slope * h / 2)) + 2
    ks = np.linspace(-max_slope, max_slope, slopes)
    occ = np.zeros((slopes, w + 2 * pad, h), bool)
    for i, k in enumerate(ks):
        bins = np.round(xs - k * (ys - yc)).astype(int) + pad
        occ[i, bins, ys] = True
    occ = occ | np.roll(occ, 1, axis=1) | np.roll(occ, -1, axis=1)  # a line a pixel off still counts
    gap = max(2, int(round(h * 0.03)))
    occ = ndimage.maximum_filter1d(occ.view(np.uint8), gap, axis=2, mode="constant")
    occ = ndimage.minimum_filter1d(occ, gap, axis=2, mode="nearest").astype(bool)
    run, _end = _longest_runs(occ)
    score = run / float(h)
    order = np.argsort(score, axis=None)[::-1]
    found = []
    for flat in order[:400]:
        i, b = np.unravel_index(flat, score.shape)
        sc = float(score[i, b])
        if sc < 0.2:
            break
        x0, k = float(b - pad), float(ks[i])
        tol = max(3.0, 0.03 * w)
        if any(abs(x0 - f[2]) < tol and abs(k - f[1]) * h / 2 < tol for f in found):  # the same line again
            continue
        found.append((sc, k, x0))
        if len(found) >= 16:
            break
    return found


def _pick(lines, low: bool, size: float, keep: float = 0.8):
    """Of the lines on one side of the middle, the outermost of the longest ones (None when there are none)."""
    side = [ln for ln in lines if ln[0] >= 0.3 and (ln[2] < size * 0.45 if low else ln[2] > size * 0.55)]
    if not side:
        return None
    best = max(ln[0] for ln in side)
    strong = [ln for ln in side if ln[0] >= keep * best]
    return min(strong, key=lambda ln: ln[2]) if low else max(strong, key=lambda ln: ln[2])


def _cross(vert, hori, yc: float, xc: float) -> tuple:
    """Where x = xv + kv (y - yc) meets y = yh + kh (x - xc)."""
    kv, xv = vert
    kh, yh = hori
    x = (xv + kv * (yh - kh * xc - yc)) / (1.0 - kv * kh)
    return x, yh + kh * (x - xc)


def _convex(quad: np.ndarray) -> bool:
    turns = []
    for i in range(4):
        a, b, c = quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]
        (ux, uy), (vx, vy) = b - a, c - b
        turns.append(float(ux * vy - uy * vx))
    return all(t > 0 for t in turns) or all(t < 0 for t in turns)


def _area(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def find_corners(image) -> np.ndarray:
    """The facade's corners in the photo, (4, 2) pixels: top-left, top-right, bottom-right, bottom-left.

    The roof line and the ground line are the top-most and bottom-most long, nearly level edges; the building's
    corners are the outer-most of the longest nearly upright edges. A side with no such edge is the photo's edge.
    """
    from PIL import Image

    img = _rgb(image)
    h0, w0 = img.shape[:2]
    f = min(1.0, 360.0 / max(h0, w0))
    w, h = max(8, round(w0 * f)), max(8, round(h0 * f))
    small = np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR), float) / 255.0
    small = ndimage.gaussian_filter(small, (1.0, 1.0, 0))
    gx = np.sqrt((ndimage.sobel(small, axis=1) ** 2).sum(axis=2))  # colour edges: a cream wall on a pale sky
    gy = np.sqrt((ndimage.sobel(small, axis=0) ** 2).sum(axis=2))  # is as grey as the sky, not as coloured
    mag = np.hypot(gx, gy)
    strong = mag > max(float(np.percentile(mag, 80)), 0.08 * float(mag.max()), 1e-6)
    upright = strong & (gx > gy)
    level = strong & (gy > gx)

    verts = _line_candidates(upright.astype(float))
    horis = _line_candidates(level.T.astype(float))  # in the turned picture a level line runs "down"
    left, right = _pick(verts, True, w), _pick(verts, False, w)
    top, bottom = _pick(horis, True, h, keep=0.6), _pick(horis, False, h, keep=0.6)
    yc, xc = (h - 1) / 2.0, (w - 1) / 2.0
    lv = (left[1], left[2]) if left else (0.0, 0.0)
    rv = (right[1], right[2]) if right else (0.0, float(w))
    th = (top[1], top[2]) if top else (0.0, 0.0)
    bh = (bottom[1], bottom[2]) if bottom else (0.0, float(h))
    quad = np.array([_cross(lv, th, yc, xc), _cross(rv, th, yc, xc), _cross(rv, bh, yc, xc), _cross(lv, bh, yc, xc)])
    quad[:, 0] = np.clip(quad[:, 0], 0.0, w)
    quad[:, 1] = np.clip(quad[:, 1], 0.0, h)
    quad /= f
    if not _convex(quad) or _area(quad) < 0.12 * w0 * h0 or min(
            np.hypot(*(quad[i] - quad[(i + 1) % 4])) for i in range(4)) < 0.1 * min(w0, h0):
        return whole_photo(img)
    found = [ln is not None for ln in (top, right, bottom, left)]  # edge i runs from corner i to corner i + 1
    sharp = _sharpen(img, quad, found, reach=int(np.ceil(2.5 / f)))
    return sharp if _convex(sharp) and _area(sharp) >= 0.12 * w0 * h0 else quad


def _sharpen(img: np.ndarray, quad: np.ndarray, found, reach: int) -> np.ndarray:
    """The corners again, with each found edge fitted to the full-size photo: the small picture puts an edge up to
    a few pixels off, which shows as a strip of sky or tree along a whole-facade picture."""
    h, w = img.shape[:2]
    chans = [img[..., c].astype(np.float32) for c in range(3)]

    def colour(xy):  # bilinear colours at (..., 2) points
        coords = [xy[..., 1].clip(0, h - 1), xy[..., 0].clip(0, w - 1)]
        return np.stack([ndimage.map_coordinates(ch, coords, order=1) for ch in chans], axis=-1)

    lines = []  # (point, direction) of each edge
    offs = np.arange(-reach, reach + 1, dtype=float)
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
        if not found[i]:
            lines.append((a, d))
            continue
        n = np.array([-d[1], d[0]])
        pts = a + np.linspace(0.12, 0.88, 31)[:, None] * (b - a)
        probe = pts[:, None, :] + offs[None, :, None] * n
        vals = 0.0
        for s in (-1.5, 0.0, 1.5):  # the colour change across the edge, averaged over a few pixels along it
            vals = vals + np.linalg.norm(colour(probe + n + s * d) - colour(probe - n + s * d), axis=-1)
        best = vals.argmax(axis=1)
        strong = vals.max(axis=1) > 0.5 * float(np.median(vals.max(axis=1)))
        if strong.sum() < 6:
            lines.append((a, d))
            continue
        on = pts[strong] + offs[best[strong], None] * n
        mid = on.mean(axis=0)
        _u, _s, vt = np.linalg.svd(on - mid)  # the straight line through them
        lines.append((mid, vt[0] if float(vt[0] @ d) > 0 else -vt[0]))
    out = []
    for i in range(4):  # corner i is where edge i - 1 meets edge i
        (p, u), (q, v) = lines[i - 1], lines[i]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-9:
            return quad
        t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den
        out.append(p + t * u)
    out = np.array(out)
    out[:, 0] = out[:, 0].clip(0, w)
    out[:, 1] = out[:, 1].clip(0, h)
    return out if np.abs(out - quad).max() <= 2 * reach else quad


# ------------------------------------------------------------------------------------------------ 2. straighten
def homography(src, dst) -> np.ndarray:
    """The 3x3 perspective that takes the four *src* points onto the four *dst* points."""
    A, b = [], []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    return np.append(np.linalg.solve(np.array(A), np.array(b)), 1.0).reshape(3, 3)


def facade_size(corners, aspect: float, max_side: int = MAX_SIDE) -> tuple:
    """Pixel size (w, h) of the straightened facade: the wall's *aspect* (length / height), as sharp as the photo
    allows, the longest side at most *max_side*."""
    q = np.asarray(corners, float)
    px_w = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2
    px_h = (np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2
    aspect = max(float(aspect), 1e-3)
    h = max(px_h, px_w / aspect, 64.0)
    w = h * aspect
    s = min(1.0, max_side / max(w, h))
    return max(16, int(round(w * s))), max(16, int(round(h * s)))


def straighten(image, corners, size) -> np.ndarray:
    """The facade inside *corners* (TL, TR, BR, BL), seen square-on, as an RGB picture of *size* (w, h)."""
    from PIL import Image

    img = _rgb(image)
    q = np.asarray(corners, float).copy()
    w, h = int(size[0]), int(size[1])
    px_w = max(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3])))
    px_h = max(np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1])))
    shrink = min(1.0, 1.5 * max(w / max(px_w, 1.0), h / max(px_h, 1.0)))  # no aliasing when it gets smaller
    pic = Image.fromarray(img)
    if shrink < 0.99:
        pic = pic.resize((max(1, round(pic.width * shrink)), max(1, round(pic.height * shrink))),
                         Image.Resampling.LANCZOS)
        q *= np.array([pic.width / img.shape[1], pic.height / img.shape[0]])
    H = homography([(0, 0), (w, 0), (w, h), (0, h)], q)  # facade pixel -> photo pixel
    out = pic.transform((w, h), Image.Transform.PERSPECTIVE, tuple((H / H[2, 2]).ravel()[:8]),
                        Image.Resampling.BICUBIC)
    return np.asarray(out).copy()


# ------------------------------------------------------------------------------------------------ 3. details
@dataclass
class Detail:
    kind: str  # one of DETAIL_KINDS
    box: tuple  # (x0, y0, x1, y1) as parts (0..1) of the facade picture, y down from the top
    keep: bool = True

    def size(self, wall: FacadeWall) -> tuple:
        x0, y0, x1, y1 = self.box
        return (x1 - x0) * wall.length, (y1 - y0) * wall.height


def _wall_colour(img: np.ndarray) -> np.ndarray:
    """The wall's own colour: the commonest colour (in steps of 1/8), averaged."""
    q = np.clip((img * 8).astype(int), 0, 7)
    key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    common = int(np.bincount(key.ravel(), minlength=512).argmax())
    return img[key == common].mean(axis=0)


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=64, range=(0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m = np.cumsum(p * mids)
    w1 = 1.0 - w0
    with np.errstate(invalid="ignore", divide="ignore"):
        between = (m[-1] * w0 - m) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = 0
    return float(mids[int(np.argmax(between))])


def _saturation(img: np.ndarray) -> np.ndarray:
    mx, mn = img.max(axis=-1), img.min(axis=-1)
    return np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)


def classify(w_m: float, h_m: float, above_ground: float, wall_h: float, saturation: float) -> str | None:
    """A detail's kind from its size (m), the height of its bottom edge above the ground and how colourful it is;
    None when it is not a detail (too big, or a long band of the wall itself)."""
    aspect = w_m / max(h_m, 1e-9)
    if aspect >= 2.2 and w_m >= 1.0 and h_m <= 2.5:  # a long, low band
        if saturation >= 0.3:
            return "sign"
        return "balcony" if above_ground >= 1.5 else ("sign" if saturation >= 0.18 else None)
    if above_ground <= 0.35 and h_m >= 1.7 and 0.6 <= w_m <= 4.0:
        return "door"
    if w_m <= 4.5 and h_m <= 4.0:
        return "window"
    return None


def _trim(box, other):
    """*box* moved off *other* along the side that keeps most of it (both (x0, y0, x1, y1))."""
    x0, y0, x1, y1 = box
    ox0, oy0, ox1, oy1 = other
    options = [(ox1, y0, x1, y1), (x0, y0, ox0, y1), (x0, oy1, x1, y1), (x0, y0, x1, oy0)]
    options = [o for o in options if o[2] > o[0] and o[3] > o[1]]
    if not options:
        return None
    return max(options, key=lambda o: (o[2] - o[0]) * (o[3] - o[1]))


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0.0) * max(h, 0.0)


def separate(details: list[Detail]) -> list[Detail]:
    """Details that do not overlap (stickers on top of each other flicker): the bigger one stays, a smaller one
    mostly inside it goes, one just touching it is trimmed back."""
    kept = []
    for d in sorted(details, key=lambda d: -(d.box[2] - d.box[0]) * (d.box[3] - d.box[1])):
        box = tuple(float(v) for v in d.box)
        area = (box[2] - box[0]) * (box[3] - box[1])
        for k in kept:
            if box is None:
                break
            if _overlap(box, k.box) > 0:
                box = None if _overlap(box, k.box) >= 0.3 * area else _trim(box, k.box)
        if box is not None and (box[2] - box[0]) * (box[3] - box[1]) > 0.5 * area:
            kept.append(replace(d, box=box))
    return sort_details(kept)


def sort_details(details: list[Detail]) -> list[Detail]:
    """Kind by kind, then floor by floor from the top and left to right."""
    order = {k: i for i, k in enumerate(DETAIL_KINDS)}
    return sorted(details, key=lambda d: (order.get(d.kind, 9), round(d.box[1], 2), d.box[0]))


def find_details(facade, wall_w: float, wall_h: float) -> list[Detail]:
    """Windows, doors, signboards and balconies on a straightened facade of a *wall_w* x *wall_h* m wall: the
    boxes that stand out from the wall's own colour."""
    img = _rgb(facade)
    W, H = max(8, int(round(wall_w * WORK_PX_PER_M))), max(8, int(round(wall_h * WORK_PX_PER_M)))
    small = _resized(img, (W, H)).astype(float) / 255.0
    px_x, px_y = wall_w / W, wall_h / H  # metres a pixel
    diff = np.linalg.norm(small - _wall_colour(small), axis=2) / np.sqrt(3.0)
    mask = diff > float(np.clip(_otsu(diff), 0.08, 0.3))
    mask = ndimage.binary_opening(mask, np.ones((2, 2), bool))
    mask = ndimage.binary_closing(mask, np.ones((5, 5), bool))  # panes and glazing bars make one window
    mask = ndimage.binary_fill_holes(mask)
    labels, _n = ndimage.label(mask)
    sat = _saturation(small)
    found = []
    for i, sl in enumerate(ndimage.find_objects(labels)):
        if sl is None:
            continue
        ys, xs = sl
        w_m, h_m = (xs.stop - xs.start) * px_x, (ys.stop - ys.start) * px_y
        inside = labels[sl] == i + 1
        if w_m < MIN_DETAIL or h_m < MIN_DETAIL or inside.mean() < 0.4:
            continue
        if w_m > 0.95 * wall_w and h_m > 0.6 * wall_h:  # the background round the facade, not a detail
            continue
        kind = classify(w_m, h_m, (H - ys.stop) * px_y, wall_h, float(sat[sl][inside].mean()))
        if kind is None:
            continue
        found.append(Detail(kind, (max(xs.start - 1, 0) / W, max(ys.start - 1, 0) / H,
                                   min(xs.stop + 1, W) / W, min(ys.stop + 1, H) / H)))
    return separate(found)


def detail_image(facade, detail: Detail) -> np.ndarray:
    """The detail's part of the facade picture (RGBA)."""
    img = _rgb(facade)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = detail.box
    c0, c1 = int(np.floor(x0 * w)), max(int(np.ceil(x1 * w)), int(np.floor(x0 * w)) + 1)
    r0, r1 = int(np.floor(y0 * h)), max(int(np.ceil(y1 * h)), int(np.floor(y0 * h)) + 1)
    return _rgba(img[max(r0, 0):min(r1, h), max(c0, 0):min(c1, w)])


def _rgba(img: np.ndarray) -> np.ndarray:
    img = _rgb(img)
    return np.ascontiguousarray(np.dstack([img, np.full(img.shape[:2], 255, np.uint8)]))


# ------------------------------------------------------------------------------------------------ 4. stickers
def detail_names(details: list[Detail], wall: FacadeWall) -> list[str]:
    """Sticker names, numbered kind by kind: "Facade window 2: South wall"."""
    seen, out = {}, []
    for d in details:
        seen[d.kind] = seen.get(d.kind, 0) + 1
        out.append(f"{STICKER_PREFIX} {KIND_LABELS[d.kind].lower()} {seen[d.kind]}: {wall.name}")
    return out


def sticker_rows(wall: FacadeWall, facade, details: list[Detail], mode: str = "details") -> list[dict]:
    """The stickers for one wall, as keyword rows for Project.add_stickers."""
    if mode not in MODES:
        raise ValueError(f"Unknown facade mode {mode!r}")
    rows = []
    if mode in ("whole", "both"):
        center, normal = wall.point(0.5, 0.5)
        rows.append(dict(image=_rgba(facade), center=center, normal=normal, width=wall.length - 2 * EDGE,
                         height=wall.height - 2 * EDGE, name=f"{STICKER_PREFIX}: {wall.name}", backdrop=True))
    if mode in ("details", "both"):
        keep = [d for d in details if d.keep]
        for d, name in zip(keep, detail_names(keep, wall)):
            x0, y0, x1, y1 = d.box
            center, normal = wall.point((x0 + x1) / 2, (y0 + y1) / 2)
            w_m, h_m = d.size(wall)
            if w_m <= 0 or h_m <= 0:
                continue
            rows.append(dict(image=detail_image(facade, d), center=center, normal=normal, width=w_m, height=h_m,
                             name=name))
    return rows


def facade_stickers_on(project, wall: FacadeWall) -> list:
    """The stickers this tool put on *wall* before."""
    b = project.building(wall.building_id)
    if b is None:
        return []
    walls = building_walls(b.polygon)
    return [st for st in project.stickers
            if st.building_id == wall.building_id and str(st.name).startswith(STICKER_PREFIX)
            and sticker_wall(walls, st.center, st.normal) == wall.index]


@dataclass
class Placement:
    """One photo's facade, ready to go on a wall."""
    wall: FacadeWall
    facade: np.ndarray  # the straightened picture (RGB)
    details: list
    mode: str = "details"


def apply_facades(project, placements, replace_old: bool = True) -> list:
    """Put every placement on its wall in one Undo step; with *replace_old*, the facade stickers this tool put on
    those walls before go. Returns the new stickers."""
    rows, remove = [], []
    for p in placements:
        rows += sticker_rows(p.wall, p.facade, p.details, p.mode)
        if replace_old:
            remove += [st for st in facade_stickers_on(project, p.wall) if all(st is not r for r in remove)]
    if not rows:
        raise ValueError("Nothing to put on the wall: tick some details, or choose the whole facade.")
    made = project.add_stickers(rows, remove=remove)
    if not made:
        raise ValueError("The facade did not fit on the wall: is the building built in 3D?")
    return made


def facade_from_photo(image, wall: FacadeWall, corners=None) -> tuple:
    """(straightened facade, corners, details) of a photo for *wall*: the automatic path, with nothing adjusted."""
    corners = find_corners(image) if corners is None else np.asarray(corners, float)
    facade = straighten(image, corners, facade_size(corners, wall.aspect))
    return facade, corners, find_details(facade, wall.length, wall.height)


# ------------------------------------------------------------------------------------------------ a sample photo
SAMPLE_WALL = (12.0, 10.0)  # m: the sample facade's width and height
SAMPLE_DETAILS = (  # kind, (x0, z0, x1, z1) in metres from the bottom-left corner
    ("door", (5.2, 0.0, 6.8, 2.4)),
    ("window", (1.0, 0.5, 3.8, 2.5)), ("window", (8.2, 0.5, 11.0, 2.5)),  # shop windows
    ("sign", (1.0, 2.9, 11.0, 3.7)),
    *(("window", (x - 0.65, 4.4, x + 0.65, 6.2)) for x in (2.0, 4.67, 7.33, 10.0)),
    ("balcony", (3.4, 6.9, 8.6, 7.7)),
    *(("window", (x - 0.65, 7.0, x + 0.65, 8.8)) for x in (2.0, 10.0)),
    *(("window", (x - 0.6, 8.1, x + 0.6, 9.5)) for x in (4.67, 7.33)),
)
SAMPLE_CORNERS = ((262.0, 168.0), (1334.0, 248.0), (1312.0, 1012.0), (280.0, 1062.0))  # in the 1600 x 1200 photo


def sample_facade(px_per_m: int = 100) -> np.ndarray:
    """A shophouse facade drawn square-on (RGB): shop windows, a door, a red signboard, windows and a balcony."""
    from PIL import Image, ImageDraw

    W, H = SAMPLE_WALL
    w, h = int(W * px_per_m), int(H * px_per_m)
    rng = np.random.default_rng(3)
    base = np.array([226, 214, 190], float) + rng.normal(0, 3, (h, w, 3))
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)

    def box(x0, z0, x1, z1):
        return [x0 * px_per_m, (H - z1) * px_per_m, x1 * px_per_m - 1, (H - z0) * px_per_m - 1]

    d.rectangle(box(0, 0, W, 0.25), fill=(168, 160, 146))  # plinth
    d.rectangle(box(0, 3.85, W, 4.0), fill=(200, 190, 170))  # string course
    d.rectangle(box(0, 9.75, W, 10.0), fill=(196, 186, 166))  # cornice
    for kind, (x0, z0, x1, z1) in SAMPLE_DETAILS:
        r = box(x0, z0, x1, z1)
        if kind == "window":
            d.rectangle(r, fill=(245, 245, 240))
            inner = [r[0] + 6, r[1] + 6, r[2] - 6, r[3] - 6]
            d.rectangle(inner, fill=(62, 88, 112))
            mx, my = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
            d.rectangle([mx - 3, inner[1], mx + 3, inner[3]], fill=(240, 240, 235))
            d.rectangle([inner[0], my - 3, inner[2], my + 3], fill=(240, 240, 235))
        elif kind == "door":
            d.rectangle(r, fill=(92, 58, 38))
            d.rectangle([r[0] + 8, r[1] + 8, (r[0] + r[2]) / 2 - 4, r[3]], fill=(110, 72, 48))
            d.rectangle([(r[0] + r[2]) / 2 + 4, r[1] + 8, r[2] - 8, r[3]], fill=(110, 72, 48))
        elif kind == "sign":
            d.rectangle(r, fill=(186, 36, 40))
            for i in range(9):  # letters
                x = r[0] + 60 + i * (r[2] - r[0] - 120) / 9
                d.rectangle([x, r[1] + 20, x + 50, r[3] - 20], fill=(250, 236, 200))
        elif kind == "balcony":
            d.rectangle(r, fill=(120, 124, 128))
            for x in np.arange(r[0] + 10, r[2] - 10, 22):
                d.rectangle([x, r[1] + 12, x + 8, r[3] - 6], fill=(88, 90, 94))
            d.rectangle([r[0], r[1], r[2], r[1] + 10], fill=(150, 152, 156))
    return np.asarray(im).copy()


def sample_photo() -> np.ndarray:
    """The sample facade as a photo taken from the street (1600 x 1200 RGB): seen at an angle, with sky above,
    the road below and trees beside it. Its corners are SAMPLE_CORNERS."""
    from PIL import Image

    fac = sample_facade()
    W, H = 1600, 1200
    sky = np.linspace(0, 1, H)[:, None, None]
    photo = (np.array([120, 170, 225]) * (1 - sky) + np.array([200, 222, 240]) * sky) * np.ones((H, W, 3))
    yy, xx = np.mgrid[0:H, 0:W]
    (x0, y0), (x1, y1) = SAMPLE_CORNERS[3], SAMPLE_CORNERS[2]
    photo[yy > y0 + (xx - x0) * (y1 - y0) / (x1 - x0) - 4] = (96, 98, 102)  # the road meets the facade's foot
    for cx, cy, r in ((120, 760, 230), (1520, 700, 210)):  # trees on either side
        photo[(xx - cx) ** 2 + ((yy - cy) * 1.2) ** 2 < r * r] = (64, 112, 58)
    q = np.array(SAMPLE_CORNERS)
    fw, fh = fac.shape[1], fac.shape[0]
    Hm = homography(q, [(0, 0), (fw, 0), (fw, fh), (0, fh)])  # photo pixel -> facade pixel
    coeffs = tuple((Hm / Hm[2, 2]).ravel()[:8])
    warped = np.asarray(Image.fromarray(fac).transform((W, H), Image.Transform.PERSPECTIVE, coeffs,
                                                       Image.Resampling.BICUBIC), float)
    mask = np.asarray(Image.new("L", (fw, fh), 255).transform((W, H), Image.Transform.PERSPECTIVE, coeffs,
                                                               Image.Resampling.BILINEAR), float)[..., None] / 255
    photo = photo * (1 - mask) + warped * mask
    photo += np.random.default_rng(5).normal(0, 2.5, photo.shape)
    return np.clip(ndimage.gaussian_filter(photo, (0.7, 0.7, 0)), 0, 255).astype(np.uint8)
