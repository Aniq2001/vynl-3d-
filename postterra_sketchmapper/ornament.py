"""Ornaments from a photo: a rose window, a grille, a carved or pierced panel, a railing ... traced from one photo,
cleaned up and made into a 3D piece, then pushed into a wall (like the Designs library's windows), hung on a wall
or stood on the ground, as copies of one component.

1. **Solid and openings** (`trace`): the photo is split by brightness (Otsu) into the solid (tracery, bars,
   carving) and the openings (the glass, or the dark or the sky behind). Which is which comes from how they join
   up: the openings are many separate holes, the solid is one web. The holes together give the ornament's field:
   round (a circle, or an ellipse when the photo was taken a little from the side) or a rectangle; the photo is
   straightened onto it (a stretch for a circle, a perspective for a rectangle).
2. **Clean-up by symmetry**: a round field is looked at ring by ring; the brightness round each ring repeats N
   times (its power sits in harmonics that are multiples of N: a 16-petal rose has 16, 32, 48 ...), and each
   segment can be its own mirror image. A rectangle can be its mirror left-right or up-down and can repeat along
   (railings, grilles). Everything is averaged over its copies, so one clean segment is repeated, and a slightly
   blurred, tilted or dirty photo still gives a crisp shape; its outlines are traced (contourpy) at the half-way
   brightness, which is smooth to a fraction of a pixel.
3. **Frame**: the moulding round a round window (or the border round a panel) comes from the brightness steps just
   outside the field: each step starts a ring, and brighter rings stand further forward (a moulding's shading).
4. **3D** (`build_parts`): the frame rings, the tracery as a solid with depth, and the openings as glass in the
   photo's own colour (or open). Model axes as designs.py: x across, y into the wall, z up; origin at the bottom
   middle of its outline.
5. **Placing** (`place`): "wall" (the outline drawn on the wall and pushed in, as Designs' windows are; a roof
   rebuilt later cuts it again, designs.openings_on), "facade" (hung on a wall) or "ground" (stood up), as a copy of
   a component (copies with the same photo and sizes share one), one undo step.

Pure numpy / scipy / shapely / contourpy / Pillow; the window (ui/ornament_dialog.py) loads this module lazily."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from . import designs as ds

KIND = "Traced ornament"  # ComponentDef.attributes["type"]
SOURCE = "ornament:"  # ModelObject.source: "ornament:<trace key>"
PLACES = ("wall", "facade", "ground")
PLACE_WORDS = {"wall": "Push into a wall", "facade": "Hang on a wall", "ground": "Stand on the ground"}
WORK_SIDE = 720  # px: the photo's longest side while tracing
ROUND_EXTENT = 1.75  # the straightened round picture reaches 1.75 field radii out (room for the frame)
RECT_MARGIN = 0.6  # ... a rectangle's, 0.6 half-heights round the field
LIP = 0.015  # field units of solid kept round the field's edge (the tracery meets the frame there)
MIN_FOLD_SCORE = 0.6  # share of the brightness' turning power that must repeat N times
MIN_MIRROR = 0.6  # correlation of a picture with its mirror image
MIN_REPEAT = 0.6  # correlation of a picture with itself shifted by one repeat
MAX_FOLD = 64


# =========================================================================== the trace
@dataclass
class Trace:
    """What was found in the photo, in field units (a round field has radius 1, centre (0, 0); a rectangle runs
    -aspect..aspect across and -1..1 up), y up."""

    shape: str  # "round" or "rect"
    aspect: float  # half-width of the field (1 for a round one)
    openings: object  # shapely (Multi)Polygon: the holes, inside the field
    rings: tuple  # the frame, inside out: ((from, to, front), ...) field units out from the field's edge;
    #               front 0..1 = how far it stands forward (1: the most)
    fold: int  # how many times it turns round (round) / repeats across (rect); 1 = none
    mirror: bool  # each segment its own mirror image (rect: left-right)
    mirror_ud: bool = False  # rect: up-down too
    repeat_up: int = 1  # rect: repeats up
    solid_colour: tuple = (220, 216, 206)
    frame_colour: tuple = (220, 216, 206)
    glass_colour: tuple = (52, 60, 72)
    openings_dark: bool = True  # the openings were the dark part of the photo
    straight: np.ndarray | None = field(default=None, repr=False)  # the straightened photo (RGB uint8)
    clean: np.ndarray | None = field(default=None, repr=False)  # how open each pixel is after the clean-up (0..1)
    extent: tuple = (1.75, 1.75)  # half-size (u, v) the straight / clean pictures cover, field units
    tilt: float = 1.0  # minor / major axis of the field in the photo (round): 1 = seen straight on
    key: str = ""  # identifies photo + settings (copies of the same trace share a component)
    notes: list = field(default_factory=list)

    @property
    def name(self) -> str:
        if self.shape == "round":
            return "Rose window" if self.fold >= 5 else "Round window"
        if self.fold >= 3 and self.aspect >= 1.6 and self.repeat_up <= 1:
            return "Railing"
        if self.fold >= 2 and self.repeat_up >= 2:
            return "Grille"
        return "Pierced panel"

    @property
    def outer(self) -> tuple:
        """Half-size (u, v) of the outline round the frame, in field units."""
        o = self.rings[-1][1] if self.rings else 0.0
        return (1.0 + o, 1.0 + o) if self.shape == "round" else (self.aspect + o, 1.0 + o)

    def field_polygon(self, grow: float = 0.0) -> Polygon:
        if self.shape == "round":
            return _circle(1.0 + grow, 128)
        return box(-self.aspect - grow, -1.0 - grow, self.aspect + grow, 1.0 + grow)

    def solid(self) -> Polygon:
        """The tracery: the field less its openings."""
        return self.field_polygon().difference(self.openings).buffer(0)

    def summary(self) -> str:
        """What was found, in plain words."""
        parts = [self.name]
        if self.shape == "round":
            if self.fold > 1:
                parts.append(f"{self.fold} turns" + (", each mirrored" if self.mirror else ""))
            elif self.mirror:
                parts.append("mirrored")
        else:
            if self.fold > 1:
                parts.append(f"{self.fold} repeats across")
            if self.repeat_up > 1:
                parts.append(f"{self.repeat_up} up")
            mirrors = [w for w, on in (("left-right", self.mirror), ("up-down", self.mirror_ud)) if on]
            if mirrors:
                parts.append("mirrored " + " and ".join(mirrors))
        n = len(_polys(self.openings))
        parts.append(f"{n} opening{'s' if n != 1 else ''}")
        if self.rings:
            parts.append(f"frame in {len(self.rings)} step{'s' if len(self.rings) != 1 else ''}")
        return " · ".join(parts)


def _circle(r: float, n: int = 64, c=(0.0, 0.0)) -> Polygon:
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return Polygon(np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)]))


def _polys(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]


# --------------------------------------------------------------------------- the photo
def load_photo(path) -> np.ndarray:
    """A photo as RGB uint8, turned the way the camera was held."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()


def _work_size(rgb: np.ndarray) -> np.ndarray:
    """The photo as float RGB 0..1 with its longest side WORK_SIDE (smaller ones are enlarged too, so the sizes
    in pixels used below mean the same for every photo)."""
    from PIL import Image

    img = np.asarray(rgb)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = np.ascontiguousarray(img[..., :3])
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    f = WORK_SIDE / max(h, w)
    if abs(f - 1.0) > 1e-3:
        img = np.asarray(Image.fromarray(img).resize((max(8, round(w * f)), max(8, round(h * f))),
                                                     Image.Resampling.LANCZOS))
    return img.astype(np.float32) / 255.0


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, 256, (0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    mu = np.cumsum(p * mids)
    between = (mu[-1] * w0 - mu) ** 2 / np.maximum(w0 * (1.0 - w0), 1e-12)
    return float(mids[int(np.argmax(between))])


def _components(mask: np.ndarray, min_px: int):
    """(labels, sizes, touches the border) of the 8-connected pieces of *mask* with at least *min_px* pixels."""
    from scipy import ndimage as ndi

    lab, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return lab, np.zeros(0), np.zeros(0, bool)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    border = np.zeros(n + 1, bool)
    border[np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])] = True
    big = sizes >= min_px
    return lab, np.where(big, sizes, 0), border[1:] & big


def _hole_count(mask: np.ndarray, min_px: int) -> int:
    _lab, sizes, border = _components(mask, min_px)
    return int(np.count_nonzero((sizes > 0) & ~border))


# --------------------------------------------------------------------------- the field
def _field_pixels(open_mask: np.ndarray, min_px: int) -> np.ndarray:
    """The openings that make the ornament: the holes clear of the photo's edge (a wall or the sky reaching the
    edge is not part of it), unless the ornament fills the photo and most of its holes touch the edge."""
    lab, sizes, border = _components(open_mask, min_px)
    inner = (sizes > 0) & ~border
    total = float(sizes.sum())
    if total and sizes[inner].sum() >= 0.4 * total:
        keep = inner
    else:  # a grille that fills the photo: its holes run off the edge, but a huge background is still left out
        keep = (sizes > 0) & (sizes < 0.4 * open_mask.size)
    return np.concatenate([[False], keep])[lab]


def _hull(pixels: np.ndarray) -> Polygon | None:
    from scipy import ndimage as ndi
    from shapely.geometry import MultiPoint

    edge = pixels & ~ndi.binary_erosion(pixels)
    ys, xs = np.nonzero(edge)
    if len(xs) < 8:
        return None
    pts = np.column_stack([xs, ys]).astype(float)
    if len(pts) > 20000:
        pts = pts[:: len(pts) // 20000 + 1]
    hull = MultiPoint(pts).convex_hull
    return hull if hull.geom_type == "Polygon" and hull.area > 0 else None


def _filled(poly: Polygon, shape) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(c) for c in np.asarray(poly.exterior.coords)], fill=1)
    return np.asarray(im) > 0


def _ellipse(hull: Polygon, shape):
    """(centre (x, y), S 2x2, minor/major, IoU with the hull) of the ellipse with the hull's area moments; S takes
    the unit circle onto it with no turn (its symmetric square root), so the photo's up stays up."""
    from shapely import affinity

    inside = _filled(hull, shape)
    ys, xs = np.nonzero(inside)
    c = np.array([xs.mean(), ys.mean()])
    lam, vec = np.linalg.eigh(np.cov(np.vstack([xs - c[0], ys - c[1]])))
    radii = 2.0 * np.sqrt(np.maximum(lam, 1e-9))  # minor, major
    S = vec @ np.diag(radii) @ vec.T
    ell = affinity.affine_transform(_circle(1.0, 96), [S[0, 0], S[0, 1], S[1, 0], S[1, 1], c[0], c[1]])
    iou = hull.intersection(ell).area / max(hull.union(ell).area, 1e-9)
    return c, S, float(radii[0] / radii[1]), float(iou)


def _quad(hull: Polygon):
    """(TL, TR, BR, BL photo corners, aspect, IoU with the hull) of the rectangle-like quadrilateral round the hull
    (its turned rectangle's corners pulled in to the hull: a panel seen in perspective)."""
    rect = hull.minimum_rotated_rectangle
    r = np.asarray(rect.exterior.coords)[:4]
    e = r[1] - r[0]
    if abs(e[1]) > abs(e[0]):  # the side nearer the photo's x axis runs across
        e = r[2] - r[1]
    ang = math.atan2(e[1], e[0])
    if ang > math.pi / 2:
        ang -= math.pi
    elif ang < -math.pi / 2:
        ang += math.pi
    c, s = math.cos(-ang), math.sin(-ang)
    pts = np.asarray(hull.exterior.coords)[:-1]
    q = pts @ np.array([[c, -s], [s, c]]).T  # turned level
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):  # TL, TR, BR, BL (photo y runs down)
        corners.append(pts[int(np.argmax(sx * q[:, 0] + sy * q[:, 1]))])
    tl, tr, br, bl = (np.asarray(p, float) for p in corners)
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    quad = Polygon([tl, tr, br, bl])
    if not quad.is_valid or quad.area <= 0:
        quad = rect
        tl, tr, br, bl = r[0], r[1], r[2], r[3]
    iou = hull.intersection(quad).area / max(hull.union(quad).area, 1e-9)
    return np.array([tl, tr, br, bl]), max(width, 1.0) / max(height, 1.0), float(iou)


# --------------------------------------------------------------------------- the straightened picture
@dataclass
class _Canvas:
    """A grid over field units: half-sizes (eu, ev), nu x nv pixels; row 0 is the top (v = +ev)."""

    eu: float
    ev: float
    nu: int
    nv: int

    def grid(self):
        u = np.linspace(-self.eu, self.eu, self.nu)
        v = np.linspace(self.ev, -self.ev, self.nv)
        return np.meshgrid(u, v)

    def pixel(self, u, v):
        """(row, col) of field points."""
        col = (np.asarray(u) + self.eu) / (2 * self.eu) * (self.nu - 1)
        row = (self.ev - np.asarray(v)) / (2 * self.ev) * (self.nv - 1)
        return row, col


def _to_photo_round(c, S):
    def f(u, v):
        u, v = np.asarray(u, float), -np.asarray(v, float)  # photo y runs down
        return c[0] + S[0, 0] * u + S[0, 1] * v, c[1] + S[1, 0] * u + S[1, 1] * v
    return f


def _to_photo_rect(corners, aspect):
    from .facade import homography

    Hm = homography([(-aspect, 1.0), (aspect, 1.0), (aspect, -1.0), (-aspect, -1.0)], corners)

    def f(u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        w = Hm[2, 0] * u + Hm[2, 1] * v + Hm[2, 2]
        return (Hm[0, 0] * u + Hm[0, 1] * v + Hm[0, 2]) / w, (Hm[1, 0] * u + Hm[1, 1] * v + Hm[1, 2]) / w
    return f


def _sample(img: np.ndarray, to_photo, U, V, order: int = 1):
    """*img* (H, W[, C]) seen at field points U, V; and where they fall inside the photo."""
    from scipy import ndimage as ndi

    x, y = to_photo(U, V)
    h, w = img.shape[:2]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if img.ndim == 2:
        return ndi.map_coordinates(img, [y, x], order=order, mode="nearest"), inside
    out = np.stack([ndi.map_coordinates(img[..., k], [y, x], order=order, mode="nearest")
                    for k in range(img.shape[2])], axis=-1)
    return out, inside


# --------------------------------------------------------------------------- symmetry, round
def _polar(img: np.ndarray, cv: _Canvas, rs, nth: int, cx=0.0, cy=0.0, phi=0.0):
    from scipy import ndimage as ndi

    th = phi + np.arange(nth) * (2 * math.pi / nth)
    R, T = np.meshgrid(rs, th, indexing="ij")
    row, col = cv.pixel(cx + R * np.cos(T), cy + R * np.sin(T))
    return ndi.map_coordinates(img, [row, col], order=1, mode="nearest")


def _fold_scores(img, cv, cx=0.0, cy=0.0, nth=1024):
    """score[n] for n = 1..MAX_FOLD: the share of the turning power of the openings, ring by ring, in harmonics
    that are multiples of n (1 for a pattern that repeats n times round), plus (P, F) for the mirror test."""
    rs = np.linspace(0.08, 0.96, 90)
    P = _polar(img, cv, rs, nth, cx, cy)
    P = P - P.mean(axis=1, keepdims=True)
    F = np.fft.rfft(P, axis=1)
    power = (np.abs(F) ** 2 * rs[:, None]).sum(axis=0)[1:]
    total = max(float(power.sum()), 1e-12)
    k = np.arange(1, len(power) + 1)
    scores = np.array([power[k % n == 0].sum() / total for n in range(1, MAX_FOLD + 1)])
    return scores, P, F, rs


def _pick_fold(scores) -> int:
    ok = [n for n in range(2, MAX_FOLD + 1) if scores[n - 1] >= MIN_FOLD_SCORE]
    return max(ok) if ok else 1


def _mirror_axis(P, F, rs, nth):
    """(correlation, axis angle) of the best mirror line through the centre."""
    w = rs[:, None]
    C = np.fft.irfft((F * F * w).sum(axis=0), n=nth)  # sum over theta of P(theta) * P(s - theta)
    norm = max(float((P ** 2 * w).sum()), 1e-12)
    s = int(np.argmax(C))
    return float(C[s] / norm), s * math.pi / nth  # the axis is half the shift


def _symmetric_round(img, cv, centre, fold, mirror, phi, n_out=900):
    """The openings picture made exactly symmetric: averaged over its turns (and mirror) in polar coordinates,
    then drawn back on an n_out x n_out grid over the field (rows from v = -1 up). Returns (U axis, V axis, Z)."""
    from scipy import ndimage as ndi

    m = max(64, int(math.ceil(2048 / fold)))
    rs = np.linspace(0.0, 1.0, 360)
    Q = _polar(img, cv, rs, fold * m, centre[0], centre[1], phi)
    Qs = Q.reshape(len(rs), fold, m).mean(axis=1)
    if mirror:
        Qs = (Qs + Qs[:, (-np.arange(m)) % m]) / 2
    Qp = np.concatenate([Qs, Qs[:, :1]], axis=1)  # wrap round the segment
    ax = np.linspace(-1.0, 1.0, n_out)
    U, V = np.meshgrid(ax, ax)  # rows: v from -1 up
    R = np.hypot(U, V)
    seg = 2 * math.pi / fold
    T = np.mod(np.arctan2(V, U) - phi, seg)
    Z = ndi.map_coordinates(Qp, [np.clip(R, 0, 1) / 1.0 * (len(rs) - 1), T / seg * m], order=1, mode="nearest")
    Z[R > 1.0] = 0.0
    return ax, ax, Z


# --------------------------------------------------------------------------- symmetry, rectangle
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / max(math.sqrt(float((a * a).sum() * (b * b).sum())), 1e-12))


def _repeat(img: np.ndarray, axis: int) -> int:
    """How many times the picture repeats along *axis* (1 = it doesn't): the first strong peak of its
    autocorrelation along it."""
    a = img - img.mean()
    n = a.shape[axis]
    F = np.fft.rfft(a, n=2 * n, axis=axis)
    ac = np.fft.irfft(np.abs(F) ** 2, axis=axis)
    ac = ac.sum(axis=1 - axis)[:n]
    if ac[0] <= 1e-12:
        return 1
    ac = ac / ac[0] * n / np.maximum(n - np.arange(n), 1)  # unbiased: fewer pixels overlap at bigger shifts
    lo, hi = max(2, int(0.04 * n)), int(0.55 * n)
    for s in range(lo, hi):
        if ac[s] >= MIN_REPEAT and ac[s] >= ac[s - 1] and ac[s] >= ac[s + 1]:
            # the true period: the next peaks agree with it
            count = round(n / s)
            if count >= 2:
                return count
    return 1


def _fold_along(img: np.ndarray, count: int, axis: int) -> np.ndarray:
    """*img* averaged over its *count* repeats along *axis* (each repeat the same, exactly)."""
    from scipy import ndimage as ndi

    if count <= 1:
        return img
    n = img.shape[axis]
    period = n / count
    idx = np.arange(n, dtype=float)
    phase = np.mod(idx, period)
    acc = np.zeros_like(img, dtype=float)
    other = np.arange(img.shape[1 - axis], dtype=float)
    for k in range(count):
        pos = np.clip(phase + k * period, 0, n - 1)
        if axis == 1:
            R, C = np.meshgrid(other, pos, indexing="ij")
        else:
            R, C = np.meshgrid(pos, other, indexing="ij")
        acc += ndi.map_coordinates(img, [R, C], order=1, mode="nearest")
    return acc / count


# --------------------------------------------------------------------------- the frame
def _frame_steps(offsets, values, default: float, max_rings: int = 4) -> tuple:
    """((from, to, front), ...) frame rings from a brightness profile running out from the field's edge."""
    from scipy import ndimage as ndi

    o = np.asarray(offsets, float)
    p = ndi.gaussian_filter1d(np.asarray(values, float), 1.0)
    g = np.gradient(p, o)
    search = (o >= 0.04) & (o <= o[-1] - 0.03)
    outer = None
    if search.any():
        i = int(np.argmax(np.where(search, np.abs(g), 0.0)))
        step = abs(float(np.interp(o[i] + 0.03, o, p) - np.interp(o[i] - 0.03, o, p)))
        if step >= 0.05:
            outer = (i, float(o[i]))
    if outer is None:
        cuts = [0.0, default]
    else:
        i_out, o_out = outer
        strong = 0.3 * abs(g[i_out])
        peaks = [k for k in range(1, len(o) - 1) if 0.03 <= o[k] <= o_out - 0.03 and abs(g[k]) >= strong
                 and abs(g[k]) >= abs(g[k - 1]) and abs(g[k]) >= abs(g[k + 1])]
        peaks = sorted(peaks, key=lambda k: -abs(g[k]))
        chosen = []
        for k in peaks:
            if all(abs(o[k] - o[j]) >= 0.04 for j in chosen) and len(chosen) < max_rings - 1:
                chosen.append(k)
        cuts = [0.0] + sorted(float(o[k]) for k in chosen) + [o_out]
    rings = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        sel = (o >= a + 0.01) & (o <= b - 0.01)
        rings.append((a, b, float(np.median(p[sel])) if sel.any() else float(np.interp((a + b) / 2, o, p))))
    lo = min(r[2] for r in rings)
    hi = max(r[2] for r in rings)
    return tuple((round(a, 4), round(b, 4), round((v - lo) / (hi - lo), 3) if hi - lo > 0.02 else 1.0)
                 for a, b, v in rings)


# --------------------------------------------------------------------------- outlines from a picture
def _outlines(xs, ys, Z, level: float = 0.5):
    """The parts of the picture Z (rows = ys, columns = xs, both rising) over *level*, as one shapely geometry."""
    import contourpy
    import shapely

    gen = contourpy.contour_generator(xs, ys, Z, fill_type=contourpy.FillType.OuterOffset)
    points, offsets = gen.filled(level, max(float(np.max(Z)), level) + 1.0)
    polys = []
    for pts, offs in zip(points, offsets):
        rings = [pts[offs[k]:offs[k + 1]] for k in range(len(offs) - 1)]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            p = Polygon(rings[0], rings[1:])
            polys.append(p if p.is_valid else p.buffer(0))
    if not polys:
        return Polygon()
    return shapely.union_all(polys)


def _tidy(openings, field_poly: Polygon, scale: float):
    """Openings clipped inside the field (a thin lip of solid kept at its edge), specks and pinholes dropped,
    smoothed a little."""
    from shapely.geometry import MultiPolygon

    inner = field_poly.buffer(-LIP * scale, join_style=2)
    geom = openings.buffer(0).intersection(inner)
    min_area = 2.5e-4 * field_poly.area
    keep = []
    for p in _polys(geom):
        if p.area < min_area:
            continue
        holes = [h for h in p.interiors if Polygon(h).area >= min_area]
        keep.append(Polygon(p.exterior, holes))
    geom = MultiPolygon(keep).buffer(0) if keep else Polygon()
    return geom.simplify(0.0025 * scale, preserve_topology=True).buffer(0)


# --------------------------------------------------------------------------- tracing
def trace(photo, fold=None, mirror=None, bars: float = 0.0, shape=None, openings_dark=None) -> Trace:
    """Trace the ornament in *photo* (RGB array or a file path). Everything is found by itself; pass a value to
    choose instead: *fold* (turns round / repeats across; 1 = none), *mirror* (bool), *shape* ("round" / "rect"),
    *openings_dark* (bool), and *bars* (-1..1: thinner .. thicker solid). Raises ValueError when it finds no
    ornament (no openings in the photo)."""
    from scipy import ndimage as ndi

    if isinstance(photo, (str, bytes)) or hasattr(photo, "__fspath__"):
        photo = load_photo(photo)
    rgb = _work_size(photo)
    gray = ndi.gaussian_filter(rgb.mean(axis=2), 0.8)
    h, w = gray.shape
    min_px = max(12, int(2e-4 * h * w))
    t = _otsu(gray)
    dark = gray < t
    if dark.all() or not dark.any():
        raise ValueError("The photo is one brightness all over: there is no ornament to trace in it.")
    lo_mid, hi_mid = float(np.median(gray[dark])), float(np.median(gray[~dark]))
    if openings_dark is None:
        clean = ndi.binary_opening(dark)
        openings_dark = _hole_count(clean, min_px) >= _hole_count(ndi.binary_opening(~dark), min_px)
    gap = max(hi_mid - lo_mid, 0.04)
    t = t + float(np.clip(bars, -1.0, 1.0)) * 0.3 * gap * (1.0 if openings_dark else -1.0)
    spread = max(0.2 * gap, 0.015)
    soft = np.clip((t + spread - gray) / (2 * spread), 0.0, 1.0)
    if not openings_dark:
        soft = 1.0 - soft
    holes = ndi.binary_opening(soft > 0.5)
    pixels = _field_pixels(holes, min_px)
    hull = _hull(pixels)
    if hull is None or hull.area < 0.01 * h * w:
        raise ValueError("No openings found in the photo: use a photo of a window, grille or panel with its holes "
                         "showing (dark glass or sky through it), close up and straight on.")
    notes = []
    c, S, tilt, iou_round = _ellipse(hull, gray.shape)
    corners, aspect, iou_rect = _quad(hull)
    if shape is None:
        shape = "round" if iou_round >= 0.93 and iou_round > iou_rect + 0.02 and tilt >= 0.55 else "rect"
    if shape == "round":
        to_photo = _to_photo_round(c, S)
        cv = _Canvas(ROUND_EXTENT, ROUND_EXTENT, 700, 700)
        if tilt < 0.97:
            notes.append(f"The photo was taken a little from the side: straightened ({tilt:.2f} round)")
    else:
        aspect = float(np.clip(aspect, 0.15, 12.0))
        to_photo = _to_photo_rect(corners, aspect)
        eu, ev = aspect + RECT_MARGIN, 1.0 + RECT_MARGIN
        nu = int(round(900 * eu / max(eu, ev)))
        nv = int(round(900 * ev / max(eu, ev)))
        cv = _Canvas(eu, ev, max(nu, 64), max(nv, 64))
    U, V = cv.grid()
    soft_s, inside = _sample(soft, to_photo, U, V)
    gray_s, _ = _sample(gray, to_photo, U, V)
    rgb_s, _ = _sample(rgb, to_photo, U, V)
    soft_s = np.where(inside, soft_s, 0.0)
    straight = (np.clip(rgb_s, 0, 1) * 255).astype(np.uint8)

    mirror_ud, repeat_up = False, 1
    if shape == "round":
        scores, P, F, rs = _fold_scores(soft_s, cv)
        n0 = _pick_fold(scores) if fold is None else max(1, int(fold))
        best = (scores[max(n0, 2) - 1], 0.0, 0.0)
        for cx in np.linspace(-0.03, 0.03, 7):  # the turning centre, to a fraction of a pixel's worth
            for cy in np.linspace(-0.03, 0.03, 7):
                sc = _fold_scores(soft_s, cv, cx, cy)[0][max(n0, 2) - 1]
                if sc > best[0]:
                    best = (sc, cx, cy)
        centre = (best[1], best[2])
        scores, P, F, rs = _fold_scores(soft_s, cv, *centre)
        n = _pick_fold(scores) if fold is None else max(1, min(MAX_FOLD, int(fold)))
        corr, phi = _mirror_axis(P, F, rs, P.shape[1])
        mir = corr >= MIN_MIRROR if mirror is None else bool(mirror)
        if n > 1:
            phi = math.fmod(phi, math.pi / n)
        xs, ys, Z = _symmetric_round(soft_s, cv, centre, n, mir, phi)
        field_poly = _circle(1.0, 128)
        openings = _tidy(_outlines(xs, ys, Z), field_poly, 1.0)
        # straighten the pictures on the found centre (the frame profile and colours use them)
        if abs(centre[0]) + abs(centre[1]) > 0:
            def moved(u, v, f=to_photo, cx=centre[0], cy=centre[1]):
                return f(np.asarray(u) + cx, np.asarray(v) + cy)
            to_photo = moved
            soft_s, inside = _sample(soft, to_photo, U, V)
            soft_s = np.where(inside, soft_s, 0.0)
            gray_s, _ = _sample(gray, to_photo, U, V)
            rgb_s, _ = _sample(rgb, to_photo, U, V)
            straight = (np.clip(rgb_s, 0, 1) * 255).astype(np.uint8)
        R = np.hypot(U, V)
        offs = np.linspace(-0.05, ROUND_EXTENT - 1.08, 200)
        th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
        Rr, Tt = np.meshgrid(1.0 + offs, th, indexing="ij")
        prof, ok = _sample(gray, to_photo, Rr * np.cos(Tt), Rr * np.sin(Tt))
        valid = ok.mean(axis=1) >= 0.5
        prof = np.array([np.median(row[m]) if m.any() else np.nan for row, m in zip(prof, ok)])
        last = int(np.nonzero(valid)[0].max()) if valid.any() else 10
        sel = slice(np.searchsorted(offs, 0.0), last + 1)
        rings = _frame_steps(offs[sel], prof[sel], 0.18) if last > 20 else ((0.0, 0.18, 1.0),)
        if n > 1:
            notes.append(f"It turns {n} times round" + (", each piece mirrored" if mir else "")
                         + f": one clean piece repeated {n} times")
        elif mir:
            notes.append("It is its own mirror image: both halves made the same")
        else:
            notes.append("No repeat found: traced as it is")
        ex = (ROUND_EXTENT, ROUND_EXTENT)
        clean_img = np.zeros_like(soft_s)
        Rc = np.hypot(U, V)
        from scipy import ndimage as ndi2
        inside_f = Rc <= 1.0
        ir, ic = cv.pixel(U[inside_f], V[inside_f])  # back onto the straight canvas, for the window
        zr = (V[inside_f] + 1.0) / 2.0 * (len(ys) - 1)
        zc = (U[inside_f] + 1.0) / 2.0 * (len(xs) - 1)
        clean_img[inside_f] = ndi2.map_coordinates(Z, [zr, zc], order=1)
        fold_out, mirror_out = n, mir
        field_mask = R <= 1.0
        frame_mask = (R >= 1.0 + rings[0][0] + 0.02) & (R <= 1.0 + rings[-1][1] - 0.02)
    else:
        A = aspect
        in_field = (np.abs(U) <= A) & (np.abs(V) <= 1.0)
        rows = np.nonzero(in_field.any(axis=1))[0]
        cols = np.nonzero(in_field.any(axis=0))[0]
        sub = soft_s[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(float)
        n_across = _repeat(sub, 1) if fold is None else max(1, int(fold))
        n_up = _repeat(sub, 0)
        sub = _fold_along(sub, n_across, 1)
        sub = _fold_along(sub, n_up, 0)
        mir = _corr(sub, sub[:, ::-1]) >= MIN_MIRROR if mirror is None else bool(mirror)
        if mir:
            sub = (sub + sub[:, ::-1]) / 2
        mirror_ud = _corr(sub, sub[::-1]) >= MIN_MIRROR
        if mirror_ud:
            sub = (sub + sub[::-1]) / 2
        clean_img = np.zeros_like(soft_s)
        clean_img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = sub
        xs = U[0, cols[0]:cols[-1] + 1]
        ys = V[rows[0]:rows[-1] + 1, 0][::-1]
        field_poly = box(-A, -1.0, A, 1.0)
        openings = _tidy(_outlines(xs, ys, sub[::-1]), field_poly, 1.0)
        fold_out, mirror_out, repeat_up = n_across, mir, n_up
        found = []
        if n_across > 1:
            found.append(f"repeats {n_across} times across")
        if n_up > 1:
            found.append(f"{n_up} times up")
        if mir or mirror_ud:
            found.append("mirrored " + " and ".join(w for w, on in (("left-right", mir), ("up-down", mirror_ud))
                                                     if on))
        notes.append(("It " + ", ".join(found) + ": one clean piece repeated") if found
                     else "No repeat found: traced as it is")
        # frame: the brightness just outside the field, all round it
        offs = np.linspace(-0.05, RECT_MARGIN - 0.05, 120)
        prof = []
        oks = []
        for o in offs:
            ring = np.asarray(box(-A - o, -1.0 - o, A + o, 1.0 + o).exterior.coords)
            seg = np.concatenate([np.linspace(ring[k], ring[k + 1], 60, endpoint=False) for k in range(4)])
            val, ok = _sample(gray, to_photo, seg[:, 0], seg[:, 1])
            prof.append(np.median(val[ok]) if ok.any() else np.nan)
            oks.append(ok.mean())
        prof = np.asarray(prof)
        good = np.asarray(oks) >= 0.5
        last = int(np.nonzero(good)[0].max()) if good.any() else 0
        sel = slice(np.searchsorted(offs, 0.0), last + 1)
        rings = _frame_steps(offs[sel], prof[sel], 0.12, max_rings=3) if last > 20 else ((0.0, 0.12, 1.0),)
        ex = (cv.eu, cv.ev)
        field_mask = in_field
        o0, o1 = rings[0][0] + 0.02, rings[-1][1] - 0.02
        frame_mask = ((np.abs(U) <= A + o1) & (np.abs(V) <= 1.0 + o1)) & ~((np.abs(U) <= A + o0)
                                                                            & (np.abs(V) <= 1.0 + o0))
    if not _polys(openings):
        raise ValueError("No openings were left after the clean-up: try Bars thinner, or a closer photo.")

    def colour(mask, fallback):
        px = rgb_s[mask & inside]
        return tuple(int(round(c * 255)) for c in np.median(px, axis=0)) if len(px) >= 20 else fallback

    solid_c = colour(field_mask & (soft_s < 0.15), (220, 216, 206))
    glass_c = colour(field_mask & (soft_s > 0.85), (52, 60, 72))
    frame_c = colour(frame_mask, solid_c)
    digest = hashlib.sha1(np.ascontiguousarray((rgb[::4, ::4] * 255).astype(np.uint8)).tobytes())
    digest.update(repr((shape, fold, mirror, round(float(bars), 3), openings_dark)).encode())
    if len(rings) > 1:
        notes.append(f"The frame has {len(rings)} steps of moulding, the brighter ones standing forward")
    return Trace(shape=shape, aspect=1.0 if shape == "round" else float(aspect), openings=openings,
                 rings=tuple(rings), fold=int(fold_out), mirror=bool(mirror_out), mirror_ud=bool(mirror_ud),
                 repeat_up=int(repeat_up), solid_colour=solid_c, frame_colour=frame_c, glass_colour=glass_c,
                 openings_dark=bool(openings_dark), straight=straight, clean=clean_img.astype(np.float32),
                 extent=ex, tilt=float(tilt) if shape == "round" else 1.0, key=digest.hexdigest()[:12],
                 notes=notes)
