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
    if np.count_nonzero(keep) > 1:
        # a small speck away from the main holes (a dark crack in the frame) is not part of it; small holes that
        # come in a set (a ring of them round a rose, or a mirrored pair) are, however far out they are
        kept = np.sort(sizes[keep])[::-1]
        main = keep & (sizes >= 0.25 * kept[min(4, len(kept) - 1)])
        hull = _hull(np.concatenate([[False], main])[lab])
        ids = np.nonzero(keep & ~main)[0]
        if hull is not None and len(ids):
            from scipy import ndimage as ndi
            from shapely import contains_xy

            near = hull.buffer(0.03 * max(open_mask.shape))
            cents = np.asarray(ndi.center_of_mass(open_mask, lab, ids + 1), float).reshape(-1, 2)
            mid = np.array([hull.centroid.y, hull.centroid.x])
            rho = np.linalg.norm(cents - mid, axis=1)
            size = sizes[ids].astype(float)
            reach = 0.04 * math.sqrt(hull.area)
            partner = np.array([np.any((np.abs(rho - rho[i]) <= reach) & (size >= 0.5 * size[i])
                                       & (size <= 2.0 * size[i]) & (np.arange(len(ids)) != i))
                                for i in range(len(ids))])
            ok = contains_xy(near, cents[:, 1], cents[:, 0]) | partner
            keep = main.copy()
            keep[ids[ok]] = True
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
    # grown to reach the hull's corners: the tips of a star of petals are inside the field, not cut off
    corners = np.asarray(hull.exterior.coords)[:-1] - c
    reach = float(np.max(np.linalg.norm(corners @ np.linalg.inv(S).T, axis=1)))
    S = S * max(1.0, reach)
    return c, S, float(radii[0] / radii[1]), float(iou)


def _quad(hull: Polygon):
    """(TL, TR, BR, BL photo corners, aspect, IoU with the hull) of the four-sided outline round the hull: each
    side is the line along the hull's edges facing that way (the long edges that run along the outer holes), so a
    panel seen in a little perspective gives a trapezium, and rounded holes are not cut off."""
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
    c, s = math.cos(ang), math.sin(ang)
    turn = np.array([[c, s], [-s, c]])  # photo -> level
    pts = np.asarray(hull.exterior.coords)[:-1] @ turn.T
    mid = pts.mean(axis=0)
    a, b = pts, np.roll(pts, -1, axis=0)
    d = b - a
    length = np.linalg.norm(d, axis=1)
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(length, 1e-9)[:, None]
    flip = np.einsum("ij,ij->i", (a + b) / 2 - mid, n)
    n[flip < 0] *= -1  # outwards
    lines = {}
    for name, want in (("right", (1, 0)), ("bottom", (0, 1)), ("left", (-1, 0)), ("top", (0, -1))):
        sel = (n @ np.asarray(want, float)) > math.cos(math.radians(40))
        if not np.any(sel & (length > 0)):
            lines = None
            break
        w = length[sel] ** 2  # the long edges lead
        nn = (n[sel] * w[:, None]).sum(axis=0)
        nn /= np.linalg.norm(nn)
        off = float(np.max(np.concatenate([a[sel], b[sel]]) @ nn))  # the line touches the outermost point
        lines[name] = (nn, off)

    def meet(p, q):
        A = np.array([lines[p][0], lines[q][0]])
        return np.linalg.solve(A, [lines[p][1], lines[q][1]])

    quad = None
    if lines is not None:
        try:
            level = np.array([meet("top", "left"), meet("top", "right"), meet("bottom", "right"),
                              meet("bottom", "left")])
            quad_level = Polygon(level)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            span = hi - lo
            if (quad_level.is_valid and quad_level.area > 0 and np.all(level >= lo - 0.3 * span)
                    and np.all(level <= hi + 0.3 * span)):
                quad = level @ turn  # back to the photo
        except np.linalg.LinAlgError:
            quad = None
    if quad is None:
        quad = np.asarray(r, float)
        quad = quad[np.argsort(np.arctan2(quad[:, 1] - quad[:, 1].mean(), quad[:, 0] - quad[:, 0].mean()))]
        quad = np.roll(quad, -int(np.argmin(quad.sum(axis=1))), axis=0)
    tl, tr, br, bl = quad
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    poly = Polygon(quad)
    iou = hull.intersection(poly).area / max(hull.union(poly).area, 1e-9) if poly.is_valid else 0.0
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


def _period(img: np.ndarray, axis: int) -> float:
    """Pixels from one repeat to the next along *axis* (0: it doesn't repeat): the first strong peak of the
    picture's autocorrelation along it, to a fraction of a pixel."""
    a = img - img.mean()
    n = a.shape[axis]
    if n < 16:
        return 0.0
    F = np.fft.rfft(a, n=2 * n, axis=axis)
    ac = np.fft.irfft(np.abs(F) ** 2, axis=axis)
    ac = ac.sum(axis=1 - axis)[:n]
    if ac[0] <= 1e-12:
        return 0.0
    ac = ac / ac[0] * n / np.maximum(n - np.arange(n), 1)  # unbiased: fewer pixels overlap at bigger shifts
    lo, hi = max(2, int(0.04 * n)), int(0.55 * n)
    for s in range(lo, hi):
        if ac[s] >= MIN_REPEAT and ac[s] >= ac[s - 1] and ac[s] >= ac[s + 1]:
            y0, y1, y2 = ac[s - 1], ac[s], ac[s + 1]
            den = y0 - 2 * y1 + y2
            return float(s + (0.5 * (y0 - y2) / den if den < 0 else 0.0))
    return 0.0


def _count(n: int, period: float) -> int:
    """How many repeats fit in *n* pixels: the field runs from the first one's edge to the last one's, so it is
    a whole number of periods less a bar."""
    if period <= 0:
        return 1
    q = n / period
    whole = int(math.floor(q))
    return max(1, whole + 1 if q - whole > 0.08 else whole)


def _fold_along(img: np.ndarray, period: float, axis: int) -> np.ndarray:
    """*img* averaged over its repeats *period* pixels apart along *axis* (each repeat the same, exactly)."""
    from scipy import ndimage as ndi

    if period <= 0:
        return img
    n = img.shape[axis]
    phase = np.mod(np.arange(n, dtype=float), period)
    acc = np.zeros(img.shape, float)
    cnt = np.zeros(n, float)
    other = np.arange(img.shape[1 - axis], dtype=float)
    for k in range(int(math.ceil(n / period)) + 1):
        pos = phase + k * period
        valid = pos <= n - 1
        if not valid.any():
            break
        if axis == 1:
            R, C = np.meshgrid(other, np.minimum(pos, n - 1), indexing="ij")
            acc += ndi.map_coordinates(img, [R, C], order=1, mode="nearest") * valid[None, :]
        else:
            R, C = np.meshgrid(np.minimum(pos, n - 1), other, indexing="ij")
            acc += ndi.map_coordinates(img, [R, C], order=1, mode="nearest") * valid[:, None]
        cnt += valid
    # each position has the average of every repeat at its phase
    return acc / np.maximum(cnt, 1)[None, :] if axis == 1 else acc / np.maximum(cnt, 1)[:, None]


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
    t = t - float(np.clip(bars, -1.0, 1.0)) * 0.3 * gap * (1.0 if openings_dark else -1.0)  # + : thicker solid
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
        if iou_rect >= 0.95 and iou_rect >= iou_round:
            shape = "rect"
        elif iou_round >= 0.93 and tilt >= 0.55:
            shape = "round"
        elif iou_round >= 0.75 and tilt >= 0.55:  # a star of 5 petals has a pointed outline: does it turn round?
            cv0 = _Canvas(1.2, 1.2, 240, 240)
            U0, V0 = cv0.grid()
            s0, ok0 = _sample(soft, _to_photo_round(c, S), U0, V0)
            shape = "round" if _pick_fold(_fold_scores(np.where(ok0, s0, 0.0), cv0)[0]) >= 3 else "rect"
        else:
            shape = "rect"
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
        clean_img = np.zeros_like(soft_s)  # the clean openings back on the straight picture's grid (the window)
        inside_f = np.hypot(U, V) <= 1.0
        zr = (V[inside_f] + 1.0) / 2.0 * (len(ys) - 1)
        zc = (U[inside_f] + 1.0) / 2.0 * (len(xs) - 1)
        clean_img[inside_f] = ndi.map_coordinates(Z, [zr, zc], order=1)
        fold_out, mirror_out = n, mir
        field_mask = R <= 1.0
        frame_mask = (R >= 1.0 + rings[0][0] + 0.02) & (R <= 1.0 + rings[-1][1] - 0.02)
    else:
        A = aspect
        in_field = (np.abs(U) <= A) & (np.abs(V) <= 1.0)
        rows = np.nonzero(in_field.any(axis=1))[0]
        cols = np.nonzero(in_field.any(axis=0))[0]
        sub = soft_s[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(float)
        p_across = _period(sub, 1)
        if fold is not None:
            p_across = sub.shape[1] / max(1, int(fold)) if int(fold) > 1 else 0.0
        p_up = _period(sub, 0)
        n_across, n_up = _count(sub.shape[1], p_across), _count(sub.shape[0], p_up)
        sub = _fold_along(sub, p_across, 1)
        sub = _fold_along(sub, p_up, 0)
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

    def colour(mask, fallback, lit: bool = True):
        """The photo's colour there; for the solid its lit half (the 3D view adds its own shading)."""
        px = rgb_s[mask & inside]
        if len(px) < 20:
            return fallback
        if lit:
            lum = px.mean(axis=1)
            px = px[lum >= np.median(lum)]
        return tuple(int(round(c * 255)) for c in np.median(px, axis=0))

    solid_c = colour(field_mask & (soft_s < 0.15), (220, 216, 206))
    glass_c = colour(field_mask & (soft_s > 0.85), (52, 60, 72), lit=False)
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


# =========================================================================== the 3D piece
CIRCLE_SIDES = 96  # sides of a round frame (and of the opening pushed into the wall: the same points)


def default_size(tr: Trace) -> float:
    """Metres across the frame's outside: a round window 2 m; a panel 1.2 m high (a railing 1 m)."""
    if tr.shape == "round":
        return 2.0
    ou, ov = tr.outer
    high = 1.0 if tr.name == "Railing" else 1.2
    return round(float(np.clip(high * ou / ov, 0.3, 12.0)), 2)


def default_thickness(tr: Trace) -> float:
    """Metres of depth of the tracery: stone tracery 12 cm, a light panel 6 cm, dark metal bars 3 cm."""
    if tr.shape == "round":
        return 0.12
    return 0.03 if sum(tr.solid_colour) / 3 < 90 else 0.06


@dataclass(frozen=True)
class Layout:
    """Sizes in metres of a piece *size* across: k metres per field unit; y (into the wall) of each layer."""

    k: float
    proud: float  # the frame's most forward ring stands this far out of the wall
    tracery: tuple  # (front y, back y)
    glass: tuple
    depth: float  # how far the opening is pushed into the wall
    shift: float  # added to every y: 0 pushed into a wall, -depth hung on one, -depth / 2 standing
    width: float
    height: float


def layout(tr: Trace, size: float, thickness: float, place: str = "wall") -> Layout:
    if place not in PLACES:
        raise ValueError(f"Place it on a wall, hung on a wall or on the ground, not {place!r}.")
    size = float(np.clip(size, 0.1, 50.0))
    t = float(np.clip(thickness, 0.005, 2.0))
    ou, ov = tr.outer
    k = size / (2.0 * ou)
    proud = float(np.clip(0.025 * size, 0.015, 0.08))
    t0 = 0.35 * proud
    tracery = (t0, t0 + t)
    glass = (t0 + t, t0 + t + 0.012)
    depth = glass[1] + 0.02
    shift = {"wall": 0.0, "facade": -depth, "ground": -depth / 2}[place]
    return Layout(k, proud, tracery, glass, depth, shift, size, 2.0 * ov * k)


def _scaled(poly, k: float, zc: float):
    from shapely import affinity

    return affinity.affine_transform(poly, [k, 0.0, 0.0, k, 0.0, zc])


def _ring(tr: Trace, a: float, b: float):
    """The frame between offsets a and b out from the field's edge (field units)."""
    if tr.shape == "round":
        return _circle(1.0 + b, CIRCLE_SIDES).difference(_circle(1.0 + a, CIRCLE_SIDES))
    A = tr.aspect
    return box(-A - b, -1.0 - b, A + b, 1.0 + b).difference(box(-A - a, -1.0 - a, A + a, 1.0 + a))


def outline(tr: Trace, size: float) -> np.ndarray:
    """(N, 2) points (x across, z up, from its bottom middle) of the piece's outline: what is pushed into a wall."""
    ou, ov = tr.outer
    k = size / (2.0 * ou)
    if tr.shape == "round":
        r = ou * k
        a = -math.pi / 2 + np.arange(CIRCLE_SIDES) * (2 * math.pi / CIRCLE_SIDES)  # from the bottom, anticlockwise
        pts = np.column_stack([r * np.cos(a), r + r * np.sin(a)])
        pts[0] = (0.0, 0.0)
        return pts
    w, h = ou * k, 2.0 * ov * k
    return np.array([[-w, 0.0], [w, 0.0], [w, h], [-w, h]])


def _role(colour) -> str:
    lum = sum(colour[:3]) / 3
    return "metal" if lum < 80 else "stone"


def build_parts(tr: Trace, size: float | None = None, thickness: float | None = None, place: str = "wall",
                glass: bool = True, textured: bool = True) -> list:
    """The piece as MeshParts (frame, tracery, glass), closed and facing out, in its own axes (x across, y into
    the wall, z up; origin the bottom middle of its outline). *textured*: stone / metal / glass pictures in the
    photo's colours, else plain colours."""
    size = default_size(tr) if size is None else float(size)
    thickness = default_thickness(tr) if thickness is None else float(thickness)
    L = layout(tr, size, thickness, place)
    zc = tr.outer[1] * L.k
    m = ds._Mesh()
    sh = L.shift
    for a, b, front in tr.rings:
        ring = _scaled(_ring(tr, a, b), L.k, zc)
        y0 = -L.proud * (0.25 + 0.75 * float(front))
        for piece in _polys(ring):
            m.add(tr.frame_colour, *ds.front_profile(piece, y0 + sh, L.depth + sh), piece="frame")
    solid = _scaled(tr.solid(), L.k, zc)
    word = "tracery" if tr.shape == "round" else "bars"
    for piece in _polys(solid):
        if piece.area > 1e-8:
            m.add(tr.solid_colour, *ds.front_profile(piece, L.tracery[0] + sh, L.tracery[1] + sh), piece=word)
    if glass:
        pane = _scaled(tr.field_polygon(), L.k, zc)
        m.add(tr.glass_colour, *ds.front_profile(pane, L.glass[0] + sh, L.glass[1] + sh), piece="glass")
    parts = m.parts(tr.name)
    if textured:
        from dataclasses import replace

        from . import design_materials as dm

        out = []
        for p in parts:
            role = "glass" if p.name.endswith(" glass") else _role(p.color)
            img, _name, tile = dm.material(role, p.color)
            V, F, uv = dm.tiled_uv(p.vertices, p.faces, *tile)
            out.append(replace(p, vertices=V, faces=F, uv=uv, image=img))
        parts = out
    return parts


# =========================================================================== placing it
def values_text(size: float, thickness: float, place: str, glass: bool) -> str:
    return f"size={size:g};thickness={thickness:g};place={place};glass={int(bool(glass))}"


def outline_text(points) -> str:
    return ";".join(f"{x:.4f},{z:.4f}" for x, z in np.asarray(points, float))


def outline_from(text: str) -> np.ndarray:
    pts = []
    for item in str(text or "").split(";"):
        x, _, z = item.partition(",")
        try:
            pts.append((float(x), float(z)))
        except ValueError:
            pass
    return np.asarray(pts, float).reshape(-1, 2)


def _fit_on_wall(outline_uz: Polygon, shape: np.ndarray, cu: float, z0: float, margin: float, what: str):
    """(u, z) of the bottom middle nearest (cu, z0) where *shape* fits on the wall *outline_uz* with *margin* of
    wall round it."""
    import shapely

    room = outline_uz.buffer(-margin + 1e-6, join_style=2)
    piece = Polygon(shape)
    if room.contains(shapely.affinity.translate(piece, cu, z0)):
        return cu, z0
    lo_u, lo_z, hi_u, hi_z = outline_uz.bounds
    step = 0.05
    us = np.arange(lo_u, hi_u + step, step)
    zs = np.arange(lo_z, hi_z + step, step)
    U, Zg = np.meshgrid(us, zs)
    order = np.argsort(((U - cu) ** 2 + (Zg - z0) ** 2).ravel())
    pu, pz = U.ravel()[order], Zg.ravel()[order]
    # a cheap test first: the piece's box inside the room's box
    x0, z_lo, x1, z_hi = piece.bounds
    rb = room.bounds if not room.is_empty else (0, 0, -1, -1)
    ok = (pu + x0 >= rb[0]) & (pu + x1 <= rb[2]) & (pz + z_lo >= rb[1]) & (pz + z_hi <= rb[3])
    pu, pz = pu[ok], pz[ok]
    for start in range(0, len(pu), 512):
        polys = [shapely.affinity.translate(piece, a, b) for a, b in zip(pu[start:start + 512], pz[start:start + 512])]
        hit = np.nonzero(shapely.contains(room, polys))[0]
        if len(hit):
            return float(pu[start + hit[0]]), float(pz[start + hit[0]])
    raise ValueError(f"There's no room for the {what} ({piece.bounds[2] - piece.bounds[0]:.2f} × "
                     f"{piece.bounds[3] - piece.bounds[1]:.2f} m) on that wall: make it smaller or pick a bigger "
                     "wall.")


def wall_axes(prj, tr: Trace, size: float, bid: int, point, normal, place: str = "wall"):
    """(axes 4x4, outline (N, 2)) of the piece on building *bid*'s wall under *point*: centred on the click,
    slid to the nearest place it fits. Raises ValueError (or FaceError) when it can't go there."""
    if place not in ("wall", "facade"):
        raise ValueError("Only a wall piece goes on a wall.")
    shape = outline(tr, size)
    _s, _f, u, n, outline_uz, o = ds.wall_frame(prj, bid, point, normal)
    p = np.asarray(point, float)
    h = float(shape[:, 1].max())
    cu = round(float((p - o) @ u) / 0.05) * 0.05
    z0 = round((float(p[2]) - h / 2) / 0.05) * 0.05
    cu, z0 = _fit_on_wall(outline_uz, shape, cu, z0, ds.MARGIN if place == "wall" else 0.0, tr.name.lower())
    origin = o + cu * u
    origin[2] = z0
    axes = np.eye(4)
    axes[:3, 0], axes[:3, 1], axes[:3, 2], axes[:3, 3] = u, -n, ds.Z, origin
    return axes, shape


def ground_axes(position, turn_deg: float = 0.0) -> np.ndarray:
    a = math.radians(float(turn_deg))
    axes = np.eye(4)
    axes[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    axes[:3, 3] = np.asarray(position, float)[:3]
    return axes


def _look(textured: bool) -> str:
    return "textured" if textured else "plain"


def find_definition(prj, tr: Trace, values: str, textured: bool):
    for cd in prj.definitions:
        a = cd.attributes
        if (a.get("type") == KIND and a.get("ornament") == tr.key and a.get("values") == values
                and a.get("look") == _look(textured) and cd.content.get("models")):
            return cd
    return None


def _glue_axis(place: str) -> tuple:
    return (0.0, -1.0, 0.0) if place in ("wall", "facade") else (0.0, 0.0, 1.0)


def _add(prj, tr: Trace, size: float, thickness: float, place: str, glass: bool, textured: bool, axes):
    """A copy of the piece's component at *axes* (made the first time; no undo step of its own)."""
    from .groups import ComponentDef, Group, content_signature
    from .project import ModelObject

    text = values_text(size, thickness, place, glass)
    cd = find_definition(prj, tr, text, textured)
    if cd is not None:
        g = Group(id=prj._next_group_id(), definition=cd.name, parent=None, matrix=np.asarray(axes, float).copy(),
                  glue_axis=_glue_axis(place))
        prj.groups.append(g)
        prj._unpack_into(g, cd.content)
    else:
        parts = build_parts(tr, size, thickness, place, glass, textured)
        L = layout(tr, size, thickness, place)
        model = ModelObject(id=prj._next_model_id(), name=tr.name, parts=parts,
                            matrix=np.asarray(axes, float).copy(), layer=prj.current_layer, source=SOURCE + tr.key)
        prj.models.append(model)
        dims = f"{L.width:.2f} × {L.height:.2f} m"
        cd = ComponentDef(name=prj.unique_definition_name(tr.name),
                          description=f"Traced from a photo: {tr.summary()}. {dims}",
                          glue="vertical" if place in ("wall", "facade") else "horizontal",
                          attributes={"type": KIND, "ornament": tr.key, "values": text, "look": _look(textured),
                                      "size": dims, "place": place, "depth": f"{L.depth:.4f}",
                                      "outline": outline_text(outline(tr, size)) if place == "wall" else ""})
        prj.definitions.append(cd)
        g = prj._new_group([], [model.id], None, definition=cd.name, axes=np.asarray(axes, float).copy(),
                           glue_axis=_glue_axis(place))
        cd.content = prj._pack(g.id)
        cd.signature = content_signature(cd.content)
    prj._tidy_groups()
    if prj.stickers:
        prj._refresh_stickers()
    return g


def place(prj, tr: Trace, place: str = "wall", size: float | None = None, thickness: float | None = None,
          glass: bool = True, textured: bool = True, bid=None, point=None, normal=None, position=None,
          turn_deg: float = 0.0):
    """Put the traced piece in the model, one undo step: pushed into building *bid*'s wall at *point* ("wall": the
    outline is drawn on the wall and pushed in, the piece put in the recess), hung on it ("facade"), or stood on the
    ground at *position* ("ground"). Returns (group, building or None)."""
    size = default_size(tr) if size is None else float(size)
    thickness = default_thickness(tr) if thickness is None else float(thickness)
    if place == "ground":
        if position is None:
            raise ValueError("Click the ground or a floor for it.")
        axes = ground_axes(position, turn_deg)
    else:
        if bid is None or point is None or normal is None:
            raise ValueError("Click a wall of a building for it.")
        if int(bid) in prj.locked_items()[0]:
            raise ValueError(f"Building #{bid} is on a locked layer.")
        axes, shape = wall_axes(prj, tr, size, bid, point, normal, place)
    prj.checkpoint()
    b = None
    try:
        if place == "wall":
            L = layout(tr, size, thickness, place)
            vals = {"outline": shape, "depth": L.depth, "width": L.width, "height": L.height}
            b = ds.cut_opening_at(prj, int(bid), "ornament", axes, vals, checkpoint=False)  # walls or roof gable
        g = _add(prj, tr, size, thickness, place, glass, textured, axes)
    except Exception:
        prj.undo()
        if prj._redo:
            prj._redo.pop()
        raise
    return g, b


# =========================================================================== a photo to try it on
def sample_photo(kind: str = "rose", fold: int = 12, tilt: float = 0.88, blur: float = 1.2, side: int = 640,
                 seed: int = 0) -> np.ndarray:
    """A made-up photo (RGB uint8) for tests and the self-test: "rose" (a round window with *fold* petals, a
    centre and a ring of small round holes, seen a little from the side, *tilt* round) or "grille" (a panel of 6 x 3
    quatrefoils, in a little perspective); blurred and grainy like a real photo."""
    from PIL import Image, ImageDraw, ImageFilter
    from shapely import affinity, union_all

    S = 2 * side  # drawn at twice the size, then made smaller (smooth edges)
    im = Image.new("RGB", (S, S), (150, 152, 158))
    d = ImageDraw.Draw(im)

    def fill(geom, colour, place):
        """Draw *geom*'s outer edges; its holes keep what was drawn under them (the dark glass)."""
        from PIL import ImageChops

        for p in _polys(geom):
            mask = Image.new("L", (S, S), 0)
            md = ImageDraw.Draw(mask)
            md.polygon([tuple(c) for c in place(np.asarray(p.exterior.coords))], fill=255)
            for hole in p.interiors:
                md.polygon([tuple(c) for c in place(np.asarray(hole.coords))], fill=0)
            im.paste(Image.new("RGB", (S, S), colour), (0, 0), ImageChops.lighter(mask, mask))

    if kind == "rose":
        petals = [affinity.rotate(affinity.translate(affinity.scale(_circle(1.0, 64), 0.26, 0.10), 0.55, 0.0),
                                  k * 360.0 / fold, origin=(0, 0)) for k in range(fold)]
        holes = [_circle(0.045, 32, (0.88 * math.cos(a), 0.88 * math.sin(a)))
                 for a in (np.arange(fold) + 0.5) * 2 * math.pi / fold]
        openings = union_all(petals + holes + [_circle(0.2, 64)])
        solid = _circle(1.0, 128).difference(openings)
        a = math.radians(12.0)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        M = R @ np.diag([tilt, 1.0]) @ R.T * (0.3 * S)

        def place(pts):
            q = pts @ M.T
            return np.column_stack([S / 2 + q[:, 0], S / 2 - q[:, 1]])

        for r, c in ((1.42, (226, 228, 232)), (1.24, (196, 198, 204)), (1.08, (214, 216, 222))):
            fill(_circle(r, 128), c, place)
        fill(_circle(1.0, 128), (40, 46, 58), place)
        fill(solid, (222, 224, 230), place)
    elif kind == "grille":
        A = 2.0  # field half-width (half-height 1)
        cells = []
        for i in range(6):
            for j in range(3):
                cx, cy = -A + (i + 0.5) * (2 * A / 6), -1.0 + (j + 0.5) * (2.0 / 3)
                r = 0.105
                cells += [_circle(r, 32, (cx + dx, cy + dy)) for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r))]
        openings = union_all(cells)
        field = box(-A, -1.0, A, 1.0)
        solid = field.difference(openings)

        def place(pts):
            x = pts[:, 0] * 0.21 * S
            y = pts[:, 1] * 0.21 * S
            w = 1.0 + 0.06 * pts[:, 0] / A  # a little perspective: the right side nearer
            return np.column_stack([S / 2 + x * w, S / 2 - y * w])

        fill(box(-A - 0.25, -1.25, A + 0.25, 1.25), (210, 204, 190), place)
        fill(field, (38, 34, 30), place)
        fill(solid, (214, 208, 194), place)
    else:
        raise ValueError(f"No sample called {kind!r}.")
    im = im.filter(ImageFilter.GaussianBlur(blur * 2)).resize((side, side), Image.Resampling.LANCZOS)
    img = np.asarray(im).astype(np.float32)
    img += np.random.default_rng(seed).normal(0.0, 5.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
