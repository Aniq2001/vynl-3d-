"""Straightening a floor plan picture: finding its wall lines and looking at it from straight above.

People photograph plans at a slant, and 3D renders of apartments are drawn by a camera looking down at an angle, so the
walls in the picture lean and run together. The later steps (walls, openings, rooms) want every wall exactly
horizontal or vertical, so this module undoes the camera:

1. :func:`segments` finds the straight dark lines. A floor plan has two main directions at right angles; their angle
   (mod 90°) is found first from the direction of the strokes' edges, then a Hough transform looks for lines only
   within ±30° of each, the strongest line first, its pixels taken away before the next, split into pieces at gaps and
   fitted exactly. Thick walls are seen by their two sides (the stroke's edge pixels), which keeps the lines sharp and
   the pixel count low. Curves (door swings, round tables) are left out. Family 0 is "across" (near the main direction,
   horizontal-ish), family 1 "up-down".
2. :func:`vanishing_point` takes one family: lines that are parallel on the floor meet at one point of the picture, the
   vanishing point (far away, or at infinity when the camera looks straight down). Lines pointing well away from it
   (a railing post, a piece of furniture at a slant) are left out.
3. :func:`straighten` treats the picture as taken by a simple camera: square pixels and the picture's centre on the
   lens axis. The vanishing points of two directions at right angles then give the focal length f
   (``f² = −(v1 − p·w1)·(v2 − p·w2) / (w1·w2)``) and how the camera is turned against the floor, and the homography
   ``H = S·R·K⁻¹`` looks straight down on the plane of the wall tops (R's rows are the across direction, the up-down
   direction and the floor's normal). ``S`` scales and shifts the result so the building's long side is about 1600 px
   (small pictures are enlarged, which also thickens thin wall tops for the next steps).

When the lines can't carry all that it falls back step by step. When a family is parallel the focal length can't be
known, and when it comes out unbelievable, f is taken as 1.2 × the picture diagonal (the two directions are then
turned towards each other until they are at a right angle). When a family has too few lines, or the result would be
absurd (the building reaching the horizon), only the turn is removed (the median line angle). A picture that is already
straight and square is only scaled. No Qt here.

Coordinates are pixel centres: x to the right, y down, pixel (row i, column j) at (j, i).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

# Finding lines (segments)
MIN_LEN_PX = 25.0              # the shortest segment
FAMILY_SPAN_DEG = 30.0         # lines are looked for within this many degrees of each main direction
HOUGH_STEP_DEG = 0.25          # angle step of the Hough transform
INLIER_PX = 2.5                # pixels this close to a found line belong to it
GAP_PX = 4.0                   # a line is split where its pixels leave a gap longer than this
MIN_FILL = 0.5                 # a segment has at least this many pixels per pixel of length
MIN_VOTES_SHARE = 0.7          # a Hough peak needs this share of min_len votes to be looked at (slanted pixel lines)
MAX_LINES = 80                 # segments per family at most
MAX_PICKS = 3 * MAX_LINES      # Hough peaks looked at per family at most
MAX_POINTS = 300_000           # edge pixels looked at, at most: a picture with more is mostly speckle (an even sample)
MAX_BOW_PX = 1.0               # pixels bowing away from a straight line by more than this are a curve, not a line
BOW_SHARE = 0.004              # ... unless the bow is under this share of the length (long lines in photos bow a bit)
TRIM_PX = 1.5                  # the line is fitted again without the pixels farther than this from the first fit
EDGE_SMOOTH_PX = 1.0           # blur before measuring the strokes' edge directions
ANGLE_BIN_DEG = 0.5            # bin of the edge-direction histogram
ANGLE_BINS_SMOOTHED = 5        # the histogram is smoothed over this many bins before taking its peak
STRONG_EDGE_SHARE = 0.1        # only edges at least this strong (of the strongest) vote for the main direction
HOUGH_CHUNK = 8                # Hough angles voted at once (bounds the memory used)

# Vanishing points
VP_OUTLIER_DEG = 1.5           # a line pointing more than this away from the vanishing point is left out
VP_ROUNDS = 6                  # re-weighting rounds

# Straightening
TARGET_PX = 1600               # the building's long side in the straightened picture
MARGIN_SHARE = 0.04            # blank margin around it, as a share of the target
MIN_FAMILY_SEGMENTS = 2        # with fewer lines in a family only the turn is removed
MIN_FAMILY_LENGTH = 0.5        # ... or when a family's lines add up to less than this × the building's long side
MIN_FAMILY_SPREAD = 0.1        # ... or lie within this share of the long side of each other (one wall in pieces)
PARALLEL_DEG = 0.3             # a family whose lines differ by less than this over the building is parallel
SQUARE_DEG = 0.3               # two parallel families within this of a right angle are square
F_MIN_DIAG = 0.3               # a believable focal length is at least this many picture diagonals
F_MAX_DIAG = 6.0               # ... and at most this many
F_FALLBACK_DIAG = 1.2          # the focal length taken when it can't be worked out
MAX_DEPTH_RATIO = 6.0          # the building's far side at most this many times as far away as its near side
MAX_WARP_STRETCH = 50.0        # over the whole output picture, the warp's far corner at most this much farther
MIN_TURN_DEG = 0.05            # smaller turns are left alone
SAFE_SHARE = 1e-9              # H[2, 2] above this share of H's size is safely positive (H is divided by it)
WHITE = (255, 255, 255)        # the padding when even the background colour would count as a stroke
FILL_SAMPLE = 200_000          # outside pixels looked at for the background colour, at most about this many

NOTE_ANGLE = "Straightened: the picture was taken at an angle."
NOTE_TURN = "Turned {:.1f}° to square it up."


@dataclass
class Segment:
    """A straight piece of dark stroke from ``a`` to ``b`` (pixels). ``family`` 0 is across, 1 up-down; ``weight`` is
    the number of stroke pixels on it."""

    a: tuple
    b: tuple
    family: int
    weight: float

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def angle(self) -> float:
        """Direction in degrees, from -90 to 90 (y is down, so a positive angle turns clockwise on screen)."""
        ang = math.degrees(math.atan2(self.b[1] - self.a[1], self.b[0] - self.a[0]))
        return (ang + 90.0) % 180.0 - 90.0


@dataclass
class Straightened:
    """The straightened picture: ``rgb`` (uint8; the background colour where the original picture doesn't reach),
    ``outside`` (bool; the picture's background carried over, True beyond the original picture), ``H`` (3×3, original
    pixels → straightened pixels) and a ``note`` for the user ("" when nothing but scaling was done)."""

    rgb: np.ndarray
    outside: np.ndarray
    H: np.ndarray
    note: str


# --------------------------------------------------------------------------------------------------------------------
# Lines


def segments(mask: np.ndarray, min_len: float = MIN_LEN_PX) -> list[Segment]:
    """The straight dark lines of a stroke mask, in two families at right angles (see the module docstring)."""
    mask = np.asarray(mask, bool)
    if mask.ndim != 2 or not mask.any():
        return []
    edge = mask & ~ndimage.binary_erosion(mask, np.ones((3, 3), bool))
    ys, xs = np.nonzero(edge)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    if len(pts) > MAX_POINTS:
        pts = pts[np.sort(np.random.default_rng(0).choice(len(pts), MAX_POINTS, replace=False))]
    main = _main_angle(mask)
    steps = np.deg2rad(np.arange(-FAMILY_SPAN_DEG, FAMILY_SPAN_DEG + HOUGH_STEP_DEG / 2, HOUGH_STEP_DEG))
    reach = math.hypot(*mask.shape) + 2.0
    found = _family(pts, math.radians(main + 90.0) + steps, 0, reach, float(min_len))  # normals of across lines
    found += _family(pts, math.radians(main) + steps, 1, reach, float(min_len))        # normals of up-down lines
    return found


def _main_angle(mask: np.ndarray) -> float:
    """The strokes' main direction mod 90°, in degrees from -45 to 45, on the Hough grid."""
    smooth = ndimage.gaussian_filter(mask.astype(np.float32), EDGE_SMOOTH_PX)
    gx = ndimage.sobel(smooth, axis=1)
    gy = ndimage.sobel(smooth, axis=0)
    mag = np.hypot(gx, gy)
    top = float(mag.max())
    if top <= 0:
        return 0.0
    strong = mag > STRONG_EDGE_SHARE * top
    ang = np.degrees(np.arctan2(gy[strong], gx[strong])) % 90.0  # an edge's normal and its line agree mod 90°
    bins = int(round(90.0 / ANGLE_BIN_DEG))
    hist = np.bincount((ang / ANGLE_BIN_DEG).astype(int) % bins, weights=mag[strong], minlength=bins)
    hist = ndimage.uniform_filter1d(hist, size=ANGLE_BINS_SMOOTHED, mode="wrap")
    best = (int(np.argmax(hist)) + 0.5) * ANGLE_BIN_DEG
    best = (best + 45.0) % 90.0 - 45.0
    return round(best / HOUGH_STEP_DEG) * HOUGH_STEP_DEG


def _votes(pts: np.ndarray, cs: np.ndarray, sn: np.ndarray, reach: float, nb: int) -> np.ndarray:
    """Hough votes: for each normal angle, how many points lie on each line ``x·cos + y·sin = rho`` (1-px bins)."""
    acc = np.zeros((len(cs), nb), np.int32)
    if len(pts) == 0:
        return acc
    x, y = pts[:, 0:1], pts[:, 1:2]
    for k0 in range(0, len(cs), HOUGH_CHUNK):
        c, s = cs[k0:k0 + HOUGH_CHUNK], sn[k0:k0 + HOUGH_CHUNK]
        rho = np.rint(x * c + y * s + reach).astype(np.int64) + np.arange(len(c)) * nb
        acc[k0:k0 + len(c)] += np.bincount(rho.ravel(), minlength=len(c) * nb).reshape(len(c), nb).astype(np.int32)
    return acc


def _family(pts: np.ndarray, normals: np.ndarray, family: int, reach: float, min_len: float) -> list[Segment]:
    """Greedy Hough: take the strongest line, keep its long runs as segments, take its pixels' votes away, repeat."""
    cs, sn = np.cos(normals), np.sin(normals)
    nb = int(2 * reach) + 2
    acc = _votes(pts, cs, sn, reach, nb)
    alive = pts
    found: list[Segment] = []
    min_votes = MIN_VOTES_SHARE * min_len
    for _ in range(MAX_PICKS):
        k, r = np.unravel_index(int(np.argmax(acc)), acc.shape)
        if acc[k, r] < min_votes or len(alive) == 0:
            break
        d = alive[:, 0] * cs[k] + alive[:, 1] * sn[k] - (r - reach)
        idx = np.nonzero(np.abs(d) <= INLIER_PX)[0]
        t = -alive[idx, 0] * sn[k] + alive[idx, 1] * cs[k]  # along the line
        order = np.argsort(t, kind="stable")
        t, idx = t[order], idx[order]
        breaks = np.nonzero(np.diff(t) > GAP_PX)[0]
        used = []
        for s0, e0 in zip(np.r_[0, breaks + 1], np.r_[breaks, len(t) - 1]):
            span = t[e0] - t[s0]
            if span >= min_len and e0 - s0 + 1 >= MIN_FILL * span:
                run = idx[s0:e0 + 1]
                seg = _fit(alive[run], family)
                if seg is not None:
                    found.append(seg)
                used.append(run)  # a curve's pixels go too, so it isn't looked at again
        gone = np.concatenate(used) if used else idx
        if len(gone) == 0:  # a peak with no pixels near it: never look at it again
            acc[k, r] = 0
            continue
        acc -= _votes(alive[gone], cs, sn, reach, nb)
        keep = np.ones(len(alive), bool)
        keep[gone] = False
        alive = alive[keep]
        if len(found) >= MAX_LINES:
            break
    return found


def _tls(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total-least-squares line through points: a point on it and its unit direction."""
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    return c, vt[0]


def _fit(p: np.ndarray, family: int) -> Segment | None:
    """The straight line through a run of pixels, cut to their extent; None when the run is a curve."""
    c, d = _tls(p)
    t = (p - c) @ d
    r = (p - c) @ np.array([-d[1], d[0]])
    span = float(t.max() - t.min())
    if len(p) >= 3 and span > 0:
        bow = abs(float(np.polyfit(t / (span / 2.0), r, 2)[0]))  # how far the middle bows away from the ends
        if bow > max(MAX_BOW_PX, BOW_SHARE * span):
            return None
    close = np.abs(r) <= TRIM_PX  # without the stray pixels of a crossing line or a corner
    if 3 <= close.sum() < len(p):
        p = p[close]
        c, d = _tls(p)
    if (family == 0 and d[0] < 0) or (family == 1 and d[1] < 0):
        d = -d
    t = (p - c) @ d
    a, b = c + t.min() * d, c + t.max() * d
    return Segment((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), family, float(len(p)))


# --------------------------------------------------------------------------------------------------------------------
# Vanishing points


def vanishing_point(segs) -> np.ndarray:
    """The point where a family of lines meets, as a homogeneous 3-vector of unit length (third value 0: at infinity;
    otherwise it is positive). The smallest eigenvector of Σ w·l·lᵀ over the lines l, re-weighted a few times so each
    line counts by how far it points away from the point in degrees; lines more than :data:`VP_OUTLIER_DEG` off are
    left out. Raises ``ValueError`` without segments."""
    segs = list(segs)
    if not segs:
        raise ValueError("No lines to find a vanishing point from.")
    a = np.array([s.a for s in segs], float)
    b = np.array([s.b for s in segs], float)
    w = np.array([max(float(s.weight), 0.0) for s in segs], float)
    if w.sum() <= 0:
        w = np.ones(len(segs))
    # Centre the lines and scale them to about unit size (a well-conditioned matrix), solve there, map back.
    mid = (a + b) / 2.0
    centre = (mid * w[:, None]).sum(axis=0) / w.sum()
    scale = math.sqrt(float(np.mean(np.r_[((a - centre) ** 2).sum(1), ((b - centre) ** 2).sum(1)]))) or 1.0
    T = np.array([[1 / scale, 0.0, -centre[0] / scale], [0.0, 1 / scale, -centre[1] / scale], [0.0, 0.0, 1.0]])
    an, bn, mn = (a - centre) / scale, (b - centre) / scale, (mid - centre) / scale
    lines = np.cross(np.c_[an, np.ones(len(an))], np.c_[bn, np.ones(len(bn))])
    norm = np.hypot(lines[:, 0], lines[:, 1])
    ok = norm > 1e-12
    lines[ok] /= norm[ok, None]  # now l · (x, y, 1) is the distance of (x, y) from the line
    w = np.where(ok, w, 0.0)
    v = _smallest_eigenvector(lines, w)
    for _ in range(VP_ROUNDS):
        toward = v[:2][None, :] - v[2] * mn  # from each line's middle towards the point
        dist = np.maximum(np.hypot(toward[:, 0], toward[:, 1]), 1e-12)
        off = np.degrees(np.arcsin(np.clip(np.abs(lines @ v) / dist, 0.0, 1.0)))
        robust = np.where(off < VP_OUTLIER_DEG, (1.0 - (off / VP_OUTLIER_DEG) ** 2) ** 2, 0.0)
        weights = w * robust / dist ** 2
        if np.count_nonzero(weights) < 2:
            break
        v = _smallest_eigenvector(lines, weights)
    v = np.linalg.solve(T, v)
    v = v / np.linalg.norm(v)
    if v[2] < 0 or (v[2] == 0 and (v[0] < 0 or (v[0] == 0 and v[1] < 0))):
        v = -v
    return v


def _smallest_eigenvector(lines: np.ndarray, w: np.ndarray) -> np.ndarray:
    _, vecs = np.linalg.eigh((lines * w[:, None]).T @ lines)
    return vecs[:, 0]


# --------------------------------------------------------------------------------------------------------------------
# Straightening


def straighten(rgb: np.ndarray, strokes, target: int = TARGET_PX) -> Straightened:
    """Look straight down on the picture's floor plan (see the module docstring). ``strokes`` is
    :func:`picture.strokes` of ``rgb``."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    outside = np.asarray(strokes.outside, bool)
    segs = segments(strokes.mask)
    hull = _hull_points(~outside)
    if len(hull) == 0:  # a blank picture: all of it
        hull = np.array([(0.0, 0.0), (w - 1.0, 0.0), (w - 1.0, h - 1.0), (0.0, h - 1.0)])
    long_side = max(float(np.ptp(hull[:, 0])), float(np.ptp(hull[:, 1])), 1.0)
    families = [[s for s in segs if s.family == i] for i in (0, 1)]
    H0 = None
    if all(_enough(f, long_side) for f in families):
        H0, note = _from_vanishing_points([vanishing_point(f) for f in families], families, hull, w, h)
    if H0 is None:
        H0, note = _turn(_median_angle(segs), w, h)
    H, size = _fit_to_target(H0, hull, target)
    coeffs = _pil_coefficients(H, size)
    if coeffs is None:  # the output's far corner would run off to the horizon: only remove the turn
        H0, note = _turn(_median_angle(segs), w, h)
        H, size = _fit_to_target(H0, hull, target)
        coeffs = _pil_coefficients(H, size)
    return _warp(rgb, outside, H, size, coeffs, _fill_colour(rgb, outside, float(strokes.threshold)), note)


def _enough(family: list[Segment], long_side: float) -> bool:
    """Enough lines in a family, long enough and far enough apart, for a vanishing point worth trusting."""
    if len(family) < MIN_FAMILY_SEGMENTS or sum(s.length for s in family) < MIN_FAMILY_LENGTH * long_side:
        return False
    mid = np.array([((s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2) for s in family])
    double = np.radians([2.0 * s.angle for s in family])  # doubled, so lines at +89° and -89° agree
    wts = np.array([s.weight for s in family], float)
    ang = 0.5 * math.atan2(float(wts @ np.sin(double)), float(wts @ np.cos(double)))
    across = mid @ np.array([-math.sin(ang), math.cos(ang)])
    return float(np.ptp(across)) >= MIN_FAMILY_SPREAD * long_side


def _hull_points(inside: np.ndarray) -> np.ndarray:
    """The leftmost and rightmost pixel of every row of a region: their convex hull is the region's."""
    rows = np.nonzero(inside.any(axis=1))[0]
    if len(rows) == 0:
        return np.zeros((0, 2))
    sub = inside[rows]
    left = np.argmax(sub, axis=1)
    right = sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)
    return np.r_[np.c_[left, rows], np.c_[right, rows]].astype(float)


def _direction(v: np.ndarray, centre: np.ndarray, corners: np.ndarray) -> tuple[float, float]:
    """A family's direction at the picture centre (degrees) and how much it changes over the corners (degrees)."""
    dc = v[:2] - v[2] * centre
    base = math.degrees(math.atan2(dc[1], dc[0]))
    rel = [0.0]
    for p in corners:
        d = v[:2] - v[2] * p
        rel.append((math.degrees(math.atan2(d[1], d[0])) - base + 90.0) % 180.0 - 90.0)
    return base, max(rel) - min(rel)


def _from_vanishing_points(vps, families, hull, w, h):
    """``H0 = R·K⁻¹`` from the two vanishing points (or only the turn, when both families are parallel and square);
    ``(None, "")`` when the camera found is not believable."""
    centre = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    (x0, y0), (x1, y1) = hull.min(axis=0), hull.max(axis=0)
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    (a0, spread0), (a1, spread1) = (_direction(v, centre, corners) for v in vps)
    a0 = (a0 + 90.0) % 180.0 - 90.0   # the across direction, near 0°
    a1 = a1 % 180.0 - 90.0            # the up-down direction less 90°, near 0°
    parallel0, parallel1 = spread0 < PARALLEL_DEG, spread1 < PARALLEL_DEG
    if parallel0 and parallel1 and abs(a0 - a1) < SQUARE_DEG:
        w0, w1 = (sum(s.weight for s in f) for f in families)
        return _turn((a0 * w0 + a1 * w1) / (w0 + w1), w, h)
    diag = math.hypot(w, h)
    f = None if parallel0 or parallel1 else _focal(vps[0], vps[1], centre)
    if f is None or not F_MIN_DIAG * diag <= f <= F_MAX_DIAG * diag:
        f = F_FALLBACK_DIAG * diag
    K = np.array([[f, 0.0, centre[0]], [0.0, f, centre[1]], [0.0, 0.0, 1.0]])
    Ki = np.linalg.inv(K)
    d1, d2 = Ki @ vps[0], Ki @ vps[1]  # the two directions on the floor, seen from the camera
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    if d1[0] < 0:  # across goes to the right ...
        d1 = -d1
    if d2[1] < 0:  # ... and up-down goes down, at the picture's centre
        d2 = -d2
    d1, d2 = _orthogonal(d1, d2)
    normal = np.cross(d1, d2)
    if not np.all(np.isfinite(normal)) or np.linalg.norm(normal) < 1e-9:
        return None, ""
    H0 = np.stack([d1, d2, normal / np.linalg.norm(normal)]) @ Ki
    depth = (np.c_[hull, np.ones(len(hull))] @ H0.T)[:, 2]
    if depth.min() <= 0 or depth.max() > MAX_DEPTH_RATIO * depth.min():  # the building would reach the horizon
        return None, ""
    return H0, NOTE_ANGLE


def _focal(v1: np.ndarray, v2: np.ndarray, p: np.ndarray) -> float | None:
    """f from the vanishing points of two directions at right angles, the principal point at p; None if it can't
    be known (a point at infinity, or the two on the same side)."""
    if abs(v1[2] * v2[2]) < 1e-15:
        return None
    f2 = -float((v1[:2] - v1[2] * p) @ (v2[:2] - v2[2] * p)) / float(v1[2] * v2[2])
    return math.sqrt(f2) if f2 > 0 else None


def _orthogonal(d1: np.ndarray, d2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn two unit directions in their plane, each by half the error, until they are at a right angle."""
    u, v = d1 + d2, d1 - d2
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return d1, d2
    u, v = u / nu, v / nv
    return (u + v) / math.sqrt(2.0), (u - v) / math.sqrt(2.0)


def _median_angle(segs: list[Segment]) -> float:
    """The weighted median of the segments' angles folded to -45..45° (0 without segments)."""
    if not segs:
        return 0.0
    ang = (np.array([s.angle for s in segs]) + 45.0) % 90.0 - 45.0
    wts = np.array([s.weight for s in segs], float)
    order = np.argsort(ang)
    cum = np.cumsum(wts[order])
    return float(ang[order][min(int(np.searchsorted(cum, cum[-1] / 2.0)), len(cum) - 1)])


def _turn(angle: float, w: int, h: int) -> tuple[np.ndarray, str]:
    """The turn by ``-angle`` degrees about the picture's centre, and its note."""
    if not abs(angle) >= MIN_TURN_DEG:
        return np.eye(3), ""
    t = math.radians(-angle)
    c, s = math.cos(t), math.sin(t)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rot = np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0.0, 0.0, 1.0]])
    return rot, NOTE_TURN.format(abs(angle))


def _fit_to_target(H0: np.ndarray, hull: np.ndarray, target: int) -> tuple[np.ndarray, tuple[int, int]]:
    """``H = S·H0``, S scaling the building's long side to ``target`` px and leaving the margin; and the size."""
    p = np.c_[hull, np.ones(len(hull))] @ H0.T
    q = p[:, :2] / p[:, 2:3]
    lo, hi = q.min(axis=0), q.max(axis=0)
    s = float(target) / (float(max(hi - lo)) or 1.0)
    m = MARGIN_SHARE * float(target)
    S = np.array([[s, 0.0, m - s * lo[0]], [0.0, s, m - s * lo[1]], [0.0, 0.0, 1.0]])
    size = (int(math.ceil((hi[0] - lo[0]) * s + 2 * m)) + 1, int(math.ceil((hi[1] - lo[1]) * s + 2 * m)) + 1)
    return _normalised(S @ H0), size


def _normalised(H: np.ndarray) -> np.ndarray:
    """H divided by H[2, 2] when that is safely positive, otherwise by H's size. Always by a positive number, so H
    keeps the sign it was built with: the building's points in front (w > 0) and det(H) > 0."""
    size = float(np.linalg.norm(H))
    if H[2, 2] > SAFE_SHARE * size:
        return H / H[2, 2]
    return H / size


def _pil_coefficients(H: np.ndarray, size: tuple[int, int]) -> tuple | None:
    """Pillow's eight PERSPECTIVE numbers (output pixel → original pixel) for H; None when the map back runs off to
    infinity over the output picture or stretches it beyond :data:`MAX_WARP_STRETCH`."""
    # Pillow maps each output pixel's centre (i + 0.5, j + 0.5) back into the input: shift by half a pixel both ways.
    half = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    back = half @ np.linalg.inv(H) @ np.linalg.inv(half)
    w, h = size
    corners = np.array([[0.0, w, 0.0, w], [0.0, 0.0, h, h], [1.0, 1.0, 1.0, 1.0]])
    den = back[2] @ corners  # the division Pillow makes, at the output's corners (it is linear in between)
    if not np.all(np.isfinite(den)) or den.min() * den.max() <= 0:
        return None
    if np.abs(den).max() > MAX_WARP_STRETCH * np.abs(den).min():
        return None
    return tuple(float(c) for c in (back / back[2, 2]).ravel()[:8])  # back[2, 2] is den at (0, 0): not near zero


def _fill_colour(rgb: np.ndarray, outside: np.ndarray, threshold: float) -> tuple[int, int, int]:
    """The colour of the padding: the picture's background (the outside's median colour; the border's when nothing
    is outside). Never a stroke: when that colour is darker than ``threshold`` (a plan cropped along its walls, whose
    border is mostly wall), the lighter of the outside's and the border's colours, or white."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(float)
    candidates = [np.median(border, axis=0)]
    where = np.flatnonzero(outside)
    if len(where):
        where = where[::max(1, len(where) // FILL_SAMPLE)]
        candidates.insert(0, np.median(rgb.reshape(-1, 3)[where].astype(float), axis=0))
    for colour in (candidates[0], max(candidates, key=lambda c: float(c.mean()))):
        if float(colour.mean()) >= threshold:
            return tuple(int(round(float(c))) for c in colour)
    return WHITE


def _warp(rgb: np.ndarray, outside: np.ndarray, H: np.ndarray, size: tuple[int, int], coeffs: tuple,
          fill: tuple[int, int, int], note: str) -> Straightened:
    """Warp the picture (bilinear, ``fill`` beyond it) and its outside mask (nearest, True beyond it)."""
    img = Image.fromarray(rgb).transform(size, Image.PERSPECTIVE, coeffs, Image.BILINEAR, fillcolor=fill)
    out = Image.fromarray(outside.astype(np.uint8) * 255).transform(size, Image.PERSPECTIVE, coeffs, Image.NEAREST,
                                                                    fillcolor=255)
    return Straightened(rgb=np.asarray(img), outside=np.asarray(out) > 127, H=H, note=note)
