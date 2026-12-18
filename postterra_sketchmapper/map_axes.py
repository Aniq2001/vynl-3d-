"""Drawing axes that follow the buildings on the map (the owner's video of 18 December: tracing a turned building on
an orthophoto, the sides snapped to the map's north and east and came out crooked).

When a shape is started on a ground map (a GeoTIFF, a TIFF, a map plate), the photo round the first point is looked at
and the direction its straight edges (roof edges, walls, kerbs) mostly run in is found. The red and green axes are
turned to it while that shape is drawn, so each side snaps along the building or square to it. Our own code: a
histogram of the photo's edge directions, folded to a quarter turn (a building's sides are square to each other).
No AI, offline.
"""
from __future__ import annotations

import math

import numpy as np

from . import map_texture_copy as mtc

RADIUS = 18.0  # m round the first point that is looked at
MAX_PX = 360  # the photo cut is at most this many pixels a side
MIN_PEAK = 1.8  # the strongest direction must stand this many times over the average, or the axes stay as they are
SMOOTH = 2  # degrees: the histogram is smoothed over this many bins either way


def edge_angle(img: np.ndarray, *, min_peak: float = MIN_PEAK) -> float | None:
    """The direction (degrees, -45 < a <= 45, anticlockwise from east) the straight edges of picture *img* (rows from
    north to south, columns from west to east) mostly run in, folded to a quarter turn; None when there is no clear
    one (grass, water, a plain roof)."""
    a = np.asarray(img, float)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114])
    if a.shape[0] < 8 or a.shape[1] < 8:
        return None
    from scipy import ndimage

    a = ndimage.gaussian_filter(a, 1.2)
    gx = ndimage.sobel(a, axis=1)  # towards the east
    gy = -ndimage.sobel(a, axis=0)  # towards the north (row 0 is the north edge)
    mag = np.hypot(gx, gy)
    strong = mag > np.percentile(mag, 80)
    if strong.sum() < 30 or float(mag.max()) < 8.0:
        return None
    theta = (np.degrees(np.arctan2(gy[strong], gx[strong])) % 90.0)  # an edge and its square both fold here
    hist = np.bincount(np.minimum((theta).astype(int), 89), weights=mag[strong] ** 2, minlength=90)
    k = np.ones(2 * SMOOTH + 1)
    smooth = np.convolve(np.concatenate([hist[-SMOOTH:], hist, hist[:SMOOTH]]), k, mode="valid")
    peak = int(np.argmax(smooth))
    if smooth[peak] < min_peak * float(smooth.mean()):
        return None
    # the peak to a tenth of a degree: the mean direction of the edges near it, on a circle folded four times
    t = theta[np.abs(((theta - (peak + 0.5)) + 45.0) % 90.0 - 45.0) <= 8.0]
    wt = mag[strong][np.abs(((theta - (peak + 0.5)) + 45.0) % 90.0 - 45.0) <= 8.0] ** 2
    z = (wt * np.exp(4j * np.radians(t))).sum()
    ang = (math.degrees(math.atan2(z.imag, z.real)) / 4.0) % 90.0
    return ang - 90.0 if ang > 45.0 else ang


def map_angle_at(project, x: float, y: float, *, radius: float = RADIUS) -> float | None:
    """The direction the buildings on the ground map run in round plan point (*x*, *y*), else None (no map there, or
    no clear direction)."""
    from .map_piece import _sample_at

    sample = _sample_at(project, float(x), float(y))
    if sample is None or sample.image is None:
        return None
    if sample.overlap_area((x - 0.5, y - 0.5, x + 0.5, y + 0.5)) <= 0:
        return None
    img = mtc.project_crop_for_bounds(sample, (x - radius, y - radius, x + radius, y + radius), max_px=MAX_PX,
                                      outside=(128, 128, 128))
    if img is None:
        return None
    ang = edge_angle(img)
    return None if ang is None or not math.isfinite(ang) else float(ang)
