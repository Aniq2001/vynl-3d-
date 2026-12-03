"""Where a selected sticker's handles are, and what dragging one does: the 4 corners resize the sticker on its wall,
the handle above it turns it. Pure geometry, no drawing."""
from __future__ import annotations

import math

import numpy as np

from .texturing import decal_frame

MIN_SIZE = 0.05  # metres: a sticker never shrinks below this


def sticker_handles(center, normal, width, height, rotation) -> tuple[np.ndarray, np.ndarray]:
    """The 4 corners (bottom-left, bottom-right, top-right, top-left; 4×3) and the rotate handle above the top
    edge, at least 0.3 m clear of it."""
    c = np.asarray(center, float)
    right, up, _n = decal_frame(normal, rotation)
    hw, hh = float(width) / 2, float(height) / 2
    corners = np.array([c - right * hw - up * hh, c + right * hw - up * hh,
                        c + right * hw + up * hh, c - right * hw + up * hh])
    return corners, c + up * (hh + max(0.3, 0.25 * float(height)))


def resize_from_point(center, normal, rotation, point, aspect: float | None) -> tuple[float, float]:
    """The size whose corner is at *point* (the sticker stays centred). With *aspect* (height / width) the size
    keeps its proportions: whichever side the point asks to be larger for that shape decides the other."""
    right, up, _n = decal_frame(normal, rotation)
    d = np.asarray(point, float) - np.asarray(center, float)
    w, h = 2 * abs(float(d @ right)), 2 * abs(float(d @ up))
    if aspect:
        if w * aspect >= h:
            h = w * aspect
        else:
            w = h / aspect
    return max(w, MIN_SIZE), max(h, MIN_SIZE)


def rotation_from_point(center, normal, point) -> float:
    """The rotation (degrees, in (-180, 180]) whose up axis points from the centre towards *point*."""
    u, v, _n = decal_frame(normal, 0.0)  # the unrotated right and up
    d = np.asarray(point, float) - np.asarray(center, float)
    r = math.degrees(math.atan2(-float(d @ u), float(d @ v)))  # up(r) = -sin(r)·u + cos(r)·v
    return 180.0 if r <= -180.0 else r
