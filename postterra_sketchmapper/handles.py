"""Where a selected sticker's handles are, and what dragging one does: the 4 corners resize the sticker on its wall
(keeping its shape), the 4 side grips stretch it one way, the handle above it turns it. Pure geometry, no drawing.

Grip numbers (ui/stickertools.py): 0-3 the corners (bottom-left, bottom-right, top-right, top-left), 4 the rotate
handle, 5-8 the middles of the sides (bottom, right, top, left)."""
from __future__ import annotations

import math

import numpy as np

from .texturing import decal_frame

MIN_SIZE = 0.05  # metres: a sticker never shrinks below this
ROTATE = 4  # the rotate handle's number
CORNERS = (0, 1, 2, 3)
SIDES = (5, 6, 7, 8)
# which way each grip lies from the middle, along the sticker's own (right, up) axes; None: the rotate handle
GRIP_SIGNS = ((-1, -1), (1, -1), (1, 1), (-1, 1), None, (0, -1), (1, 0), (0, 1), (-1, 0))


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


def sticker_side_handles(center, normal, width, height, rotation) -> np.ndarray:
    """The middles of the 4 sides (bottom, right, top, left; 4×3): a side grip stretches the sticker that way only."""
    c = np.asarray(center, float)
    right, up, _n = decal_frame(normal, rotation)
    hw, hh = float(width) / 2, float(height) / 2
    return np.array([c - up * hh, c + right * hw, c + up * hh, c - right * hw])


def _anchor(sx, sy, width, height, about_centre) -> tuple[float, float]:
    """What stays still while grip (sx, sy) is pulled, in the sticker's own axes: the opposite corner or side (or the
    middle, *about_centre*); 0 along an axis the grip does not pull."""
    ax = 0.0 if (about_centre or not sx) else -sx * float(width) / 2
    ay = 0.0 if (about_centre or not sy) else -sy * float(height) / 2
    return ax, ay


def grip_centre(center, normal, rotation, width, height, grip, new_width, new_height,
                about_centre: bool = False) -> np.ndarray:
    """Where the middle of a sticker goes when grip *grip* makes it *new_width* × *new_height*: the opposite corner
    or side stays where it was (*about_centre*, or no grip: the middle stays)."""
    c = np.asarray(center, float)
    signs = GRIP_SIGNS[grip] if grip is not None and 0 <= grip < len(GRIP_SIGNS) else None
    if signs is None or about_centre:
        return c.copy()
    sx, sy = signs
    right, up, _n = decal_frame(normal, rotation)
    ax, ay = _anchor(sx, sy, width, height, False)
    cx = ax + sx * float(new_width) / 2 if sx else 0.0
    cy = ay + sy * float(new_height) / 2 if sy else 0.0
    return c + right * cx + up * cy


def grip_resize(center, normal, rotation, width, height, grip, point, keep_aspect: bool = True,
                about_centre: bool = False) -> tuple[np.ndarray, float, float]:
    """(new middle, width, height) when grip *grip* (0-3 a corner, 5-8 a side) of a sticker is dragged to *point*.

    The opposite corner or side stays put (*about_centre*: the middle stays and the sticker grows both ways). A corner
    with *keep_aspect* scales both sides by one factor: how far the point went along the corner's diagonal. Otherwise
    each side the grip pulls follows the point on its own axis (a side grip only stretches its own way). Never
    smaller than MIN_SIZE, never turned inside out."""
    sx, sy = GRIP_SIGNS[grip]
    c = np.asarray(center, float)
    right, up, _n = decal_frame(normal, rotation)
    d = np.asarray(point, float) - c
    u, v = float(d @ right), float(d @ up)
    w0, h0 = max(float(width), MIN_SIZE), max(float(height), MIN_SIZE)
    ax, ay = _anchor(sx, sy, w0, h0, about_centre)
    k = 2.0 if about_centre else 1.0  # about the middle the size grows by twice what the grip moves
    if keep_aspect and sx and sy:
        gx, gy = sx * w0 / 2 - ax, sy * h0 / 2 - ay  # the grip, seen from what stays still
        f = ((u - ax) * gx + (v - ay) * gy) / (gx * gx + gy * gy)
        f = max(f, MIN_SIZE / min(w0, h0))
        w, h = w0 * f, h0 * f
    else:
        w = max(MIN_SIZE, k * sx * (u - ax)) if sx else w0
        h = max(MIN_SIZE, k * sy * (v - ay)) if sy else h0
    return grip_centre(c, normal, rotation, w0, h0, grip, w, h, about_centre), w, h
