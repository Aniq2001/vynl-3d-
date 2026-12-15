"""Loading a floor plan picture and finding its dark wall strokes.

Pictures arrive in every shape: PNG with a see-through background, phone photos turned by their EXIF tag, 6000 px
scans, greyscale. :func:`load` turns all of them into one plain RGB array (shrunk when huge, so every later step runs
in a few seconds). :func:`strokes` then decides what counts as "ink": it finds the background colour from the picture's
border, marks everything reachable from the border over background-coloured pixels as "outside", and picks a darkness
threshold from the pixels that are not outside (the building), so a white line plan and a dark 3D render both give a
mask of the wall strokes. No Qt here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 2400                # pictures with a longer side are shrunk to this
OUTSIDE_TOLERANCE = 12.0       # grey levels around the background that still count as background
LIGHT_BACKGROUND = 128.0       # a background at or above this grey is "light" (paper), below it "dark" (a render)
LIGHT_THRESHOLD_CAP = 140.0    # on paper, strokes are never lighter than this
DARK_PERCENTILE = 1.0          # on a dark background: the building's darkest 1 % sets the ink level
UNEVEN_BG_SPREAD = 18.0        # p95 - p05 of local paper brightness above which lighting is considered uneven
UNEVEN_BG_MIN_P10 = 60.0       # minimum 10th-percentile local paper level (keeps dark renders untouched)
BG_GRID_MAX = 140              # coarse grid long side for fast illumination-field estimation
ERROR_START = "Can't read that picture"


def load(source) -> np.ndarray:
    """A picture file path or an array as an RGB uint8 array. See-through pixels become white; a long side over
    :data:`MAX_SIDE` is shrunk (Lanczos). Raises ``ValueError("Can't read that picture: ...")`` in plain English."""
    try:
        if isinstance(source, (str, os.PathLike)):
            img = _open(source)
        else:
            img = _from_array(source)
        return _shrink(img)
    except ValueError as err:
        if str(err).startswith(ERROR_START):
            raise
        raise ValueError(f"{ERROR_START}: {err}") from err
    except (OSError, Image.DecompressionBombError, MemoryError) as err:
        raise ValueError(f"{ERROR_START}: it is not a picture file this program can open ({_why(err)}).") from err


def _why(err: Exception) -> str:
    text = str(err).strip().splitlines()
    return text[0][:120] if text else type(err).__name__


def _open(path) -> np.ndarray:
    if not os.path.isfile(path):
        raise ValueError(f"{ERROR_START}: the file {os.path.basename(str(path))!r} is not there.")
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # phone photos are stored turned; this turns them upright
        if im.mode.startswith("I;16") or im.mode == "F":
            return _from_array(np.asarray(im))
        has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        if has_alpha:
            rgba = im.convert("RGBA")
            back = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return np.asarray(Image.alpha_composite(back, rgba).convert("RGB"))
        return np.asarray(im.convert("RGB"))


def _from_array(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4) or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"{ERROR_START}: the picture has an unusual shape.")
    if a.dtype == np.uint16:
        a = np.rint(a.astype(np.float64) * (255.0 / 65535.0)).astype(np.uint8)
    elif a.dtype != np.uint8:
        f = np.nan_to_num(a.astype(np.float64), nan=0.0)
        if np.issubdtype(a.dtype, np.floating) and f.size and f.min() >= 0.0 and f.max() <= 1.0:
            f = f * 255.0
        a = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    if a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    if a.shape[2] == 4:
        alpha = a[:, :, 3:4].astype(np.float32) / 255.0
        return np.rint(a[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(a)


def _shrink(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h < 1 or w < 1:
        raise ValueError(f"{ERROR_START}: the picture is empty.")
    longest = max(h, w)
    if longest <= MAX_SIDE:
        return rgb
    k = MAX_SIDE / longest
    size = (max(1, int(round(w * k))), max(1, int(round(h * k))))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS))


@dataclass
class Strokes:
    """The dark strokes of a picture and how they were found. ``gray`` is the mean of R, G, B as float; ``outside``
    is True for background pixels connected to the picture's border; ``mask`` is ``gray < threshold``."""
    gray: np.ndarray
    background: float
    dark_background: bool
    outside: np.ndarray
    threshold: float
    mask: np.ndarray


def strokes(rgb: np.ndarray, threshold: float | None = None) -> Strokes:
    """Find the wall strokes. ``threshold`` overrides the automatic darkness level (the "Wall darkness" slider)."""
    gray = np.asarray(rgb, dtype=float).mean(axis=2)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    background = float(np.median(border))
    outside = _outside(gray, background)
    inside = gray[~outside]
    # A line plan cropped right along its outer black walls has a pure-black border taken as background:
    # recognise bright paper inside and drop the bogus outside mask so the outer walls stay strokes.
    if background <= OUTSIDE_TOLERANCE and inside.size > 0 and float(np.median(inside)) >= LIGHT_BACKGROUND:
        outside = np.zeros_like(outside)
        inside = gray.ravel()
        background = float(np.median(inside))
    dark = background < LIGHT_BACKGROUND
    if threshold is None:
        threshold = _auto_threshold(inside, background, dark)
    return Strokes(gray=gray, background=background, dark_background=dark, outside=outside,
                   threshold=float(threshold), mask=gray < threshold)


def _outside(gray: np.ndarray, background: float) -> np.ndarray:
    """Background-coloured pixels that touch the border, directly or through other background pixels."""
    from scipy import ndimage

    labels, n = ndimage.label(np.abs(gray - background) <= OUTSIDE_TOLERANCE)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    touches = np.zeros(n + 1, bool)
    touches[edge] = True
    touches[0] = False
    return touches[labels]


def _auto_threshold(inside: np.ndarray, background: float, dark: bool) -> float:
    if inside.size == 0:  # a blank picture: nothing is a stroke
        return 0.0
    if dark:
        return (float(np.percentile(inside, DARK_PERCENTILE)) + background) / 2.0
    return min(_otsu(inside), LIGHT_THRESHOLD_CAP)


def _otsu(values: np.ndarray) -> float:
    """Otsu's grey level that best splits ``values`` (0-255) into dark and light."""
    hist, _ = np.histogram(values, bins=256, range=(0.0, 256.0))
    hist = hist.astype(float)
    total = hist.sum()
    if total == 0:
        return 0.0
    levels = np.arange(256, dtype=float)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * levels)
    mean_all = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean_all * w0 - m0 * total) ** 2 / (w0 * w1)
    between = np.nan_to_num(between, nan=-1.0, posinf=-1.0, neginf=-1.0)
    best = int(np.argmax(between))
    return float(best + 1)  # "gray < threshold" keeps level `best` on the dark side
