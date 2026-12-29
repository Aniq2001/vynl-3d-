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
ILLUM_GRID = 140               # coarse grid long side for fast illumination-field estimation
ILLUM_MIN_RANGE = 18.0         # p95 - p05 of the paper envelope needed to treat lighting as uneven
ILLUM_MIN_P10 = 60.0           # 10th-percentile floor so dark scenes are never stretched
ILLUM_BG_FLOOR = 40.0          # divisor floor during multiplicative normalization
CROP_PAPER_SHARE = 0.5         # a plan cropped along its walls: at least this much of the rest is plain paper,
CROP_BAND_SHARE = 0.10         # ... the dark band along the border is nowhere wider than this share of the picture,
CROP_DARKER_SHARE = 0.005      # ... and thick strokes darker than that band (walls on a dark page) cover less than this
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
    """The dark strokes of a picture and how they were found. ``gray`` is the mean of R, G, B as float (after
    illumination normalization when ``normalized`` is True); ``outside`` is True for background pixels connected to
    the picture's border; ``mask`` is ``gray < threshold``."""
    gray: np.ndarray
    background: float
    dark_background: bool
    outside: np.ndarray
    threshold: float
    mask: np.ndarray
    normalized: bool = False


def strokes(rgb: np.ndarray, threshold: float | None = None) -> Strokes:
    """Find the wall strokes. ``threshold`` overrides the automatic darkness level (the "Wall darkness" slider); it
    counts, like the automatic one, on the picture with its shadows evened out."""
    gray = np.asarray(rgb, dtype=np.float64).mean(axis=2)
    gray, normalized = _normalize_illumination(gray, inplace=True)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    background = float(np.median(border))
    outside = _outside(gray, background)
    inside = gray[~outside]
    # A line plan cropped right along its outer walls has a border of wall, taken as background: recognise it and
    # drop the bogus outside mask so the outer walls stay strokes.
    if _cropped_along_walls(gray, background, outside, inside):
        outside = np.zeros_like(outside)
        inside = gray.ravel()
        background = float(np.median(inside))
    dark = background < LIGHT_BACKGROUND
    if threshold is None:
        threshold = _auto_threshold(inside, background, dark)
    return Strokes(gray=gray, background=background, dark_background=dark, outside=outside,
                   threshold=float(threshold), mask=gray < threshold, normalized=normalized)


def stroke_mask(rgb: np.ndarray, st: Strokes) -> np.ndarray:
    """Compute a stroke mask for ``rgb`` using the threshold (and illumination normalization, if any) from ``st``."""
    gray = np.asarray(rgb, dtype=np.float64).mean(axis=2)
    if st.normalized:
        gray, _ = _normalize_illumination(gray, force=True, inplace=True)
    return gray < st.threshold


def _odd_pad(arr: np.ndarray, pad: int) -> np.ndarray:
    """Odd-symmetric (linearly extrapolated) border padding clamped to [0, 255] so morphological erosion and
    smoothing do not flatten illumination gradients or vignettes along the picture's edges."""
    a = arr
    if pad <= 0:
        return a
    h, w = a.shape
    py = min(pad, h - 1)
    px = min(pad, w - 1)
    if py > 0:
        top = 2.0 * a[0:1, :] - a[1:1 + py, :][::-1]
        bot = 2.0 * a[-1:, :] - a[-2::-1, :][:py]
        a = np.concatenate([top, a, bot], axis=0)
    if px > 0:
        left = 2.0 * a[:, 0:1] - a[:, 1:1 + px][:, ::-1]
        right = 2.0 * a[:, -1:] - a[:, -2::-1][:, :px]
        a = np.concatenate([left, a, right], axis=1)
    return np.clip(a, 0.0, 255.0)


def _normalize_illumination(
    gray: np.ndarray,
    *,
    force: bool = False,
    inplace: bool = False,
) -> tuple[np.ndarray, bool]:
    """Flatten uneven illumination (shadows, phone-photo gradients, vignettes) on light-paper pictures using
    multiplicative division by a smooth local bright-paper envelope. Leaves uniform digital plans and dark renders
    untouched unless ``force=True``."""
    from scipy import ndimage

    h, w = gray.shape
    if h < 8 or w < 8:
        return gray, False
    if not force:
        border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        if float(np.percentile(border, 90)) < LIGHT_BACKGROUND:
            return gray, False

    longest = max(h, w)
    if longest > ILLUM_GRID:
        scale = ILLUM_GRID / longest
        sh = max(2, int(round(h * scale)))
        sw = max(2, int(round(w * scale)))
        ys0 = np.linspace(0, h - 1, sh, dtype=np.intp)
        xs0 = np.linspace(0, w - 1, sw, dtype=np.intp)
        dy = max(1, h // (2 * sh))
        dx = max(1, w // (2 * sw))
        ys1 = np.minimum(ys0 + dy, h - 1)
        xs1 = np.minimum(xs0 + dx, w - 1)
        small = 0.25 * (
            gray[ys0[:, None], xs0[None, :]]
            + gray[ys0[:, None], xs1[None, :]]
            + gray[ys1[:, None], xs0[None, :]]
            + gray[ys1[:, None], xs1[None, :]]
        )
    else:
        small = gray

    # Suppress single-pixel sensor noise, then apply morphological closing (dilate to erase dark walls,
    # odd-padded erode + smooth to restore true shadow boundaries and vignette edges without dark-wall bleed).
    small = ndimage.gaussian_filter(small, sigma=0.7, mode="nearest")
    sh, sw = small.shape
    k = max(5, int(round(max(sh, sw) * 0.08))) | 1
    pad = k // 2
    dilated = ndimage.maximum_filter(small, size=k, mode="nearest")
    padded = _odd_pad(dilated, pad)
    bg_p = ndimage.minimum_filter(padded, size=k, mode="nearest")
    bg_p = ndimage.gaussian_filter(bg_p, sigma=max(1.0, k * 0.22), mode="nearest")
    py = min(pad, sh - 1)
    px = min(pad, sw - 1)
    bg_s = bg_p[py:py + sh, px:px + sw]

    p05, p10, p75, p90, p95 = np.percentile(bg_s, [5, 10, 75, 90, 95])
    if not force and (
        (p95 - p05) < ILLUM_MIN_RANGE
        or p75 < LIGHT_BACKGROUND
        or p10 < ILLUM_MIN_P10
    ):
        return gray, False

    ref = min(255.0, float(p90))
    out = gray if inplace else np.empty((h, w), dtype=np.float64)
    if bg_s.shape != (h, w):
        bg_u8 = np.clip(np.rint(bg_s), 0, 255).astype(np.uint8)
        bg_full = np.asarray(Image.fromarray(bg_u8, mode="L").resize((w, h), Image.BILINEAR))
        lut = ref / np.maximum(np.arange(256, dtype=np.float64), ILLUM_BG_FLOOR)
        chunk = 16
        buf = np.empty((min(chunk, h), w), dtype=np.float64)
        for y0 in range(0, h, chunk):
            y1 = min(h, y0 + chunk)
            b = buf[:y1 - y0]
            np.take(lut, bg_full[y0:y1], out=b)
            np.multiply(gray[y0:y1], b, out=out[y0:y1])
            np.clip(out[y0:y1], 0.0, 255.0, out=out[y0:y1])
    else:
        np.multiply(gray, ref / np.maximum(bg_s, ILLUM_BG_FLOOR), out=out)
        np.clip(out, 0.0, 255.0, out=out)
    return out, True


def _outside(gray: np.ndarray, background: float) -> np.ndarray:
    """Background-coloured pixels that touch the border, directly or through other background pixels."""
    from scipy import ndimage

    labels, n = ndimage.label(np.abs(gray - background) <= OUTSIDE_TOLERANCE)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    touches = np.zeros(n + 1, bool)
    touches[edge] = True
    touches[0] = False
    return touches[labels]


def _cropped_along_walls(gray: np.ndarray, background: float, outside: np.ndarray, inside: np.ndarray) -> bool:
    """True when the dark "background" along the border is really the outer walls of a tightly cropped line plan:
    bright paper inside, and for grey walls also plain paper, a band no wider than walls, nothing thick and darker."""
    from scipy import ndimage

    if background >= LIGHT_BACKGROUND or inside.size == 0:
        return False
    paper = float(np.median(inside))
    if paper < LIGHT_BACKGROUND:
        return False
    if background <= OUTSIDE_TOLERANCE:
        return True
    if float((np.abs(inside - paper) <= OUTSIDE_TOLERANCE).mean()) < CROP_PAPER_SHARE:
        return False
    darker = ndimage.binary_erosion(gray < background - OUTSIDE_TOLERANCE, np.ones((5, 5), dtype=bool))
    if float(darker.mean()) > CROP_DARKER_SHARE:
        return False
    half_width = ndimage.distance_transform_edt(np.pad(outside, 1, constant_values=True)).max()
    return float(half_width) <= CROP_BAND_SHARE * max(gray.shape)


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
