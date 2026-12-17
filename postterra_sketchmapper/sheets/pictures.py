"""Pictures on drawing sheets: the company's logo, a site photo, a location map (no Qt).

A picture is kept inside the sheet it is on (base64 of a PNG or JPEG, made small enough to print well), so a project
stays one file and a picture moved or deleted on the disk does no harm.

A placed picture is a view of kind "picture": options {"data", "name", "width_mm", "border"}; ViewSpec.title is its
caption, ViewSpec.x and y its middle on the paper (None: placed with the other views).
"""
from __future__ import annotations

import base64
import functools
import io
from pathlib import Path

import numpy as np

from . import kinds, linework
from .drawing import CHAR_W, Picture
from .settings import finite

MAX_PHOTO = 2400  # pixels of a photo's longer side: 300 dpi at 200 mm
MAX_LOGO = 700
WIDTH_MM = 90.0
MIN_MM, MAX_MM = 5.0, 2000.0
CAPTION = 3.0
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")


def encode(source, max_px: int = MAX_PHOTO) -> str:
    """A picture file (a path, or its bytes) as the text kept in the project. ValueError when it is no picture."""
    from PIL import Image, ImageOps

    name = "That file" if isinstance(source, (bytes, bytearray)) else Path(source).name
    try:
        im = Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source)
        im.load()
        im = ImageOps.exif_transpose(im)  # a phone's photo the right way up
    except FileNotFoundError:
        raise ValueError(f"{name} is not there any more.") from None
    except Exception as e:
        raise ValueError(f"{name} could not be read as a picture. Use a PNG or JPEG file.") from e
    clear = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
    if im.mode.startswith(("I", "F")):  # 16-bit greys: stretched to what can be seen
        a = np.asarray(im, float)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        im = Image.fromarray(np.uint8(np.nan_to_num((a - lo) / ((hi - lo) or 1.0)) * 255))
    im = im.convert("RGBA" if clear else "RGB")
    if max(im.size) > max_px:
        im.thumbnail((max_px, max_px), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    if not clear and out.tell() > 200_000:  # a photo: a tenth of the size as a JPEG
        out = io.BytesIO()
        im.save(out, "JPEG", quality=88)
    return base64.b64encode(out.getvalue()).decode("ascii")


@functools.lru_cache(maxsize=24)
def _decode(data: str):
    from PIL import Image

    im = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
    im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else "RGB")
    a = np.asarray(im, np.uint8)
    a.setflags(write=False)
    return a


def decode(data):
    """The picture (H, W, 3 or 4) kept as *data*, None when it is not one (a damaged file)."""
    if not isinstance(data, str) or not data:
        return None
    try:
        return _decode(data)
    except Exception:
        return None


def fitted(image, box) -> tuple:
    """The rectangle inside *box* (x0, y0, x1, y1) that holds the picture undistorted, in its middle."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    k = min((x1 - x0) / w, (y1 - y0) / h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - w * k / 2, cy - h * k / 2, cx + w * k / 2, cy + h * k / 2


def width_of(options, default: float = WIDTH_MM) -> float:
    v = options.get("width_mm")
    return min(max(float(v), MIN_MM), MAX_MM) if finite(v) else default


# ---- the view kind --------------------------------------------------------------------------------------------------

def paper_setup(prj, spec, sc):
    """For kinds drawn straight in paper mm: any projection does."""
    return linework.Projection.plan((0.0, 0.0, 0.0), 1000), None


def _build(ctx) -> None:
    o = ctx.spec.options
    img = decode(o.get("data"))
    d = ctx.drawing
    if img is None:
        d.text("text", (0.0, 0.0), "This picture is missing. Remove it and add it again.", 3.5)
        return
    w = width_of(o)
    h = w * img.shape[0] / img.shape[1]
    rect = (-w / 2, -h / 2, w / 2, h / 2)
    d.add(Picture(rect, img, str(o.get("name") or "Picture")))
    if o.get("border"):
        d.line("outline", [(rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3])], closed=True)
    if ctx.spec.title:
        d.text("text", (0.0, -h / 2 - 1.5), wrap(ctx.spec.title, CAPTION, max(w, 30.0)), CAPTION, valign="top")


def wrap(text: str, height: float, width: float) -> str:
    """The text with line breaks put in so its estimated width stays within *width* mm (its own breaks are kept)."""
    n = max(1, int(width / (CHAR_W * height)))
    out = []
    for row in str(text).split("\n"):
        line = ""
        for word in row.split(" "):
            while len(word) > n:  # one word longer than the line
                if line:
                    out.append(line)
                    line = ""
                out.append(word[:n])
                word = word[n:]
            if line and len(line) + 1 + len(word) > n:
                out.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        out.append(line)
    return "\n".join(out)


PICTURE = kinds.ViewKind("picture", "Picture", paper_setup, _build, lambda ctx: "", listed=False, bare=True)
_UNREGISTER = kinds.register_view_kind(PICTURE)
