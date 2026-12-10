"""A picture from copied data (the clipboard, or anything else that hands over QMimeData).

Browsers give a copied picture as PNG data (with its see-through parts) and as a bitmap; screenshots and Office give
a bitmap; File Explorer gives the file. A copied link is only text, and nothing is ever downloaded from it.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui

PASTED_NAME = "Pasted picture"
PICTURE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}  # as gui.IMAGE_EXTS
LINK_HINT = "That's a link, not a picture: right-click the picture and choose Copy image, then paste here."
NOTHING_HINT = ("There's no picture to copy from: copy one first (right-click a picture › Copy image, "
                "or Win+Shift+S).")
_LINK = re.compile(r"^(https?://|www\.)\S+$", re.IGNORECASE)


@dataclass
class PastedPicture:
    image: np.ndarray  # RGBA, uint8, rows × columns × 4
    name: str
    source: str  # "png", "bitmap" or "file"

    def qimage(self) -> QtGui.QImage:
        """The picture as its own QImage (RGBA), for code that wants Qt's picture rather than an array."""
        img = np.ascontiguousarray(self.image)
        h, w = img.shape[:2]
        return QtGui.QImage(img.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()


def _big_enough(img: np.ndarray | None) -> bool:
    return img is not None and img.shape[0] >= 2 and img.shape[1] >= 2


def _png_formats(mime: QtCore.QMimeData) -> list[str]:
    """PNG data under its usual name, or under the Windows clipboard's own name for it."""
    return [f for f in mime.formats() if f == "image/png" or f.lower().endswith('value="png"')]


def _from_png(data: bytes) -> np.ndarray | None:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("RGBA")).copy()
    except Exception:  # noqa: BLE001 - any picture that won't read falls back to the next kind
        return None


def qimage_rgba(img: QtGui.QImage) -> np.ndarray:
    """A copy of *img* as an RGBA array."""
    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    rows = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)
    return rows[:, : w * 4].reshape(h, w, 4).copy()


def _from_bitmap(mime: QtCore.QMimeData) -> np.ndarray | None:
    img = mime.imageData()
    if isinstance(img, QtGui.QPixmap):
        img = img.toImage()
    if not isinstance(img, QtGui.QImage) or img.isNull():
        return None
    rgba = qimage_rgba(img)
    if rgba.size and rgba[..., 3].max() == 0:  # some programs leave every alpha byte at 0: the picture is solid
        rgba[..., 3] = 255
    return rgba


def _from_files(mime: QtCore.QMimeData) -> PastedPicture | str | None:
    """The first copied picture file; a sentence when the files copied aren't pictures."""
    from ..texturing import load_image

    files = [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile()]
    if not files:
        return None
    for f in files:
        if f.suffix.lower() in PICTURE_EXTS:
            try:
                img = load_image(f)
            except Exception:  # noqa: BLE001 - a broken or missing file is told, not raised
                return f"{f.name} couldn't be opened as a picture."
            return PastedPicture(img, f.stem, "file") if _big_enough(img) else NOTHING_HINT
    return f"{files[0].name} isn't a picture (PNG, JPG, GIF, WebP…)."


def _is_link(mime: QtCore.QMimeData) -> bool:
    if any(not u.isLocalFile() and u.scheme().lower() in ("http", "https") for u in mime.urls()):
        return True
    return mime.hasText() and bool(_LINK.match(mime.text().strip()))


def picture_from(mime: QtCore.QMimeData) -> PastedPicture | str:
    """The picture in *mime*, or a sentence saying why there isn't one. PNG data comes first (it keeps
    see-through parts), then the bitmap, then a copied picture file; a link is never fetched."""
    for fmt in _png_formats(mime):
        img = _from_png(bytes(mime.data(fmt)))
        if _big_enough(img):
            return PastedPicture(img, PASTED_NAME, "png")
    if mime.hasImage():
        img = _from_bitmap(mime)
        if _big_enough(img):
            return PastedPicture(img, PASTED_NAME, "bitmap")
    if mime.hasUrls():
        found = _from_files(mime)
        if found is not None:
            return found
    return LINK_HINT if _is_link(mime) else NOTHING_HINT
