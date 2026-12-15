"""The sticker library: pictures kept on disk between sessions, sorted into a few categories.

Files live in ``root/<category>/<name>.png``; the name shown in the app is the file name without ``.png``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .texturing import load_image, text_image

CATEGORIES = ("Logos", "Text", "Signs", "Patterns")
STARTERS_MARKER = ".starters_done"
_UNSAFE = re.compile(r'[\\/:*?"<>|]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def safe_name(name: str) -> str:
    """A file name Windows, macOS and Linux all accept: unsafe characters become ``_``."""
    s = _UNSAFE.sub("_", str(name)).strip().rstrip(". ")
    s = "".join(ch for ch in s if ord(ch) >= 32) or "sticker"
    return "_" + s if s.upper() in _RESERVED else s


def _rgba(image) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[2] == 3:
        img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=-1)
    return img


@dataclass
class LibraryItem:
    name: str
    category: str
    path: Path
    _image: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def image(self) -> np.ndarray:
        """The picture as RGBA, read from disk the first time it is needed. A file that cannot be read shows
        as a grey square instead of stopping the library."""
        if self._image is None:
            try:
                self._image = load_image(self.path)
            except Exception:  # noqa: BLE001 - a damaged or half-written file
                img = np.full((32, 32, 4), 160, np.uint8)
                img[..., 3] = 255
                self._image = img
        return self._image


class StickerLibrary:
    def __init__(self, root: Path):
        self.root = Path(root)

    # -- reading ---------------------------------------------------------------------------------------------
    def items(self, category: str | None = None, query: str = "") -> list[LibraryItem]:
        """Every sticker, in category order and then by name; optionally one category and/or a search text."""
        cats = CATEGORIES if category is None else (category,)
        q = query.strip().casefold()
        out = []
        for cat in cats:
            folder = self.root / cat
            if not folder.is_dir():
                continue
            files = sorted(folder.glob("*.png"), key=lambda p: (p.stem.casefold(), p.stem))
            out += [LibraryItem(p.stem, cat, p) for p in files if q in p.stem.casefold()]
        return out

    # -- changing ---------------------------------------------------------------------------------------------
    def _free_path(self, category: str, name: str, keep: Path | None = None) -> Path:
        if category not in CATEGORIES:
            raise ValueError(f"Unknown sticker category {category!r}")
        folder = self.root / category
        folder.mkdir(parents=True, exist_ok=True)
        base = safe_name(name)
        path, n = folder / f"{base}.png", 2
        while path.exists() and path != keep:
            path, n = folder / f"{base} ({n}).png", n + 1
        return path

    def add(self, name: str, image, category: str) -> LibraryItem:
        from PIL import Image

        path = self._free_path(category, name)
        img = _rgba(image)
        Image.fromarray(img, "RGBA").save(path)
        item = LibraryItem(path.stem, category, path)
        item._image = img
        return item

    def _relocate(self, item: LibraryItem, category: str, name: str) -> LibraryItem:
        path = self._free_path(category, name, keep=item.path)
        if path != item.path:
            item.path.replace(path)
        new = LibraryItem(path.stem, category, path)
        new._image = item._image
        return new

    def rename(self, item: LibraryItem, name: str) -> LibraryItem:
        return self._relocate(item, item.category, name)

    def move(self, item: LibraryItem, category: str) -> LibraryItem:
        return self._relocate(item, category, item.name)

    def remove(self, item: LibraryItem) -> None:
        item.path.unlink(missing_ok=True)

    # -- starters ---------------------------------------------------------------------------------------------
    def ensure_starters(self) -> int:
        """Put the starter stickers in the library the first time only, so ones the user deleted stay gone.
        Returns how many were made."""
        marker = self.root / STARTERS_MARKER
        if marker.exists():
            return 0
        made = 0
        for name, category, make in _STARTERS:
            if not (self.root / category / f"{safe_name(name)}.png").exists():
                self.add(name, make(), category)
                made += 1
        self.root.mkdir(parents=True, exist_ok=True)
        marker.write_text("The starter stickers were added once; delete this file to add them again.\n",
                          encoding="utf-8")
        return made


def _arrow_image(w: int = 256, h: int = 160) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (w, h), _rgb("#7F77DD") + (255,))
    d = ImageDraw.Draw(img)
    mid, shaft, head = h / 2, h * 0.14, w * 0.62
    d.polygon([(w * 0.12, mid - shaft), (head, mid - shaft), (head, h * 0.18), (w * 0.9, mid),
               (head, h * 0.82), (head, mid + shaft), (w * 0.12, mid + shaft)], fill=(255, 255, 255, 255))
    return np.asarray(img).copy()


def _stripes_image(size: int = 256, period: int = 48) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    blue = ((xx + yy) % period) < period // 2
    img = np.full((size, size, 4), 255, np.uint8)
    img[blue, :3] = _rgb("#378ADD")
    return img


_WHITE = (255, 255, 255)
_STARTERS = (
    ("OPEN", "Signs", lambda: text_image("OPEN", color=_WHITE, background=_rgb("#D4537E"))),
    ("SALE", "Signs", lambda: text_image("SALE", color=_WHITE, background=_rgb("#EF9F27"))),
    ("WELCOME", "Text", lambda: text_image("WELCOME", color=_WHITE)),
    ("PostTerra", "Logos", lambda: text_image("PostTerra", color=_WHITE, background=_rgb("#E24B4A"))),
    ("Arrow", "Signs", _arrow_image),
    ("Stripes", "Patterns", _stripes_image),
)
