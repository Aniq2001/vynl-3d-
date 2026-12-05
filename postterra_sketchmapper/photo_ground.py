"""Your own aerial or drone photo under the design.

A photo with a world file next to it (a.jpg + a.jgw, a.png + a.pgw, a.tif + a.tfw, or a.wld for any of them) goes in
exactly where the file says: the six numbers A D B E C F give each pixel centre's real-world place as
X = A·col + B·row + C, Y = D·col + E·row + F. A photo without one is laid under the design for the user to line up.

The photo becomes a flat model on the ground (two triangles), so it is saved in the project and moved, turned,
scaled, layered and locked like any model. No Qt here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .loaders import MeshPart

WORLD_EXTS = {".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw", ".tif": ".tfw", ".tiff": ".tfw"}
PHOTO_FILTER = "Photos (*.jpg *.jpeg *.png *.tif *.tiff)"
MAX_SIDE = 4096  # pixels: bigger photos are scaled down to this (graphics cards and memory)


def read_world_file(image_path) -> tuple[float, ...] | None:
    """The world file's six numbers (A, D, B, E, C, F) for *image_path*, or None when there is no usable one."""
    path = Path(image_path)
    sides = [WORLD_EXTS[path.suffix.lower()]] if path.suffix.lower() in WORLD_EXTS else []
    for side in sides + [".wld"]:
        wf = path.with_suffix(side)
        if not wf.is_file():
            continue
        try:
            numbers = [float(v) for v in wf.read_text(encoding="utf-8", errors="replace").split()[:6]]
        except (OSError, ValueError):
            continue
        if len(numbers) == 6 and all(np.isfinite(numbers)) and (numbers[0] * numbers[3] - numbers[1] * numbers[2]):
            return tuple(numbers)
    return None


def world_corners(wf, width: int, height: int) -> np.ndarray:
    """The photo's outer corners in real-world X, Y: upper left, upper right, lower right, lower left (the pixels'
    outer edges, half a pixel beyond the corner pixels' centres)."""
    a, d, b, e, c, f = (float(v) for v in wf)
    cols = np.array([-0.5, width - 0.5, width - 0.5, -0.5])
    rows = np.array([-0.5, -0.5, height - 0.5, height - 0.5])
    return np.column_stack([a * cols + b * rows + c, d * cols + e * rows + f])


def ground_part(image: np.ndarray, corners_local) -> MeshPart:
    """Two triangles lying flat (z = 0) on *corners_local* (UL, UR, LR, LL), facing up, showing *image*."""
    c = np.asarray(corners_local, float)[:, :2]
    v = np.column_stack([c, np.zeros(4)])
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    faces = np.array([[0, 3, 2], [0, 2, 1]], np.int64)
    ab, ac = v[3] - v[0], v[2] - v[0]
    if ab[0] * ac[1] - ab[1] * ac[0] < 0:  # a mirrored world file: keep the face looking up
        faces = faces[:, ::-1].copy()
    return MeshPart(vertices=v, faces=faces, uv=uv, image=image, name="photo")


def load_photo(path) -> np.ndarray:
    """The photo as an (H, W, 3) uint8 array, scaled down to MAX_SIDE pixels at most."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # aerial photos are big on purpose
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > MAX_SIDE:
            k = MAX_SIDE / max(im.size)
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        return np.asarray(im).copy()
