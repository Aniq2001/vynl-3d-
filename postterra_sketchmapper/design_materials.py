"""Real textures for the design library's models, painting a model's parts, and copying a real texture.

* **Real textures**: every colour a design uses is a kind of surface (timber, glass, metal, paint, concrete, stone,
  plaster, leaves, soil). `textured(parts)` gives each part a picture of that surface in the part's own colour,
  tiled in metres over its faces, so a door is timber, its glass reflects the sky and its frame is brushed metal.
* **Paint Bucket on a part**: `paint_part()` gives one part of a model (a door's leaf, its frame, the glass of a
  window, the slab of a balcony ...) a picture, tiled in metres, or fitted to the part (a photo of a real door), or
  a plain colour. One copy, or every copy of the same component (Shift+click).
* **Copy a real texture** (Sample Paint, Alt+click): `copy_texture()` takes the real picture under the click from a
  textured surface (a scan, a GLB / GDB / OBJ model with photo textures): a square piece of the surface, flattened
  and seen straight on. `sticker_at()` / `sticker_picture()` take it from a photo on a wall (Facade from photos):
  a detail photo (a real door or window) whole, else a piece of the wall photo round the click.

Parts are never changed in place: copies share them (and undo keeps the old ones), so painting makes new ones.
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np

from . import design_sarawak as sw
from . import designs as ds

COPY_SIZE = 2.0  # metres: the square piece of a real surface that Sample Paint copies (a facade's pattern)
COPY_PIXELS = (48, 512)  # its picture is this many pixels across at least / at most

# the kind of surface of each design colour (colours not here stay plain: lights, a car's paint, awning stripes)
ROLE = {
    ds.WOOD: "timber", ds.WOOD_DARK: "timber", (120, 92, 40): "timber",
    ds.GLASS: "glass",
    ds.ALU: "metal", ds.STEEL: "metal", ds.BRASS: "metal", ds.DARK: "metal", ds.RAIL: "metal",
    (198, 202, 208): "metal", (150, 154, 160): "metal", (128, 132, 138): "metal",
    ds.WHITE_FRAME: "paint", (228, 228, 222): "paint", (216, 216, 210): "paint", (238, 236, 228): "paint",
    ds.CONCRETE: "concrete", ds.STONE: "stone", ds.PLASTER: "plaster",
    ds.LEAF: "leaves", ds.LEAF_LIGHT: "leaves", ds.LEAF_DARK: "leaves", (70, 128, 56): "leaves",
    ds.SOIL: "soil", ds.LEAD: "metal", ds.STAINED_GLASS: "stained",
    **sw.ROLES,  # the Sarawak materials: belian, atap thatch, bamboo, granite, gold leaf ...
}
NAMES = {"timber": "Timber", "glass": "Glass", "metal": "Brushed metal", "paint": "Painted", "concrete": "Concrete",
         "stone": "Stone", "plaster": "Plaster", "leaves": "Leaves", "soil": "Soil",
         "stained": "Stained glass", "belian": "Belian ironwood", "thatch": "Atap thatch", "bamboo": "Bamboo",
         "gold": "Gold leaf", "copper": "Copper", "lacquer": "Red lacquer", "glazed": "Glazed tiles",
         "granite": "Granite", "terracotta": "Terracotta", "iron": "Cast iron", "bark": "Tree bark",
         "rattan": "Rattan", "standing_seam": "Standing-seam metal", "galvanized": "Galvanized steel"}
TILE = {"timber": (0.5, 1.0), "glass": (1.2, 1.8), "metal": (0.6, 0.6), "paint": (1.0, 1.0),
        "concrete": (2.0, 2.0), "stone": (1.0, 1.0), "plaster": (2.0, 2.0), "leaves": (0.8, 0.8), "soil": (0.6, 0.6),
        "stained": (0.8, 0.8), "belian": (0.4, 1.2), "thatch": (1.2, 1.2), "bamboo": (0.3, 0.8),
        "gold": (0.8, 0.8), "copper": (1.0, 1.0), "lacquer": (1.0, 1.0), "glazed": (1.2, 1.2),
        "granite": (0.6, 0.6), "terracotta": (1.0, 1.0), "iron": (0.6, 0.6), "bark": (0.8, 1.2),
        "rattan": (0.4, 0.4), "standing_seam": (0.55, 1.5), "galvanized": (0.4, 0.8)}

_PATTERNS: dict = {}
_IMAGES: dict = {}  # (role, colour) -> picture; shared, so a project saves each picture once
_MADE: dict = {}  # id(picture) -> (picture, name, tile) for the pictures made here (Sample Paint takes them back)


def _smooth(rng, size: int, cells: int) -> np.ndarray:
    """Soft noise (mean 0, sd ~1) that tiles: *cells* blobs across."""
    from scipy.ndimage import zoom

    z = zoom(rng.normal(0, 1, (cells, cells)), size / cells, order=3, mode="grid-wrap", grid_mode=True)
    z = z[:size, :size]
    return (z - z.mean()) / (z.std() + 1e-9)


STAINED_TINTS = ((ds.STAINED_GLASS, 0.55), ((150, 40, 50), 0.2), ((200, 160, 50), 0.1), ((60, 120, 70), 0.15))
LEAD_LINE = 25  # the lead between the pieces (0-255)


def _stained_glass(rng, s: int, pieces: int = 64, line: float = 2.2) -> np.ndarray:
    """(s, s, 3) tints over ds.STAINED_GLASS that tile: *pieces* irregular pieces of glass (mostly blue, some ruby,
    gold and green, each a little lighter or darker) with lead lines *line* pixels wide between them."""
    seeds = rng.random((pieces, 2)) * s
    y, x = np.mgrid[0:s, 0:s]
    d = np.empty((pieces, s, s), np.float32)
    for k, (sx, sy) in enumerate(seeds):  # distance to each piece's seed, wrapping round the tile
        dx = np.abs(x - sx)
        dy = np.abs(y - sy)
        d[k] = np.hypot(np.minimum(dx, s - dx), np.minimum(dy, s - dy))
    order = np.argsort(d, axis=0)[:2]
    near = np.take_along_axis(d, order, axis=0)
    colours, weights = zip(*STAINED_TINTS)
    tint = np.asarray(colours, np.float32)[rng.choice(len(colours), pieces, p=weights)]
    tint *= rng.uniform(0.9, 1.1, (pieces, 1)).astype(np.float32)
    img = tint[order[0]]
    img[(near[1] - near[0]) < line] = LEAD_LINE
    return np.ascontiguousarray(img / np.asarray(ds.STAINED_GLASS, np.float32), np.float32)


def _aniso(rng, size: int, cx: int, cy: int) -> np.ndarray:
    """Soft noise that tiles, *cx* blobs across and *cy* down (long streaks when cy is small)."""
    from scipy.ndimage import zoom

    z = zoom(rng.normal(0, 1, (cy, cx)), (size / cy, size / cx), order=3, mode="grid-wrap", grid_mode=True)
    z = z[:size, :size]
    return (z - z.mean()) / (z.std() + 1e-9)


def _tint(base, colour) -> np.ndarray:
    """Per-channel factors that turn *base* (a material's own colour) into *colour*."""
    return np.asarray(colour, np.float32) / np.maximum(np.asarray(base, np.float32), 1.0)


def _mix(p, base, colour, amount) -> np.ndarray:
    """(s, s, 3): brightness *p* (s, s) over *base*, blended towards *colour* by *amount* (s, s) in 0..1."""
    a = np.clip(amount, 0.0, 1.0)[..., None]
    return p[..., None] * ((1.0 - a) + a * _tint(base, colour))


def _sarawak_pattern(role: str, rng, s: int):
    """The detailed pictures of the Sarawak materials, (s, s, 1) or (s, s, 3) around 1.0, all tiling."""
    y, x = np.mgrid[0:s, 0:s] / s
    tau = 2 * math.pi
    if role == "belian":  # dense straight ironwood grain, silver-grey weathered streaks, a few fine checks
        warp = _aniso(rng, s, 6, 2) * 0.01
        grain = np.sin((x + warp) * tau * 48) * 0.5 + np.sin((x + warp * 2) * tau * 131) * 0.3
        p = 1.0 + 0.08 * grain + 0.06 * _aniso(rng, s, 24, 3) + rng.normal(0, 0.02, (s, s))
        checks = (np.abs(np.sin((x + warp) * tau * 7)) < 0.012) & (_aniso(rng, s, 4, 8) > 0.6)
        p = np.where(checks, p * 0.55, p)
        return _mix(p, sw.BELIAN, (104, 96, 86), 0.35 * np.clip(_aniso(rng, s, 10, 2) * 0.5 + 0.2, 0, 1))
    if role == "thatch":  # rows of folded palm leaves: fibres down each row, a dark shadow where rows overlap
        rows = 8
        edge = 0.08 * _aniso(rng, s, 64, 1)  # each row's lower edge is ragged
        f = (y * rows + edge) % 1.0
        shade = 0.72 + 0.42 * np.sqrt(f)
        fibres = 0.05 * np.sin(x * tau * 96 + 3 * np.floor(y * rows + edge)) + 0.06 * _aniso(rng, s, 128, 8)
        p = shade + fibres + rng.normal(0, 0.03, (s, s))
        return _mix(p, sw.ATAP, (118, 104, 70), np.clip(0.4 + 0.5 * _smooth(rng, s, 6), 0, 1))
    if role == "bamboo":  # fibres along the culm, two node rings, a soft sheen across
        f = (y * 2) % 1.0
        ring = np.exp(-((f - 0.5) / 0.018) ** 2)
        lip = np.exp(-((f - 0.53) / 0.01) ** 2)
        p = (1.0 + 0.04 * np.sin(x * tau * 90) + 0.05 * _aniso(rng, s, 64, 2) + 0.07 * np.cos(x * tau)
             - 0.38 * ring + 0.12 * lip + rng.normal(0, 0.012, (s, s)))
        return _mix(p, sw.BAMBOO, (150, 150, 80), np.clip(0.25 + 0.4 * _smooth(rng, s, 4), 0, 1))
    if role in ("gold", "copper"):  # beaten leaf / sheet: soft dents, brushed lines, dark or green patina
        p = 1.0 + 0.09 * _smooth(rng, s, 10) + 0.04 * _aniso(rng, s, 128, 2) + rng.normal(0, 0.015, (s, s))
        patina = np.clip(_smooth(rng, s, 14) - 1.0, 0, 1)
        if role == "gold":
            return _mix(p, sw.GOLD, (170, 130, 50), patina * 0.45)  # only a faint tarnish
        return _mix(p, sw.COPPER, (90, 150, 120), patina * 1.4)
    if role == "lacquer":  # deep glossy red, faint brush marks, worn lighter at the edges of wear
        p = 1.0 + 0.04 * _smooth(rng, s, 4) + 0.025 * _aniso(rng, s, 96, 3) + rng.normal(0, 0.008, (s, s))
        return _mix(p, sw.LACQUER_RED, (150, 44, 34), 0.35 * np.clip(_smooth(rng, s, 12) - 1.2, 0, 1))
    if role == "glazed":  # courses of curved roof tiles: a shine along each tile, dark joints, some glaze darker
        rows, cols = 6, 8
        fx, fy = (x * cols + 0.5 * (np.floor(y * rows) % 2)) % 1.0, (y * rows) % 1.0
        tile = np.floor(x * cols + 0.5 * (np.floor(y * rows) % 2)) + 13 * np.floor(y * rows)
        own = np.random.default_rng(5).normal(0, 0.06, 256)[(tile.astype(int)) % 256]
        p = 0.92 + 0.22 * np.cos((fx - 0.5) * math.pi) ** 2 - 0.35 * (fy > 0.9) - 0.25 * (np.abs(fx - 0.5) > 0.47)
        return (p + own + rng.normal(0, 0.012, (s, s)))[..., None]
    if role == "granite":  # grey grains with black mica, white quartz and pink feldspar
        from scipy.ndimage import zoom

        g = zoom(rng.random((128, 128)), s / 128, order=0, mode="grid-wrap", grid_mode=True)[:s, :s]
        p = 1.0 + 0.05 * _smooth(rng, s, 8) + rng.normal(0, 0.03, (s, s))
        p = np.where(g > 0.86, 0.45, np.where(g < 0.1, 1.3, p))
        return _mix(p, sw.GRANITE, (176, 140, 132), ((g > 0.45) & (g < 0.55)).astype(np.float32))
    if role == "terracotta":  # fired clay: mottled, darker scorch marks
        p = 1.0 + 0.07 * _smooth(rng, s, 8) + 0.04 * _smooth(rng, s, 40) + rng.normal(0, 0.03, (s, s))
        return _mix(p, sw.TERRACOTTA, (120, 60, 40), np.clip(_smooth(rng, s, 10) - 1.1, 0, 1))
    if role == "iron":  # dark painted cast iron with spots of rust
        p = 1.0 + 0.06 * _smooth(rng, s, 12) + rng.normal(0, 0.03, (s, s))
        return _mix(p, sw.CAST_IRON, (110, 62, 36), np.clip(_smooth(rng, s, 20) - 1.4, 0, 1) * 1.5)
    if role == "bark":  # rough ridges running up the sheet, deep dark furrows
        ridge = np.abs(np.sin((x + 0.02 * _aniso(rng, s, 8, 2)) * tau * 18))
        p = 0.78 + 0.32 * ridge ** 0.6 + 0.08 * _aniso(rng, s, 64, 6) + rng.normal(0, 0.04, (s, s))
        return p[..., None]
    if role == "rattan":  # split rattan woven over and under: each strand bright in the middle, dark where it dips
        n = 12
        u, v = x * n, y * n
        over = ((np.floor(u) + np.floor(v)) % 2) == 0
        along = np.where(over, np.sin((v % 1.0) * math.pi), np.sin((u % 1.0) * math.pi))
        p = 0.72 + 0.4 * along + 0.04 * _aniso(rng, s, 128, 128) + rng.normal(0, 0.02, (s, s))
        return p[..., None]
    if role == "standing_seam":  # matte black architectural metal sheets with subtle seam shadow and fine finish
        fx = (x * 4) % 1.0
        seam = np.exp(-((fx - 0.04) / 0.015) ** 2)
        lip = np.exp(-((fx - 0.065) / 0.01) ** 2)
        pan = 0.04 * np.sin(fx * math.pi)
        p = 0.99 + pan - 0.24 * seam + 0.14 * lip + 0.03 * _aniso(rng, s, 32, 3) + rng.normal(0, 0.015, (s, s))
        return p[..., None]
    if role == "galvanized":  # bright zinc-coated steel with crystalline spangle facets and roll-forming sheen
        from scipy.ndimage import zoom

        g = 128
        seeds = rng.random((56, 2)) * g
        gy, gx = np.mgrid[0:g, 0:g]
        d = np.empty((len(seeds), g, g), np.float32)
        for k, (sx, sy) in enumerate(seeds):
            dx = np.abs(gx - sx)
            dy = np.abs(gy - sy)
            d[k] = np.hypot(np.minimum(dx, g - dx), np.minimum(dy, g - dy))
        cell = np.argmin(d, axis=0)
        shades = rng.uniform(0.9, 1.1, len(seeds)).astype(np.float32)[cell]
        spangle = zoom(shades, s / g, order=0, mode="grid-wrap", grid_mode=True)[:s, :s]
        p = spangle + 0.035 * _aniso(rng, s, 96, 2) + 0.02 * _smooth(rng, s, 8) + rng.normal(0, 0.012, (s, s))
        return p[..., None]
    return None


def pattern(role: str) -> np.ndarray:
    """A tiling brightness pattern (H, W, 1) around 1.0 for a kind of surface (image row 0 is the top)."""
    if role in _PATTERNS:
        return _PATTERNS[role]
    rng = np.random.default_rng(17)
    big = _sarawak_pattern(role, rng, 512)  # the Sarawak materials, in more detail
    if big is not None:
        out = np.ascontiguousarray(big if big.ndim == 3 else big[..., None], np.float32)
        _PATTERNS[role] = out
        return out
    s = 256
    y, x = np.mgrid[0:s, 0:s] / s
    if role == "timber":  # grain running up the part, with knots of darker wood
        warp = _smooth(rng, s, 4) * 0.035
        grain = np.sin((x + warp) * 2 * math.pi * 14) * 0.5 + np.sin((x + warp * 1.7) * 2 * math.pi * 37) * 0.25
        p = 1.0 + 0.07 * grain + 0.05 * _smooth(rng, s, 8) + rng.normal(0, 0.015, (s, s))
    elif role == "glass":  # the sky reflected: light at the top, darker below, two soft streaks of light
        t = (x + 0.5 * y) % 1.0
        streak = np.exp(-((t - 0.35) / 0.06) ** 2) + 0.6 * np.exp(-((t - 0.52) / 0.03) ** 2)
        p = 1.22 - 0.45 * y + 0.16 * streak + 0.02 * _smooth(rng, s, 4)
    elif role == "metal":  # brushed along the part
        p = 1.0 + 0.045 * rng.normal(0, 1, (s, 1)).repeat(s, axis=1) + 0.02 * rng.normal(0, 1, (s, s)) \
            + 0.03 * _smooth(rng, s, 4)
    elif role == "paint":
        p = 1.0 + 0.015 * _smooth(rng, s, 16) + rng.normal(0, 0.008, (s, s))
    elif role == "concrete":
        p = 1.0 + 0.05 * _smooth(rng, s, 6) + 0.03 * _smooth(rng, s, 32) + rng.normal(0, 0.025, (s, s))
        holes = rng.random((s, s)) > 0.996
        p = np.where(holes, p * 0.82, p)
    elif role == "stone":
        p = 1.0 + 0.04 * _smooth(rng, s, 8) + rng.normal(0, 0.05, (s, s))
        p = np.where(rng.random((s, s)) > 0.985, p * 0.8, p)
    elif role == "plaster":
        p = 1.0 + 0.03 * _smooth(rng, s, 6) + 0.02 * _smooth(rng, s, 40) + rng.normal(0, 0.01, (s, s))
    elif role == "leaves":  # clumps of leaves in light and shade
        p = 1.0 + 0.16 * _smooth(rng, s, 12) + 0.12 * _smooth(rng, s, 40) + rng.normal(0, 0.05, (s, s))
    elif role == "soil":
        p = 1.0 + 0.08 * _smooth(rng, s, 10) + rng.normal(0, 0.09, (s, s))
    elif role == "stained":  # pieces of coloured glass between lead lines: per-channel, over ds.STAINED_GLASS
        out = _stained_glass(rng, s)
        _PATTERNS[role] = out
        return out
    else:
        raise ValueError(f"No pattern for {role!r}")
    out = np.ascontiguousarray(p[..., None], np.float32)
    _PATTERNS[role] = out
    return out


def material(role: str, colour) -> tuple:
    """(picture RGB uint8, name, (tile width m, tile height m)) of a kind of surface in *colour*."""
    colour = tuple(int(c) for c in colour[:3])
    key = (role, colour)
    img = _IMAGES.get(key)
    if img is None:
        img = np.clip(np.asarray(colour, np.float32) * pattern(role), 0, 255).astype(np.uint8)
        img.setflags(write=False)
        _IMAGES[key] = img
        _MADE[id(img)] = (img, NAMES[role], TILE[role])
    return img, NAMES[role], TILE[role]


def made_here(image):
    """(name, tile) when *image* is one of this module's material pictures, else None."""
    hit = _MADE.get(id(image))
    return None if hit is None or hit[0] is not image else (hit[1], hit[2])


# =========================================================================== texture coordinates
def _exploded(part):
    V = np.asarray(part.vertices, float)
    F = np.asarray(part.faces, np.int64)
    return V[F].reshape(-1, 3), np.arange(len(F) * 3, dtype=np.int64).reshape(-1, 3)


def tiled_uv(vertices, faces, tile_w: float, tile_h: float):
    """(V, F, uv) with every face mapped flat in metres / tile: walls by (along, up), flat faces by plan x, y."""
    from .texturing import box_uv

    return box_uv(vertices, faces, max(float(tile_w), 1e-3), max(float(tile_h), 1e-3))


def fitted_uv(vertices, faces):
    """(V, F, uv): one picture stretched over the part, seen from its front (-y, the side you look at for doors
    and windows), from its sides along y, from above in plan."""
    from .texturing import face_normals

    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    lo, hi = V.min(axis=0), V.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    n = face_normals(V, F)
    P = V[F].reshape(-1, 3)
    rel = (P - lo) / span
    ax = np.repeat(np.argmax(np.abs(n), axis=1), 3)
    uv = np.column_stack([rel[:, 0], rel[:, 2]])  # front and back
    side = ax == 0
    uv[side] = np.column_stack([rel[side, 1], rel[side, 2]])
    flat = ax == 2
    uv[flat] = np.column_stack([rel[flat, 0], rel[flat, 1]])
    return P, np.arange(len(P), dtype=np.int64).reshape(-1, 3), uv


def picture_size(part):
    """(width, height) in metres, in the part's own axes, of the picture on model part *part* when it lies as the Paint
    Bucket lays one (tiled_uv), also in a model that was turned, mirrored, merged or made from a building since: there
    it starts elsewhere, and on flat faces it can be turned. None when it was placed by hand or fitted to the faces, or
    when that cannot be told."""
    from .texturing import face_normals

    V, F = np.asarray(part.vertices, float), np.asarray(part.faces, np.int64)
    if part.uv is None or not len(F):
        return None
    uv, metres = np.asarray(part.uv, float)[F], tiled_uv(V, F, 1.0, 1.0)[2].reshape(-1, 3, 2)
    if np.allclose([uv.min(axis=(0, 1)), uv.max(axis=(0, 1))], [(0, 0), (1, 1)], atol=1e-6):
        return None  # one whole picture on it (fitted_uv)
    n, area = face_normals(V, F), np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    wall = np.abs(n[:, 2]) < 0.5  # as box_uv
    area[np.abs(np.abs(n[:, 2]) - 0.5) < 0.01] *= 1e-6  # a wall or a roof by a hair: the other faces say it
    side, side_uv = metres - np.roll(metres, 1, axis=1), uv - np.roll(uv, 1, axis=1)  # the triangles' sides
    most = np.abs(side_uv).max(axis=(0, 1))
    if not ((most > 0) & (most < np.inf)).all():
        return None
    # the size that makes the sides as long in the picture as on the face
    rows = (side_uv / most) ** 2 * area[:, None, None]
    squares = np.linalg.lstsq(rows.reshape(-1, 2), ((side ** 2).sum(axis=2) * area[:, None]).ravel(), rcond=None)[0]
    if not (squares > 0).all():
        return None
    size = np.sqrt(squares) / most
    side_uv *= size
    off = np.abs(np.linalg.norm(side_uv, axis=2) - np.linalg.norm(side, axis=2))
    off[wall] = np.maximum(off, np.abs(np.abs(side_uv[..., 1]) - np.abs(side[..., 1])))[wall]  # upright there
    longest = np.linalg.norm(side, axis=2).max(axis=1)[:, None]
    slack = np.minimum(0.001, 0.05 * longest)  # a compact file rounds the points
    right = (off <= slack + 3e-4 * longest).all(axis=1)
    one_way = max(np.linalg.eigvalsh((n * area[:, None]).T @ n)[-1], area[~wall].sum()) > 0.9 * area.sum()
    if part.orig is not None and one_way:
        # laid from one side, as Texture > Position does it too: it must start where the paint starts, or where the
        # picture did that the part had of its own
        start, was = np.abs(uv * size - metres).max(axis=2), picture_size(part.orig)
        own = np.asarray(part.orig.uv, float)[np.asarray(part.orig.faces)] * was if was is not None else None
        if own is not None and own.shape == uv.shape:
            start = np.minimum(start, np.abs(uv * size - own).max(axis=2))
        near = slack + 3e-4 * np.abs(metres).max(axis=2)
        starts = (start <= near).all(axis=1)
        if area[right & starts].sum() <= 0.95 * area.sum():
            starts = _within_the_first(uv * size, metres, n, n[np.argmax(area)], part.orig, near)
        right &= starts
    return tuple(float(v) for v in size) if area[right].sum() > 0.95 * area.sum() else None


def _within_the_first(at, metres, n, way, first, near) -> np.ndarray:
    """Which triangles (normals *n*, most of them *way*; new paint would lie at *metres* on their points) have a
    picture, *at* in metres, that lies on them as it did on *first*, the face they were cut out of or that was made
    thick since (its picture shows on the back too, as seen through it)? Their points start elsewhere since then, all
    by the same way, and put back they are within that face."""
    from .texturing import face_normals

    V, F = np.asarray(first.vertices, float), np.asarray(first.faces, np.int64)
    there, n0, out = tiled_uv(V, F, 1.0, 1.0)[2].reshape(-1, 3, 2), face_normals(V, F), np.zeros(len(n), bool)
    for u in (way, -way):
        mine, on, lies = n @ u > 0.999, n0 @ u > 0.999, metres
        if not on.any():  # the back: along an upright face it runs the other way
            on, lies = n0 @ u < -0.999, metres * ((-1.0, 1.0) if abs(u[2]) < 0.5 else (1.0, 1.0))
        if mine.any() and on.any():
            slack, moved = 2.0 * near[mine].max(), at[mine] - lies[mine]
            lo, hi = there[on].min(axis=(0, 1)) - slack, there[on].max(axis=(0, 1)) + slack
            out[mine] = np.ptp(moved, axis=(0, 1)).max() <= slack and bool(((at[mine] >= lo) & (at[mine] <= hi)).all())
    return out


def remembered(new, old):
    """*new*, a repaint of model part *old*, remembering how the part looked before it was first painted (its
    texture from the file), so No texture can bring that back (unpainted)."""
    if new is old:
        return new
    return replace(new, orig=old.orig if getattr(old, "orig", None) is not None else old)


def bare_mesh(model) -> tuple:
    """(V, F) of *model* in world coordinates, its painted parts with their points as they were before the paint: a
    picture can put points there twice, which would show as open edges."""
    parts = [p.orig if getattr(p, "orig", None) is not None and _same_triangles(p, p.orig) else p for p in model.parts]
    if any(a is not b for a, b in zip(parts, model.parts)):
        model = copy.copy(model)
        model.parts = parts
    return model.world_mesh()


def _same_triangles(a, b) -> bool:
    """Do parts *a* and *b* have the same triangles (each in its place, corners in any order)?"""
    Fa, Fb = np.asarray(a.faces), np.asarray(b.faces)
    if Fa.shape != Fb.shape:
        return False
    if not len(Fa):
        return True
    keys = []
    for p, F in ((a, Fa), (b, Fb)):
        T = np.asarray(p.vertices, float)[F]
        c = np.round(T * 1e4).astype(np.int64)
        order = np.lexsort((c[:, :, 2], c[:, :, 1], c[:, :, 0]), axis=-1)
        k = np.take_along_axis(c, order[:, :, None], axis=1).reshape(len(F), 9)
        keys.append(k[np.lexsort(k.T[::-1])])
    return bool(np.all(np.abs(keys[0] - keys[1]) <= 1))


def unpainted(part, colour=None):
    """Model part *part* as it looked before it was first painted (its own texture from the file); the part itself
    when it was never painted. A part whose shape was changed since it was painted cannot take its old picture back:
    it takes its own colour (else *colour*) plain."""
    o = getattr(part, "orig", None)
    if o is None:
        return part
    if _same_triangles(part, o):
        return o
    if o.color is not None:  # its own colour (a textured part's colour is its picture's)
        colour = o.color
    rgb = tuple(int(c) for c in (colour if colour is not None else (200, 200, 200))[:3])
    return replace(part, uv=None, image=None, color=rgb, orig=None)


def painted(part, image=None, tile=None, colour=None, fit: bool = False, *, remember: bool = False):
    """A new MeshPart: *part* with *image* (tiled at *tile* metres, or fitted to it), or plain *colour*. *remember*
    (the user's paint): it keeps how *part* looked before it was first painted (remembered), for No texture."""
    new = _painted(part, image, tile, colour, fit)
    return remembered(new, part) if remember else new


def _painted(part, image=None, tile=None, colour=None, fit: bool = False):
    if image is None:
        rgb = tuple(int(c) for c in (colour if colour is not None else part.color or (200, 200, 200))[:3])
        return replace(part, uv=None, image=None, color=rgb)
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if fit:
        V, F, uv = fitted_uv(part.vertices, part.faces)
    else:
        tw, th = tile if tile is not None else (1.0, 1.0)
        V, F, uv = tiled_uv(part.vertices, part.faces, tw, th)
    mean = tuple(int(c) for c in img[..., :3].reshape(-1, 3).mean(axis=0))
    return replace(part, vertices=V, faces=F, uv=uv, image=img, color=mean)


def textured(parts) -> list:
    """The parts of a design model with real textures for the colours that have a kind of surface."""
    out = []
    for p in parts:
        role = ROLE.get(tuple(p.color) if p.color is not None else None)
        if role is None or p.image is not None:
            out.append(p)
            continue
        img, _name, tile = material(role, p.color)
        V, F, uv = tiled_uv(p.vertices, p.faces, *tile)
        out.append(replace(p, vertices=V, faces=F, uv=uv, image=img))
    return out


def plain_colour(image):
    """The colour of a picture that is one colour all over (a colour 'material'), else None."""
    img = np.asarray(image)
    if img.ndim < 2 or not img.size:
        return None
    px = img[..., :3].reshape(-1, 3)
    return tuple(int(c) for c in px[0]) if np.all(px == px[0]) else None


# =========================================================================== painting a model's part
def _parts_key(m) -> tuple:
    return tuple(id(p) for p in m.parts)


def _part_boxes(m) -> np.ndarray:
    """Each part's own box (lo, hi): the same before and after painting (a picture adds seams, not shape)."""
    return np.array([[p.vertices.min(axis=0), p.vertices.max(axis=0)] if len(p.vertices) else np.zeros((2, 3))
                     for p in m.parts], float)


def copies_of(prj, mid: int) -> list:
    """The copies of model *mid*, *mid* first: the models drawn from the same parts (copies of the same
    component), and the copies of the same design at the same sizes that were painted on their own."""
    m = prj.model(int(mid))
    if m is None:
        return []
    key = _parts_key(m)
    out = [m] + [o for o in prj.models if o is not m and _parts_key(o) == key]
    source = str(m.source or "")
    if source.startswith("design:"):
        boxes = _part_boxes(m)
        seen = {o.id for o in out}
        presets = _presets_by_model(prj)
        mine = presets.get(m.id, "")
        out += [o for o in prj.models if o.id not in seen and str(o.source or "") == source
                and presets.get(o.id, "") == mine  # a community preset's copies are not the user's own
                and len(o.parts) == len(m.parts) and np.allclose(_part_boxes(o), boxes, atol=1e-6)]
    return out


def _presets_by_model(prj) -> dict:
    """{model id: community preset id} for the models whose component came from a preset (designs.DesignVariant,
    preset_use.add_definitions)."""
    _ob, om = prj._owner_maps()
    groups = {g.id: g for g in prj.groups}
    out = {}
    for mid, gid in om.items():
        g = groups.get(gid)
        cd = prj.definition(g.definition) if g is not None and g.definition else None
        if cd is not None and cd.attributes.get("preset"):
            out[mid] = str(cd.attributes["preset"])
    return out


def paint_part(prj, mid: int, index: int, image=None, tile=None, colour=None, fit: bool = False,
               every_copy: bool = False, restore: bool = False) -> int:
    """Give part *index* of model *mid* the picture *image* (tiled at *tile* metres, or fitted to the part), or a
    plain *colour* (one undo step). *every_copy*: on every copy (copies_of), each keeping its other parts' paint,
    and on the component itself, so copies placed later have it too. A model painted all over in one colour keeps
    that colour on its other parts. Returns how many models changed."""
    m = prj.model(int(mid))
    if m is None:
        raise ValueError(f"There is no model #{mid}.")
    if not 0 <= int(index) < len(m.parts):
        raise ValueError(f"Model #{mid} has no part {index}.")
    if int(mid) in prj.locked_items()[1]:
        raise ValueError(f"Model #{mid} is on a locked layer.")
    if image is not None:
        flat = plain_colour(image)
        if flat is not None:  # a colour material: no picture needed
            image, colour = None, flat
    index = int(index)
    targets = copies_of(prj, mid) if every_copy else [m]
    locked = prj.locked_items()[1]
    targets = [t for t in targets if t.id not in locked]
    old_keys = {_parts_key(t) for t in targets}
    new_part = (unpainted(m.parts[index], colour) if restore
                else painted(m.parts[index], image, tile, colour, fit, remember=True))
    prj.checkpoint()
    lists = {}  # copies with the same parts and paint colour keep sharing their new parts

    def new_parts(parts, color):
        key = (tuple(id(p) for p in parts), color)
        if key not in lists:
            base = list(parts) if color is None else [painted(p, colour=color, remember=True) for p in parts]
            base[index] = new_part
            lists[key] = base
        return lists[key]

    for t in targets:
        t.parts = list(new_parts(t.parts, t.color))
        t.color = None
        t._bounds_cache = None
    if every_copy:
        _paint_definitions(prj, old_keys, new_parts)
    return len(targets)


def paint_models(prj, mids, image=None, tile=None, colour=None, fit: bool = False, checkpoint: bool = True) -> int:
    """Every part of models *mids* takes the picture *image* (tiled at *tile* metres, or fitted) or a plain
    *colour*: a group painted with the Paint Bucket. One undo step (*checkpoint* False: part of the caller's).
    Models on locked layers are left. Returns how many models changed."""
    locked = prj.locked_items()[1]
    models = [m for m in (prj.model(int(i)) for i in mids) if m is not None and m.id not in locked]
    if image is not None:
        flat = plain_colour(image)
        if flat is not None:
            image, colour = None, flat
    if checkpoint:
        prj.checkpoint()
    done = {}  # copies drawn from the same parts keep sharing them
    for m in models:
        key = _parts_key(m)
        if key not in done:
            done[key] = [painted(p, image, tile, colour, fit, remember=True) for p in m.parts]
        m.parts = list(done[key])
        m.color = None
        m._bounds_cache = None
    return len(models)


def _paint_definitions(prj, old_keys, new_parts):
    """Components whose content holds a model with one of the old parts lists get the new ones (new content: undo
    keeps the old)."""
    from .groups import content_signature
    from .project import ModelObject

    for cd in prj.definitions:
        models = cd.content.get("models") or []
        if not any(_parts_key(mm) in old_keys for mm in models):
            continue
        changed = []
        for mm in models:
            if _parts_key(mm) in old_keys:
                mm = ModelObject(id=mm.id, name=mm.name, parts=list(new_parts(mm.parts, mm.color)), matrix=mm.matrix,
                                 layer=mm.layer, source=mm.source, color=None)
            changed.append(mm)
        cd.content = dict(cd.content, models=changed)
        cd.signature = content_signature(cd.content)


# =========================================================================== copying a real texture
def _frame(normal):
    """(along, up) unit vectors of a surface facing *normal*: walls by (along the wall, up), flat faces by plan."""
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    if abs(n[2]) < 0.7:
        e_u = np.array([-n[1], n[0], 0.0])
        e_u /= np.linalg.norm(e_u) or 1.0
        return e_u, np.array([0.0, 0.0, 1.0])
    return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]) * (1.0 if n[2] > 0 else -1.0)


def _pixels_per_metre(V, F, uv, image, cell) -> float:
    """How many picture pixels one metre of the surface has, at triangle *cell*."""
    h, w = image.shape[:2]
    a, b, c = V[F[cell]]
    ta, tb, tc = uv[F[cell]] * (w, h)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
    px = 0.5 * abs((tb[0] - ta[0]) * (tc[1] - ta[1]) - (tb[1] - ta[1]) * (tc[0] - ta[0]))
    return math.sqrt(px / area) if area > 1e-12 else 0.0


def copy_texture(vertices, faces, uv, image, cell: int, pos, normal, size: float = COPY_SIZE):
    """The real picture under *pos* on a textured surface (vertices, faces, per-vertex uv, picture), as a square
    piece *size* metres across seen straight on: (picture RGB uint8, size). Each pixel is taken through the
    triangle under it, so a photo texture cut into many pieces (a scan's) still comes out whole. None when there
    is no picture there."""
    from scipy.ndimage import distance_transform_edt, map_coordinates

    if image is None or uv is None:
        return None
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    T = np.asarray(uv, float)
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[..., None].repeat(3, axis=2)
    if len(F) == 0 or len(T) != len(V) or not 0 <= int(cell) < len(F):
        return None
    pos = np.asarray(pos, float)
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    e_u, e_v = _frame(n)
    ppm = _pixels_per_metre(V, F, T, img, int(cell))
    res = int(np.clip(round(size * ppm), *COPY_PIXELS)) if ppm > 0 else COPY_PIXELS[0]

    # the triangles near the click that face the same way
    tri = V[F]
    cen = tri.mean(axis=1)
    rad = np.linalg.norm(tri - cen[:, None], axis=2).max(axis=1)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fl = np.linalg.norm(fn, axis=1)
    ok = fl > 1e-12
    fn[ok] /= fl[ok, None]
    near = ok & (np.linalg.norm(cen - pos, axis=1) <= 0.75 * size + rad) & (fn @ n > 0.5)
    idx = np.nonzero(near)[0]
    if not len(idx):
        idx = np.array([int(cell)])
    rel = tri[idx] - pos
    a = rel @ e_u  # (k, 3) along
    b = rel @ e_v  # (k, 3) up
    d = np.abs(rel @ n).mean(axis=1)
    px = (a / size + 0.5) * res - 0.5
    py = (0.5 - b / size) * res - 0.5
    U = np.full((res, res), np.nan)
    W = np.full((res, res), np.nan)
    depth = np.full((res, res), np.inf)
    tuv = T[F[idx]]
    for k in np.argsort(-d):  # nearest the clicked surface last: it wins
        x0, x1 = int(max(0, math.floor(px[k].min()))), int(min(res - 1, math.ceil(px[k].max())))
        y0, y1 = int(max(0, math.floor(py[k].min()))), int(min(res - 1, math.ceil(py[k].max())))
        if x1 < x0 or y1 < y0:
            continue
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        (ax, ay), (bx, by), (cx, cy) = zip(px[k], py[k])
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6) & (d[k] <= depth[y0:y1 + 1, x0:x1 + 1])
        if not inside.any():
            continue
        t = tuv[k]
        uu = l1 * t[0, 0] + l2 * t[1, 0] + l3 * t[2, 0]
        vv = l1 * t[0, 1] + l2 * t[1, 1] + l3 * t[2, 1]
        U[y0:y1 + 1, x0:x1 + 1][inside] = uu[inside]
        W[y0:y1 + 1, x0:x1 + 1][inside] = vv[inside]
        depth[y0:y1 + 1, x0:x1 + 1][inside] = d[k]
    seen = np.isfinite(U)
    if not seen.any():
        return None
    if not seen.all():  # gaps (holes in the scan, the piece's corners off the surface): the nearest pixel seen
        _dist, (iy, ix) = distance_transform_edt(~seen, return_indices=True)
        U, W = U[iy, ix], W[iy, ix]
    h, w = img.shape[:2]
    rows = (1.0 - W) * h - 0.5  # uv v runs up; picture row 0 is the top
    cols = U * w - 0.5
    out = np.stack([map_coordinates(img[..., c].astype(np.float32), [rows, cols], order=1, mode="grid-wrap")
                    for c in range(3)], axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8), float(size)


# ---------------------------------------------------------------------------- photos on walls (stickers)
def sticker_at(prj, pos, normal, building_id=None):
    """The photo sticker under *pos* on a surface facing *normal*: a detail photo before a wall photo
    (backdrop), the smallest first. None if there is none."""
    from .texturing import decal_frame

    pos = np.asarray(pos, float)
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    found = []
    for st in prj.stickers:
        if st.decal is None or not len(st.decal.faces):
            continue
        if building_id is not None and st.building_id not in (None, int(building_id)):
            continue
        u, v, sn = decal_frame(st.normal, st.rotation)
        if float(np.dot(sn, n)) < 0.8:
            continue
        rel = pos - np.asarray(st.center, float)
        if abs(float(rel @ sn)) > max(0.3, 0.5 * max(st.width, st.height)):
            continue
        a, b = float(rel @ u), float(rel @ v)
        if abs(a) <= st.width / 2 and abs(b) <= st.height / 2:
            found.append((st.backdrop, st.width * st.height, st, a, b))
    if not found:
        return None
    found.sort(key=lambda r: (r[0], r[1]))
    _backdrop, _area, st, a, b = found[0]
    return st, a, b


def sticker_picture(st, a: float, b: float, size: float = COPY_SIZE):
    """(picture RGB uint8, (tile w, tile h) metres, whole): a detail photo whole at its own size; from a wall
    photo (backdrop) the square piece *size* metres across round (a, b), the click in the sticker's frame."""
    img = np.asarray(st.image)
    if img.ndim == 2:
        img = img[..., None].repeat(3, axis=2)
    rgb = img[..., :3]
    if img.shape[2] == 4:  # see-through pixels over a light wall colour
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        rgb = (rgb * alpha + 235.0 * (1 - alpha)).astype(np.uint8)
    if not st.backdrop:
        return np.ascontiguousarray(rgb), (float(st.width), float(st.height)), True
    h, w = rgb.shape[:2]
    ppm_x, ppm_y = w / max(st.width, 1e-6), h / max(st.height, 1e-6)
    cx, cy = (a / st.width + 0.5) * w, (0.5 - b / st.height) * h
    half_x, half_y = 0.5 * size * ppm_x, 0.5 * size * ppm_y
    x0, x1 = int(max(0, round(cx - half_x))), int(min(w, round(cx + half_x)))
    y0, y1 = int(max(0, round(cy - half_y))), int(min(h, round(cy + half_y)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.ascontiguousarray(rgb), (float(st.width), float(st.height)), True
    piece = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    return piece, ((x1 - x0) / ppm_x, (y1 - y0) / ppm_y), False
