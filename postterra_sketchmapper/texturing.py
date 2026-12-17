"""Stickers (projected decals) and tiled surface textures for building meshes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .outlines import FLOOR, ROOF, WALL


@dataclass
class Decal:
    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    uv: np.ndarray  # (N, 2) in [0, 1]


def face_normals(vertices, faces) -> np.ndarray:
    v = np.asarray(vertices, float)
    f = np.asarray(faces)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    norm = np.linalg.norm(fn, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, fn / norm, 0.0)


def surface_kinds(vertices, faces, wall_limit: float = 0.5) -> np.ndarray:
    """WALL / ROOF / FLOOR per face from the face normal's vertical component."""
    nz = face_normals(vertices, faces)[:, 2]
    kinds = np.full(len(nz), WALL, np.uint8)
    kinds[nz >= wall_limit] = ROOF
    kinds[nz <= -wall_limit] = FLOOR
    return kinds


def decal_frame(normal, rotation_deg: float = 0.0):
    """(right, up, normal) unit vectors for a sticker facing along *normal*."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = up - np.dot(up, n) * n
    v /= np.linalg.norm(v)
    u = np.cross(v, n)
    r = math.radians(rotation_deg)
    return math.cos(r) * u + math.sin(r) * v, -math.sin(r) * u + math.cos(r) * v, n


def _clip(poly, dist):
    """Sutherland-Hodgman: keep the part of *poly* where dist(p) >= 0."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = dist(a), dist(b)
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            out.append(a + (da / (da - db)) * (b - a))
    return out


DECAL_RELIEF = 0.5  # m: dips and bumps (window recesses, sign boards) a sticker covers without being joined


def _clicked_surface(V, F, cand, tu, tv, tn, relief=DECAL_RELIEF):
    """Of the *cand* faces, keep the surface the sticker was put on: the face under its centre and every
    candidate joined to it (so it wraps round corners and curves), plus candidates within *relief* of the
    centre's plane. A separate building standing in front of or behind the wall is left out."""
    idx = np.nonzero(cand)[0]
    if len(idx) == 0:
        return cand
    # the face under the centre: its (u, v) triangle holds the origin; the nearest one along the normal
    p = np.stack([tu[idx], tv[idx]], axis=-1)  # (k, 3, 2)
    e1, e2, e0 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], -p[:, 0]
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    d01, d02 = (e0 * e1).sum(1), (e0 * e2).sum(1)
    den = d11 * d22 - d12 * d12
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    b1 = (d22 * d01 - d12 * d02) / den
    b2 = (d11 * d02 - d12 * d01) / den
    b0 = 1.0 - b1 - b2
    holds = ok & (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
    on_plane = np.abs(tn[idx]).max(1) <= relief
    seed = None
    if holds.any():
        at = np.abs(b0 * tn[idx, 0] + b1 * tn[idx, 1] + b2 * tn[idx, 2])
        best = np.nonzero(holds)[0][np.argmin(np.where(holds, at, np.inf)[holds])]
        if at[best] <= relief or relief >= DECAL_RELIEF:
            seed = best
    if seed is None:
        if relief >= DECAL_RELIEF:
            return cand  # the centre is not over any face: keep the old behaviour
        if not on_plane.any():
            return np.zeros_like(cand)

    # candidates joined through shared corners (welded to 1 mm, as meshes often repeat corner points)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    k = len(idx)
    keys = np.round(V[F[idx].ravel()] / 1e-3).astype(np.int64)
    _, corner = np.unique(keys, axis=0, return_inverse=True)
    corner = np.asarray(corner).reshape(-1)
    graph = coo_matrix((np.ones(3 * k), (np.repeat(np.arange(k), 3), corner + k)),
                       shape=(k + corner.max() + 1,) * 2)
    _, label = connected_components(graph, directed=False)
    if seed is not None:
        keep = (label[:k] == label[seed]) | on_plane
    else:
        plane_labels = np.unique(label[:k][on_plane])
        keep = np.isin(label[:k], plane_labels)
    out = np.zeros_like(cand)
    out[idx[keep]] = True
    return out


def make_decal(vertices, faces, center, normal, width, height, rotation_deg=0.0, offset=0.01,
               max_angle_deg=70.0, depth=None, two_sided=False, relief=DECAL_RELIEF) -> Decal:
    """Project a width x height sticker onto the mesh around *center*.

    Only faces turned towards the sticker (within *max_angle_deg*) and within *depth*
    of the centre along the normal receive it, so it never bleeds through a wall.
    Of those, only the surface under the centre (and what is joined to it, or within
    *relief* of it) is used, so it does not print on a building standing in front or
    into a recessed door/window opening.
    *two_sided* ignores face winding, for meshes whose faces point inwards.
    """
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    c = np.asarray(center, float)
    u, v, n = decal_frame(normal, rotation_deg)
    hw, hh = width / 2.0, height / 2.0
    depth = max(hw, hh) if depth is None else depth

    rel = V - c
    lu, lv, ln = rel @ u, rel @ v, rel @ n
    tu, tv, tn = lu[F], lv[F], ln[F]
    fn = face_normals(V, F)
    facing = fn @ n
    if two_sided:
        fn = fn * np.where(facing < 0, -1.0, 1.0)[:, None]  # flip inward faces towards the sticker
        facing = np.abs(facing)
    cand = (facing > math.cos(math.radians(max_angle_deg))) \
        & (tu.max(1) >= -hw) & (tu.min(1) <= hw) & (tv.max(1) >= -hh) & (tv.min(1) <= hh) \
        & (tn.max(1) >= -depth) & (tn.min(1) <= depth)
    cand = _clicked_surface(V, F, cand, tu, tv, tn, relief=relief)
    inside = cand & (np.abs(tu).max(1) <= hw) & (np.abs(tv).max(1) <= hh)
    border = cand & ~inside

    out_v, out_n, out_f = [], [], []
    count = 0
    fi = np.nonzero(inside)[0]
    if len(fi):
        out_v.append(V[F[fi]].reshape(-1, 3))
        out_n.append(np.repeat(fn[fi], 3, axis=0))
        out_f.append(np.arange(len(fi) * 3).reshape(-1, 3))
        count = len(fi) * 3

    planes = [(u, hw, 1.0), (u, hw, -1.0), (v, hh, 1.0), (v, hh, -1.0)]
    for i in np.nonzero(border)[0]:
        poly = [V[F[i, k]] for k in range(3)]
        for axis, lim, sign in planes:
            poly = _clip(poly, lambda p, a=axis, l=lim, s=sign: l - s * np.dot(p - c, a))
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        P = np.array(poly)
        k = len(P)
        out_v.append(P)
        out_n.append(np.repeat(fn[i][None], k, axis=0))
        out_f.append(np.column_stack([np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)]) + count)
        count += k

    if not out_v:
        return Decal(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2)))
    P = np.vstack(out_v)
    rel = P - c
    uv = np.column_stack([rel @ u / width + 0.5, rel @ v / height + 0.5])
    P = P + np.vstack(out_n) * offset
    return Decal(P, np.vstack(out_f).astype(np.int64), np.clip(uv, 0.0, 1.0))


def box_uv(vertices, faces, tile_w: float, tile_h: float | None = None, wall_limit: float = 0.5, z_ref=None):
    """Per-face planar UVs in metres / tile size: walls by (along-wall, height), roofs by plan XY.

    *z_ref* (scalar or one value per face) is the height where wall textures start,
    e.g. each building's base, so window rows line up with floors.
    Returns exploded (vertices, faces, uv) so every face can have its own mapping.
    """
    tile_h = tile_h or tile_w
    faces = np.asarray(faces)
    V = np.asarray(vertices, float)[faces].reshape(-1, 3)
    fn = np.repeat(face_normals(vertices, faces), 3, axis=0)
    if z_ref is None:
        zr = np.zeros(len(V))
    else:
        zr = np.repeat(np.broadcast_to(np.asarray(z_ref, float), (len(faces),)), 3)
    uv = np.zeros((len(V), 2))
    flat = np.abs(fn[:, 2]) >= wall_limit
    uv[flat, 0] = V[flat, 0] / tile_w
    uv[flat, 1] = V[flat, 1] / tile_h
    wall = ~flat
    t = np.column_stack([-fn[wall, 1], fn[wall, 0]])
    tn = np.linalg.norm(t, axis=1, keepdims=True)
    t = np.where(tn > 0, t / np.where(tn > 0, tn, 1), [1.0, 0.0])
    uv[wall, 0] = (V[wall, 0] * t[:, 0] + V[wall, 1] * t[:, 1]) / tile_w
    uv[wall, 1] = (V[wall, 2] - zr[wall]) / tile_h
    return V, np.arange(len(V)).reshape(-1, 3), uv


# --------------------------------------------------------------------------- built-in materials
PRESETS = ["Brick", "Facade windows", "Glass curtain wall", "Roof tiles", "Concrete"]


def _noise(rng, shape, scale):
    return rng.normal(0, scale, shape)


def preset_texture(name: str):
    """Procedural material: returns (RGB image, tile width m, tile height m)."""
    rng = np.random.default_rng(7)
    if name == "Brick":
        h, w, rows, per_row, mortar = 256, 512, 8, 4, 5
        img = np.empty((h, w, 3))
        img[:] = (205, 198, 186)
        bh, bw = h // rows, w // per_row
        for r in range(rows):
            shift = (bw // 2) * (r % 2)
            for c in range(-1, per_row + 1):
                x0 = c * bw + shift + mortar // 2
                x1 = x0 + bw - mortar
                y0, y1 = r * bh + mortar // 2, (r + 1) * bh - mortar // 2
                col = np.array([160, 72, 50]) + rng.normal(0, 14, 3)
                img[y0:y1, max(x0, 0):max(min(x1, w), 0)] = col
        img += _noise(rng, img.shape, 6)
        return np.clip(img, 0, 255).astype(np.uint8), 0.9, 0.6
    if name == "Facade windows":
        s = 256
        img = np.empty((s, s, 3))
        img[:] = (226, 219, 205)
        img += _noise(rng, img.shape, 3)
        y0, y1, x0, x1 = 60, 200, 70, 186  # one window per floor (image row 0 is the top)
        img[y0 - 8:y1 + 8, x0 - 8:x1 + 8] = (120, 115, 108)
        grad = np.linspace(0, 1, y1 - y0)[:, None, None]
        img[y0:y1, x0:x1] = (70, 100, 130) * (1 - grad) + (150, 180, 205) * grad
        img[y0:y1, (x0 + x1) // 2 - 3:(x0 + x1) // 2 + 3] = (235, 235, 235)
        img[y1 + 8:y1 + 16, x0 - 14:x1 + 14] = (180, 175, 165)
        return np.clip(img, 0, 255).astype(np.uint8), 3.0, 3.0
    if name == "Glass curtain wall":
        h, w = 256, 128
        grad = np.linspace(0, 1, h)[:, None, None]
        img = (60, 90, 120) * (1 - grad) + (140, 175, 200) * grad + np.zeros((h, w, 3))
        img[:, :6] = img[:, -6:] = (55, 58, 62)
        img[:6] = img[-6:] = (55, 58, 62)
        img[h // 2 - 3:h // 2 + 3] = (55, 58, 62)
        return np.clip(img, 0, 255).astype(np.uint8), 1.5, 3.0
    if name == "Roof tiles":
        s, rows = 256, 8
        img = np.empty((s, s, 3))
        th = s // rows
        for r in range(rows):
            shade = np.linspace(1.0, 0.65, th)[:, None, None]
            base = np.array([150, 62, 45]) + rng.normal(0, 8, 3)
            img[r * th:(r + 1) * th] = base * shade
            shift = (th // 2) * (r % 2)
            for x in range(shift, s + th, th):
                img[r * th:(r + 1) * th, max(x - 2, 0):min(x + 1, s)] *= 0.6
        img += _noise(rng, img.shape, 5)
        return np.clip(img, 0, 255).astype(np.uint8), 1.6, 1.6
    if name == "Concrete":
        s = 256
        coarse = rng.normal(0, 1, (16, 16))
        from PIL import Image  # not scipy: the tray draws this when the window opens, and scipy alone is ~20 MB

        blotch = np.asarray(Image.fromarray(coarse.astype(np.float32)).resize((s, s), Image.BICUBIC), float)
        img = np.empty((s, s, 3))
        img[:] = (172, 170, 165)
        img += blotch[..., None] * 8 + _noise(rng, img.shape, 7)
        return np.clip(img, 0, 255).astype(np.uint8), 4.0, 4.0
    raise ValueError(f"Unknown preset {name!r}")


def load_image(path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA")).copy()


def text_image(text: str, color=(255, 255, 255), background=None, font_size: int = 96,
               font: str = "arialbd.ttf", padding: float = 0.25) -> np.ndarray:
    """Render *text* to an RGBA sticker image (transparent background by default)."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        fnt = ImageFont.truetype(font, font_size)
    except OSError:
        try:
            fnt = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            fnt = ImageFont.load_default(font_size)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    lines = text.splitlines() or [" "]
    x0, y0, x1, y1 = probe.multiline_textbbox((0, 0), "\n".join(lines), font=fnt, align="center")
    pad = int(font_size * padding)
    w, h = int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad
    bg = (0, 0, 0, 0) if background is None else tuple(background)[:3] + (255,)
    img = Image.new("RGBA", (max(w, 1), max(h, 1)), bg)
    ImageDraw.Draw(img).multiline_text((pad - x0, pad - y0), "\n".join(lines), font=fnt,
                                       fill=tuple(color)[:3] + (255,), align="center")
    return np.asarray(img).copy()
