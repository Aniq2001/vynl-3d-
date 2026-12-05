"""Stickers on a real photo: a wall's stickers drawn flat, straight on (as if the wall were a sheet of paper), and that
picture laid onto a photo of the building between four corners the user drags onto the wall's corners.

No Qt here. The flat picture is an offscreen render of only that wall's sticker cells, so it looks exactly like the 3D
view (wrapping round corners included); the photo work is Pillow and numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .walls import building_walls

PLANE_TOL = 0.10  # metres: sticker cells this near the wall's plane are on the wall
FACING = 0.5  # a cell is on the wall when its normal is within 60° of the wall's


def perspective_coeffs(src_quad, dst_quad) -> tuple[float, ...]:
    """The 8 coefficients of Pillow's PERSPECTIVE transform that take each **dst** (output) corner to its **src**
    (input) corner: src = ((a x + b y + c) / (g x + h y + 1), (d x + e y + f) / (g x + h y + 1))."""
    A, rhs = [], []
    for (x, y), (sx, sy) in zip(dst_quad, src_quad):
        A.append([x, y, 1, 0, 0, 0, -x * sx, -y * sx])
        A.append([0, 0, 0, x, y, 1, -x * sy, -y * sy])
        rhs += [sx, sy]
    return tuple(float(v) for v in np.linalg.solve(np.asarray(A, float), np.asarray(rhs, float)))


def place_on_photo(photo, sticker, corners_px, blend: float = 0.15):
    """*photo* (RGB) with *sticker* (RGBA) warped between *corners_px* (bottom-left, bottom-right, top-right, top-left,
    in photo pixels). A little of the photo's light shows through the sticker (*blend*), so it sits in the scene:
    out = photo·(1−a) + (s·(1−blend) + s·photo/255·blend)·a. Returns a new RGB picture the photo's size."""
    from PIL import Image

    base = photo.convert("RGB")
    out = base.copy()
    W, H = base.size
    pts = np.asarray(corners_px, float)
    x0, y0 = max(0, int(math.floor(pts[:, 0].min()))), max(0, int(math.floor(pts[:, 1].min())))
    x1, y1 = min(W, int(math.ceil(pts[:, 0].max()))), min(H, int(math.ceil(pts[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return out
    sw, sh = sticker.size
    src = [(0, sh), (sw, sh), (sw, 0), (0, 0)]
    coeffs = perspective_coeffs(src, [(x - x0, y - y0) for x, y in pts])
    # premultiplied, so the clear parts don't bleed dark into the edges
    warped = sticker.convert("RGBA").convert("RGBa").transform((x1 - x0, y1 - y0), Image.PERSPECTIVE, coeffs,
                                                              Image.BICUBIC)
    w = np.asarray(warped, np.float32)
    a = w[..., 3:4] / 255.0
    if not a.any():
        return out
    s = np.minimum(w[..., :3], w[..., 3:4])  # premultiplied colour: s·a
    ph = np.asarray(base.crop((x0, y0, x1, y1)), np.float32)
    blend = float(blend)
    mixed = ph * (1.0 - a) + s * (1.0 - blend) + s * ph / 255.0 * blend
    out.paste(Image.fromarray(np.clip(np.rint(mixed), 0, 255).astype(np.uint8), "RGB"), (x0, y0))
    return out


@dataclass
class WallFrame:
    """A wall as a flat sheet: *origin* (XY) is its left end seen from outside, *u* runs along it (unit XY), *n*
    points out of the building (unit XY); it stands from *base_z* to *top_z*."""
    origin: np.ndarray
    u: np.ndarray
    n: np.ndarray
    length: float
    base_z: float
    top_z: float


def wall_frame(building, wall_index: int) -> WallFrame:
    """The flat sheet of one of *building*'s walls (see walls.building_walls): the chord from the wall's first point
    to its last, from the base up to the highest point of the roof. A courtyard has no single sheet: ValueError."""
    walls = building_walls(building.polygon)
    wall = next((w for w in walls if w.index == int(wall_index)), None)
    if wall is None:
        raise ValueError(f"Building {building.id} has no wall {wall_index}.")
    if wall.courtyard:
        raise ValueError("The courtyard goes all the way round: pick one of the outside walls.")
    a, b = np.asarray(wall.segments[0][0], float), np.asarray(wall.segments[-1][1], float)
    d = b - a
    length = float(np.hypot(*d))
    if length < 1e-6:
        raise ValueError("This wall has no length.")
    u = d / length
    n = np.array([u[1], -u[0]])  # outward for the counter-clockwise outline
    if float(n @ np.asarray(wall.normal, float)) < 0:
        n = -n
    top = building.top_z if building.top_z is not None else building.roof_z
    return WallFrame(a, u, n, length, float(building.base_z), float(max(building.roof_z, top)))


def _cells_on(frame: WallFrame, decal) -> np.ndarray:
    """Which of the decal's cells lie on the wall's sheet (a boolean per face)."""
    if decal is None or len(decal.faces) == 0:
        return np.zeros(0, bool)
    V = np.asarray(decal.vertices, float)
    F = np.asarray(decal.faces, np.int64)
    C = V[F].mean(axis=1)
    rel = C[:, :2] - frame.origin
    along, out = rel @ frame.u, rel @ frame.n
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    size = np.linalg.norm(fn, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        facing = np.abs(fn[:, :2] @ frame.n) / np.where(size > 0, size, 1.0)
    eps = 1e-6
    return ((np.abs(out) <= PLANE_TOL) & (along >= -eps) & (along <= frame.length + eps)
            & (C[:, 2] >= frame.base_z - PLANE_TOL) & (C[:, 2] <= frame.top_z + PLANE_TOL) & (facing >= FACING))


def _on_wall(project, building_id: int, wall_index: int):
    b = project.building(int(building_id))
    if b is None:
        raise ValueError(f"There is no building {building_id}.")
    frame = wall_frame(b, wall_index)
    found = []
    for st in project.stickers:
        mask = _cells_on(frame, st.decal)
        if mask.any():
            found.append((st, mask))
    return frame, found


def wall_stickers(project, building_id: int, wall_index: int) -> list:
    """The project's stickers that show on this wall (any part of them)."""
    return [st for st, _m in _on_wall(project, building_id, wall_index)[1]]


def wall_sticker_image(project, building_id: int, wall_index: int, px_per_m: float = 100, max_px: int = 4096):
    """The wall's stickers as a flat RGBA picture, straight on from outside: left to right along the wall, from its
    base (bottom) to the top of the roof (top), *px_per_m* pixels a metre (less, so neither side passes *max_px*).
    Clear where there is no sticker."""
    from PIL import Image

    frame, found = _on_wall(project, building_id, wall_index)
    height = max(frame.top_z - frame.base_z, 1e-3)
    w, h = frame.length * float(px_per_m), height * float(px_per_m)
    scale = min(1.0, float(max_px) / max(w, h))
    W, H = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if not found:
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    import pyvista as pv

    p = pv.Plotter(off_screen=True, window_size=(W, H))
    try:
        p.ren_win.SetMultiSamples(0)  # straight-on flat cells: no edge smoothing needed, and less graphics memory
        for st, mask in found:
            V = np.asarray(st.decal.vertices, float)
            F = np.asarray(st.decal.faces, np.int64)[mask]
            mesh = pv.PolyData.from_regular_faces(V, F)
            mesh.active_texture_coordinates = np.asarray(st.decal.uv, np.float32)
            mesh = mesh.clean(point_merging=False)  # only the points the wall's cells use
            tex = pv.Texture(np.ascontiguousarray(st.image))
            tex.interpolate = True
            p.add_mesh(mesh, texture=tex, color="white", lighting=False, opacity=float(st.opacity),
                       reset_camera=False)
        mid = frame.origin + frame.u * frame.length / 2
        zc = (frame.base_z + frame.top_z) / 2
        n3 = np.array([frame.n[0], frame.n[1], 0.0])
        focus = np.array([mid[0], mid[1], zc])
        cam = p.camera
        cam.parallel_projection = True
        cam.focal_point = tuple(focus)
        cam.position = tuple(focus + n3 * (frame.length + height + 10.0))
        cam.up = (0.0, 0.0, 1.0)
        cam.parallel_scale = height / 2
        p.renderer.ResetCameraClippingRange()
        img = p.screenshot(transparent_background=True, return_img=True, window_size=(W, H))
    finally:
        p.close()
    return Image.fromarray(np.ascontiguousarray(img[:H, :W]), "RGBA")
