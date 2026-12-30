"""A piece of the map as a picture of its own: copy it, paste it on any face, and it stays when the building moves.

* **Copy.** A piece of a map under the model (an imported GeoTIFF / TIFF, an aerial ground photo, the online map
  plate) is cut out as a plain picture: either a rectangle chosen on the map (``copy_piece``) or the patch of one
  colour round a click, a roof seen from above (``copy_piece_at``). The picture no longer knows the map.
* **Paste.** ``paste_on_face`` lays the picture over one face of a building (with its flush partner), fitted to the
  face, as a ``SurfaceTexture`` with ``pinned`` set: its uv come from the face's own metres in the building's frame.
* **It stays.** ``Building.tex_frame`` is the 4x4 of every move, turn, scale, mirror and copy the building has had
  (``composed``, called by project._transform_building and Project._apply_pose). The picture is laid in that frame,
  so it goes where the building goes and looks the same everywhere. Save and Open keep both (project.py,
  projectzip.py).

Faces painted the older ways (a tiled material, the map projected from above) are left as they were.
No Qt here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import map_texture_copy as mtc
from .texturing import box_uv

NAME = "Map piece"
CLICK_SIDE = 10.0  # metres: the square a click copies when no patch of one colour stands out there
SEARCH_SIDE = 160.0  # metres: the area searched round a click for the clicked patch
SEARCH_PX = 400  # pixels a side for that search
COLOUR_TOL = 34.0  # how far (RGB) a pixel's colour may be from the clicked colour and still be the same patch
MIN_SIDE = 1.0  # metres: a piece is at least this big
MAX_PX = 2048  # the copied picture's longest side, in pixels
OF_ITS_PLACE = " of its place"  # the name of the photo a roof took of its own place ends so (roof_photo.py)
FROM_ABOVE = OF_ITS_PLACE + ", from above"  # a steep slope's: not squeezed over it as over a wall (roof_photo.py)
BY_HAND = ", placed by hand"  # and of one moved with Position Texture: it is that slope's own from then on
# Faces steeper than this (|normal z| below it) take the picture as a wall does. A hair under 0.5: a slope of 60 degrees
# is on 0.5, and rounding made one triangle of it a wall and the next one a roof.
WALL_LIMIT = 0.499

_EYE = np.eye(4)


@dataclass(frozen=True)
class MapPiece:
    """A picture cut out of the map: row 0 is the North edge, column 0 the West edge."""

    image: np.ndarray  # (H, W, 3) uint8
    bounds: tuple  # (x0, y0, x1, y1): where on the map it was copied, in metres
    name: str = NAME
    source: str = ""  # the map it came from (its label)
    # the map itself (a MapTextureSample), not a piece of it: each roof it is pasted on takes the map of its own
    # place, straight from above, and keeps it when the building moves (copy_whole, piece_for_face)
    place: object = None
    cut: tuple | None = None  # where on the map a picture of its place was cut (place_of)

    @property
    def size(self) -> tuple:
        x0, y0, x1, y1 = self.bounds
        return float(x1 - x0), float(y1 - y0)


# --------------------------------------------------------------------------- the building's own frame
def frame_of(b) -> np.ndarray:
    """The 4x4 frame of building *b* (identity when it never moved)."""
    f = getattr(b, "tex_frame", None)
    if f is None:
        return _EYE
    a = np.asarray(f, float).reshape(4, 4)
    return a if np.all(np.isfinite(a)) else _EYE


def place_of(sample, frame) -> tuple | None:
    """Where on map *sample* a building with this *frame* stands: the 2x3 affine, as six numbers, from the plan metres
    of its own frame to the map's uv. It is another one once the building or the map has moved."""
    M = sample.world_to_uv
    if M is None and sample.bounds is not None:
        M = mtc._bounds_to_world_to_uv(sample.bounds)
    if M is None:
        return None
    M, f = np.asarray(M, float), np.asarray(frame, float)
    at = np.column_stack([M[:2, :2] @ f[:2, :2], M[:2, :2] @ f[:2, 3] + M[:2, 2]])
    return tuple(float(v) for v in at.ravel())


def named_by_hand(name: str) -> str:
    """The name of picture *name* once it is placed by hand."""
    for end in (FROM_ABOVE, OF_ITS_PLACE):
        if name.endswith(end):
            return name[:-len(end)] + BY_HAND
    return name


def composed(a, frame) -> tuple | None:
    """The frame after transform *a* (4x4) on top of *frame* (Building.tex_frame): 16 floats. A building without
    a frame (no picture glued to it: paste_on_face starts one) stays without, so its file is as before."""
    if frame is None:
        return None
    m = np.asarray(a, float) @ np.asarray(frame, float).reshape(4, 4)
    return tuple(float(v) for v in m.ravel())


def _local_st(project, T: np.ndarray, bids) -> np.ndarray:
    """The metres (s, t) of each corner of triangles *T* (n, 3, 3) in its building's own frame, as box_uv lays them
    (roofs by plan x, y; walls by along-the-wall and height): (n * 3, 2), in the order of T's corners."""
    T = np.asarray(T, float)
    n = len(T)
    if n == 0:
        return np.zeros((0, 2))
    local = T.copy()
    flip = np.zeros(n, bool)
    bids = np.asarray(bids)
    for bid in np.unique(bids):
        b = project.building(int(bid))
        fr = frame_of(b)
        if fr is _EYE:
            continue
        m = bids == bid
        try:
            inv = np.linalg.inv(fr)
        except np.linalg.LinAlgError:
            continue
        local[m] = local[m] @ inv[:3, :3].T + inv[:3, 3]
        if np.linalg.det(fr[:3, :3]) < 0:  # a mirrored building: its faces turned inside out in its own frame
            flip[m] = True
    if flip.any():
        local[flip] = local[flip][:, [0, 2, 1]]
    _v, _f, st = box_uv(local.reshape(-1, 3), np.arange(3 * n).reshape(-1, 3), 1.0, 1.0,
                        wall_limit=WALL_LIMIT, z_ref=0.0)
    if flip.any():
        st = st.reshape(n, 3, 2)
        st[flip] = st[flip][:, [0, 2, 1]]
        st = st.reshape(-1, 2)
    return st


def pinned_uv(project, V, F, tex, bids) -> tuple:
    """(vertices, faces, uv) for drawing triangles (V, F) of buildings *bids* (one id a triangle) with the glued
    picture *tex* (SurfaceTexture.pinned): exploded like texturing.box_uv."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    T = V[F]
    st = _local_st(project, T, bids)
    a = np.asarray(tex.pinned, float).reshape(2, 3)
    uv = st @ a[:, :2].T + a[:, 2]
    return T.reshape(-1, 3), np.arange(3 * len(F)).reshape(-1, 3), uv


# --------------------------------------------------------------------------- copy from the map
def map_sample(project, model=None):
    """The map to copy from: ground map / GeoTIFF *model*, else the first one in the design (None: no map)."""
    if model is not None and mtc.is_ground_map_model(model):
        return mtc.sample_from_ground_model(model)
    for m in mtc.find_ground_map_models(project):
        s = mtc.sample_from_ground_model(m)
        if s is not None:
            return s
    return None


def _sample_at(project, x, y, model=None):
    """The map that lies under (x, y): *model* first, else the one covering it the most."""
    if model is not None:
        s = map_sample(project, model)
        if s is not None:
            return s
    best, best_area = None, -1.0
    for m in mtc.find_ground_map_models(project):
        s = mtc.sample_from_ground_model(m)
        if s is None:
            continue
        area = s.overlap_area((x - 0.5, y - 0.5, x + 0.5, y + 0.5))
        if area > best_area:
            best, best_area = s, area
    return best


def copy_piece(source, bounds, *, project=None, max_px: int = MAX_PX, name: str | None = None) -> MapPiece | None:
    """The piece of map *source* (a MapTextureSample, or a ground map model of *project*) inside *bounds*
    (x0, y0, x1, y1, metres; any two opposite corners), as a picture of its own; None when there is no map."""
    try:
        x0, y0, x1, y1 = (float(v) for v in bounds)
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x1 - x0 < MIN_SIDE:
        cx = (x0 + x1) / 2
        x0, x1 = cx - MIN_SIDE / 2, cx + MIN_SIDE / 2
    if y1 - y0 < MIN_SIDE:
        cy = (y0 + y1) / 2
        y0, y1 = cy - MIN_SIDE / 2, cy + MIN_SIDE / 2
    sample = source
    if not isinstance(source, mtc.MapTextureSample):
        sample = _sample_at(project, (x0 + x1) / 2, (y0 + y1) / 2, source) if project is not None else None
    if sample is None or sample.image is None:
        return None
    if sample.bounds is not None:  # only what is on the map: past its edge there is no picture to copy
        mx0, my0, mx1, my1 = sample.bounds
        cx0, cy0, cx1, cy1 = max(x0, mx0), max(y0, my0), min(x1, mx1), min(y1, my1)
        if cx1 - cx0 < MIN_SIDE / 4 or cy1 - cy0 < MIN_SIDE / 4:
            return None
        x0, y0, x1, y1 = cx0, cy0, cx1, cy1
    img = mtc.project_crop_for_bounds(sample, (x0, y0, x1, y1), max_px=max_px)
    if img is None:
        return None
    w, h = x1 - x0, y1 - y0
    label = name or f"{NAME} {w:.1f} × {h:.1f} m"
    return MapPiece(np.ascontiguousarray(img, np.uint8), (x0, y0, x1, y1), label, sample.label)


def region_at(sample, x, y, *, tol: float = COLOUR_TOL, side: float = SEARCH_SIDE, px: int = SEARCH_PX) -> tuple:
    """(x0, y0, x1, y1): the patch of one colour round (x, y) on map *sample* (a roof, a court, a pool seen from
    above), else a CLICK_SIDE square round the click when nothing of one colour stands out there."""
    from scipy import ndimage

    x, y = float(x), float(y)
    half = side / 2
    fallback = (x - CLICK_SIDE / 2, y - CLICK_SIDE / 2, x + CLICK_SIDE / 2, y + CLICK_SIDE / 2)
    wb = (x - half, y - half, x + half, y + half)
    img = mtc.project_crop_for_bounds(sample, wb, max_px=px)
    if img is None or img.shape[0] < 8 or img.shape[1] < 8:
        return fallback
    H, W = img.shape[:2]
    f = ndimage.uniform_filter(img.astype(np.float32), size=(3, 3, 1))
    r = min(H - 1, max(0, int((wb[3] - y) / side * H)))
    c = min(W - 1, max(0, int((x - wb[0]) / side * W)))
    seed = f[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].reshape(-1, 3).mean(axis=0)
    same = np.linalg.norm(f - seed, axis=2) <= tol
    same = ndimage.binary_closing(same, iterations=2) | same  # thin ridge lines and gutters do not split a roof
    on_map = _on_map(sample, wb, H, W)
    if not on_map[r, c]:
        return fallback
    same &= on_map  # past the map's edge is nothing, not more of the same colour
    labels, _n = ndimage.label(same)
    k = labels[r, c]
    if k == 0:
        return fallback
    rows, cols = np.nonzero(labels == k)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    touches = int(r0 == 0) + int(c0 == 0) + int(r1 == H) + int(c1 == W)
    mx, my = side / W, side / H
    bw, bh = (c1 - c0) * mx, (r1 - r0) * my
    if touches >= 2 or bw < MIN_SIDE or bh < MIN_SIDE or len(rows) < 12:
        return fallback  # the ground goes on and on (a field, a road), or a speck: take a square round the click
    return (wb[0] + c0 * mx, wb[3] - r1 * my, wb[0] + c1 * mx, wb[3] - r0 * my)


def _on_map(sample, wb, H: int, W: int) -> np.ndarray:
    """(H, W) True where a pixel of the search window *wb* lies on the map's picture."""
    M = sample.world_to_uv
    if M is None and sample.bounds is not None:
        M = mtc._bounds_to_world_to_uv(sample.bounds)
    if M is None:
        return np.ones((H, W), bool)
    M = np.asarray(M, float)
    x0, y0, x1, y1 = wb
    wx = x0 + (np.arange(W) + 0.5) * ((x1 - x0) / W)
    wy = y1 - (np.arange(H) + 0.5) * ((y1 - y0) / H)
    u = M[0, 0] * wx[None, :] + M[0, 1] * wy[:, None] + M[0, 2]
    v = M[1, 0] * wx[None, :] + M[1, 1] * wy[:, None] + M[1, 2]
    return (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)


def copy_piece_at(project, x, y, model=None, *, max_px: int = MAX_PX) -> MapPiece | None:
    """The piece of the map clicked at (x, y): the patch of one colour there (see region_at), as a picture."""
    sample = _sample_at(project, x, y, model)
    if sample is None:
        return None
    return copy_piece(sample, region_at(sample, x, y), max_px=max_px)


def copy_whole(project, model=None, *, max_px: int = 1024) -> MapPiece | None:
    """The whole map *model* (else the one in the design) to paste as the map of each roof's own place: a click on
    the map with the Paint Bucket takes this (the owner's picture of 18 December: a block drawn on the photo shows
    the roofs under it)."""
    sample = map_sample(project, model)
    if sample is None or sample.image is None or sample.bounds is None:
        return None
    img = mtc.project_crop_for_bounds(sample, sample.bounds, max_px=max_px)
    if img is None:
        return None
    return MapPiece(np.ascontiguousarray(img, np.uint8), tuple(float(v) for v in sample.bounds),
                    f"{sample.label} (each roof its own place)", sample.label, sample)


def _sample_points(sample, wx: np.ndarray, wy: np.ndarray, outside) -> np.ndarray | None:
    """(H, W, 3) colours of map *sample* at world points (wx, wy) (both (H, W)), bilinear; past the map's edge
    *outside*."""
    M = sample.world_to_uv
    if M is None and sample.bounds is not None:
        M = mtc._bounds_to_world_to_uv(sample.bounds)
    if M is None:
        return None
    M = np.asarray(M, float)
    src = mtc._to_rgb_uint8(sample.image, bg=mtc.NO_DATA)
    h, w = src.shape[:2]
    u = M[0, 0] * wx + M[0, 1] * wy + M[0, 2]
    v = M[1, 0] * wx + M[1, 1] * wy + M[1, 2]
    sc = np.clip(u * w - 0.5, 0.0, float(w - 1))
    sr = np.clip((1.0 - v) * h - 0.5, 0.0, float(h - 1))
    c0, r0 = np.floor(sc).astype(np.intp), np.floor(sr).astype(np.intp)
    c1, r1 = np.minimum(c0 + 1, w - 1), np.minimum(r0 + 1, h - 1)
    fc, fr = (sc - c0)[..., None], (sr - r0)[..., None]
    s = [src[r, c].astype(np.float32) for r in (r0, r1) for c in (c0, c1)]  # (not all of a big map's pixels)
    top = s[0] * (1 - fc) + s[1] * fc
    bot = s[2] * (1 - fc) + s[3] * fc
    out = np.clip(np.rint(top * (1 - fr) + bot * fr), 0, 255).astype(np.uint8)
    off = (u < -0.5 / w) | (u > 1 + 0.5 / w) | (v < -0.5 / h) | (v > 1 + 0.5 / h)
    out[off] = np.asarray(outside, np.uint8)[:3]
    return np.ascontiguousarray(out)


def piece_for_face(project, bid: int, keys, sample, *, max_px: int = MAX_PX, walls: dict | None = None) -> MapPiece:
    """The map *sample* of the place of roof faces *keys* of building *bid*, seen straight from above, cut to the
    faces' box in the building's own frame (as paste_on_face fits it), so pasted it shows what lies under the roof.
    A wall (the owner, 18 December: "paste the texture on the side faces") takes the photo of its building's place,
    the same picture as its roof, stretched over the wall. *walls*: a dict kept from call to call, so that all walls
    of a building share one picture."""
    T = face_triangles(project, bid, keys)
    if not len(T):
        raise ValueError("That face isn't there any more: click it again.")
    wall = not _faces_up(T)
    if wall:
        if walls is not None and int(bid) in walls:
            return walls[int(bid)]
        T = _place_triangles(project, bid)
    st = _local_st(project, T, np.full(len(T), int(bid)))
    s0, t0 = st.min(axis=0)
    s1, t1 = st.max(axis=0)
    w, h = max(float(s1 - s0), 1e-3), max(float(t1 - t0), 1e-3)
    M = np.asarray(sample.world_to_uv if sample.world_to_uv is not None
                   else mtc._bounds_to_world_to_uv(sample.bounds), float)
    src_h, src_w = np.asarray(sample.image).shape[:2]
    ppm = max(math.hypot(M[0, 0] * src_w, M[1, 0] * src_h), math.hypot(M[0, 1] * src_w, M[1, 1] * src_h), 1e-6)
    W, H = max(2, int(math.ceil(w * ppm))), max(2, int(math.ceil(h * ppm)))
    if max(W, H) > max_px:
        k = max_px / float(max(W, H))
        W, H = max(2, int(round(W * k))), max(2, int(round(H * k)))
    s = s0 + (np.arange(W) + 0.5) * (w / W)
    t = t1 - (np.arange(H) + 0.5) * (h / H)  # row 0 at the far (north) edge, as every map picture
    S, Tt = np.meshgrid(s, t)
    fr = frame_of(project.building(int(bid)))  # the roof's own frame back to the world: where it stands now
    wx = fr[0, 0] * S + fr[0, 1] * Tt + fr[0, 3]
    wy = fr[1, 0] * S + fr[1, 1] * Tt + fr[1, 3]
    img = _sample_points(sample, wx, wy, mtc.plain_colour(project, "roof"))
    if img is None:
        raise ValueError("There is no map there to copy.")
    piece = MapPiece(img, (float(wx.min()), float(wy.min()), float(wx.max()), float(wy.max())),
                     sample.label + OF_ITS_PLACE, sample.label, cut=place_of(sample, fr))
    if wall and walls is not None:
        walls[int(bid)] = piece
    return piece


def _faces_up(T: np.ndarray) -> bool:
    """Do the triangles *T* face up or down (a roof, a floor), rather than sideways (a wall)?"""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.linalg.norm(n, axis=1)
    return float(np.abs(n[:, 2]).sum() / max(float(area.sum()), 1e-12)) >= WALL_LIMIT


def _place_triangles(project, bid: int) -> np.ndarray:
    """The triangles that cover building *bid*'s place seen from above: its roof faces (else every face that is not
    a wall; with walls only, the box they stand in)."""
    keys = list(project.building_face_keys(int(bid)))
    for want in (["roof"], ["roof", "floor"]):
        T = face_triangles(project, bid, [fk for fk, kind in keys if kind in want])
        if len(T):
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            up = np.abs(n[:, 2]) >= WALL_LIMIT * np.linalg.norm(n, axis=1)
            if up.any():
                return T[up]
    P = face_triangles(project, bid, [fk for fk, _kind in keys]).reshape(-1, 3)
    x0, y0, x1, y1 = mtc.not_a_line((*P[:, :2].min(axis=0), *P[:, :2].max(axis=0)))
    return np.array([[(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0)], [(x0, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]])


def wall_place(project, bid: int) -> tuple | None:
    """The world box (x0, y0, x1, y1) of the photo that a wall of building *bid* takes (piece_for_face); None when the
    building is not there."""
    if project.building(int(bid)) is None or not project.building_face_keys(int(bid)):
        return None
    T = _place_triangles(project, bid)
    st = _local_st(project, T, np.full(len(T), int(bid)))
    (s0, t0), (s1, t1) = st.min(axis=0), st.max(axis=0)
    fr = frame_of(project.building(int(bid)))
    C = np.array([[s0, t0], [s1, t0], [s1, t1], [s0, t1]]) @ fr[:2, :2].T + fr[:2, 3]
    return (*(float(v) for v in C.min(axis=0)), *(float(v) for v in C.max(axis=0)))


# --------------------------------------------------------------------------- paste on a face
def face_triangles(project, bid: int, keys) -> np.ndarray:
    """(n, 3, 3) triangles of the faces *keys* of building *bid* as the model draws them now."""
    bm = project.building_mesh
    fks = getattr(bm, "face_keys", None) if bm is not None else None
    if bm is None or fks is None or not len(bm.faces):
        return np.zeros((0, 3, 3))
    m = (bm.building_ids == int(bid)) & np.isin(fks, list(keys))
    return np.asarray(bm.vertices, float)[np.asarray(bm.faces)[m]]


def fit_on(project, bid: int, keys) -> tuple | None:
    """SurfaceTexture.pinned that lays a whole picture once over faces *keys* of building *bid* (their box in the
    building's own frame), and that box's (width, height) in metres; None when the faces are not there."""
    T = face_triangles(project, bid, keys)
    if not len(T):
        return None
    st = _local_st(project, T, np.full(len(T), int(bid)))
    s0, t0 = st.min(axis=0)
    s1, t1 = st.max(axis=0)
    w, h = max(float(s1 - s0), 1e-3), max(float(t1 - t0), 1e-3)
    return (1.0 / w, 0.0, -float(s0) / w, 0.0, 1.0 / h, -float(t0) / h), (w, h)


def frame_to_face(project, bid: int, keys, to_st) -> np.ndarray | None:
    """(2, 3) affine from the metres of faces *keys* of building *bid* in the building's own frame (as pinned uv
    are laid) to other coordinates of those faces, *to_st*((n, 3) points) -> (n, 2), such as the ones the Position
    Texture tool works in. None when the faces are not there."""
    T = face_triangles(project, bid, keys)
    if not len(T):
        return None
    P = T.reshape(-1, 3)
    L = _local_st(project, T, np.full(len(T), int(bid)))
    W = np.asarray(to_st(P), float)
    A = np.column_stack([L, np.ones(len(L))])
    sol, *_ = np.linalg.lstsq(A, W, rcond=None)
    g = sol.T
    if not np.all(np.isfinite(g)) or abs(float(np.linalg.det(g[:, :2]))) < 1e-12:
        return None
    return g


def paste_on_face(project, bid: int, face_key: str, piece, name: str | None = None, *, checkpoint: bool = True,
                  include_merged: bool = True, walls: dict | None = None):
    """Lay *piece* (a MapPiece, or a picture) over the face *face_key* of building *bid*, fitted to it and glued to
    the building: moving, turning or copying the building keeps it. One undo step. Returns the SurfaceTexture.
    *walls*: see piece_for_face."""
    bid = int(bid)
    b = project.building(bid)
    if b is None:
        raise ValueError(f"There is no building #{bid}.")
    if hasattr(project, "locked_items") and bid in project.locked_items()[0]:
        raise ValueError("That building is locked: unlock it to paste on it.")
    keys = project.merged_face_keys(bid, str(face_key)) if include_merged else [str(face_key)]
    if isinstance(piece, MapPiece) and piece.place is not None:  # the map itself: this roof's own place
        piece = piece_for_face(project, bid, keys, piece.place, walls=walls)
    image = piece.image if isinstance(piece, MapPiece) else np.asarray(piece)
    label = name or (piece.name if isinstance(piece, MapPiece) else NAME)
    fit = fit_on(project, bid, keys)
    if fit is None:
        raise ValueError("That face isn't there any more: click it again.")
    pinned, (w, h) = fit
    tex = project.set_face_texture(bid, str(face_key), image, w, h, label, checkpoint=checkpoint,
                                   include_merged=include_merged)
    glued = replace(tex, pinned=pinned, cut=getattr(piece, "cut", None))
    if getattr(b, "tex_frame", None) is None:  # from now on its moves are kept: the picture goes with it
        b.tex_frame = tuple(float(v) for v in _EYE.ravel())  # no shape change, so set on the building itself
    slot = project.building_face_textures.setdefault(bid, {})
    for k in keys:
        if slot.get(k) is tex:
            slot[k] = glued
    return glued


def is_pinned(tex) -> bool:
    return getattr(tex, "pinned", None) is not None
