"""Pure NumPy/Pillow UV & homography warp engine for SketchUp's 4-Pin Texture Positioner.

Zero Qt, zero AI, 100% deterministic:
- Fixed Pins mode:
  * Pin 0 (Red — Move): translates all 4 pins uniformly
  * Pin 1 (Green — Scale / Rotate): uniform scale + rotation about Pin 0
  * Pin 2 (Blue — Vertical Scale / Shear): scales & shears V axis keeping U (Pin 0 -> Pin 1) anchored
  * Pin 3 (Yellow — Distort / Perspective): moves Pin 3 independently creating projective skew
- Free Pins mode (Shift):
  * Any of the 4 corner pins moves independently, pinning any photo/window/door directly
    onto a face's 4 corners via an exact 3x3 2D projective homography (8x8 DLT).
- Supports BOTH:
  * 3D Models (`MeshPart.uv` direct update via `compute_face_uvs`)
  * Buildings (`SurfaceTexture` face-aligned warped bake via `bake_warped_face_image`)

UV & image orientation convention (matches `texturing.py`, `map_texture_copy.py`, and VTK):
- `u` runs 0 -> 1 left-to-right (image col `0` -> `W - 1`)
- `v` runs 0 -> 1 bottom-to-top (image row `H - 1` -> `0`)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

DEFAULT_SOURCE_UVS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),  # Pin 0: Red / Origin (bottom-left)
    (1.0, 0.0),  # Pin 1: Green / U-handle (bottom-right)
    (0.0, 1.0),  # Pin 2: Blue / V-handle (top-left)
    (1.0, 1.0),  # Pin 3: Yellow / Corner (top-right)
)

# Perimeter vertex order for a non-self-intersecting quad connecting the 4 pins
QUAD_RING_ORDER: tuple[int, int, int, int] = (0, 1, 3, 2)

_MIN_EDGE_LEN = 1e-5
_MIN_CROSS_AREA = 1e-8


def _as_pin_tuple(pts) -> tuple[tuple[float, float], ...]:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape != (4, 2):
        raise ValueError(f"Expected 4 2D points with shape (4, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Pin coordinates must be finite numbers.")
    return tuple((float(arr[i, 0]), float(arr[i, 1])) for i in range(4))


@dataclass
class PinState:
    """State of the 4 interactive texture-positioning pins in face-local 2D metres `(s, t)`.

    Pin indices:
    - 0: Red / Origin       -> source UV (0, 0)
    - 1: Green / U-handle   -> source UV (1, 0)
    - 2: Blue / V-handle    -> source UV (0, 1)
    - 3: Yellow / Corner    -> source UV (1, 1)
    """

    fixed_mode: bool = True
    pins_2d: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
    )
    base_pins_2d: tuple[tuple[float, float], ...] | None = None
    source_uvs: tuple[tuple[float, float], ...] = DEFAULT_SOURCE_UVS

    def __post_init__(self) -> None:
        self.fixed_mode = bool(self.fixed_mode)
        self.pins_2d = _as_pin_tuple(self.pins_2d)
        if self.base_pins_2d is None or len(self.base_pins_2d) == 0:
            self.base_pins_2d = self.pins_2d
        else:
            self.base_pins_2d = _as_pin_tuple(self.base_pins_2d)
        self.source_uvs = _as_pin_tuple(self.source_uvs)


def default_pin_state(
    face_bounds_st: tuple[float, float, float, float],
    *,
    fixed_mode: bool = True,
    tile_size: tuple[float, float] | None = None,
    origin_st: tuple[float, float] | None = None,
) -> PinState:
    """Build a default `PinState` on `face_bounds_st = (s0, t0, s1, t1)`.

    When *tile_size* is omitted, pins fit the face 1:1 (`(s0, t0) .. (s1, t1)`).
    When *tile_size* `(tw, th)` is provided, pins span one tile starting at *origin_st*
    (or `(s0, t0)`).
    """
    s0, t0, s1, t1 = (float(v) for v in face_bounds_st)
    w = max(s1 - s0, 1e-4)
    h = max(t1 - t0, 1e-4)
    if tile_size is not None:
        tw = max(float(tile_size[0]), 1e-4)
        th = max(float(tile_size[1]), 1e-4)
        ox = s0 if origin_st is None else float(origin_st[0])
        oy = t0 if origin_st is None else float(origin_st[1])
        pins = (
            (ox, oy),
            (ox + tw, oy),
            (ox, oy + th),
            (ox + tw, oy + th),
        )
    else:
        pins = (
            (s0, t0),
            (s0 + w, t0),
            (s0, t0 + h),
            (s0 + w, t0 + h),
        )
    return PinState(
        fixed_mode=bool(fixed_mode),
        pins_2d=pins,
        base_pins_2d=pins,
        source_uvs=DEFAULT_SOURCE_UVS,
    )


def face_frame_from_normal(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal `(u_axis, v_axis, n_hat)` aligned with `texturing.box_uv`.

    - Horizontal / roof-like faces (`|nz| >= 0.5`): `u_axis` along +X, `v_axis = n_hat x u_axis`.
    - Wall-like faces (`|nz| < 0.5`): `u_axis` horizontal along `(-ny, nx, 0)`, `v_axis = n_hat x u_axis` (+Z up).
    """
    n = np.asarray(normal, dtype=np.float64).ravel()[:3]
    n_len = float(np.linalg.norm(n))
    if not math.isfinite(n_len) or n_len <= 1e-12:
        n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n_hat = n / n_len

    if abs(float(n_hat[2])) >= 0.5:
        ref_u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_raw = ref_u - float(np.dot(ref_u, n_hat)) * n_hat
        u_len = float(np.linalg.norm(u_raw))
        if u_len <= 1e-12:
            u_raw = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            u_len = 1.0
        u_axis = u_raw / u_len
        v_axis = np.cross(n_hat, u_axis)
        v_axis /= max(float(np.linalg.norm(v_axis)), 1e-12)
    else:
        u_raw = np.array([-float(n_hat[1]), float(n_hat[0]), 0.0], dtype=np.float64)
        u_len = float(np.linalg.norm(u_raw))
        if u_len <= 1e-12:
            u_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            u_axis = u_raw / u_len
        v_axis = np.cross(n_hat, u_axis)
        v_axis /= max(float(np.linalg.norm(v_axis)), 1e-12)
    return u_axis, v_axis, n_hat


def is_quad_convex(pins_2d, *, min_area: float = _MIN_CROSS_AREA) -> bool:
    """True when the 4 pins in perimeter order `(0 -> 1 -> 3 -> 2)` form a strictly convex quad."""
    pts = np.asarray(pins_2d, dtype=np.float64)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False
    ring = pts[list(QUAD_RING_ORDER)]
    crosses = []
    for i in range(4):
        e1 = ring[(i + 1) % 4] - ring[i]
        e2 = ring[(i + 2) % 4] - ring[(i + 1) % 4]
        crosses.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    if all(c > min_area for c in crosses):
        return True
    if all(c < -min_area for c in crosses):
        return True
    return False


def _hartley_norm(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic 2D Hartley normalization matrix `T` and normalized points."""
    mean = pts.mean(axis=0)
    shifted = pts - mean
    rms = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = math.sqrt(2.0) / rms if rms > 1e-12 else 1.0
    T = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    normed = shifted * scale
    return T, normed


def solve_homography_2d(src_pts, dst_pts) -> np.ndarray:
    """Solve the exact 3x3 2D projective homography `H` mapping `src_pts -> dst_pts`.

    Uses Hartley-normalized 8x8 DLT linear system (with homogeneous SVD fallback when
    `h_8 == 0`). Pure NumPy with zero external dependencies.

    Raises `ValueError` if fewer than 4 points are given or points are degenerate/collinear.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 2 or dst.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) point arrays, got {src.shape} and {dst.shape}")
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Need at least 4 matching 2D point pairs to solve a homography.")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Homography point coordinates must be finite.")

    T_src, s = _hartley_norm(src)
    T_dst, d = _hartley_norm(dst)

    n = len(s)
    A = np.zeros((2 * n, 8), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)
    for i in range(n):
        x, y = s[i, 0], s[i, 1]
        u, v = d[i, 0], d[i, 1]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v]
        b[2 * i + 1] = v

    H_norm: np.ndarray | None = None
    if n == 4:
        try:
            cond = float(np.linalg.cond(A))
            if math.isfinite(cond) and cond < 1e11:
                h = np.linalg.solve(A, b)
                H_norm = np.array(
                    [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
                    dtype=np.float64,
                )
        except np.linalg.LinAlgError:
            H_norm = None

    if H_norm is None:
        # Homogeneous 2N x 9 DLT via SVD (handles both overdetermined N > 4 and h_8 == 0)
        M = np.zeros((2 * n, 9), dtype=np.float64)
        for i in range(n):
            x, y = s[i, 0], s[i, 1]
            u, v = d[i, 0], d[i, 1]
            M[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, -u]
            M[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, -v]
        _u_svd, sv, vt = np.linalg.svd(M, full_matrices=True)
        if len(sv) < 8 or sv[7] <= 1e-12 * max(sv[0], 1.0):
            raise ValueError("Degenerate or collinear points: cannot solve 2D homography.")
        H_norm = vt[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    det = abs(float(np.linalg.det(H)))
    if not math.isfinite(det) or det <= 1e-18:
        raise ValueError("Singular 2D homography matrix.")

    if abs(float(H[2, 2])) > 1e-12:
        H = H / float(H[2, 2])
    else:
        norm = float(np.linalg.norm(H))
        if norm > 0.0:
            H = H / norm
    return np.ascontiguousarray(H, dtype=np.float64)


def apply_fixed_pin_drag(state: PinState, pin_index: int, new_st: tuple[float, float]) -> PinState:
    """Apply a SketchUp Fixed-Pin drag to *pin_index* (`0..3`) moved to *new_st* `(s, t)`.

    - Pin 0 (Red — Move): translates all 4 pins by `(ds, dt)`.
    - Pin 1 (Green — Scale / Rotate): uniformly scales & rotates all 4 pins around Pin 0.
    - Pin 2 (Blue — Vertical Scale / Shear): moves Pin 2 relative to Pin 0, scaling/shearing
      the V axis while keeping the U axis (`Pin 0 -> Pin 1`) anchored.
    - Pin 3 (Yellow — Distort / Perspective): moves Pin 3 independently creating projective skew.

    Returns a new `PinState` (returns unchanged *state* if the drag would collapse the quad).
    """
    idx = int(pin_index)
    if idx not in (0, 1, 2, 3):
        raise ValueError(f"pin_index must be 0..3, got {pin_index!r}")
    target = np.array([float(new_st[0]), float(new_st[1])], dtype=np.float64)
    if not np.all(np.isfinite(target)):
        return state

    pts = np.asarray(state.pins_2d, dtype=np.float64)
    p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]

    if idx == 0:
        # Red — Move: translate all 4 pins by delta
        delta = target - p0
        new_pts = pts + delta[None, :]
        return replace(state, pins_2d=_as_pin_tuple(new_pts))

    if idx == 1:
        # Green — Scale + Rotate uniformly around Pin 0 (Red)
        v_old = p1 - p0
        v_new = target - p0
        old_sq = float(np.dot(v_old, v_old))
        new_len = float(np.linalg.norm(v_new))
        if old_sq <= _MIN_EDGE_LEN ** 2 or new_len <= _MIN_EDGE_LEN:
            return state
        a = float(np.dot(v_old, v_new)) / old_sq
        b = float(v_old[0] * v_new[1] - v_old[1] * v_new[0]) / old_sq
        sim = np.array([[a, -b], [b, a]], dtype=np.float64)
        new_pts = p0[None, :] + (pts - p0[None, :]) @ sim.T
        if not is_quad_convex(new_pts):
            return state
        return replace(state, pins_2d=_as_pin_tuple(new_pts))

    if idx == 2:
        # Blue — Vertical Scale / Shear keeping U (Pin 0 -> Pin 1) anchored
        eu = p1 - p0
        ev_old = p2 - p0
        ev_new = target - p0
        eu_len = float(np.linalg.norm(eu))
        ev_new_len = float(np.linalg.norm(ev_new))
        if eu_len <= _MIN_EDGE_LEN or ev_new_len <= _MIN_EDGE_LEN:
            return state
        # Reject near-collinear U and V'
        cross_new = float(eu[0] * ev_new[1] - eu[1] * ev_new[0])
        if abs(cross_new) <= _MIN_EDGE_LEN * eu_len:
            return state
        # Express p3 - p0 in the old (eu, ev_old) basis so any existing perspective ratio
        # is cleanly sheared/scaled along V; for a parallelogram alpha = beta = 1 => p3' = p1 + ev_new.
        det_old = float(eu[0] * ev_old[1] - eu[1] * ev_old[0])
        if abs(det_old) > _MIN_CROSS_AREA:
            d3 = p3 - p0
            alpha = float(d3[0] * ev_old[1] - d3[1] * ev_old[0]) / det_old
            beta = float(eu[0] * d3[1] - eu[1] * d3[0]) / det_old
            new_p3 = p0 + alpha * eu + beta * ev_new
        else:
            new_p3 = p3 + (target - p2)
        new_pts = np.array([p0, p1, target, new_p3], dtype=np.float64)
        if not is_quad_convex(new_pts):
            return state
        return replace(state, pins_2d=_as_pin_tuple(new_pts))

    # Pin 3 (Yellow — Distort / Perspective): move Pin 3 independently
    new_pts = pts.copy()
    new_pts[3] = target
    if not is_quad_convex(new_pts):
        return state
    return replace(state, pins_2d=_as_pin_tuple(new_pts))


def apply_free_pin_drag(state: PinState, pin_index: int, new_st: tuple[float, float]) -> PinState:
    """Apply a SketchUp Free-Pin drag moving any of the 4 corner pins independently."""
    idx = int(pin_index)
    if idx not in (0, 1, 2, 3):
        raise ValueError(f"pin_index must be 0..3, got {pin_index!r}")
    target = np.array([float(new_st[0]), float(new_st[1])], dtype=np.float64)
    if not np.all(np.isfinite(target)):
        return state
    new_pts = np.asarray(state.pins_2d, dtype=np.float64).copy()
    new_pts[idx] = target
    if not is_quad_convex(new_pts):
        return state
    return replace(state, pins_2d=_as_pin_tuple(new_pts))


def compute_face_uvs(pts_2d: np.ndarray, state: PinState) -> np.ndarray:
    """Map face-local 2D `(s, t)` vertices through the inverse homography `H^-1` to `(u, v)`.

    Since `H` maps `state.source_uvs -> state.pins_2d`, `H^-1` maps `state.pins_2d -> state.source_uvs`
    so every pin `(s, t)` lands on its exact texture corner `(u, v)`.
    """
    pts = np.asarray(pts_2d, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    single = pts.ndim == 1
    pts2 = np.atleast_2d(pts)[:, :2]

    H = solve_homography_2d(state.source_uvs, state.pins_2d)
    H_inv = np.linalg.inv(H)

    s = pts2[:, 0]
    t = pts2[:, 1]
    den = H_inv[2, 0] * s + H_inv[2, 1] * t + H_inv[2, 2]
    safe_den = np.where(np.abs(den) < 1e-12, np.where(den < 0.0, -1e-12, 1e-12), den)
    u = (H_inv[0, 0] * s + H_inv[0, 1] * t + H_inv[0, 2]) / safe_den
    v = (H_inv[1, 0] * s + H_inv[1, 1] * t + H_inv[1, 2]) / safe_den
    out = np.ascontiguousarray(np.column_stack([u, v]), dtype=np.float64)
    return out[0] if single else out


def estimate_pins_from_uvs(
    pts_2d: np.ndarray,
    uvs: np.ndarray | None,
    face_bounds_st: tuple[float, float, float, float],
    *,
    fixed_mode: bool = True,
) -> PinState:
    """Recover a reasonable initial `PinState` from existing vertex UVs, else 1:1 face fit.

    Used when starting Texture Position on a 3D model part that already has custom UVs so the
    pins appear at the texture's current placement without a visual jump.
    """
    fallback = default_pin_state(face_bounds_st, fixed_mode=fixed_mode)
    if uvs is None:
        return fallback
    pts = np.asarray(pts_2d, dtype=np.float64)
    uv = np.asarray(uvs, dtype=np.float64)
    if pts.ndim != 2 or uv.ndim != 2 or len(pts) < 3 or len(pts) != len(uv):
        return fallback
    if not (np.all(np.isfinite(pts[:, :2])) and np.all(np.isfinite(uv[:, :2]))):
        return fallback

    # Least-squares affine fit: [u, v, 1] -> [s, t]
    A = np.column_stack([uv[:, 0], uv[:, 1], np.ones(len(uv), dtype=np.float64)])
    coef, _res, rank, _sv = np.linalg.lstsq(A, pts[:, :2], rcond=None)
    if rank < 3:
        return fallback
    # Verify fit residual is small relative to face span
    pred = A @ coef
    s0, t0, s1, t1 = (float(v) for v in face_bounds_st)
    span = max(math.hypot(s1 - s0, t1 - t0), 1e-4)
    rms_err = float(np.sqrt(np.mean(np.sum((pred - pts[:, :2]) ** 2, axis=1))))
    if rms_err > 0.05 * span:
        return fallback

    # Shift integer tile offset so pin 0 (0, 0) sits closest to the face's bottom-left (s0, t0)
    M = coef[:2, :].T  # 2x2: du, dv -> ds, dt
    if abs(float(np.linalg.det(M))) <= 1e-10:
        return fallback
    uv_bl = np.linalg.solve(M, np.array([s0, t0]) - coef[2, :])
    ku = math.floor(float(uv_bl[0]) + 1e-6)
    kv = math.floor(float(uv_bl[1]) + 1e-6)
    corners_uv = np.array(
        [[ku, kv], [ku + 1.0, kv], [ku, kv + 1.0], [ku + 1.0, kv + 1.0]],
        dtype=np.float64,
    )
    pins = corners_uv @ coef[:2, :] + coef[2, :]
    if not is_quad_convex(pins):
        return fallback

    # Keep pins comfortable to see & grab on the face (not tiny sub-pixel or kilometres away)
    e1 = float(np.linalg.norm(pins[1] - pins[0]))
    e2 = float(np.linalg.norm(pins[2] - pins[0]))
    if min(e1, e2) < 0.05 * span or max(e1, e2) > 3.0 * span:
        return fallback

    pins_t = _as_pin_tuple(pins)
    return PinState(
        fixed_mode=bool(fixed_mode),
        pins_2d=pins_t,
        base_pins_2d=pins_t,
        source_uvs=DEFAULT_SOURCE_UVS,
    )


def _to_rgb_uint8(src_image) -> np.ndarray:
    """Normalize grayscale / RGB / RGBA image arrays to contiguous `(H, W, 3)` uint8 RGB."""
    arr = np.asarray(src_image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    if arr.dtype != np.uint8:
        f = arr.astype(np.float32)
        if f.size and float(np.nanmax(f)) <= 1.0 and float(np.nanmin(f)) >= 0.0:
            f = f * 255.0
        arr = np.clip(np.nan_to_num(f, nan=0.0), 0.0, 255.0).astype(np.uint8)

    if arr.ndim == 3 and arr.shape[2] == 4:
        if np.all(arr[..., 3] == 255):
            arr = arr[..., :3]
        else:
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            rgb = arr[..., :3].astype(np.float32) * alpha + 240.0 * (1.0 - alpha)
            arr = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr, dtype=np.uint8)


def bake_warped_face_image(
    src_image: np.ndarray,
    face_bounds_st: tuple[float, float, float, float],
    state: PinState,
    out_px: int = 512,
    *,
    repeat: bool = True,
) -> np.ndarray:
    """Bake the positioned/rotated/scaled/perspective-warped texture into an exact face-aligned RGB image.

    Output convention matches `texturing.box_uv`, `automodel.tiled_for_world_uv`, and VTK:
    - Row `0` is top (`t = t1`), row `out_h - 1` is bottom (`t = t0`)
    - Col `0` is left (`s = s0`), col `out_w - 1` is right (`s = s1`)

    Fast vectorized NumPy bilinear sampling (< 25 ms for 512x512).
    """
    src = _to_rgb_uint8(src_image)
    if src.ndim != 3 or src.shape[0] < 1 or src.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D/3D image, got shape {src.shape}")
    src_h, src_w = src.shape[:2]

    s0, t0, s1, t1 = (float(v) for v in face_bounds_st)
    w_m = max(s1 - s0, 1e-6)
    h_m = max(t1 - t0, 1e-6)

    cap = max(4, int(out_px))
    if w_m >= h_m:
        out_w = cap
        out_h = max(4, int(round(cap * (h_m / w_m))))
    else:
        out_h = cap
        out_w = max(4, int(round(cap * (w_m / h_m))))

    H = solve_homography_2d(state.source_uvs, state.pins_2d)
    H_inv = np.linalg.inv(H)
    # Shift into face-origin coordinates in float64 first so large UTM coordinates keep sub-pixel precision
    T_shift = np.array([[1.0, 0.0, s0], [0.0, 1.0, t0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_local = H_inv @ T_shift

    # Pixel centres relative to (s0, t0) (row 0 = top t1 -> dt=h_m, col 0 = left s0 -> ds=0)
    ds = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * np.float32(w_m / out_w)
    dt = np.float32(h_m) - (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * np.float32(h_m / out_h)

    h00, h01, h02 = np.float32(H_local[0, 0]), np.float32(H_local[0, 1]), np.float32(H_local[0, 2])
    h10, h11, h12 = np.float32(H_local[1, 0]), np.float32(H_local[1, 1]), np.float32(H_local[1, 2])
    h20, h21, h22 = np.float32(H_local[2, 0]), np.float32(H_local[2, 1]), np.float32(H_local[2, 2])

    # Pre-scale numerator terms in 1D before 2D broadcasting (saves 6 full-frame ops)
    is_affine = abs(float(h20)) < 1e-8 and abs(float(h21)) < 1e-8
    if is_affine:
        inv_d = np.float32(1.0 / (float(h22) if abs(float(h22)) > 1e-7 else 1e-7))
        u_col = (h00 * inv_d) * ds
        u_row = (h01 * inv_d) * dt + (h02 * inv_d)
        v_col = (h10 * inv_d) * ds
        v_row = (h11 * inv_d) * dt + (h12 * inv_d)
        sc = (u_col * np.float32(src_w))[None, :] + (u_row * np.float32(src_w) - np.float32(0.5))[:, None]
        sr = (-v_col * np.float32(src_h))[None, :] + ((np.float32(1.0) - v_row) * np.float32(src_h) - np.float32(0.5))[:, None]
    else:
        den = (h20 * ds)[None, :] + (h21 * dt + h22)[:, None]
        den = np.where(np.abs(den) < np.float32(1e-7), np.float32(1e-7), den)
        inv_den = np.float32(1.0) / den
        u = ((h00 * ds)[None, :] + (h01 * dt + h02)[:, None]) * inv_den
        v = ((h10 * ds)[None, :] + (h11 * dt + h12)[:, None]) * inv_den
        sc = u * np.float32(src_w) - np.float32(0.5)
        sr = (np.float32(1.0) - v) * np.float32(src_h) - np.float32(0.5)

    if repeat:
        fc_f = np.floor(sc)
        fr_f = np.floor(sr)
        fc = (sc - fc_f).ravel()[:, None]
        fr = (sr - fr_f).ravel()[:, None]
        c0 = (fc_f.astype(np.int32) % src_w).ravel()
        r0 = (fr_f.astype(np.int32) % src_h).ravel()
        c1 = c0 + 1
        c1[c1 == src_w] = 0
        r1 = r0 + 1
        r1[r1 == src_h] = 0
    else:
        np.clip(sc, np.float32(0.0), np.float32(src_w - 1), out=sc)
        np.clip(sr, np.float32(0.0), np.float32(src_h - 1), out=sr)
        fc_f = np.floor(sc)
        fr_f = np.floor(sr)
        fc = (sc - fc_f).ravel()[:, None]
        fr = (sr - fr_f).ravel()[:, None]
        c0 = fc_f.astype(np.int32).ravel()
        r0 = fr_f.astype(np.int32).ravel()
        c1 = np.minimum(c0 + 1, src_w - 1)
        r1 = np.minimum(r0 + 1, src_h - 1)

    r0 *= src_w
    r1 *= src_w
    src_f = src.reshape(-1, 3).astype(np.float32)

    n_px = out_h * out_w
    top = np.empty((n_px, 3), dtype=np.float32)
    bot = np.empty((n_px, 3), dtype=np.float32)
    tmp = np.empty((n_px, 3), dtype=np.float32)
    idx = np.empty(n_px, dtype=np.int32)

    np.add(r0, c0, out=idx)
    np.take(src_f, idx, axis=0, out=top)
    np.add(r0, c1, out=idx)
    np.take(src_f, idx, axis=0, out=tmp)
    tmp -= top
    tmp *= fc
    top += tmp

    np.add(r1, c0, out=idx)
    np.take(src_f, idx, axis=0, out=bot)
    np.add(r1, c1, out=idx)
    np.take(src_f, idx, axis=0, out=tmp)
    tmp -= bot
    tmp *= fc
    bot += tmp

    bot -= top
    bot *= fr
    top += bot

    top += np.float32(0.5)
    np.clip(top, 0.0, 255.0, out=top)
    return np.ascontiguousarray(top.astype(np.uint8).reshape(out_h, out_w, 3))
