"""First-person Walk & Fly game-style exploration camera engine for Present mode.

100% offline, pure-NumPy kinematic camera controller supporting:
- Walk mode: eye-level horizontal movement with inertia, jump & gravity, solid
  triangle collision (walkable roofs/floors/stairs/escalators/ramps + smooth
  wall-slide against solid walls/facades/balustrades), and escalator/travelator
  riding when animated.
- Fly mode: unconstrained 3D free flight along the look direction plus vertical
  climb/dive, smooth mouse-look, and sprint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# --------------------------------------------------------------------------- constants
MODES = ("walk", "fly")
EYE_HEIGHT_M = 1.68  # human eye height above ground/floor in Walk mode
SPEED_PRESETS = (("Slow", 2.0), ("Normal", 5.5), ("Fast", 14.0))  # m/s
SPEED_MIN = 0.5
SPEED_MAX = 40.0
SPRINT_MULT = 2.4
PITCH_MIN_DEG = -85.0
PITCH_MAX_DEG = 85.0
GRAVITY_MPS2 = 16.0
JUMP_SPEED_MPS = 5.4
ACCEL_RATE = 14.0
DAMP_RATE = 12.0

STEP_UP_M = 0.65       # max step height the walker climbs seamlessly (stairs, escalators, curbs)
PLAYER_RADIUS_M = 0.30 # horizontal capsule radius against solid walls/facades/balustrades
WALKABLE_NZ = 0.45     # triangle |normal_z| >= this is a walkable floor/roof/ramp/step (~63 deg max slope)

_STEP_UP_RATE = 22.0   # smooth vertical lerp rate for stairs/ramps/terrain in Walk mode
_DROP_STEP_MAX = 0.75  # drops larger than this transition to gravity free-fall (non-collider mode)
_COLLIDER_DROP_STEP_MAX = 0.35  # drops larger than this transition to gravity free-fall (solid collider mode)
_WALKABLE_FLOOR_CLEARANCE = STEP_UP_M
_TERRAIN_CACHE: dict[int, tuple] = {}
_TERRAIN_CACHE_LIMIT = 32
_COLLIDER_CACHE: dict[int, tuple] = {}
_COLLIDER_CACHE_LIMIT = 16


def _wrap_deg(angle: float) -> float:
    """Wrap angle in degrees to (-180.0, 180.0]."""
    wrapped = ((float(angle) + 180.0) % 360.0) - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


@dataclass
class ExploreInput:
    """Per-frame control state for the first-person exploration camera."""

    forward: float = 0.0  # +1 (W/Up) .. -1 (S/Down)
    right: float = 0.0    # +1 (D/Right) .. -1 (A/Left)
    up: float = 0.0       # +1 (Space/E) .. -1 (Q/C/Ctrl)
    sprint: bool = False  # Shift held
    jump: bool = False    # Space tapped/held in Walk mode


@dataclass
class ExploreCamera:
    """First-person exploration camera with smooth game-like inertia in Walk and Fly modes.

    Orientation convention (right-handed, Z-up):
    - ``yaw_deg = 0`` looks along ``+Y`` (North); ``yaw_deg = +90`` looks along ``+X`` (East).
    - ``pitch_deg`` is elevation in degrees above/below horizon, clamped to
      ``[PITCH_MIN_DEG, PITCH_MAX_DEG]``.
    """

    pos: np.ndarray
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    mode: str = "walk"
    speed: float = 5.5
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vz_jump: float = 0.0
    on_ground: bool = True
    eye_height: float = EYE_HEIGHT_M

    def __post_init__(self) -> None:
        self.pos = np.array(self.pos, dtype=np.float64).reshape(3)
        self.vel = (
            np.zeros(3, dtype=np.float64)
            if self.vel is None
            else np.array(self.vel, dtype=np.float64).reshape(3)
        )
        m = str(self.mode).strip().lower()
        if m not in MODES:
            raise ValueError(f"Unknown explore mode {self.mode!r}; expected one of {MODES}")
        self.mode = m
        self.yaw_deg = _wrap_deg(self.yaw_deg)
        self.pitch_deg = _clamp(self.pitch_deg, PITCH_MIN_DEG, PITCH_MAX_DEG)
        self.speed = _clamp(self.speed, SPEED_MIN, SPEED_MAX)
        self.vz_jump = float(self.vz_jump)
        self.on_ground = bool(self.on_ground)
        self.eye_height = max(0.1, float(self.eye_height))

    # ------------------------------------------------------------------ basis vectors
    def forward_vector(self) -> np.ndarray:
        """Unit 3D look direction from ``(yaw_deg, pitch_deg)``."""
        yr = math.radians(self.yaw_deg)
        pr = math.radians(self.pitch_deg)
        cp = math.cos(pr)
        return np.array(
            [math.sin(yr) * cp, math.cos(yr) * cp, math.sin(pr)],
            dtype=np.float64,
        )

    def horizontal_forward(self) -> np.ndarray:
        """Unit horizontal forward vector ``(fx, fy, 0)`` from ``yaw_deg``."""
        yr = math.radians(self.yaw_deg)
        return np.array([math.sin(yr), math.cos(yr), 0.0], dtype=np.float64)

    def right_vector(self) -> np.ndarray:
        """Unit horizontal right vector perpendicular to ``horizontal_forward`` and ``+Z``."""
        yr = math.radians(self.yaw_deg)
        return np.array([math.cos(yr), -math.sin(yr), 0.0], dtype=np.float64)

    def focal_point(self, dist: float = 10.0) -> np.ndarray:
        """Point ``dist`` metres in front of the eye along ``forward_vector()``."""
        return self.pos + self.forward_vector() * float(dist)

    # ------------------------------------------------------------------ controls
    def look_delta(self, dx_px: float, dy_px: float, sensitivity: float = 0.22) -> None:
        """Apply mouse-look delta in pixels: ``+dx`` turns right, ``+dy`` looks down."""
        sens = float(sensitivity)
        self.yaw_deg = _wrap_deg(self.yaw_deg + float(dx_px) * sens)
        self.pitch_deg = _clamp(self.pitch_deg - float(dy_px) * sens, PITCH_MIN_DEG, PITCH_MAX_DEG)

    def set_mode(self, mode: str, ground_z: float | None = None) -> None:
        """Switch between ``'walk'`` and ``'fly'`` modes cleanly."""
        m = str(mode).strip().lower()
        if m not in MODES:
            raise ValueError(f"Unknown explore mode {mode!r}; expected one of {MODES}")
        self.mode = m
        self.vz_jump = 0.0
        self.vel[2] = 0.0
        if m == "walk":
            if ground_z is not None and math.isfinite(float(ground_z)):
                self.pos[2] = float(ground_z) + self.eye_height
                self.on_ground = True
            else:
                # Preserve pos[2] and let gravity/ground landing drop smoothly onto whatever surface is below.
                self.on_ground = False
        else:
            self.on_ground = False

    def adjust_speed(self, factor: float) -> float:
        """Multiply base speed by ``factor``, clamped to ``[SPEED_MIN, SPEED_MAX]``."""
        self.speed = _clamp(self.speed * float(factor), SPEED_MIN, SPEED_MAX)
        return self.speed

    # ------------------------------------------------------------------ simulation tick
    def step(
        self,
        inp: ExploreInput | None,
        dt: float,
        ground_z_fn: Callable[[float, float, float], float] | None = None,
        *,
        collider: "SceneCollider | None" = None,
        carry_vel: np.ndarray | None = None,
    ) -> bool:
        """Advance camera kinematics by ``dt`` seconds. Returns ``True`` if state changed."""
        dt = max(0.0, min(float(dt), 0.10))
        if dt <= 0.0:
            return False
        if inp is None:
            inp = ExploreInput()

        prev_pos = self.pos.copy()
        prev_vel = self.vel.copy()
        prev_vz = self.vz_jump

        carry: np.ndarray | None = None
        has_carry = False
        if carry_vel is not None:
            try:
                c_arr = np.asarray(carry_vel, dtype=np.float64).reshape(-1)
                if c_arr.size >= 3 and np.all(np.isfinite(c_arr[:3])):
                    carry = c_arr[:3]
                    has_carry = float(np.linalg.norm(carry)) > 1e-6
            except Exception:
                carry = None
                has_carry = False

        max_speed = self.speed * (SPRINT_MULT if inp.sprint else 1.0)

        if self.mode == "walk":
            fwd = self.horizontal_forward()
            right = self.right_vector()
            move_xy = float(inp.forward) * fwd[:2] + float(inp.right) * right[:2]
            mag = float(np.linalg.norm(move_xy))
            if mag > 1.0:
                move_xy = move_xy / mag
            target_vxy = move_xy * max_speed

            rate = ACCEL_RATE if mag > 1e-6 else DAMP_RATE
            alpha = 1.0 - math.exp(-rate * dt)
            self.vel[:2] = self.vel[:2] + (target_vxy - self.vel[:2]) * alpha
            if mag <= 1e-6 and float(np.linalg.norm(self.vel[:2])) < 1e-4:
                self.vel[:2] = 0.0

            disp_xy = self.vel[:2] * dt
            if has_carry and carry is not None:
                disp_xy = disp_xy + carry[:2] * dt

            if collider is not None:
                cur_foot_z = float(self.pos[2]) - self.eye_height
                disp_len = float(np.linalg.norm(disp_xy))
                n_sub = max(1, min(8, int(math.ceil(disp_len / 0.30)))) if disp_len > 0.30 else 1
                cx = float(self.pos[0])
                cy = float(self.pos[1])
                sub_foot_z = cur_foot_z
                blocked_push = np.zeros(2, dtype=np.float64)
                step_dx = float(disp_xy[0]) / n_sub
                step_dy = float(disp_xy[1]) / n_sub
                for _ in range(n_sub):
                    tx = cx + step_dx
                    ty = cy + step_dy
                    rx, ry = collider.resolve_horizontal(
                        cx,
                        cy,
                        tx,
                        ty,
                        sub_foot_z,
                        radius=PLAYER_RADIUS_M,
                        step_up=STEP_UP_M,
                        eye_height=self.eye_height,
                    )
                    blocked_push[0] += rx - tx
                    blocked_push[1] += ry - ty
                    cx, cy = rx, ry
                    if self.on_ground and n_sub > 1:
                        sub_gz = collider.ground_z(cx, cy, sub_foot_z)
                        if sub_gz > sub_foot_z:
                            sub_foot_z = sub_gz

                self.pos[0] = cx
                self.pos[1] = cy
                push_len = float(np.linalg.norm(blocked_push))
                if push_len > 1e-6:
                    n_push = blocked_push / push_len
                    vn = float(np.dot(self.vel[:2], n_push))
                    if vn < 0.0:
                        self.vel[:2] = self.vel[:2] - vn * n_push

                gz = collider.ground_z(float(self.pos[0]), float(self.pos[1]), sub_foot_z)
                drop_max = _COLLIDER_DROP_STEP_MAX
            else:
                self.pos[:2] = self.pos[:2] + disp_xy
                gz = 0.0
                if ground_z_fn is not None:
                    try:
                        sampled = float(ground_z_fn(float(self.pos[0]), float(self.pos[1]), float(self.pos[2])))
                        if math.isfinite(sampled):
                            gz = sampled
                    except Exception:
                        gz = 0.0
                drop_max = _DROP_STEP_MAX

            target_z = gz + self.eye_height

            if inp.jump and self.on_ground:
                self.vz_jump = JUMP_SPEED_MPS
                self.on_ground = False

            if not self.on_ground or self.vz_jump > 0.0:
                self.vz_jump -= GRAVITY_MPS2 * dt
                self.pos[2] += self.vz_jump * dt
                if self.pos[2] <= target_z and self.vz_jump <= 0.0:
                    self.pos[2] = target_z
                    self.vz_jump = 0.0
                    self.on_ground = True
            elif has_carry and carry is not None and abs(float(carry[2])) > 1e-5:
                # Smoothly ride a sloped animated escalator/travelator along its exact velocity vector,
                # tethered to the solid static step collider so walking while riding or exiting landings is seamless.
                self.pos[2] += float(carry[2]) * dt
                dz = target_z - float(self.pos[2])
                if dz < -0.55:
                    self.on_ground = False
                    self.vz_jump = -GRAVITY_MPS2 * dt
                    self.pos[2] += self.vz_jump * dt
                    if self.pos[2] <= target_z:
                        self.pos[2] = target_z
                        self.vz_jump = 0.0
                        self.on_ground = True
                elif abs(dz) > 0.22:
                    step_alpha = 1.0 - math.exp(-_STEP_UP_RATE * dt)
                    self.pos[2] += dz * step_alpha
            else:
                dz = target_z - float(self.pos[2])
                if abs(dz) <= 1e-4:
                    self.pos[2] = target_z
                elif dz < -drop_max:
                    self.on_ground = False
                    self.vz_jump = -GRAVITY_MPS2 * dt
                    self.pos[2] += self.vz_jump * dt
                    if self.pos[2] <= target_z:
                        self.pos[2] = target_z
                        self.vz_jump = 0.0
                        self.on_ground = True
                else:
                    step_alpha = 1.0 - math.exp(-_STEP_UP_RATE * dt)
                    self.pos[2] += dz * step_alpha
                    if collider is not None and dz > 0.0 and (target_z - float(self.pos[2])) > 0.18:
                        self.pos[2] = target_z - 0.18
                    if abs(target_z - float(self.pos[2])) < 1e-3:
                        self.pos[2] = target_z

            self.vel[2] = self.vz_jump
        else:
            fwd = self.forward_vector()
            right = self.right_vector()
            move = (
                float(inp.forward) * fwd
                + float(inp.right) * right
                + float(inp.up) * np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            mag = float(np.linalg.norm(move))
            if mag > 1.0:
                move = move / mag
            target_vel = move * max_speed

            rate = ACCEL_RATE if mag > 1e-6 else DAMP_RATE
            alpha = 1.0 - math.exp(-rate * dt)
            self.vel = self.vel + (target_vel - self.vel) * alpha
            if mag <= 1e-6 and float(np.linalg.norm(self.vel)) < 1e-4:
                self.vel[:] = 0.0

            self.pos = self.pos + self.vel * dt
            self.vz_jump = 0.0
            self.on_ground = False

        pos_moved = float(np.linalg.norm(self.pos - prev_pos)) > 1e-6
        vel_changed = float(np.linalg.norm(self.vel - prev_vel)) > 1e-6
        vz_changed = abs(self.vz_jump - prev_vz) > 1e-6
        still_active = (
            float(np.linalg.norm(self.vel)) > 1e-5
            or (self.mode == "walk" and not self.on_ground)
            or (self.mode == "walk" and has_carry)
        )
        return bool(pos_moved or vel_changed or vz_changed or still_active)


# --------------------------------------------------------------------------- constructors
def from_camera_vectors(
    position,
    focal_point,
    *,
    mode: str = "fly",
    speed: float = 5.5,
) -> ExploreCamera:
    """Create an ``ExploreCamera`` matching an existing camera's position and focal point."""
    pos = np.asarray(position, dtype=np.float64).reshape(3).copy()
    focal = np.asarray(focal_point, dtype=np.float64).reshape(3)
    d = focal - pos
    dist = float(np.linalg.norm(d))
    if dist > 1e-9:
        u = d / dist
        pitch_deg = _clamp(math.degrees(math.asin(_clamp(float(u[2]), -1.0, 1.0))), PITCH_MIN_DEG, PITCH_MAX_DEG)
        horiz = math.hypot(float(u[0]), float(u[1]))
        yaw_deg = math.degrees(math.atan2(float(u[0]), float(u[1]))) if horiz > 1e-9 else 0.0
    else:
        yaw_deg = 0.0
        pitch_deg = 0.0
    m = str(mode).strip().lower()
    return ExploreCamera(
        pos=pos,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        mode=m,
        speed=speed,
        on_ground=(m == "walk"),
    )


# --------------------------------------------------------------------------- scene & ground helpers
def _is_terrain_model(model) -> bool:
    src = str(getattr(model, "source", ""))
    return src.startswith("sandbox:") or src == "auto:terrain"


def _hidden_layers(prj) -> set[str]:
    layers = getattr(prj, "layers", None)
    if not layers:
        return set()
    return {str(lay.name) for lay in layers if not getattr(lay, "visible", True)}


def _project_ground_z(prj, x: float | None = None, y: float | None = None) -> float:
    if prj is None:
        return 0.0
    gz_fn = getattr(prj, "ground_z", None)
    if not callable(gz_fn):
        return 0.0
    try:
        if x is not None and y is not None:
            try:
                val = float(gz_fn((float(x), float(y))))
            except TypeError:
                val = float(gz_fn())
        else:
            val = float(gz_fn())
        return val if math.isfinite(val) else 0.0
    except Exception:
        return 0.0


def _terrain_signature(model) -> tuple:
    parts = getattr(model, "parts", ())
    mat = getattr(model, "matrix", None)
    mat_bytes = np.asarray(mat, dtype=np.float64).tobytes() if mat is not None else b""
    psig = []
    for p in parts:
        v = getattr(p, "vertices", None)
        f = getattr(p, "faces", None)
        nv = len(v) if v is not None else 0
        nf = len(f) if f is not None else 0
        v0 = (float(v[0, 0]), float(v[0, 1]), float(v[0, 2])) if nv else ()
        v1 = (float(v[-1, 0]), float(v[-1, 1]), float(v[-1, 2])) if nv else ()
        psig.append((id(v), id(f), nv, nf, v0, v1))
    return (mat_bytes, tuple(psig))


def _terrain_accel(model):
    """Build or retrieve cached triangle XY bounds & barycentric denominators for a terrain model."""
    mid = id(model)
    sig = _terrain_signature(model)
    cached = _TERRAIN_CACHE.get(mid)
    if cached is not None and cached[0] == sig:
        return cached[1]

    if hasattr(model, "world_mesh"):
        V, F = model.world_mesh()
    else:
        V_list, F_list, base = [], [], 0
        for _name, v, f, *_ in model.world_parts():
            v_arr = np.asarray(v, dtype=np.float64)
            f_arr = np.asarray(f, dtype=np.int64)
            if len(v_arr) and len(f_arr):
                V_list.append(v_arr)
                F_list.append(f_arr + base)
                base += len(v_arr)
        if V_list:
            V = np.vstack(V_list)
            F = np.vstack(F_list)
        else:
            V = np.zeros((0, 3), dtype=np.float64)
            F = np.zeros((0, 3), dtype=np.int64)

    if len(V) == 0 or len(F) == 0:
        data = None
    else:
        V = np.asarray(V, dtype=np.float64)
        F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
        tri = V[F]  # (N, 3, 3)
        ax = np.ascontiguousarray(tri[:, 0, 0])
        ay = np.ascontiguousarray(tri[:, 0, 1])
        az = np.ascontiguousarray(tri[:, 0, 2])
        bx = np.ascontiguousarray(tri[:, 1, 0])
        by = np.ascontiguousarray(tri[:, 1, 1])
        bz = np.ascontiguousarray(tri[:, 1, 2])
        cx = np.ascontiguousarray(tri[:, 2, 0])
        cy = np.ascontiguousarray(tri[:, 2, 1])
        cz = np.ascontiguousarray(tri[:, 2, 2])
        txmin = np.minimum(np.minimum(ax, bx), cx)
        txmax = np.maximum(np.maximum(ax, bx), cx)
        tymin = np.minimum(np.minimum(ay, by), cy)
        tymax = np.maximum(np.maximum(ay, by), cy)
        v0x = cx - ax
        v0y = cy - ay
        v1x = bx - ax
        v1y = by - ay
        denom = v0x * v1y - v0y * v1x
        data = (ax, ay, az, bz, cz, txmin, txmax, tymin, tymax, v0x, v0y, v1x, v1y, denom)

    if len(_TERRAIN_CACHE) >= _TERRAIN_CACHE_LIMIT:
        _TERRAIN_CACHE.clear()
    _TERRAIN_CACHE[mid] = (sig, data)
    return data


def _sample_terrain_model(model, x: float, y: float) -> float | None:
    lo, hi = model.bounds()
    if x < lo[0] - 1e-6 or x > hi[0] + 1e-6 or y < lo[1] - 1e-6 or y > hi[1] + 1e-6:
        return None
    data = _terrain_accel(model)
    if data is None:
        return None
    ax, ay, az, bz, cz, txmin, txmax, tymin, tymax, v0x, v0y, v1x, v1y, denom = data
    cand = np.flatnonzero((x >= txmin) & (x <= txmax) & (y >= tymin) & (y <= tymax))
    if len(cand) == 0:
        return None
    d = denom[cand]
    valid = np.abs(d) > 1e-12
    if not np.any(valid):
        return None
    idx = cand[valid]
    d = d[valid]
    px = x - ax[idx]
    py = y - ay[idx]
    u = (px * v1y[idx] - py * v1x[idx]) / d  # weight for C
    v = (v0x[idx] * py - v0y[idx] * px) / d  # weight for B
    w = 1.0 - u - v                          # weight for A
    inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
    if not np.any(inside):
        return None
    hit = idx[inside]
    zs = w[inside] * az[hit] + v[inside] * bz[hit] + u[inside] * cz[hit]
    z_max = float(np.max(zs))
    return z_max if math.isfinite(z_max) else None


def _point_in_polygon(poly, x: float, y: float) -> bool:
    try:
        import shapely

        if hasattr(shapely, "contains_xy"):
            return bool(shapely.contains_xy(poly, x, y))
        from shapely.geometry import Point

        return bool(poly.covers(Point(x, y)))
    except Exception:
        return False


def sample_ground_z(prj, x: float, y: float, cur_eye_z: float) -> float:
    """Return the walkable ground/floor elevation under ``(x, y)`` quickly and safely."""
    fx, fy = float(x), float(y)
    base_gz = _project_ground_z(prj, fx, fy)
    if prj is None:
        return base_gz

    try:
        hidden = _hidden_layers(prj)
        foot_z = float(cur_eye_z) - EYE_HEIGHT_M
        max_step_z = foot_z + _WALKABLE_FLOOR_CLEARANCE

        gz = base_gz

        # 1. Check terrain models (sandbox / auto-generated terrain)
        terrain_hits: list[float] = []
        for m in getattr(prj, "models", ()) or ():
            if not _is_terrain_model(m):
                continue
            if str(getattr(m, "layer", "")) in hidden:
                continue
            try:
                tz = _sample_terrain_model(m, fx, fy)
                if tz is not None:
                    terrain_hits.append(tz)
            except Exception:
                continue
        if terrain_hits:
            gz = max(terrain_hits)

        # 2. Check walkable building floor slabs / bases
        for b in getattr(prj, "buildings", ()) or ():
            if str(getattr(b, "layer", "")) in hidden:
                continue
            poly = getattr(b, "polygon", None)
            if poly is None or getattr(poly, "is_empty", True):
                continue
            try:
                bz = float(getattr(b, "base_z", gz))
                if not math.isfinite(bz) or bz <= gz or bz > max_step_z:
                    continue
                bx0, by0, bx1, by1 = poly.bounds
                if fx < bx0 or fx > bx1 or fy < by0 or fy > by1:
                    continue
                if _point_in_polygon(poly, fx, fy):
                    gz = bz
            except Exception:
                continue

        return gz if math.isfinite(gz) else base_gz
    except Exception:
        return base_gz


def _scene_bounds(prj) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute ``(min_xyz, max_xyz)`` of buildings and models (preferring non-terrain subjects)."""
    if prj is None:
        return None
    hidden = _hidden_layers(prj)

    subject_lo: list[np.ndarray] = []
    subject_hi: list[np.ndarray] = []
    terrain_lo: list[np.ndarray] = []
    terrain_hi: list[np.ndarray] = []

    for b in getattr(prj, "buildings", ()) or ():
        if str(getattr(b, "layer", "")) in hidden:
            continue
        poly = getattr(b, "polygon", None)
        if poly is None or getattr(poly, "is_empty", True):
            continue
        try:
            x0, y0, x1, y1 = poly.bounds
            bz = float(getattr(b, "base_z", 0.0))
            rz = float(getattr(b, "roof_z", bz))
            tz = getattr(b, "top_z", None)
            top = max(rz, float(tz)) if tz is not None else rz
            subject_lo.append(np.array([x0, y0, min(bz, top)], dtype=np.float64))
            subject_hi.append(np.array([x1, y1, max(bz, top)], dtype=np.float64))
        except Exception:
            continue

    for m in getattr(prj, "models", ()) or ():
        if str(getattr(m, "layer", "")) in hidden:
            continue
        try:
            lo, hi = m.bounds()
            lo_a = np.asarray(lo, dtype=np.float64).reshape(3)
            hi_a = np.asarray(hi, dtype=np.float64).reshape(3)
            if not (np.all(np.isfinite(lo_a)) and np.all(np.isfinite(hi_a))):
                continue
            if _is_terrain_model(m):
                terrain_lo.append(lo_a)
                terrain_hi.append(hi_a)
            else:
                subject_lo.append(lo_a)
                subject_hi.append(hi_a)
        except Exception:
            continue

    if subject_lo:
        return np.min(np.vstack(subject_lo), axis=0), np.max(np.vstack(subject_hi), axis=0)
    if terrain_lo:
        return np.min(np.vstack(terrain_lo), axis=0), np.max(np.vstack(terrain_hi), axis=0)
    return None


def scene_spawn(
    prj,
    *,
    mode: str = "walk",
    current_pos=None,
    current_focal=None,
) -> ExploreCamera:
    """Compute a comfortable initial ``ExploreCamera`` for *prj* in ``'walk'`` or ``'fly'`` mode."""
    m = str(mode).strip().lower()
    if m not in MODES:
        raise ValueError(f"Unknown explore mode {mode!r}; expected one of {MODES}")

    if m == "fly" and current_pos is not None and current_focal is not None:
        return from_camera_vectors(current_pos, current_focal, mode="fly")

    bounds = _scene_bounds(prj)
    if bounds is None:
        gz = _project_ground_z(prj)
        if m == "fly":
            return from_camera_vectors(
                np.array([0.0, -12.0, gz + 6.0], dtype=np.float64),
                np.array([0.0, 0.0, gz + EYE_HEIGHT_M], dtype=np.float64),
                mode="fly",
            )
        return ExploreCamera(
            pos=np.array([0.0, -6.0, gz + EYE_HEIGHT_M], dtype=np.float64),
            yaw_deg=0.0,
            pitch_deg=0.0,
            mode="walk",
            on_ground=True,
        )

    lo, hi = bounds
    center = 0.5 * (lo + hi)
    dx = max(0.0, float(hi[0] - lo[0]))
    dy = max(0.0, float(hi[1] - lo[1]))
    dz = max(0.0, float(hi[2] - lo[2]))
    span = math.hypot(dx, dy)
    margin = min(24.0, max(6.0, 0.35 * span))

    # Approach from the current camera's horizontal direction if given, otherwise from South (-Y)
    approach = np.array([0.0, -1.0], dtype=np.float64)
    if current_pos is not None:
        try:
            cp = np.asarray(current_pos, dtype=np.float64).reshape(3)
            v = cp[:2] - center[:2]
            vn = float(np.linalg.norm(v))
            if vn > 1e-3:
                approach = v / vn
        except Exception:
            pass

    half_ext = 0.5 * abs(float(approach[0])) * dx + 0.5 * abs(float(approach[1])) * dy
    spawn_xy = center[:2] + approach * (half_ext + margin)

    if m == "fly":
        eye_z = float(hi[2]) + max(4.0, 0.35 * max(span, dz))
        pos = np.array([spawn_xy[0], spawn_xy[1], eye_z], dtype=np.float64)
        return from_camera_vectors(pos, center, mode="fly")

    base_gz = _project_ground_z(prj, float(spawn_xy[0]), float(spawn_xy[1]))
    gz = sample_ground_z(prj, float(spawn_xy[0]), float(spawn_xy[1]), base_gz + EYE_HEIGHT_M)
    eye_z = gz + EYE_HEIGHT_M
    pos = np.array([spawn_xy[0], spawn_xy[1], eye_z], dtype=np.float64)
    target = np.array([center[0], center[1], eye_z], dtype=np.float64)
    cam = from_camera_vectors(pos, target, mode="walk")
    cam.pitch_deg = 0.0
    cam.on_ground = True
    return cam
