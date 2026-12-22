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

from . import group_tags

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


def _in_hidden_groups(prj) -> tuple:
    """(building ids, model ids) in groups whose own tag is hidden (group_tags.py)."""
    hidden = _hidden_layers(prj)
    if not any(getattr(g, "tag", "") in hidden for g in getattr(prj, "groups", None) or ()):
        return set(), set()
    return group_tags.flagged(prj, hidden)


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


def _safe_id_set(items) -> set[int]:
    out: set[int] = set()
    if not items:
        return out
    for it in items:
        try:
            out.add(int(it))
        except (TypeError, ValueError):
            continue
    return out


def _building_fallback_triangles(b) -> np.ndarray | None:
    """Build world-space top, bottom, and side triangles from ``b.polygon`` at ``[base_z, top_z]``."""
    poly = getattr(b, "polygon", None)
    if poly is None or getattr(poly, "is_empty", True):
        return None
    bz = float(getattr(b, "base_z", 0.0))
    rz_raw = getattr(b, "roof_z", None)
    if rz_raw is None:
        rz = bz + float(getattr(b, "height", 0.0))
    else:
        rz = float(rz_raw)
    tz_raw = getattr(b, "top_z", None)
    top_z = max(rz, float(tz_raw)) if (tz_raw is not None and math.isfinite(float(tz_raw))) else rz
    if not (math.isfinite(bz) and math.isfinite(top_z)):
        return None
    z0, z1 = (bz, top_z) if bz <= top_z else (top_z, bz)

    polys = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    chunks: list[np.ndarray] = []

    for sub in polys:
        if sub is None or getattr(sub, "is_empty", True) or not hasattr(sub, "exterior"):
            continue
        rings = [sub.exterior] + list(getattr(sub, "interiors", ()))
        for ring in rings:
            coords = np.asarray(ring.coords, dtype=np.float64)
            if len(coords) < 2 or z1 - z0 <= 1e-6:
                continue
            p0 = coords[:-1, :2]
            p1 = coords[1:, :2]
            n_seg = len(p0)
            t1 = np.empty((n_seg, 3, 3), dtype=np.float64)
            t2 = np.empty((n_seg, 3, 3), dtype=np.float64)
            t1[:, 0, :2], t1[:, 0, 2] = p0, z0
            t1[:, 1, :2], t1[:, 1, 2] = p1, z0
            t1[:, 2, :2], t1[:, 2, 2] = p1, z1
            t2[:, 0, :2], t2[:, 0, 2] = p0, z0
            t2[:, 1, :2], t2[:, 1, 2] = p1, z1
            t2[:, 2, :2], t2[:, 2, 2] = p0, z1
            chunks.append(t1)
            chunks.append(t2)

        tris_2d = None
        try:
            from .outlines import triangulate_polygon

            tris_2d = np.asarray(triangulate_polygon(sub), dtype=np.float64)
        except Exception:
            try:
                import shapely

                parts = shapely.get_parts(shapely.constrained_delaunay_triangles(sub))
                if len(parts):
                    tris_2d = shapely.get_coordinates(parts).reshape(len(parts), 4, 2)[:, :3]
            except Exception:
                tris_2d = None

        if tris_2d is not None and len(tris_2d) > 0:
            nt = len(tris_2d)
            top_t = np.empty((nt, 3, 3), dtype=np.float64)
            top_t[:, :, :2] = tris_2d
            top_t[:, :, 2] = z1
            chunks.append(top_t)
            if z1 - z0 > 1e-6:
                bot_t = np.empty((nt, 3, 3), dtype=np.float64)
                bot_t[:, :, :2] = tris_2d[:, ::-1, :]
                bot_t[:, :, 2] = z0
                chunks.append(bot_t)

    if not chunks:
        return None
    return np.vstack(chunks)


class SceneCollider:
    """Fast, 100% offline, pure-NumPy cached triangle collider for Present Walk mode.

    Builds world-space walkable (floors, roofs, stairs, escalator steps, ramps, terrain)
    and wall (facades, balustrades, vertical partitions) triangle sets from all visible
    buildings and 3D models in a project.
    """

    def __init__(self, prj, *, hidden_buildings=(), hidden_models=()) -> None:
        self._prj = prj
        self._has_point_cloud_ground = bool(getattr(prj, "is_point_cloud", False)) if prj is not None else False
        self.base_ground_z: float = float(_project_ground_z(prj))

        hidden_b = _safe_id_set(hidden_buildings)
        hidden_m = _safe_id_set(hidden_models)
        hidden_layers = _hidden_layers(prj) if prj is not None else set()

        tri_chunks: list[np.ndarray] = []

        # 1. Visible 3D models (escalators, stairs, travelators, platforms, terrain, imports)
        if prj is not None:
            for m in getattr(prj, "models", ()) or ():
                mid = getattr(m, "id", None)
                if mid is not None:
                    try:
                        if int(mid) in hidden_m:
                            continue
                    except (TypeError, ValueError):
                        pass
                if str(getattr(m, "layer", "")) in hidden_layers or mid in _in_hidden_groups(prj)[1]:
                    continue
                try:
                    for _name, v, f, *_ in m.world_parts():
                        v_arr = np.asarray(v, dtype=np.float64)
                        f_arr = np.asarray(f, dtype=np.int64)
                        if v_arr.ndim == 2 and v_arr.shape[1] >= 3 and len(v_arr) > 0 and f_arr.size > 0:
                            f_arr = f_arr.reshape(-1, 3)
                            valid = (f_arr >= 0).all(axis=1) & (f_arr < len(v_arr)).all(axis=1)
                            if np.any(valid):
                                tri_chunks.append(v_arr[f_arr[valid], :3])
                except Exception:
                    continue

            # 2. Visible buildings (solid mesh via prj.view_solid with polygon extrusion fallback)
            view_solid_fn = getattr(prj, "view_solid", None)
            for b in getattr(prj, "buildings", ()) or ():
                bid = getattr(b, "id", None)
                if bid is not None:
                    try:
                        if int(bid) in hidden_b:
                            continue
                    except (TypeError, ValueError):
                        pass
                if str(getattr(b, "layer", "")) in hidden_layers or bid in _in_hidden_groups(prj)[0]:
                    continue

                b_tris: np.ndarray | None = None
                if callable(view_solid_fn) and bid is not None:
                    try:
                        solid = view_solid_fn(bid)
                        if solid is not None:
                            V, F, *_ = solid.triangles()
                            v_arr = np.asarray(V, dtype=np.float64)
                            f_arr = np.asarray(F, dtype=np.int64)
                            if v_arr.ndim == 2 and v_arr.shape[1] >= 3 and len(v_arr) > 0 and f_arr.size > 0:
                                f_arr = f_arr.reshape(-1, 3)
                                valid = (f_arr >= 0).all(axis=1) & (f_arr < len(v_arr)).all(axis=1)
                                if np.any(valid):
                                    b_tris = v_arr[f_arr[valid], :3]
                    except Exception:
                        b_tris = None

                if b_tris is None:
                    try:
                        b_tris = _building_fallback_triangles(b)
                    except Exception:
                        b_tris = None

                if b_tris is not None and len(b_tris) > 0:
                    tri_chunks.append(b_tris)

        if tri_chunks:
            all_tris = np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.float64)
            finite_mask = np.all(np.isfinite(all_tris), axis=(1, 2))
            if not np.all(finite_mask):
                all_tris = all_tris[finite_mask]
        else:
            all_tris = np.zeros((0, 3, 3), dtype=np.float64)

        if len(all_tris) > 0:
            e1 = all_tris[:, 1] - all_tris[:, 0]
            e2 = all_tris[:, 2] - all_tris[:, 0]
            cross = np.cross(e1, e2)
            area2 = np.linalg.norm(cross, axis=1)
            non_deg = area2 > 1e-10
            all_tris = all_tris[non_deg]
            normals = cross[non_deg] / area2[non_deg, None]
        else:
            normals = np.zeros((0, 3), dtype=np.float64)

        # Use |nz| >= WALKABLE_NZ so flat slabs / imported models with flipped winding stay walkable.
        is_walk = np.abs(normals[:, 2]) >= WALKABLE_NZ if len(normals) else np.zeros((0,), dtype=bool)
        is_wall = ~is_walk

        # ---- Walkable triangle acceleration arrays
        walk_tris = np.ascontiguousarray(all_tris[is_walk], dtype=np.float64)
        if len(walk_tris) > 0:
            ax = np.ascontiguousarray(walk_tris[:, 0, 0])
            ay = np.ascontiguousarray(walk_tris[:, 0, 1])
            v0x = np.ascontiguousarray(walk_tris[:, 2, 0] - ax)
            v0y = np.ascontiguousarray(walk_tris[:, 2, 1] - ay)
            v1x = np.ascontiguousarray(walk_tris[:, 1, 0] - ax)
            v1y = np.ascontiguousarray(walk_tris[:, 1, 1] - ay)
            denom = v0x * v1y - v0y * v1x
            good_w = np.abs(denom) > 1e-12
            if not np.all(good_w):
                walk_tris = np.ascontiguousarray(walk_tris[good_w], dtype=np.float64)
                ax = np.ascontiguousarray(ax[good_w])
                ay = np.ascontiguousarray(ay[good_w])
                v0x = np.ascontiguousarray(v0x[good_w])
                v0y = np.ascontiguousarray(v0y[good_w])
                v1x = np.ascontiguousarray(v1x[good_w])
                v1y = np.ascontiguousarray(v1y[good_w])
                denom = np.ascontiguousarray(denom[good_w])
            self.walk_tris = walk_tris
            self.walk_xy_min = np.ascontiguousarray(walk_tris[:, :, :2].min(axis=1), dtype=np.float64)
            self.walk_xy_max = np.ascontiguousarray(walk_tris[:, :, :2].max(axis=1), dtype=np.float64)
            self.walk_z_min = np.ascontiguousarray(walk_tris[:, :, 2].min(axis=1), dtype=np.float64)
            self.walk_z_max = np.ascontiguousarray(walk_tris[:, :, 2].max(axis=1), dtype=np.float64)
            self._w_ax = ax
            self._w_ay = ay
            self._w_az = np.ascontiguousarray(walk_tris[:, 0, 2])
            self._w_bz = np.ascontiguousarray(walk_tris[:, 1, 2])
            self._w_cz = np.ascontiguousarray(walk_tris[:, 2, 2])
            self._w_v0x = v0x
            self._w_v0y = v0y
            self._w_v1x = v1x
            self._w_v1y = v1y
            self._w_denom = denom
        else:
            self.walk_tris = np.zeros((0, 3, 3), dtype=np.float64)
            self.walk_xy_min = np.zeros((0, 2), dtype=np.float64)
            self.walk_xy_max = np.zeros((0, 2), dtype=np.float64)
            self.walk_z_min = np.zeros((0,), dtype=np.float64)
            self.walk_z_max = np.zeros((0,), dtype=np.float64)
            self._w_ax = self._w_ay = self._w_az = self._w_bz = self._w_cz = np.zeros((0,), dtype=np.float64)
            self._w_v0x = self._w_v0y = self._w_v1x = self._w_v1y = self._w_denom = np.zeros((0,), dtype=np.float64)

        # ---- Wall triangle acceleration arrays (vertices pre-sorted by Z ascending for O(1) horizontal slicing)
        wall_tris = np.ascontiguousarray(all_tris[is_wall], dtype=np.float64)
        wall_n_raw = normals[is_wall, :2] if len(wall_tris) else np.zeros((0, 2), dtype=np.float64)
        if len(wall_tris) > 0:
            order = np.argsort(wall_tris[:, :, 2], axis=1)
            rows = np.arange(len(wall_tris))[:, None]
            wall_sorted = wall_tris[rows, order]
            z_span = wall_sorted[:, 2, 2] - wall_sorted[:, 0, 2]
            good_v = z_span > 1e-6
            if not np.all(good_v):
                wall_tris = np.ascontiguousarray(wall_tris[good_v], dtype=np.float64)
                wall_sorted = wall_sorted[good_v]
                wall_n_raw = wall_n_raw[good_v]

            n_len = np.linalg.norm(wall_n_raw, axis=1, keepdims=True)
            wall_n_xy = np.where(n_len > 1e-9, wall_n_raw / np.maximum(n_len, 1e-9), np.array([1.0, 0.0]))

            self.wall_tris = wall_tris
            self.wall_min = np.ascontiguousarray(wall_tris.min(axis=1), dtype=np.float64)
            self.wall_max = np.ascontiguousarray(wall_tris.max(axis=1), dtype=np.float64)
            self.wall_normals_xy = np.ascontiguousarray(wall_n_xy, dtype=np.float64)
            self._wall_a = np.ascontiguousarray(wall_sorted[:, 0, :], dtype=np.float64)
            self._wall_b = np.ascontiguousarray(wall_sorted[:, 1, :], dtype=np.float64)
            self._wall_c = np.ascontiguousarray(wall_sorted[:, 2, :], dtype=np.float64)
        else:
            self.wall_tris = np.zeros((0, 3, 3), dtype=np.float64)
            self.wall_min = np.zeros((0, 3), dtype=np.float64)
            self.wall_max = np.zeros((0, 3), dtype=np.float64)
            self.wall_normals_xy = np.zeros((0, 2), dtype=np.float64)
            self._wall_a = np.zeros((0, 3), dtype=np.float64)
            self._wall_b = np.zeros((0, 3), dtype=np.float64)
            self._wall_c = np.zeros((0, 3), dtype=np.float64)

    def _base_ground_at(self, x: float, y: float) -> float:
        if self._has_point_cloud_ground and self._prj is not None:
            return _project_ground_z(self._prj, x, y)
        return self.base_ground_z

    def _sample_walkable_points(self, pts_xy: np.ndarray, max_z: float) -> float | None:
        if len(self.walk_tris) == 0:
            return None
        eps = 1e-5
        qx0 = float(pts_xy[:, 0].min())
        qx1 = float(pts_xy[:, 0].max())
        qy0 = float(pts_xy[:, 1].min())
        qy1 = float(pts_xy[:, 1].max())

        cand = np.flatnonzero(
            (self.walk_xy_min[:, 0] <= qx1 + eps)
            & (self.walk_xy_max[:, 0] >= qx0 - eps)
            & (self.walk_xy_min[:, 1] <= qy1 + eps)
            & (self.walk_xy_max[:, 1] >= qy0 - eps)
            & (self.walk_z_min <= max_z + 1e-4)
        )
        if len(cand) == 0:
            return None

        px = pts_xy[:, 0:1] - self._w_ax[cand][None, :]
        py = pts_xy[:, 1:2] - self._w_ay[cand][None, :]
        d = self._w_denom[cand][None, :]
        u = (px * self._w_v1y[cand][None, :] - py * self._w_v1x[cand][None, :]) / d  # C weight
        v = (self._w_v0x[cand][None, :] * py - self._w_v0y[cand][None, :] * px) / d  # B weight
        w = 1.0 - u - v                                                               # A weight

        inside = (u >= -1e-5) & (v >= -1e-5) & (w >= -1e-5)
        if not np.any(inside):
            return None

        zs = (
            w * self._w_az[cand][None, :]
            + v * self._w_bz[cand][None, :]
            + u * self._w_cz[cand][None, :]
        )
        valid = inside & (zs <= max_z + 1e-4) & np.isfinite(zs)
        if not np.any(valid):
            return None
        return float(np.max(zs[valid]))

    def ground_z(
        self,
        x: float,
        y: float,
        foot_z: float,
        *,
        step_up: float = STEP_UP_M,
        foot_radius: float = 0.14,
    ) -> float:
        """Highest walkable surface ``z <= foot_z + step_up`` under the foot disk, floored by map ground."""
        fx, fy = float(x), float(y)
        base = self._base_ground_at(fx, fy)
        max_z = float(foot_z) + float(step_up)
        r = max(0.0, float(foot_radius))
        if r > 1e-6:
            pts = np.array(
                [
                    [fx, fy],
                    [fx + r, fy],
                    [fx - r, fy],
                    [fx, fy + r],
                    [fx, fy - r],
                ],
                dtype=np.float64,
            )
        else:
            pts = np.array([[fx, fy]], dtype=np.float64)

        best = self._sample_walkable_points(pts, max_z)
        if best is None or not math.isfinite(best):
            return base
        return max(best, base)

    def surface_below(self, x: float, y: float, max_z: float) -> float:
        """Highest walkable surface ``z <= max_z`` directly below ``(x, y)``, floored by map ground."""
        fx, fy = float(x), float(y)
        base = self._base_ground_at(fx, fy)
        pts = np.array([[fx, fy]], dtype=np.float64)
        best = self._sample_walkable_points(pts, float(max_z))
        if best is None or not math.isfinite(best):
            return base
        return max(best, base)

    def _slice_wall_tris(self, idx: np.ndarray, zp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact horizontal plane intersection segment ``(P_xy, Q_xy)`` for sorted wall triangles *idx* at *zp*."""
        a = self._wall_a[idx]
        b = self._wall_b[idx]
        c = self._wall_c[idx]
        za = a[:, 2]
        zb = b[:, 2]
        zc = c[:, 2]

        t_ac = np.clip((zp - za) / np.maximum(zc - za, 1e-12), 0.0, 1.0)
        p_xy = a[:, :2] + t_ac[:, None] * (c[:, :2] - a[:, :2])

        low = zp <= zb
        dab = zb - za
        dbc = zc - zb
        t_ab = np.where(dab > 1e-12, np.clip((zp - za) / np.maximum(dab, 1e-12), 0.0, 1.0), 1.0)
        q_low = a[:, :2] + t_ab[:, None] * (b[:, :2] - a[:, :2])
        t_bc = np.where(dbc > 1e-12, np.clip((zp - zb) / np.maximum(dbc, 1e-12), 0.0, 1.0), 0.0)
        q_hi = b[:, :2] + t_bc[:, None] * (c[:, :2] - b[:, :2])
        q_xy = np.where(low[:, None], q_low, q_hi)
        return p_xy, q_xy

    def resolve_horizontal(
        self,
        x: float,
        y: float,
        nx: float,
        ny: float,
        foot_z: float,
        *,
        radius: float = PLAYER_RADIUS_M,
        step_up: float = STEP_UP_M,
        eye_height: float = EYE_HEIGHT_M,
    ) -> tuple[float, float]:
        """Collide & slide a horizontal player circle from ``(x, y)`` to ``(nx, ny)`` against solid walls."""
        fx, fy = float(x), float(y)
        tx, ty = float(nx), float(ny)
        r = float(radius)
        if len(self.wall_tris) == 0 or r <= 1e-6:
            return tx, ty

        z_min_body = float(foot_z) + float(step_up) + 0.02
        z_max_body = max(z_min_body + 0.10, float(foot_z) + float(eye_height) + 0.05)

        pad = r + 0.05
        qx0 = min(fx, tx) - pad
        qx1 = max(fx, tx) + pad
        qy0 = min(fy, ty) - pad
        qy1 = max(fy, ty) + pad

        cand = np.flatnonzero(
            (self.wall_max[:, 0] >= qx0)
            & (self.wall_min[:, 0] <= qx1)
            & (self.wall_max[:, 1] >= qy0)
            & (self.wall_min[:, 1] <= qy1)
            & (self.wall_max[:, 2] >= z_min_body)
            & (self.wall_min[:, 2] <= z_max_body)
        )
        if len(cand) == 0:
            return tx, ty

        za = self._wall_a[cand, 2]
        zc = self._wall_c[cand, 2]
        z_lo = min(z_max_body, float(foot_z) + float(step_up) + 0.08)
        z_hi = max(z_min_body, float(foot_z) + float(eye_height) - 0.15)

        p_list: list[np.ndarray] = []
        q_list: list[np.ndarray] = []
        idx_list: list[np.ndarray] = []

        hit_lo = (za <= z_lo) & (zc >= z_lo)
        if np.any(hit_lo):
            ci = cand[hit_lo]
            p, q = self._slice_wall_tris(ci, np.full(len(ci), z_lo, dtype=np.float64))
            p_list.append(p)
            q_list.append(q)
            idx_list.append(ci)

        hit_hi = (za <= z_hi) & (zc >= z_hi)
        if abs(z_hi - z_lo) > 1e-3 and np.any(hit_hi):
            ci = cand[hit_hi]
            p, q = self._slice_wall_tris(ci, np.full(len(ci), z_hi, dtype=np.float64))
            p_list.append(p)
            q_list.append(q)
            idx_list.append(ci)

        hit_mid = ~(hit_lo | hit_hi)
        if np.any(hit_mid):
            ci = cand[hit_mid]
            ov_lo = np.maximum(za[hit_mid], z_min_body)
            ov_hi = np.minimum(zc[hit_mid], z_max_body)
            z_mid = 0.5 * (ov_lo + ov_hi)
            p, q = self._slice_wall_tris(ci, z_mid)
            p_list.append(p)
            q_list.append(q)
            idx_list.append(ci)

        if not p_list:
            return tx, ty

        seg_p = np.vstack(p_list)
        seg_q = np.vstack(q_list)
        seg_idx = np.concatenate(idx_list)
        pq = seg_q - seg_p
        len2 = pq[:, 0] ** 2 + pq[:, 1] ** 2
        inv_len2 = np.where(len2 > 1e-12, 1.0 / np.maximum(len2, 1e-12), 0.0)

        dx = tx - fx
        dy = ty - fy
        move_dist = math.hypot(dx, dy)
        max_step = max(0.05, 0.45 * r)
        n_sub = max(1, min(16, int(math.ceil(move_dist / max_step)))) if move_dist > max_step else 1

        cx, cy = fx, fy
        r2 = r * r
        step_x = dx / n_sub
        step_y = dy / n_sub

        for _ in range(n_sub):
            prev_x, prev_y = cx, cy
            cx += step_x
            cy += step_y

            # Up to 4 pushout iterations resolve corners cleanly with smooth sliding.
            for _it in range(4):
                cpx = cx - seg_p[:, 0]
                cpy = cy - seg_p[:, 1]
                t = np.clip((cpx * pq[:, 0] + cpy * pq[:, 1]) * inv_len2, 0.0, 1.0)
                clx = seg_p[:, 0] + t * pq[:, 0]
                cly = seg_p[:, 1] + t * pq[:, 1]
                diffx = cx - clx
                diffy = cy - cly
                dist2 = diffx * diffx + diffy * diffy

                k = int(np.argmin(dist2))
                min_d2 = float(dist2[k])
                if min_d2 >= r2 - 1e-9:
                    break

                dist = math.sqrt(max(0.0, min_d2))
                if dist > 1e-7:
                    nx_p = float(diffx[k]) / dist
                    ny_p = float(diffy[k]) / dist
                else:
                    # Fallback to horizontal wall normal oriented toward previous position.
                    wn = self.wall_normals_xy[seg_idx[k]]
                    nx_p, ny_p = float(wn[0]), float(wn[1])
                    if (prev_x - float(clx[k])) * nx_p + (prev_y - float(cly[k])) * ny_p < 0.0:
                        nx_p, ny_p = -nx_p, -ny_p

                pen = (r - dist) + 1e-4
                cx += nx_p * pen
                cy += ny_p * pen

        return float(cx), float(cy)


# --------------------------------------------------------------------------- escalator / travelator riding
def escalator_carry_velocity(prj, x: float, y: float, foot_z: float) -> tuple[np.ndarray, bool]:
    """Return ``(world_vel_xyz, riding)`` if ``(x, y, foot_z)`` stands on a running escalator or travelator."""
    zero = np.zeros(3, dtype=np.float64)
    if prj is None:
        return zero, False
    try:
        from . import escalator_anim
    except Exception:
        return zero, False

    try:
        items = escalator_anim.all_escalators(prj)
    except Exception:
        return zero, False
    if not items:
        return zero, False

    hidden = _hidden_layers(prj)
    world_p = np.array([float(x), float(y), float(foot_z)], dtype=np.float64)

    for _g, model, key, vals, cfg in items:
        if cfg is None or not getattr(cfg, "enabled", False):
            continue
        if str(getattr(model, "layer", "")) in hidden or getattr(model, "id", None) in _in_hidden_groups(prj)[1]:
            continue
        try:
            M = np.asarray(model.matrix, dtype=np.float64).reshape(4, 4)
            R = M[:3, :3]
            if abs(float(np.linalg.det(R))) < 1e-12:
                continue
            local_p = np.linalg.solve(R, world_p - M[:3, 3])
            lx, ly, lz = float(local_p[0]), float(local_p[1]), float(local_p[2])
        except Exception:
            continue

        v_dict = vals or {}
        w = float(v_dict.get("width", 1.0))
        half_w = w / 2.0 + 0.08
        speed = float(getattr(cfg, "speed", 0.5))
        up_main = str(getattr(cfg, "direction", "up")).strip().lower() != "down"

        if key in ("escalator", "escalator_pair"):
            h = float(v_dict.get("height", 4.0))
            angle_deg = 30.0 if key == "escalator_pair" else float(v_dict.get("angle", 30.0))
            a = math.radians(angle_deg)
            tan_a = math.tan(a)
            if abs(tan_a) < 1e-6:
                continue
            lb = 1.4
            h0 = 0.05
            run = h / tan_a
            y_lo = lb - 0.1
            y_hi = lb + run + 0.1
            if ly < y_lo or ly > y_hi:
                continue
            t = _clamp((ly - lb) / max(run, 1e-6), 0.0, 1.0)
            z_lane = h0 + t * (h - h0)
            if abs(lz - z_lane) > 0.55:
                continue

            if key == "escalator":
                lanes = ((0.0, up_main),)
            else:
                gap = w + 0.6
                lanes = ((-gap / 2.0, up_main), (gap / 2.0, not up_main))

            for x0, lane_up in lanes:
                if abs(lx - x0) <= half_w:
                    sgn = 1.0 if lane_up else -1.0
                    local_dir = np.array([0.0, sgn * math.cos(a), sgn * math.sin(a)], dtype=np.float64)
                    v_raw = R @ local_dir
                    v_norm = float(np.linalg.norm(v_raw))
                    if v_norm > 1e-9:
                        return (v_raw / v_norm) * speed, True

        elif key == "travelator":
            L = float(v_dict.get("length", 12.0))
            h0 = 0.12
            y_lo = 0.15
            y_hi = max(y_lo + 0.10, L - 0.15)
            z_lane = h0 + 0.02
            if abs(lx) <= half_w and y_lo <= ly <= y_hi and abs(lz - z_lane) <= 0.55:
                sgn = 1.0 if up_main else -1.0
                local_dir = np.array([0.0, sgn, 0.0], dtype=np.float64)
                v_raw = R @ local_dir
                v_norm = float(np.linalg.norm(v_raw))
                if v_norm > 1e-9:
                    return (v_raw / v_norm) * speed, True

    return zero, False


# --------------------------------------------------------------------------- cached collider & ground sampling
def _collider_signature(prj) -> tuple:
    hidden = tuple(sorted(_hidden_layers(prj))), tuple(map(tuple, map(sorted, _in_hidden_groups(prj))))
    b_sig = tuple(
        (
            id(b),
            getattr(b, "id", None),
            str(getattr(b, "layer", "")),
            float(getattr(b, "base_z", 0.0)),
            float(getattr(b, "roof_z", 0.0)),
            getattr(b, "top_z", None),
            id(getattr(b, "solid", None)),
            id(getattr(b, "roof", None)),
            id(getattr(b, "polygon", None)),
        )
        for b in (getattr(prj, "buildings", ()) or ())
    )
    m_sig = tuple(
        (
            id(m),
            getattr(m, "id", None),
            str(getattr(m, "layer", "")),
            _terrain_signature(m),
        )
        for m in (getattr(prj, "models", ()) or ())
    )
    return (hidden, _project_ground_z(prj), b_sig, m_sig)


def forget_colliders() -> None:
    """Walk mode's copies of the design go: Present was left, or another file is opened."""
    _COLLIDER_CACHE.clear()
    _TERRAIN_CACHE.clear()


def _get_scene_collider(prj) -> SceneCollider:
    pid = id(prj)
    sig = _collider_signature(prj)
    cached = _COLLIDER_CACHE.get(pid)
    if cached is not None and cached[0] == sig:
        return cached[1]
    collider = SceneCollider(prj)
    if len(_COLLIDER_CACHE) >= _COLLIDER_CACHE_LIMIT:
        _COLLIDER_CACHE.clear()
    _COLLIDER_CACHE[pid] = (sig, collider)
    return collider


def sample_ground_z(prj, x: float, y: float, cur_eye_z: float) -> float:
    """Return the walkable ground/floor/roof/model elevation under ``(x, y)`` quickly and safely."""
    fx, fy = float(x), float(y)
    base_gz = _project_ground_z(prj, fx, fy)
    if prj is None:
        return base_gz

    try:
        collider = _get_scene_collider(prj)
        foot_z = float(cur_eye_z) - EYE_HEIGHT_M
        gz = collider.ground_z(fx, fy, foot_z)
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
        if str(getattr(b, "layer", "")) in hidden or getattr(b, "id", None) in _in_hidden_groups(prj)[0]:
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
        if str(getattr(m, "layer", "")) in hidden or getattr(m, "id", None) in _in_hidden_groups(prj)[1]:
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
    try:
        gz = _get_scene_collider(prj).surface_below(float(spawn_xy[0]), float(spawn_xy[1]), float(hi[2]) + 10.0)
    except Exception:
        gz = sample_ground_z(prj, float(spawn_xy[0]), float(spawn_xy[1]), base_gz + EYE_HEIGHT_M)
    eye_z = gz + EYE_HEIGHT_M
    pos = np.array([spawn_xy[0], spawn_xy[1], eye_z], dtype=np.float64)
    target = np.array([center[0], center[1], eye_z], dtype=np.float64)
    cam = from_camera_vectors(pos, target, mode="walk")
    cam.pitch_deg = 0.0
    cam.on_ground = True
    return cam
