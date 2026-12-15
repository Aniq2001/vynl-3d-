"""Offline pure-NumPy 3D escalator & travelator live animation engine.

Generates fixed-topology moving 3D geometry (steps/pallets, safety demarcation
strips + landing direction chevrons, and synchronized handrail grip markers)
matching the exact dimensions of ``designs.py``'s ``escalator``,
``escalator_pair``, and ``travelator`` designs, plus lightweight persistence in
``ComponentDef.attributes["escalator_anim"]``.

Because vertex counts and face indices remain strictly constant for any given
``(key, values)`` across all ``phase`` in ``[0, 1)`` and both directions, the
3D viewer can update VTK/PyVista mesh points in place at 30 fps with zero
geometry rebuilds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# =========================================================================== constants & config
ESCALATOR_KEYS: tuple[str, ...] = ("escalator", "escalator_pair", "travelator")
ATTR_KEY: str = "escalator_anim"

SPEED_MIN: float = 0.10
SPEED_MAX: float = 1.50
SPEED_DEFAULT: float = 0.50

STEP_COLOR: tuple[int, int, int] = (52, 56, 62)
SAFETY_COLOR: tuple[int, int, int] = (238, 196, 36)
HANDRAIL_COLOR: tuple[int, int, int] = (165, 175, 188)

_TRAVELATOR_PITCH_M: float = 0.40

_DOWN_ALIASES = frozenset({"down", "reverse", "rev", "-1", "back", "backward"})
_TRUE_ALIASES = frozenset({"1", "true", "yes", "on"})
_FALSE_ALIASES = frozenset({"0", "false", "no", "off"})

# Outward-facing CCW triangle indices for a single 8-vertex hexahedron:
#   0:(x0,y0,z0) 1:(x1,y0,z0) 2:(x1,y1,z0) 3:(x0,y1,z0)
#   4:(x0,y0,z1) 5:(x1,y0,z1) 6:(x1,y1,z1) 7:(x0,y1,z1)
_BOX_FACES = np.array(
    [
        [0, 3, 2], [0, 2, 1],  # -Z bottom
        [4, 5, 6], [4, 6, 7],  # +Z top
        [0, 1, 5], [0, 5, 4],  # -Y front
        [3, 7, 6], [3, 6, 2],  # +Y back
        [0, 4, 7], [0, 7, 3],  # -X left
        [1, 2, 6], [1, 6, 5],  # +X right
    ],
    dtype=np.int64,
)

# Outward-facing CCW triangle indices for a 6-vertex triangular prism:
#   0,1,2 bottom CCW ring; 3,4,5 top CCW ring
_PRISM3_FACES = np.array(
    [
        [0, 2, 1],  # -Z bottom
        [3, 4, 5],  # +Z top
        [0, 1, 4], [0, 4, 3],
        [1, 2, 5], [1, 5, 4],
        [2, 0, 3], [2, 3, 5],
    ],
    dtype=np.int64,
)


def _norm_direction(direction: Any) -> str:
    s = str(direction if direction is not None else "up").strip().lower()
    return "down" if s in _DOWN_ALIASES else "up"


def _clamp_speed(speed: Any) -> float:
    try:
        val = float(speed)
    except (TypeError, ValueError):
        return SPEED_DEFAULT
    if not math.isfinite(val):
        return SPEED_DEFAULT
    return max(SPEED_MIN, min(SPEED_MAX, val))


@dataclass
class EscalatorAnimConfig:
    """Per-escalator animation state serialized to ``ComponentDef.attributes``."""

    enabled: bool = False
    direction: str = "up"
    speed: float = SPEED_DEFAULT

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.direction = _norm_direction(self.direction)
        self.speed = _clamp_speed(self.speed)

    def to_text(self) -> str:
        """Compact attribute text, e.g. ``'on=1;dir=up;speed=0.5'``."""
        return f"on={1 if self.enabled else 0};dir={self.direction};speed={self.speed:g}"

    @classmethod
    def from_text(cls, text: str | None) -> "EscalatorAnimConfig":
        """Parse attribute text with graceful fallback on empty or malformed input."""
        if not text or not isinstance(text, str):
            return cls()
        enabled = False
        direction = "up"
        speed = SPEED_DEFAULT
        for item in text.split(";"):
            k, sep, v = item.partition("=")
            if not sep:
                continue
            key = k.strip().lower()
            val = v.strip()
            if key in ("on", "enabled"):
                low = val.lower()
                if low in _TRUE_ALIASES:
                    enabled = True
                elif low in _FALSE_ALIASES:
                    enabled = False
            elif key in ("dir", "direction"):
                direction = _norm_direction(val)
            elif key == "speed":
                speed = _clamp_speed(val)
        return cls(enabled=enabled, direction=direction, speed=speed)


# =========================================================================== project & metadata helpers
def is_escalator_key(key: str | None) -> bool:
    """Whether *key* is one of the supported escalator / travelator design keys."""
    return isinstance(key, str) and key in ESCALATOR_KEYS


def _group_definition(prj, group):
    if prj is None or group is None:
        return None
    def_name = getattr(group, "definition", "") or ""
    if not def_name or not hasattr(prj, "definition"):
        return None
    return prj.definition(def_name)


def _owner_group_for_model(prj, model):
    """Find the group owning *model*, preferring an escalator component group if nested."""
    if prj is None or model is None or not hasattr(model, "id"):
        return None
    mid = int(model.id)
    gid = None
    if hasattr(prj, "owner_of"):
        gid = prj.owner_of("model", mid)
    else:
        for g in getattr(prj, "groups", ()):
            if mid in getattr(g, "models", ()):
                gid = g.id
                break
    if gid is None:
        return None
    direct = prj.group(gid) if hasattr(prj, "group") else next(
        (g for g in getattr(prj, "groups", ()) if g.id == gid), None
    )
    if direct is None:
        return None
    cd = _group_definition(prj, direct)
    if cd is not None and is_escalator_key(cd.attributes.get("design")):
        return direct
    if hasattr(prj, "group_chain"):
        for cid in prj.group_chain(gid):
            cg = prj.group(cid)
            ccd = _group_definition(prj, cg)
            if ccd is not None and is_escalator_key(ccd.attributes.get("design")):
                return cg
    return direct


def escalator_design_key(prj, model) -> str | None:
    """Return the escalator design key for *model*, or ``None`` if not an escalator."""
    if model is None:
        return None
    src = str(getattr(model, "source", "") or "")
    if src.startswith("design:"):
        key = src[len("design:"):]
        if is_escalator_key(key):
            return key
    if prj is not None:
        g = _owner_group_for_model(prj, model)
        cd = _group_definition(prj, g)
        if cd is not None:
            key = cd.attributes.get("design")
            if is_escalator_key(key):
                return key
    return None


def is_escalator_model(prj, model) -> bool:
    """Whether *model* is an ``escalator``, ``escalator_pair``, or ``travelator``."""
    return escalator_design_key(prj, model) is not None


def _is_model_like(obj) -> bool:
    return obj is not None and hasattr(obj, "parts") and hasattr(obj, "matrix") and hasattr(obj, "id")


def _is_group_like(obj) -> bool:
    return obj is not None and hasattr(obj, "models") and hasattr(obj, "definition") and hasattr(obj, "id")


def _model_by_id(prj, mid: int):
    if hasattr(prj, "model"):
        return prj.model(int(mid))
    return next((m for m in getattr(prj, "models", ()) if m.id == int(mid)), None)


def resolve_escalator(prj, target) -> tuple[Any, Any]:
    """Resolve *target* (``ModelObject``, ``Group``, or ``(group, model)`` tuple)
    to ``(group_or_none, model_or_none)``. Returns ``(None, None)`` if not an escalator.
    """
    if prj is None or target is None:
        return (None, None)

    if isinstance(target, (tuple, list)) and len(target) == 2:
        g, m = target
        if _is_model_like(m) and is_escalator_model(prj, m):
            if g is None:
                g = _owner_group_for_model(prj, m)
            return (g, m)
        if _is_group_like(g):
            return resolve_escalator(prj, g)
        return (None, None)

    if _is_model_like(target):
        if is_escalator_model(prj, target):
            return (_owner_group_for_model(prj, target), target)
        return (None, None)

    if _is_group_like(target):
        cd = _group_definition(prj, target)
        is_esc_def = cd is not None and is_escalator_key(cd.attributes.get("design"))
        for mid in getattr(target, "models", ()):
            m = _model_by_id(prj, mid)
            if m is not None and (is_esc_def or is_escalator_model(prj, m)):
                # Only treat a non-escalator wrapper group as an escalator if it
                # exclusively holds that single escalator model.
                if is_esc_def or (
                    len(getattr(target, "models", ())) == 1
                    and not getattr(target, "buildings", ())
                ):
                    return (target, m)
        if is_esc_def and hasattr(prj, "group_items"):
            _bids, mids = prj.group_items(target.id)
            for mid in sorted(mids):
                m = _model_by_id(prj, mid)
                if m is not None:
                    return (target, m)
        return (None, None)

    return (None, None)


def escalator_values(prj, model, group=None) -> dict:
    """Parse stored design values for an escalator, filled with defaults from ``designs``."""
    key = escalator_design_key(prj, model)
    if key is None:
        return {}
    from . import designs as ds

    g = group if group is not None else _owner_group_for_model(prj, model)
    raw: dict = {}
    cd = _group_definition(prj, g)
    if cd is not None and cd.attributes.get("values"):
        raw = ds.values_from(cd.attributes.get("values", ""))
    return ds.design(key).values(raw)


def get_anim_config(prj, target) -> EscalatorAnimConfig:
    """Read the ``EscalatorAnimConfig`` for *target* (defaults if unset or invalid)."""
    g, m = resolve_escalator(prj, target)
    if m is None:
        return EscalatorAnimConfig()
    cd = _group_definition(prj, g)
    if cd is not None and ATTR_KEY in cd.attributes:
        return EscalatorAnimConfig.from_text(cd.attributes.get(ATTR_KEY))
    mirror = getattr(m, "_escalator_anim", None)
    if isinstance(mirror, EscalatorAnimConfig):
        return EscalatorAnimConfig(mirror.enabled, mirror.direction, mirror.speed)
    if isinstance(mirror, str):
        return EscalatorAnimConfig.from_text(mirror)
    return EscalatorAnimConfig()


def set_anim_config(prj, target, cfg: EscalatorAnimConfig) -> bool:
    """Persist *cfg* on the escalator's ``ComponentDef.attributes`` and mirror on ``model._escalator_anim``."""
    g, m = resolve_escalator(prj, target)
    if m is None:
        return False
    if isinstance(cfg, str):
        norm = EscalatorAnimConfig.from_text(cfg)
    else:
        norm = EscalatorAnimConfig(cfg.enabled, cfg.direction, cfg.speed)
    text = norm.to_text()
    cd = _group_definition(prj, g)
    if cd is not None:
        cd.attributes[ATTR_KEY] = text
    setattr(m, "_escalator_anim", text)
    return True


def all_escalators(prj) -> list[tuple]:
    """Return ``[(group_or_none, model, key, values, cfg), ...]`` for every escalator in *prj*."""
    if prj is None:
        return []
    # Build owner map once for O(G + M) lookup instead of O(G * M).
    model_owner: dict[int, Any] = {}
    for g in getattr(prj, "groups", ()):
        for mid in getattr(g, "models", ()):
            model_owner[int(mid)] = g

    out: list[tuple] = []
    for m in getattr(prj, "models", ()):
        g = model_owner.get(int(m.id))
        if g is not None:
            cd = _group_definition(prj, g)
            if cd is None or not is_escalator_key(cd.attributes.get("design")):
                # Check enclosing chain only when direct group is not an escalator component.
                g = _owner_group_for_model(prj, m)
        key = escalator_design_key(prj, m)
        if key is None:
            continue
        vals = escalator_values(prj, m, group=g)
        cfg = get_anim_config(prj, (g, m))
        out.append((g, m, key, vals, cfg))
    return out


# =========================================================================== fixed-topology 3D mesh generator
def _escalator_dims(key: str, values: dict) -> tuple[float, float, float, float, float, float, int, float, float, float]:
    """Exact dimensions matching ``designs._escalator`` / ``designs._escalator_pair``."""
    w = float((values or {}).get("width", 1.0))
    h = float((values or {}).get("height", 4.0))
    angle_deg = 30.0 if key == "escalator_pair" else float((values or {}).get("angle", 30.0))
    a = math.radians(angle_deg)
    tan_a = math.tan(a)
    lb = 1.4
    lt = 1.4
    h0 = 0.05
    run = h / tan_a
    end = lb + run + lt
    rise = 0.2
    n = max(1, int(math.ceil((h - h0) / rise)))
    step_h = (h - h0) / n
    g = step_h / tan_a
    return w, h, lb, lt, h0, run, n, step_h, g, end


def step_pitch_m(key: str, values: dict) -> float:
    """Physical travel distance (metres) for one full cycle ``phase: 0 -> 1``."""
    if key in ("escalator", "escalator_pair"):
        _w, _h, _lb, _lt, _h0, _run, _n, step_h, g, _end = _escalator_dims(key, values)
        return float(math.hypot(g, step_h))
    if key == "travelator":
        return _TRAVELATOR_PITCH_M
    raise ValueError(f"Unsupported escalator design key: {key!r}")


def transform_points(V_local: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply 4x4 local->world transform *matrix* to ``(N, 3)`` points."""
    V = np.asarray(V_local, dtype=np.float64)
    M = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    if V.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return np.ascontiguousarray(V @ M[:3, :3].T + M[:3, 3], dtype=np.float64)


def _boxes_mesh(
    x0: np.ndarray,
    x1: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    z0_front: np.ndarray,
    z1_front: np.ndarray,
    z0_back: np.ndarray | None = None,
    z1_back: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized construction of *N* axis-aligned or sloped-in-YZ hexahedra."""
    n = len(x0)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    if z0_back is None:
        z0_back = z0_front
    if z1_back is None:
        z1_back = z1_front

    V = np.empty((n, 8, 3), dtype=np.float64)
    # Bottom ring: 0:(x0,y0,z0f), 1:(x1,y0,z0f), 2:(x1,y1,z0b), 3:(x0,y1,z0b)
    V[:, 0, 0], V[:, 0, 1], V[:, 0, 2] = x0, y0, z0_front
    V[:, 1, 0], V[:, 1, 1], V[:, 1, 2] = x1, y0, z0_front
    V[:, 2, 0], V[:, 2, 1], V[:, 2, 2] = x1, y1, z0_back
    V[:, 3, 0], V[:, 3, 1], V[:, 3, 2] = x0, y1, z0_back
    # Top ring: 4:(x0,y0,z1f), 5:(x1,y0,z1f), 6:(x1,y1,z1b), 7:(x0,y1,z1b)
    V[:, 4, 0], V[:, 4, 1], V[:, 4, 2] = x0, y0, z1_front
    V[:, 5, 0], V[:, 5, 1], V[:, 5, 2] = x1, y0, z1_front
    V[:, 6, 0], V[:, 6, 1], V[:, 6, 2] = x1, y1, z1_back
    V[:, 7, 0], V[:, 7, 1], V[:, 7, 2] = x0, y1, z1_back

    offsets = (np.arange(n, dtype=np.int64) * 8)[:, None, None]
    F = (_BOX_FACES[None, :, :] + offsets).reshape(-1, 3)
    return V.reshape(-1, 3), F


def _arrow_prism(
    x_center: float,
    y_center: float,
    z0: float,
    z1: float,
    half_w: float,
    half_l: float,
    up: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-topology 6-vertex outward-facing direction arrow prism pointing +Y (up) or -Y (down)."""
    if up:
        p0 = (x_center - half_w, y_center - half_l)
        p1 = (x_center + half_w, y_center - half_l)
        p2 = (x_center, y_center + half_l)
    else:
        p0 = (x_center + half_w, y_center + half_l)
        p1 = (x_center - half_w, y_center + half_l)
        p2 = (x_center, y_center - half_l)
    V = np.array(
        [
            [p0[0], p0[1], z0],
            [p1[0], p1[1], z0],
            [p2[0], p2[1], z0],
            [p0[0], p0[1], z1],
            [p1[0], p1[1], z1],
            [p2[0], p2[1], z1],
        ],
        dtype=np.float64,
    )
    return V, _PRISM3_FACES.copy()


def _merge_meshes(pieces: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    base = 0
    for V, F in pieces:
        if len(V) == 0:
            continue
        vs.append(V)
        fs.append(F + base)
        base += len(V)
    if not vs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return (
        np.ascontiguousarray(np.vstack(vs), dtype=np.float64),
        np.ascontiguousarray(np.vstack(fs), dtype=np.int64),
    )


def _handrail_markers_mesh(
    polyline_yz: list[tuple[float, float]],
    x_centers: tuple[float, float],
    pitch: float,
    u: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Synchronized metallic grip bands gliding smoothly along both handrails.

    Spaced by exactly *pitch* along the handrail polyline arc-length so a unit
    ``phase: 0 -> 1`` cycle advances every grip band by *pitch* metres (identical
    speed to the steps/pallets) and wraps seamlessly with zero pop.
    """
    pts = np.asarray(polyline_yz, dtype=np.float64)
    ys = pts[:, 0]
    zs = pts[:, 1]
    seg_len = np.hypot(np.diff(ys), np.diff(zs))
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total_len = float(cum[-1])
    if total_len <= 1e-6 or pitch <= 1e-6:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    half_len = min(0.050, 0.14 * pitch)
    j_max = int(math.floor((total_len + half_len) / pitch))
    j = np.arange(-1, j_max + 1, dtype=np.float64)
    s = (j + u) * pitch

    sa = np.clip(s - half_len, 0.0, total_len)
    sb = np.clip(s + half_len, 0.0, total_len)
    active = (sb - sa) > 1e-6

    ya = np.interp(sa, cum, ys)
    za = np.interp(sa, cum, zs)
    yb = np.interp(sb, cum, ys)
    zb = np.interp(sb, cum, zs)

    # Wrap cleanly around the black handrail band [z, z + 0.08], x +/- 0.05.
    # Collapsed slots (sa == sb) flatten to zero volume right at the rail end.
    z0_a = np.where(active, za - 0.004, za + 0.04)
    z1_a = np.where(active, za + 0.084, za + 0.04)
    z0_b = np.where(active, zb - 0.004, zb + 0.04)
    z1_b = np.where(active, zb + 0.084, zb + 0.04)

    pieces = []
    half_x = 0.054
    for xc in x_centers:
        x0 = np.where(active, xc - half_x, xc)
        x1 = np.where(active, xc + half_x, xc)
        pieces.append(_boxes_mesh(x0, x1, ya, yb, z0_a, z1_a, z0_b, z1_b))
    return _merge_meshes(pieces)


def _escalator_lane_parts(
    key: str,
    values: dict,
    phase: float,
    x0: float,
    up: bool,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build ``(steps_vf, safety_vf, handrail_vf)`` for one escalator lane at *x0*."""
    w, h, lb, lt, h0, run, n, step_h, g, end = _escalator_dims(key, values)
    pitch = float(math.hypot(g, step_h))

    p = float(phase) % 1.0
    if p >= 1.0:
        p = 0.0
    # Monotonic across phase in [0, 1): +Y/+Z when up=True, -Y/-Z when up=False.
    u = p if up else (1.0 - p)

    y_end = lb + n * g  # <= lb + run; exact periodic top comb boundary
    k = np.arange(-1, n, dtype=np.float64)  # n + 1 fixed slots
    t = k + u

    y0_raw = lb + t * g
    y1_raw = lb + (t + 1.0) * g
    y0_c = np.clip(y0_raw, lb, y_end)
    y1_c = np.clip(y1_raw, lb, y_end)
    vis = np.clip((y1_c - y0_c) / max(g, 1e-6), 0.0, 1.0)
    active = vis > 1e-6

    # Slightly proud front riser (+8 mm) cleanly covers static dark steps without z-fighting.
    proud = 0.008 * np.minimum(1.0, vis * 4.0)
    sy0 = np.maximum(lb, y0_c - proud)
    sy1 = np.maximum(sy0, y1_c)

    z_low_raw = h0 + t * step_h - 0.015
    z_top_raw = h0 + (t + 1.0) * step_h + 0.008
    sz0 = np.clip(z_low_raw, h0, h)
    sz1 = np.maximum(sz0, np.minimum(h + 0.008, z_top_raw))
    # Collapse completely hidden slots at comb seams to zero thickness.
    sz1 = np.where(active, sz1, sz0)

    sx0 = np.full(len(k), x0 - w / 2 + 0.005, dtype=np.float64)
    sx1 = np.full(len(k), x0 + w / 2 - 0.005, dtype=np.float64)
    steps_vf = _boxes_mesh(sx0, sx1, sy0, sy1, sz0, sz1)

    # Thin dark landing plate over static bottom arrow so reversed direction never overlaps it.
    cover_vf = _boxes_mesh(
        np.array([x0 - 0.28], dtype=np.float64),
        np.array([x0 + 0.28], dtype=np.float64),
        np.array([lb * 0.5 - 0.38], dtype=np.float64),
        np.array([lb * 0.5 + 0.38], dtype=np.float64),
        np.array([h0 + 0.029], dtype=np.float64),
        np.array([h0 + 0.033], dtype=np.float64),
    )
    steps_vf = _merge_meshes([steps_vf, cover_vf])

    # Crisp safety-yellow step-nose demarcation strips moving with each step.
    nose_depth = min(0.042, 0.15 * g)
    comb_z = h0 + 0.02
    nose_active = active & ((sz1 + 0.005) > (comb_z + 1e-5))
    ny0 = sy0
    ny1 = np.where(nose_active, np.minimum(sy1, sy0 + nose_depth), sy0)
    nz0 = np.where(nose_active, np.maximum(comb_z, np.maximum(sz0, sz1 - 0.012)), comb_z)
    nz1 = np.where(nose_active, np.maximum(nz0, sz1 + 0.005), comb_z)
    nx0 = np.full(len(k), x0 - w / 2 + 0.008, dtype=np.float64)
    nx1 = np.full(len(k), x0 + w / 2 - 0.008, dtype=np.float64)
    nose_vf = _boxes_mesh(nx0, nx1, ny0, ny1, nz0, nz1)

    # Bottom and top landing direction chevrons flipping cleanly with direction.
    arrow_w = min(0.24, w * 0.30)
    arrow_bot = _arrow_prism(x0, lb * 0.5, h0 + 0.034, h0 + 0.044, arrow_w, 0.34, up)
    arrow_top = _arrow_prism(x0, lb + run + lt * 0.5, h + 0.022, h + 0.032, arrow_w, 0.34, up)
    safety_vf = _merge_meshes([nose_vf, arrow_bot, arrow_top])

    # Synchronized handrail grip markers along exact handrail polyline from designs._escalator.
    rail_line = [(0.3, h0 + 0.95), (lb, h0 + 0.95), (lb + run, h + 0.95), (end - 0.3, h + 0.95)]
    rail_xs = (x0 - (w / 2 + 0.08), x0 + (w / 2 + 0.08))
    handrail_vf = _handrail_markers_mesh(rail_line, rail_xs, pitch, u)

    return steps_vf, safety_vf, handrail_vf


def _travelator_parts(
    values: dict,
    phase: float,
    up: bool,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build ``(steps_vf, safety_vf, handrail_vf)`` for a flat moving walkway."""
    w = float((values or {}).get("width", 1.0))
    L = float((values or {}).get("length", 12.0))
    h0 = 0.12
    pitch = _TRAVELATOR_PITCH_M
    y_start = 0.15
    y_end = max(y_start + 0.10, L - 0.15)
    belt_len = y_end - y_start

    p = float(phase) % 1.0
    if p >= 1.0:
        p = 0.0
    u = p if up else (1.0 - p)

    pallet_len = 0.34
    j_max = int(math.floor(belt_len / pitch))
    j = np.arange(-1, j_max + 1, dtype=np.float64)

    py0 = np.clip(y_start + (j + u) * pitch, y_start, y_end)
    py1 = np.clip(y_start + (j + u) * pitch + pallet_len, y_start, y_end)
    active = (py1 - py0) > 1e-6

    pz0 = np.full(len(j), h0 + 0.022, dtype=np.float64)
    pz1 = np.where(active, h0 + 0.032, h0 + 0.022)
    px0 = np.full(len(j), -w / 2 + 0.005, dtype=np.float64)
    px1 = np.full(len(j), w / 2 - 0.005, dtype=np.float64)
    pallets_vf = _boxes_mesh(px0, px1, py0, py1, pz0, pz1)

    # Thin dark pads under the two landing chevrons cleanly mask static travelator arrows.
    cover_vf = _boxes_mesh(
        np.array([-0.27, -0.27], dtype=np.float64),
        np.array([0.27, 0.27], dtype=np.float64),
        np.array([0.58, max(0.58, L - 1.02)], dtype=np.float64),
        np.array([1.12, max(1.12, L - 0.48)], dtype=np.float64),
        np.array([h0 + 0.029, h0 + 0.029], dtype=np.float64),
        np.array([h0 + 0.0315, h0 + 0.0315], dtype=np.float64),
    )
    steps_vf = _merge_meshes([pallets_vf, cover_vf])

    # Yellow pallet edge demarcation strips moving with each pallet.
    ny0 = py0
    ny1 = np.minimum(py1, py0 + 0.036)
    nz0 = np.full(len(j), h0 + 0.026, dtype=np.float64)
    nz1 = np.where(active, h0 + 0.035, h0 + 0.026)
    nx0 = np.full(len(j), -w / 2 + 0.008, dtype=np.float64)
    nx1 = np.full(len(j), w / 2 - 0.008, dtype=np.float64)
    strips_vf = _boxes_mesh(nx0, nx1, ny0, ny1, nz0, nz1)

    arrow_w = min(0.24, w * 0.30)
    arrow_start = _arrow_prism(0.0, 0.85, h0 + 0.034, h0 + 0.043, arrow_w, 0.28, up)
    arrow_end = _arrow_prism(0.0, max(1.5, L - 0.75), h0 + 0.034, h0 + 0.043, arrow_w, 0.28, up)
    safety_vf = _merge_meshes([strips_vf, arrow_start, arrow_end])

    rail_line = [(0.3, h0 + 0.95), (max(0.4, L - 0.3), h0 + 0.95)]
    rail_xs = (-(w / 2 + 0.08), w / 2 + 0.08)
    handrail_vf = _handrail_markers_mesh(rail_line, rail_xs, pitch, u)

    return steps_vf, safety_vf, handrail_vf


def moving_parts(
    key: str,
    values: dict,
    phase: float,
    direction: str = "up",
) -> list[tuple[str, np.ndarray, np.ndarray, tuple[int, int, int]]]:
    """Generate the 3 fixed-topology moving parts ``(name, V_local, F, rgb)``.

    Parts returned (always in this exact order):
      1. ``"steps"``    -- moving steps or walkway pallets ``(52, 56, 62)``
      2. ``"safety"``   -- yellow nose strips + landing direction chevrons ``(238, 196, 36)``
      3. ``"handrail"`` -- synchronized silver handrail grip markers ``(165, 175, 188)``
    """
    if not is_escalator_key(key):
        raise ValueError(f"Unsupported escalator design key: {key!r}")

    up = _norm_direction(direction) == "up"

    if key == "escalator":
        steps_vf, safety_vf, rail_vf = _escalator_lane_parts(key, values, phase, x0=0.0, up=up)
    elif key == "escalator_pair":
        w = float((values or {}).get("width", 1.0))
        gap = w + 0.6
        left = _escalator_lane_parts(key, values, phase, x0=-gap / 2.0, up=up)
        right = _escalator_lane_parts(key, values, phase, x0=gap / 2.0, up=not up)
        steps_vf = _merge_meshes([left[0], right[0]])
        safety_vf = _merge_meshes([left[1], right[1]])
        rail_vf = _merge_meshes([left[2], right[2]])
    else:  # "travelator"
        steps_vf, safety_vf, rail_vf = _travelator_parts(values, phase, up=up)

    return [
        ("steps", steps_vf[0], steps_vf[1], STEP_COLOR),
        ("safety", safety_vf[0], safety_vf[1], SAFETY_COLOR),
        ("handrail", rail_vf[0], rail_vf[1], HANDRAIL_COLOR),
    ]
