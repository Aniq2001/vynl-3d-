"""SketchUp-style Live Colored 3D "On Face" Protractor & Rotate Gizmo.

Provides:
* Pure 3D compass-dial geometry (``protractor_ring_segments``), axis-colour classification
  (``protractor_axis_info``), plane orthonormal basis (``plane_basis``), and 3D Rodrigues
  in-plane rotation (``rotate_in_plane``, ``signed_angle_in_plane``).
* ``ProtractorGizmoTools`` mixin for ``MainWindow``: live hover raycasting onto walls, roofs,
  and ground; screen-sized colored 3D protractor dial + floating ``"On Face"`` badge;
  ``Shift``/``Alt`` plane lock (magenta on angled faces) and arrow-key Red/Green/Blue axis
  overrides; and 3D construction-guide rendering helper.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt

from ..project import guide_endpoints_3d
from .cadtools import _lines

_PG_ACTOR_NAMES = ("pg_ring", "pg_arm", "pg_label", "pg_axis")
_PG_AXIS_NORMALS = {
    "x": np.array([1.0, 0.0, 0.0], float),
    "y": np.array([0.0, 1.0, 0.0], float),
    "z": np.array([0.0, 0.0, 1.0], float),
}
_PG_AXIS_LABELS = {
    "x": "On Red Axis",
    "y": "On Green Axis",
    "z": "On Blue Axis",
}
_PG_LOCK_MAGENTA = (0.85, 0.18, 0.72)
_PG_GUIDE_COLOUR = "#455264"


# ------------------------------------------------------------------------------ pure 3D geometry helpers
def _unit_normal(normal) -> np.ndarray:
    """Return a unit 3D vector for *normal*, defaulting to +Z if degenerate."""
    n = np.asarray(normal, float).ravel()
    if len(n) < 3:
        n = np.array([*(n.tolist() + [0.0, 0.0, 1.0])[:3]], float)
    else:
        n = n[:3].copy()
    mag = float(np.linalg.norm(n))
    if not math.isfinite(mag) or mag < 1e-12:
        return np.array([0.0, 0.0, 1.0], float)
    return n / mag


def plane_basis(normal, base_u=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal right-handed basis ``(n, u, v)`` for the plane with normal *normal*.

    When *base_u* is provided and has a non-degenerate projection onto the plane, ``u`` aligns
    with that projection. Otherwise on vertical/sloped faces ``u`` is horizontal (so ``v``
    points up the face) and on horizontal faces ``u`` aligns with +X.
    """
    n = _unit_normal(normal)
    u = None
    if base_u is not None:
        raw = np.asarray(base_u, float).ravel()
        if len(raw) == 2:
            raw = np.array([raw[0], raw[1], 0.0], float)
        elif len(raw) >= 3:
            raw = raw[:3].copy()
        else:
            raw = np.zeros(3, float)
        proj = raw - n * float(np.dot(raw, n))
        pm = float(np.linalg.norm(proj))
        if math.isfinite(pm) and pm > 1e-9:
            u = proj / pm
    if u is None:
        if abs(n[2]) < 0.92:
            # Horizontal tangent along the wall/slope so v points straight up the face
            u = np.cross(np.array([0.0, 0.0, 1.0]), n)
            um = float(np.linalg.norm(u))
            u = (u / um) if um > 1e-9 else np.array([1.0, 0.0, 0.0])
        else:
            ref = np.array([1.0, 0.0, 0.0])
            proj = ref - n * float(np.dot(ref, n))
            u = proj / max(float(np.linalg.norm(proj)), 1e-12)
    v = np.cross(n, u)
    vm = float(np.linalg.norm(v))
    v = (v / vm) if vm > 1e-12 else np.array([0.0, 1.0, 0.0])
    return n, u, v


def protractor_axis_info(normal) -> tuple[str, tuple[float, float, float], str]:
    """Classify *normal* into SketchUp's iconic protractor color & default label.

    Returns ``(axis_key, rgb_0_to_1, label)``:
    * ``|nz| >= 0.92`` -> Blue ``"z"``  ``(0.12, 0.53, 0.90)`` ``"On Blue Axis"``
    * ``|ny| >= 0.92`` -> Green ``"y"`` ``(0.13, 0.77, 0.37)`` ``"On Face"``
    * ``|nx| >= 0.92`` -> Red ``"x"``   ``(0.94, 0.27, 0.27)`` ``"On Face"``
    * Otherwise        -> Charcoal ``"face"`` ``(0.15, 0.18, 0.24)`` ``"On Face"``
    """
    n = _unit_normal(normal)
    if abs(n[2]) >= 0.92:
        return ("z", (0.12, 0.53, 0.90), "On Blue Axis")
    if abs(n[1]) >= 0.92:
        return ("y", (0.13, 0.77, 0.37), "On Face")
    if abs(n[0]) >= 0.92:
        return ("x", (0.94, 0.27, 0.27), "On Face")
    return ("face", (0.15, 0.18, 0.24), "On Face")


def rotate_in_plane(vec, normal, degrees: float) -> np.ndarray:
    """Rotate 3D vector *vec* by *degrees* around *normal* using Rodrigues' formula."""
    v = np.asarray(vec, float).ravel()
    if len(v) == 2:
        v = np.array([v[0], v[1], 0.0], float)
    else:
        v = v[:3].copy()
    n = _unit_normal(normal)
    t = math.radians(float(degrees))
    c, s = math.cos(t), math.sin(t)
    return v * c + np.cross(n, v) * s + n * float(np.dot(n, v)) * (1.0 - c)


def signed_angle_in_plane(u, v, normal) -> float:
    """Signed angle in degrees from *u* to *v* in the plane perpendicular to *normal*."""
    n = _unit_normal(normal)
    u0 = np.asarray(u, float).ravel()
    v0 = np.asarray(v, float).ravel()
    u3 = np.array([u0[0], u0[1], 0.0], float) if len(u0) == 2 else u0[:3].copy()
    v3 = np.array([v0[0], v0[1], 0.0], float) if len(v0) == 2 else v0[:3].copy()
    up = u3 - n * float(np.dot(u3, n))
    vp = v3 - n * float(np.dot(v3, n))
    un, vn = float(np.linalg.norm(up)), float(np.linalg.norm(vp))
    if un < 1e-12 or vn < 1e-12:
        return 0.0
    up /= un
    vp /= vn
    sin_a = float(np.dot(n, np.cross(up, vp)))
    cos_a = float(np.dot(up, vp))
    return math.degrees(math.atan2(sin_a, cos_a))


def ray_plane_intersect(origin, ray_dir, plane_pt, plane_normal) -> np.ndarray | None:
    """Intersect ray ``(origin, ray_dir)`` with plane ``(plane_pt, plane_normal)``; None if parallel/behind."""
    o = np.asarray(origin, float).ravel()[:3]
    d = np.asarray(ray_dir, float).ravel()[:3]
    p0 = np.asarray(plane_pt, float).ravel()[:3]
    n = _unit_normal(plane_normal)
    den = float(np.dot(d, n))
    if abs(den) < 1e-9:
        return None
    t = float(np.dot(p0 - o, n)) / den
    if not math.isfinite(t) or t <= 0.0:
        return None
    return o + d * t


def protractor_ring_segments(
    center,
    normal,
    radius: float,
    *,
    base_u=None,
    locked: bool = False,
) -> list[np.ndarray]:
    """Build SketchUp's iconic 3D protractor dial polylines on the plane ``(center, normal)``.

    Includes:
    * Outer circle (48 segments)
    * 24 radial tick marks every 15° (longer at 45° / 90°)
    * Two inner semicircular D-shaped cutout windows (top & bottom)
    * Center diamond dot
    * Optional base radius arm when *base_u* is given
    * Outer lock halo ring when *locked* is True
    """
    c = np.asarray(center, float).ravel()[:3]
    r = max(float(radius), 1e-4)
    _n, u, v = plane_basis(normal, base_u=base_u)

    def _pt(rad: float, ang_rad: float) -> np.ndarray:
        return c + (u * math.cos(ang_rad) + v * math.sin(ang_rad)) * rad

    segs: list[np.ndarray] = []

    # 1. Outer circle (48 segments)
    thetas = np.linspace(0.0, 2.0 * math.pi, 49)
    outer = c[None, :] + (np.cos(thetas)[:, None] * u[None, :] + np.sin(thetas)[:, None] * v[None, :]) * r
    segs.append(outer)

    # 2. 24 radial tick marks every 15° (slightly longer at 45° / 90°)
    for k in range(24):
        ang = math.radians(k * 15.0)
        r_in = r * (0.78 if k % 3 == 0 else 0.88)
        segs.append(np.vstack([_pt(r_in, ang), _pt(r, ang)]))

    # 3. Two inner semicircular D-shaped cutout windows (top & bottom)
    d_rad = r * 0.66
    top_t = np.linspace(math.radians(18.0), math.radians(162.0), 19)
    top_arc = c[None, :] + (np.cos(top_t)[:, None] * u[None, :] + np.sin(top_t)[:, None] * v[None, :]) * d_rad
    segs.append(np.vstack([top_arc, top_arc[0:1]]))

    bot_t = np.linspace(math.radians(-162.0), math.radians(-18.0), 19)
    bot_arc = c[None, :] + (np.cos(bot_t)[:, None] * u[None, :] + np.sin(bot_t)[:, None] * v[None, :]) * d_rad
    segs.append(np.vstack([bot_arc, bot_arc[0:1]]))

    # 4. Center diamond dot
    cd = r * 0.085
    segs.append(np.vstack([
        c + u * cd,
        c + v * cd,
        c - u * cd,
        c - v * cd,
        c + u * cd,
    ]))

    # 5. Optional base radius arm
    if base_u is not None:
        segs.append(np.vstack([c, c + u * (r * 1.28)]))

    # 6. Extra outer lock halo ring when plane-locked with Shift/Arrow
    if locked:
        lock_ring = c[None, :] + (
            np.cos(thetas)[:, None] * u[None, :] + np.sin(thetas)[:, None] * v[None, :]
        ) * (r * 1.09)
        segs.append(lock_ring)

    return segs


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r, g, b = (int(round(min(max(float(ch), 0.0), 1.0) * 255.0)) for ch in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


# ------------------------------------------------------------------------------ MainWindow mixin
class ProtractorGizmoTools:
    """Mixin adding the live colored 3D "On Face" protractor dial & plane lock to ``MainWindow``."""

    def _init_protractor_gizmo(self):
        self._pg_locked_plane: tuple[np.ndarray, str] | None = None
        self._pg_lock_active: bool = False
        self._pg_axis_override: str | None = None
        self._pg_last_plane: tuple[np.ndarray, np.ndarray, str] | None = None
        self._pg_actors: list[str] = []
        self._pg_render_key = None

    def _pg_world_radius(self, center, px: float = 54.0) -> float:
        """Compute world-space dial radius for a crisp constant ~*px* screen radius."""
        try:
            ren = getattr(self.plotter, "renderer", None)
            if ren is None:
                return 0.8
            cam = ren.GetActiveCamera()
            h = max(int(ren.GetSize()[1]), 1)
            if cam.GetParallelProjection():
                mpp = 2.0 * float(cam.GetParallelScale()) / float(h)
            else:
                cam_pos = np.array(cam.GetPosition(), float)
                dist = max(float(np.linalg.norm(np.asarray(center, float)[:3] - cam_pos)), 0.1)
                fov = math.radians(max(float(cam.GetViewAngle()), 1.0))
                mpp = (2.0 * dist * math.tan(fov * 0.5)) / float(h)
            r = mpp * float(px)
            if math.isfinite(r) and r > 0.0:
                return float(min(max(r, 0.08), 250.0))
        except Exception:
            pass
        return 0.8

    def _pg_face_camera_normal(self, pos, normal, x=None, y=None) -> np.ndarray:
        """Flip *normal* toward the active camera so the dial sits in front of the hovered face."""
        n = _unit_normal(normal)
        try:
            ren = self._renderer_at(x, y) if (x is not None and y is not None and hasattr(self, "_renderer_at")) else getattr(self.plotter, "renderer", None)
            if ren is not None:
                cam_pos = np.array(ren.GetActiveCamera().GetPosition(), float)
                if float(np.dot(n, cam_pos - np.asarray(pos, float)[:3])) < 0.0:
                    return -n
        except Exception:
            pass
        return n

    def _pg_hover_plane(self, x, y) -> tuple[np.ndarray, np.ndarray, str] | None:
        """Raycast hovered surface/ground and return ``(hit_pos_3d, unit_normal_3d, label)``.

        Honors active Shift/Alt plane lock (``_pg_locked_plane``) and arrow-key axis lock
        (``_pg_axis_override``).
        """
        in_plan = bool(hasattr(self, "_in_plan") and self._in_plan(x, y))
        pos = None
        normal = None
        label = "On Blue Axis"

        if not in_plan:
            hit = self._model_hit(x, y) if hasattr(self, "_model_hit") else None
            if hit is not None and hit.get("pos") is not None and hit.get("normal") is not None:
                pos = np.asarray(hit["pos"], float)[:3]
                normal = self._pg_face_camera_normal(pos, hit["normal"], x, y)
                label = "On Face"
            elif hasattr(self, "_surface_hit"):
                sh = self._surface_hit(x, y)
                if sh is not None:
                    pos = np.asarray(sh[0], float)[:3]
                    normal = _unit_normal(sh[1])
                    label = "On Face"

        if pos is None and hasattr(self, "_ground_point"):
            gp = self._ground_point(x, y)
            if gp is not None:
                pos = np.asarray(gp, float)[:3]
                normal = np.array([0.0, 0.0, 1.0], float)
                label = "On Blue Axis"

        # If a Shift-locked plane is active and raycast hit nothing (e.g. sky), intersect the locked plane
        locked = getattr(self, "_pg_locked_plane", None)
        if pos is None and locked is not None and getattr(self, "_pg_last_plane", None) is not None:
            if hasattr(self, "_display_ray"):
                try:
                    o, d = self._display_ray(x, y)
                    hit_locked = ray_plane_intersect(o, d, self._pg_last_plane[0], locked[0])
                    if hit_locked is not None:
                        pos = hit_locked
                        normal = _unit_normal(locked[0])
                        label = locked[1]
                except Exception:
                    pass

        if pos is None:
            return None

        if normal is None:
            normal = np.array([0.0, 0.0, 1.0], float)

        # Apply explicit arrow-key axis override (Up/Left/Right)
        axis_ov = getattr(self, "_pg_axis_override", None)
        if axis_ov in _PG_AXIS_NORMALS:
            normal = _PG_AXIS_NORMALS[axis_ov].copy()
            label = _PG_AXIS_LABELS[axis_ov]

        # Apply Shift/Alt plane lock (overrides hovered normal)
        if locked is not None:
            normal = _unit_normal(locked[0])
            label = locked[1]

        self._pg_last_plane = (pos.copy(), normal.copy(), label)
        return pos, normal, label

    def _pg_show(
        self,
        center,
        normal,
        *,
        label: str = "On Face",
        locked: bool = False,
        base_u=None,
        angle_deg: float | None = None,
        render: bool = True,
    ):
        """Render the crisp screen-sized colored 3D protractor dial + floating label in VTK."""
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        c = np.asarray(center, float).ravel()[:3]
        n = _unit_normal(normal)
        axis_key, rgb, default_label = protractor_axis_info(n)
        if locked and axis_key == "face":
            rgb = _PG_LOCK_MAGENTA
        hex_col = _rgb_to_hex(rgb)

        radius = self._pg_world_radius(c, px=54.0)
        lift = max(0.012, radius * 0.015)
        lifted = c + n * lift

        text = str(label or default_label)
        if locked and "Locked" not in text:
            text = f"{text} (Locked)"
        if angle_deg is not None:
            text = f"{text} · {float(angle_deg):.1f}°"

        bu_key = None if base_u is None else tuple(round(float(v), 4) for v in np.asarray(base_u, float).ravel()[:3])
        key = (
            tuple(round(float(v), 4) for v in lifted),
            tuple(round(float(v), 4) for v in n),
            round(radius, 4),
            hex_col,
            bool(locked),
            bu_key,
            None if angle_deg is None else round(float(angle_deg), 2),
            text,
        )
        if key == getattr(self, "_pg_render_key", None):
            return
        self._pg_render_key = key

        segs = protractor_ring_segments(lifted, n, radius, base_u=base_u, locked=locked)
        self._pg_actors = []
        try:
            plotter.add_mesh(
                _lines(segs),
                color=hex_col,
                line_width=2.8 if locked else 2.2,
                pickable=False,
                name="pg_ring",
                reset_camera=False,
                lighting=False,
                render=False,
            )
            self._pg_actors.append("pg_ring")

            if base_u is not None and angle_deg is not None:
                _n2, u_ax, _v_ax = plane_basis(n, base_u=base_u)
                arm_dir = rotate_in_plane(u_ax, n, float(angle_deg))
                arm_segs = [np.vstack([lifted, lifted + arm_dir * (radius * 1.32)])]
                plotter.add_mesh(
                    _lines(arm_segs),
                    color="#00e5ff" if axis_key != "z" else "#111827",
                    line_width=2.6,
                    pickable=False,
                    name="pg_arm",
                    reset_camera=False,
                    lighting=False,
                    render=False,
                )
                self._pg_actors.append("pg_arm")
            else:
                plotter.remove_actor("pg_arm", render=False)

            _n2, u_ax, v_ax = plane_basis(n, base_u=base_u)
            lbl_pos = lifted + (u_ax * 0.95 + v_ax * 0.95) * radius
            plotter.add_point_labels(
                np.array([lbl_pos], float),
                [text],
                name="pg_label",
                font_size=11,
                text_color="white",
                shape_color=hex_col,
                shape_opacity=0.92,
                show_points=False,
                always_visible=True,
                reset_camera=False,
                render=False,
            )
            self._pg_actors.append("pg_label")
            if render:
                plotter.render()
        except Exception:
            pass

    def _pg_show_axis_vector(self, p0, p1, color: str = "#e91e63", render: bool = False):
        """Render the custom 3D fold axis line from *p0* through *p1* alongside the protractor gizmo."""
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        a = np.asarray(p0, float).ravel()[:3]
        b = np.asarray(p1, float).ravel()[:3]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            plotter.remove_actor("pg_axis", render=render)
            return
        u = d / L
        ext = max(L * 0.35, self._pg_world_radius(a, px=42.0))
        seg = np.vstack([a - u * ext, b + u * ext])
        try:
            plotter.add_mesh(
                _lines([seg]),
                color=color,
                line_width=3.2,
                pickable=False,
                name="pg_axis",
                reset_camera=False,
                lighting=False,
                render=render,
            )
            if "pg_axis" not in self._pg_actors:
                self._pg_actors.append("pg_axis")
        except Exception:
            pass

    def _pg_clear(self, render: bool = True):
        """Remove all protractor gizmo VTK actors cleanly."""
        plotter = getattr(self, "plotter", None)
        had = bool(getattr(self, "_pg_actors", None)) or getattr(self, "_pg_render_key", None) is not None
        self._pg_render_key = None
        names = set(getattr(self, "_pg_actors", ())) | set(_PG_ACTOR_NAMES)
        self._pg_actors = []
        if plotter is not None:
            for name in names:
                try:
                    plotter.remove_actor(name, render=False)
                except Exception:
                    pass
            if render and had:
                try:
                    plotter.render()
                except Exception:
                    pass

    def _pg_toggle_plane_lock(self, on: bool) -> bool:
        """Lock/unlock the currently hovered face plane when Shift/Alt is pressed/released."""
        mode = getattr(self, "click_mode", "")
        if on:
            if mode not in ("protractor", "rotatebld", "rrect"):
                return False
            if getattr(self, "_pg_locked_plane", None) is not None:
                return True
            last = getattr(self, "_pg_last_plane", None)
            if last is None and hasattr(self, "plotter"):
                try:
                    x, y = self.plotter.iren.interactor.GetEventPosition()
                    last = self._pg_hover_plane(x, y)
                except Exception:
                    last = None
            if last is None:
                return False
            pos, normal, label = last
            self._pg_locked_plane = (_unit_normal(normal), str(label or "On Face"))
            self._pg_lock_active = True
            self._pg_show(pos, self._pg_locked_plane[0], label=self._pg_locked_plane[1], locked=True, render=True)
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(f"Protractor plane locked ({self._pg_locked_plane[1]}) while Shift is held")
            return True

        had = getattr(self, "_pg_locked_plane", None) is not None or getattr(self, "_pg_lock_active", False)
        self._pg_locked_plane = None
        self._pg_lock_active = False
        if not had:
            return False
        if mode in ("protractor", "rotatebld", "rrect"):
            try:
                x, y = self.plotter.iren.interactor.GetEventPosition()
                self._pg_hover_move(x, y)
            except Exception:
                self._pg_clear(render=True)
        else:
            self._pg_clear(render=True)
        return True

    def _pg_set_axis(self, axis: str | None) -> bool:
        """Override the protractor/rotate dial normal to ``'x'``, ``'y'``, ``'z'``, or ``None`` (auto On Face)."""
        self._pg_axis_override = axis if axis in _PG_AXIS_NORMALS else None
        if self._pg_axis_override is not None:
            self._pg_locked_plane = None
            self._pg_lock_active = False
        mode = getattr(self, "click_mode", "")
        if mode in ("protractor", "rotatebld", "rrect"):
            last = getattr(self, "_pg_last_plane", None)
            pos = None
            if last is not None:
                pos = last[0]
            else:
                try:
                    x, y = self.plotter.iren.interactor.GetEventPosition()
                    plane = self._pg_hover_plane(x, y)
                    if plane is not None:
                        pos = plane[0]
                except Exception:
                    pos = None
            if pos is not None:
                if self._pg_axis_override is not None:
                    n = _PG_AXIS_NORMALS[self._pg_axis_override]
                    lbl = _PG_AXIS_LABELS[self._pg_axis_override]
                    self._pg_show(pos, n, label=lbl, locked=True, render=True)
                else:
                    try:
                        x, y = self.plotter.iren.interactor.GetEventPosition()
                        self._pg_hover_move(x, y)
                    except Exception:
                        self._pg_show(pos, np.array([0.0, 0.0, 1.0]), label="On Blue Axis", locked=False, render=True)
        return True

    def _pg_arrow_key(self, key) -> bool:
        """Arrow keys in Protractor / Rotated Rectangle: Right=Red, Left=Green, Up=Blue, Down=Auto On Face."""
        mode = getattr(self, "click_mode", "")
        if mode not in ("protractor", "rrect"):
            return False
        mapping = {
            Qt.Key_Right: "x",
            Qt.Key_Left: "y",
            Qt.Key_Up: "z",
            Qt.Key_Down: None,
        }
        if key not in mapping:
            return False
        target = mapping[key]
        if target is not None and getattr(self, "_pg_axis_override", None) == target:
            target = None
        self._pg_set_axis(target)
        if hasattr(self, "statusBar"):
            if target is None:
                self.statusBar().showMessage("Protractor axis lock off (auto On Face)")
            else:
                self.statusBar().showMessage(f"Protractor locked to {_PG_AXIS_LABELS[target]} · Down or same arrow unlocks")
        return True

    def _pg_hover_move(self, x, y, *, render: bool = True) -> bool:
        """Update the live 3D protractor dial on mouse hover in Protractor, Rotate, and Rotated Rectangle."""
        mode = getattr(self, "click_mode", "")
        if mode not in ("protractor", "rotatebld", "rrect"):
            self._pg_clear(render=False)
            return False
        if getattr(self, "_drag", None) is not None:
            return False
        if mode == "rotatebld" and getattr(self, "_fold_rot", None) is not None and hasattr(self, "_fold_rot_move"):
            self._fold_rot_move(x, y)
            return True
        st = getattr(self, "_su_state", None)
        if mode in ("protractor", "rrect") and st is not None and st.get("mode") == mode:
            return False  # active preview controls the anchored dial
        plane = self._pg_hover_plane(x, y)
        if plane is None:
            self._pg_clear(render=render)
            return False
        center, normal, label = plane
        locked = getattr(self, "_pg_locked_plane", None) is not None or getattr(self, "_pg_axis_override", None) is not None
        self._pg_show(center, normal, label=label, locked=locked, render=render)
        return True

    def _pg_mode_changed(self, mode):
        """Reset plane locks and clear gizmo actors when switching away or changing tools."""
        if getattr(self, "_fold_rot", None) is not None and hasattr(self, "_fold_rot_cancel"):
            self._fold_rot_cancel(revert=True)
        self._pg_locked_plane = None
        self._pg_lock_active = False
        self._pg_axis_override = None
        self._pg_last_plane = None
        self._pg_clear(render=False)

    def _pg_render_3d_guides(self, render: bool = True):
        """Render both legacy 2D and 3D on-face guides cleanly into the ``'guides'`` VTK actor."""
        guides = getattr(self, "guides", None)
        if guides is None:
            guides = getattr(getattr(self, "project", None), "guides", [])
        if not any(g.get("p3") is not None and g.get("u3") is not None for g in guides):
            if render and getattr(self, "plotter", None) is not None:
                self.plotter.render()
            return
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        guide_points = getattr(self, "guide_points", None)
        if guide_points is None:
            guide_points = getattr(getattr(self, "project", None), "guide_points", [])
        plotter.remove_actor("guides", render=False)
        reach = self._guide_reach() if hasattr(self, "_guide_reach") else 100.0
        ground_z = float(self.project.ground_z()) if hasattr(getattr(self, "project", None), "ground_z") else 0.0
        dashes = []
        for gl in guides:
            z_lift = 0.0 if abs(float(gl.get("z", 0.0)) - ground_z) > 0.05 else 0.03
            a, b = guide_endpoints_3d(gl, reach=reach, z_lift=z_lift)
            n = 160
            for k in range(n):
                t0, t1 = k / n, (k + 0.55) / n
                dashes.append(np.vstack([a + (b - a) * t0, a + (b - a) * t1]))
        for q in guide_points:
            q3 = np.asarray(q, float)[:3]
            r = 0.3
            for v in ((r, 0, 0), (0, r, 0), (0, 0, r)):
                v3 = np.asarray(v, float)
                dashes.append(np.vstack([q3 - v3, q3 + v3]))
        if dashes:
            actor = plotter.add_mesh(
                _lines(dashes),
                color=_PG_GUIDE_COLOUR,
                line_width=1.5,
                name="guides",
                pickable=False,
                reset_camera=False,
                lighting=False,
                render=False,
            )
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)
        if render:
            plotter.render()
