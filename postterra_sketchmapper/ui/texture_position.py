"""SketchUp's 4-Pin Texture Positioner (Fixed Pins & Free Pins) for buildings and 3D models.

Right-click a textured face -> Texture -> Position:
- Fixed Pins mode (default):
  * Pin 0 — Red    (Move):           translates the texture along the face
  * Pin 1 — Green  (Scale / Rotate): scales & rotates uniformly around the Red pin
  * Pin 2 — Blue   (Scale / Shear):  scales & shears the V axis keeping U anchored
  * Pin 3 — Yellow (Distort):        projective / perspective corner skew
- Free Pins mode (press Shift to toggle):
  * 4 crisp Yellow/White corner pins move independently to pin any photo, window, or
    door directly onto a face's 4 corners via an exact 3x3 2D homography.
- Works seamlessly on BOTH:
  * 3D Model parts (`ModelObject` / `MeshPart` — live direct UV update via `compute_face_uvs`)
  * Building surfaces (`walls`, `roof`, `floor` — live baked face-aligned `SurfaceTexture`
    rolled with `automodel.tiled_for_world_uv` for 1:1 `box_uv` alignment)
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..automodel import tiled_for_world_uv
from ..map_piece import named_by_hand
from ..outlines import WALL
from ..project import SurfaceTexture
from ..texture_uv import (
    DEFAULT_SOURCE_UVS,
    QUAD_RING_ORDER,
    PinState,
    apply_fixed_pin_drag,
    apply_free_pin_drag,
    bake_warped_face_image,
    compute_face_uvs,
    default_pin_state,
    estimate_pins_from_uvs,
    face_frame_from_normal,
)
from ..texturing import face_normals

# RGB floats in [0, 1] for VTK / PyVista actors
PIN_COLOURS: tuple[tuple[float, float, float], ...] = (
    (0.92, 0.22, 0.22),  # 0: Red — Move
    (0.16, 0.76, 0.34),  # 1: Green — Scale / Rotate
    (0.18, 0.52, 0.94),  # 2: Blue — Scale / Shear
    (0.95, 0.78, 0.14),  # 3: Yellow — Distort
)
FREE_PIN_COLOURS: tuple[tuple[float, float, float], ...] = (
    (0.98, 0.88, 0.20),
    (0.98, 0.88, 0.20),
    (0.98, 0.88, 0.20),
    (0.98, 0.88, 0.20),
)
PIN_NAMES: tuple[str, ...] = (
    "Move (Red)",
    "Scale / Rotate (Green)",
    "Scale / Shear (Blue)",
    "Distort (Yellow)",
)
FREE_PIN_NAMES: tuple[str, ...] = (
    "Free Pin 1 (Bottom-Left)",
    "Free Pin 2 (Bottom-Right)",
    "Free Pin 3 (Top-Left)",
    "Free Pin 4 (Top-Right)",
)

TEXPOS_HINT = (
    "Drag pins to adjust texture position, scale, or orientation · "
    "Shift = Toggle Fixed/Free Pins · Enter = Done · Esc = Cancel"
)
TEXPOS_PICK_PX = 16.0
TEXPOS_PREVIEW_PX = 256
TEXPOS_COMMIT_PX = 512

_GIZMO_FRAME_ACTOR = "_texpos_frame"
_GIZMO_STEMS_ACTOR = "_texpos_stems"
_GIZMO_HALO_ACTOR = "_texpos_halo"
_GIZMO_PINS_ACTOR = "_texpos_pins"
_GIZMO_ALL_ACTORS = (_GIZMO_FRAME_ACTOR, _GIZMO_STEMS_ACTOR, _GIZMO_HALO_ACTOR, _GIZMO_PINS_ACTOR)


def _normalize_surface_name(surface: str | None) -> str:
    s = str(surface or "").strip().lower()
    if s in ("wall", "walls"):
        return "walls"
    if s == "roof":
        return "roof"
    if s == "floor":
        return "floor"
    return ""


def _dashed_quad_segments(corners_3d: np.ndarray, dashes_per_edge: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build explicit dashed polyline segments around the 4-pin quad perimeter `0 -> 1 -> 3 -> 2 -> 0`."""
    ring = np.asarray(corners_3d, dtype=np.float64)[list(QUAD_RING_ORDER)]
    pts = []
    lines = []
    idx = 0
    steps = max(4, int(dashes_per_edge))
    for i in range(4):
        a = ring[i]
        b = ring[(i + 1) % 4]
        for k in range(steps):
            t0 = k / float(steps)
            t1 = min(1.0, (k + 0.55) / float(steps))
            pts.append(a + (b - a) * t0)
            pts.append(a + (b - a) * t1)
            lines.extend((2, idx, idx + 1))
            idx += 2
    return np.asarray(pts, dtype=np.float64), np.asarray(lines, dtype=np.int64)


def _building_roof_bounds_xy(b) -> tuple[float, float, float, float] | None:
    if b is None or getattr(b, "polygon", None) is None or b.polygon.is_empty:
        return None
    x0, y0, x1, y1 = (float(v) for v in b.polygon.bounds)
    for owner in (getattr(b, "roof", None), b):
        solid = getattr(owner, "solid", None)
        if solid is not None and len(getattr(solid, "vertices", ())):
            v = np.asarray(solid.vertices, dtype=np.float64)
            x0 = min(x0, float(v[:, 0].min()))
            y0 = min(y0, float(v[:, 1].min()))
            x1 = max(x1, float(v[:, 0].max()))
            y1 = max(y1, float(v[:, 1].max()))
    if x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6:
        return None
    return (x0, y0, x1, y1)


def _initial_building_pin_state(
    face_bounds_st: tuple[float, float, float, float],
    tile_w: float,
    tile_h: float,
) -> PinState:
    """Initial PinState matching the building's current tile size when comfortably visible, else 1:1 face fit."""
    s0, t0, s1, t1 = face_bounds_st
    w_m = max(s1 - s0, 1e-4)
    h_m = max(t1 - t0, 1e-4)
    tw = float(tile_w) if tile_w and math.isfinite(float(tile_w)) else w_m
    th = float(tile_h) if tile_h and math.isfinite(float(tile_h)) else h_m
    span = max(w_m, h_m)
    if 0.08 * span <= tw <= 2.0 * span and 0.08 * span <= th <= 2.0 * span and tw >= 0.15 and th >= 0.15:
        # Align pin origin to a tile grid origin inside/near (s0, t0) so there is zero visual jump on start
        ox = math.floor(s0 / tw + 1e-6) * tw
        oy = math.floor(t0 / th + 1e-6) * th
        if ox < s0 - 0.5 * tw:
            ox += tw
        if oy < t0 - 0.5 * th:
            oy += th
        return default_pin_state(face_bounds_st, fixed_mode=True, tile_size=(tw, th), origin_st=(ox, oy))
    return default_pin_state(face_bounds_st, fixed_mode=True)


def _key_to_token(key) -> str:
    """Normalize a Qt key int, QKeyEvent, or key string to a canonical token."""
    if key is None:
        return ""
    if hasattr(key, "key") and callable(key.key):
        key = key.key()
    if isinstance(key, str):
        k = key.strip().lower()
        if k in ("shift", "shift_l", "shift_r"):
            return "shift"
        if k in ("enter", "return", "kp_enter", "\r", "\n"):
            return "enter"
        if k in ("esc", "escape", "\x1b"):
            return "escape"
        if k == "r":
            return "reset"
        return ""
    try:
        from PySide6.QtCore import Qt

        if key == Qt.Key_Shift:
            return "shift"
        if key in (Qt.Key_Return, Qt.Key_Enter):
            return "enter"
        if key == Qt.Key_Escape:
            return "escape"
        if key == Qt.Key_R:
            return "reset"
    except Exception:
        pass
    # Numeric Qt key fallback constants (in case Qt isn't imported)
    if key == 0x01000020:  # Qt.Key_Shift
        return "shift"
    if key in (0x01000004, 0x01000005):  # Qt.Key_Return, Qt.Key_Enter
        return "enter"
    if key == 0x01000000:  # Qt.Key_Escape
        return "escape"
    if key in (ord("R"), ord("r")):
        return "reset"
    return ""


class TexturePositionTools:
    """MainWindow mixin implementing SketchUp's interactive 4-Pin Texture Positioner."""

    def _init_texture_position(self) -> None:
        self._texpos_state: dict | None = None
        self._texpos_actors: list[str] = []

    def is_texture_positioning(self) -> bool:
        """True while the 4-Pin Texture Positioner session is active on a face."""
        return getattr(self, "_texpos_state", None) is not None

    # ------------------------------------------------------------------ lifecycle
    def begin_texture_position(self, hit=None) -> bool:
        """Start 4-pin texture positioning on a clicked/selected textured building face or 3D model part."""
        if not hasattr(self, "_texpos_actors"):
            self._texpos_actors = []
        if getattr(self, "_texpos_state", None) is not None:
            self.cancel_texture_position()

        prj = getattr(self, "project", None)
        if prj is None:
            return False

        resolved = self._texpos_resolve_hit(hit)
        if resolved is None:
            self._texpos_set_status("Right-click or select a textured building face or 3D model part first")
            return False

        kind = resolved["kind"]
        locked_b, locked_m = prj.locked_items() if hasattr(prj, "locked_items") else (set(), set())
        if kind == "building":
            bid = int(resolved["bid"])
            if bid in locked_b:
                self._texpos_set_status("Building is on a locked layer: unlock it to position its texture")
                return False
            state = self._texpos_setup_building(bid, resolved["surface"], resolved.get("hit"))
            if state is not None:
                state = self._texpos_glue(state)
        else:
            mid = int(resolved["mid"])
            if mid in locked_m:
                self._texpos_set_status("Model is on a locked layer: unlock it to position its texture")
                return False
            state = self._texpos_setup_model(mid, resolved.get("part"), resolved.get("hit"))

        if state is None:
            return False

        state["prev_hint"] = getattr(self, "_last_hint", None)
        self._texpos_state = state
        self._texpos_draw_gizmos()
        self._texpos_render()
        self._texpos_show_hint(TEXPOS_HINT)
        self._texpos_set_status(TEXPOS_HINT)
        return True

    def toggle_texture_pin_mode(self) -> bool:
        """Toggle between Fixed Pins (Red/Green/Blue/Yellow) and Free Pins (4 independent corners)."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        ps: PinState = st["pin_state"]
        new_fixed = not ps.fixed_mode
        st["pin_state"] = replace(ps, fixed_mode=new_fixed)
        self._texpos_draw_gizmos()
        self._texpos_render()
        if new_fixed:
            msg = "Fixed Pins mode · Red=Move, Green=Scale/Rotate, Blue=Shear/V-Scale, Yellow=Distort · Shift=Free Pins"
        else:
            msg = "Free Pins mode · Drag any of the 4 corner pins independently · Shift=Fixed Pins"
        self._texpos_set_status(msg)
        return True

    def drag_texture_pin(self, pin_index: int, new_st: tuple[float, float]) -> bool:
        """Move *pin_index* (`0..3`) to face-local 2D metres *new_st* `(s, t)` and update live preview."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        idx = int(pin_index)
        if idx not in (0, 1, 2, 3):
            return False

        ps: PinState = st["pin_state"]
        if ps.fixed_mode:
            updated = apply_fixed_pin_drag(ps, idx, new_st)
        else:
            updated = apply_free_pin_drag(ps, idx, new_st)
        if updated.pins_2d == ps.pins_2d:
            return False

        st["pin_state"] = updated
        st["dirty"] = True
        preview_px = TEXPOS_PREVIEW_PX if st.get("dragging_pin") is not None else TEXPOS_COMMIT_PX
        self._texpos_apply_preview(out_px=preview_px)
        self._texpos_draw_gizmos()
        self._texpos_render()

        names = PIN_NAMES if updated.fixed_mode else FREE_PIN_NAMES
        mode_tag = "Fixed" if updated.fixed_mode else "Free"
        self._texpos_set_status(
            f"Texture Position ({mode_tag}): {names[idx]} → ({new_st[0]:.2f}, {new_st[1]:.2f}) m · "
            "Shift=Toggle Mode · R=Reset · Enter=Done · Esc=Cancel"
        )
        return True

    def reset_texture_position(self) -> bool:
        """Reset all 4 pins to the default 1:1 face fit."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        ps: PinState = st["pin_state"]
        st["pin_state"] = default_pin_state(st["fit_bounds_st"], fixed_mode=ps.fixed_mode)
        st["dirty"] = True
        self._texpos_apply_preview(out_px=TEXPOS_COMMIT_PX)
        self._texpos_draw_gizmos()
        self._texpos_render()
        self._texpos_set_status("Texture position reset to 1:1 face fit · Enter=Done · Esc=Cancel")
        return True

    def finish_texture_position(self) -> bool:
        """Commit the positioned texture in ONE clean undo step and clear all pin gizmos."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        prj = getattr(self, "project", None)
        prev_hint = st.get("prev_hint")
        dirty = bool(st.get("dirty", False))

        if dirty and prj is not None:
            # Restore pre-session state -> push 1 single undo checkpoint -> apply final high-res texture/UVs
            self._texpos_restore_original(st)
            if hasattr(prj, "checkpoint"):
                prj.checkpoint()
            self._texpos_apply_preview(out_px=TEXPOS_COMMIT_PX, state_override=st, render_scene=False)

        self._texpos_state = None
        self._texpos_clear_gizmos()
        if hasattr(self, "render_model"):
            self.render_model()
        else:
            self._texpos_render()
        if prev_hint is not None:
            self._texpos_show_hint(prev_hint)
        self._texpos_set_status(
            "Texture position applied (Ctrl+Z to undo)" if dirty else "Texture position closed (no changes)"
        )
        return True

    def cancel_texture_position(self) -> bool:
        """Restore original texture/UVs cleanly without creating an undo entry, and clear pin gizmos."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        prev_hint = st.get("prev_hint")
        dirty = bool(st.get("dirty", False))

        if dirty:
            self._texpos_restore_original(st)

        self._texpos_state = None
        self._texpos_clear_gizmos()
        if dirty and hasattr(self, "render_model"):
            self.render_model()
        else:
            self._texpos_render()
        if prev_hint is not None:
            self._texpos_show_hint(prev_hint)
        self._texpos_set_status("Texture position cancelled")
        return True

    # ------------------------------------------------------------------ interactive hooks for gui.py
    def _texpos_press(self, x, y) -> bool:
        """Left mouse press hook: grabs a pin if cursor is over one."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        pin_idx = self._texpos_pick_pin(x, y)
        if pin_idx is None:
            return False
        st["dragging_pin"] = pin_idx
        st["hover_pin"] = pin_idx
        self._texpos_draw_gizmos()
        self._texpos_render()
        ps: PinState = st["pin_state"]
        names = PIN_NAMES if ps.fixed_mode else FREE_PIN_NAMES
        self._texpos_set_status(f"Dragging {names[pin_idx]} · Shift=Toggle Fixed/Free · Enter=Done · Esc=Cancel")
        return True

    def _texpos_move(self, x, y) -> bool:
        """Mouse move hook: drags active pin along face plane, or highlights hovered pin."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        dragging = st.get("dragging_pin")
        if dragging is not None:
            new_st = self._texpos_ray_to_st(x, y)
            if new_st is not None:
                self.drag_texture_pin(dragging, new_st)
            return True

        hot = self._texpos_pick_pin(x, y)
        if hot != st.get("hover_pin"):
            st["hover_pin"] = hot
            self._texpos_draw_gizmos()
            self._texpos_render()
            if hot is not None:
                ps: PinState = st["pin_state"]
                names = PIN_NAMES if ps.fixed_mode else FREE_PIN_NAMES
                self._texpos_set_status(f"{names[hot]} · drag to adjust · Shift=Toggle Fixed/Free")
        return False

    def _texpos_release(self, x, y) -> bool:
        """Left mouse release hook: drops dragged pin and refines building preview at full resolution."""
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return False
        dragging = st.get("dragging_pin")
        if dragging is None:
            return False
        new_st = self._texpos_ray_to_st(x, y)
        st["dragging_pin"] = None
        if new_st is not None:
            self.drag_texture_pin(dragging, new_st)
        elif st.get("target_kind") == "building" and st.get("dirty"):
            self._texpos_apply_preview(out_px=TEXPOS_COMMIT_PX)
            self._texpos_draw_gizmos()
            self._texpos_render()
        else:
            self._texpos_draw_gizmos()
            self._texpos_render()
        return True

    def _texpos_key(self, key) -> bool:
        """Keyboard hook: Shift toggles Fixed/Free Pins, Enter/Return commits, Esc cancels, R resets."""
        if not self.is_texture_positioning():
            return False
        tok = _key_to_token(key)
        if tok == "shift":
            return self.toggle_texture_pin_mode()
        if tok == "enter":
            return self.finish_texture_position()
        if tok == "escape":
            return self.cancel_texture_position()
        if tok == "reset":
            return self.reset_texture_position()
        return False

    # ------------------------------------------------------------------ target resolution & setup
    def _texpos_resolve_hit(self, hit) -> dict | None:
        prj = self.project
        if isinstance(hit, dict):
            if hit.get("mid") is not None:
                return {"kind": "model", "mid": int(hit["mid"]), "part": hit.get("part"), "hit": hit}
            if hit.get("bid") is not None:
                bid = int(hit["bid"])
                surf = _normalize_surface_name(hit.get("surface"))
                if not surf:
                    fk = hit.get("face_key")
                    if (not fk and hit.get("pos") is not None and hit.get("normal") is not None
                            and hasattr(prj, "face_key_at")):
                        try:
                            fk = prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                 roof_part=bool(hit.get("roof", False)))
                        except Exception:
                            fk = None
                    if fk and hasattr(prj, "_face_key_kind"):
                        try:
                            surf = _normalize_surface_name(prj._face_key_kind(bid, fk))
                        except Exception:
                            surf = ""
                    if not surf and hit.get("roof"):
                        surf = "roof"
                    elif (not surf and hit.get("pos") is not None and hit.get("normal") is not None
                          and hasattr(prj, "surface_kind_at")):
                        try:
                            surf = _normalize_surface_name(prj.surface_kind_at(bid, hit["pos"], hit["normal"]))
                        except Exception:
                            surf = ""
                    if not surf and hit.get("normal") is not None:
                        n = np.asarray(hit["normal"], dtype=np.float64).ravel()
                        surf = "roof" if (len(n) >= 3 and abs(float(n[2])) >= 0.5) else "walls"
                    if not surf:
                        surf = self._texpos_default_building_surface(bid)
                return {"kind": "building", "bid": bid, "surface": surf, "hit": hit}

        # Fallback: infer from current selection
        mids = sorted(getattr(self, "selected_models", ()) or ())
        for mid in mids:
            m = prj.model(int(mid))
            if m is not None and getattr(m, "parts", None):
                part_idx = next((i for i, p in enumerate(m.parts) if getattr(p, "image", None) is not None), 0)
                return {"kind": "model", "mid": int(mid), "part": part_idx, "hit": None}

        bids = self._selected_building_ids() if hasattr(self, "_selected_building_ids") else []
        for bid in bids:
            b = prj.building(int(bid))
            if b is not None:
                surf = self._texpos_default_building_surface(int(bid))
                return {"kind": "building", "bid": int(bid), "surface": surf, "hit": None}
        return None

    def _texpos_default_building_surface(self, bid: int) -> str:
        prj = self.project
        overrides = prj.building_textures.get(int(bid), {})
        f_overrides = getattr(prj, "building_face_textures", {}).get(int(bid), {})
        for k in ("walls", "roof", "floor"):
            tex = overrides.get(k)
            if tex is None and f_overrides and hasattr(prj, "_face_key_kind"):
                tex = next((t for fk, t in f_overrides.items() if prj._face_key_kind(int(bid), fk) == k), None)
            if tex is None:
                tex = prj.textures.get(k)
            if tex is not None and getattr(tex, "image", None) is not None:
                return k
        return "walls"

    def _texpos_glue(self, st: dict) -> dict:
        """A face wearing a map piece glued to its building (map_piece.py): the pins start where the piece lies now,
        and what the pins place stays glued, so moving the building afterwards keeps it."""
        from .. import map_piece as mp

        tex, fk = st.get("orig_tex"), st.get("face_key")
        if not fk or not mp.is_pinned(tex):
            return st
        if st.get("plane_mode") == "roof_plane":
            def to_st(P):
                return P[:, :2]
        else:
            u_axis, base_z = np.asarray(st["u_axis"], float), float(st["base_z"])

            def to_st(P):
                return np.column_stack([P @ u_axis, P[:, 2] - base_z])
        g = mp.frame_to_face(self.project, st["bid"], st.get("merged_keys") or [fk], to_st)
        a = np.asarray(tex.pinned, float).reshape(2, 3)
        try:
            back = np.linalg.inv(a[:, :2])
        except np.linalg.LinAlgError:
            return st
        if g is None:
            return st
        pins = []
        for uv in DEFAULT_SOURCE_UVS:  # where each corner of the picture lies on the face now
            local = back @ (np.asarray(uv, float) - a[:, 2])
            pins.append(tuple(float(v) for v in g[:, :2] @ local + g[:, 2]))
        st["pin_state"] = PinState(fixed_mode=True, pins_2d=tuple(pins))
        st["glue"] = g
        return st

    def _texpos_setup_building(self, bid: int, surface: str, hit: dict | None) -> dict | None:
        prj = self.project
        b = prj.building(bid)
        if b is None:
            self._texpos_set_status(f"Building #{bid} not found")
            return None

        face_key = None
        f_overrides = getattr(prj, "building_face_textures", {}).get(bid, {})
        if hit is not None:
            fk = hit.get("face_key")
            if not fk and hit.get("pos") is not None and hit.get("normal") is not None and hasattr(prj, "face_key_at"):
                try:
                    fk = prj.face_key_at(bid, hit["pos"], hit["normal"], roof_part=bool(hit.get("roof", False)))
                except Exception:
                    fk = None
            if fk and fk in f_overrides:
                face_key = str(fk)
        elif f_overrides and surface not in prj.building_textures.get(bid, {}) and hasattr(prj, "_face_key_kind"):
            face_key = next((fk for fk in f_overrides if prj._face_key_kind(bid, fk) == surface), None)

        merged_keys = None
        orig_merged = None
        if face_key is not None:
            orig_had_override = True
            orig_tex = f_overrides.get(face_key)
            tex = orig_tex
            merged_keys = (
                prj.merged_face_keys(bid, face_key) if hasattr(prj, "merged_face_keys") else [face_key]
            )
            orig_merged = {k: (k in f_overrides, f_overrides.get(k)) for k in merged_keys}
        else:
            overrides = prj.building_textures.get(bid, {})
            orig_had_override = surface in overrides
            orig_tex = overrides.get(surface)
            tex = orig_tex or prj.textures.get(surface)
        if tex is None or getattr(tex, "image", None) is None:
            self._texpos_set_status(
                f"Building #{bid} ({surface}) has no texture yet · apply a texture first, then Texture → Position"
            )
            return None

        src_image = np.ascontiguousarray(np.asarray(tex.image)).copy()
        tex_name = str(getattr(tex, "name", "") or f"Positioned ({surface})")

        if surface in ("roof", "floor"):
            bounds = _building_roof_bounds_xy(b)
            if bounds is None:
                self._texpos_set_status(f"Building #{bid} has no valid roof geometry")
                return None
            x0, y0, x1, y1 = bounds
            hit_n = np.asarray(hit["normal"], dtype=np.float64).ravel()[:3] if (hit and hit.get("normal") is not None) else None
            if hit_n is not None and np.linalg.norm(hit_n) > 1e-9 and abs(float(hit_n[2])) >= 0.5:
                n_hat = hit_n / float(np.linalg.norm(hit_n))
            else:
                n_hat = np.array([0.0, 0.0, 1.0 if surface == "roof" else -1.0], dtype=np.float64)
            if hit and hit.get("pos") is not None:
                p_ref = np.asarray(hit["pos"], dtype=np.float64).ravel()[:3]
            else:
                z_val = float(getattr(b, "roof_z", 3.0) if surface == "roof" else getattr(b, "base_z", 0.0))
                p_ref = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), z_val], dtype=np.float64)

            face_bounds_st = (x0, y0, x1, y1)
            pin_state = _initial_building_pin_state(face_bounds_st, getattr(tex, "tile_w", x1 - x0), getattr(tex, "tile_h", y1 - y0))
            return {
                "target_kind": "building",
                "bid": bid,
                "surface": surface,
                "face_key": face_key,
                "merged_keys": merged_keys,
                "orig_merged": orig_merged,
                "src_image": src_image,
                "tex_name": tex_name,
                "orig_had_override": orig_had_override,
                "orig_tex": orig_tex,
                "face_bounds_st": face_bounds_st,
                "fit_bounds_st": face_bounds_st,
                "pin_state": pin_state,
                "plane_mode": "roof_plane",
                "u_axis": np.array([1.0, 0.0, 0.0], dtype=np.float64),
                "v_axis": np.array([0.0, 1.0, 0.0], dtype=np.float64),
                "normal": n_hat,
                "plane_origin": p_ref,
                "base_z": float(getattr(b, "base_z", 0.0)),
                "dragging_pin": None,
                "hover_pin": None,
                "dirty": False,
            }

        # Wall face: align (s, t) 1:1 with texturing.box_uv (s = along-wall u_axis, t = z - base_z)
        wall_frame = self._texpos_building_wall_frame(b, hit)
        if wall_frame is None:
            self._texpos_set_status(f"Could not determine wall plane on building #{bid}")
            return None
        u_axis, v_axis, n_hat, d_plane, face_bounds_st = wall_frame
        base_z = float(getattr(b, "base_z", 0.0))
        plane_origin = d_plane * n_hat + np.array([0.0, 0.0, base_z], dtype=np.float64)
        pin_state = _initial_building_pin_state(
            face_bounds_st,
            getattr(tex, "tile_w", face_bounds_st[2] - face_bounds_st[0]),
            getattr(tex, "tile_h", face_bounds_st[3] - face_bounds_st[1]),
        )
        return {
            "target_kind": "building",
            "bid": bid,
            "surface": surface,
            "face_key": face_key,
            "merged_keys": merged_keys,
            "orig_merged": orig_merged,
            "src_image": src_image,
            "tex_name": tex_name,
            "orig_had_override": orig_had_override,
            "orig_tex": orig_tex,
            "face_bounds_st": face_bounds_st,
            "fit_bounds_st": face_bounds_st,
            "pin_state": pin_state,
            "plane_mode": "ortho",
            "u_axis": u_axis,
            "v_axis": v_axis,
            "normal": n_hat,
            "plane_origin": plane_origin,
            "base_z": base_z,
            "dragging_pin": None,
            "hover_pin": None,
            "dirty": False,
        }

    def _texpos_building_wall_frame(self, b, hit: dict | None):
        """Return `(u_axis, v_axis, n_hat, d_plane, (s0, t0, s1, t1))` for a wall of building *b*."""
        prj = self.project
        base_z = float(getattr(b, "base_z", 0.0))
        roof_z = float(getattr(b, "roof_z", base_z + 3.0))

        # 1. Try actual building mesh wall triangles when available
        verts = np.zeros((0, 3), dtype=np.float64)
        faces = np.zeros((0, 3), dtype=np.int64)
        kinds = np.zeros(0, dtype=np.uint8)
        if hasattr(prj, "building_triangles"):
            try:
                verts, faces, kinds = prj.building_triangles(b.id)
            except Exception:
                verts, faces, kinds = np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8)

        wall_mask = (kinds == WALL) if len(kinds) else np.zeros(0, bool)
        hit_n = None
        if hit and hit.get("normal") is not None:
            rn = np.asarray(hit["normal"], dtype=np.float64).ravel()[:3]
            hn = np.array([rn[0], rn[1], 0.0], dtype=np.float64)
            hl = float(np.linalg.norm(hn))
            if hl > 1e-6:
                hit_n = hn / hl
        hit_pos = np.asarray(hit["pos"], dtype=np.float64).ravel()[:3] if (hit and hit.get("pos") is not None) else None

        if len(faces) and wall_mask.any():
            wf = faces[wall_mask]
            fn = face_normals(verts, wf)
            hn = np.column_stack([fn[:, 0], fn[:, 1], np.zeros(len(fn))])
            hlen = np.linalg.norm(hn, axis=1, keepdims=True)
            valid = hlen[:, 0] > 1e-6
            if valid.any():
                wf = wf[valid]
                hn = hn[valid] / hlen[valid]
                tri_centers = verts[wf].mean(axis=1)
                tri_areas = 0.5 * np.linalg.norm(
                    np.cross(verts[wf[:, 1]] - verts[wf[:, 0]], verts[wf[:, 2]] - verts[wf[:, 0]]),
                    axis=1,
                )
                if hit_n is not None:
                    n_hat = hit_n
                    dots = hn @ n_hat
                    same = dots > 0.92
                    if hit_pos is not None and same.any():
                        d_hit = float(np.dot(hit_pos, n_hat))
                        d_tri = tri_centers @ n_hat
                        near = same & (np.abs(d_tri - d_hit) < 0.35)
                        if near.any():
                            same = near
                    sel_faces = wf[same] if same.any() else wf
                else:
                    # Pick the largest planar wall group
                    best_key = None
                    groups: dict[tuple, list[int]] = {}
                    for i in range(len(wf)):
                        d_val = float(np.dot(tri_centers[i], hn[i]))
                        key = (round(float(hn[i, 0]), 2), round(float(hn[i, 1]), 2), round(d_val * 2.0) / 2.0)
                        groups.setdefault(key, []).append(i)
                    best_idx = max(groups.values(), key=lambda idxs: float(tri_areas[idxs].sum()))
                    sel_faces = wf[best_idx]
                    n_avg = hn[best_idx].mean(axis=0)
                    n_hat = n_avg / max(float(np.linalg.norm(n_avg)), 1e-9)

                u_axis, v_axis, n_hat = face_frame_from_normal(n_hat)
                pts = verts[np.unique(sel_faces.ravel())]
                d_plane = float(np.mean(pts @ n_hat))
                s_vals = pts @ u_axis
                t_vals = pts[:, 2] - base_z
                s0, s1 = float(s_vals.min()), float(s_vals.max())
                t0, t1 = float(t_vals.min()), float(t_vals.max())
                if s1 - s0 > 1e-4 and t1 - t0 > 1e-4:
                    return u_axis, v_axis, n_hat, d_plane, (s0, t0, s1, t1)

        # 2. Fallback directly from building polygon exterior edges
        poly = getattr(b, "polygon", None)
        if poly is None or poly.is_empty:
            return None
        from shapely.geometry.polygon import orient

        coords = np.asarray(orient(poly, sign=1.0).exterior.coords, dtype=np.float64)
        if len(coords) < 2:
            return None
        best_edge = None
        best_score = -1e18
        for i in range(len(coords) - 1):
            a, c = coords[i, :2], coords[i + 1, :2]
            e = c - a
            elen = float(np.linalg.norm(e))
            if elen <= 1e-6:
                continue
            out_n = np.array([e[1] / elen, -e[0] / elen, 0.0], dtype=np.float64)
            if hit_n is not None:
                score = float(np.dot(out_n, hit_n))
                if hit_pos is not None:
                    mid = np.array([0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1])])
                    score -= 0.01 * float(np.linalg.norm(mid - hit_pos[:2]))
            else:
                score = elen
            if score > best_score:
                best_score = score
                best_edge = (a, c, out_n)

        if best_edge is None:
            return None
        a, c, n_hat = best_edge
        u_axis, v_axis, n_hat = face_frame_from_normal(n_hat)
        pa = np.array([a[0], a[1], base_z], dtype=np.float64)
        pc = np.array([c[0], c[1], roof_z], dtype=np.float64)
        d_plane = float(np.dot(pa, n_hat))
        sa = float(np.dot(pa, u_axis))
        sc = float(np.dot(pc, u_axis))
        s0, s1 = (sa, sc) if sa <= sc else (sc, sa)
        t0, t1 = 0.0, max(roof_z - base_z, 0.1)
        return u_axis, v_axis, n_hat, d_plane, (s0, t0, s1, t1)

    def _texpos_setup_model(self, mid: int, part_index: int | None, hit: dict | None) -> dict | None:
        prj = self.project
        model = prj.model(mid)
        if model is None or not getattr(model, "parts", None):
            self._texpos_set_status(f"Model #{mid} not found")
            return None

        if part_index is None or not (0 <= int(part_index) < len(model.parts)):
            part_idx = next((i for i, p in enumerate(model.parts) if getattr(p, "image", None) is not None), 0)
        else:
            part_idx = int(part_index)

        orig_part = model.parts[part_idx]
        if getattr(orig_part, "image", None) is None:
            self._texpos_set_status(
                f"Model '{model.name}' part #{part_idx} has no texture yet · apply a texture first"
            )
            return None

        wparts = model.world_parts()
        Vw = np.asarray(wparts[part_idx][1], dtype=np.float64)
        Fw = np.asarray(wparts[part_idx][2], dtype=np.int64)
        if len(Vw) < 3:
            self._texpos_set_status(f"Model '{model.name}' part #{part_idx} has too few vertices")
            return None

        # Choose face normal from hit or dominant area-weighted part normal
        n_raw = None
        if hit and hit.get("normal") is not None:
            rn = np.asarray(hit["normal"], dtype=np.float64).ravel()[:3]
            if float(np.linalg.norm(rn)) > 1e-9:
                n_raw = rn / float(np.linalg.norm(rn))
        if n_raw is None:
            if len(Fw):
                fn = face_normals(Vw, Fw)
                areas = 0.5 * np.linalg.norm(
                    np.cross(Vw[Fw[:, 1]] - Vw[Fw[:, 0]], Vw[Fw[:, 2]] - Vw[Fw[:, 0]]),
                    axis=1,
                )
                weighted = (fn * areas[:, None]).sum(axis=0)
                if float(np.linalg.norm(weighted)) > 1e-9:
                    n_raw = weighted / float(np.linalg.norm(weighted))
                else:
                    n_raw = fn[int(np.argmax(areas))]
            else:
                n_raw = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        u_axis, v_axis, n_hat = face_frame_from_normal(n_raw)
        if hit and hit.get("pos") is not None:
            plane_origin = np.asarray(hit["pos"], dtype=np.float64).ravel()[:3]
        else:
            # Place pin plane on the front-most face along n_hat
            mean_pt = Vw.mean(axis=0)
            max_n = float(np.max((Vw - mean_pt) @ n_hat))
            plane_origin = mean_pt + max_n * n_hat

        rel = Vw - plane_origin
        pts_2d = np.ascontiguousarray(np.column_stack([rel @ u_axis, rel @ v_axis]), dtype=np.float64)
        s0, t0 = float(pts_2d[:, 0].min()), float(pts_2d[:, 1].min())
        s1, t1 = float(pts_2d[:, 0].max()), float(pts_2d[:, 1].max())
        if s1 - s0 < 1e-4:
            s0 -= 0.5
            s1 += 0.5
        if t1 - t0 < 1e-4:
            t0 -= 0.5
            t1 += 0.5
        face_bounds_st = (s0, t0, s1, t1)

        pin_state = estimate_pins_from_uvs(pts_2d, orig_part.uv, face_bounds_st, fixed_mode=True)
        return {
            "target_kind": "model",
            "mid": mid,
            "part_index": part_idx,
            "pts_2d": pts_2d,
            "orig_part": orig_part,
            "orig_color": model.color,
            "face_bounds_st": face_bounds_st,
            "fit_bounds_st": face_bounds_st,
            "pin_state": pin_state,
            "plane_mode": "ortho",
            "u_axis": u_axis,
            "v_axis": v_axis,
            "normal": n_hat,
            "plane_origin": plane_origin,
            "dragging_pin": None,
            "hover_pin": None,
            "dirty": False,
        }

    # ------------------------------------------------------------------ apply / restore
    def _texpos_apply_preview(
        self,
        *,
        out_px: int = TEXPOS_COMMIT_PX,
        state_override: dict | None = None,
        render_scene: bool = True,
    ) -> None:
        st = state_override if state_override is not None else getattr(self, "_texpos_state", None)
        if st is None:
            return
        prj = getattr(self, "project", None)
        if prj is None:
            return

        ps: PinState = st["pin_state"]
        if st["target_kind"] == "building":
            bid = st["bid"]
            surface = st["surface"]
            s0, t0, s1, t1 = st["face_bounds_st"]
            w_m = max(s1 - s0, 1e-4)
            h_m = max(t1 - t0, 1e-4)
            warped = bake_warped_face_image(
                st["src_image"],
                (s0, t0, s1, t1),
                ps,
                out_px=out_px,
                repeat=True,
            )
            g = st.get("glue")
            if g is not None:  # a map piece glued to its building stays glued, now placed by the pins
                pinned = np.vstack([(g[0] - np.array([0.0, 0.0, s0])) / w_m, (g[1] - np.array([0.0, 0.0, t0])) / h_m])
                tex = SurfaceTexture(warped, w_m, h_m, named_by_hand(st["tex_name"]),
                                     tuple(float(v) for v in pinned.ravel()))
            else:
                rolled = tiled_for_world_uv(warped, s0, t0, w_m, h_m)
                tex = SurfaceTexture(rolled, w_m, h_m, st["tex_name"], photo=getattr(st["orig_tex"], "photo", None))
            face_key = st.get("face_key")
            if face_key:
                slot = prj.building_face_textures.setdefault(bid, {})
                for k in (st.get("merged_keys") or [face_key]):
                    slot[k] = tex
            else:
                prj.building_textures.setdefault(bid, {})[surface] = tex
        else:
            model = prj.model(st["mid"])
            if model is None:
                return
            idx = st["part_index"]
            if not (0 <= idx < len(model.parts)):
                return
            new_uv = compute_face_uvs(st["pts_2d"], ps)
            new_parts = list(model.parts)
            from ..design_materials import remembered

            new_parts[idx] = remembered(replace(st["orig_part"], uv=new_uv), st["orig_part"])
            model.parts = new_parts
            model.color = None
            model._bounds_cache = None

        if render_scene and hasattr(self, "render_model"):
            self.render_model()

    def _texpos_restore_original(self, st: dict) -> None:
        prj = getattr(self, "project", None)
        if prj is None or st is None:
            return
        if st["target_kind"] == "building":
            bid = st["bid"]
            surface = st["surface"]
            face_key = st.get("face_key")
            if face_key:
                orig_merged = st.get("orig_merged")
                if orig_merged:
                    for k, (had_ov, old_t) in orig_merged.items():
                        if had_ov:
                            prj.building_face_textures.setdefault(bid, {})[k] = old_t
                        else:
                            fslot = prj.building_face_textures.get(bid)
                            if fslot is not None:
                                fslot.pop(k, None)
                    fslot = prj.building_face_textures.get(bid)
                    if fslot is not None and not fslot:
                        prj.building_face_textures.pop(bid, None)
                else:
                    fslot = prj.building_face_textures.get(bid)
                    if st["orig_had_override"]:
                        prj.building_face_textures.setdefault(bid, {})[face_key] = st["orig_tex"]
                    elif fslot is not None:
                        fslot.pop(face_key, None)
                        if not fslot:
                            prj.building_face_textures.pop(bid, None)
            else:
                slot = prj.building_textures.get(bid)
                if st["orig_had_override"]:
                    prj.building_textures.setdefault(bid, {})[surface] = st["orig_tex"]
                elif slot is not None:
                    slot.pop(surface, None)
                    if not slot:
                        prj.building_textures.pop(bid, None)
        else:
            model = prj.model(st["mid"])
            if model is not None and 0 <= st["part_index"] < len(model.parts):
                parts = list(model.parts)
                parts[st["part_index"]] = st["orig_part"]
                model.parts = parts
                model.color = st["orig_color"]
                model._bounds_cache = None

    # ------------------------------------------------------------------ 3D <-> 2D face projection
    def _texpos_face_offset(self, st: dict) -> float:
        s0, t0, s1, t1 = st["face_bounds_st"]
        span = max(s1 - s0, t1 - t0, 0.2)
        return float(np.clip(0.005 * span, 0.015, 0.08))

    def _texpos_st_to_world(self, st: dict, coord_st: tuple[float, float], *, extra_n: float = 0.0) -> np.ndarray:
        s, t = float(coord_st[0]), float(coord_st[1])
        n_hat = st["normal"]
        if st.get("plane_mode") == "roof_plane":
            p_ref = st["plane_origin"]
            nz = float(n_hat[2])
            if abs(nz) > 1e-6:
                z = float(p_ref[2]) - (float(n_hat[0]) * (s - float(p_ref[0])) + float(n_hat[1]) * (t - float(p_ref[1]))) / nz
            else:
                z = float(p_ref[2])
            base = np.array([s, t, z], dtype=np.float64)
        else:
            base = st["plane_origin"] + s * st["u_axis"] + t * st["v_axis"]
        return base + extra_n * n_hat

    def _texpos_ray_to_st(self, x, y) -> tuple[float, float] | None:
        st = getattr(self, "_texpos_state", None)
        if st is None or not hasattr(self, "_display_ray"):
            return None
        try:
            origin, direction = self._display_ray(x, y)
        except Exception:
            return None
        o = np.asarray(origin, dtype=np.float64).ravel()[:3]
        d = np.asarray(direction, dtype=np.float64).ravel()[:3]
        n_hat = st["normal"]
        denom = float(np.dot(d, n_hat))
        if abs(denom) < 1e-9:
            return None
        t_ray = float(np.dot(st["plane_origin"] - o, n_hat)) / denom
        if not math.isfinite(t_ray):
            return None
        hit_p = o + t_ray * d
        if st.get("plane_mode") == "roof_plane":
            return (float(hit_p[0]), float(hit_p[1]))
        rel = hit_p - st["plane_origin"]
        return (float(np.dot(rel, st["u_axis"])), float(np.dot(rel, st["v_axis"])))

    def _texpos_world_to_screen(self, p: np.ndarray) -> tuple[float, float, float] | None:
        plotter = getattr(self, "plotter", None)
        ren = getattr(plotter, "renderer", None) if plotter is not None else None
        if ren is None:
            return None
        ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
        ren.WorldToDisplay()
        dp = ren.GetDisplayPoint()
        return (float(dp[0]), float(dp[1]), float(dp[2]))

    def _texpos_pick_pin(self, x, y) -> int | None:
        st = getattr(self, "_texpos_state", None)
        if st is None:
            return None
        ps: PinState = st["pin_state"]
        lift = self._texpos_face_offset(st)
        stem_h = lift * 2.5
        best = None
        for idx in range(4):
            # Check both tip on face and pin head so clicking anywhere on the push-pin hits cleanly
            for extra in (lift, lift + stem_h):
                w = self._texpos_st_to_world(st, ps.pins_2d[idx], extra_n=extra)
                sp = self._texpos_world_to_screen(w)
                if sp is None:
                    continue
                dist = math.hypot(sp[0] - float(x), sp[1] - float(y))
                if dist <= TEXPOS_PICK_PX:
                    rank = (round(dist / 3.0), sp[2])
                    if best is None or rank < best[0]:
                        best = (rank, idx)
        return None if best is None else best[1]

    # ------------------------------------------------------------------ 3D pin gizmos
    def _texpos_draw_gizmos(self) -> None:
        st = getattr(self, "_texpos_state", None)
        plotter = getattr(self, "plotter", None)
        if st is None or plotter is None:
            return
        try:
            import pyvista as pv
        except Exception:
            return

        ps: PinState = st["pin_state"]
        lift = self._texpos_face_offset(st)
        stem_h = lift * 2.5
        base_pts = np.array([self._texpos_st_to_world(st, p, extra_n=lift) for p in ps.pins_2d], dtype=np.float64)
        head_pts = np.array([self._texpos_st_to_world(st, p, extra_n=lift + stem_h) for p in ps.pins_2d], dtype=np.float64)

        # 1. Connecting dashed UV quad frame (0 -> 1 -> 3 -> 2 -> 0)
        dash_pts, dash_lines = _dashed_quad_segments(base_pts, dashes_per_edge=12)
        frame_color = (0.15, 0.15, 0.18) if ps.fixed_mode else (1.0, 0.96, 0.65)
        plotter.add_mesh(
            pv.PolyData(dash_pts, lines=dash_lines),
            color=frame_color,
            line_width=2.0,
            name=_GIZMO_FRAME_ACTOR,
            pickable=False,
            reset_camera=False,
            lighting=False,
            render=False,
        )

        # 2. Push-pin needles connecting face pin tip -> pin head
        stem_pts = np.vstack([base_pts, head_pts])
        stem_lines = np.concatenate([[2, i, i + 4] for i in range(4)]).astype(np.int64)
        plotter.add_mesh(
            pv.PolyData(stem_pts, lines=stem_lines),
            color=(0.15, 0.15, 0.18),
            line_width=2.2,
            name=_GIZMO_STEMS_ACTOR,
            pickable=False,
            reset_camera=False,
            lighting=False,
            render=False,
        )

        # 3. Crisp outer halo (dark outline in Fixed mode, bright white ring in Free mode)
        halo_rgb = (255, 255, 255) if not ps.fixed_mode else (28, 28, 32)
        halo_cloud = pv.PolyData(head_pts)
        halo_cloud["rgb"] = np.tile(np.array(halo_rgb, dtype=np.uint8), (4, 1))
        plotter.add_mesh(
            halo_cloud,
            scalars="rgb",
            rgb=True,
            point_size=22,
            render_points_as_spheres=True,
            name=_GIZMO_HALO_ACTOR,
            pickable=False,
            reset_camera=False,
            lighting=False,
            render=False,
            show_scalar_bar=False,
        )

        # 4. 4 colored pin heads (Red/Green/Blue/Yellow in Fixed mode; crisp Yellow in Free mode)
        palette = PIN_COLOURS if ps.fixed_mode else FREE_PIN_COLOURS
        active = st.get("dragging_pin") if st.get("dragging_pin") is not None else st.get("hover_pin")
        pin_rgb = np.zeros((4, 3), dtype=np.uint8)
        for i, col in enumerate(palette):
            c = np.array(col, dtype=np.float64)
            if active == i:
                c = np.clip(c * 1.18 + 0.10, 0.0, 1.0)
            pin_rgb[i] = np.clip(np.rint(c * 255.0), 0, 255).astype(np.uint8)

        pin_cloud = pv.PolyData(head_pts)
        pin_cloud["rgb"] = pin_rgb
        plotter.add_mesh(
            pin_cloud,
            scalars="rgb",
            rgb=True,
            point_size=16,
            render_points_as_spheres=True,
            name=_GIZMO_PINS_ACTOR,
            pickable=False,
            reset_camera=False,
            lighting=False,
            render=False,
            show_scalar_bar=False,
        )
        self._texpos_actors = list(_GIZMO_ALL_ACTORS)

    def _texpos_clear_gizmos(self) -> None:
        plotter = getattr(self, "plotter", None)
        names = list(getattr(self, "_texpos_actors", ()) or _GIZMO_ALL_ACTORS)
        if plotter is not None:
            for name in names:
                try:
                    plotter.remove_actor(name, render=False)
                except Exception:
                    pass
        self._texpos_actors = []

    # ------------------------------------------------------------------ UI feedback helpers
    def _texpos_render(self) -> None:
        plotter = getattr(self, "plotter", None)
        if plotter is not None and hasattr(plotter, "render"):
            try:
                plotter.render()
            except Exception:
                pass

    def _texpos_show_hint(self, text: str | None) -> None:
        if text is None:
            return
        if hasattr(self, "_hint"):
            try:
                self._hint(text)
            except Exception:
                pass

    def _texpos_set_status(self, text: str) -> None:
        sb = getattr(self, "statusBar", None)
        if callable(sb):
            try:
                bar = sb()
                if bar is not None:
                    bar.showMessage(str(text))
            except Exception:
                pass
