"""SketchUp-grade 60 FPS input coalescing and GPU-accelerated fast drag transforms.

Why drags felt heavy before:
* High-polling-rate mice (125–1000 Hz) invoked ``_drag_update`` synchronously on every raw OS mouse move without
  frame pacing, building up an event backlog behind the cursor.
* Every single pixel of a Move / Rotate / Scale drag rebuilt the full scene mesh, re-hashed every surface via
  ``piece_digest``, triangulated all building shadows via ``shapely.union_all``, rebuilt every outline and sticker
  texture, and triggered blocking ``glReadPixels`` stalls in ``GlassBackdrop``.

How this module makes dragging and hovering feel buttery smooth at 60 FPS:
1. :class:`InputPacer`: coalesces high-frequency mouse-move bursts to the active graphics-profile frame budget
   (60 / 45 / 30 FPS) with zero first-event latency and guaranteed synchronous :meth:`InputPacer.flush` before
   mouse release / drag commit so drop coordinates stay 100% pixel-exact.
2. :class:`GpuDragSession`: on the first real drag step of a rigid ``move`` / ``rotate`` / ``scale`` drag,
   splits dragged buildings once into lightweight proxy actors (and grabs existing 3D model / sticker / highlight
   actors directly), then updates ONLY their 4x4 ``vtkMatrix4x4`` via ``SetUserMatrix`` (< 0.2 ms/frame) while
   ``Project`` stays synchronously updated in memory. On release or cancel, every actor's original matrix is
   restored and temporary proxy actors are removed cleanly.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt
from vtkmodules.vtkCommonMath import vtkMatrix4x4

from .. import door_holes


# ------------------------------------------------------------------ 4x4 affine transform builders
def translation_matrix(dx: float, dy: float, dz: float = 0.0) -> np.ndarray:
    """4x4 homogeneous translation matrix matching ``Project.move_items``."""
    m = np.eye(4, dtype=float)
    m[0, 3] = float(dx)
    m[1, 3] = float(dy)
    m[2, 3] = float(dz)
    return m


def rotation_z_matrix(angle_deg: float, origin_xy) -> np.ndarray:
    """4x4 rotation around vertical Z axis through ``origin_xy`` matching ``Project.rotate_items``."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=float)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    m[0, 3] = ox - (c * ox - s * oy)
    m[1, 3] = oy - (s * ox + c * oy)
    return m


def rotation_axis_matrix(angle_deg: float, axis: str, centre3) -> np.ndarray:
    """4x4 rotation around world ``"x"`` / ``"y"`` / ``"z"`` axis through ``centre3`` (3D tilt)."""
    cx, cy, cz = float(centre3[0]), float(centre3[1]), float(centre3[2])
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    r = np.eye(3, dtype=float)
    key = str(axis).lower()
    if key == "x":
        r[1, 1], r[1, 2], r[2, 1], r[2, 2] = c, -s, s, c
    elif key == "y":
        r[0, 0], r[0, 2], r[2, 0], r[2, 2] = c, s, -s, c
    else:
        r[0, 0], r[0, 1], r[1, 0], r[1, 1] = c, -s, s, c
    m = np.eye(4, dtype=float)
    m[:3, :3] = r
    p = np.array([cx, cy, cz], dtype=float)
    m[:3, 3] = p - r @ p
    return m


def scaling_matrix(factor: float, origin_xyz) -> np.ndarray:
    """4x4 uniform scaling around ``origin_xyz`` matching ``Project.scale_items``."""
    f = float(factor)
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    m = np.eye(4, dtype=float)
    m[0, 0] = m[1, 1] = m[2, 2] = f
    m[0, 3] = ox * (1.0 - f)
    m[1, 3] = oy * (1.0 - f)
    m[2, 3] = oz * (1.0 - f)
    return m


def _vtk_to_numpy(mat: vtkMatrix4x4) -> np.ndarray:
    out = np.empty((4, 4), dtype=float)
    for r in range(4):
        for c in range(4):
            out[r, c] = mat.GetElement(r, c)
    return out


def _numpy_to_vtk(arr: np.ndarray) -> vtkMatrix4x4:
    mat = vtkMatrix4x4()
    mat.DeepCopy([float(x) for x in np.asarray(arr, dtype=float).ravel()])
    return mat


def compose_vtk_matrix(delta_4x4: np.ndarray, base_vtk: vtkMatrix4x4 | None = None) -> vtkMatrix4x4:
    """Compose ``delta_4x4 @ base_vtk`` (preserving instanced actors' original transforms)."""
    delta = np.asarray(delta_4x4, dtype=float)
    if base_vtk is None:
        return _numpy_to_vtk(delta)
    return _numpy_to_vtk(delta @ _vtk_to_numpy(base_vtk))


def _clone_vtk_matrix(mat: vtkMatrix4x4 | None) -> vtkMatrix4x4 | None:
    if mat is None:
        return None
    copy = vtkMatrix4x4()
    copy.DeepCopy(mat)
    return copy


# ------------------------------------------------------------------ 60 FPS mouse-move coalescer
class InputPacer:
    """Coalesce high-frequency mouse-move streams to at most ``fps`` callbacks per second.

    * First move after an idle interval runs **immediately** (zero input lag).
    * Additional moves arriving inside the same frame budget overwrite the pending ``(x, y)`` and fire once when
      the frame budget expires via ``Qt.PreciseTimer``.
    * :meth:`flush` synchronously delivers any queued ``(x, y)`` immediately (called before mouse release / click
      so final drag positions are never dropped).
    """

    def __init__(self, parent, callback: Callable[[int, int], None], fps: float = 60.0):
        self._callback = callback
        self._interval = 1.0 / max(1.0, float(fps))
        self._last: float | None = None
        self._pending: tuple[int, int] | None = None
        qparent = parent if isinstance(parent, QtCore.QObject) else None
        self._timer = QtCore.QTimer(qparent, singleShot=True, timeout=self.flush)
        self._timer.setTimerType(Qt.PreciseTimer)

    def set_fps(self, fps: float) -> None:
        self._interval = 1.0 / max(1.0, float(fps))

    def has_pending(self) -> bool:
        return self._pending is not None

    def push(self, x: int, y: int) -> None:
        """Deliver ``(x, y)`` immediately when the frame budget allows, else coalesce onto the next frame tick."""
        self._pending = (int(x), int(y))
        now = time.perf_counter()
        if self._last is None or (now - self._last) >= self._interval:
            self.flush()
            return
        if not self._timer.isActive():
            wait_ms = max(1, int(math.ceil((self._interval - (now - self._last)) * 1000.0)))
            self._timer.start(wait_ms)

    def flush(self) -> bool:
        """Synchronously dispatch the latest queued ``(x, y)`` if one is waiting. Returns True if dispatched."""
        self._timer.stop()
        pos = self._pending
        if pos is None:
            return False
        self._pending = None
        self._last = time.perf_counter()
        self._callback(pos[0], pos[1])
        return True

    def cancel(self) -> None:
        """Discard any pending mouse move and stop the timer."""
        self._timer.stop()
        self._pending = None


# ------------------------------------------------------------------ GPU-accelerated rigid drag session
def _has_cutting_component(prj, bids: set[int], mids: set[int]) -> bool:
    """True when any dragged item belongs to a wall-cutting component (must rebuild host wall mesh live)."""
    if not getattr(prj, "groups", None):
        return False
    for g in prj.groups:
        if not getattr(g, "definition", None):
            continue
        gb, gm = prj.group_items(g.id)
        if not ((bids & set(gb)) or (mids & set(gm))):
            continue
        defn = prj.definition(g.definition)
        if defn is not None and getattr(defn, "cut_opening", False):
            return True
    return False


def _resolved_drag_items(prj, drag: dict) -> tuple[set[int], set[int]]:
    """Return ``(bids, mids)`` including models attached to dragged buildings and any stored in ``drag['base']``."""
    bids = {int(i) for i in (drag.get("ids") or ())}
    mids = {int(i) for i in (drag.get("mids") or ())}
    if hasattr(prj, "_with_attached"):
        mids = set(prj._with_attached(bids, mids))
    base_models = (drag.get("base") or {}).get("models")
    if base_models:
        mids |= {int(i) for i in base_models}
    return bids, mids


def can_use_gpu_proxy(win, drag: dict) -> bool:
    """True when *drag* can safely use the GPU ``SetUserMatrix`` fast path without rebuilding the whole scene."""
    if drag is None or drag.get("kind") not in ("move", "rotate", "scale"):
        return False
    if drag.get("copy"):  # Ctrl-copy creates brand-new items not yet in model_actors; fast-drag path draws them cleanly
        return False
    if drag.get("roof_alone") or bool((drag.get("base") or {}).get("roofs")):
        # Moving a free roof leaves its walls behind, so we cannot move the whole building as one proxy
        return False
    if getattr(win, "section", None) is not None and getattr(win, "section_on", False):
        # Active section planes clip world geometry dynamically; redraw live so the cut tracks the move
        return False
    if len(getattr(win, "order", [None])) > 1:  # split Plan / Elevation views need live plan sync
        return False
    if getattr(win, "is_presenting", False):
        return False
    cmp = getattr(win, "compare", None)
    if cmp is not None and getattr(cmp, "active", False):
        return False
    if getattr(win, "_facecam", None):  # face-camera groups turn dynamically per frame
        return False
    if (drag.get("base") or {}).get("holes") is not None and _walls_look_special(win):
        return False
    prj = win.project
    raw_bids, raw_mids = _resolved_drag_items(prj, drag)
    if not raw_bids and not raw_mids:
        return False
    ub, um = prj._unlocked(raw_bids, raw_mids)
    if not ub and not um:
        return False
    # Partially locked selections keep locked items still while unlocked items move; redraw live so highlights match
    if len(ub) != len(raw_bids) or len(um) != len(raw_mids):
        return False
    if _has_cutting_component(prj, set(ub), set(um)):
        return False
    return True


MANY_WALLS = 4  # doors of more houses than this dragged at once: their walls change when the mouse lets go


def _walls_look_special(win) -> bool:
    """Do the walls have a look that one drawn on its own (ui/cuttools.LiveBuilding) would lose: cut by the section box,
    in the colours of their tags, see-through?"""
    box = win.section_box() if hasattr(win, "section_box") else None
    if (box is not None and box["on"]) or getattr(win, "_ml_by_tag", False):
        return True
    return win.face_style not in ("wire", "xray") and any(
        actor.GetProperty().GetOpacity() < 1.0 for o, actor in zip(win.model_objs, win.model_actors)
        if getattr(o, "building_ids", None) is not None)


def drag_transform_matrix(prj, drag: dict) -> np.ndarray | None:
    """Compute the exact 4x4 affine transform matrix for *drag*'s current state, or None if unavailable."""
    kind = drag.get("kind")
    if kind == "move":
        last = drag.get("last")
        if last is None:
            return None
        if len(last) == 3:
            return translation_matrix(last[0], last[1], last[2])
        return translation_matrix(last[0], last[1], 0.0)
    if kind == "rotate":
        angle = drag.get("angle")
        if angle is None:
            return None
        axis = str(drag.get("axis", "z")).lower()
        if axis != "z" and drag.get("centre3") is not None:
            return rotation_axis_matrix(angle, axis, drag["centre3"])
        origin = drag.get("origin")
        if origin is None:
            return None
        return rotation_z_matrix(angle, origin)
    if kind == "scale":
        factor = drag.get("scale_factor")
        if factor is None:
            return None
        origin = drag.get("origin")
        if origin is None:
            return None
        base = drag.get("base")
        bounds = prj._pose_bounds(base) if base is not None else None
        z0 = float(bounds[0][2]) if bounds is not None else 0.0
        return scaling_matrix(factor, (float(origin[0]), float(origin[1]), z0))
    return None


class GpuDragSession:
    """Holds GPU proxy actors and original actor matrices for one active rigid Move / Rotate / Scale drag."""

    def __init__(self, win, drag: dict):
        self.win = win
        self.drag = drag
        self.active = False
        self._tracked: list[tuple[object, vtkMatrix4x4 | None]] = []
        self._proxy_actors: list[object] = []
        self._hidden_bids: set[int] = set()
        self._last_mat: np.ndarray | None = None
        self._deferred_buildings = False
        self._deferred_walls = False
        self._deferred_stickers: set[int] = set()
        self._holes = (drag.get("base") or {}).get("holes")  # of doors that leave their wall (door_holes.py)
        self._drawn: dict = {}  # {id: Building} as the model draws them while this session goes on
        self._back: np.ndarray | None = None  # from where things were when it began to where the drag began
        self._steps = 0
        self.walls_wait = self._holes is not None and len({d.host for d in self._holes.doors}) > MANY_WALLS
        self.again = False  # it ended because a door came to another house: a new one can go on from there

    def activate(self) -> bool:
        """Prepare dragged actors once on the first drag update. Returns False to fall back to regular redraw."""
        if self.active:
            return True
        win = self.win
        prj = win.project
        raw_bids, raw_mids = _resolved_drag_items(prj, self.drag)
        ub, um = prj._unlocked(raw_bids, raw_mids)
        bid_set, mid_set = set(ub), set(um)
        if not bid_set and not mid_set:
            return False

        if self._holes is not None:
            self._drawn = {b.id: b for b in prj.buildings}
            if self._holes.before:  # (not the first session of this drag)
                so_far = drag_transform_matrix(prj, self.drag)
                if so_far is None or abs(np.linalg.det(so_far)) < 1e-12:
                    return False
                self._back = np.linalg.inv(so_far)

        tracked: list[tuple[object, vtkMatrix4x4 | None]] = []
        seen_ids: set[int] = set()

        def track(actor) -> None:
            if actor is None or id(actor) in seen_ids:
                return
            seen_ids.add(id(actor))
            tracked.append((actor, _clone_vtk_matrix(actor.GetUserMatrix())))

        hid_now = win._hidden_now() if hasattr(win, "_hidden_now") else (set(), set())
        out_now = win.outside_context() if hasattr(win, "outside_context") else (set(), set())
        hid_b = set(hid_now[0]) | set(out_now[0])
        hid_m = set(hid_now[1]) | set(out_now[1])
        vis_bids = bid_set - hid_b
        vis_mids = mid_set - hid_m
        if not vis_bids and not vis_mids:
            return False

        # 1. Existing 3D model actors move directly on the GPU (zero mesh rebuild!)
        if vis_mids:
            found_mids: set[int] = set()
            for obj, actor in zip(getattr(win, "model_objs", ()), getattr(win, "model_actors", ())):
                omid = getattr(obj, "model_id", None)
                if omid in vis_mids:
                    track(actor)
                    found_mids.add(int(omid))
            if not vis_mids.issubset(found_mids):
                # Some dragged models aren't currently in model_actors (e.g. just added); fall back safely.
                return False
            mh = win.plotter.actors.get("model_highlight")
            sel_m = set(getattr(win, "selected_models", ()))
            if mh is not None and sel_m and sel_m <= mid_set:
                track(mh)

        # 2. Stickers attached to dragged buildings or models move along in lockstep via the same GPU matrix!
        for st in getattr(prj, "stickers", ()):
            if (st.building_id is not None and st.building_id in bid_set) or (
                st.model_id is not None and st.model_id in mid_set
            ):
                act = win.sticker_actors.get(id(st))
                if act is not None:
                    track(act)

        # 3. Dragged buildings: build lightweight proxy actors ONCE from the pre-drag base pose,
        #    and hide those buildings from the static merged mesh & static outlines until _end_drag().
        proxy_actors: list[object] = []
        if vis_bids:
            if prj.building_mesh is None or not len(prj.building_mesh.faces):
                return False
            from .. import depth_order
            from ..gui import make_texture, poly_mesh

            all_bids = {b.id for b in prj.buildings}
            other_bids = (all_bids - vis_bids) | hid_b
            objs = prj._building_mesh_objects(hidden=other_bids, plain=win._before)
            if not objs:
                return False
            shading = win._shading_kw()
            kept_tex = getattr(win, "_model_textures", {})
            prev_fast = getattr(win, "_in_fast_drag", False)
            try:
                for idx, o in enumerate(objs):
                    textured = o.uv is not None and o.image is not None and win.face_style == "textured"
                    mesh = poly_mesh(o.vertices, o.faces, o.uv if o.image is not None else None)
                    name = f"_drag_proxy_{idx}"
                    common = dict(
                        name=name,
                        reset_camera=False,
                        ambient=0.25,
                        diffuse=0.85,
                        pickable=False,
                        remove_existing_actor=False,
                        render=False,
                        **shading,
                    )
                    if textured:
                        tex_entry = kept_tex.get(id(o.image))
                        tex = tex_entry[1] if (tex_entry is not None and tex_entry[0] is o.image) else make_texture(o.image, True)
                        actor = win.plotter.add_mesh(mesh, texture=tex, color="white", **common)
                    else:
                        actor = win.plotter.add_mesh(mesh, color=win._style_colour(o), **common)
                    win._style_actor(actor)
                    depth_order.place(actor, o.back)
                    proxy_actors.append(actor)
                    track(actor)

                # Hide the dragged buildings from static merged mesh + static outlines ONCE for the entire drag
                self._hidden_bids = set(vis_bids)
                win._drag_hidden_bids = set(vis_bids)
                win._in_fast_drag = True
                try:
                    win._render_model_now()
                    win._render_outlines_now()
                finally:
                    win._in_fast_drag = prev_fast
            except Exception:
                # Never leak partial proxy actors or hidden-building state if setup fails midway
                try:
                    ren = win.plotter.renderer
                    for a in proxy_actors:
                        ren.RemoveActor(a)
                    ren.Modified()
                except Exception:
                    pass
                win._drag_hidden_bids = set()
                self._hidden_bids.clear()
                raise

            # Track the highlight actor (which outlines the dragged buildings!) so it glides smoothly on GPU
            if win.highlight_actor is not None and set(win._selected_building_ids()) == bid_set:
                track(win.highlight_actor)

        # Track the group selection box (rebuilt by _render_model_now/_render_outlines_now above) when every
        # selected group is moving with this drag.
        grp_actor = win.plotter.actors.get("group_highlight")
        if grp_actor is not None and hasattr(win, "selected_group_ids"):
            sel_gids = list(win.selected_group_ids())
            if sel_gids and all(
                set(prj.group_items(gid)[0]) <= bid_set and set(prj.group_items(gid)[1]) <= mid_set
                for gid in sel_gids
            ):
                track(grp_actor)

        self._tracked = tracked
        self._proxy_actors = proxy_actors
        self.active = True
        return True

    def apply(self, delta_4x4: np.ndarray) -> bool:
        """Apply *delta_4x4* to all tracked actors on the GPU in < 0.1 ms."""
        if not self.active or not self._tracked:
            return False
        delta = np.asarray(delta_4x4, dtype=float)
        if not np.all(np.isfinite(delta)):
            return False
        self._last_mat = delta.copy()
        if self._back is not None:
            delta = delta @ self._back
        for actor, orig in self._tracked:
            actor.SetUserMatrix(compose_vtk_matrix(delta, orig))
        if self._holes is not None and not self._draw_wall():
            return False
        self._steps += 1
        return True

    def _draw_wall(self) -> bool:
        """The wall that a door is dragged along, drawn with its hole where the door is now. False when that takes more
        than one building (the door goes from one to another): the model is drawn again then."""
        win, prj = self.win, self.win.project
        live = getattr(win, "_live", None)
        bids = {i for i in self._holes.before if prj.building(i) is not self._drawn.get(i)}
        bids |= set() if live is None else {live["bid"]}
        if not bids:
            return True
        hidden = set(win._hidden_now()[0]) | set(win.outside_context()[0]) | set(win.hidden_roof_ids)
        if len(bids) > 1 or bids & hidden:
            self.again = self._steps > 0 and not bids & hidden
            return False
        bid = bids.pop()
        block = prj.building_block(bid)
        win._live_show(bid, block.vertices, block.faces, block.kinds, solid=prj.view_solid(bid))
        for name in win._live["names"]:
            win.plotter.actors[name].SetPickable(True)  # the door is held by the wall under the mouse
        for st in prj.stick_on_block(bid, block):  # the pictures on it: closed and open where the wall is
            win._render_sticker(st, render=False)
        win.render_group_marks()  # the box round the door
        return True

    def note_deferred(self, buildings: bool, stickers=(), walls: bool = False) -> None:
        """*walls*: only the walls that doors were dragged along changed (door_holes.py)."""
        if buildings:
            self._deferred_buildings = True
        self._deferred_walls |= bool(walls)
        if stickers:
            self._deferred_stickers.update(int(i) for i in stickers)

    def flush_project(self) -> None:
        """Commit any deferred Project._rebuild() / _refresh_stickers() once when the drag finishes."""
        prj = self.win.project
        if self.walls_wait and self._steps:
            self._deferred_walls |= door_holes.follow(prj, self._holes, rebuild=False)
        if self._deferred_buildings or self._deferred_walls:
            near = {} if self._deferred_buildings else {"walls": self._holes.before,
                                                        "pictures": set(self._deferred_stickers)}
            self._deferred_buildings = self._deferred_walls = False
            self._deferred_stickers.clear()
            prj._rebuild(**near)
        elif self._deferred_stickers:
            only = set(self._deferred_stickers)
            self._deferred_stickers.clear()
            prj._refresh_stickers(only=only)

    def cleanup(self) -> None:
        """Restore every tracked actor's original UserMatrix, flush deferred project rebuilds, and remove proxies."""
        win = self.win
        if self._holes is not None:
            win._live_clear()
        for actor, orig in self._tracked:
            try:
                actor.SetUserMatrix(orig)
            except Exception:
                pass
        self._tracked.clear()
        if self._proxy_actors:
            try:
                ren = win.plotter.renderer
                for a in self._proxy_actors:
                    ren.RemoveActor(a)
                ren.Modified()
            except Exception:
                pass
            self._proxy_actors.clear()
        if self._hidden_bids:
            win._drag_hidden_bids = set()
            self._hidden_bids.clear()
        self.flush_project()
        self.active = False
        self._last_mat = None
