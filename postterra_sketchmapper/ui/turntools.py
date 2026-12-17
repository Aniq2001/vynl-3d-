"""Rotate turns anything (turning.py does the sums).

In the Rotate tool:

* the Right / Left arrow tilts models (and groups of models) round the red / green axis, as SketchUp; Up, Down or the
  same arrow again goes back to the blue (up) axis. Buildings stay upright. A tilt typed after the drag is exact;
  after a Ctrl copy, 5x or /5 makes more copies along the tilt.
* a press on a dimension turns just that dimension round its middle (the arrows tilt it, too);
* a press on a guide line turns the guide round the point pressed;
* a press on the selected sticker turns it on its wall;
* a press on the edge of the section plane turns the plane round its own point (the arrows tilt it).

Typed commands: ``tilt`` (the selected models round red, green or blue) and ``turnscan`` (the scan itself round its
middle). Text labels put on a building or a model go with it (project.py, turning.py)."""
from __future__ import annotations

import numpy as np

from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import cad, turning
from ..cad import CadInputError
from ..handles import rotation_from_point
from ..project import guide_endpoints_3d
from .cadtools import _Ask
from .protractor_gizmo import ray_plane_intersect, signed_angle_in_plane

TURN_PIXELS = 10  # how near (screen pixels) a press must be to a dimension, guide or section edge to turn it
STEP_DEGREES = 15.0  # while snapping is on, as the Rotate tool


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _parse_turn_angle(text: str):
    """Parse degrees (``30``, ``-45°``) or roof slope (``4:12``) into float degrees; None if invalid."""
    from .sketchup_tools import parse_angle as _su_parse_angle

    val = _su_parse_angle(text)
    if val is not None:
        return float(val)
    try:
        return float(cad.parse_angle(text))
    except CadInputError:
        return None


class TurnTools:
    # ------------------------------------------------------------------ which axis Rotate turns round
    def _turn_axis_now(self) -> str:
        return getattr(self, "_turn_axis", "z")

    def _ext_turn_arrow(self, key) -> bool:
        """sketchup_extras.arrow_lock asks here first: in Rotate the arrows choose the axis. True when used."""
        from .sketchup_extras import ARROW_AXES

        if (self.click_mode != "rotatebld" or key not in ARROW_AXES or getattr(self, "is_presenting", False)
                or getattr(self, "command_running", False)):
            return False
        raw_axis = ARROW_AXES[key]
        axis = raw_axis or "z"
        released = False
        if axis == self._turn_axis_now():
            axis = "z"  # the same arrow again lets go
            released = True
        d = self._drag
        if d is not None and axis != "z" and d.get("kind") == "rotate" and d.get("ids"):
            self.statusBar().showMessage("Buildings stay upright: only models tilt round the "
                                         f"{turning.AXIS_WORDS[axis]} axis")
            return True
        self._turn_axis = axis
        if hasattr(self, "_pg_set_axis"):
            pg_axis = None if (raw_axis is None or (released and raw_axis != "z")) else axis
            self._pg_set_axis(pg_axis)
        if d is not None and (d.get("kind") == "rotate" or d.get("turn") in ("dim", "section")):
            self._turn_restart(d, axis)
        else:
            self.statusBar().showMessage(
                "Rotate turns round the blue (up) axis" if axis == "z" else
                f"Rotate tilts models round the {turning.AXIS_WORDS[axis]} axis · the same arrow again (or Down) "
                "goes back to the blue axis")
        return True

    def _turn_restart(self, d, axis):
        """The axis changed during a drag: back to how it was, then on from where the mouse is now."""
        prj = self.project
        if d.get("kind") == "rotate":
            prj._apply_transform(d["base"], np.eye(4))
            d["centre3"] = turning.items_middle(prj, d["base"])
            sess = d.get("_gpu_session")
            if sess is not None and sess.active:
                sess.apply(np.eye(4))
        else:
            self._turn_apply(d, 0.0)
        d["axis"], d["start3"], d["angle"] = axis, None, 0.0
        x, y = self.plotter.iren.interactor.GetEventPosition()
        if axis != "z" and d.get("centre3") is not None:  # on from where the mouse is now
            d["start3"] = self._plane_point(*self._display_ray(x, y), d["centre3"], axis)
        self._drag_update(x, y)

    def _plane_point(self, o, ray, centre, axis):
        """Where the mouse ray meets the plane through *centre* square to *axis*; None when it runs along it."""
        n = np.asarray(turning.AXES[axis], float)
        ray = np.asarray(ray, float)
        den = float(ray @ n)
        if abs(den) < 1e-9:
            return None
        t = float((np.asarray(centre, float) - np.asarray(o, float)) @ n) / den
        return None if t <= 0 else np.asarray(o, float) + t * ray

    def _step_angle(self, a: float) -> float:
        return round(a / STEP_DEGREES) * STEP_DEGREES if self._snap_step() else a

    # ------------------------------------------------------------------ tilting models (gui._drag_update asks here)
    def _ext_tilt_drag(self, d, o, ray, step):
        """A Rotate drag round the red or green axis: the status message, or None when nothing changed."""
        prj = self.project
        axis = d["axis"]
        if d.get("ids"):  # buildings in the selection: they stay upright
            d["axis"] = "z"
            self.statusBar().showMessage(f"Buildings stay upright: only models tilt round the "
                                         f"{turning.AXIS_WORDS[axis]} axis; turning round the blue axis")
            return None
        if d.get("centre3") is None:
            d["centre3"] = turning.items_middle(prj, d["base"])
        p = self._plane_point(o, ray, d["centre3"], axis)
        if p is None:
            return None
        if d.get("start3") is None:  # the point pressed, onto the plane the tilt turns in
            pos, n = np.asarray(d["pos"], float), np.asarray(turning.AXES[axis], float)
            d["start3"] = pos - n * float((pos - d["centre3"]) @ n)
        a = turning.drag_angle(axis, d["centre3"], d["start3"], p)
        if step:
            a = round(a / STEP_DEGREES) * STEP_DEGREES
        turning.turn_items(prj, [], d.get("mids", []), a, axis, centre=d["centre3"], checkpoint=False, base=d["base"])
        d["angle"] = a
        if hasattr(self, "_pg_show"):
            n_ax = np.asarray(turning.AXES[axis], float)
            bu = np.asarray(d["start3"], float) - np.asarray(d["centre3"], float)
            self._pg_show(
                d["centre3"],
                n_ax,
                label=f"On {turning.AXIS_WORDS[axis].title()} Axis",
                locked=True,
                base_u=bu if float(np.linalg.norm(bu)) > 1e-6 else None,
                angle_deg=a,
                render=False,
            )
        return (f"Tilted {a:.0f}° round the {turning.AXIS_WORDS[axis]} axis · type an angle to make it exact"
                + (" · 6x or /6 for more copies" if d.get("copy") else ""))

    def _tilt_typed(self, d, value) -> str:
        """sketchtools._typed_after_drag: an exact angle after a tilt."""
        turning.turn_items(self.project, [], d.get("mids", []), value, d["axis"], centre=d["centre3"],
                           checkpoint=False, base=d["base"])
        d["angle"] = value
        return f"Tilted exactly {value:.1f}° round the {turning.AXIS_WORDS[d['axis']]} axis"

    # ------------------------------------------------------------------ turning one thing on its own / 3D fold axis
    def _ext_turn_begin(self, x, y) -> bool:
        """gui._begin_drag asks here first in Rotate: handles active custom 3D fold clicks, single-item turns
        (dimension, sticker, guide, section plane), and click-drag custom 3D fold axis presses."""
        if self._in_plan(x, y):
            return False
        if getattr(self, "_fold_rot", None) is not None:
            return self._fold_rot_click(x, y)
        d = (self._turn_dim_press(x, y) or self._turn_sticker_press(x, y) or self._turn_guide_press(x, y)
             or self._turn_section_press(x, y) or self._turn_fold_axis_press(x, y))
        if d is None:
            return False
        d.update(kind="turnthing", angle=0.0, press=(x, y))
        if d["turn"] in ("dim", "sticker"):
            self.project.checkpoint()  # one undo step for the whole drag
        self._drag = d
        msg_map = {
            "dim": "Turning the dimension round its middle · type an angle after the drag to make it exact",
            "sticker": "Turning the sticker on its wall · type an angle after the drag to make it exact",
            "guide": "Turning the guide round the point pressed · type an angle after the drag to make it exact",
            "section": "Turning the section plane · type an angle after the drag to make it exact",
            "fold_axis": "Drag along a 3D edge or direction to lock the custom fold axis · release to set",
        }
        self.statusBar().showMessage(msg_map[d["turn"]])
        return True

    def _fold_snap_3d_point(self, x, y, fallback_plane_pt=None):
        """Pick a 3D point for custom 3D fold axis definition, snapping to 3D building/roof/model vertices & edges.
        Returns ``(point_3d, snapped_to_edge_or_vertex, hit_dict_or_None)``."""
        hit = self._model_hit(x, y) if hasattr(self, "_model_hit") else None
        if hit is not None and not (hasattr(self, "_is_ground_model_hit") and self._is_ground_model_hit(hit)):
            raw_pt = hit.get("pos") if hit.get("pos") is not None else hit.get("point")
            if raw_pt is not None:
                pt = np.asarray(raw_pt, float)[:3]
                tol = max(0.35, float(self._pick_tolerance((x, y))) * 1.5) if hasattr(self, "_pick_tolerance") else 0.5
                bid = hit.get("bid")
                mid = hit.get("mid")
                if bid is not None:
                    b = self.project.building(bid)
                    if b is not None:
                        from ..project import _solid_of

                        solids = [_solid_of(b)]
                        if b.roof is not None and b.roof.solid is not None:
                            solids.append(b.roof.solid)
                        # Check vertices first
                        best_v = None
                        for s in solids:
                            if len(s.vertices):
                                dists = np.linalg.norm(s.vertices - pt, axis=1)
                                k = int(np.argmin(dists))
                                if dists[k] <= tol and (best_v is None or dists[k] < best_v[0]):
                                    best_v = (float(dists[k]), s.vertices[k].copy())
                        if best_v is not None:
                            return best_v[1], True, hit
                        # Check 3D edges
                        best_e = None
                        for s in solids:
                            ne = s.nearest_edge(pt, max_dist=tol, skip_floor=False)
                            if ne is not None and (best_e is None or ne[2] < best_e[0]):
                                a, b_idx, dist = ne
                                pa, pb = s.vertices[a], s.vertices[b_idx]
                                seg = pb - pa
                                t = float(np.clip(np.dot(pt - pa, seg) / max(float(np.dot(seg, seg)), 1e-12), 0.0, 1.0))
                                best_e = (float(dist), pa + t * seg)
                        if best_e is not None:
                            return best_e[1], True, hit
                if mid is not None:
                    m = self.project.model(mid)
                    if m is not None:
                        mv, _mf = m.world_mesh()
                        if len(mv):
                            dists = np.linalg.norm(mv - pt, axis=1)
                            k = int(np.argmin(dists))
                            if dists[k] <= tol:
                                return mv[k].copy(), True, hit
                return pt, False, hit
        if fallback_plane_pt is not None and hasattr(self, "_display_ray"):
            o, ray = self._display_ray(x, y)
            fp = ray_plane_intersect(o, ray, fallback_plane_pt, np.array([0.0, 0.0, 1.0]))
            if fp is not None:
                return fp, False, None
        gp = self._ground_point(x, y) if hasattr(self, "_ground_point") else None
        if gp is not None:
            return np.asarray(gp, float)[:3], False, None
        return None, False, None

    def _turn_fold_axis_press(self, x, y):
        """Start a SketchUp-style Rotate (Q) click-drag custom 3D fold axis when pressing on a 3D edge/vertex,
        off the selected item, or with Shift/Alt held while items are selected."""
        if self._turn_axis_now() != "z":
            return None
        bids, mids = self._selection()
        if not bids and not mids:
            return None
        pt, on_edge_or_vertex, hit = self._fold_snap_3d_point(x, y)
        if pt is None:
            return None
        hit_bid = None if hit is None else hit.get("bid")
        hit_mid = None if hit is None else hit.get("mid")
        on_selected = (hit_bid is not None and hit_bid in bids) or (hit_mid is not None and hit_mid in mids)
        mod_held = bool(QtWidgets.QApplication.keyboardModifiers() & (Qt.ShiftModifier | Qt.AltModifier))
        if not (on_edge_or_vertex or not on_selected or mod_held):
            return None
        if on_selected and not mod_held and self._begin_shape_drag(x, y, hit) is not None:
            return None  # inside a shape drawn on a face: that shape turns there, as before (ui/freerect.py)
        return {
            "turn": "fold_axis",
            "pivot": pt.copy(),
            "p1": None,
            "axis_vec": None,
            "bids": list(bids),
            "mids": list(mids),
        }

    def _turn_dim_press(self, x, y):
        act = getattr(self, "show_dims_act", None)
        if not getattr(self.project, "dimensions", None) or (act is not None and not act.isChecked()):
            return None
        i = self._dimension_near(x, y, TURN_PIXELS)
        if i is None:
            return None
        d0 = self.project.dimensions[i]
        axis = self._turn_axis_now()
        centre = turning.dimension_middle(d0)
        o, ray = self._display_ray(x, y)
        start = self._plane_point(o, ray, centre, axis)
        if start is None:
            return None
        from ..dimensions import copy_dimension

        return {"turn": "dim", "index": i, "base": copy_dimension(d0), "centre3": centre, "axis": axis,
                "start3": start}

    def _turn_sticker_press(self, x, y):
        st = self.current_sticker()
        if st is None or self._sticker_at(x, y) is not st:
            return None
        o, ray = self._display_ray(x, y)
        p = self._plane_point_n(o, ray, st.center, st.normal)
        if p is None:
            return None
        return {"turn": "sticker", "st": st, "base": float(st.rotation),
                "a0": rotation_from_point(st.center, st.normal, p)}

    def _plane_point_n(self, o, ray, centre, normal):
        n = np.asarray(normal, float) / (np.linalg.norm(normal) or 1.0)
        ray = np.asarray(ray, float)
        den = float(ray @ n)
        if abs(den) < 1e-9:
            return None
        t = float((np.asarray(centre, float) - np.asarray(o, float)) @ n) / den
        return None if t <= 0 else np.asarray(o, float) + t * ray

    def _screen_gap(self, x, y, a, b, ren) -> float:
        from ..gui import _world_to_display

        sa = np.array(_world_to_display(self.plotter, a, ren)[:2], float)
        sb = np.array(_world_to_display(self.plotter, b, ren)[:2], float)
        p, seg = np.array([x, y], float), sb - sa
        t = float(np.clip(np.dot(p - sa, seg) / max(float(np.dot(seg, seg)), 1e-12), 0.0, 1.0))
        return float(np.linalg.norm(p - (sa + seg * t)))

    def _turn_guide_press(self, x, y):
        guides = getattr(self, "guides", None)
        if not guides:
            return None
        ren = self._renderer_at(x, y)
        tol = TURN_PIXELS * self.plotter.interactor.devicePixelRatioF()
        reach = self._guide_reach()
        best = None
        for i, g in enumerate(guides):
            if g.get("p3") is not None and g.get("u3") is not None:
                a, b = guide_endpoints_3d(g, reach=reach)
            else:
                a, b = self._guide_line_points(g["p"], g["u"], g["z"], reach)
            gap = self._screen_gap(x, y, a, b, ren)
            if gap <= tol and (best is None or gap < best[0]):
                best = (gap, i)
        if best is None:
            return None
        g = guides[best[1]]
        o, ray = self._display_ray(x, y)
        q = self._plane_point(o, ray, (0.0, 0.0, g["z"]), "z")
        if q is None:
            return None
        p, u = np.asarray(g["p"], float), np.asarray(g["u"], float)
        centre = p + u * float((q[:2] - p) @ u)  # the point pressed, on the guide
        return {"turn": "guide", "index": best[1], "base": dict(g), "centre3": np.array([*centre, g["z"]]),
                "axis": "z", "start3": None}

    def _turn_section_press(self, x, y):
        s = getattr(self, "section", None)
        if s is None or not getattr(self, "section_plane_shown", True):
            return None
        o, n = np.asarray(s["origin"], float), np.asarray(s["normal"], float)
        bounds = np.asarray(self.plotter.bounds, float)
        size = max(5.0, float(np.linalg.norm(bounds[1::2] - bounds[0::2])) * 0.35)  # as _draw_section_plane
        helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(n, helper)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        corners = [o + (su * u + sv * v) * size for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ren = self._renderer_at(x, y)
        tol = TURN_PIXELS * self.plotter.interactor.devicePixelRatioF()
        if min(self._screen_gap(x, y, corners[k], corners[(k + 1) % 4], ren) for k in range(4)) > tol:
            return None
        axis = self._turn_axis_now()
        o3, ray = self._display_ray(x, y)
        start = self._plane_point(o3, ray, o, axis)
        if start is None:
            return None
        return {"turn": "section", "base": {"origin": o.copy(), "normal": n.copy()}, "centre3": o, "axis": axis,
                "start3": start}

    def _ext_turn_to(self, x, y):
        """gui._drag_update: the drag of one thing turning (or dragging out a custom 3D fold axis)."""
        d = self._drag
        if d["turn"] == "fold_axis":
            p1, _snapped, _hit = self._fold_snap_3d_point(x, y, fallback_plane_pt=d["pivot"])
            if p1 is None:
                return
            vec = p1 - d["pivot"]
            dist = float(np.linalg.norm(vec))
            if dist < 1e-4:
                return
            axis_vec = vec / dist
            d["p1"] = p1.copy()
            d["axis_vec"] = axis_vec
            if hasattr(self, "_pg_show"):
                self._pg_show(d["pivot"], axis_vec, label="Custom Fold Axis", locked=True, render=False)
            if hasattr(self, "_pg_show_axis_vector"):
                self._pg_show_axis_vector(d["pivot"], p1, render=True)
            self.statusBar().showMessage(
                "Custom 3D fold axis aligned · release to lock, then click 2 points or type angle / slope (e.g. 4:12)"
            )
            return
        o, ray = self._display_ray(x, y)
        if d["turn"] == "sticker":
            st = d["st"]
            p = self._plane_point_n(o, ray, st.center, st.normal)
            if p is None:
                return
            a = self._step_angle(_wrap(rotation_from_point(st.center, st.normal, p) - d["a0"]))
        elif d["turn"] == "guide":  # the guide points at the mouse, round the point pressed on it
            p = self._plane_point(o, ray, d["centre3"], "z")
            v = None if p is None else p[:2] - d["centre3"][:2]
            if v is None or float(np.linalg.norm(v)) < 1e-6:
                return
            u = np.asarray(d["base"]["u"], float)
            a = _wrap(float(np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0]))))
            a = a - 180.0 if a > 90.0 else a + 180.0 if a <= -90.0 else a  # a line has no front: the nearer way
            a = self._step_angle(a)
        else:
            p = self._plane_point(o, ray, d["centre3"], d["axis"])
            if p is None:
                return
            if d.get("start3") is None:
                d["start3"] = p
                return
            a = self._step_angle(turning.drag_angle(d["axis"], d["centre3"], d["start3"], p))
        try:
            self._turn_apply(d, a)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return
        if hasattr(self, "_pg_show"):
            if d["turn"] == "sticker":
                st = d["st"]
                self._pg_show(st.center, st.normal, label="On Face", angle_deg=a, render=False)
            elif d.get("centre3") is not None:
                ax = d.get("axis", "z")
                n_ax = np.asarray(turning.AXES.get(ax, (0.0, 0.0, 1.0)), float)
                bu = (np.asarray(d["start3"], float) - np.asarray(d["centre3"], float)) if d.get("start3") is not None else None
                self._pg_show(
                    d["centre3"],
                    n_ax,
                    label=f"On {turning.AXIS_WORDS.get(ax, 'blue').title()} Axis",
                    base_u=bu if bu is not None and float(np.linalg.norm(bu)) > 1e-6 else None,
                    angle_deg=a,
                    render=False,
                )
        self.statusBar().showMessage(f"Turned {a:.0f}° · type an angle to make it exact")

    def _turn_apply(self, d, a: float):
        """Put the thing *d* is turning *a* degrees from where the drag found it, and draw it."""
        prj, kind = self.project, d["turn"]
        if kind == "dim":
            turning.turn_dimension(prj, d["index"], a, d["axis"], centre=d["centre3"], checkpoint=False,
                                   base=d["base"])
            self.render_dimensions()
        elif kind == "sticker":
            st = d["st"]
            prj.update_sticker(st, checkpoint=False, rotation=_wrap(d["base"] + a))
            for wdg, val in ((self.s_rot, st.rotation), (self.s_rot_slider, int(round(st.rotation)))):
                self._sync_pair(wdg, val)
            self._render_sticker(st)
        elif kind == "guide":
            if d["index"] < len(self.guides):
                self.guides[d["index"]] = turning.turn_guide(d["base"], a, d["centre3"][:2])
            self.render_guides()
        elif kind == "fold_rotate":
            turning.fold_items(prj, d["bids"], d["mids"], a, d["axis_vec"], d["pivot"],
                               checkpoint=False, base=d["base"])
            self._after_model_change(select=list(d["bids"]))
            self._set_selection(set(d["bids"]), set(d["mids"]))
        else:
            s = turning.turn_section(d["base"], a, d["axis"])
            self.set_section(s["origin"], s["normal"])
        d["angle"] = a
        self.plotter.render()

    def _ext_turn_end(self, d):
        """gui._end_drag: the turn is done (or custom 3D fold axis is locked for the next two clicks)."""
        if d["turn"] == "fold_axis":
            if d.get("axis_vec") is not None:
                self._fold_rot = {
                    "pivot": d["pivot"].copy(),
                    "axis": d["axis_vec"].copy(),
                    "p1": d["p1"].copy(),
                    "bids": list(d["bids"]),
                    "mids": list(d["mids"]),
                    "base": None,
                    "ref_u": None,
                    "angle": 0.0,
                    "checkpointed": False,
                }
                if hasattr(self, "_pg_show"):
                    self._pg_show(d["pivot"], d["axis_vec"], label="Custom Fold Axis", locked=True, render=False)
                if hasattr(self, "_pg_show_axis_vector"):
                    self._pg_show_axis_vector(d["pivot"], d["p1"], render=True)
                self.cmd_bar.set_prompt("Click reference arm or type fold angle / slope (e.g. 30, 4:12)")
                self.statusBar().showMessage(
                    "Custom 3D fold axis locked · click reference arm then fold angle, or type degrees / slope (4:12)"
                )
                return
            if hasattr(self, "_pg_clear"):
                self._pg_clear(render=True)
            return
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        if d["turn"] == "sticker":
            self._stickers_changed()
        self._last_drag = d
        self._last_drag_undo = len(self.project._undo)
        self.cmd_bar.set_prompt("Type the exact angle")
        what = {"dim": "Dimension", "sticker": "Sticker", "guide": "Guide",
                "section": "Section plane", "fold_rotate": "Selection"}[d["turn"]]
        undo = " (Ctrl+Z to undo)" if d["turn"] in ("dim", "sticker", "fold_rotate") else ""
        self.statusBar().showMessage(f"{what} turned {d.get('angle', 0.0):.0f}°{undo}")
        self.plotter.render()

    def _fold_rot_move(self, x, y):
        """Hover handler while a custom 3D fold axis is locked (Phase 2: reference arm; Phase 3: live fold)."""
        st = getattr(self, "_fold_rot", None)
        if st is None:
            return
        o, ray = self._display_ray(x, y)
        pt = ray_plane_intersect(o, ray, st["pivot"], st["axis"])
        if pt is None:
            return
        arm = pt - st["pivot"]
        if float(np.linalg.norm(arm)) < 1e-6:
            return
        if st["ref_u"] is None:
            if hasattr(self, "_pg_show"):
                self._pg_show(st["pivot"], st["axis"], label="Fold Ref Arm", locked=True, base_u=arm, render=False)
            if hasattr(self, "_pg_show_axis_vector"):
                self._pg_show_axis_vector(st["pivot"], st["p1"], render=True)
            return
        a = self._step_angle(signed_angle_in_plane(st["ref_u"], arm, st["axis"]))
        st["angle"] = a
        turning.fold_items(self.project, st["bids"], st["mids"], a, st["axis"], st["pivot"],
                           checkpoint=False, base=st["base"])
        self._after_model_change(select=list(st["bids"]))
        self._set_selection(set(st["bids"]), set(st["mids"]))
        if hasattr(self, "_pg_show"):
            self._pg_show(st["pivot"], st["axis"], label="Fold", locked=True,
                          base_u=st["ref_u"], angle_deg=a, render=False)
        if hasattr(self, "_pg_show_axis_vector"):
            self._pg_show_axis_vector(st["pivot"], st["p1"], render=True)
        self.statusBar().showMessage(
            f"Folding {a:.1f}° around custom 3D axis · click to finish or type angle / slope (e.g. 4:12)"
        )

    def _fold_rot_click(self, x, y) -> bool:
        """Click 1 sets the reference arm in the fold plane; Click 2 completes the fold rotation."""
        st = getattr(self, "_fold_rot", None)
        if st is None:
            return False
        o, ray = self._display_ray(x, y)
        pt = ray_plane_intersect(o, ray, st["pivot"], st["axis"])
        if pt is None:
            self._press_pos = None
            return True
        arm = pt - st["pivot"]
        arm_proj = arm - st["axis"] * float(np.dot(arm, st["axis"]))
        norm = float(np.linalg.norm(arm_proj))
        if norm < 1e-6:
            self._press_pos = None
            return True
        if st["ref_u"] is None:
            ref_u = arm_proj / norm
            self.project.checkpoint()
            st["base"] = self.project.item_pose(st["bids"], st["mids"])
            st["checkpointed"] = True
            st["ref_u"] = ref_u
            if hasattr(self, "_pg_show"):
                self._pg_show(st["pivot"], st["axis"], label="Fold", locked=True,
                              base_u=ref_u, angle_deg=0.0, render=False)
            if hasattr(self, "_pg_show_axis_vector"):
                self._pg_show_axis_vector(st["pivot"], st["p1"], render=True)
            self.statusBar().showMessage(
                "Reference arm set · click fold angle or type degrees / slope (e.g. 30, 4:12) · Esc cancels"
            )
            self._press_pos = None
            return True
        a = self._step_angle(signed_angle_in_plane(st["ref_u"], arm_proj, st["axis"]))
        self._fold_rot_finish(a)
        self._press_pos = None
        return True

    def _fold_rot_typed(self, text: str) -> bool:
        """Apply a typed angle (``30``, ``-45``) or roof slope (``4:12``) while a custom 3D fold axis is active."""
        st = getattr(self, "_fold_rot", None)
        if st is None:
            return False
        val = _parse_turn_angle(text)
        if val is None:
            return False
        if not st["checkpointed"]:
            self.project.checkpoint()
            st["base"] = self.project.item_pose(st["bids"], st["mids"])
            st["checkpointed"] = True
        self._fold_rot_finish(float(val))
        return True

    def _fold_rot_finish(self, angle: float) -> None:
        st = self._fold_rot
        self._fold_rot = None
        turning.fold_items(self.project, st["bids"], st["mids"], angle, st["axis"], st["pivot"],
                           checkpoint=False, base=st["base"])
        self._after_model_change(select=list(st["bids"]))
        self._set_selection(set(st["bids"]), set(st["mids"]))
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        self._last_drag = {
            "kind": "turnthing",
            "turn": "fold_rotate",
            "bids": list(st["bids"]),
            "mids": list(st["mids"]),
            "axis_vec": st["axis"].copy(),
            "pivot": st["pivot"].copy(),
            "base": st["base"],
            "angle": float(angle),
        }
        self._last_drag_undo = len(self.project._undo)
        msg = f"Folded {angle:.1f}° around custom 3D axis (Ctrl+Z to undo)"
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
            self.cmd_bar.set_prompt("Type an exact angle or slope (e.g. 4:12)")
        self.statusBar().showMessage(msg)
        self.plotter.render()

    def _fold_rot_cancel(self, revert: bool = True) -> None:
        """Cancel an in-progress custom 3D fold rotation (reverts geometry if already previewed)."""
        st = getattr(self, "_fold_rot", None)
        if st is None:
            return
        self._fold_rot = None
        if revert and st.get("checkpointed") and st.get("base") is not None:
            turning.fold_items(self.project, st["bids"], st["mids"], 0.0, st["axis"], st["pivot"],
                               checkpoint=False, base=st["base"])
            if self.project._undo:
                self.project._undo.pop()
            self._after_model_change(select=list(st["bids"]))
            self._set_selection(set(st["bids"]), set(st["mids"]))
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=True)

    def _turn_typed(self, d, text) -> bool:
        """sketchtools._typed_after_drag: an exact angle (or slope like 4:12) after turning one thing."""
        value = _parse_turn_angle(text)
        if value is None:
            return False
        try:
            self._turn_apply(d, float(value))
        except ValueError as e:
            self.cmd_bar.log(str(e))
            return True
        if d["turn"] == "sticker":
            self._stickers_changed()
        self._last_drag_undo = len(self.project._undo)
        msg = f"Turned exactly {value:.1f}°"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    # ------------------------------------------------------------------ the scan, typed commands
    def turn_scan(self, angle, axis="z"):
        """Turn the loaded scan *angle* degrees round its middle (one undo step) and draw it again."""
        turning.turn_scan(self.project, angle, axis)
        self._scan_moved()
        msg = f"Scan turned {float(angle):g}° round the {turning.AXIS_WORDS[turning._axis(axis)]} axis (Ctrl+Z to undo)"
        self.statusBar().showMessage(msg)
        return msg

    def _scan_moved(self):
        """The scan's points are somewhere else now (Turn the scan, or its undo): draw it and what rests on it."""
        if self.project.points_data is not None:
            self.render_points()
        self._after_model_change()

    def _cmd_tilt(self):
        bids, mids = yield from self._select_step("models")
        axis = yield _Ask("choice", "Tilt round which axis?", options=[("x", "Red"), ("y", "Green"), ("z", "Blue")],
                          default="x")
        angle = yield _Ask("angle", "Angle in degrees (plus turns counter-clockwise, looking from the axis' tip)")
        turning.turn_items(self.project, bids, mids, float(angle), axis)
        self._items_after_change(bids, mids, f"Tilted {len(mids)} model(s) {float(angle):.2f}° round the "
                                             f"{turning.AXIS_WORDS[axis]} axis")

    def _cmd_turnscan(self):
        if self.project.data is None:
            raise CadInputError("Open a scan first: there is no scan to turn")
        angle = yield _Ask("angle", "Angle to turn the scan, in degrees (plus turns it counter-clockwise)")
        self.cmd_bar.log(self.turn_scan(float(angle)))
