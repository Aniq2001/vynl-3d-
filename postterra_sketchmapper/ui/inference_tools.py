"""SketchUp-style Smart Inference HUD, hover-to-teach memory, and Shift inference lock for MainWindow.

Mixed into :class:`MainWindow` before :class:`SuKeys` (chaining ``_hold_lock_on`` / ``_hold_lock_off`` via
``super()`` so all existing Shift / Alt axis-lock behaviour stays intact).

Provides:
* Colour-coded live inference markers & badges (Endpoint green, Midpoint cyan, Center blue, Intersection / On Edge
  red, Parallel / Perpendicular / Extension magenta, Aligned to 2 Points amber).
* Dashed multi-colour inference guide lines (solid & thickened when locked with ``Shift``) plus reference-edge
  highlighting and subtle taught-point ticks.
* Hover-to-teach memory: hovering on a corner, midpoint, centre or edge for ~0.22 s (or clicking a corner) teaches
  it as a "From Point" / parallel reference so subsequent points align seamlessly.
* Neighbor-only Move snapping: during horizontal Move drags, moving buildings/models snap to neighboring geometry
  (excluding themselves) with live guides and Shift lock.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import Qt

from .. import cad
from .. import inference as inf
from .. import rectdraw as rd
from .cadtools import _lines

HOVER_TEACH_SEC = 0.22
MAX_GUIDE_ACTORS = 3
_INFER_ACTORS = (
    "infer_marker",
    "infer_label",
    "infer_ref_edge",
    "infer_taught",
    *(f"infer_guide_{i}" for i in range(MAX_GUIDE_ACTORS)),
)


def _infer_marker_lines(kind: str, x: float, y: float, z: float, s: float) -> list[np.ndarray]:
    """Build SketchUp-inspired 2D ground marker polylines for *kind* centred at ``(x, y, z)``."""
    P = lambda pts: np.array([[x + a * s, y + b * s, z] for a, b in pts], float)
    if kind == "end":
        return [
            P([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]),
            P([(-0.45, -0.45), (0.45, -0.45), (0.45, 0.45), (-0.45, 0.45), (-0.45, -0.45)]),
        ]
    if kind == "mid":
        t = np.linspace(0.0, 2.0 * np.pi, 21)
        return [P(list(zip(np.cos(t), np.sin(t))))]
    if kind == "cen":
        t = np.linspace(0.0, 2.0 * np.pi, 21)
        return [
            P(list(zip(np.cos(t), np.sin(t)))),
            P([(-0.55, 0.0), (0.55, 0.0)]),
            P([(0.0, -0.55), (0.0, 0.55)]),
        ]
    if kind == "int":
        return [P([(-1, -1), (1, 1)]), P([(-1, 1), (1, -1)])]
    if kind == "on_edge":
        return [P([(-0.9, -0.9), (0.9, -0.9), (0.9, 0.9), (-0.9, 0.9), (-0.9, -0.9)])]
    if kind in ("perp", "perpendicular"):
        return [
            P([(-1, 1), (-1, -1), (1, -1)]),
            P([(-1, 0), (0, 0), (0, -1)]),
        ]
    if kind == "from_both":
        return [
            P([(0, 1.15), (1.15, 0), (0, -1.15), (-1.15, 0), (0, 1.15)]),
            P([(0, 0.55), (0.55, 0), (0, -0.55), (-0.55, 0), (0, 0.55)]),
        ]
    if kind in ("parallel", "extension"):
        return [P([(0, 1.05), (1.05, 0), (0, -1.05), (-1.05, 0), (0, 1.05)])]
    # Axis or From-Point marker: crisp diamond + crosshair
    return [
        P([(0, 0.85), (0.85, 0), (0, -0.85), (-0.85, 0), (0, 0.85)]),
        P([(-0.45, 0.0), (0.45, 0.0)]),
        P([(0.0, -0.45), (0.0, 0.45)]),
    ]


def _infer_guide_segments(guide: inf.InferenceGuide, z: float, extend_m: float = 0.0) -> list[np.ndarray]:
    """Convert an :class:`InferenceGuide` into solid or dashed 3D polylines at elevation *z*."""
    a = np.asarray(guide.start, float)[:2]
    b = np.asarray(guide.end, float)[:2]
    d = b - a
    length = float(np.linalg.norm(d))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and math.isfinite(length)):
        return []
    if length < 1e-6:
        return []
    u = d / length
    far = b + u * extend_m if extend_m > 0.0 else b
    total = float(np.linalg.norm(far - a))
    if not guide.dashed:
        back = a - u * (extend_m * 0.5) if extend_m > 0.0 else a
        return [np.array([[back[0], back[1], z], [far[0], far[1], z]], float)]
    # Consistent dash rhythm regardless of zoom/distance
    n_dashes = int(min(48, max(6, round(total / max(0.35, total / 24.0)))))
    out = []
    for i in range(n_dashes):
        t0 = i / n_dashes
        t1 = min(1.0, (i + 0.58) / n_dashes)
        p0 = a + (far - a) * t0
        p1 = a + (far - a) * t1
        out.append(np.array([[p0[0], p0[1], z], [p1[0], p1[1], z]], float))
    return out


class InferenceTools:
    """Mixed into MainWindow for SketchUp-style smart inference snapping and visual guides."""

    def _init_inference_tools(self):
        self.inference_on = True
        self._infer_mem = inf.InferenceMemory()
        self._infer_result: inf.InferenceResult | None = None
        self._infer_lock: inf.InferenceLock | None = None
        self._infer_hover_pt: tuple[float, float] | None = None
        self._infer_hover_edge: tuple[float, float, float, float] | None = None
        self._infer_hover_t: float = 0.0
        self._infer_render_key = None

    def toggle_smart_inference(self, enabled: bool | None = None) -> bool:
        """Turn smart inference guides on or off."""
        on = (not getattr(self, "inference_on", True)) if enabled is None else bool(enabled)
        self.inference_on = on
        if not on:
            self._infer_reset(render=True)
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                "Smart Inference ON (Endpoint, Midpoint, Parallel, Perpendicular, From Point)"
                if on
                else "Smart Inference OFF"
            )
        return on

    def _infer_axes_angle(self) -> float:
        if hasattr(self, "draw_axes"):
            try:
                angle, _origin = self.draw_axes()
                return float(angle)
            except Exception:
                pass
        return 0.0

    def _infer_teach_point(self, pt) -> None:
        """Immediately teach a 2D point (e.g. a clicked corner) to From-Point memory."""
        mem = getattr(self, "_infer_mem", None)
        if mem is not None and pt is not None:
            mem.teach_point(pt)

    def _infer_teach_edge(self, edge) -> None:
        """Immediately teach a 2D segment ``(x0, y0, x1, y1)`` to parallel/extension memory."""
        mem = getattr(self, "_infer_mem", None)
        if mem is not None and edge is not None:
            mem.teach_edge(edge)

    def _infer_teach_hover(self, res: inf.InferenceResult | None, now: float | None = None) -> bool:
        """Hover-to-teach: lingering on a corner, midpoint, centre or edge teaches it to memory."""
        mem = getattr(self, "_infer_mem", None)
        if mem is None or res is None:
            self._infer_hover_pt = None
            self._infer_hover_edge = None
            return False
        t_now = time.monotonic() if now is None else float(now)
        taught = False

        if res.kind in ("end", "mid", "cen", "int"):
            pt = (round(float(res.point[0]), 4), round(float(res.point[1]), 4))
            if self._infer_hover_pt != pt:
                self._infer_hover_pt = pt
                self._infer_hover_t = t_now
            elif (t_now - self._infer_hover_t) >= HOVER_TEACH_SEC:
                before = list(mem.points)
                mem.teach_point(res.point)
                if mem.points != before:
                    taught = True
        else:
            self._infer_hover_pt = None

        if res.ref_edge is not None and res.kind in ("on_edge", "mid", "end", "perp"):
            ek = tuple(round(float(v), 4) for v in res.ref_edge)
            if self._infer_hover_edge != ek:
                self._infer_hover_edge = ek
                if self._infer_hover_pt is None:
                    self._infer_hover_t = t_now
            elif (t_now - self._infer_hover_t) >= HOVER_TEACH_SEC:
                before_e = list(mem.edges)
                mem.teach_edge(res.ref_edge)
                if mem.edges != before_e:
                    taught = True
        else:
            self._infer_hover_edge = None

        return taught

    def _infer_neighbor_geometry(self, exclude_bids=(), exclude_mids=()):
        """Build ``(segments_array, centers)`` excluding the currently dragged items."""
        ex_b = {int(i) for i in (exclude_bids or ())}
        ex_m = {int(i) for i in (exclude_mids or ())}
        hidden_b, hidden_m = self._hidden_now() if hasattr(self, "_hidden_now") else (set(), set())
        segs, centers = [], []
        for b in self.project.buildings:
            if b.id in hidden_b or b.id in ex_b:
                continue
            segs += cad.polygon_segments(b.polygon)
            c = b.polygon.centroid
            centers.append((c.x, c.y))
        is_ground = getattr(self, "_is_ground_model", None)
        for m in getattr(self.project, "models", []):
            if m.id in hidden_m or m.id in ex_m or (callable(is_ground) and is_ground(m)):
                continue
            edges, centre = self._model_plan_snap(m)  # its own edges, as drawing has (ui/cadtools.py)
            segs += edges
            centers.append(centre)
        if (getattr(self, "guides", None) or getattr(self, "guide_points", None)) and hasattr(
            self, "_guide_snap_geometry"
        ):
            gs, gc = self._guide_snap_geometry()
            segs += gs
            centers += gc
        return cad._segment_array(segs), centers

    def _infer_snap_axis_step(self, raw_xy, base, res: inf.InferenceResult) -> inf.InferenceResult:
        """On one line only (an axis, an edge's extension, parallel or perpendicular): honour the grid snap step."""
        step = self._snap_step() if hasattr(self, "_snap_step") else 0.0
        if not step or len(res.guides) != 1:
            return res
        angle = self._infer_axes_angle()
        r = np.asarray(raw_xy, float)[:2]
        if res.kind in ("extension", "parallel", "perpendicular"):  # on the line: a round length from its start
            start, p = np.asarray(res.guides[0].start, float)[:2], np.asarray(res.point, float)[:2]
            far = float(np.linalg.norm(p - start))
            n = round(far / step)
            if n < 1:
                return res
            p = start + (p - start) * (n * step / far)
            pt = (float(p[0]), float(p[1]))
        elif base is None or res.kind not in ("axis_x", "axis_y"):
            return res
        elif abs(angle) < 1e-9:
            b = np.asarray(base, float)[:2]
            if res.kind == "axis_x":
                pt = (round(float(r[0]) / step) * step, float(b[1]))
            else:
                pt = (float(b[0]), round(float(r[1]) / step) * step)
        else:
            red, green = rd.axis_dirs(angle)
            b = np.asarray(base, float)[:2]
            u = red if res.kind == "axis_x" else green
            t = float(np.dot(r - b, u))
            t_snapped = round(t / step) * step
            p = b + u * t_snapped
            pt = (float(p[0]), float(p[1]))
        g0 = res.guides[0]
        g_new = inf.InferenceGuide(g0.kind, g0.start, pt, g0.color, g0.dashed, g0.ref_edge)
        return inf.InferenceResult(
            point=pt,
            kind=res.kind,
            label=res.label,
            color=res.color,
            guides=(g_new,),
            line_origin=res.line_origin,
            line_dir=res.line_dir,
            ref_edge=res.ref_edge,
            locked=res.locked,
        )

    def _infer_clear_hover(self) -> None:
        """Reset hover-to-teach state cleanly without touching taught memory."""
        self._infer_hover_pt = None
        self._infer_hover_edge = None

    def _infer_resolve_ground(
        self,
        raw_xy,
        *,
        base=None,
        screen=None,
        allow_axis: bool = True,
        allow_parallel: bool = True,
        allow_from_point: bool = True,
        allow_perp: bool = True,
        allow_lock: bool = True,
        allow_on_edge: bool = True,
        prev_dir=None,
        cached_geom=None,
        teach: bool = True,
        now: float | None = None,
        near=None,
    ) -> inf.InferenceResult | None:
        """Resolve smart inference for ground coordinate *raw_xy* and update hover memory. *near*: how near a line the
        mouse must be on the screen to be pulled onto it (ui/cadtools._pull_near)."""
        if not getattr(self, "inference_on", True):
            self._infer_result = None
            return None
        segs, centers = cached_geom if cached_geom is not None else self._snap_geometry()
        extra_points = ()
        extra_edges = ()
        if (
            cached_geom is None
            and not getattr(self, "command_running", False)
            and getattr(self, "click_mode", None) == "poly"
        ):
            draw_pts = getattr(self, "_draw_pts", ()) or ()
            if len(draw_pts) >= 2:
                active_segs = np.array(
                    [
                        [
                            float(draw_pts[i][0]),
                            float(draw_pts[i][1]),
                            float(draw_pts[i + 1][0]),
                            float(draw_pts[i + 1][1]),
                        ]
                        for i in range(len(draw_pts) - 1)
                    ],
                    dtype=float,
                )
                segs = np.vstack([segs, active_segs]) if len(segs) else active_segs
                extra_points = tuple((float(p[0]), float(p[1])) for p in draw_pts[:-1])
                extra_edges = tuple(tuple(float(v) for v in row) for row in active_segs)
        tol = self._pick_tolerance(screen) if hasattr(self, "_pick_tolerance") else 0.5
        osnap_on = bool(getattr(self, "osnap_on", True))
        if osnap_on:
            base_kinds = getattr(self, "osnap_kinds", None)
            if base_kinds is None:
                kinds = None if allow_on_edge else {"end", "mid", "cen", "int", "perp"}
            else:
                kinds = set(base_kinds) if allow_on_edge else {k for k in base_kinds if k not in ("near", "nearest", "on_edge")}
        else:
            kinds = set()
        res = inf.resolve_inference(
            raw_xy,
            segs,
            centers,
            tolerance=tol,
            base=base,
            axes_angle=self._infer_axes_angle(),
            memory=getattr(self, "_infer_mem", None),
            kinds=kinds,
            allow_axis=allow_axis and getattr(self, "axis_snap_on", True),
            allow_parallel=allow_parallel and osnap_on,
            allow_from_point=allow_from_point and osnap_on,
            allow_perp=allow_perp and osnap_on,
            prev_dir=prev_dir,
            lock=getattr(self, "_infer_lock", None) if allow_lock else None,
            extra_points=extra_points,
            extra_edges=extra_edges,
            near=near,
        )
        if res is not None and not res.locked:
            res = self._infer_snap_axis_step(raw_xy, base, res)
        self._infer_result = res
        if teach and osnap_on:
            self._infer_teach_hover(res, now=now)
        return res

    def _infer_render(self, res: inf.InferenceResult | None, z: float, screen=None) -> bool:
        """Render colour-coded inference dot, label badge, dashed/solid guides, reference edge, and taught dots."""
        if not getattr(self, "inference_on", True):
            if self._infer_render_key is None:
                return False
            self._infer_clear(render=False)
            return True
        mem = getattr(self, "_infer_mem", None)
        taught_pts = tuple((round(p[0], 3), round(p[1], 3)) for p in (mem.points if mem else ()))
        if res is None and not taught_pts:
            if self._infer_render_key is None:
                return False
            self._infer_clear(render=False)
            return True

        key = (
            None
            if res is None
            else (
                res.kind,
                res.locked,
                res.label,
                round(res.point[0], 4),
                round(res.point[1], 4),
                tuple(
                    (
                        g.kind,
                        g.dashed,
                        round(g.start[0], 3),
                        round(g.start[1], 3),
                        round(g.end[0], 3),
                        round(g.end[1], 3),
                    )
                    for g in res.guides[:MAX_GUIDE_ACTORS]
                ),
                None if res.ref_edge is None else tuple(round(v, 3) for v in res.ref_edge),
            ),
            taught_pts,
            round(float(z), 3),
        )
        if key == self._infer_render_key:
            return False
        prev_kind_pt = (
            None
            if self._infer_render_key is None or self._infer_render_key[0] is None
            else (self._infer_render_key[0][0], self._infer_render_key[0][3], self._infer_render_key[0][4])
        )
        self._infer_render_key = key

        actors = self.plotter.actors
        for name in _INFER_ACTORS:
            if name in actors:
                self.plotter.remove_actor(name, render=False)
            label_name = f"{name}-labels"
            if label_name in actors:
                self.plotter.remove_actor(label_name, render=False)

        s = self._pick_tolerance(screen, 7) if hasattr(self, "_pick_tolerance") else 0.35

        # Subtle markers on taught From-Point reference corners
        if taught_pts:
            t_lines = []
            ts = s * 0.55
            for tx, ty in taught_pts:
                t_lines.append(np.array([[tx - ts, ty, z + 0.0025], [tx + ts, ty, z + 0.0025]], float))
                t_lines.append(np.array([[tx, ty - ts, z + 0.0025], [tx, ty + ts, z + 0.0025]], float))
            actor = self.plotter.add_mesh(
                _lines(t_lines),
                color="#f59e0b",
                line_width=2,
                pickable=False,
                name="infer_taught",
                reset_camera=False,
                lighting=False,
                render=False,
            )
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)

        if res is None:
            return True

        # Guides (each in its own SketchUp colour; thickened solid when Shift-locked)
        for idx, g in enumerate(res.guides[:MAX_GUIDE_ACTORS]):
            ext = 2.0 if not g.dashed else 0.0
            segs = _infer_guide_segments(g, z + 0.002, extend_m=ext)
            if not segs and not g.dashed and res.line_dir is not None and np.allclose(g.start, g.end, atol=1e-6):
                u = np.asarray(res.line_dir, float)[:2]
                a = np.asarray(g.start, float)[:2]
                p0, p1 = a - u * 1.0, a + u * 2.0
                segs = [np.array([[p0[0], p0[1], z + 0.002], [p1[0], p1[1], z + 0.002]], float)]
            if not segs:
                continue
            actor = self.plotter.add_mesh(
                _lines(segs),
                color=g.color,
                line_width=3.5 if not g.dashed else 2.2,
                pickable=False,
                name=f"infer_guide_{idx}",
                reset_camera=False,
                lighting=False,
                render=False,
            )
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)

        # Highlight reference edge (e.g. angled wall we are Parallel / Perpendicular / Extending from)
        if res.ref_edge is not None and res.kind in ("parallel", "perpendicular", "extension", "perp", "from_edge"):
            x0, y0, x1, y1 = res.ref_edge
            edge_line = [np.array([[x0, y0, z + 0.0025], [x1, y1, z + 0.0025]], float)]
            actor = self.plotter.add_mesh(
                _lines(edge_line),
                color=inf.INFER_COLORS["parallel"],
                line_width=4.0,
                pickable=False,
                name="infer_ref_edge",
                reset_camera=False,
                lighting=False,
                render=False,
            )
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)

        # Colour-coded marker dot/symbol & tooltip badge
        mlines = _infer_marker_lines(res.kind, res.point[0], res.point[1], z + 0.003, s)
        actor = self.plotter.add_mesh(
            _lines(mlines),
            color=res.color,
            line_width=3.0,
            pickable=False,
            name="infer_marker",
            reset_camera=False,
            lighting=False,
            render=False,
        )
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        self.plotter.add_point_labels(
            np.array([[res.point[0], res.point[1], z + 0.0035]], float),
            [res.label],
            name="infer_label",
            font_size=11,
            text_color="white",
            shape_color=res.color,
            shape_opacity=0.92,
            show_points=False,
            always_visible=True,
            reset_camera=False,
            render=False,
        )

        # Soft tactile tick when jumping onto a new direct snap point
        cur_kind_pt = (res.kind, round(res.point[0], 4), round(res.point[1], 4))
        if res.kind in ("end", "mid", "cen", "int", "from_both") and cur_kind_pt != prev_kind_pt:
            sounds = getattr(self, "sounds", None)
            if sounds is not None:
                sounds.play("tick")
        return True

    def _infer_clear(self, render: bool = False) -> None:
        """Remove all smart-inference viewport actors without wiping memory."""
        had = self._infer_render_key is not None
        self._infer_render_key = None
        actors = self.plotter.actors
        removed = False
        for name in _INFER_ACTORS:
            if name in actors:
                self.plotter.remove_actor(name, render=False)
                removed = True
            label_name = f"{name}-labels"
            if label_name in actors:
                self.plotter.remove_actor(label_name, render=False)
                removed = True
        if render and (had or removed):
            self.plotter.render()

    def _infer_reset(self, render: bool = False) -> None:
        """Reset inference memory, active lock, last result, and viewport actors."""
        if hasattr(self, "_infer_mem") and self._infer_mem is not None:
            self._infer_mem.clear()
        self._infer_result = None
        self._infer_lock = None
        self._infer_hover_pt = None
        self._infer_hover_edge = None
        self._infer_clear(render=render)

    def _infer_move_snap(
        self,
        d: dict,
        raw_xy,
        z: float,
        screen=None,
        *,
        allow_axis: bool = True,
        allow_parallel: bool = True,
        allow_from_point: bool = True,
        allow_perp: bool = True,
    ) -> tuple[float, float, inf.InferenceResult | None]:
        """Resolve smart inference for a horizontal Move drag, excluding the dragged items themselves."""
        p0 = np.asarray(d["pos"], float)[:2]
        if not getattr(self, "inference_on", True):
            self._infer_result = None
            self._infer_lock = None
            self._infer_clear(render=False)
            return float(raw_xy[0] - p0[0]), float(raw_xy[1] - p0[1]), None

        geom = d.get("_infer_geom")
        if geom is None:
            ex_bids = set(d.get("ids", ())) | set((d.get("base") or {}).get("roofs", ()))
            ex_mids = set(d.get("mids", ()))
            geom = self._infer_neighbor_geometry(ex_bids, ex_mids)
            d["_infer_geom"] = geom

        ortho = bool(getattr(self, "ortho_on", False))
        res = self._infer_resolve_ground(
            raw_xy,
            base=p0,
            screen=screen,
            allow_axis=allow_axis and not ortho and getattr(self, "axis_snap_on", True),
            allow_parallel=allow_parallel and not ortho,
            allow_from_point=allow_from_point and not ortho,
            allow_perp=allow_perp and not ortho,
            allow_on_edge=not ortho,
            cached_geom=geom,
            teach=True,
        )
        self._infer_render(res, z, screen)
        if res is not None:
            v = np.asarray(res.point, float)[:2] - p0
            step = float(self._snap_step()) if hasattr(self, "_snap_step") else 0.0
            far = float(np.linalg.norm(v))
            if step > 0 and far > 1e-9 and res.kind in ("axis_x", "axis_y", "parallel", "perpendicular"):
                v = v * (round(far / step) * step / far)  # only its direction is held: how far still snaps
            return float(v[0]), float(v[1]), res
        return float(raw_xy[0] - p0[0]), float(raw_xy[1] - p0[1]), None

    def _infer_lock_from_result(self, res: inf.InferenceResult | None) -> inf.InferenceLock | None:
        """Build a lock from an active non-axis inference (including a corner hit riding a directional guide)."""
        if res is None:
            return None
        lock = res.as_lock()
        if lock is None:
            return None
        if res.kind in ("axis_x", "axis_y"):
            return None
        if res.guides and res.guides[0].kind in ("axis_x", "axis_y") and res.kind in ("end", "mid", "cen", "int"):
            return None
        if res.guides and res.guides[0].kind in ("parallel", "perpendicular"):
            g0 = res.guides[0]
            return inf.InferenceLock(
                origin=g0.start,
                direction=lock.direction,
                kind=g0.kind,
                label=inf.INFER_LABELS.get(g0.kind, g0.kind),
                color=g0.color,
                ref_edge=g0.ref_edge,
            )
        return lock

    # ------------------------------------------------------------------ Shift inference lock (chains SuKeys)
    def _hold_lock_on(self, key) -> bool:
        """Shift pressed while an angled/From-Point Smart Inference guide is active locks onto that guide.
        Falls through to :meth:`SuKeys._hold_lock_on` for plain Red/Green/Blue axis locks and Alt."""
        if key == Qt.Key_Shift and getattr(self, "inference_on", True):
            res = getattr(self, "_infer_result", None)
            lock = self._infer_lock_from_result(res)
            d = getattr(self, "_drag", None)
            in_move = d is not None and d.get("kind") == "move" and (
                not hasattr(self, "_move_lock") or self._move_lock(d) is None
            )
            in_draw = (
                getattr(self, "click_mode", None) in ("poly", "rect", "circle", "ngon", "shape", "line")
                or (getattr(self, "command_running", False) and getattr(self, "_ask", None) is not None
                    and getattr(self._ask, "kind", None) in ("point", "points"))
            )
            if lock is not None and (in_move or in_draw):
                self._infer_lock = lock
                if hasattr(self, "_mouse_xy"):
                    mx, my = self._mouse_xy()
                    if in_move:
                        self._drag_update(mx, my)
                    else:
                        if hasattr(self, "_cad_mouse_move"):
                            self._cad_mouse_move(mx, my)
                        if getattr(self, "_draw_pts", None) and hasattr(self, "_update_preview"):
                            self._update_preview(mx, my)
                        self.plotter.render()
                if hasattr(self, "statusBar"):
                    self.statusBar().showMessage(f"Inference locked: {lock.label} (release Shift to unlock)")
                return True
        return super()._hold_lock_on(key)

    def _hold_lock_off(self, key) -> bool:
        """Release an active Smart Inference Shift lock, or fall through to :meth:`SuKeys._hold_lock_off`."""
        if key == Qt.Key_Shift and getattr(self, "_infer_lock", None) is not None:
            self._infer_lock = None
            d = getattr(self, "_drag", None)
            if hasattr(self, "_mouse_xy"):
                mx, my = self._mouse_xy()
                if d is not None and d.get("kind") == "move":
                    self._drag_update(mx, my)
                else:
                    if hasattr(self, "_cad_mouse_move"):
                        self._cad_mouse_move(mx, my)
                    if getattr(self, "_draw_pts", None) and hasattr(self, "_update_preview"):
                        self._update_preview(mx, my)
                    self.plotter.render()
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("Inference lock off")
            return True
        return super()._hold_lock_off(key)
