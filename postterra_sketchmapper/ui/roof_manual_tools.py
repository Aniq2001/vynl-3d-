"""Interactive SketchUp-style Manual Roof Sculpting tools (mixin for RoofTools).

Adds three manual roof construction modes inside the Roof tool (`Shift+R`):
- ``wing`` ("Draw Wing"): click polygon corners at any building/porch/garage/ground Z
  (snapping to building corners, edges, eaves, and Tape Measure guidelines) and press
  Enter or double-click/close the loop to create an independent 3D `ModelObject` roof
  wing (`roof_manual.add_roof_wing_to_project`) in one undo step.
- ``extrude`` ("Extrude Profile"): SketchUp-style 3-step Draw Roof Profile -> Push/Pull:
  (1) click 2 span endpoints, (2) lift mouse up (or type rise/pitch in VCB) to set roof
  profile height with Gable / Asymmetric Gable / Cantilever Shed / Butterfly presets,
  (3) drag horizontally (or type depth in VCB) to Push/Pull extrude a 3D roof section
  (`roof_manual.add_profile_roof_to_project`) with live 3D preview in one undo step.
- ``split`` ("Split Face"): click 2 points across any building roof to split its top
  face along a ridge/valley/fold line (`roof_manual.split_roof_solid_by_line`) in one
  undo step, ready for Fold / Pull (Autofold) sculpting.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon

from .. import roof_manual, roofs
from ..roofs import RoofSpec
from ..solid import FaceError

MANUAL_MODES: tuple[str, ...] = ("wing", "extrude", "split")
MANUAL_BAR_MODES: tuple[str, ...] = ("wing", "extrude")
MANUAL_CHIP_TEXT: dict[str, str] = {
    "wing": "Draw Wing",
    "extrude": "Extrude Profile",
    "split": "Split Face",
}
MANUAL_KIND_HINTS: dict[str, str] = {
    "wing": "click polygon corners on any building, porch, or ground, then Enter or click start/last point",
    "extrude": "click 2 span endpoints, move up for profile height, then Push/Pull extrude along length",
    "split": "click 2 points across a building roof to split its top face along a ridge/valley fold line",
}

_PREVIEW_COLOUR = "#ff8c1a"
_LINE_COLOUR = "#00e5ff"
_SNAP_TOL = 0.35
_CLOSE_TOL = 0.35
_DUP_TOL = 0.15
_ORTHO_DEG = 4.0


def _lines_mesh_fallback(lines):
    """Build a PyVista line PolyData using gui.lines_mesh if available, else directly."""
    try:
        from ..gui import lines_mesh

        return lines_mesh(lines)
    except Exception:
        import pyvista as pv

        pts, cells = [], []
        off = 0
        for seg in lines:
            arr = np.asarray(seg, float)
            if len(arr) < 2:
                continue
            pts.append(arr)
            cells.append(np.concatenate([[len(arr)], np.arange(off, off + len(arr), dtype=np.int64)]))
            off += len(arr)
        if not pts:
            return pv.PolyData()
        return pv.PolyData(np.vstack(pts), lines=np.concatenate(cells))


def _project_point_to_segment_2d(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return a.copy(), float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return proj, float(np.linalg.norm(pt - proj))


class RoofManualTools:
    """Mixin inherited by `RoofTools` providing interactive Draw Wing, Extrude Profile, and Split Face modes."""

    def _init_manual_roof_tools(self) -> None:
        self._manual_wing: dict | None = None
        self._manual_extrude: dict | None = None
        self._manual_split: dict | None = None
        self._manual_wing_kind: str = "gable"
        self._manual_profile_kind: str = "gable"
        self._manual_wing_pitch: float = 28.0
        self._manual_wing_overhang: float = 0.45
        self._manual_wing_thickness: float = 0.22
        self._manual_wing_eave_z: float = 3.0
        self._manual_eave_z_user_set: bool = False
        self._manual_wing_turn: bool = False
        self._manual_wing_flip: bool = False
        self._manual_wing_slope_edge: int = 0
        self._manual_profile_flip: bool = False
        self._manual_profile_ridge_t: float = 0.35
        self._manual_split_highlight: tuple[np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------ lifecycle & state
    def _manual_roof_busy(self) -> bool:
        return (
            getattr(self, "_manual_wing", None) is not None
            or getattr(self, "_manual_extrude", None) is not None
            or getattr(self, "_manual_split", None) is not None
        )

    def _manual_roof_clear_actors(self, *, keep_split_highlight: bool = False) -> None:
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        names = ["roof_manual_preview", "roof_manual_edges", "roof_manual_dots"]
        if not keep_split_highlight:
            names.append("roof_manual_split_highlight")
            self._manual_split_highlight = None
        for name in names:
            plotter.remove_actor(name, render=False)

    def _manual_roof_drop(self, *, clear_split_highlight: bool = True) -> None:
        had = self._manual_roof_busy() or (clear_split_highlight and getattr(self, "_manual_split_highlight", None) is not None)
        self._manual_wing = None
        self._manual_extrude = None
        self._manual_split = None
        self._manual_roof_clear_actors(keep_split_highlight=not clear_split_highlight)
        if had and hasattr(self, "plotter"):
            self.plotter.render()

    def _manual_roof_interrupted(self) -> bool:
        """Undo/Redo while a manual roof draw is in progress cancels the draw only (nothing is undone)."""
        if not self._manual_roof_busy():
            return False
        self._manual_roof_drop()
        self._hint("Manual roof sculpting was cancelled")
        return True

    # ------------------------------------------------------------------ RoofBar synchronization
    def _manual_roof_sync_bar(self) -> None:
        bar = getattr(self, "roof_bar", None)
        if bar is None or not hasattr(bar, "set_manual_mode"):
            return
        mode = self.roof_kind if self.roof_kind in MANUAL_BAR_MODES else "wing"
        kind = self._manual_wing_kind if mode == "wing" else self._manual_profile_kind
        bar.set_manual_mode(
            mode,
            kind=kind,
            pitch=self._manual_wing_pitch,
            overhang=self._manual_wing_overhang,
            eave_z=self._manual_wing_eave_z,
        )

    def _manual_roof_bar_changed(self) -> None:
        bar = getattr(self, "roof_bar", None)
        if bar is None or self.roof_kind not in MANUAL_BAR_MODES:
            return
        vals = bar.manual_values()
        old_z = self._manual_wing_eave_z
        if self.roof_kind == "wing":
            if vals["kind"] in roof_manual.WING_KINDS:
                self._manual_wing_kind = vals["kind"]
        elif self.roof_kind == "extrude":
            if vals["kind"] in roof_manual.PROFILE_KINDS:
                self._manual_profile_kind = vals["kind"]
        self._manual_wing_pitch = float(vals["pitch"])
        self._manual_wing_overhang = float(vals["overhang"])
        new_z = float(vals["eave_z"])
        if abs(new_z - old_z) > 1e-6:
            self._manual_wing_eave_z = new_z
            self._manual_eave_z_user_set = True
        if self._manual_wing is not None:
            self._manual_wing["eave_z"] = self._manual_wing_eave_z
            self._manual_wing_preview()
        elif self._manual_extrude is not None:
            self._manual_extrude["eave_z"] = self._manual_wing_eave_z
            if self._manual_extrude["stage"] in ("rise", "depth"):
                self._manual_extrude_refresh_profile()
            self._manual_extrude_preview()

    def _manual_roof_flip(self) -> None:
        """Flip / Turn button on RoofBar: cycles slope_edge/turn in Draw Wing, or flips shed/asymmetric peak in Extrude."""
        if self.roof_kind == "wing":
            if self._manual_wing_kind == "shed":
                n_edges = max(len(self._manual_wing["pts"]), 4) if self._manual_wing is not None else 4
                self._manual_wing_slope_edge = (self._manual_wing_slope_edge + 1) % n_edges
                self._hint(f"Draw Wing · Shed low eave cycled to edge #{self._manual_wing_slope_edge + 1}")
            else:
                self._manual_wing_turn = not self._manual_wing_turn
                self._hint(f"Draw Wing · Ridge orientation {'turned 90°' if self._manual_wing_turn else 'default'}")
            if self._manual_wing is not None:
                self._manual_wing_preview()
            return

        if self.roof_kind == "extrude":
            if self._manual_profile_kind == "shed":
                self._manual_profile_flip = not self._manual_profile_flip
                self._hint("Extrude Profile · Cantilever shed slope flipped")
            elif self._manual_profile_kind == "asymmetric_gable":
                self._manual_profile_ridge_t = 0.65 if self._manual_profile_ridge_t < 0.5 else 0.35
                self._hint(f"Extrude Profile · Asymmetric ridge moved to {int(round(self._manual_profile_ridge_t * 100))}% span")
            else:
                self._manual_profile_flip = not self._manual_profile_flip
                if self._manual_extrude is not None and "v_axis" in self._manual_extrude:
                    self._manual_extrude["v_axis"] = -np.asarray(self._manual_extrude["v_axis"], float)
                self._hint("Extrude Profile · Extrusion direction flipped")
            if self._manual_extrude is not None:
                if self._manual_extrude["stage"] in ("rise", "depth"):
                    self._manual_extrude_refresh_profile()
                self._manual_extrude_preview()

    # ------------------------------------------------------------------ snapping & picking
    def _manual_roof_snap_candidates(self) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
        """Collect 2D snap corners & edges from visible buildings, eaves, manual roof models, and guides."""
        verts: list[np.ndarray] = []
        edges: list[tuple[np.ndarray, np.ndarray]] = []
        hidden_b = set(getattr(self, "hidden_ids", ()) or ())
        hidden_m = set(getattr(self, "hidden_models", ()) or ())

        for b in getattr(self.project, "buildings", ()):
            if b.id in hidden_b:
                continue
            polys = [b.polygon]
            if b.roof is not None and getattr(b.roof, "outline", None) is not None:
                polys.append(b.roof.outline)
            for poly in polys:
                if poly is None or poly.is_empty:
                    continue
                coords = list(poly.exterior.coords)[:-1]
                pts = [np.array([float(x), float(y)], float) for x, y in coords]
                verts.extend(pts)
                for i in range(len(pts)):
                    edges.append((pts[i], pts[(i + 1) % len(pts)]))

        for m in getattr(self.project, "models", ()):
            if m.id in hidden_m:
                continue
            if not roof_manual.is_manual_roof_model(m):
                continue
            info = roof_manual.parse_manual_roof_source(m.source)
            if info and info.get("mode") == "wing" and info.get("spec") is not None:
                pts = [np.array([float(x), float(y)], float) for x, y in info["spec"].polygon_xy]
                verts.extend(pts)
                for i in range(len(pts)):
                    edges.append((pts[i], pts[(i + 1) % len(pts)]))
            else:
                try:
                    lo, hi = m.bounds()
                    box_pts = [
                        np.array([float(lo[0]), float(lo[1])], float),
                        np.array([float(hi[0]), float(lo[1])], float),
                        np.array([float(hi[0]), float(hi[1])], float),
                        np.array([float(lo[0]), float(hi[1])], float),
                    ]
                    verts.extend(box_pts)
                    for i in range(4):
                        edges.append((box_pts[i], box_pts[(i + 1) % 4]))
                except Exception:
                    pass

        for gp in getattr(self, "guide_points", ()) or ():
            q = np.asarray(gp, float)
            if len(q) >= 2:
                verts.append(q[:2].copy())

        guide_fn = getattr(self, "_guide_snap_geometry", None)
        if callable(guide_fn):
            try:
                g_segs, g_pts = guide_fn()
                for q in g_pts:
                    verts.append(np.asarray(q, float)[:2])
                for a, b in g_segs:
                    edges.append((np.asarray(a, float)[:2], np.asarray(b, float)[:2]))
            except Exception:
                pass

        return verts, edges

    def _manual_roof_snap_xy(
        self,
        xy,
        *,
        extra_pts=(),
        prev_pt=None,
        tol: float = _SNAP_TOL,
    ) -> np.ndarray:
        """Snap 2D plan point *xy* to extra_pts, building/eave/model corners, guidelines, edges, and ortho axes."""
        p = np.asarray(xy, float)[:2].copy()

        # 1. Active polygon vertices (close loop / start point)
        best_extra = None
        for q in extra_pts:
            qv = np.asarray(q, float)[:2]
            d = float(np.linalg.norm(p - qv))
            if d <= tol and (best_extra is None or d < best_extra[0]):
                best_extra = (d, qv)
        if best_extra is not None:
            return best_extra[1].copy()

        verts, edges = self._manual_roof_snap_candidates()

        # 2. Building corners, roof eave corners, guide points
        best_v = None
        for qv in verts:
            d = float(np.linalg.norm(p - qv))
            if d <= tol and (best_v is None or d < best_v[0]):
                best_v = (d, qv)
        if best_v is not None:
            return best_v[1].copy()

        # 3. Tape Measure guidelines (SketchUp On Guide)
        on_guide = getattr(self, "_on_guide", None)
        if callable(on_guide):
            try:
                gp = np.asarray(on_guide(p, tol * 0.8), float)[:2]
                if float(np.linalg.norm(gp - p)) > 1e-9:
                    return gp
            except Exception:
                pass

        # 4. Building/eave edges
        best_e = None
        for a, b in edges:
            proj, d = _project_point_to_segment_2d(p, a, b)
            if d <= tol * 0.65 and (best_e is None or d < best_e[0]):
                best_e = (d, proj)
        if best_e is not None:
            return best_e[1].copy()

        # 5. Orthogonal alignment to previous clicked point (world X / Y)
        if prev_pt is not None:
            prev = np.asarray(prev_pt, float)[:2]
            v = p - prev
            n = float(np.hypot(v[0], v[1]))
            if n > 0.05:
                cos_thr = math.cos(math.radians(_ORTHO_DEG))
                if abs(v[0]) / n >= cos_thr:
                    p[1] = prev[1]
                    return p
                if abs(v[1]) / n >= cos_thr:
                    p[0] = prev[0]
                    return p

        # 6. Project grid snap if active on MainWindow
        snap_xy = getattr(self, "_snap_xy", None)
        if callable(snap_xy):
            try:
                return np.asarray(snap_xy(p), float)[:2]
            except Exception:
                pass
        return p

    def _manual_roof_pick_start(self, x: float, y: float) -> tuple[np.ndarray, float] | None:
        """Pick initial (xy, eave_z) from any building top, porch, model surface, or open ground."""
        hit = None
        try:
            hit = self._model_hit(x, y)
        except Exception:
            hit = None

        if hit is not None and hit.get("pos") is not None:
            pos = np.asarray(hit["pos"], float)
            z = float(pos[2])
            bid = hit.get("bid")
            if bid is not None:
                b = self.project.building(int(bid))
                if b is not None:
                    if b.roof is not None and abs(z - float(b.roof.eave)) <= 0.25:
                        z = float(b.roof.eave)
                    elif abs(z - float(b.roof_z)) <= 0.25:
                        z = float(b.roof_z)
            xy = self._manual_roof_snap_xy(pos[:2])
            self._manual_wing_eave_z = round(z, 3)
            self._manual_eave_z_user_set = False
            self._manual_roof_sync_bar()
            return xy, float(z)

        # Open ground / air click: use user-entered eave_z if modified, else ground Z
        ground_z = float(self.project.ground_z()) if hasattr(self.project, "ground_z") else 0.0
        z = float(self._manual_wing_eave_z) if self._manual_eave_z_user_set else ground_z
        xy = self._roof_plane_point(x, y, z)
        if xy is None:
            return None
        xy = self._manual_roof_snap_xy(xy)
        self._manual_wing_eave_z = round(z, 3)
        self._manual_roof_sync_bar()
        return xy, float(z)

    def _manual_roof_pick_on_plane(
        self,
        x: float,
        y: float,
        z: float,
        *,
        extra_pts=(),
        prev_pt=None,
    ) -> np.ndarray | None:
        xy = self._roof_plane_point(x, y, z)
        if xy is None:
            try:
                hit = self._model_hit(x, y)
            except Exception:
                hit = None
            if hit is None or hit.get("pos") is None:
                return None
            xy = np.asarray(hit["pos"], float)[:2]
        return self._manual_roof_snap_xy(xy, extra_pts=extra_pts, prev_pt=prev_pt)

    # ------------------------------------------------------------------ 3D preview drawing
    def _manual_roof_draw_preview(
        self,
        *,
        solid=None,
        lines=(),
        dots=(),
        line_colour: str | None = None,
    ) -> None:
        import pyvista as pv

        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        self._manual_roof_clear_actors(keep_split_highlight=True)
        colour = getattr(getattr(self, "view_style", None), "highlight", _PREVIEW_COLOUR)
        lcol = line_colour or colour

        edge_lines = list(lines)
        if solid is not None:
            V, F, _owner = solid.triangles()
            if len(F):
                faces_pv = np.hstack([np.full((len(F), 1), 3, dtype=np.int64), F.astype(np.int64)]).ravel()
                mesh = pv.PolyData(np.asarray(V, float), faces_pv)
                plotter.add_mesh(
                    mesh,
                    color=colour,
                    opacity=0.42,
                    name="roof_manual_preview",
                    pickable=False,
                    reset_camera=False,
                )
            for a, b in solid.edges():
                edge_lines.append(np.array([solid.vertices[a], solid.vertices[b]], float))

        if edge_lines:
            plotter.add_mesh(
                _lines_mesh_fallback(edge_lines),
                color=lcol,
                line_width=3.0,
                name="roof_manual_edges",
                pickable=False,
                reset_camera=False,
                lighting=False,
            )
        if dots:
            plotter.add_mesh(
                pv.PolyData(np.asarray(dots, float)),
                color=lcol,
                point_size=11,
                render_points_as_spheres=True,
                name="roof_manual_dots",
                pickable=False,
                reset_camera=False,
                lighting=False,
            )
        plotter.render()

    def _manual_roof_select_created(self, model) -> None:
        self._after_model_change()
        sel_fn = getattr(self, "_select_model", None)
        if callable(sel_fn):
            try:
                sel_fn(model.id)
            except Exception:
                pass
        self._roof_bar_update()
        if hasattr(self, "_pet_react"):
            self._pet_react("roof")

    # ------------------------------------------------------------------ 1. Draw Wing ("wing")
    def _manual_wing_spec(self, pts, eave_z: float, **overrides) -> roof_manual.ManualRoofWingSpec:
        poly_xy = tuple((float(p[0]), float(p[1])) for p in pts)
        kind = str(overrides.get("kind", self._manual_wing_kind))
        pitch_deg = float(overrides.get("pitch_deg", self._manual_wing_pitch))
        rise = overrides.get("rise", None)
        overhang = float(overrides.get("overhang", self._manual_wing_overhang))
        thickness = float(overrides.get("thickness", self._manual_wing_thickness))
        turn = bool(overrides.get("turn", self._manual_wing_turn))
        flip = bool(overrides.get("flip", self._manual_wing_flip))
        slope_edge = int(overrides.get("slope_edge", self._manual_wing_slope_edge))
        name = str(overrides.get("name", ""))
        return roof_manual.ManualRoofWingSpec(
            kind=kind,
            polygon_xy=poly_xy,
            eave_z=float(eave_z),
            pitch_deg=pitch_deg,
            rise=rise,
            overhang=overhang,
            thickness=thickness,
            turn=turn,
            flip=flip,
            slope_edge=slope_edge,
            name=name,
        )

    def _manual_wing_preview(self) -> None:
        d = self._manual_wing
        if d is None or not d["pts"]:
            self._manual_roof_clear_actors(keep_split_highlight=True)
            return
        pts = list(d["pts"])
        hover = d.get("hover")
        z = float(d["eave_z"])
        draw_pts = pts + ([hover] if hover is not None and float(np.linalg.norm(hover - pts[-1])) > 0.05 else [])

        lines = []
        if len(draw_pts) >= 2:
            ring = np.array([[p[0], p[1], z + 0.04] for p in draw_pts], float)
            lines.append(ring)
            if len(draw_pts) >= 3:
                lines.append(np.array([[draw_pts[-1][0], draw_pts[-1][1], z + 0.04],
                                       [draw_pts[0][0], draw_pts[0][1], z + 0.04]], float))
        dots = [[p[0], p[1], z + 0.05] for p in pts]

        solid = None
        if len(draw_pts) >= 3:
            try:
                poly = Polygon([(float(p[0]), float(p[1])) for p in draw_pts])
                if poly.is_valid and poly.area > 0.05:
                    spec = self._manual_wing_spec(draw_pts, z)
                    solid = roof_manual.build_roof_wing_solid(spec)
            except (FaceError, ValueError):
                solid = None

        self._manual_roof_draw_preview(solid=solid, lines=lines, dots=dots, line_colour=_LINE_COLOUR)

    def _manual_wing_click(self, x: float, y: float, ctrl: bool = False) -> bool:
        d = self._manual_wing
        if d is None:
            picked = self._manual_roof_pick_start(x, y)
            if picked is None:
                self._hint("Draw Wing · click a building top, porch, or ground to start the roof wing")
                return False
            xy, z = picked
            self._manual_wing = {"pts": [xy], "eave_z": z, "hover": None}
            self._manual_wing_preview()
            kind_lbl = roof_manual.WING_LABELS.get(self._manual_wing_kind, self._manual_wing_kind.title())
            self._hint(f"Draw Wing ({kind_lbl}, eave Z = {z:.2f} m) · click next corners, then Enter or click start/last point")
            return True

        z = float(d["eave_z"])
        pts = d["pts"]
        xy = self._manual_roof_pick_on_plane(x, y, z, extra_pts=[pts[0]], prev_pt=pts[-1])
        if xy is None:
            return True

        # Closing click on first corner or double-click on last corner finishes the polygon
        if len(pts) >= 3:
            if float(np.linalg.norm(xy - pts[0])) <= _CLOSE_TOL or float(np.linalg.norm(xy - pts[-1])) <= _DUP_TOL:
                return self.commit_manual_roof_wing() is not None

        if float(np.linalg.norm(xy - pts[-1])) <= 0.05:
            self._hint("Draw Wing · click at least 3 corners to close the roof wing")
            return True

        pts.append(xy)
        d["hover"] = None
        self._manual_wing_preview()
        if len(pts) >= 3:
            self._hint(f"Draw Wing · {len(pts)} corners · click start/last point or press Enter to build wing (Esc cancels)")
        else:
            self._hint(f"Draw Wing · {len(pts)} corners · click next corner")
        return True

    def _manual_wing_move(self, x: float, y: float) -> None:
        d = self._manual_wing
        if d is None or not d["pts"]:
            return
        pts = d["pts"]
        xy = self._manual_roof_pick_on_plane(x, y, float(d["eave_z"]), extra_pts=[pts[0]], prev_pt=pts[-1])
        if xy is None:
            return
        d["hover"] = xy
        self._manual_wing_preview()
        seg_len = float(np.linalg.norm(xy - pts[-1]))
        if seg_len > 0.02:
            self._hint(f"Draw Wing · edge {seg_len:.2f} m · click corner, type exact length, or press Enter to finish")

    def commit_manual_roof_wing(self, polygon_xy=None, **overrides):
        """Commit the active drawn wing (or explicit *polygon_xy*) as a 3D `ModelObject` in one undo step."""
        d = self._manual_wing
        if polygon_xy is None:
            if d is None or len(d["pts"]) < 3:
                self._hint("Draw Wing · click at least 3 polygon corners first")
                return None
            pts = list(d["pts"])
            eave_z = float(overrides.pop("eave_z", d["eave_z"]))
        else:
            pts = [np.asarray(p, float)[:2] for p in polygon_xy]
            if len(pts) < 3:
                self._roof_say("A roof wing needs at least 3 corners.")
                return None
            eave_z = float(overrides.pop("eave_z", self._manual_wing_eave_z))

        try:
            spec = self._manual_wing_spec(pts, eave_z, **overrides)
            model = roof_manual.add_roof_wing_to_project(self.project, spec, checkpoint=True)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return None

        self._manual_wing = None
        self._manual_roof_clear_actors(keep_split_highlight=False)
        self._manual_roof_select_created(model)
        kind_lbl = roof_manual.WING_LABELS.get(spec.kind, spec.kind.title())
        self._roof_say(f"{kind_lbl} roof wing '{model.name}' added at Z = {spec.eave_z:.2f} m · Ctrl+Z to undo")
        return model

    # ------------------------------------------------------------------ 2. Extrude Profile ("extrude")
    def _manual_extrude_build_profile(
        self,
        span: float,
        rise: float,
        *,
        profile_kind: str | None = None,
        overhang: float | None = None,
        thickness: float | None = None,
        flip: bool | None = None,
        ridge_t: float | None = None,
    ) -> list[tuple[float, float]]:
        pk = str(profile_kind or self._manual_profile_kind)
        oh = float(self._manual_wing_overhang if overhang is None else overhang)
        th = float(self._manual_wing_thickness if thickness is None else thickness)
        fl = bool(self._manual_profile_flip if flip is None else flip)
        rt = float(self._manual_profile_ridge_t if ridge_t is None else ridge_t)
        if pk == "shed":
            return roof_manual.shed_profile_2d(span, rise, overhang_low=oh, overhang_high=oh, thickness=th, flip=fl)
        if pk == "butterfly":
            return roof_manual.butterfly_profile_2d(span, rise, rise, valley_t=0.5, overhang=oh, thickness=th)
        if pk == "asymmetric_gable":
            return roof_manual.gable_profile_2d(span, rise, overhang=oh, thickness=th, ridge_t=rt)
        return roof_manual.gable_profile_2d(span, rise, overhang=oh, thickness=th, ridge_t=0.5)

    def _manual_extrude_refresh_profile(self) -> None:
        d = self._manual_extrude
        if d is None or d["stage"] not in ("rise", "depth"):
            return
        try:
            d["profile_2d"] = self._manual_extrude_build_profile(d["span"], d["rise"])
        except (FaceError, ValueError):
            pass

    def _manual_extrude_preview(self) -> None:
        d = self._manual_extrude
        if d is None:
            self._manual_roof_clear_actors(keep_split_highlight=True)
            return
        z = float(d["eave_z"])
        stage = d["stage"]

        if stage == "span2":
            p0 = d["p0"]
            hover = d.get("hover")
            dots = [[p0[0], p0[1], z + 0.04]]
            lines = []
            if hover is not None and float(np.linalg.norm(hover - p0)) > 0.02:
                lines.append(np.array([[p0[0], p0[1], z + 0.04], [hover[0], hover[1], z + 0.04]], float))
                dots.append([hover[0], hover[1], z + 0.04])
            self._manual_roof_draw_preview(solid=None, lines=lines, dots=dots, line_colour=_LINE_COLOUR)
            return

        p0, p1 = d["p0"], d["p1"]
        origin = np.array([p0[0], p0[1], z], float)
        u_axis = np.asarray(d["u_axis"], float)
        v_axis = np.asarray(d["v_axis"], float)
        profile = d.get("profile_2d")
        dots = [[p0[0], p0[1], z + 0.04], [p1[0], p1[1], z + 0.04]]

        prof_lines = []
        if profile:
            pts3 = [origin + float(u) * u_axis + np.array([0.0, 0.0, float(zl)], float) for u, zl in profile]
            pts3.append(pts3[0])
            prof_lines.append(np.asarray(pts3, float))

        if stage == "rise":
            self._manual_roof_draw_preview(solid=None, lines=prof_lines, dots=dots, line_colour=_LINE_COLOUR)
            return

        # stage == "depth"
        signed_depth = float(d.get("depth", 0.0))
        solid = None
        if abs(signed_depth) >= 0.05 and profile:
            extrude_v = v_axis if signed_depth >= 0.0 else -v_axis
            oh = float(self._manual_wing_overhang)
            try:
                solid = roof_manual.extrude_roof_profile_solid(
                    origin,
                    u_axis,
                    extrude_v,
                    profile,
                    abs(signed_depth),
                    overhang_start=oh,
                    overhang_end=oh,
                )
            except (FaceError, ValueError):
                solid = None
        self._manual_roof_draw_preview(solid=solid, lines=prof_lines, dots=dots, line_colour=_PREVIEW_COLOUR)

    def _manual_extrude_click(self, x: float, y: float, ctrl: bool = False) -> bool:
        d = self._manual_extrude
        if d is None:
            picked = self._manual_roof_pick_start(x, y)
            if picked is None:
                self._hint("Extrude Profile · click first roof span endpoint")
                return False
            p0, z = picked
            self._manual_extrude = {"stage": "span2", "p0": p0, "eave_z": z, "hover": None}
            self._manual_extrude_preview()
            self._hint(f"Extrude Profile (Z = {z:.2f} m) · click second span endpoint (or type span length)")
            return True

        stage = d["stage"]
        if stage == "span2":
            p1 = self._manual_roof_pick_on_plane(x, y, float(d["eave_z"]), prev_pt=d["p0"])
            if p1 is None:
                return True
            return self._manual_extrude_set_span2(p1)

        if stage == "rise":
            # Lock current preview rise and move to Push/Pull depth stage
            d["stage"] = "depth"
            d["depth"] = 0.0
            self._manual_extrude_refresh_profile()
            self._manual_extrude_preview()
            self._hint(
                f"Extrude Profile · rise {d['rise']:.2f} m locked · drag along building length and click (or type depth + Enter)"
            )
            return True

        if stage == "depth":
            self._manual_extrude_move(x, y)
            depth = float(d.get("depth", 0.0))
            if abs(depth) < 0.05:
                self._hint("Extrude Profile · move mouse along extrusion length (or type depth in metres + Enter)")
                return True
            return self._manual_extrude_finish_active(depth)

        return True

    def _manual_extrude_set_span2(self, p1: np.ndarray) -> bool:
        d = self._manual_extrude
        if d is None:
            return False
        p0 = d["p0"]
        vec = np.asarray(p1, float)[:2] - p0
        span = float(np.hypot(vec[0], vec[1]))
        if span < 0.1:
            self._hint("Extrude Profile · span endpoints must be at least 0.10 m apart")
            return True
        u2 = vec / span
        u_axis = np.array([u2[0], u2[1], 0.0], float)
        v_axis = np.array([-u2[1], u2[0], 0.0], float)
        tan_p = math.tan(math.radians(float(np.clip(self._manual_wing_pitch, 3.0, 75.0))))
        run = span if self._manual_profile_kind == "shed" else 0.5 * span
        default_rise = max(0.3, round(run * tan_p, 2))
        d.update(
            stage="rise",
            p1=np.asarray(p1, float)[:2],
            span=span,
            u_axis=u_axis,
            v_axis=v_axis,
            rise=default_rise,
        )
        self._manual_extrude_refresh_profile()
        self._manual_extrude_preview()
        pk_lbl = roof_manual.PROFILE_LABELS.get(self._manual_profile_kind, self._manual_profile_kind.title())
        self._hint(
            f"Extrude Profile ({pk_lbl}, span {span:.2f} m) · move mouse UP for roof height and click (or type rise / pitch°)"
        )
        return True

    def _manual_extrude_move(self, x: float, y: float) -> None:
        d = self._manual_extrude
        if d is None:
            return
        stage = d["stage"]
        z = float(d["eave_z"])
        if stage == "span2":
            xy = self._manual_roof_pick_on_plane(x, y, z, prev_pt=d["p0"])
            if xy is None:
                return
            d["hover"] = xy
            self._manual_extrude_preview()
            span = float(np.linalg.norm(xy - d["p0"]))
            if span > 0.02:
                self._hint(f"Extrude Profile · span {span:.2f} m · click second endpoint or type length")
            return

        if stage == "rise":
            mid = 0.5 * (d["p0"] + d["p1"])
            anchor = np.array([mid[0], mid[1], z], float)
            s0 = np.asarray(self._roof_screen(anchor), float)
            s_up = np.asarray(self._roof_screen(anchor + (0.0, 0.0, 1.0)), float) - s0
            denom = float(np.dot(s_up, s_up))
            if denom < 1e-9:
                return
            h = round(float(np.dot(np.array([x, y], float) - s0, s_up) / denom), 2)
            rise = max(0.15, h)
            d["rise"] = rise
            self._manual_extrude_refresh_profile()
            self._manual_extrude_preview()
            pk_lbl = roof_manual.PROFILE_LABELS.get(self._manual_profile_kind, self._manual_profile_kind.title())
            self._hint(f"Extrude Profile ({pk_lbl}) · rise {rise:.2f} m · click to lock height (or type rise / pitch°)")
            return

        if stage == "depth":
            xy = self._manual_roof_pick_on_plane(x, y, z)
            if xy is None:
                return
            v2 = np.asarray(d["v_axis"], float)[:2]
            dist = round(float(np.dot(xy - d["p0"], v2)), 2)
            d["depth"] = dist
            self._manual_extrude_preview()
            self._hint(f"Extrude Profile · Push/Pull depth {abs(dist):.2f} m · click to commit (or type exact depth + Enter)")

    def _manual_extrude_finish_active(self, signed_depth: float) -> bool:
        d = self._manual_extrude
        if d is None or d["stage"] != "depth":
            return False
        if abs(signed_depth) < 0.05:
            self._roof_say("Extrude depth must be at least 0.05 m.")
            return False
        v_axis = np.asarray(d["v_axis"], float)
        extrude_v = v_axis if signed_depth >= 0.0 else -v_axis
        depth = abs(float(signed_depth))
        origin = np.array([d["p0"][0], d["p0"][1], d["eave_z"]], float)
        oh = float(self._manual_wing_overhang)
        pk_lbl = roof_manual.PROFILE_LABELS.get(self._manual_profile_kind, "Extruded")
        try:
            profile = self._manual_extrude_build_profile(d["span"], d["rise"])
            model = roof_manual.add_profile_roof_to_project(
                self.project,
                origin,
                d["u_axis"],
                extrude_v,
                profile,
                depth,
                overhang_start=oh,
                overhang_end=oh,
                name=f"{pk_lbl} Extruded Roof",
                checkpoint=True,
            )
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False
        self._manual_extrude = None
        self._manual_roof_clear_actors(keep_split_highlight=False)
        self._manual_roof_select_created(model)
        self._roof_say(f"Extruded {pk_lbl} roof '{model.name}' (depth {depth:.2f} m) · Ctrl+Z to undo")
        return True

    def commit_manual_roof_extrude(
        self,
        p0_xy,
        p1_xy,
        rise: float,
        depth: float,
        *,
        eave_z: float | None = None,
        profile_kind: str | None = None,
        overhang: float | None = None,
        thickness: float | None = None,
        flip: bool | None = None,
        ridge_t: float | None = None,
        overhang_start: float | None = None,
        overhang_end: float | None = None,
        name: str | None = None,
    ):
        """Programmatically commit an extruded 3D profile roof between *p0_xy* and *p1_xy* in one undo step."""
        p0 = np.asarray(p0_xy, float)[:2]
        p1 = np.asarray(p1_xy, float)[:2]
        vec = p1 - p0
        span = float(np.hypot(vec[0], vec[1]))
        if span < 0.05:
            self._roof_say("Roof span must be greater than 0.05 m.")
            return None
        if abs(float(depth)) < 0.05:
            self._roof_say("Extrude depth must be at least 0.05 m.")
            return None
        u2 = vec / span
        u_axis = np.array([u2[0], u2[1], 0.0], float)
        v_axis = np.array([-u2[1], u2[0], 0.0], float)
        if float(depth) < 0.0:
            v_axis = -v_axis
        z = float(self._manual_wing_eave_z if eave_z is None else eave_z)
        oh = float(self._manual_wing_overhang if overhang is None else overhang)
        oh_s = oh if overhang_start is None else float(overhang_start)
        oh_e = oh if overhang_end is None else float(overhang_end)
        pk = str(profile_kind or self._manual_profile_kind)
        pk_lbl = roof_manual.PROFILE_LABELS.get(pk, "Extruded")
        try:
            profile = self._manual_extrude_build_profile(
                span,
                float(rise),
                profile_kind=pk,
                overhang=oh,
                thickness=thickness,
                flip=flip,
                ridge_t=ridge_t,
            )
            model = roof_manual.add_profile_roof_to_project(
                self.project,
                np.array([p0[0], p0[1], z], float),
                u_axis,
                v_axis,
                profile,
                abs(float(depth)),
                overhang_start=oh_s,
                overhang_end=oh_e,
                name=name or f"{pk_lbl} Extruded Roof",
                checkpoint=True,
            )
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return None
        self._manual_extrude = None
        self._manual_roof_clear_actors(keep_split_highlight=False)
        self._manual_roof_select_created(model)
        self._roof_say(f"Extruded {pk_lbl} roof '{model.name}' (depth {abs(float(depth)):.2f} m) · Ctrl+Z to undo")
        return model

    # ------------------------------------------------------------------ 3. Split Face ("split")
    def _manual_split_preview(self) -> None:
        d = self._manual_split
        if d is None:
            self._manual_roof_clear_actors(keep_split_highlight=True)
            return
        z = float(d["z"]) + 0.06
        p0 = d["p0"]
        hover = d.get("hover")
        dots = [[p0[0], p0[1], z]]
        lines = []
        if hover is not None and float(np.linalg.norm(hover - p0)) > 0.02:
            lines.append(np.array([[p0[0], p0[1], z], [hover[0], hover[1], z]], float))
            dots.append([hover[0], hover[1], z])
        self._manual_roof_draw_preview(solid=None, lines=lines, dots=dots, line_colour=_LINE_COLOUR)

    def _manual_split_draw_highlight(self, p0: np.ndarray, p1: np.ndarray, z: float) -> None:
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        plotter.remove_actor("roof_manual_split_highlight", render=False)
        seg = np.array([[p0[0], p0[1], z + 0.06], [p1[0], p1[1], z + 0.06]], float)
        self._manual_split_highlight = (p0.copy(), p1.copy())
        plotter.add_mesh(
            _lines_mesh_fallback([seg]),
            color=_LINE_COLOUR,
            line_width=4.0,
            name="roof_manual_split_highlight",
            pickable=False,
            reset_camera=False,
            lighting=False,
        )
        plotter.render()

    def _manual_split_click(self, x: float, y: float, ctrl: bool = False) -> bool:
        d = self._manual_split
        if d is None:
            hit = None
            try:
                hit = self._model_hit(x, y)
            except Exception:
                hit = None
            bid = None if hit is None else hit.get("bid")
            if bid is None:
                self._hint("Split Face · click a building roof to start the split line")
                return False
            b = self.project.building(int(bid))
            if b is None:
                return False
            editable = getattr(self, "_editable", None)
            if editable is not None and not editable(b.id):
                return True
            z = float(b.roof.top()) if b.roof is not None else float(b.roof_z)
            if hit.get("pos") is not None:
                p0 = self._manual_roof_snap_xy(np.asarray(hit["pos"], float)[:2])
            else:
                p0 = self._manual_roof_pick_on_plane(x, y, z)
                if p0 is None:
                    return False
            self._manual_split = {"bid": b.id, "p0": p0, "z": z, "hover": None}
            self._manual_split_preview()
            self._hint(f"Split Face on building #{b.id} · click second point across the roof to split its face")
            return True

        p1 = self._manual_roof_pick_on_plane(x, y, float(d["z"]), prev_pt=d["p0"])
        if p1 is None:
            return True
        if float(np.linalg.norm(p1 - d["p0"])) < 0.05:
            self._hint("Split Face · click a second point further across the roof")
            return True
        return self.commit_manual_roof_split(d["bid"], d["p0"], p1)

    def _manual_split_move(self, x: float, y: float) -> None:
        d = self._manual_split
        if d is None:
            return
        xy = self._manual_roof_pick_on_plane(x, y, float(d["z"]), prev_pt=d["p0"])
        if xy is None:
            return
        d["hover"] = xy
        self._manual_split_preview()
        seg_len = float(np.linalg.norm(xy - d["p0"]))
        if seg_len > 0.02:
            self._hint(f"Split Face · cut line {seg_len:.2f} m · click second point across the roof")

    def commit_manual_roof_split(self, bid: int, p0_xy, p1_xy) -> bool:
        """Split building *bid*'s roof top face along *p0_xy* -> *p1_xy* in one clean undo step."""
        p0 = np.asarray(p0_xy, float)[:2]
        p1 = np.asarray(p1_xy, float)[:2]
        if float(np.linalg.norm(p1 - p0)) < 0.05:
            self._roof_say("Split line endpoints must be at least 0.05 m apart.")
            return False
        try:
            b0 = self.project._roof_target(int(bid))
            b1 = self.project.lifted(b0)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False
        base_piece = b1.roof
        if base_piece is None:
            try:
                base_piece = roofs.build(
                    RoofSpec("flat", overhang=0.0),
                    *roofs.walls_top(b1.solid, b1.polygon, b1.roof_z),
                )
            except (FaceError, ValueError) as e:
                self._roof_say(str(e))
                return False
        try:
            piece = roof_manual.split_roof_solid_by_line(base_piece, p0, p1)
        except (FaceError, ValueError) as e:
            self._roof_say(str(e))
            return False

        self._manual_split = None
        self._manual_roof_clear_actors(keep_split_highlight=False)
        self._roof_last = None
        self._roof_autofold_last = None
        self._roof_commit_piece(
            b0,
            b1,
            piece,
            f"Roof face split on building #{b0.id} · switch to Fold / Pull to lift the new ridge/valley · Ctrl+Z to undo",
        )
        self._manual_split_draw_highlight(p0, p1, float(piece.top()))
        return True

    # ------------------------------------------------------------------ unified dispatchers
    def _manual_roof_click(self, x: float, y: float, ctrl: bool = False) -> bool:
        if self.roof_kind == "wing":
            return self._manual_wing_click(x, y, ctrl)
        if self.roof_kind == "extrude":
            return self._manual_extrude_click(x, y, ctrl)
        if self.roof_kind == "split":
            return self._manual_split_click(x, y, ctrl)
        return False

    def _manual_roof_move(self, x: float, y: float) -> None:
        if self._manual_wing is not None:
            self._manual_wing_move(x, y)
        elif self._manual_extrude is not None:
            self._manual_extrude_move(x, y)
        elif self._manual_split is not None:
            self._manual_split_move(x, y)

    def _manual_roof_typed(self, text: str) -> bool:
        """Handle VCB input / Enter for Draw Wing, Extrude Profile, and Split Face.

        Returns False for non-numeric CAD command words (e.g. ROOFEXTRUDE, MANUAL, UNDO)
        so `cadtools.py` can still run commands while a manual roof chip is active.
        """
        raw = str(text or "").strip()

        # Empty Enter: finalize active multi-step draw
        if not raw:
            if self._manual_wing is not None:
                if len(self._manual_wing["pts"]) >= 3:
                    return self.commit_manual_roof_wing() is not None or True
                self._hint("Draw Wing · click at least 3 corners before pressing Enter")
                return True
            if self._manual_extrude is not None:
                stage = self._manual_extrude["stage"]
                if stage == "rise":
                    self._manual_extrude["stage"] = "depth"
                    self._manual_extrude["depth"] = 0.0
                    self._manual_extrude_refresh_profile()
                    self._manual_extrude_preview()
                    self._hint(
                        f"Extrude Profile · rise {self._manual_extrude['rise']:.2f} m locked · drag or type depth + Enter"
                    )
                    return True
                if stage == "depth":
                    return self._manual_extrude_finish_active(float(self._manual_extrude.get("depth", 0.0))) or True
            return False

        from .. import cad

        # Explicit eave Z syntax: "z=4.5" or "z4.5"
        low = raw.lower()
        if low.startswith("z=") or (low.startswith("z") and len(low) > 1 and low[1] in "0123456789+-."):
            val_str = raw[2:].strip() if low.startswith("z=") else raw[1:].strip()
            try:
                z_val = float(cad.parse_length(val_str))
            except ValueError:
                return False
            self._manual_wing_eave_z = round(z_val, 3)
            self._manual_eave_z_user_set = True
            self._manual_roof_sync_bar()
            if self._manual_wing is not None:
                self._manual_wing["eave_z"] = self._manual_wing_eave_z
                self._manual_wing_preview()
            elif self._manual_extrude is not None:
                self._manual_extrude["eave_z"] = self._manual_wing_eave_z
                self._manual_extrude_preview()
            self._hint(f"Manual Roof · eave height set to Z = {self._manual_wing_eave_z:.2f} m")
            return True

        # Pitch syntax: "30°" or "30d"
        if raw[-1] in "°dD" and len(raw) >= 2:
            try:
                pitch = float(raw[:-1].strip())
            except ValueError:
                return False
            pitch = float(np.clip(pitch, 1.0, 75.0))
            self._manual_wing_pitch = pitch
            self._manual_roof_sync_bar()
            if self._manual_wing is not None:
                self._manual_wing_preview()
                self._hint(f"Draw Wing · pitch set to {pitch:.1f}°")
                return True
            if self._manual_extrude is not None and self._manual_extrude["stage"] == "rise":
                span = float(self._manual_extrude["span"])
                run = span if self._manual_profile_kind == "shed" else 0.5 * span
                self._manual_extrude["rise"] = max(0.15, round(run * math.tan(math.radians(pitch)), 3))
                self._manual_extrude["stage"] = "depth"
                self._manual_extrude["depth"] = 0.0
                self._manual_extrude_refresh_profile()
                self._manual_extrude_preview()
                self._hint(
                    f"Extrude Profile · pitch {pitch:.1f}° (rise {self._manual_extrude['rise']:.2f} m) · drag or type depth + Enter"
                )
                return True
            self._hint(f"Manual Roof · pitch set to {pitch:.1f}°")
            return True

        # Numeric length input (reject CAD command words so cadtools.py handles them!)
        try:
            val = float(cad.parse_length(raw))
        except ValueError:
            return False

        if self._manual_extrude is not None:
            d = self._manual_extrude
            stage = d["stage"]
            if stage == "span2":
                if val <= 0.05:
                    self._hint("Extrude Profile · type a positive span length in metres")
                    return True
                hover = d.get("hover")
                vec = np.array([1.0, 0.0], float) if hover is None else (hover - d["p0"])
                n = float(np.hypot(vec[0], vec[1]))
                direction = vec / n if n > 1e-6 else np.array([1.0, 0.0], float)
                return self._manual_extrude_set_span2(d["p0"] + direction * val)
            if stage == "rise":
                if val <= 0.05:
                    self._hint("Extrude Profile · type a positive rise height in metres (e.g. 2.4)")
                    return True
                d["rise"] = float(val)
                d["stage"] = "depth"
                d["depth"] = 0.0
                self._manual_extrude_refresh_profile()
                self._manual_extrude_preview()
                self._hint(f"Extrude Profile · rise {val:.2f} m locked · drag or type extrusion depth + Enter")
                return True
            if stage == "depth":
                if abs(val) < 0.05:
                    self._hint("Extrude Profile · type a non-zero depth in metres (e.g. 10)")
                    return True
                return self._manual_extrude_finish_active(val) or True

        if self._manual_wing is not None:
            d = self._manual_wing
            pts = d["pts"]
            hover = d.get("hover")
            if pts and hover is not None and val > 0.05:
                vec = hover - pts[-1]
                n = float(np.hypot(vec[0], vec[1]))
                if n > 1e-6:
                    nxt = pts[-1] + (vec / n) * val
                    pts.append(nxt)
                    d["hover"] = None
                    self._manual_wing_preview()
                    self._hint(f"Draw Wing · edge {val:.2f} m added ({len(pts)} corners) · Enter to finish")
                    return True
            # Otherwise interpret as eave Z override
            self._manual_wing_eave_z = round(val, 3)
            self._manual_eave_z_user_set = True
            d["eave_z"] = self._manual_wing_eave_z
            self._manual_roof_sync_bar()
            self._manual_wing_preview()
            self._hint(f"Draw Wing · eave height set to Z = {self._manual_wing_eave_z:.2f} m")
            return True

        if self._manual_split is not None:
            d = self._manual_split
            hover = d.get("hover")
            if hover is not None and val > 0.05:
                vec = hover - d["p0"]
                n = float(np.hypot(vec[0], vec[1]))
                if n > 1e-6:
                    p1 = d["p0"] + (vec / n) * val
                    return self.commit_manual_roof_split(d["bid"], d["p0"], p1) or True
            return False

        # Idle in wing / extrude mode: typing a plain number sets eave_z
        if self.roof_kind in MANUAL_BAR_MODES:
            self._manual_wing_eave_z = round(val, 3)
            self._manual_eave_z_user_set = True
            self._manual_roof_sync_bar()
            self._hint(f"Manual Roof · eave height set to Z = {self._manual_wing_eave_z:.2f} m")
            return True

        return False
