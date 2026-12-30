"""SketchUp-style tools for the main window, made from scratch to work in a familiar way: Circle, Scale, Eraser,
Text labels, a Section plane, Scenes (saved views with a smooth fly-over), Face styles, and exact values typed
straight after a Push/Pull, Move, Rotate or Scale drag (like a measurements box).

MainWindow mixes this in (``class MainWindow(SketchTools, CadTools, QMainWindow)``); gui.py calls the hooks.
"""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv
import shapely
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import LineString, Point

from .. import _vtk as vtk
from .. import cad, depth_order, line_erase, overlap, section_fill
from ..cad import CadInputError
from ..line_align import classify_line_alignment, solid_face_edge_dirs
from ..modeling import (SHAPE_NAMES, edge_geometry, hard_corners, line_ray_param, nearest_edge, preset_shape,
                        tangent_arc)
from ..solid import FaceError, face_axes
from . import store
from .back_edges import BackEdges
from .cadtools import _Ask, _lines
from .ngon import ROUND_MODES, EqualPolygon
from .sketchup_extras import parse_array
from .tag_dashes import TagDashes

FACE_STYLES = (("textured", "Shaded with textures"), ("shaded", "Shaded"), ("mono", "Monochrome"),
               ("hidden", "Hidden line"), ("wire", "Wireframe"), ("xray", "X-ray"))
EDGE_STYLES = {"hidden", "wire", "xray"}  # styles that always draw the edges
SECTION_COLOUR = "#f08c00"
SECTION_INACTIVE_COLOUR = "#8b919a"
CALLOUT_LEADER_COLOUR = "#1f2937"
AXIS_COLOURS = {"x": "#d62828", "y": "#2a9d3c"}
AXIS_NAMES = {"x": "On Red Axis", "y": "On Green Axis"}
DRAG_UNITS = {"roof": "height (m)", "wall": "distance (m)", "move": "distance (m)", "rotate": "angle (°)",
              "scale": "factor", "face": "distance (m)", "edge": "distance (m)", "curve": "bulge (m)",
              "shape": "distance (m)", "shapeturn": "angle (°)"}  # a shape on a face (ui/freerect.py)


def face_guides_2d(guides, guide_points, origin, u, v, normal, poly_bounds=None, poly=None) -> dict:
    """Project coplanar Tape Measure guides (2D or 3D) and guide points into a face's local 2D ``(u, v)`` frame.

    Returns ``{"lines": [(p2, u2), ...], "intersections": [pt2, ...], "points": [pt2, ...]}`` where:
    * ``lines`` are coplanar guides (``|(p3 - origin) · n| <= 0.08`` and ``|u3 · n| <= 0.05``);
    * ``intersections`` are all Guide × Guide crossings (``|det| > 1e-4``) and Guide × Face-Boundary crossings;
    * ``points`` are ``guide_points`` lying within ``0.08 m`` of the face plane.
    """
    origin = np.asarray(origin, float).ravel()[:3]
    u = np.asarray(u, float).ravel()[:3]
    v = np.asarray(v, float).ravel()[:3]
    n = np.asarray(normal, float).ravel()[:3]
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        return {"lines": [], "intersections": [], "points": []}
    n = n / nn

    if poly is not None and poly_bounds is None:
        poly_bounds = poly.bounds

    plane_tol = 0.08
    dir_tol = 0.05
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for g in (guides or ()):
        if g.get("p3") is not None and g.get("u3") is not None:
            p3 = np.asarray(g["p3"], float).ravel()[:3]
            u3 = np.asarray(g["u3"], float).ravel()[:3]
        else:
            p2_raw = np.asarray(g["p"], float).ravel()[:2]
            u2_raw = np.asarray(g["u"], float).ravel()[:2]
            p3 = np.array([p2_raw[0], p2_raw[1], float(g.get("z", 0.0))], float)
            u3 = np.array([u2_raw[0], u2_raw[1], 0.0], float)
        un = float(np.linalg.norm(u3))
        if un < 1e-9:
            continue
        u3 = u3 / un
        if abs(float(np.dot(p3 - origin, n))) > plane_tol:
            continue
        if abs(float(np.dot(u3, n))) > dir_tol:
            continue
        rel = p3 - origin
        p2 = np.array([float(np.dot(rel, u)), float(np.dot(rel, v))], float)
        u2 = np.array([float(np.dot(u3, u)), float(np.dot(u3, v))], float)
        u2n = float(np.hypot(u2[0], u2[1]))
        if u2n < 1e-6:
            continue
        u2 /= u2n
        lines.append((p2, u2))

    intersections = _guide_2d_intersections(lines, poly=poly, poly_bounds=poly_bounds)

    points: list[np.ndarray] = []
    for q in (guide_points or ()):
        q3 = np.asarray(q, float).ravel()[:3]
        if len(q3) < 3 or abs(float(np.dot(q3 - origin, n))) > plane_tol:
            continue
        rel = q3 - origin
        points.append(np.array([float(np.dot(rel, u)), float(np.dot(rel, v))], float))

    return {"lines": lines, "intersections": intersections, "points": points}


def _guide_2d_intersections(lines, poly=None, poly_bounds=None) -> list[np.ndarray]:
    """Compute Guide × Guide (|det| > 1e-4) and Guide × Face-Boundary-Edge 2D intersection points."""
    if poly is not None and poly_bounds is None:
        poly_bounds = poly.bounds
    out: list[np.ndarray] = []
    norm_lines: list[tuple[np.ndarray, np.ndarray]] = []
    for p, d in (lines or ()):
        pa = np.asarray(p, float).ravel()[:2]
        da = np.asarray(d, float).ravel()[:2]
        dn = float(np.hypot(da[0], da[1]))
        if dn > 1e-9:
            norm_lines.append((pa, da / dn))

    # 1. Guide × Guide intersections
    for i in range(len(norm_lines)):
        p1, d1 = norm_lines[i]
        for j in range(i + 1, len(norm_lines)):
            p2, d2 = norm_lines[j]
            det = float(d1[0] * d2[1] - d1[1] * d2[0])
            if abs(det) <= 1e-4:
                continue
            dp = p2 - p1
            t = float(dp[0] * d2[1] - dp[1] * d2[0]) / det
            pt = p1 + t * d1
            if poly_bounds is not None:
                x0, y0, x1, y1 = poly_bounds
                pad = max(1.0, 0.25 * max(x1 - x0, y1 - y0))
                if not (x0 - pad <= pt[0] <= x1 + pad and y0 - pad <= pt[1] <= y1 + pad):
                    continue
            out.append(pt)

    # 2. Guide × Face-Boundary-Edge intersections
    segs = []
    if poly is not None:
        rings = [np.asarray(r.coords, float)[:, :2] for r in [poly.exterior, *poly.interiors]]
        for r in rings:
            for k in range(len(r) - 1):
                segs.append((r[k], r[k + 1]))
    elif poly_bounds is not None:
        x0, y0, x1, y1 = poly_bounds
        c = [np.array([x0, y0], float), np.array([x1, y0], float),
             np.array([x1, y1], float), np.array([x0, y1], float)]
        segs = [(c[0], c[1]), (c[1], c[2]), (c[2], c[3]), (c[3], c[0])]

    for gp, gu in norm_lines:
        for a, b in segs:
            ab = b - a
            det = float(gu[0] * ab[1] - gu[1] * ab[0])
            if abs(det) <= 1e-6:
                continue
            dp = a - gp
            s = float(gu[1] * dp[0] - gu[0] * dp[1]) / det
            if -1e-6 <= s <= 1.0 + 1e-6:
                out.append(a + float(np.clip(s, 0.0, 1.0)) * ab)

    return out


def classify_face_line_snap(
    poly,
    prev,
    q,
    tol: float,
    step: float = 0.0,
    lock_deg: float = 10.0,
    guides_2d=(),
    guide_pts_2d=(),
):
    """SketchUp-style Line snapping on a building face (especially vertical walls) in face-local 2D coordinates.

    Prioritizes **Intersection** (guide × guide and guide × face edge), **Guide Point**, then **Endpoint**,
    **Midpoint**, **On Edge** (with H/V axis-lock intersections when *prev* is given), **On Guide**, and finally
    **On Face** inside the polygon.

    Returns ``((x, y), kind, label)`` where *kind* is ``"edge"`` | ``"inside"`` | ``None`` and *label* is
    ``"Intersection"`` | ``"Guide Point"`` | ``"Endpoint"`` | ``"Midpoint"`` | ``"On Edge"`` | ``"On Guide"`` |
    ``"On Face"`` | ``None``.
    """
    q_raw = np.asarray(q, float)
    prev_arr = None if prev is None else np.asarray(prev, float)
    edges = poly.boundary
    rings = [np.asarray(r.coords, float)[:, :2] for r in [poly.exterior, *poly.interiors]]
    endpoints = np.vstack([r[:-1] for r in rings if len(r) > 1]) if rings else np.zeros((0, 2))
    midpoints = np.vstack([(r[:-1] + r[1:]) / 2.0 for r in rings if len(r) > 1]) if rings else np.zeros((0, 2))

    def _not_prev(pt):
        return prev_arr is None or float(np.hypot(*(pt - prev_arr))) > 1e-6

    def _kind_for(pt):
        return "edge" if edges.distance(Point(*pt)) <= 1e-4 else "inside"

    def _axis_lock(pt):
        if prev_arr is None:
            return None
        d = pt - prev_arr
        if float(np.hypot(*d)) <= 1e-9:
            return None
        ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
        if ang <= lock_deg:
            return np.array([1.0, 0.0])
        if ang >= 90.0 - lock_deg:
            return np.array([0.0, 1.0])
        return None

    # 0. Wall-face guide intersections & guide points take top priority
    if guides_2d:
        intersections = _guide_2d_intersections(guides_2d, poly=poly, poly_bounds=poly.bounds)
        best_ix = None
        for pt in intersections:
            if not poly.buffer(1e-5).covers(Point(*pt)) or not _not_prev(pt):
                continue
            d = float(np.hypot(*(q_raw - pt)))
            if d <= tol and (best_ix is None or d < best_ix[0]):
                best_ix = (d, pt)
        if best_ix is not None:
            pt = best_ix[1]
            return (float(pt[0]), float(pt[1])), _kind_for(pt), "Intersection"

    if guide_pts_2d:
        best_gp = None
        for gp in guide_pts_2d:
            pt = np.asarray(gp, float).ravel()[:2]
            if not poly.buffer(1e-5).covers(Point(*pt)) or not _not_prev(pt):
                continue
            d = float(np.hypot(*(q_raw - pt)))
            if d <= tol and (best_gp is None or d < best_gp[0]):
                best_gp = (d, pt)
        if best_gp is not None:
            pt = best_gp[1]
            return (float(pt[0]), float(pt[1])), _kind_for(pt), "Guide Point"

    def _snap_on_boundary(pt_ref):
        s = np.asarray(edges.interpolate(edges.project(Point(*pt_ref))).coords[0][:2], float)
        best_end = None
        if len(endpoints):
            ed = np.hypot(endpoints[:, 0] - s[0], endpoints[:, 1] - s[1])
            order = np.argsort(ed)
            for idx in order:
                if ed[idx] > tol:
                    break
                if _not_prev(endpoints[idx]):
                    best_end = (float(ed[idx]), endpoints[idx])
                    break
        best_mid = None
        if len(midpoints):
            md = np.hypot(midpoints[:, 0] - s[0], midpoints[:, 1] - s[1])
            order = np.argsort(md)
            for idx in order:
                if md[idx] > tol:
                    break
                if _not_prev(midpoints[idx]):
                    best_mid = (float(md[idx]), midpoints[idx])
                    break
        if best_end is not None and (best_mid is None or best_end[0] <= best_mid[0] + 0.15 * tol):
            c = best_end[1]
            return (float(c[0]), float(c[1])), "edge", "Endpoint"
        if best_mid is not None:
            c = best_mid[1]
            return (float(c[0]), float(c[1])), "edge", "Midpoint"
        axis = _axis_lock(pt_ref)
        if axis is not None:
            x0, y0, x1, y1 = poly.bounds
            far = 4.0 * max(x1 - x0, y1 - y0, 1.0)
            hits = shapely.get_coordinates(LineString([prev_arr - axis * far, prev_arr + axis * far]).intersection(edges))
            hits = [h for h in hits if _not_prev(h)]
            if hits:
                h = min(hits, key=lambda h: float(np.hypot(*(h - pt_ref))))
                if float(np.hypot(*(h - pt_ref))) <= 2.0 * tol:
                    return (float(h[0]), float(h[1])), "edge", "On Edge"
        if step:  # snap along the nearest edge segment while keeping the point strictly on that edge
            best_seg = None
            for r in rings:
                for i in range(len(r) - 1):
                    a, b = r[i], r[i + 1]
                    ab = b - a
                    L = float(np.hypot(*ab))
                    if L < 1e-9:
                        continue
                    t = float(np.clip(np.dot(s - a, ab) / (L * L), 0.0, 1.0))
                    proj = a + t * ab
                    dseg = float(np.hypot(*(s - proj)))
                    if best_seg is None or dseg < best_seg[0]:
                        best_seg = (dseg, a, ab, L, t * L)
            if best_seg is not None and best_seg[0] <= 1e-6:
                _ds, a, ab, L, along = best_seg
                snapped_along = float(np.clip(round(along / step) * step, 0.0, L))
                cand = a + (snapped_along / L) * ab
                if _not_prev(cand):
                    s = cand
        if _not_prev(s):
            return (float(s[0]), float(s[1])), "edge", "On Edge"
        return None

    # 1. Check raw cursor against edges FIRST (so Endpoint / Midpoint / On Edge never miss due to grid step)
    if edges.distance(Point(*q_raw)) <= tol:
        res = _snap_on_boundary(q_raw)
        if res is not None:
            return res

    # 1b. Snap onto a coplanar wall guide line ("On Guide")
    if guides_2d:
        axis = _axis_lock(q_raw)
        best_g = None
        for gp, gu in guides_2d:
            gp = np.asarray(gp, float).ravel()[:2]
            gu = np.asarray(gu, float).ravel()[:2]
            gun = float(np.hypot(gu[0], gu[1]))
            if gun < 1e-9:
                continue
            gu = gu / gun
            cand = None
            if axis is not None and prev_arr is not None:
                det = float(axis[0] * gu[1] - axis[1] * gu[0])
                if abs(det) > 1e-4:
                    dp = gp - prev_arr
                    t = float(dp[0] * gu[1] - dp[1] * gu[0]) / det
                    ix = prev_arr + t * axis
                    if float(np.hypot(*(q_raw - ix))) <= tol:
                        cand = ix
            if cand is None:
                proj = gp + float(np.dot(q_raw - gp, gu)) * gu
                if float(np.hypot(*(q_raw - proj))) <= tol:
                    cand = proj
            if cand is not None and poly.buffer(1e-5).covers(Point(*cand)) and _not_prev(cand):
                d = float(np.hypot(*(q_raw - cand)))
                if best_g is None or d < best_g[0]:
                    best_g = (d, cand)
        if best_g is not None:
            pt = best_g[1]
            return (float(pt[0]), float(pt[1])), _kind_for(pt), "On Guide"

    # 2. Interior / axis-locked / grid-stepped point
    q_cur = q_raw.copy()
    if prev_arr is None:
        if step:
            q_cur = np.round(q_cur / step) * step
    else:
        d = q_cur - prev_arr
        axis = _axis_lock(q_cur)
        if axis is not None:
            d = axis * float(np.dot(d, axis))
        if step:
            d = np.round(d / step) * step
        q_cur = prev_arr + d
    if edges.distance(Point(*q_cur)) <= tol:
        res = _snap_on_boundary(q_cur)
        if res is not None:
            return res
    if poly.buffer(1e-9).covers(Point(*q_cur)):
        return (float(q_cur[0]), float(q_cur[1])), "inside", "On Face"
    return None, None, None


class SketchTools(EqualPolygon, BackEdges, TagDashes):
    """Mixed into MainWindow (see the module docstring)."""

    # ------------------------------------------------------------------ state and setup
    def _sketch_state(self):
        if hasattr(self, "face_style"):
            return
        self.face_style = "textured"
        self.section = None  # backward-compatible active plane dict {"origin", "normal", "id", ...}
        self._selected_section_id = None
        self._section_actor_names: set[str] = set()
        self._text_callout_pending = None
        self.section_on = True
        self.section_plane_shown = True
        self._circle_center = None
        self._last_drag = None  # the last Push/Pull / Move / Rotate / Scale drag, for a typed exact value
        self._last_drag_undo = -1
        self._edge_cache = {}
        self._scene_timer = None
        self._scene_names = None
        self._sketch_project = None
        self._axis_key = None

    def _sketch_drawing_rows(self, form):
        """Rows for the Drawing section (gui._build_drawing_box calls this)."""
        self._sketch_state()
        self.circle_sides = QtWidgets.QSpinBox()
        self.circle_sides.setRange(6, 96)
        self.circle_sides.setValue(24)
        self.circle_sides.setToolTip("How many straight sides the Circle tool uses (like SketchUp, circles are "
                                     "drawn as polygons)")
        form.addRow("Circle sides", self.circle_sides)
        self._ngon_row(form)  # the equal-sided Polygon (ui/ngon.py)

    def _init_sketch(self):
        """The scene tabs over the 3D view and the View menu entries (after the rest of the window is built)."""
        self._sketch_state()
        bar = QtWidgets.QWidget()
        bar.setObjectName("ScenesBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(10, 0, 0, 0)
        lay.setSpacing(4)
        title = QtWidgets.QLabel("Scenes")
        title.setProperty("muted", True)
        lay.addWidget(title)
        self._scene_buttons = QtWidgets.QHBoxLayout()
        self._scene_buttons.setSpacing(4)
        lay.addLayout(self._scene_buttons)
        add = QtWidgets.QToolButton(text="+")
        add.setToolTip("Save the current view as a scene (SCENE)")
        add.setCursor(Qt.PointingHandCursor)
        add.clicked.connect(self.add_scene_now)
        lay.addWidget(add)
        self.scenes_bar = bar
        # beside the 3D / Plan + 3D / 3 views switch in the top bar, so it costs no height of its own; a narrow window
        # drops it there (View › Scenes and the Scenes panel still have them)
        self.view_bar_widget.layout().insertWidget(1, bar)
        if hasattr(self.top_bar, "add_optional"):
            self.top_bar.add_optional(bar)
        self._refresh_scenes_bar(force=True)
        self.rail.set_labels(store.rail_labels())

        view = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.text().replace("&", "") == "View"), None)
        if view is None:
            return
        styles = view.addMenu("Face style")
        group = QtGui_ActionGroup(self)
        self.face_style_actions = {}
        for key, label in FACE_STYLES:
            act = styles.addAction(label)
            act.setCheckable(True)
            act.setChecked(key == self.face_style)
            act.triggered.connect(lambda _=False, k=key: self.set_face_style(k))
            group.addAction(act)
            self.face_style_actions[key] = act
        scenes = view.addMenu("Scenes")
        scenes.addAction("Add a scene (this view)", self.add_scene_now)
        prev_act = scenes.addAction("Previous scene", lambda: self.step_scene(-1))
        next_act = scenes.addAction("Next scene", lambda: self.step_scene(1))
        prev_act.setShortcut("PgUp")
        next_act.setShortcut("PgDown")
        self.addAction(prev_act)
        self.addAction(next_act)
        section = view.addMenu("Section plane")
        section.addAction("Add Section Plane…", self.add_section_plane_dialog)
        section.addSeparator()
        self.section_cut_act = section.addAction("Show the cut")
        self.section_cut_act.setCheckable(True)
        self.section_cut_act.setChecked(True)
        self.section_cut_act.toggled.connect(self._set_section_on)
        self.section_plane_act = section.addAction("Show the section plane")
        self.section_plane_act.setCheckable(True)
        self.section_plane_act.setChecked(True)
        self.section_plane_act.toggled.connect(self._set_section_plane_shown)
        self.section_fill_act = section.addAction("Show Section Fill")
        self.section_fill_act.setCheckable(True)
        self.section_fill_act.setChecked(True)
        self.section_fill_act.toggled.connect(self.set_section_fill_enabled)
        self.section_fill_color_act = section.addAction("Section Fill Color…", self.pick_section_fill_color)
        section.addSeparator()
        self.section_reverse_act = section.addAction("Reverse Active Cut", self.reverse_active_section)
        self.section_align_act = section.addAction("Align View to Active Section", self.align_view_to_section)
        section.addSeparator()
        section.addAction("Remove the section plane", self.clear_section)
        view.addSeparator()
        self.rail_labels_act = view.addAction("Tool names on the rail")
        self.rail_labels_act.setCheckable(True)
        self.rail_labels_act.setChecked(self.rail.labels())
        self.rail_labels_act.setToolTip("Show the name under each tool icon (off: icons only, a more compact rail)")
        self.rail_labels_act.toggled.connect(self.set_rail_labels)

    def set_rail_labels(self, on: bool):
        """Names under the tool icons, or icons only (the compact rail); remembered for the next start."""
        self.rail.set_labels(on)
        store.set_rail_labels(on)
        act = getattr(self, "rail_labels_act", None)
        if act is not None and act.isChecked() != bool(on):
            act.setChecked(bool(on))

    # ------------------------------------------------------------------ face styles
    def set_face_style(self, key):
        if key not in dict(FACE_STYLES):
            raise ValueError(f"Unknown face style {key!r}")
        self.face_style = key
        act = getattr(self, "face_style_actions", {}).get(key)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        self.render_model()
        self.render_outlines()
        self.statusBar().showMessage(f"Face style: {dict(FACE_STYLES)[key]}")

    def _style_colour(self, o):
        """The colour a surface is drawn in for the current face style (textured surfaces too, outside Textured)."""
        if self.face_style == "mono":
            return (1.0, 1.0, 1.0)
        if self.face_style == "hidden":
            return (1.0, 1.0, 1.0)
        if o.image is not None and o.uv is not None and (o.color is None or tuple(o.color) == (255, 255, 255)):
            img = np.asarray(o.image)[..., :3].reshape(-1, 3)
            return tuple(img.mean(axis=0) / 255.0)  # the picture's average colour
        return tuple(np.array(o.color if o.color is not None else (200, 200, 200)) / 255.0)

    def _style_actor(self, actor):
        if self.face_style == "wire":
            actor.GetProperty().SetOpacity(0.02)  # almost invisible, but clicks still find it
        elif self.face_style == "xray":
            actor.GetProperty().SetOpacity(0.45)

    def _edge_colour_hex(self, default):
        if self.face_style == "hidden":
            return "#000000"
        if self.face_style == "wire":
            return "#e6e8eb" if self.theme_name != "light" else "#000000"
        return default

    def _render_style_edges(self):
        """Model edges for Hidden line, Wireframe and X-ray, and with Back Edges on; those of drawn flat faces always
        (with Edges on), as a building's are."""
        self.plotter.remove_actor("style_edges", render=False)
        self._style_edges_presented = bool(self.is_presenting)
        polys = [mesh for _m, mesh in self._model_edges(self._style_edged)]
        if polys:
            edges = polys[0].merge(polys[1:]) if len(polys) > 1 else polys[0]
            colour = self._edge_colour_hex(self.view_style.outline)
            depth_order.line_on_face(self.plotter.add_mesh(edges, color=colour, line_width=1.5, pickable=False,
                                                           name="style_edges", reset_camera=False, lighting=False))

    def _style_edged(self, m) -> bool:
        """Are the edges of model *m* drawn now (by _render_style_edges)?"""
        if self._dashed_model(m):  # (ui/tag_dashes.py draws those)
            return False
        if self.face_style in EDGE_STYLES or self._back_edges_wanted():
            return True
        return self.show_outlines.isChecked() and not self.is_presenting and line_erase.is_drawn_face(m)

    def _model_edge_meshes(self) -> list:
        """The edges of every model shown: where its faces fold by more than the Soften angle."""
        return [mesh for _m, mesh in self._model_edges()]

    def _model_edges(self, wanted=None) -> list:
        """[(model, its edges)] of the models shown (those *wanted*(model) says yes to)."""
        from .. import design_materials as dm
        from .. import khubaib as kb

        hb, hm = self._hidden_now()
        polys = []
        outfit = self._outfit() if hasattr(self, "_outfit") else ""
        angle = float(getattr(self, "soften_angle", 30.0))  # Soften / Smooth: folds below it are not drawn
        for m in getattr(self.project, "models", []):
            if m.id in hm or m.id in self.hidden_models or (wanted is not None and not wanted(m)):
                continue
            worn = kb.worn(m, outfit)  # Khubaib's edges are his costume's
            key = (m.matrix.tobytes(), angle, worn)
            kept = self._edge_cache.get(m.id)  # one of each model: not also of every place where it was
            if kept is None or kept[0] != key:
                v, f = kb.view_mesh(m, worn) if worn else dm.bare_mesh(m)
                if not len(f):
                    continue
                mesh = pv.PolyData(v, np.column_stack([np.full(len(f), 3), f]).ravel())
                kept = self._edge_cache[m.id] = (key, mesh.extract_feature_edges(
                    feature_angle=angle, boundary_edges=True, non_manifold_edges=False, manifold_edges=False))
            polys.append((m, kept[1]))
        models = getattr(self.project, "models", [])
        if len(self._edge_cache) > len(models):  # some models are gone
            there = {m.id for m in models}
            self._edge_cache = {k: e for k, e in self._edge_cache.items() if k in there}
        return [(m, p) for m, p in polys if p.n_points]

    def _sketch_after_render(self):
        """render_model() calls this: edges for the face style, the section cut, text labels and the scene tabs."""
        if self._sketch_project is not self.project:  # another design: sync its saved section planes
            self._sketch_project = self.project
            self._selected_section_id = None
            self._circle_center = None
            self._last_drag = None
            self._text_callout_pending = None
            self._edge_cache = {}
            self._clear_section_actors()
        self._render_style_edges()
        self._render_back_edges()
        self.render_annotations(render=False)
        self._sync_section_from_project(render=False)
        if hasattr(self, "scenes_bar"):
            self._refresh_scenes_bar()
        if hasattr(self, "_ext_after_render"):  # dimensions, Check solid's red edges (ui/extension_tools.py)
            self._ext_after_render()

    # ------------------------------------------------------------------ section planes & live 3D poche cut fill
    def _clear_section_actors(self):
        names = set(getattr(self, "_section_actor_names", set())) | {
            "section_plane", "section_fill", "section_plane_labels", "section_plane_labels-labels"
        }
        for name in list(names):
            self.plotter.remove_actor(name, render=False)
        self._section_actor_names = set()

    def _current_section_plane(self) -> dict | None:
        """Selected section plane, else first active plane, else first plane, else None."""
        prj = getattr(self, "project", None)
        planes = getattr(prj, "section_planes", []) if prj is not None else []
        if not planes:
            return None
        sid = getattr(self, "_selected_section_id", None)
        if sid is not None:
            for sp in planes:
                if int(sp["id"]) == int(sid):
                    return sp
        for sp in planes:
            if sp.get("active", True):
                return sp
        return planes[0]

    def _sync_section_from_project(self, render: bool = True):
        """Synchronize window section state, clipping planes, live fill caps, gizmos, and tray UI from Project."""
        prj = getattr(self, "project", None)
        sp = self._current_section_plane()
        if sp is None:
            self.section = None
            self._selected_section_id = None
        else:
            self._selected_section_id = int(sp["id"])
            self.section = {
                "id": int(sp["id"]),
                "name": str(sp["name"]),
                "symbol": str(sp["symbol"]),
                "origin": np.asarray(sp["origin"], float),
                "normal": np.asarray(sp["normal"], float),
                "active": bool(sp.get("active", True)),
                "visible": bool(sp.get("visible", True)),
            }
        fill_act = getattr(self, "section_fill_act", None)
        if fill_act is not None and prj is not None:
            want = bool(getattr(prj, "section_fill_enabled", True))
            if fill_act.isChecked() != want:
                fill_act.blockSignals(True)
                fill_act.setChecked(want)
                fill_act.blockSignals(False)
        self._apply_section()
        self._draw_section_plane()
        if hasattr(self, "_refresh_section_tray"):
            self._refresh_section_tray()
        if render:
            self.plotter.render()

    def set_section(self, origin, normal, *, checkpoint: bool = False):
        """Backward-compatible single-section setter: updates the current plane or adds Section A."""
        n = np.asarray(normal, float)
        n = n / max(np.linalg.norm(n), 1e-12)
        o = np.asarray(origin, float)
        prj = getattr(self, "project", None)
        if prj is not None and hasattr(prj, "section_planes"):
            cur = self._current_section_plane()
            if cur is None:
                sp = prj.add_section_plane(o, n, active=True, visible=True, checkpoint=checkpoint)
            else:
                sp = prj.update_section_plane(cur["id"], origin=o, normal=n, active=True, checkpoint=checkpoint)
            self._selected_section_id = int(sp["id"])
        self._sync_section_from_project(render=True)

    def add_section_plane(
        self,
        origin,
        normal,
        name: str | None = None,
        symbol: str | None = None,
        *,
        active: bool = True,
        visible: bool = True,
    ) -> dict:
        """Add a named SketchUp section plane (one undo step) and render it with live cut fill."""
        sp = self.project.add_section_plane(origin, normal, name=name, symbol=symbol, active=active, visible=visible)
        self._selected_section_id = int(sp["id"])
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage(f"Added {sp['name']} [{sp['symbol']}] (Ctrl+Z to undo)")
        return sp

    def add_section_plane_dialog(self):
        """Prompt for a named section plane and orientation, placing it through the model center."""
        sym = self.project._next_section_symbol()
        default_name = f"Section {sym}"
        name, ok = QtWidgets.QInputDialog.getText(self, "Add Section Plane", "Section name:", text=default_name)
        if not ok:
            return None
        orient_choices = [
            "Front -> Back (+Y)",
            "Back -> Front (-Y)",
            "Left -> Right (+X)",
            "Right -> Left (-X)",
            "Horizontal Plan Cut (-Z)",
            "Horizontal Upward (+Z)",
        ]
        normals = [
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, 1.0),
        ]
        choice, ok2 = QtWidgets.QInputDialog.getItem(self, "Add Section Plane", "Cut direction:", orient_choices, 0, False)
        if not ok2:
            return None
        n = normals[orient_choices.index(choice)]
        bounds = np.asarray(self.plotter.bounds, float)
        if np.all(np.isfinite(bounds)) and np.linalg.norm(bounds[1::2] - bounds[0::2]) > 1e-6:
            origin = np.array([(bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5,
                               (bounds[4] + bounds[5]) * 0.5], float)
        else:
            origin = np.array([0.0, 0.0, 1.5], float)
        return self.add_section_plane(origin, n, name=name.strip() or default_name, symbol=sym)

    def set_section_plane_active(self, sid: int, active: bool):
        sp = self.project.set_section_plane_active(sid, active)
        self._selected_section_id = int(sp["id"])
        self._sync_section_from_project(render=True)
        state = "activated" if sp["active"] else "deactivated"
        self.statusBar().showMessage(f"{sp['name']} {state} (Ctrl+Z to undo)")

    def set_section_plane_visible(self, sid: int, visible: bool):
        sp = self.project.set_section_plane_visible(sid, visible)
        self._selected_section_id = int(sp["id"])
        self._sync_section_from_project(render=True)
        state = "shown" if sp["visible"] else "hidden"
        self.statusBar().showMessage(f"{sp['name']} plane {state} (Ctrl+Z to undo)")

    def reverse_section_plane(self, sid: int):
        sp = self.project.reverse_section_plane(sid)
        self._selected_section_id = int(sp["id"])
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage(f"Reversed {sp['name']} cut direction (Ctrl+Z to undo)")

    def reverse_active_section(self):
        sp = self._current_section_plane()
        if sp is None:
            self.statusBar().showMessage("No section plane to reverse")
            return False
        self.reverse_section_plane(sp["id"])
        return True

    def rename_section_plane(self, sid: int, name: str | None = None):
        sp = self.project.section_plane_by_id(sid)
        if sp is None:
            return False
        if name is None:
            text, ok = QtWidgets.QInputDialog.getText(self, "Rename Section Plane", "Name:", text=sp["name"])
            if not ok or not text.strip():
                return False
            name = text.strip()
        self.project.update_section_plane(sid, name=name)
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage(f"Renamed section plane to '{name}' (Ctrl+Z to undo)")
        return True

    def delete_section_plane(self, sid: int):
        sp = self.project.remove_section_plane(sid)
        if self._selected_section_id == int(sid):
            self._selected_section_id = None
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage(f"Deleted {sp['name']} (Ctrl+Z to undo)")

    def clear_section(self):
        self.project.clear_section_planes()
        self._selected_section_id = None
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage("Section plane removed")

    def set_section_fill_enabled(self, on: bool):
        self.project.set_section_fill(enabled=bool(on))
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage(f"Section cut fill {'on' if on else 'off'} (Ctrl+Z to undo)")

    def set_section_fill_color(self, color):
        self.project.set_section_fill(color=color)
        self._sync_section_from_project(render=True)
        self.statusBar().showMessage(f"Section fill color set to {self.project.section_fill_color} (Ctrl+Z to undo)")

    def pick_section_fill_color(self):
        from PySide6 import QtGui

        cur = QtGui.QColor(getattr(self.project, "section_fill_color", section_fill.DEFAULT_SECTION_FILL_COLOR))
        chosen = QtWidgets.QColorDialog.getColor(cur, self, "Section Fill Color")
        if chosen.isValid():
            self.set_section_fill_color(chosen.name())

    def align_view_to_section(self, sid: int | None = None) -> bool:
        """Align the 3D camera perpendicular to the section plane, looking straight into the cut face."""
        sp = self.project.section_plane_by_id(sid) if sid is not None else self._current_section_plane()
        if sp is None:
            self.statusBar().showMessage("No section plane to align view to")
            return False
        o = np.asarray(sp["origin"], float)
        n = section_fill.unit_normal(sp["normal"])
        bounds = np.asarray(self.plotter.bounds, float)
        if np.all(np.isfinite(bounds)):
            center = np.array([(bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5,
                               (bounds[4] + bounds[5]) * 0.5], float)
            span = max(8.0, float(np.linalg.norm(bounds[1::2] - bounds[0::2])))
            # Project scene center onto the section plane for clean framing
            focal = center - float((center - o) @ n) * n
        else:
            focal = o.copy()
            span = 20.0
        cam = self._main_camera() if hasattr(self, "_main_camera") else self.plotter.camera
        dist = max(span * 1.45, 10.0)
        pos = focal - n * dist  # sit on the cut-away (-normal) side looking along +normal into the kept model
        up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
        # Orthogonalize up against n
        up = up - float(up @ n) * n
        up = up / max(float(np.linalg.norm(up)), 1e-12)
        cam.SetPosition(*pos)
        cam.SetFocalPoint(*focal)
        cam.SetViewUp(*up)
        ren = self.main_view.renderer if hasattr(self, "main_view") else self.plotter.renderer
        ren.ResetCameraClippingRange()
        self.plotter.render()
        self.statusBar().showMessage(f"Aligned view to {sp['name']}")
        return True

    def _set_section_on(self, on):
        self.section_on = bool(on)
        self._apply_section()
        self.plotter.render()

    def _set_section_plane_shown(self, on):
        self.section_plane_shown = bool(on)
        self._draw_section_plane()
        self.plotter.render()

    def _section_frame_geometry(self, sp: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], float]:
        o = np.asarray(sp["origin"], float)
        n = section_fill.unit_normal(sp["normal"])
        bounds = np.asarray(self.plotter.bounds, float)
        if np.all(np.isfinite(bounds)):
            size = max(5.0, float(np.linalg.norm(bounds[1::2] - bounds[0::2])) * 0.35)
        else:
            size = 8.0
        u, v, n = section_fill.plane_basis(n)
        corners = [o + (su * u + sv * v) * size for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return o, n, u, v, corners, size

    def _section_plane_at(self, x, y, pixels: int = 12) -> int | None:
        """Return the section plane id whose visible frame border or symbol corner is under display point (x, y)."""
        if not getattr(self, "section_plane_shown", True):
            return None
        prj = getattr(self, "project", None)
        planes = getattr(prj, "section_planes", []) if prj is not None else []
        if not planes:
            return None
        from ..gui import _world_to_display

        ren = self._renderer_at(x, y)
        tol = float(pixels) * self.plotter.interactor.devicePixelRatioF()
        best = None
        for sp in planes:
            if not sp.get("visible", True):
                continue
            _o, _n, _u, _v, corners, _size = self._section_frame_geometry(sp)
            # Check border edges and corner symbol point
            edge_d = min(self._screen_gap(x, y, corners[k], corners[(k + 1) % 4], ren) for k in range(4))
            sx, sy = _world_to_display(self.plotter, corners[2], ren)
            sym_d = math.hypot(sx - x, sy - y)
            d = min(edge_d, sym_d)
            if d <= tol and (best is None or d < best[0]):
                best = (d, int(sp["id"]))
        return None if best is None else best[1]

    def _apply_section(self):
        """Cut every model surface, sticker, edge and point with all active section planes and render live fill caps."""
        prj = getattr(self, "project", None)
        active_planes = prj.active_section_planes() if (prj is not None and self.section_on) else []
        vtk_planes = []
        for sp in active_planes:
            p = vtk.vtkPlane()
            p.SetOrigin(*sp["origin"])
            p.SetNormal(*sp["normal"])
            vtk_planes.append(p)
        actors = [*self.model_actors, *self.sticker_actors.values(), self.points_actor, self.outline_actor,
                  self.highlight_actor, self.plotter.actors.get("style_edges"), self.plotter.actors.get("back_edges"),
                  self.plotter.actors.get("tag_dashes"), *self._roof_dot_actors()]
        for a in actors:
            if a is None:
                continue
            mapper = a.GetMapper()
            if mapper is None:
                continue
            mapper.RemoveAllClippingPlanes()
            for p in vtk_planes:
                mapper.AddClippingPlane(p)
        self._render_section_fills(active_planes, vtk_planes)

    def _render_section_fills(self, active_planes: list[dict], vtk_planes: list):
        """Slice closed solid buildings/walls/roofs against each active section plane and render solid poche caps."""
        # Remove previous fill & cut-edge actors
        for name in list(getattr(self, "_section_actor_names", set())):
            if name.startswith("section_cut_fill_") or name.startswith("section_cut_edge_"):
                self.plotter.remove_actor(name, render=False)
                self._section_actor_names.discard(name)
        prj = getattr(self, "project", None)
        if prj is None or not self.section_on or not getattr(prj, "section_fill_enabled", True) or not active_planes:
            return
        hidden_bids = set(getattr(self, "hidden_ids", ()))
        if hasattr(self, "_hidden_now"):
            hb, _hm = self._hidden_now()
            hidden_bids |= set(hb)
        fill_color = getattr(prj, "section_fill_color", section_fill.DEFAULT_SECTION_FILL_COLOR)

        for sp, my_vtk_plane in zip(active_planes, vtk_planes):
            verts, faces, loops_3d = section_fill.project_section_fill(
                prj, sp["origin"], sp["normal"], hidden_bids=hidden_bids
            )
            sid = int(sp["id"])
            if len(faces):
                fill_name = f"section_cut_fill_{sid}"
                poly = pv.PolyData(verts, np.column_stack([np.full(len(faces), 3), faces]).ravel())
                actor = self.plotter.add_mesh(
                    poly,
                    color=fill_color,
                    opacity=1.0,
                    pickable=False,
                    name=fill_name,
                    reset_camera=False,
                    lighting=False,
                    render=False,
                )
                self._section_actor_names.add(fill_name)
                # Clip this plane's fill cap by all OTHER active section planes (never by itself)
                mapper = actor.GetMapper() if actor is not None else None
                if mapper is not None:
                    for other in vtk_planes:
                        if other is not my_vtk_plane:
                            mapper.AddClippingPlane(other)
            if loops_3d:
                edge_name = f"section_cut_edge_{sid}"
                e_actor = self.plotter.add_mesh(
                    _lines(loops_3d),
                    color="#0f1318",
                    line_width=2.0,
                    pickable=False,
                    name=edge_name,
                    reset_camera=False,
                    lighting=False,
                    render=False,
                )
                self._section_actor_names.add(edge_name)
                e_mapper = e_actor.GetMapper() if e_actor is not None else None
                if e_mapper is not None:
                    for other in vtk_planes:
                        if other is not my_vtk_plane:
                            e_mapper.AddClippingPlane(other)

    def _draw_section_plane(self):
        """Render visible section plane frames, corner direction arrows, and symbol badges."""
        for name in list(getattr(self, "_section_actor_names", set())):
            if not (name.startswith("section_cut_fill_") or name.startswith("section_cut_edge_")):
                self.plotter.remove_actor(name, render=False)
                self._section_actor_names.discard(name)
        for legacy_name in ("section_plane", "section_fill", "section_plane_labels", "section_plane_labels-labels"):
            self.plotter.remove_actor(legacy_name, render=False)
        prj = getattr(self, "project", None)
        if prj is None or not self.section_plane_shown:
            return
        planes = [sp for sp in getattr(prj, "section_planes", []) if sp.get("visible", True)]
        if not planes:
            return
        label_pts, label_texts = [], []
        for idx, sp in enumerate(planes):
            sid = int(sp["id"])
            active = bool(sp.get("active", True))
            colour = SECTION_COLOUR if active else SECTION_INACTIVE_COLOUR
            opacity = 0.10 if active else 0.04
            line_w = 3.0 if active else 1.8
            _o, n, _u, _v, corners, size = self._section_frame_geometry(sp)
            arrow_len = max(0.6, size * 0.14)
            # Frame outline + 4 corner arrows pointing along +normal (into the kept side)
            segs = [np.vstack([*corners, corners[0]])]
            for c in corners:
                segs.append(np.vstack([c, c + n * arrow_len]))
            border_name = "section_plane" if idx == 0 else f"section_plane_{sid}"
            fill_name = "section_fill" if idx == 0 else f"section_fill_{sid}"
            self.plotter.add_mesh(
                _lines(segs),
                color=colour,
                line_width=line_w,
                pickable=False,
                name=border_name,
                reset_camera=False,
                lighting=False,
                render=False,
            )
            quad = pv.PolyData(np.array(corners), np.array([4, 0, 1, 2, 3]))
            self.plotter.add_mesh(
                quad,
                color=colour,
                opacity=opacity,
                pickable=False,
                name=fill_name,
                reset_camera=False,
                lighting=False,
                render=False,
            )
            self._section_actor_names.add(border_name)
            self._section_actor_names.add(fill_name)
            label_pts.append(corners[2])
            label_texts.append(f"[{sp['symbol']}] {sp['name']}")
        if label_pts:
            self.plotter.add_point_labels(
                np.array(label_pts, float),
                label_texts,
                name="section_plane_labels",
                font_size=12,
                text_color="white",
                shape_color=SECTION_COLOUR,
                shape_opacity=0.9,
                show_points=False,
                always_visible=True,
                reset_camera=False,
                render=False,
            )
            self._section_actor_names.add("section_plane_labels")
            self._section_actor_names.add("section_plane_labels-labels")

    def _begin_section_drag(self, x, y):
        hit = self._surface_hit(x, y)  # (position, normal turned towards the camera, two_sided)
        if hit is None:
            self._hint("Click a wall or roof to put the section plane there")
            return False
        pos, n, _two = hit
        inward = -np.asarray(n, float)
        start = np.asarray(pos, float) + inward * 0.3  # just inside: the wall is cut open straight away
        sp = self.project.add_section_plane(start, inward, active=True, visible=True, checkpoint=True)
        self._selected_section_id = int(sp["id"])
        self._drag = {"kind": "section", "sid": int(sp["id"]), "pos": np.asarray(pos, float), "dir": inward, "t": 0.3}
        self._sync_section_from_project(render=True)
        return True

    def _section_drag_to(self, x, y):
        d = self._drag
        o, ray = self._display_ray(x, y)
        t = line_ray_param(d["pos"], d["dir"], o, ray)
        step = self._snap_step()
        t = round(t / step) * step if step else t
        d["t"] = t
        sid = d.get("sid")
        if sid is not None and self.project.section_plane_by_id(sid) is not None:
            self.project.update_section_plane(sid, origin=d["pos"] + d["dir"] * t, normal=d["dir"], checkpoint=False)
            self._selected_section_id = int(sid)
            self._sync_section_from_project(render=True)
        else:
            self.set_section(d["pos"] + d["dir"] * t, d["dir"], checkpoint=False)
        self.statusBar().showMessage(f"Section {t:.2f} m in from the face")

    # ------------------------------------------------------------------ circle
    def _circle_click(self, x, y):
        p = self._ground_point(x, y)
        if p is None:
            return False
        base = None if self._circle_center is None else np.array([*self._circle_center, p[2]])
        return self._circle_xy(self._cad_xy(p[:2], base, (x, y))[0])

    def _circle_xy(self, xy):
        xy = np.asarray(xy, float)[:2]
        if self._circle_center is None:
            self._circle_center = xy
            self._hint("Click or type the radius (e.g. 6) · Esc cancels")
            return True
        self._ngon_aim(xy)
        return self._circle_radius(float(np.linalg.norm(xy - self._circle_center)))

    def _circle_radius(self, radius):
        if self._circle_center is None:
            return False
        if radius < 0.05:
            self._hint("The radius is too small: click further out or type it")
            return False
        poly = self._round_outline(self._circle_center, radius)
        self._circle_center = None
        self._cancel_drawing()
        return self._create_building(poly)

    def _sketch_mouse_move(self, x, y):
        """Live preview of the circle being drawn, ready shapes, leader callouts, or Line hover on faces."""
        self._last_mouse = (x, y)
        if self.click_mode == "text" and getattr(self, "_text_callout_pending", None) is not None:
            return self._text_callout_preview(x, y)
        if self.click_mode == "shape" and getattr(self, "_shape_key", None) is not None:
            return self._shape_preview(x, y)
        if (self.click_mode in ("line", "rect") and getattr(self, "_face_draw", None) is None
                and not getattr(self, "_draw_pts", None)):
            fd = self._face_under(x, y) if hasattr(self, "_face_under") else None
            if fd is not None:
                if self.click_mode == "line":
                    pt, _kind = self._line_point(fd, fd["pos"], None)
                    label = fd.get("snap_label")
                    if pt is not None and label in ("Intersection", "Guide Point", "Endpoint", "Midpoint", "On Edge", "On Guide"):
                        self._sketch_show_face_snap(fd, pt, label)
                        self._line_hover_shown = True
                        return
                elif (getattr(getattr(self, "project", None), "guides", None)
                      or getattr(getattr(self, "project", None), "guide_points", None)):
                    pt, label = self._face_rect_snap(fd, fd["pos"])
                    if label in ("Intersection", "Guide Point", "On Guide"):
                        self._sketch_show_face_snap(fd, pt, label)
                        self._line_hover_shown = True
                        return
            if getattr(self, "_line_hover_shown", False):
                self._line_hover_shown = False
                if hasattr(self, "_clear_preview"):
                    self._clear_preview()
        elif getattr(self, "_line_hover_shown", False):
            self._line_hover_shown = False
        if self.click_mode not in ROUND_MODES or self._circle_center is None:
            return
        p = self._ground_point(x, y)
        if p is None:
            return
        c = self._circle_center
        xy = self._cad_xy(p[:2], np.array([*c, p[2]]), (x, y))[0]
        r = float(np.linalg.norm(xy - c))
        if r < 0.05:
            return
        self._ngon_aim(xy)
        ring = np.asarray(self._round_outline(c, r).exterior.coords)
        z = self._ground_overlay_z(p[2], 0.002) if hasattr(self, "_ground_overlay_z") else p[2] + 0.002
        self._show_preview([np.column_stack([ring, np.full(len(ring), z)]), np.array([[*c, z], [*xy, z]])],
                           [[*(c + xy) / 2, z]], [f"r = {r:.2f} m"])

    # ------------------------------------------------------------------ Curve: bend a wall
    def _curve_drag_start(self, hit, b):
        """Curve tool pressed on building *b*: the wall nearest the press bends as the mouse goes out or in."""
        if b.solid is not None:
            self._hint("Curve bends the walls of plain blocks: this building has a shaped roof or edited faces")
            return None
        pos = np.asarray(hit["pos"], float)
        ring, edge = nearest_edge(b.polygon, pos[:2])
        p, q, n = edge_geometry(b.polygon, ring, edge)
        return {"kind": "curve", "ids": [b.id], "pos": pos, "dir": np.array([n[0], n[1], 0.0]), "ring": ring,
                "edge": edge, "chord": float(np.linalg.norm(q - p)), "t": 0.0}

    def _curve_drag_update(self, d, bulge) -> str:
        """Bend the wall *bulge* metres out (in, when negative) from where the drag started (raises if it cannot)."""
        self.project.curve_wall(d["ids"][0], d["ring"], d["edge"], bulge, per_turn=self.circle_sides.value(),
                                checkpoint=False, base=d["base"])
        d["t"] = bulge
        if abs(bulge) < 1e-6:
            return "Drag out or in to bend the wall"
        radius = (d["chord"] ** 2 / 4.0 + bulge * bulge) / (2.0 * abs(bulge))
        return (f"Wall bent {'out' if bulge > 0 else 'in'} {abs(bulge):.2f} m (radius {radius:.2f} m) · type a number "
                "to make it exact")

    # ------------------------------------------------------------------ Polygon: curved sides (A), straight (L)
    def _poly_side(self, xy):
        """What a side from the last corner to *xy* adds: *xy* alone, or an arc ending there while A is on, carrying
        on smoothly from the side before. (points, the direction it arrives in, the arc's radius or None)"""
        xy = np.asarray(xy, float)[:2]
        last = np.asarray(self._draw_pts[-1], float)
        chord = xy - last
        if not getattr(self, "_poly_arc", False):
            length = float(np.linalg.norm(chord))
            return xy[None, :], (chord / length if length > 1e-12 else None), None
        t = getattr(self, "_poly_tangent", None)
        if t is None:  # the first side has nothing to carry on from: a half circle, bulging to its right
            t = np.array([chord[1], -chord[0]])
        pts, out_t, radius = tangent_arc(last, t, xy, self.circle_sides.value())
        return pts, out_t, (None if math.isinf(radius) else radius)

    def _poly_point(self, xy):
        """A corner of the Polygon tool, clicked or typed: the side to it is straight, or curved after A."""
        xy = np.asarray(xy, float)[:2]
        pts = self._draw_pts
        arc = getattr(self, "_poly_arc", False)
        if (pts and np.linalg.norm(xy - pts[0]) <= max(0.3, self._snap_step())
                and (len(pts) >= 3 or (arc and len(pts) >= 2))):
            return self.finish_polygon()
        if pts and np.linalg.norm(xy - pts[-1]) < 1e-6:
            return False
        if not pts:
            pts.append(xy)
        else:
            new, t, _r = self._poly_side(xy)
            pts.extend(np.asarray(v, float) for v in new)
            if t is not None:
                self._poly_tangent = t
            if self._poly_meets_face():  # it closed against a drawn face, or cut one in two (ui/plane_draw.py)
                return True
        self._poly_hint()
        return True

    def _poly_hint(self):
        if getattr(self, "_poly_arc", False):
            self._hint("Curved side: click or type where it ends (it carries on from the last side) · L straight "
                       "sides · Enter or the first corner finishes · Esc cancels")
        else:
            self._hint("Click or type the next corner (e.g. @6<90) · A makes the next side curved · Enter or the "
                       "first corner finishes · Esc cancels")

    def _poly_ring(self) -> list:
        """The Polygon's corners so far; while A is on, the closing side back to the first corner is curved too."""
        pts = list(self._draw_pts)
        if getattr(self, "_poly_arc", False) and len(pts) >= 2:
            new, _t, _r = self._poly_side(pts[0])
            pts.extend(np.asarray(v, float) for v in new[:-1])  # its last point is the first corner again
        return pts

    def _poly_can_close(self) -> bool:
        """True while the active Polygon has enough corners to close back onto its starting point."""
        if getattr(self, "click_mode", None) != "poly" or getattr(self, "command_running", False):
            return False
        pts = getattr(self, "_draw_pts", None) or ()
        arc = getattr(self, "_poly_arc", False)
        return len(pts) >= 3 or (arc and len(pts) >= 2)

    def _poly_screen_dpr(self) -> float:
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is None:
            return 1.0
        try:
            return max(1.0, float(interactor.devicePixelRatioF() or 1.0))
        except Exception:
            return 1.0

    def _poly_close_hit(self, xy, screen=None) -> np.ndarray | None:
        """Return the Polygon starting corner when the cursor is magnetically close enough to close the loop.

        Uses screen-space pixel distance when the VTK camera projector matches the active raycast so low-oblique
        camera angles and zoomed-out GeoTIFF views close smoothly without vertical foreshortening issues, and falls
        back to world-space tolerance when no screen projection is available.
        """
        if not self._poly_can_close():
            return None
        pts = self._draw_pts
        first = np.asarray(pts[0], float)[:2]
        last = np.asarray(pts[-1], float)[:2]
        cur = np.asarray(xy, float)[:2]
        edge_world = float(np.linalg.norm(first - last))
        if edge_world <= 1e-6:
            return None
        dist_world = float(np.linalg.norm(cur - first))
        dist_last = float(np.linalg.norm(cur - last))
        if dist_world <= 1e-6:
            return first.copy()

        if screen is not None and hasattr(self, "_pp_make_projector"):
            ren = self._renderer_at(*screen) if hasattr(self, "_renderer_at") else getattr(getattr(self, "plotter", None), "renderer", None)
            proj = self._pp_make_projector(ren)
            if proj is not None:
                dpr = self._poly_screen_dpr()
                z_surf = self._ground_surface_z() if hasattr(self, "_ground_surface_z") else float(self.project.ground_z())
                z_vis = self._ground_overlay_z(z_surf, 0.002) if hasattr(self, "_ground_overlay_z") else z_surf + 0.002
                world_pts = np.array(
                    [
                        [cur[0], cur[1], z_surf],
                        [first[0], first[1], z_surf],
                        [first[0], first[1], z_vis],
                        [last[0], last[1], z_vis],
                    ],
                    dtype=np.float64,
                )
                sxy, front = proj(world_pts)
                scr = np.asarray(screen, float)[:2]
                if (len(front) == 4 and np.all(front[:3]) and np.all(np.isfinite(sxy[:3]))
                        and float(np.linalg.norm(sxy[0] - scr)) <= 4.0 * dpr):
                    d_px = min(float(np.linalg.norm(scr - sxy[1])), float(np.linalg.norm(scr - sxy[2])))
                    if bool(front[3]) and np.all(np.isfinite(sxy[3])):
                        edge_px = float(np.linalg.norm(sxy[2] - sxy[3]))
                        d_last_px = float(np.linalg.norm(scr - sxy[3]))
                    else:
                        edge_px = 1e6
                        d_last_px = 1e6
                    max_px = min(16.0 * dpr, max(4.0 * dpr, 0.45 * edge_px))
                    if d_px <= max_px and d_px < d_last_px and dist_last > 1e-6:
                        return first.copy()
                    return None

        if screen is not None and hasattr(self, "_pick_tolerance"):
            tol = max(0.3, self._snap_step(), self._pick_tolerance(screen, 14))
        else:
            tol = max(0.3, self._snap_step())
        max_world = min(tol, 0.45 * edge_world)
        if dist_world <= max_world and dist_world < dist_last:
            return first.copy()
        return None

    def _poly_start_marker_radius(self, first, z: float, screen=None) -> float:
        """World radius (~8 px) for the persistent Polygon start-point target ring at *first*."""
        ren = None
        if screen is not None and hasattr(self, "_renderer_at"):
            ren = self._renderer_at(*screen)
        if ren is None:
            ren = getattr(getattr(self, "plotter", None), "renderer", None)
        proj = self._pp_make_projector(ren) if hasattr(self, "_pp_make_projector") else None
        if proj is not None:
            dpr = self._poly_screen_dpr()
            probe = np.array(
                [
                    [first[0], first[1], z],
                    [first[0] + 1.0, first[1], z],
                    [first[0], first[1] + 1.0, z],
                ],
                dtype=np.float64,
            )
            sxy, front = proj(probe)
            if len(front) == 3 and np.all(front) and np.all(np.isfinite(sxy)):
                px_per_m = max(
                    float(np.linalg.norm(sxy[1] - sxy[0])),
                    float(np.linalg.norm(sxy[2] - sxy[0])),
                )
                if px_per_m > 1e-3:
                    return float(np.clip((8.0 * dpr) / px_per_m, 0.06, 2.5))
        if screen is not None and hasattr(self, "_pick_tolerance"):
            return float(np.clip(self._pick_tolerance(screen, 8), 0.08, 2.5))
        return 0.25

    def _update_poly_start_marker(self, z: float, closing: bool = False, screen=None) -> None:
        """Show a persistent green anchor ring on the first Polygon corner (highlighted when closing)."""
        pts = getattr(self, "_draw_pts", None)
        if not pts:
            self._clear_poly_start_marker()
            return
        first = np.asarray(pts[0], float)[:2]
        r = self._poly_start_marker_radius(first, z, screen)
        r_q = round(r, 2)
        key = (round(float(first[0]), 4), round(float(first[1]), 4), round(float(z), 4), bool(closing), r_q)
        if key == getattr(self, "_poly_start_marker_key", None) and "poly_start_marker" in self.plotter.actors:
            return
        self._poly_start_marker_key = key
        from .cadtools import _lines

        rad = r * (1.35 if closing else 1.0)
        t = np.linspace(0.0, 2.0 * np.pi, 25)
        zm = float(z) + 0.001
        ring = np.column_stack([first[0] + rad * np.cos(t), first[1] + rad * np.sin(t), np.full(len(t), zm)])
        dr = rad * (0.55 if closing else 0.42)
        diamond = np.array(
            [
                [first[0] + dr, first[1], zm],
                [first[0], first[1] + dr, zm],
                [first[0] - dr, first[1], zm],
                [first[0], first[1] - dr, zm],
                [first[0] + dr, first[1], zm],
            ],
            dtype=float,
        )
        segs = [ring, diamond]
        if closing:
            rad2 = rad * 1.35
            outer = np.column_stack([first[0] + rad2 * np.cos(t), first[1] + rad2 * np.sin(t), np.full(len(t), zm)])
            segs.append(outer)
        actor = self.plotter.add_mesh(
            _lines(segs),
            color="#22c55e",
            line_width=3.5 if closing else 2.5,
            pickable=False,
            name="poly_start_marker",
            reset_camera=False,
            lighting=False,
            render=False,
        )
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)

    def _clear_poly_start_marker(self) -> None:
        self._poly_start_marker_key = None
        if "poly_start_marker" in self.plotter.actors:
            self.plotter.remove_actor("poly_start_marker", render=False)

    def _poly_preview(self, cur, z, screen=None):
        self._update_poly_start_marker(z, closing=bool(getattr(self, "_poly_closing", False)), screen=screen)
        new, _t, radius = self._poly_side(cur)
        pts = np.vstack([*self._draw_pts, *new])
        pts3 = np.column_stack([pts, np.full(len(pts), z)])
        cur_xy = np.asarray(cur, float)[:2]
        start_xy = np.asarray(self._draw_pts[-1], float)[:2]
        mid = (start_xy + cur_xy) * 0.5
        if radius is not None:
            self._preview_alignment = None
            self._show_preview([pts3], [[float(mid[0]), float(mid[1]), z]], [f"r = {radius:.2f} m"])
            return

        axes_angle = self._infer_axes_angle() if hasattr(self, "_infer_axes_angle") else 0.0
        infer_res = getattr(self, "_infer_result", None)
        axis_hit = getattr(self, "_axis_hit", None)
        infer_kind = None
        if infer_res is not None:
            if infer_res.kind in ("axis_x", "axis_y", "axis_z", "parallel", "perpendicular", "perp"):
                infer_kind = infer_res.kind
            elif getattr(infer_res, "guides", ()):
                for g in infer_res.guides:
                    if g.kind in ("axis_x", "axis_y", "axis_z", "parallel", "perpendicular", "perp"):
                        if float(np.hypot(g.start[0] - start_xy[0], g.start[1] - start_xy[1])) < 1e-3:
                            infer_kind = g.kind
                            break
        if infer_kind is None and axis_hit in ("x", "y", "z"):
            infer_kind = f"axis_{axis_hit}"

        ref_dirs = []
        if len(self._draw_pts) >= 2:
            for p_a, p_b in zip(self._draw_pts, self._draw_pts[1:]):
                ref_dirs.append(np.asarray(p_b, float)[:2] - np.asarray(p_a, float)[:2])
        if infer_res is not None and getattr(infer_res, "ref_edge", None) is not None:
            re_seg = infer_res.ref_edge
            if len(re_seg) >= 4:
                ref_dirs.append(np.array([re_seg[2] - re_seg[0], re_seg[3] - re_seg[1]], float))

        align = classify_line_alignment(
            start_xy,
            cur_xy,
            axes_angle=axes_angle,
            infer_kind=infer_kind,
            ref_dirs=ref_dirs or None,
        )
        self._preview_alignment = align
        length = float(np.linalg.norm(cur_xy - start_xy))
        label = f"{length:.2f} m · {align.label}" if align.aligned and align.label else f"{length:.2f} m"
        if len(self._draw_pts) == 1:
            self._show_preview(
                [pts3],
                [[float(mid[0]), float(mid[1]), z]],
                [label],
                color=align.color,
                label_color=align.badge_color,
            )
        else:
            self._show_preview(
                [pts3],
                [[float(mid[0]), float(mid[1]), z]],
                [label],
                color="#00e5ff",
                label_color=align.badge_color,
                active_line=[np.vstack([pts3[-2], pts3[-1]])],
                active_color=align.color,
            )

    def _poly_key(self, mode) -> bool:
        """A (Curve) or L (Line; Shift+L Polygon) while a Polygon is being drawn: the next side curved, or straight
        again, instead of changing tools. A pressed again also goes back to straight sides."""
        if self.click_mode != "poly" or not self._draw_pts or mode not in ("curve", "poly", "line"):
            return False
        self._poly_arc = mode == "curve" and not getattr(self, "_poly_arc", False)
        self.tool_actions["poly"].setChecked(True)
        for key, btn in getattr(self, "mode_buttons", {}).items():
            btn.setChecked(key == "poly")
        self._poly_hint()
        if getattr(self, "_last_mouse", None) is not None:
            self._update_preview(*self._last_mouse)
        return True

    # ------------------------------------------------------------------ Shapes: ready shapes to drop in
    def start_shape(self, key):
        """A tile of the Shapes panel was clicked: the shape follows the mouse until a click on the ground drops it."""
        if self.is_presenting or key not in SHAPE_NAMES:
            return False
        self.set_mode("shape")
        self._shape_key = key
        self._shape_hint()
        return True

    def _shape_hint(self):
        size, turn = self.shapes_panel.size_turn()
        turned = f", turned {turn:g}°" if turn else ""
        self._hint(f"Click the ground to place the {SHAPE_NAMES[self._shape_key].lower()} ({size:g} m across{turned})"
                   " · Ctrl+click places more · Esc cancels")

    def _shape_settings_changed(self, *_):
        """Size, Turn or Height changed in the Shapes panel while a shape is being placed: the hint and the ghost
        follow at once."""
        if self.click_mode == "shape" and getattr(self, "_shape_key", None) is not None:
            self._shape_hint()
            if getattr(self, "_last_mouse", None) is not None:
                self._shape_preview(*self._last_mouse)

    def _shape_poly(self, xy):
        size, turn = self.shapes_panel.size_turn()
        return preset_shape(self._shape_key, size, turn, xy, self.circle_sides.value())

    def _shape_click(self, x, y, ctrl=False):
        p = self._ground_point(x, y)
        if p is None or getattr(self, "_shape_key", None) is None:
            return False
        return self.place_shape(self._cad_xy(p[:2], None, (x, y))[0], keep=ctrl)

    def place_shape(self, xy, key=None, keep=False):
        """Put the chosen ready shape on the ground, centred on plan point *xy*: a building of the panel's height.
        *keep*: stay ready to place another (Ctrl+click); otherwise back to Select with the new building selected."""
        if key is not None:
            self._shape_key = key
        key = getattr(self, "_shape_key", None)
        if key is None:
            return False
        if not self.new_h.value():  # a flat face (ui/plane_draw.py)
            poly = self._shape_poly(np.asarray(xy, float)[:2])
            if not keep:
                self.set_mode("select")
                self._shape_key = None
            return self._flat_face(poly)
        poly = self._shape_poly(np.asarray(xy, float)[:2])
        h = float(self.new_h.value())
        cand = overlap.collider_from_polygon(poly, 0.0, h, name=SHAPE_NAMES[key])
        ok, z0, ref = overlap.resolve_placement(cand, self._overlap_colliders(), allow_stack=True)
        if not ok:
            self._overlap_notify_blocked(ref)
            return False
        try:
            b = self.project.add_building(poly, h, base_z=z0)
        except ValueError as e:
            self._hint(str(e))
            return False
        if not keep:
            self.set_mode("select")
            self._shape_key = None
        self._after_model_change(select=[b.id])
        prefix = f"{overlap.stacked_msg(ref)} · " if ref is not None else ""
        self._hint(f"{prefix}{SHAPE_NAMES[key]} added as building #{b.id} ({b.polygon.area:,.1f} m²) · Scale (S) resizes, "
                   "Move (M) moves, Push/Pull (P) the roof for the height, Curve (A) bends a wall")
        if hasattr(self, "_pet_react"):
            self._pet_react("build")
        return True

    def _drop_shape_at(self, pos, key):
        """A Shapes tile dropped on the 3D view (*pos* in window coordinates): the shape stands where it landed."""
        widget = self.plotter.interactor
        local = widget.mapFrom(self, pos)
        if not widget.rect().contains(local) or key not in SHAPE_NAMES:
            return False
        s = widget.devicePixelRatioF()
        x, y = local.x() * s, (widget.height() - 1 - local.y()) * s
        p = self._ground_point(x, y)
        if p is None:
            self._hint("Drop the shape on the ground")
            return False
        self._shape_key = key
        return self.place_shape(self._cad_xy(p[:2], None, (x, y))[0])

    def _shape_preview(self, x, y):
        p = self._ground_point(x, y)
        if p is None:
            return
        xy = self._cad_xy(p[:2], None, (x, y))[0]
        poly = self._shape_poly(xy)
        z0 = self._ground_overlay_z(p[2], 0.002) if hasattr(self, "_ground_overlay_z") else p[2] + 0.002
        z1 = p[2] + float(self.new_h.value())
        lines = []
        for r in [poly.exterior, *poly.interiors]:
            c = np.asarray(r.coords)[:, :2]
            lines += [np.column_stack([c, np.full(len(c), z0)]), np.column_stack([c, np.full(len(c), z1)])]
        ring = np.asarray(poly.exterior.coords)[:, :2]  # corner lines, so the ghost reads as a block
        corners = list(np.flatnonzero(hard_corners(ring, float(getattr(self, "soften_angle", 20.0)))))
        if len(corners) < 2:  # all curve (a circle, an oval): its left and right sides
            corners = [int(np.argmin(ring[:-1, 0])), int(np.argmax(ring[:-1, 0]))]
        lines += [np.array([[*ring[k], z0], [*ring[k], z1]]) for k in corners]
        size, _turn = self.shapes_panel.size_turn()
        self._show_preview(lines, [[*xy, z1]], [f"{SHAPE_NAMES[self._shape_key]} · {size:g} m"])

    # ------------------------------------------------------------------ axis inference guide
    def _clear_axis_guide(self) -> bool:
        """Remove the red/green axis inference guide and its label actor."""
        had = getattr(self, "_axis_key", None) is not None
        self._axis_key = None
        actors = getattr(getattr(self, "plotter", None), "actors", {})
        removed = False
        for name in ("axis_guide", "axis_label", "axis_label-labels"):
            if name in actors:
                self.plotter.remove_actor(name, render=False)
                removed = True
        return had or removed

    def _show_axis_guide(self, base, xy, z):
        """A red or green guide line while the cursor is locked to the X or Y axis, like SketchUp's inference."""
        axis = getattr(self, "_axis_hit", None) if base is not None else None
        key = None if axis is None else (axis, round(float(xy[0]), 3), round(float(xy[1]), 3))
        if key == self._axis_key:
            return False
        self._axis_key = key
        for name in ("axis_guide", "axis_label", "axis_label-labels"):
            self.plotter.remove_actor(name, render=False)
        if axis is None:
            return True
        b = np.asarray(base, float)[:2]
        d = np.asarray(xy, float) - b
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return True
        far = b + d / length * (length * 1.3 + 2.0)
        gz = self._ground_overlay_z(z, 0.002) if hasattr(self, "_ground_overlay_z") else z + 0.002
        dashes = []
        for t in np.arange(0.0, 1.0, 0.04):
            a0, a1 = b + (far - b) * t, b + (far - b) * min(1.0, t + 0.025)
            dashes.append(np.array([[*a0, gz], [*a1, gz]]))
        actor = self.plotter.add_mesh(_lines(dashes), color=AXIS_COLOURS[axis], line_width=2, pickable=False,
                                      name="axis_guide", reset_camera=False, lighting=False, render=False)
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        self.plotter.add_point_labels(np.array([[*xy, gz]]), [AXIS_NAMES[axis]], name="axis_label",
                                      font_size=11, text_color="white", shape_color=AXIS_COLOURS[axis],
                                      shape_opacity=0.9, show_points=False, always_visible=True,
                                      reset_camera=False, render=False)
        return True

    # ------------------------------------------------------------------ eraser and text
    def _sketch_click(self, mode, x, y, ctrl=False, shift=None):
        if mode in ROUND_MODES:
            return self._circle_click(x, y)
        if mode == "eraser":
            shift_on = (self._shift_held() if hasattr(self, "_shift_held")
                        else bool(self.plotter.iren.interactor.GetShiftKey())) if shift is None else bool(shift)
            if hasattr(self, "_soften_click") and self._soften_click(x, y, ctrl, shift_on):
                return True  # Ctrl softens; Ctrl+Shift or Alt unsoftens a line (ui/su_keys.py)
            if shift_on:  # SketchUp: Shift hides edge or object (never falls through to erase)
                if hasattr(self, "_su_hide_edge_click") and self._su_hide_edge_click(x, y):
                    return True
                if self._hide_at(x, y):
                    return True
                self._hint("Shift+click an edge, building, or model to hide it")
                return False
            return self._erase_at(x, y)
        if mode == "text":
            return self._text_at(x, y)
        if mode == "shape":
            return self._shape_click(x, y, ctrl)
        return False

    def _annotation_at(self, x, y, pixels=16):
        from ..gui import _world_to_display

        best = None
        for i, a in enumerate(self.project.annotations):
            sx, sy = _world_to_display(self.plotter, a["point"], self._renderer_at(x, y))
            d = math.hypot(sx - x, sy - y)
            if d <= pixels * self.plotter.interactor.devicePixelRatioF() and (best is None or d < best[0]):
                best = (d, i)
        return None if best is None else best[1]

    def _coplanar_edge_at(self, x, y, px_tol: float = 10.0, hit=None):
        """Return ``(bid, a3, b3, roof_part)`` when display point *(x, y)* lies within *px_tol* pixels of a
        visible front-facing interior coplanar split edge on the building under the cursor, else ``None``."""
        from ..gui import _world_to_display

        if hasattr(self, "_in_plan") and self._in_plan(x, y):
            return None
        if hit is None:
            hit = self._model_hit(x, y)
        if hit is None or hit.get("bid") is None:
            return None
        bid = int(hit["bid"])
        hb = self._hidden_now()[0] if hasattr(self, "_hidden_now") else set(getattr(self, "hidden_ids", ()))
        if bid in hb:
            return None
        b = self.project.building(bid)
        if b is None:
            return None
        roof_part = bool(hit.get("roof"))
        s = (b.roof.solid if b.roof is not None else None) if roof_part else b.solid
        if s is None:
            return None
        edges = s.coplanar_split_edges()
        if not edges:
            return None
        ren = self._renderer_at(x, y)
        cam = ren.GetActiveCamera()
        parallel = bool(cam.GetParallelProjection())
        cam_pos = np.asarray(cam.GetPosition(), float)
        ahead = np.asarray(cam.GetDirectionOfProjection(), float)
        tol = float(px_tol) * self.plotter.interactor.devicePixelRatioF()
        m = np.array([float(x), float(y)], float)
        hit_pos = None if hit.get("pos") is None else np.asarray(hit["pos"], float)[:3]
        normals = s.normals()
        best = None
        for u, v, f, _g in edges:
            pa = s.vertices[u]
            pb = s.vertices[v]
            sa = np.asarray(_world_to_display(self.plotter, pa, ren), float)
            sb = np.asarray(_world_to_display(self.plotter, pb, ren), float)
            seg = sb - sa
            seg2 = float(seg @ seg)
            t = 0.0 if seg2 < 1e-12 else float(np.clip(float((m - sa) @ seg) / seg2, 0.0, 1.0))
            px = float(np.linalg.norm(m - (sa + t * seg)))
            if px > tol:
                continue
            q3 = pa + t * (pb - pa)
            n = normals[f]
            if parallel:
                if float(np.dot(n, -ahead)) <= 1e-3:
                    continue
            else:
                if float(np.dot(n, cam_pos - q3)) <= 1e-3:
                    continue
                if float(np.dot(q3 - cam_pos, ahead)) <= 0.0:
                    continue
            if hit_pos is not None and float(np.dot(q3 - hit_pos, ahead)) > 0.25:
                continue  # occluded behind the picked surface
            if best is None or px < best[0]:
                best = (px, bid, pa.copy(), pb.copy(), roof_part)
        return None if best is None else best[1:]

    def _begin_eraser_drag(self, x, y) -> bool:
        """Left press in Eraser: a click erases what is under it, a drag sweeps across guidelines, guide points, labels,
        interior coplanar split edges and the edges of things to erase every one it touches."""
        if self.click_mode != "eraser" or getattr(self, "is_presenting", False):
            return False
        self._drag = {"kind": "eraser", "press": (float(x), float(y)), "last": (float(x), float(y)),
                      "moved": False, "erased": 0, "erased_edge": False}
        self._er_sweep_start(self._drag, *self._er_keys_now())  # Ctrl softens, Shift hides (ui/erase_edges.py)
        return True

    def _eraser_drag_to(self, x, y):
        d = self._drag
        x, y = float(x), float(y)
        px, py = d["press"]
        first_move = False
        if not d["moved"]:
            if abs(x - px) + abs(y - py) <= 4:
                return
            d["moved"] = True
            first_move = True
        lx, ly = d["last"]
        dist = math.hypot(x - lx, y - ly)
        steps = max(1, min(64, int(math.ceil(dist / 4.0))))
        for k in range(0 if first_move else 1, steps + 1):
            sx = lx + (x - lx) * (k / steps)
            sy = ly + (y - ly) * (k / steps)
            if d["sweep"] is not None:
                self._er_sweep_at(d, sx, sy)
                continue
            for _ in range(8):  # several guides may cross at the same pixel
                if not (hasattr(self, "erase_label_at") and self.erase_label_at(sx, sy)):
                    break
                d["erased"] += 1
            edge = self._coplanar_edge_at(sx, sy)
            if edge is not None:
                bid, a3, b3, roof_part = edge
                if self.project.erase_face_edge(bid, a3, b3, roof_part=roof_part):
                    d["erased"] += 1
                    d["erased_edge"] = True
                    self._after_model_change()
            self._er_sweep_at(d, sx, sy)  # dimensions, stickers and things whose edge is crossed (ui/erase_edges.py)
        d["last"] = (x, y)

    def _end_eraser_drag(self, d):
        if not d["moved"]:
            x, y = d["press"]
            ctrl = bool(self.plotter.iren.interactor.GetControlKey())
            QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))
            return
        if self._er_sweep_end(d):
            return
        if d["erased"] > 1:
            self.statusBar().showMessage(f"{d['erased']} item(s) erased (Ctrl+Z to undo)")
        elif d.get("erased_edge") or d.get("erased_line"):
            self.statusBar().showMessage("Erased face edge and healed surface (Ctrl+Z to undo)")

    def _erase_at(self, x, y):
        if hasattr(self, "erase_label_at") and self.erase_label_at(x, y):  # a label drawn on top (ui/labelpick.py)
            return True
        st = self._sticker_at(x, y)
        if st is not None:
            self._select_sticker(st)
            self.delete_sticker()
            return True
        if hasattr(self, "_ext_erase_at") and self._ext_erase_at(x, y):  # a dimension (ui/extension_tools.py)
            return True
        i = self._annotation_at(x, y)
        if i is not None:
            text = self.project.annotations[i]["text"]
            self.project.remove_annotation(i)
            self.render_annotations()
            self.statusBar().showMessage(f"Text '{text}' erased (Ctrl+Z to undo)")
            return True
        if hasattr(self, "_room_erase_click") and self._room_erase_click(x, y):  # a room (ui/roomtool.py)
            return True
        hit = self._model_hit(x, y)
        if hit is not None and hit.get("bid") is not None:
            iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
            mod_held = bool(iren is not None and iren.GetControlKey()) or (
                hasattr(self, "_su_alt_held") and self._su_alt_held()
            )
            if not mod_held:
                edge = self._coplanar_edge_at(x, y, hit=hit)
                if edge is not None:
                    bid, a3, b3, roof_part = edge
                    if self.project.erase_face_edge(bid, a3, b3, roof_part=roof_part):
                        self._after_model_change()
                        self.statusBar().showMessage("Erased face edge and healed surface (Ctrl+Z to undo)")
                        return True
        return self._er_click(x, y, hit)  # on an edge of a thing: it goes; on a face: nothing (ui/erase_edges.py)

    def _text_callout_endpoint_at(self, x, y, anchor) -> np.ndarray:
        """Project screen (x, y) onto a camera-facing plane through *anchor* to place the leader endpoint."""
        anc = np.asarray(anchor, float)[:3]
        o, ray = self._display_ray(x, y)
        ren = self._renderer_at(x, y)
        cam = ren.GetActiveCamera()
        view_n = np.asarray(cam.GetDirectionOfProjection(), float)
        vn = float(np.linalg.norm(view_n))
        view_n = view_n / vn if vn > 1e-9 else np.array([0.0, 0.0, -1.0])
        denom = float(ray @ view_n)
        if abs(denom) < 1e-6:
            return section_fill.default_leader_end(anc)
        t = float(((anc - o) @ view_n) / denom)
        if t <= 0.0:
            return section_fill.default_leader_end(anc)
        return o + ray * t

    def _text_callout_preview(self, x, y):
        pending = getattr(self, "_text_callout_pending", None)
        if pending is None:
            return
        anc = np.asarray(pending["anchor"], float)
        end = self._text_callout_endpoint_at(x, y, anc)
        if float(np.linalg.norm(end - anc)) < 0.15:
            end = np.asarray(pending["default_end"], float)
        self._show_preview([np.vstack([anc, end])], [end], [pending["auto_text"]])

    def _text_callout_commit(self, leader_end=None) -> bool:
        """Finish a pending 2-click Text Callout placement (with optional text confirmation dialog)."""
        pending = getattr(self, "_text_callout_pending", None)
        if pending is None:
            return False
        self._text_callout_pending = None
        for name in ("preview", "preview_label"):
            self.plotter.remove_actor(name, render=False)
        anc = np.asarray(pending["anchor"], float)
        end = np.asarray(pending["default_end"] if leader_end is None else leader_end, float)
        if float(np.linalg.norm(end - anc)) < 0.15:
            end = np.asarray(pending["default_end"], float)
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Text Callout", "Text:", text=pending["auto_text"]
        )
        if not ok or not text.strip():
            self.plotter.render()
            return False
        self.add_text_callout(
            text,
            anc,
            end,
            auto_kind=pending["auto_kind"],
            owner=pending.get("owner"),
        )
        return True

    def _text_at(self, x, y):
        # Click 2 of a 2-click leader-arrow callout
        if getattr(self, "_text_callout_pending", None) is not None:
            anc = np.asarray(self._text_callout_pending["anchor"], float)
            end = self._text_callout_endpoint_at(x, y, anc)
            return self._text_callout_commit(end)

        mhit = self._model_hit(x, y) if hasattr(self, "_model_hit") else None
        hit = self._pick(x, y, self.model_actors)
        mesh_p = mhit["pos"] if mhit is not None else (hit[2] if hit is not None else None)
        point = mesh_p if mesh_p is not None else self._ground_point(x, y)
        pp = None
        if getattr(self, "osnap_on", True) and hasattr(self, "pinpoint_pick_3d"):
            pp = self.pinpoint_pick_3d(x, y, hit=mesh_p, allow_face=True, show=False)
            if pp is not None:
                point = pp.point
        if point is None:
            return False

        # SketchUp Text Callout auto-measurement on building geometry (vertex -> coords, edge -> length, face -> area)
        bid = mhit.get("bid") if isinstance(mhit, dict) else None
        normal = mhit.get("normal") if isinstance(mhit, dict) else None
        on_geom = (bid is not None) or (pp is not None and pp.kind in ("endpoint", "midpoint", "on_edge", "on_face"))
        if on_geom:
            info = section_fill.inspect_callout_target(
                self.project,
                point,
                bid=bid,
                normal=normal,
                snap_kind=(pp.kind if pp is not None else None),
            )
            if info["auto_kind"] in ("vertex", "edge", "face") and info["text"]:
                default_end = section_fill.default_leader_end(info["anchor"], info["normal"])
                self._text_callout_pending = {
                    **info,
                    "auto_text": info["text"],
                    "default_end": default_end.tolist(),
                }
                self._show_preview(
                    [np.vstack([np.asarray(info["anchor"], float), default_end])],
                    [default_end],
                    [info["text"]],
                )
                self._hint(f"{info['text']} ({info['auto_kind']}) · Click leader endpoint (or Enter for default, Esc cancels)")
                return True

        # Empty space / ground: classic world note
        text, ok = QtWidgets.QInputDialog.getText(self, "Text label", "Text:")
        if not ok or not text.strip():
            return False
        self.add_text_label(text, point)
        return True

    def add_text_label(self, text, point):
        self.project.add_annotation(text, point)
        self.render_annotations()
        self.statusBar().showMessage(f"Text '{text.strip()}' added (Ctrl+Z to undo)")

    def add_text_callout(self, text, anchor, leader_end=None, *, auto_kind=None, normal=None, owner=None) -> int:
        idx = self.project.add_text_callout(
            text, anchor, leader_end=leader_end, auto_kind=auto_kind, normal=normal, owner=owner
        )
        self.render_annotations()
        self.statusBar().showMessage(f"Callout '{text.strip()}' added (Ctrl+Z to undo)")
        return idx

    def edit_annotation(self, index: int, text: str | None = None) -> bool:
        """Edit the text of an existing text label or leader callout (one undo step)."""
        anns = getattr(self.project, "annotations", [])
        if not 0 <= index < len(anns):
            return False
        if text is None:
            new_text, ok = QtWidgets.QInputDialog.getText(
                self, "Edit Text Callout", "Text:", text=str(anns[index]["text"])
            )
            if not ok or not new_text.strip():
                return False
            text = new_text
        self.project.update_annotation(index, text=text)
        self.render_annotations()
        if hasattr(self, "_show_label_pick"):
            self._show_label_pick()
        self.statusBar().showMessage(f"Text updated to '{text.strip()}' (Ctrl+Z to undo)")
        return True

    def render_annotations(self, render=True):
        for name in ("annotations", "annotation_leaders", "annotation_arrowheads"):
            self.plotter.remove_actor(name, render=False)
        anns = getattr(self.project, "annotations", [])
        if anns:
            vs = self.view_style
            pts = np.array([a.get("leader_end", a["point"]) for a in anns], float)
            self.plotter.add_point_labels(
                pts,
                [a["text"] for a in anns],
                name="annotations",
                font_size=14,
                text_color=vs.label_text,
                shape_color=vs.label_bg,
                shape_opacity=0.92,
                show_points=True,
                point_color=SECTION_COLOUR,
                point_size=9,
                always_visible=True,
                reset_camera=False,
            )
            leader_segs = []
            arrow_verts, arrow_faces = [], []
            v_off = 0
            for a in anns:
                anc = a.get("anchor")
                if anc is None:
                    continue
                end = a.get("leader_end", a["point"])
                a3 = np.asarray(anc, float)[:3]
                b3 = np.asarray(end, float)[:3]
                if float(np.linalg.norm(b3 - a3)) < 1e-4:
                    continue
                leader_segs.append(np.vstack([a3, b3]))
                av, af = section_fill.build_leader_arrowhead(a3, b3)
                if len(af):
                    arrow_verts.append(av)
                    arrow_faces.append(af + v_off)
                    v_off += len(av)
            leader_col = vs.outline if hasattr(vs, "outline") else CALLOUT_LEADER_COLOUR
            if leader_segs:
                self.plotter.add_mesh(
                    _lines(leader_segs),
                    color=leader_col,
                    line_width=2.0,
                    pickable=False,
                    name="annotation_leaders",
                    reset_camera=False,
                    lighting=False,
                    render=False,
                )
            if arrow_verts:
                V_arr = np.vstack(arrow_verts)
                F_arr = np.vstack(arrow_faces)
                arrow_mesh = pv.PolyData(V_arr, np.column_stack([np.full(len(F_arr), 3), F_arr]).ravel())
                self.plotter.add_mesh(
                    arrow_mesh,
                    color=leader_col,
                    opacity=1.0,
                    pickable=False,
                    name="annotation_arrowheads",
                    reset_camera=False,
                    lighting=False,
                    render=False,
                )
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------ Wall Line snapping & Push/Pull carving limit
    def _sketch_show_face_snap(
        self,
        fd,
        pt,
        label: str,
        extra_lines=None,
        label_pos=None,
        text=None,
        *,
        color: str = "#00e5ff",
        label_color: str = "#00718a",
        active_line=None,
        active_color: str | None = None,
    ):
        """Draw a crisp snap diamond on face *fd* at *pt* with its Endpoint / Midpoint / On Edge badge."""
        u, v = face_axes(fd["normal"])
        lift = np.asarray(fd["normal"], float) * 0.03
        c = np.asarray(pt, float) + lift
        r = 0.14
        marker = np.array([c + r * u, c + r * v, c - r * u, c - r * v, c + r * u], float)
        lines = [*(extra_lines or []), marker]
        pos = c if label_pos is None else np.asarray(label_pos, float)
        self._show_preview(
            lines,
            [pos],
            [label if text is None else text],
            color=color,
            label_color=label_color,
            active_line=active_line,
            active_color=active_color,
        )

    def _line_point(self, fd, p, prev):
        """SketchUp-style Line snapping on building faces: Guide Intersection, Guide Point, Endpoint, Midpoint,
        On Edge, On Guide, and On Face."""
        if fd is None or "solid" not in fd or "face" not in fd:
            return super()._line_point(fd, p, prev)
        poly, o, u, v, q = self._face_2d(fd, p)
        prev2 = None if prev is None else np.array([(prev - o) @ u, (prev - o) @ v])
        prj = getattr(self, "project", None)
        guides = getattr(prj, "guides", None) or ()
        gpts = getattr(prj, "guide_points", None) or ()
        guides_2d, guide_pts_2d = (), ()
        if guides or gpts:
            fg = face_guides_2d(guides, gpts, o, u, v, fd["normal"], poly_bounds=poly.bounds, poly=poly)
            guides_2d, guide_pts_2d = fg["lines"], fg["points"]
        xy, kind, label = classify_face_line_snap(
            poly, prev2, (q.x, q.y), self._line_tol(fd), self._snap_step(), self._line_lock_deg(),
            guides_2d=guides_2d, guide_pts_2d=guide_pts_2d,
        )
        fd["snap_label"] = label
        if xy is None:
            return None, None
        return o + xy[0] * u + xy[1] * v, kind

    def _face_preview(self, x, y):
        """Face drawing preview: live alignment colors plus guide/edge/Close snap markers & labels for Line on faces."""
        fd = getattr(self, "_face_draw", None)
        if fd is None or fd.get("mode") != "line":
            self._preview_alignment = None
            return super()._face_preview(x, y)
        self._line_onto_face_under(fd, x, y)
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return
        path = fd["path"]
        closing = hasattr(self, "_face_line_close_hit") and self._face_line_close_hit(fd, p, screen=(x, y))
        if closing:
            end = path[0]
            fd["snap_label"] = "Start Point · Close"
        else:
            end, _kind = self._line_point(fd, p, path[-1])
            if end is None:
                end = p
        lift = np.asarray(fd["normal"], float) * 0.03
        pts = np.vstack([*path, end]) + lift
        a, b = pts[-2], pts[-1]
        length = float(np.linalg.norm(b - a))
        axes_angle = self._infer_axes_angle() if hasattr(self, "_infer_axes_angle") else 0.0
        ref_dirs = solid_face_edge_dirs(fd.get("solid"), fd.get("face"))
        if len(path) >= 2:
            ref_dirs.append(np.asarray(path[-1], float) - np.asarray(path[-2], float))
        align = classify_line_alignment(
            path[-1],
            end,
            axes_angle=axes_angle,
            ref_dirs=ref_dirs or None,
        )
        self._preview_alignment = align

        if len(path) == 1:
            line_color = align.color
            active_line = None
            active_color = None
        else:
            line_color = "#00e5ff"
            active_line = [np.vstack([a, b])]
            active_color = align.color

        if closing:
            parts = ["Close", f"{length:.2f} m"]
            if align.aligned and align.label:
                parts.append(align.label)
            text = " · ".join(parts)
            self._sketch_show_face_snap(
                fd,
                end,
                "Close",
                extra_lines=[pts],
                label_pos=(a + b) / 2.0,
                text=text,
                color=line_color,
                label_color=align.badge_color,
                active_line=active_line,
                active_color=active_color,
            )
        else:
            snap_label = fd.get("snap_label")
            snap_labels = ("Intersection", "Guide Point", "Endpoint", "Midpoint", "On Edge", "On Guide")
            parts = [f"{length:.2f} m"]
            if snap_label in snap_labels:
                parts.append(snap_label)
            if align.aligned and align.label:
                parts.append(align.label)
            text = " · ".join(parts)
            if snap_label in snap_labels:
                self._sketch_show_face_snap(
                    fd,
                    end,
                    snap_label,
                    extra_lines=[pts],
                    label_pos=(a + b) / 2.0,
                    text=text,
                    color=line_color,
                    label_color=align.badge_color,
                    active_line=active_line,
                    active_color=active_color,
                )
            else:
                self._show_preview(
                    [pts],
                    [(a + b) / 2.0],
                    [text],
                    color=line_color,
                    label_color=align.badge_color,
                    active_line=active_line,
                    active_color=active_color,
                )

    def _sketch_face_push_limit(self, d, s0):
        """Cached inward Push/Pull opposite-wall carving limit (< 0) for a single-face drag, or None."""
        if "_push_limit" in d:
            return d["_push_limit"]
        limit = None
        if d.get("run", 1) <= 1 and not d.get("pushcopy", False):
            f = s0.face_at(d["pos"], d["normal"], tol=0.1)
            if f is not None:
                limit = s0.push_limit(f, d.get("push_dir"))
            if limit is not None and self._things_stop(d, limit)[1]:
                limit = None  # a door in the wall stops it before (ui/push_things.py)
        d["_push_limit"] = limit
        return limit

    def _face_drag_update(self, d, o, ray, snap):
        """Interactive Push/Pull drag: smoothly clamp inward wall carving at the opposite wall with SketchUp's
        'Offset limited to X.XX m (carved through)' status hint instead of flashing an error."""
        if (d.get("kind") == "face" and not d.get("roofedge") and not d.get("roofpush")
                and not d.get("roof_solid")):
            from ..outlines import solid_mesh
            from .facetools import push_solid_face

            prj = self.project
            d["_last_ray"] = (o, ray, snap)
            level_t = getattr(self, "_level_t", None)  # snapped to what the cursor points at (level_snap_tools)
            t = level_t(d, o, ray, snap) if level_t is not None else snap(line_ray_param(d["pos"], d["dir"], o, ray))
            bid = d["ids"][0]
            s0 = prj.view_solid(bid, base=d["base"])
            limit = self._sketch_face_push_limit(d, s0)
            if limit is not None and t < 0 and t <= limit + 1e-4:
                try:
                    b0 = d["base"]["buildings"].get(bid) if d.get("base") else prj.building(bid)
                    if d.get("push_dir") is None and b0 is not None and b0.roof is not None:
                        if d.get("limited") and self._push_same(d, limit):  # at the limit already (ui/smooth_push.py)
                            self.plotter.render()
                            return f"Offset limited to {limit:.2f} m (carved through)"
                        v, f, k, s = prj.face_push_preview(bid, d["pos"], d["normal"], limit, base=d["base"],
                                                           soft=d.get("soft"), copy=d.get("pushcopy", False))
                        d["t"] = limit
                        d["sign"] = -1.0
                        d["limited"] = True
                        d["_lvl_note"] = None  # clamped: not level with what was pointed at
                        self._live_show(bid, v, f, k, solid=s)
                        return f"Offset limited to {limit:.2f} m (carved through)"
                    if d.get("push_dir") is not None:
                        s = push_solid_face(s0, d["pos"], d["normal"], limit, soft=None,
                                            copy=d.get("pushcopy", False), direction=d.get("push_dir"))
                    else:
                        s = prj.pushed_face(s0, d["pos"], d["normal"], limit, d.get("soft"),
                                            copy=d.get("pushcopy", False))
                except FaceError:
                    d["limited"] = False
                else:
                    if s.zones is None and s0.zones:
                        s = s.with_zones(s0.zones)
                    d["t"] = limit
                    d["sign"] = -1.0
                    d["limited"] = True
                    d["_lvl_note"] = None  # clamped: not level with what was pointed at
                    self._live_show(bid, *solid_mesh(s), solid=s)
                    return f"Offset limited to {limit:.2f} m (carved through)"
            d["limited"] = False
        return super()._face_drag_update(d, o, ray, snap)

    def _face_drag_typed(self, d, value):
        """Exact VCB distance after a face Push/Pull drag: reports 'Offset limited to X.XX m (carved through)'
        when clamped cleanly at the opposite wall."""
        limit = None
        eff_val = None
        if (d.get("kind") == "face" and not d.get("roofedge") and not d.get("roofpush")
                and not d.get("roof_solid")):
            eff_val = float(value) * d.get("sign", 1.0)
            s0 = self.project.view_solid(d["ids"][0], base=d.get("base"))
            limit = self._sketch_face_push_limit(d, s0)
        msg = super()._face_drag_typed(d, value)
        if limit is not None and eff_val is not None and eff_val <= limit + 1e-4:
            d["t"] = limit
            d["limited"] = True
            return f"Offset limited to {limit:.2f} m (carved through)"
        return msg

    # ------------------------------------------------------------------ typed exact values after a drag
    def _remember_drag(self, d):
        """gui._end_drag calls this: a number typed next makes that drag exact (until anything else changes)."""
        if d.get("kind") in DRAG_UNITS:
            self._last_drag = d
            self._last_drag_undo = len(self.project._undo)
            self.cmd_bar.set_prompt(f"Type the exact {DRAG_UNITS[d['kind']]}")

    def _pose_before_typed(self, d) -> dict:
        """Where the things dragged are now: what a typed value that is refused goes back to. The holes of doors go back
        by the drag's own pose, which knows the walls without them (door_holes.follow)."""
        return {**self.project.item_pose(d["ids"], d.get("mids", []), holes=False),
                "holes": (d.get("base") or {}).get("holes")}

    def _typed_after_drag(self, text) -> bool:
        d = self._last_drag
        if d is None or len(self.project._undo) != self._last_drag_undo:
            self._last_drag = None
            return False
        if d.get("turn"):  # a dimension, guide, sticker or the section plane turned in Rotate (ui/turntools.py)
            return self._turn_typed(d, text)
        if d.get("kind") in ("sticker", "handle"):  # a sticker moved, resized or turned (ui/stickertools.py)
            return self._sticker_typed(d, text)
        spec = parse_array(text)
        if spec is not None and d.get("copy") and d["kind"] in ("move", "rotate"):
            return self._typed_array(d, spec)  # 5x / /5 after a Ctrl copy
        try:
            value = cad.parse_angle(text) if d["kind"] in ("rotate", "shapeturn") else cad.parse_length(text)
        except CadInputError:
            return False
        prj = self.project
        again = self._drop_array_for_exact(d) if d.get("copy") else None  # the array follows the exact copy
        try:
            if d["kind"] == "roof":
                if value <= 0:
                    raise ValueError("The height must be more than 0")
                clamped, blocker = self._overlap_clamp_height(d["ids"][0], value)
                if blocker is not None and clamped < value - 1e-4:
                    raise ValueError(overlap.stopped_msg(blocker))
                prj.set_building_height(d["ids"][0], value, checkpoint=False)
                msg = f"Height set to {value:.2f} m"
            elif d["kind"] == "wall":
                value *= d.get("sign", 1.0)  # along the drag, as SketchUp (minus turns it round)
                _t, name = self._things_clamp(d, value, self._overlap_face_free(d, d["ids"][0]))
                if name:
                    raise ValueError(overlap.stopped_msg(name))
                prev = prj.item_pose(d["ids"], [])
                prj.push_pull_wall(d["ids"][0], d["ring"], d["edge"], value, checkpoint=False, base=d["base"])
                ok, _dz, ref = overlap.check_new_items(prj, d["ids"], [], allow_stack=False,
                                                       hidden=self._overlap_hidden(), base=d["base"])
                if not ok:
                    prj.move_items(d["ids"], [], 0.0, 0.0, 0.0, checkpoint=False, base=prev)
                    raise ValueError(overlap.stopped_msg(ref))
                d["t"] = value
                msg = f"Wall {'pushed out' if value >= 0 else 'pulled in'} exactly {abs(value):.2f} m"
            elif d["kind"] in ("face", "edge"):
                msg = self._face_drag_typed(d, value)
            elif d["kind"] in ("shape", "shapeturn"):  # a shape drawn on a face (ui/freerect.py)
                msg = self._shape_drag_typed(d, value)
            elif d["kind"] == "curve":
                prev = prj.item_pose(d["ids"], [])
                prj.curve_wall(d["ids"][0], d["ring"], d["edge"], value, per_turn=self.circle_sides.value(),
                               checkpoint=False, base=d["base"])
                ok, _dz, ref = overlap.check_new_items(prj, d["ids"], [], allow_stack=False,
                                                       hidden=self._overlap_hidden(), base=d["base"])
                if not ok:
                    prj.move_items(d["ids"], [], 0.0, 0.0, 0.0, checkpoint=False, base=prev)
                    raise ValueError(overlap.stopped_msg(ref))
                msg = f"Wall bent exactly {abs(value):.2f} m {'out' if value >= 0 else 'in'}"
            elif d["kind"] == "move":
                v = np.zeros(3)
                last = tuple(d.get("last", (1.0, 0.0)))[:3]  # (dx, dy), or (dx, dy, dz) after an Up-arrow lock
                v[:len(last)] = last
                v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-9 else np.array([1.0, 0.0, 0.0])
                prev = self._pose_before_typed(d)
                prj.move_items(d["ids"], d.get("mids", []), float(v[0] * value), float(v[1] * value),
                               float(v[2] * value), checkpoint=False, base=d["base"])
                ok, _dz, ref = overlap.check_new_items(prj, d["ids"], d.get("mids", []), allow_stack=False,
                                                       hidden=self._overlap_hidden(), base=d["base"],
                                                       originals=d.get("copy"))
                if not ok:
                    prj.move_items(d["ids"], d.get("mids", []), 0.0, 0.0, 0.0, checkpoint=False, base=prev)
                    raise ValueError(overlap.stopped_msg(ref))
                d["last"] = tuple(float(c * value) for c in v)
                msg = f"Moved exactly {value:.2f} m"
            elif d["kind"] == "rotate" and d.get("axis", "z") != "z":  # a tilt round red / green (ui/turntools.py)
                msg = self._tilt_typed(d, value)
            elif d["kind"] == "rotate":
                prev = self._pose_before_typed(d)
                prj.rotate_items(d["ids"], d.get("mids", []), value, origin=tuple(d["origin"]), checkpoint=False,
                                 base=d["base"])
                ok, _dz, ref = overlap.check_new_items(prj, d["ids"], d.get("mids", []), allow_stack=False,
                                                       hidden=self._overlap_hidden(), base=d["base"],
                                                       originals=d.get("copy"))
                if not ok:
                    prj.move_items(d["ids"], d.get("mids", []), 0.0, 0.0, 0.0, checkpoint=False, base=prev)
                    raise ValueError(overlap.stopped_msg(ref))
                d["angle"] = value
                msg = f"Turned exactly {value:.1f}°"
            else:
                if abs(value) < 1e-6:
                    raise ValueError("The scale factor must be a non-zero number")
                prev = self._pose_before_typed(d)
                prj.scale_items(d["ids"], d.get("mids", []), value, origin=tuple(d["origin"]), checkpoint=False,
                                base=d["base"])
                ok, _dz, ref = overlap.check_new_items(prj, d["ids"], d.get("mids", []), allow_stack=False,
                                                       hidden=self._overlap_hidden(), base=d["base"],
                                                       originals=d.get("copy"))
                if not ok:
                    prj.move_items(d["ids"], d.get("mids", []), 0.0, 0.0, 0.0, checkpoint=False, base=prev)
                    raise ValueError(overlap.stopped_msg(ref))
                msg = f"Scaled by exactly {value:g}" + (" (Mirrored)" if value < 0 else "")
        except ValueError as e:
            self.cmd_bar.log(str(e))
            return True
        self._note_pushpull(d)  # a double click on another face repeats this distance
        self._after_model_change()
        self._last_drag_undo = len(prj._undo)  # more numbers can follow, each replacing the last
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        if again is not None:
            self._typed_array(d, again)
        return True

    # ------------------------------------------------------------------ scenes
    def _camera_state(self) -> dict:
        cam = self.plotter.camera
        return {"position": list(cam.position), "focal_point": list(cam.focal_point), "up": list(cam.up),
                "parallel": bool(cam.GetParallelProjection()), "parallel_scale": float(cam.parallel_scale),
                "view_angle": float(cam.view_angle)}

    def _set_camera(self, state):
        cam = self.plotter.camera
        cam.position = tuple(state["position"])
        cam.focal_point = tuple(state["focal_point"])
        cam.up = tuple(state["up"])
        cam.SetParallelProjection(bool(state.get("parallel", False)))
        if state.get("parallel_scale"):
            cam.parallel_scale = float(state["parallel_scale"])
        if state.get("view_angle"):
            cam.view_angle = float(state["view_angle"])
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _capture_scene_state(self) -> dict:
        """Capture a full SketchUp-style architectural state snapshot of the viewport and project."""
        prj = self.project
        hidden = {
            "buildings": sorted(int(i) for i in getattr(self, "hidden_ids", ())),
            "models": sorted(int(i) for i in getattr(self, "hidden_models", ())),
            "roofs": sorted(int(i) for i in getattr(self, "hidden_roof_ids", getattr(self, "hidden_roofs", ()))),
        }
        tags = {lay.name: bool(lay.visible) for lay in getattr(prj, "layers", ())}
        if self.section is not None:
            section = {
                "active": True,
                "origin": [float(c) for c in self.section["origin"]],
                "normal": [float(c) for c in self.section["normal"]],
                "section_on": bool(getattr(self, "section_on", True)),
                "plane_shown": bool(getattr(self, "section_plane_shown", True)),
            }
        else:
            section = {
                "active": False,
                "origin": None,
                "normal": None,
                "section_on": bool(getattr(self, "section_on", True)),
                "plane_shown": bool(getattr(self, "section_plane_shown", True)),
            }
        if hasattr(self, "fog_settings"):
            fog = self.fog_settings()
        else:
            raw_fog = getattr(prj, "fog", None)
            fog = dict(raw_fog) if isinstance(raw_fog, dict) and raw_fog else {
                "enabled": False, "start": 25.0, "end": 180.0, "use_bg": True, "color": [210, 222, 234],
            }
        fs = str(getattr(self, "face_style", "textured"))
        style = {
            "face_style": fs,
            "xray": fs == "xray",
            "back_edges": bool(getattr(self, "back_edges", False)),
            "fog": fog,
        }
        sun_on = bool(self.sun_on.isChecked()) if hasattr(self, "sun_on") else bool(getattr(self, "_shadows_on", False))
        lat = float(self.sun_lat.value()) if hasattr(self, "sun_lat") else 40.0
        qdate = self.sun_date.date() if hasattr(self, "sun_date") else QtCore.QDate.currentDate()
        time_step = int(self.sun_time.value()) if hasattr(self, "sun_time") else 14 * 4
        shadows = {
            "enabled": sun_on,
            "latitude": lat,
            "date": qdate.toString("yyyy-MM-dd"),
            "day_of_year": int(qdate.dayOfYear()),
            "time_step": time_step,
            "hour": float(time_step) / 4.0,
        }
        ax = getattr(prj, "axes", None)
        if isinstance(ax, dict):
            axes = {"angle": float(ax.get("angle", 0.0)), "origin": [float(c) for c in ax.get("origin", (0.0, 0.0))][:2]}
        else:
            axes = {"angle": 0.0, "origin": [0.0, 0.0]}
        return {
            "camera": self._camera_state(),
            "hidden": hidden,
            "tags": tags,
            "section": section,
            "style": style,
            "shadows": shadows,
            "axes": axes,
        }

    def _apply_scene_state(self, scene: dict):
        """Apply all enabled non-camera architectural state snapshots stored on *scene*."""
        prj = self.project
        need_render = False
        need_section_redraw = False

        if scene.get("include_tags", True) and isinstance(scene.get("tags"), dict):
            tags = scene["tags"]
            for lay in getattr(prj, "layers", ()):
                if lay.name in tags:
                    lay.visible = bool(tags[lay.name])
            if hasattr(self, "_refresh_layers"):
                self._refresh_layers()
            need_render = True

        if scene.get("include_hidden", True) and isinstance(scene.get("hidden"), dict):
            hid = scene["hidden"]
            self.hidden_ids = {int(i) for i in hid.get("buildings", ())}
            self.hidden_models = {int(i) for i in hid.get("models", ())}
            if hasattr(self, "hidden_roof_ids"):
                self.hidden_roof_ids = {int(i) for i in hid.get("roofs", ())}
            if "roofs" in hid and (hasattr(self, "hidden_roofs") or hid.get("roofs")):
                self.hidden_roofs = {int(i) for i in hid.get("roofs", ())}
            need_render = True

        if scene.get("include_style", True) and isinstance(scene.get("style"), dict):
            st = scene["style"]
            fs = st.get("face_style")
            if st.get("xray") and fs not in dict(FACE_STYLES):
                fs = "xray"
            if fs in dict(FACE_STYLES) and fs != self.face_style:
                self.face_style = fs
                act = getattr(self, "face_style_actions", {}).get(fs)
                if act is not None and not act.isChecked():
                    act.blockSignals(True)
                    act.setChecked(True)
                    act.blockSignals(False)
                btn = getattr(self, "style_buttons", {}).get(fs)
                if btn is not None and not btn.isChecked():
                    btn.blockSignals(True)
                    btn.setChecked(True)
                    btn.blockSignals(False)
                need_render = True
            if "back_edges" in st and bool(st["back_edges"]) != bool(getattr(self, "back_edges", False)):
                self.set_back_edges(bool(st["back_edges"]))
            if isinstance(st.get("fog"), dict) and hasattr(self, "set_fog"):
                f = st["fog"]
                self.set_fog(
                    f.get("enabled", False),
                    start=f.get("start"),
                    end=f.get("end"),
                    use_bg=f.get("use_bg"),
                    color=f.get("color"),
                )

        if scene.get("include_section", True) and isinstance(scene.get("section"), dict):
            sec = scene["section"]
            self.section_on = bool(sec.get("section_on", True))
            self.section_plane_shown = bool(sec.get("plane_shown", True))
            for act, val in (
                (getattr(self, "section_cut_act", None), self.section_on),
                (getattr(self, "section_plane_act", None), self.section_plane_shown),
            ):
                if act is not None and act.isChecked() != val:
                    act.blockSignals(True)
                    act.setChecked(val)
                    act.blockSignals(False)
            if sec.get("active") and sec.get("origin") is not None and sec.get("normal") is not None:
                n = np.asarray(sec["normal"], float)
                n = n / max(np.linalg.norm(n), 1e-12)
                o = np.asarray(sec["origin"], float)
                if hasattr(prj, "section_planes"):
                    cur = self._current_section_plane() if hasattr(self, "_current_section_plane") else None
                    if cur is None:
                        sp = prj.add_section_plane(o, n, active=True, visible=True, checkpoint=False)
                    else:
                        sp = prj.update_section_plane(cur["id"], origin=o, normal=n, active=True, checkpoint=False)
                    self._selected_section_id = int(sp["id"])
                self.section = {"origin": o, "normal": n}
            else:
                if hasattr(prj, "clear_section_planes"):
                    prj.clear_section_planes(checkpoint=False)
                self._selected_section_id = None
                self.section = None
            need_section_redraw = True

        if scene.get("include_shadows", True) and isinstance(scene.get("shadows"), dict):
            sh = scene["shadows"]
            if hasattr(self, "sun_on"):
                widgets = [w for w in (
                    getattr(self, "sun_on", None),
                    getattr(self, "sun_lat", None),
                    getattr(self, "sun_date", None),
                    getattr(self, "sun_time", None),
                    getattr(self, "sh_lat", None),
                    getattr(self, "sh_date", None),
                    getattr(self, "sh_time", None),
                ) if w is not None]
                for w in widgets:
                    w.blockSignals(True)
                try:
                    if "latitude" in sh and hasattr(self, "sun_lat"):
                        lat = float(sh["latitude"])
                        self.sun_lat.setValue(lat)
                        if hasattr(self, "sh_lat"):
                            self.sh_lat.setValue(lat)
                    qdate = None
                    if sh.get("date"):
                        parsed = QtCore.QDate.fromString(str(sh["date"]), "yyyy-MM-dd")
                        if parsed.isValid():
                            qdate = parsed
                    if qdate is None and "day_of_year" in sh:
                        yr = self.sun_date.date().year() if hasattr(self, "sun_date") else QtCore.QDate.currentDate().year()
                        qdate = QtCore.QDate(yr, 1, 1).addDays(max(0, int(sh["day_of_year"]) - 1))
                    if qdate is not None and qdate.isValid() and hasattr(self, "sun_date"):
                        self.sun_date.setDate(qdate)
                        if hasattr(self, "sh_date"):
                            self.sh_date.setDate(qdate)
                    step = None
                    if "time_step" in sh:
                        step = int(sh["time_step"])
                    elif "hour" in sh:
                        step = int(round(float(sh["hour"]) * 4.0))
                    if step is not None and hasattr(self, "sun_time"):
                        step = max(self.sun_time.minimum(), min(self.sun_time.maximum(), step))
                        self.sun_time.setValue(step)
                        if hasattr(self, "sh_time"):
                            self.sh_time.setValue(step)
                        if hasattr(self, "sh_time_label"):
                            self.sh_time_label.setText(f"{step // 4:02d}:{(step % 4) * 15:02d}")
                    self.sun_on.setChecked(bool(sh.get("enabled", False)))
                finally:
                    for w in widgets:
                        w.blockSignals(False)
                if hasattr(self, "apply_sun"):
                    self.apply_sun()

        if scene.get("include_axes", True) and "axes" in scene:
            ax = scene.get("axes")
            if hasattr(self, "set_draw_axes"):
                if isinstance(ax, dict):
                    self.set_draw_axes(float(ax.get("angle", 0.0)), ax.get("origin", (0.0, 0.0)))
                else:
                    self.set_draw_axes(0.0, (0.0, 0.0))

        if need_render:
            self._snap_cache = None
            self.render_model()
            self.render_stickers()
            self.render_outlines()
            if hasattr(self, "show_hidden_objects") and self.show_hidden_objects():
                if hasattr(self, "_supro_render_hidden_ghosts"):
                    self._supro_render_hidden_ghosts()
            if hasattr(self, "refresh_outliner"):
                self.refresh_outliner()
            if hasattr(self, "_tree_timer"):
                self._tree_timer.start()

        if need_section_redraw:
            if hasattr(self, "_sync_section_from_project"):
                self._sync_section_from_project(render=True)
            else:
                self._apply_section()
                self._draw_section_plane()
                self.plotter.render()

    def add_scene_now(self, name="", **flags):
        snap = self._capture_scene_state()
        scene = self.project.add_scene(
            snap["camera"],
            name,
            hidden=snap["hidden"],
            tags=snap["tags"],
            section=snap["section"],
            style=snap["style"],
            shadows=snap["shadows"],
            axes=snap["axes"],
            **flags,
        )
        self._current_scene = len(self.project.scenes) - 1
        self._refresh_scenes_bar(force=True)
        if hasattr(self, "_scenes_changed"):
            self._scenes_changed()
        if hasattr(self, "_sync_walkthrough_ui"):
            self._sync_walkthrough_ui()
        self.statusBar().showMessage(f"{scene['name']} saved · click its tab to come back to this view")
        return scene

    def update_scene_now(self, index_or_id, **flags):
        """Recapture current viewport/project state into an existing Scene (with undo/redo)."""
        snap = self._capture_scene_state()
        scene = self.project.update_scene(
            index_or_id,
            camera=snap["camera"],
            hidden=snap["hidden"],
            tags=snap["tags"],
            section=snap["section"],
            style=snap["style"],
            shadows=snap["shadows"],
            axes=snap["axes"],
            respect_flags=True,
            checkpoint=True,
            **flags,
        )
        self._refresh_scenes_bar(force=True)
        if hasattr(self, "_scenes_changed"):
            self._scenes_changed()
        self.statusBar().showMessage(f"{scene['name']} updated to current state (Ctrl+Z to undo)")
        return scene

    def go_to_scene(self, index, animate=True):
        scenes = self.project.scenes
        if not 0 <= index < len(scenes):
            return
        self._current_scene = index
        scene = scenes[index]
        self._apply_scene_state(scene)
        target = scene.get("camera") or {}
        has_cam = all(k in target for k in ("position", "focal_point", "up"))
        if scene.get("include_camera", True) and has_cam:
            if self._scene_timer is not None:
                self._scene_timer.stop()
            if not animate or self.synchronous:
                self._set_camera(target)
            else:
                start = self._camera_state()
                steps, k = 24, [0]

                def frame():
                    k[0] += 1
                    t = k[0] / steps
                    t = t * t * (3 - 2 * t)  # ease in and out
                    mix = {}
                    for key in ("position", "focal_point", "up"):
                        a, b = np.asarray(start[key], float), np.asarray(target[key], float)
                        mix[key] = list(a + (b - a) * t)
                    up = np.asarray(mix["up"])
                    mix["up"] = list(up / max(np.linalg.norm(up), 1e-9))
                    mix["parallel"] = target.get("parallel", False) if t >= 1 else start["parallel"]
                    mix["parallel_scale"] = start["parallel_scale"] + (target.get("parallel_scale", 1.0)
                                                                       - start["parallel_scale"]) * t
                    mix["view_angle"] = start["view_angle"] + (target.get("view_angle", 30.0) - start["view_angle"]) * t
                    self._set_camera(mix)
                    if k[0] >= steps:
                        self._scene_timer.stop()

                self._scene_timer = QtCore.QTimer(self, interval=25, timeout=frame)
                self._scene_timer.start()
        self._refresh_scenes_bar(force=True)
        if hasattr(self, "_scenes_changed"):
            self._scenes_changed()
        self.statusBar().showMessage(scene["name"])

    def step_scene(self, step):
        n = len(self.project.scenes)
        if n:
            self.go_to_scene((getattr(self, "_current_scene", -1) + step) % n)

    def _refresh_scenes_bar(self, force=False):
        names = tuple(s["name"] for s in getattr(self.project, "scenes", []))
        current = getattr(self, "_current_scene", None)
        if not force and (names, current) == self._scene_names:
            return
        self._scene_names = (names, current)
        while self._scene_buttons.count():
            w = self._scene_buttons.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, name in enumerate(names):
            b = QtWidgets.QToolButton(text=name, checkable=True)
            b.setChecked(i == current)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip("Go to this view · right-click to update, rename or delete it")
            b.clicked.connect(lambda _=False, i=i: self.go_to_scene(i))
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, i=i, b=b: self._scene_menu(i, b.mapToGlobal(pos)))
            self._scene_buttons.addWidget(b)

    def _scene_menu(self, i, global_pos):
        menu = QtWidgets.QMenu(self)
        menu.addAction("Update to this view", lambda: self._update_scene(i))
        menu.addAction("Rename…", lambda: self._rename_scene(i))
        menu.addSeparator()
        menu.addAction("Delete", lambda: self._delete_scene(i))
        menu.exec(global_pos)

    def _update_scene(self, i):
        self.update_scene_now(i)

    def _rename_scene(self, i):
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename scene", "Name:", text=self.project.scenes[i]["name"])
        if ok and name.strip():
            self.project.scenes[i]["name"] = name.strip()
            self._refresh_scenes_bar(force=True)
            if hasattr(self, "_sync_walkthrough_ui"):
                self._sync_walkthrough_ui()

    def _delete_scene(self, i):
        del self.project.scenes[i]
        self._current_scene = None
        self._refresh_scenes_bar(force=True)
        if hasattr(self, "_sync_walkthrough_ui"):
            self._sync_walkthrough_ui()

    # ------------------------------------------------------------------ typed commands
    def _cmd_circle(self):
        self.set_mode("circle")
        self.cmd_bar.log("Click or type the centre (e.g. 0,0), then click or type the radius (e.g. 6)")

    def _cmd_curve(self):
        self.set_mode("curve")
        self.cmd_bar.log("Press on a wall and drag out or in to bend it, then type the exact bulge (like 2 or -1.5) "
                         "· while drawing a Polygon, A makes the next side curved")

    def _cmd_shapes(self):
        self.open_panel("shapes")
        self.cmd_bar.log("Shapes: click a shape, then click the ground (or drag it onto the 3D view)")

    def _cmd_text(self):
        self.set_mode("text")
        self.cmd_bar.log("Click where the label goes, then type the text")

    def _cmd_section(self):
        self.set_mode("section")
        self.cmd_bar.log("Click a wall or roof to cut there, drag to move the cut · View → Section plane to remove it")

    def _cmd_scene(self):
        scene = self.add_scene_now()
        self.cmd_bar.log(f"{scene['name']} saved: its tab is over the 3D view")

    def _cmd_style(self):
        keys = [k for k, _ in FACE_STYLES]
        labels = {"textured": "Textured", "shaded": "Shaded", "mono": "Monochrome", "hidden": "Hidden",
                  "wire": "Wireframe", "xray": "Xray"}
        key = yield _Ask("choice", "Face style", options=[(k, labels[k]) for k in keys], default=self.face_style)
        self.set_face_style(key)


def QtGui_ActionGroup(parent):
    from PySide6 import QtGui

    group = QtGui.QActionGroup(parent)
    group.setExclusive(True)
    return group
