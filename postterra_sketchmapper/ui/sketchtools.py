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
from .. import cad
from ..cad import CadInputError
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
AXIS_COLOURS = {"x": "#d62828", "y": "#2a9d3c"}
AXIS_NAMES = {"x": "On Red Axis", "y": "On Green Axis"}
DRAG_UNITS = {"roof": "height (m)", "wall": "distance (m)", "move": "distance (m)", "rotate": "angle (°)",
              "scale": "factor", "face": "distance (m)", "edge": "height (m)", "curve": "bulge (m)",
              "shape": "distance (m)", "shapeturn": "angle (°)"}  # a shape on a face (ui/freerect.py)


def classify_face_line_snap(poly, prev, q, tol: float, step: float = 0.0, lock_deg: float = 10.0):
    """SketchUp-style Line snapping on a building face (especially vertical walls) in face-local 2D coordinates.

    Checks the raw cursor point *q* against face edges FIRST (before grid-step rounding can pull a point off a
    wall edge or non-grid midpoint), prioritizing **Endpoint**, then **Midpoint**, then **On Edge** (with H/V
    axis-lock intersections when *prev* is given), and finally **On Face** inside the polygon.

    Returns ``((x, y), kind, label)`` where *kind* is ``"edge"`` | ``"inside"`` | ``None`` and *label* is
    ``"Endpoint"`` | ``"Midpoint"`` | ``"On Edge"`` | ``"On Face"`` | ``None``.
    """
    q_raw = np.asarray(q, float)
    prev_arr = None if prev is None else np.asarray(prev, float)
    edges = poly.boundary
    rings = [np.asarray(r.coords, float)[:, :2] for r in [poly.exterior, *poly.interiors]]
    endpoints = np.vstack([r[:-1] for r in rings if len(r) > 1]) if rings else np.zeros((0, 2))
    midpoints = np.vstack([(r[:-1] + r[1:]) / 2.0 for r in rings if len(r) > 1]) if rings else np.zeros((0, 2))

    def _not_prev(pt):
        return prev_arr is None or float(np.hypot(*(pt - prev_arr))) > 1e-6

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
        self.section = None  # {"origin", "normal"}: the cut keeps the side the normal points to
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
        self.section_cut_act = section.addAction("Show the cut")
        self.section_cut_act.setCheckable(True)
        self.section_cut_act.setChecked(True)
        self.section_cut_act.toggled.connect(self._set_section_on)
        self.section_plane_act = section.addAction("Show the section plane")
        self.section_plane_act.setCheckable(True)
        self.section_plane_act.setChecked(True)
        self.section_plane_act.toggled.connect(self._set_section_plane_shown)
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
            return (0.93, 0.93, 0.92)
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
        if self.face_style in ("hidden", "wire"):
            return "#e6e8eb" if self.theme_name != "light" else "#1f2328"
        return default

    def _render_style_edges(self):
        """Model edges for Hidden line, Wireframe and X-ray, and with Back Edges on."""
        self.plotter.remove_actor("style_edges", render=False)
        if self.face_style not in EDGE_STYLES and not self._back_edges_wanted():
            return
        polys = [mesh for _m, mesh in self._model_edges(lambda m: not self._dashed_model(m))]  # ui/tag_dashes.py
        if polys:
            edges = polys[0].merge(polys[1:]) if len(polys) > 1 else polys[0]
            colour = self._edge_colour_hex(self.view_style.outline)
            self.plotter.add_mesh(edges, color=colour, line_width=1.5, pickable=False, name="style_edges",
                                  reset_camera=False, lighting=False)

    def _model_edge_meshes(self) -> list:
        """The edges of every model shown: where its faces fold by more than the Soften angle."""
        return [mesh for _m, mesh in self._model_edges()]

    def _model_edges(self, wanted=None) -> list:
        """[(model, its edges)] of the models shown (those *wanted*(model) says yes to)."""
        from .. import khubaib as kb

        hb, hm = self._hidden_now()
        polys = []
        outfit = self._outfit() if hasattr(self, "_outfit") else ""
        for m in getattr(self.project, "models", []):
            if m.id in hm or m.id in self.hidden_models or (wanted is not None and not wanted(m)):
                continue
            angle = float(getattr(self, "soften_angle", 30.0))  # Soften / Smooth: folds below it are not drawn
            worn = kb.worn(m, outfit)  # Khubaib's edges are his costume's
            key = (m.id, m.matrix.tobytes(), angle, worn)
            if key not in self._edge_cache:
                v, f = kb.view_mesh(m, worn)
                if not len(f):
                    continue
                mesh = pv.PolyData(v, np.column_stack([np.full(len(f), 3), f]).ravel())
                self._edge_cache[key] = mesh.extract_feature_edges(feature_angle=angle, boundary_edges=True,
                                                                   non_manifold_edges=False, manifold_edges=False)
            polys.append((m, self._edge_cache[key]))
        return [(m, p) for m, p in polys if p.n_points]

    def _sketch_after_render(self):
        """render_model() calls this: edges for the face style, the section cut, text labels and the scene tabs."""
        if self._sketch_project is not self.project:  # another design: its own scenes, no section
            self._sketch_project = self.project
            self.section = None
            self._circle_center = None
            self._last_drag = None
            self._edge_cache = {}
            self.plotter.remove_actor("section_plane", render=False)
            self.plotter.remove_actor("section_fill", render=False)
        self._render_style_edges()
        self._render_back_edges()
        self.render_annotations(render=False)
        self._apply_section()
        if hasattr(self, "scenes_bar"):
            self._refresh_scenes_bar()
        if hasattr(self, "_ext_after_render"):  # dimensions, Check solid's red edges (ui/extension_tools.py)
            self._ext_after_render()

    # ------------------------------------------------------------------ section plane
    def set_section(self, origin, normal):
        n = np.asarray(normal, float)
        n = n / max(np.linalg.norm(n), 1e-12)
        self.section = {"origin": np.asarray(origin, float), "normal": n}
        self._apply_section()
        self._draw_section_plane()
        self.plotter.render()

    def clear_section(self):
        self.section = None
        self._apply_section()
        self._draw_section_plane()
        self.plotter.render()
        self.statusBar().showMessage("Section plane removed")

    def _set_section_on(self, on):
        self.section_on = bool(on)
        self._apply_section()
        self.plotter.render()

    def _set_section_plane_shown(self, on):
        self.section_plane_shown = bool(on)
        self._draw_section_plane()
        self.plotter.render()

    def _apply_section(self):
        """Cut every model surface, sticker, edge and point with the section plane (or take the cut away)."""
        plane = None
        if self.section is not None and self.section_on:
            plane = vtk.vtkPlane()
            plane.SetOrigin(*self.section["origin"])
            plane.SetNormal(*self.section["normal"])
        actors = [*self.model_actors, *self.sticker_actors.values(), self.points_actor, self.outline_actor,
                  self.highlight_actor, self.plotter.actors.get("style_edges"), self.plotter.actors.get("back_edges"),
                  self.plotter.actors.get("tag_dashes")]
        for a in actors:
            if a is None:
                continue
            mapper = a.GetMapper()
            if mapper is None:
                continue
            mapper.RemoveAllClippingPlanes()
            if plane is not None:
                mapper.AddClippingPlane(plane)

    def _draw_section_plane(self):
        for name in ("section_plane", "section_fill"):
            self.plotter.remove_actor(name, render=False)
        if self.section is None or not self.section_plane_shown:
            return
        o, n = self.section["origin"], self.section["normal"]
        bounds = np.asarray(self.plotter.bounds, float)
        size = max(5.0, float(np.linalg.norm(bounds[1::2] - bounds[0::2])) * 0.35)
        helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(n, helper)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        corners = [o + (su * u + sv * v) * size for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.plotter.add_mesh(_lines([np.vstack([*corners, corners[0]])]), color=SECTION_COLOUR, line_width=3,
                              pickable=False, name="section_plane", reset_camera=False, lighting=False)
        quad = pv.PolyData(np.array(corners), np.array([4, 0, 1, 2, 3]))
        self.plotter.add_mesh(quad, color=SECTION_COLOUR, opacity=0.12, pickable=False, name="section_fill",
                              reset_camera=False, lighting=False)

    def _begin_section_drag(self, x, y):
        hit = self._surface_hit(x, y)  # (position, normal turned towards the camera, two_sided)
        if hit is None:
            self._hint("Click a wall or roof to put the section plane there")
            return False
        pos, n, _two = hit
        inward = -np.asarray(n, float)
        start = np.asarray(pos, float) + inward * 0.3  # just inside: the wall is cut open straight away
        self._drag = {"kind": "section", "pos": np.asarray(pos, float), "dir": inward, "t": 0.3}
        self.set_section(start, inward)
        return True

    def _section_drag_to(self, x, y):
        d = self._drag
        o, ray = self._display_ray(x, y)
        t = line_ray_param(d["pos"], d["dir"], o, ray)
        step = self._snap_step()
        t = round(t / step) * step if step else t
        d["t"] = t
        self.set_section(d["pos"] + d["dir"] * t, d["dir"])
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
        """Live preview of the circle being drawn, ready shapes, or Line Endpoint/Midpoint/On Edge hover on faces."""
        self._last_mouse = (x, y)
        if self.click_mode == "shape" and getattr(self, "_shape_key", None) is not None:
            return self._shape_preview(x, y)
        if (self.click_mode == "line" and getattr(self, "_face_draw", None) is None
                and not getattr(self, "_draw_pts", None)):
            fd = self._face_under(x, y) if hasattr(self, "_face_under") else None
            if fd is not None:
                pt, kind = self._line_point(fd, fd["pos"], None)
                label = fd.get("snap_label")
                if pt is not None and label in ("Endpoint", "Midpoint", "On Edge"):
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
        last = np.asarray(self._draw_pts[-1], float)[:2]
        cur2 = np.asarray(cur, float)[:2]
        mid = (last + cur2) * 0.5
        label = (f"r = {radius:.2f} m" if radius is not None
                 else f"{np.linalg.norm(cur2 - last):.2f} m")
        self._show_preview([np.column_stack([pts, np.full(len(pts), z)])], [[float(mid[0]), float(mid[1]), z]], [label])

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
        try:
            b = self.project.add_building(self._shape_poly(np.asarray(xy, float)[:2]), self.new_h.value())
        except ValueError as e:
            self._hint(str(e))
            return False
        if not keep:
            self.set_mode("select")
            self._shape_key = None
        self._after_model_change(select=[b.id])
        self._hint(f"{SHAPE_NAMES[key]} added as building #{b.id} ({b.polygon.area:,.1f} m²) · Scale (S) resizes, "
                   "Move (M) moves, Push/Pull (P) the roof for the height, Curve (A) bends a wall")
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
    def _sketch_click(self, mode, x, y, ctrl=False):
        if mode in ROUND_MODES:
            return self._circle_click(x, y)
        if mode == "eraser":
            if hasattr(self, "_soften_click") and self._soften_click(x, y, ctrl):  # Ctrl softens, Alt unsoftens
                return True  # a line (ui/su_keys.py)
            if self.plotter.iren.interactor.GetShiftKey() and self._hide_at(x, y):  # SketchUp: Shift hides
                return True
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

    def _begin_eraser_drag(self, x, y) -> bool:
        """Left press in Eraser (without Ctrl/Alt/Shift): a click erases what is under it, a drag sweeps across
        guidelines, guide points and labels to erase every one it touches."""
        if self.click_mode != "eraser" or getattr(self, "is_presenting", False):
            return False
        iren = self.plotter.iren.interactor
        if iren.GetControlKey() or iren.GetShiftKey() or (hasattr(self, "_su_alt_held") and self._su_alt_held()):
            return False
        self._drag = {"kind": "eraser", "press": (float(x), float(y)), "last": (float(x), float(y)),
                      "moved": False, "erased": 0}
        return True

    def _eraser_drag_to(self, x, y):
        d = self._drag
        x, y = float(x), float(y)
        px, py = d["press"]
        if not d["moved"]:
            if abs(x - px) + abs(y - py) <= 4:
                return
            d["moved"] = True
        lx, ly = d["last"]
        dist = math.hypot(x - lx, y - ly)
        steps = max(1, min(64, int(math.ceil(dist / 4.0))))
        for k in range(1, steps + 1):
            sx = lx + (x - lx) * (k / steps)
            sy = ly + (y - ly) * (k / steps)
            for _ in range(8):  # several guides may cross at the same pixel
                if not (hasattr(self, "erase_label_at") and self.erase_label_at(sx, sy)):
                    break
                d["erased"] += 1
        d["last"] = (x, y)

    def _end_eraser_drag(self, d):
        if not d["moved"]:
            x, y = d["press"]
            ctrl = bool(self.plotter.iren.interactor.GetControlKey())
            QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))
            return
        if d["erased"] > 1:
            self.statusBar().showMessage(f"{d['erased']} item(s) erased (Ctrl+Z to undo)")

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
        if hit is not None and (hit.get("mid") is not None or hit.get("bid") is not None):
            if hasattr(self, "_hit_items"):  # a thing in a group: the whole group goes
                return self.delete_items(*self._hit_items(hit.get("bid"), hit.get("mid")))
            if hit.get("mid") is not None:
                return self.delete_items([], [hit["mid"]])
            return self.delete_items([hit["bid"]], [])
        self._hint("Click a building, model, sticker or text label to erase it")
        return False

    def _text_at(self, x, y):
        hit = self._pick(x, y, self.model_actors)
        mesh_p = hit[2] if hit is not None else None
        point = mesh_p if mesh_p is not None else self._ground_point(x, y)
        if getattr(self, "osnap_on", True) and hasattr(self, "pinpoint_pick_3d"):
            pp = self.pinpoint_pick_3d(x, y, hit=mesh_p, allow_face=True, show=False)
            if pp is not None:
                point = pp.point
        if point is None:
            return False
        text, ok = QtWidgets.QInputDialog.getText(self, "Text label", "Text:")
        if not ok or not text.strip():
            return False
        self.add_text_label(text, point)
        return True

    def add_text_label(self, text, point):
        self.project.add_annotation(text, point)
        self.render_annotations()
        self.statusBar().showMessage(f"Text '{text.strip()}' added (Ctrl+Z to undo)")

    def render_annotations(self, render=True):
        self.plotter.remove_actor("annotations", render=False)
        anns = getattr(self.project, "annotations", [])
        if anns:
            vs = self.view_style
            self.plotter.add_point_labels(np.array([a["point"] for a in anns], float), [a["text"] for a in anns],
                                          name="annotations", font_size=14, text_color=vs.label_text,
                                          shape_color=vs.label_bg, shape_opacity=0.92, show_points=True,
                                          point_color=SECTION_COLOUR, point_size=9, always_visible=True,
                                          reset_camera=False)
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------ Wall Line snapping & Push/Pull carving limit
    def _sketch_show_face_snap(self, fd, pt, label: str, extra_lines=None, label_pos=None, text=None):
        """Draw a crisp snap diamond on face *fd* at *pt* with its Endpoint / Midpoint / On Edge badge."""
        u, v = face_axes(fd["normal"])
        lift = np.asarray(fd["normal"], float) * 0.03
        c = np.asarray(pt, float) + lift
        r = 0.14
        marker = np.array([c + r * u, c + r * v, c - r * u, c - r * v, c + r * u], float)
        lines = [*(extra_lines or []), marker]
        pos = c if label_pos is None else np.asarray(label_pos, float)
        self._show_preview(lines, [pos], [label if text is None else text])

    def _line_point(self, fd, p, prev):
        """SketchUp-style Line snapping on building faces: Endpoint, Midpoint, On Edge, and On Face."""
        if fd is None or "solid" not in fd or "face" not in fd:
            return super()._line_point(fd, p, prev)
        poly, o, u, v, q = self._face_2d(fd, p)
        prev2 = None if prev is None else np.array([(prev - o) @ u, (prev - o) @ v])
        xy, kind, label = classify_face_line_snap(poly, prev2, (q.x, q.y), self._line_tol(fd), self._snap_step())
        fd["snap_label"] = label
        if xy is None:
            return None, None
        return o + xy[0] * u + xy[1] * v, kind

    def _face_preview(self, x, y):
        """Face drawing preview: adds live Endpoint / Midpoint / On Edge / Close markers & labels for Line on faces."""
        fd = getattr(self, "_face_draw", None)
        if fd is None or fd.get("mode") != "line":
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
        if closing:
            text = f"Close · {length:.2f} m"
            self._sketch_show_face_snap(fd, end, "Close", extra_lines=[pts], label_pos=(a + b) / 2.0, text=text)
        else:
            snap_label = fd.get("snap_label")
            if snap_label in ("Endpoint", "Midpoint", "On Edge"):
                text = f"{length:.2f} m · {snap_label}"
                self._sketch_show_face_snap(fd, end, snap_label, extra_lines=[pts], label_pos=(a + b) / 2.0, text=text)
            else:
                self._show_preview([pts], [(a + b) / 2.0], [f"{length:.2f} m"])

    def _sketch_face_push_limit(self, d, s0):
        """Cached inward Push/Pull opposite-wall carving limit (< 0) for a single-face drag, or None."""
        if "_push_limit" in d:
            return d["_push_limit"]
        limit = None
        if d.get("run", 1) <= 1 and not d.get("pushcopy", False):
            f = s0.face_at(d["pos"], d["normal"], tol=0.1)
            if f is not None:
                limit = s0.push_limit(f, d.get("push_dir"))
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
            t = snap(line_ray_param(d["pos"], d["dir"], o, ray))
            bid = d["ids"][0]
            s0 = prj.view_solid(bid, base=d["base"])
            limit = self._sketch_face_push_limit(d, s0)
            if limit is not None and t < 0 and t <= limit + 1e-4:
                try:
                    b0 = d["base"]["buildings"].get(bid) if d.get("base") else prj.building(bid)
                    if d.get("push_dir") is None and b0 is not None and b0.roof is not None:
                        v, f, k, s = prj.face_push_preview(bid, d["pos"], d["normal"], limit, base=d["base"],
                                                           soft=d.get("soft"), copy=d.get("pushcopy", False))
                        d["t"] = limit
                        d["sign"] = -1.0
                        d["limited"] = True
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
                prj.set_building_height(d["ids"][0], value, checkpoint=False)
                msg = f"Height set to {value:.2f} m"
            elif d["kind"] == "wall":
                value *= d.get("sign", 1.0)  # along the drag, as SketchUp (minus turns it round)
                prj.push_pull_wall(d["ids"][0], d["ring"], d["edge"], value, checkpoint=False, base=d["base"])
                d["t"] = value
                msg = f"Wall {'pushed out' if value >= 0 else 'pulled in'} exactly {abs(value):.2f} m"
            elif d["kind"] in ("face", "edge"):
                msg = self._face_drag_typed(d, value)
            elif d["kind"] in ("shape", "shapeturn"):  # a shape drawn on a face (ui/freerect.py)
                msg = self._shape_drag_typed(d, value)
            elif d["kind"] == "curve":
                prj.curve_wall(d["ids"][0], d["ring"], d["edge"], value, per_turn=self.circle_sides.value(),
                               checkpoint=False, base=d["base"])
                msg = f"Wall bent exactly {abs(value):.2f} m {'out' if value >= 0 else 'in'}"
            elif d["kind"] == "move":
                v = np.zeros(3)
                last = tuple(d.get("last", (1.0, 0.0)))[:3]  # (dx, dy), or (dx, dy, dz) after an Up-arrow lock
                v[:len(last)] = last
                v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-9 else np.array([1.0, 0.0, 0.0])
                prj.move_items(d["ids"], d.get("mids", []), float(v[0] * value), float(v[1] * value),
                               float(v[2] * value), checkpoint=False, base=d["base"])
                d["last"] = tuple(float(c * value) for c in v)
                msg = f"Moved exactly {value:.2f} m"
            elif d["kind"] == "rotate" and d.get("axis", "z") != "z":  # a tilt round red / green (ui/turntools.py)
                msg = self._tilt_typed(d, value)
            elif d["kind"] == "rotate":
                prj.rotate_items(d["ids"], d.get("mids", []), value, origin=tuple(d["origin"]), checkpoint=False,
                                 base=d["base"])
                d["angle"] = value
                msg = f"Turned exactly {value:.1f}°"
            else:
                if value <= 0:
                    raise ValueError("The scale factor must be more than 0")
                prj.scale_items(d["ids"], d.get("mids", []), value, origin=tuple(d["origin"]), checkpoint=False,
                                base=d["base"])
                msg = f"Scaled by exactly {value:g}"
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
            "roofs": sorted(int(i) for i in getattr(self, "hidden_roofs", ())),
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
                self.section = {"origin": np.asarray(sec["origin"], float), "normal": n}
            else:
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

    def _delete_scene(self, i):
        del self.project.scenes[i]
        self._current_scene = None
        self._refresh_scenes_bar(force=True)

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
