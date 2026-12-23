"""Rectangle, Circle, Equal-sided Polygon and the arcs on a chosen plane (a part of the main window).

An arrow key before the first click chooses the plane the shape stands on (Right: square to red, Left: square to green,
Up: level), shown by its colour. The shape is then a flat face that stands alone; an open arc is a line (face_make.py,
lines3d.py). The Rectangle, Circle, Polygon and the others make a flat face on the ground, too, as SketchUp does: it is a
block only when Push/Pull pulls it up (or at once, when New height is set to more than 0).

The 2 Point Arc (ui/arc_two.py) is drawn by the same steps."""
from __future__ import annotations

import math

import numpy as np
import shapely

from .. import cad, lines3d
from .arc3 import arc_through
from .arc_two import ARC2, TwoPointArc
from .sketchup_draw_tools import center_arc_points
from .sketchup_extras import ARROW_AXES, project_to_display
from .sketchup_tools import parse_angle
from .su_keys import parse_radius, parse_segments

PLANE_MODES = ("rect", "circle", "ngon", "arc_center", "pie", "arc3", ARC2)
PLANE_COLOUR = {"x": "#e11d48", "y": "#16a34a", "z": "#2563eb"}
PLANE_WORDS = {"x": "upright, square to the red axis", "y": "upright, square to the green axis", "z": "level"}
FREE_COLOUR = "#00e5ff"
NAMES = {"rect": "Rectangle", "circle": "Circle", "ngon": "Equal-sided Polygon", "arc_center": "Arc", "pie": "Pie",
         "arc3": "3 Point Arc", ARC2: "2 Point Arc"}
FIRST = {"rect": "Click the opposite corner, or type its size like 3,2",
         "circle": "Click how big it is, or type the radius", "ngon": "Click how big it is, or type the radius",
         "arc_center": "Click where the arc starts, or type the radius",
         "pie": "Click where the slice starts, or type the radius", "arc3": "Click a point the arc goes through",
         ARC2: "Click the other end, or type how far it is"}
SECOND = {"arc_center": "Click where the arc ends, or type the angle",
          "pie": "Click where the slice ends, or type the angle", "arc3": "Click where the arc ends",
          ARC2: "Pull the middle out and click, or type how far out · 5r: the radius"}
MAX_PIECES = 720


class PlaneDraw(TwoPointArc):
    START = "_install_plane_draw"
    _pd_axis = None  # the plane an arrow key chose for the next shape
    _pd = None  # a shape under way on such a plane, or a 2 Point Arc
    _pd_tool = None

    def _install_plane_draw(self) -> tuple:
        return self._arc2_command()

    # ------------------------------------------------------------------ the arrow keys
    def _pd_free(self) -> bool:
        """No shape is under way in the tool."""
        return not (self._draw_pts or self._circle_center is not None or self._face_draw is not None
                    or getattr(self, "_su_state", None) is not None)

    def arrow_lock(self, key) -> bool:
        if (self.click_mode in PLANE_MODES and key in ARROW_AXES and not self.is_presenting
                and not self.command_running and self._drag is None and (self._pd is not None or self._pd_free())):
            return self._pd_choose(ARROW_AXES[key])
        return super().arrow_lock(key)

    def _pd_choose(self, axis) -> bool:
        if axis == self._pd_axis:
            axis = None
        st, self._pd_axis = self._pd, axis
        if st is not None and len(st["pts"]) == 1:
            if axis is None and st["mode"] != ARC2:
                self._pd_drop()
            else:
                st["axis"], st["face"] = axis, None
        name = NAMES[self.click_mode]
        self.statusBar().showMessage(
            f"{name}: drawing plane free (on the face or the ground under the mouse)" if axis is None else
            f"{name}: drawing plane locked: {PLANE_WORDS[axis]} · the same arrow again (or Down) frees it")
        if axis is None and self._pd is None:
            self._cancel_drawing()
        elif getattr(self, "_last_mouse", None) is not None:
            self._su_draw_move(*self._last_mouse)
        return True

    # ------------------------------------------------------------------ points on the plane
    def _pd_axes(self, axis) -> tuple:
        """(u, v, n) of a plane: its two directions and what it is square to."""
        red, green, up = (self._md_axis(k) for k in "xyz")
        return {"x": (green, up, red), "y": (red, up, -green), "z": (red, green, up)}[axis]

    def _pd_frame(self, st) -> tuple:
        if st["axis"] is not None:
            return self._pd_axes(st["axis"])
        if st["face"] is None:
            return self._pd_axes("z")
        from ..solid import face_axes

        n = np.asarray(st["face"]["normal"], float)
        return (*face_axes(n), n)

    def _pd_point(self, x, y, st=None):
        """The point under the mouse: where a first click starts, or on the plane of the shape *st*."""
        if st is None:
            got = self._md_point(x, y)
            return None if got is None else np.asarray(got[0], float)
        u, v, n = self._pd_frame(st)
        o = st["pts"][0]
        if self._in_plan(x, y):
            p = self._plan_point(x, y, st["pts"][-1])
            p = None if p is None else np.array([p[0], p[1], o[2]], float)
        else:
            hit = self.pinpoint_pick_3d(x, y, base=st["pts"][-1], allow_face=False)
            if hit is not None and hit.kind not in ("on_face", "on_edge") \
                    and abs(float((np.asarray(hit.point, float) - o) @ n)) < 1e-3:
                p = np.asarray(hit.point, float)
                return p - n * float((p - o) @ n)
            p = self._plane_point_n(*self._display_ray(x, y), o, n)
        if p is None or float(np.linalg.norm(p - o)) > 1e4:
            return None
        w = p - o
        return o + u * self._md_stepped(float(w @ u)) + v * self._md_stepped(float(w @ v))

    def _pd_metres(self, x, y, p) -> float:
        """Metres in one screen pixel at *p*."""
        ren = self._renderer_at(x, y)
        cam = ren.GetActiveCamera()
        right = np.cross(np.asarray(cam.GetDirectionOfProjection(), float), np.asarray(cam.GetViewUp(), float))
        right /= max(float(np.linalg.norm(right)), 1e-9)
        xy, _front = project_to_display(ren, np.array([p, np.asarray(p, float) + right]))
        return 1.0 / max(float(np.linalg.norm(xy[1] - xy[0])), 1e-6)

    # ------------------------------------------------------------------ clicks
    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        mode = self.click_mode
        if mode not in PLANE_MODES or self._axes_pick is not None or self._placing is not None:
            return False
        if mode != ARC2 and self._pd is None and (self._pd_axis is None or not self._pd_free() or self._in_plan(x, y)):
            return False
        self._last_mouse = (x, y)
        self._pd_click(x, y)
        return True

    def _pd_click(self, x, y):
        st = self._pd
        if st is not None and (st["project"] is not self.project or st["mode"] != self.click_mode or "corner" in st):
            st = self._pd = None
        if self.click_mode == ARC2 and self._arc2_again(x, y):
            return
        if st is None:
            return self._pd_start(x, y)
        if st["mode"] == ARC2 and len(st["pts"]) == 2:
            self._arc2_bow(st, x, y)
            self._arc2_finish(st)
            return
        p, kind = self._pd_next(st, x, y)
        if p is not None:
            self._pd_add(st, p, kind)

    def _pd_start(self, x, y):
        fd = None if self._pd_axis or self._in_plan(x, y) else self._face_under(x, y)
        kind = None
        if fd is not None:
            p, kind = self._line_point(fd, fd["pos"], None)
            p = fd["pos"] if p is None else p
        elif self._in_plan(x, y):
            p = self._plan_point(x, y)
        else:
            p = self._pd_point(x, y)
        if p is None:
            self._hint("Click on the ground, a building or a model")
            return
        self._pd = {"mode": self.click_mode, "project": self.project, "axis": self._pd_axis, "face": fd,
                    "pts": [np.asarray(p, float)], "kinds": [kind], "h": None}
        self._hint(FIRST[self.click_mode] + " · Esc cancels")

    def _pd_next(self, st, x, y) -> tuple:
        if st["face"] is not None:
            p = self._on_face_plane(x, y, st["face"])
            return (None, None) if p is None else self._line_point(st["face"], p, st["pts"][-1])
        return self._pd_point(x, y, st), None

    def _pd_add(self, st, p, kind=None):
        p = np.asarray(p, float)
        if min(float(np.linalg.norm(p - q)) for q in st["pts"]) < 1e-3:
            return
        mode = st["mode"]
        if mode in ("rect", "circle", "ngon"):
            self._pd_finish(self._pd_ring(st, p), True)
            return
        if len(st["pts"]) == 1:
            st["pts"].append(p)
            st["kinds"].append(kind)
            self._hint(SECOND[mode] + " · Esc cancels")
            return
        line = self._pd_arc(st, p)
        if line is None:
            self._hint("Those points are on a straight line: click the last one off the line")
            return
        self._pd_finish(line, mode == "pie")

    # ------------------------------------------------------------------ the shapes
    def _pd_ring(self, st, p) -> np.ndarray:
        """The corners of a rectangle, circle or polygon from its first point to *p*."""
        u, v, _n = self._pd_frame(st)
        o = st["pts"][0]
        w = np.asarray(p, float) - o
        du, dv = float(w @ u), float(w @ v)
        if st["mode"] == "rect":
            return np.array([o, o + u * du, o + u * du + v * dv, o + v * dv])
        sides = int((self.ngon_sides if st["mode"] == "ngon" else self.circle_sides).value())
        a = math.atan2(dv, du) + 2.0 * math.pi * np.arange(sides) / sides
        return o + math.hypot(du, dv) * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)

    def _pd_arc(self, st, end):
        """The points of an arc tool's shape with its last point *end* (or its angle), or None."""
        _u, _v, n = self._pd_frame(st)
        a, b = st["pts"][0], st["pts"][1]
        turn = int(self.circle_sides.value())
        if st["mode"] == "arc3":
            got = arc_through(a, b, end, self._arc3_pieces, turn)
            return None if got is None else np.vstack([a, got[0]])
        pts, _r, sweep = center_arc_points(a, b, end, normal=n, pieces=self._su_draw_pieces, per_turn=turn)
        if len(pts) < 2 or abs(sweep) < 0.01:
            return None
        return np.vstack([a, pts]) if st["mode"] == "pie" and abs(sweep) < 359.5 else pts

    def _pd_drop(self):
        self._pd = None
        self._cancel_drawing()

    def _pd_finish(self, pts, closed: bool) -> bool:
        """The shape becomes a face that stands alone, or an open arc a line. One undo step (ui/more_drawing.py)."""
        pts = np.asarray(pts, float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if np.linalg.norm(hi - lo) < 0.02 or (closed and int(np.sum(hi - lo > 0.005)) < 2):
            self._hint("That is too small: click further away")
            return False
        self._pd = None
        n = len(self.project._undo)
        last = self.project._undo[-1] if n else None
        self._md_state = {"mode": "line3d", "project": self.project, "pts": list(pts), "lock": None, "way": None}
        self._md_finish_line(closed)
        return bool(self.project._undo) and self.project._undo[-1] is not last

    def _flat_z(self, xy) -> float:
        """How high a flat face is drawn at plan point *xy*: on the ground, or just over a ground photo lying on it."""
        z = float(self.project.ground_z(xy))
        photo = self._ground_overlay_z(z, lift=0.001)
        return photo if 0.0015 < photo - z < 0.02 else z  # (line_erase.settled_block puts it on the ground again)

    def _flat_face(self, poly) -> bool:
        """gui._create_building with New height 0: the outline as a flat face on the ground, to pull up later."""
        from .. import overlap

        prj, c = self.project, poly.representative_point()
        z = self._flat_z((c.x, c.y))
        stacked_on = None
        cand = overlap.collider_from_polygon(poly, z, z, name="Face", kind="model")
        if cand is not None:
            # For plain rings, auto_face splits/cuts coplanar drawn faces cleanly; always block overlap with
            # buildings & 3D models (and for rings with holes, check all colliders since add_face does not cut).
            cols = self._overlap_colliders(include_drawn_faces=bool(poly.interiors))
            ok, resolved_z, ref = overlap.resolve_placement(cand, cols, allow_stack=True)
            if not ok:
                self._overlap_notify_blocked(ref)
                return False
            if ref is not None:
                z = resolved_z
                stacked_on = ref

        def at(ring):
            xy = np.asarray(ring.coords, float)[:-1, :2]
            return np.column_stack([xy, np.full(len(xy), z)])

        if poly.interiors:  # a ready shape with a courtyard
            from shapely.geometry import Polygon

            from .. import face_make

            plane = face_make.plane_of(at(poly.exterior))
            prj.checkpoint()
            m = face_make.add_face(prj, plane, Polygon(plane.flat(at(poly.exterior)),
                                                       [plane.flat(at(r)) for r in poly.interiors]))
            self._md_done([m.id], "Face made")
            ok = True
        else:
            ok = self._pd_finish(at(poly.exterior), True)
        if ok:
            if stacked_on is not None:
                said = f"{overlap.stacked_msg(stacked_on)} · {poly.area:,.1f} m² flat face · Push/Pull (P) pulls it up"
            else:
                said = f"{poly.area:,.1f} m² drawn flat on the ground · Push/Pull (P) pulls it up into a block"
            self._hint(said)
            self.statusBar().showMessage(said + " · Ctrl+Z to undo")
        return ok

    def _poly_meets_face(self) -> bool:
        """The Polygon's corners so far go from one drawn flat face (or line) to another place on one: as in SketchUp,
        they cut the face in two there, or close a new face against it. False: it goes on."""
        from .. import face_make

        pts = self._draw_pts
        if self.new_h.value() or len(pts) < 2:
            return False
        prj, z = self.project, None
        ends = np.array([pts[0], pts[-1]], float)
        hidden = self._hidden_now()[1] | set(self.outside_context()[1])
        for _m, plane, poly in face_make._own_faces(prj, hidden):
            if abs(float(plane.n[2])) < 0.99999:
                continue
            q = plane.flat(np.column_stack([ends, np.full(2, plane.origin[2])]))
            if all(poly.boundary.distance(shapely.Point(p)) <= face_make.TOUCH for p in q):
                z = float(plane.origin[2])
                break
        if z is None:
            return False
        before = (list(prj._undo), list(prj._redo), prj._rev)
        prj.checkpoint()
        got = face_make.auto_face(prj, np.column_stack([np.array(pts, float), np.full(len(pts), z)]), False, hidden)
        if got is None or not got["faces"]:
            prj._undo[:], prj._redo[:], prj._rev = before  # nothing changed
            return False
        from .. import overlap

        ok_ov, _dz_ov, ref_ov = overlap.check_new_items(
            prj, [], got["faces"], allow_stack=False, hidden=self._overlap_hidden()
        )
        if not ok_ov:
            prj.undo()
            prj._undo[:], prj._redo[:], prj._rev = before
            self._cancel_drawing()
            self._overlap_notify_blocked(ref_ov)
            return True
        self._cancel_drawing()
        self._md_done(got["faces"], "The line cut the face in two" if got["what"] == "split" else "Face made")
        self._hint("The line cut the face in two · Push/Pull (P) pulls one part up" if got["what"] == "split" else
                   "Face drawn · Push/Pull (P) pulls it up into a block")
        return True

    # ------------------------------------------------------------------ the mouse moving
    def _su_draw_move(self, x, y) -> bool:
        st = self._pd
        if self.click_mode not in PLANE_MODES or (
                st is None and (self._pd_axis is None or not self._pd_free() or self._in_plan(x, y))):
            return super()._su_draw_move(x, y)
        if st is None:
            self._pd_show_plane(x, y)
            return True
        if st["project"] is not self.project:
            self._pd_drop()
            return True
        pts, colour = st["pts"], PLANE_COLOUR.get(st["axis"], FREE_COLOUR)
        if "corner" in st:
            return True
        if st["mode"] == ARC2 and len(pts) == 2:
            self._arc2_show(st, self._arc2_bow(st, x, y), colour)
            return True
        p, _kind = self._pd_next(st, x, y)
        if p is None or float(np.linalg.norm(p - pts[-1])) < 1e-6:
            return True
        far = float(np.linalg.norm(p - pts[-1]))
        st["way"] = (p - pts[-1]) / far
        if st["mode"] in ("rect", "circle", "ngon"):
            ring = self._pd_ring(st, p)
            u, v, _n = self._pd_frame(st)
            w = p - pts[0]
            label = f"{abs(float(w @ u)):.2f} × {abs(float(w @ v)):.2f} m" if st["mode"] == "rect" \
                else f"r = {far:.2f} m"
            self._show_preview([np.vstack([ring, ring[:1]])], [(p + pts[0]) / 2.0], [label], color=colour)
        elif len(pts) == 1:
            self._show_preview([np.array([pts[0], p])], [(p + pts[0]) / 2.0], [f"{far:.2f} m"], color=colour)
        else:
            line = self._pd_arc(st, p)
            if line is not None:
                line = np.vstack([line, line[:1]]) if st["mode"] == "pie" else line
                self._show_preview([line], [p], [f"{lines3d.run_length(line):.2f} m"], color=colour)
        return True

    def _pd_show_plane(self, x, y):
        """A little square at the mouse, in the plane the shape will be on."""
        p = self._pd_point(x, y)
        if p is None:
            return
        u, v, _n = self._pd_axes(self._pd_axis)
        r = 2.5 * self._er_px() * self._pd_metres(x, y, p)
        ring = p + r * np.array([-u - v, u - v, u + v, v - u, -u - v])
        self._show_preview([ring], [p], [PLANE_WORDS[self._pd_axis]], color=PLANE_COLOUR[self._pd_axis])

    # ------------------------------------------------------------------ typed values
    def _su_draw_typed(self, text) -> bool:
        mode, text = self.click_mode, str(text).strip()
        if mode == ARC2 or (self._pd is not None and mode in PLANE_MODES):
            try:
                return self._pd_typed(mode, self._pd, text)
            except ValueError as e:  # (CadInputError is one)
                self._md_say(str(e))
                return True
        return super()._su_draw_typed(text)

    def _pd_typed(self, mode, st, text) -> bool:
        if parse_segments(text) is not None:
            return self._pd_pieces(mode, max(1, min(int(parse_segments(text)), MAX_PIECES)))
        if st is None or text[:1].isalpha():
            return False
        pts, r = st["pts"], parse_radius(text)
        if "corner" in st:
            return self._arc2_round(st["corner"], self._pd_size(r if r is not None else text))
        if len(pts) == 2:
            if mode == ARC2:
                return self._arc2_typed(st, text, r)
            angle = parse_angle(text)
            line = None if angle is None or mode == "arc3" else self._pd_arc(st, float(angle))
            if line is None:
                raise ValueError("Click where the arc ends" if mode == "arc3" else "Type the angle, like 90")
            self._pd_finish(line, mode == "pie")
            return True
        u, v, _n = self._pd_frame(st)
        if mode == "rect":
            parts = [cad.parse_length(t) for t in text.replace(";", ",").split(",")]
            if len(parts) != 2 or min(abs(p) for p in parts) < 0.01:
                raise ValueError("Type the two sizes, like 3,2")
            way = st.get("way", np.zeros(3))
            su, sv = (-1.0 if float(way @ k) < -1e-9 else 1.0 for k in (u, v))
            self._pd_finish(self._pd_ring(st, pts[0] + u * su * parts[0] + v * sv * parts[1]), True)
            return True
        size, way = self._pd_size(r if r is not None else text), st.get("way")
        if way is None and mode in (ARC2, "arc3"):
            raise ValueError("Move the mouse to show which way, then type the length")
        self._pd_add(st, pts[0] + (u if way is None else way) * size, "inside")
        return True

    def _pd_pieces(self, mode, k) -> bool:
        if mode == ARC2:
            self._arc2_pieces = k
        elif mode == "arc3":
            self._arc3_pieces = k
        elif mode in ("arc_center", "pie"):
            self._su_draw_pieces = k
        elif mode in ("circle", "ngon"):
            (self.ngon_sides if mode == "ngon" else self.circle_sides).setValue(k)
        else:
            return False
        self._md_say(f"{k} pieces" if mode not in ("circle", "ngon") else f"{k} sides")
        if self._pd is not None and getattr(self, "_last_mouse", None) is not None:
            self._su_draw_move(*self._last_mouse)
        return True

    @staticmethod
    def _pd_size(value) -> float:
        size = cad.parse_length(value) if isinstance(value, str) else float(value)
        if not math.isfinite(size) or size < 1e-3:
            raise ValueError("Type a size of more than 0")
        return size

    # ------------------------------------------------------------------ Esc, changing tools, undo
    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._pd is not None)

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._pd = None
        if mode != self._pd_tool:
            self._pd_axis = None
        self._pd_tool = mode

    def _cut_interrupted(self) -> bool:
        if super()._cut_interrupted():
            return True
        st = self._pd
        if st is None:
            return False
        self._pd_drop()
        return st["project"] is self.project
