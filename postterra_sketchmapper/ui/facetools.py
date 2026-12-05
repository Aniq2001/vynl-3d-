"""SketchUp-style face tools and the one-click Auto 3D model, for the main window (a mixin like SketchTools).

* Rectangle started on a building's face draws on that face; the rectangle becomes a face of its own.
* Line (L): click an edge of a face, then another edge: the line splits the face. On open ground it draws a new
  building's outline instead (gui.py click_at), as SketchUp's Line closes into a face.
* Offset (F): click a face, move inwards and click (or type the distance): a copy of its outline inside it.
* Push/Pull on a face of a shaped building pushes that face (its neighbours at right angles stretch).
* Move near an edge of a shaped building raises that edge (a ridge line pulled up makes a gable roof).
* Auto 3D model: the scan becomes buildings with fitted roofs, scan colours, ground and trees (automodel.py).
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Point

from ..modeling import line_ray_param
from ..solid import Solid, face_axes

EDGE_PICK_PX = 8  # how near (screen pixels) the mouse must be to grab an edge with Move


class FaceTools:
    def _init_faces(self):
        self._face_draw = None  # the Rectangle / Line / Offset on a face under way: {"mode", "bid", "solid", ...}

    # ------------------------------------------------------------------ finding faces and edges
    def _face_under(self, x, y):
        """The building face under the mouse in a 3D view: {"bid", "solid", "face", "pos", "normal"} or None."""
        if self._in_plan(x, y):
            return None
        hit = self._model_hit(x, y)
        if hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            return None
        b = self.project.building(hit["bid"])
        if b is None or not getattr(self, "_loose", lambda _b: True)(b.id):  # shut inside a group
            return None
        s = b.solid if b.solid is not None else Solid.from_prism(b.polygon, b.base_z, b.roof_z)
        f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        n = s.normal(f)
        o = s.vertices[s.faces[f][0][0]]
        pos = np.asarray(hit["pos"], float)
        pos = pos - n * float(np.dot(pos - o, n))  # exactly on the face's plane
        return {"bid": b.id, "solid": s, "face": f, "pos": pos, "normal": n}

    def _on_face_plane(self, x, y, fd):
        o, d = self._display_ray(x, y)
        n = fd["normal"]
        denom = float(np.dot(d, n))
        if abs(denom) < 1e-9:
            return None
        t = float(np.dot(fd["pos"] - o, n)) / denom
        return o + t * d if t > 0 else None

    def _face_2d(self, fd, p):
        poly, o, u, v = fd["solid"].polygon2d(fd["face"])
        q = np.asarray(p, float) - o
        return poly, o, u, v, Point(float(q @ u), float(q @ v))

    def _snap_to_face_edge(self, fd, p):
        """The point on the face's edges nearest *p*, pulled onto a corner or an edge's middle when close."""
        poly, o, u, v, q = self._face_2d(fd, p)
        ring = poly.exterior
        s = ring.interpolate(ring.project(q))
        xy = np.asarray(ring.coords)
        mids = (xy[:-1] + xy[1:]) / 2
        cands = np.vstack([xy[:-1], mids])
        dist = np.hypot(cands[:, 0] - s.x, cands[:, 1] - s.y)
        k = int(np.argmin(dist))
        if dist[k] <= max(0.4, self._snap_step()):
            s = Point(*cands[k])
        return o + s.x * u + s.y * v

    def _edge_under(self, x, y, bid):
        """(a, b) end points of the shaped building's edge under the mouse (within a few pixels), or None."""
        b = self.project.building(bid)
        if b is None or b.solid is None:
            return None
        ren = self._view_at(x, y).renderer
        s = b.solid
        zmin = s.vertices[:, 2].min()

        def disp(p):
            ren.SetWorldPoint(*p, 1.0)
            ren.WorldToDisplay()
            return np.array(ren.GetDisplayPoint()[:2])

        m = np.array([x, y], float)
        best = None
        for i, j in s.edges():
            pa, pb = s.vertices[i], s.vertices[j]
            if pa[2] - zmin < 1e-6 and pb[2] - zmin < 1e-6:
                continue  # edges on the ground stay put
            da, db = disp(pa), disp(pb)
            d = db - da
            t = float(np.clip(np.dot(m - da, d) / max(np.dot(d, d), 1e-9), 0, 1))
            px = float(np.linalg.norm(m - (da + t * d)))
            if px <= EDGE_PICK_PX and (best is None or px < best[0]):
                best = (px, pa.copy(), pb.copy(), pa + t * (pb - pa))
        return None if best is None else best[1:]

    # ------------------------------------------------------------------ Rectangle on a face, Line, Offset
    def _face_rect_click(self, x, y):
        """Rectangle tool: True/False when the click was about a face, None to draw on the ground as before."""
        fd = self._face_draw
        if fd is None:
            if self._draw_pts:
                return None  # a rectangle on the ground is under way
            fd = self._face_under(x, y)
            if fd is None:
                return None
            fd.update(mode="rect", start=fd["pos"])
            self._face_draw = fd
            self._hint("Click the opposite corner on the same face, or type width,height · Esc cancels")
            return True
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return False
        return self._finish_face_rect(self._face_rect_size(fd, p))

    def _face_rect_size(self, fd, p):
        u, v = face_axes(fd["normal"])
        du, dv = float(np.dot(p - fd["start"], u)), float(np.dot(p - fd["start"], v))
        step = self._snap_step()
        if step:
            du, dv = round(du / step) * step, round(dv / step) * step
        return du, dv

    def _finish_face_rect(self, size):
        fd = self._face_draw
        du, dv = size
        if abs(du) < 0.01 or abs(dv) < 0.01:
            return False
        u, v = face_axes(fd["normal"])
        a = fd["start"]
        corners = [a, a + du * u, a + du * u + dv * v, a + dv * v]
        self._cancel_drawing()
        return self._face_edit(lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], corners),
                               f"{abs(du):.2f} × {abs(dv):.2f} m drawn on the face · Push/Pull (P) it in or out")

    def _face_tool_click(self, mode, x, y):
        """Line and Offset tools."""
        fd = self._face_draw
        if fd is None:
            fd = self._face_under(x, y)
            if fd is None:
                self._hint("Click on a face of a building" + (" (on one of its edges)" if mode == "line" else ""))
                return False
            fd["mode"] = mode
            if mode == "line":
                fd["start"] = self._snap_to_face_edge(fd, fd["pos"])
                self._hint("Click another edge of the same face · Esc cancels")
            else:
                self._hint("Move the mouse inwards and click, or type the distance · Esc cancels")
            self._face_draw = fd
            self._face_preview(x, y)
            return True
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return False
        if mode == "line":
            end = self._snap_to_face_edge(fd, p)
            self._cancel_drawing()
            return self._face_edit(lambda: self.project.split_face(fd["bid"], fd["pos"], fd["normal"],
                                                                   fd["start"], end),
                                   f"Face split by a {np.linalg.norm(end - fd['start']):.2f} m line · Move (M) the "
                                   "line up for a pitched roof, or Push/Pull (P) a part")
        d = self._offset_distance(fd, p)
        if not d:
            return False
        return self._finish_offset(d)

    def _offset_distance(self, fd, p):
        poly, o, u, v, q = self._face_2d(fd, p)
        if not poly.contains(q):
            return None
        d = float(poly.exterior.distance(q))
        step = self._snap_step()
        return round(d / step) * step if step else d

    def _finish_offset(self, d):
        fd = self._face_draw
        self._cancel_drawing()
        return self._face_edit(lambda: self.project.offset_face(fd["bid"], fd["pos"], fd["normal"], d),
                               f"Offset {d:.2f} m · Push/Pull (P) the inner face (a parapet, a frame, a roof light)")

    def _face_typed(self, text) -> bool:
        """A typed value for the face drawing under way: width,height for a rectangle, a distance for Offset."""
        fd = self._face_draw
        if fd is None:
            return False
        from .. import cad

        try:
            if fd["mode"] == "rect":
                parts = [cad.parse_length(t) for t in text.replace(";", ",").split(",")]
                if len(parts) != 2:
                    raise ValueError("Type the width and height, e.g. 3,2")
                return self._finish_face_rect(parts) or True
            if fd["mode"] == "offset":
                return self._finish_offset(cad.parse_length(text)) or True
        except ValueError as e:
            self.cmd_bar.log(str(e))
            return True
        return False

    def _face_preview(self, x, y):
        fd = self._face_draw
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return
        lift = fd["normal"] * 0.03  # just in front of the face
        if fd["mode"] == "rect":
            du, dv = self._face_rect_size(fd, p)
            u, v = face_axes(fd["normal"])
            a = fd["start"] + lift
            ring = np.array([a, a + du * u, a + du * u + dv * v, a + dv * v, a])
            self._show_preview([ring], [a + (du * u + dv * v) / 2], [f"{abs(du):.2f} × {abs(dv):.2f} m"])
        elif fd["mode"] == "line":
            end = self._snap_to_face_edge(fd, p)
            a, b = fd["start"] + lift, end + lift
            self._show_preview([np.vstack([a, b])], [(a + b) / 2], [f"{np.linalg.norm(b - a):.2f} m"])
        else:
            d = self._offset_distance(fd, p)
            if not d:
                return
            poly, o, u, v, _q = self._face_2d(fd, p)
            inner = poly.buffer(-d, join_style="mitre", mitre_limit=10.0)
            rings = []
            for g in getattr(inner, "geoms", [inner]):
                if not g.is_empty:
                    xy = np.asarray(g.exterior.coords)
                    rings.append(o + lift + xy[:, :1] * u + xy[:, 1:2] * v)
            if rings:
                self._show_preview(rings, [rings[0][0]], [f"Offset {d:.2f} m"])

    def _face_edit(self, fn, msg):
        try:
            b = fn()
        except ValueError as e:
            self._hint(str(e))
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=[b.id])
        self._hint(msg)
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ drags: Push/Pull a face, Move an edge
    def _begin_face_drag(self, hit, b):
        """Push/Pull on a shaped building: the face under the mouse, along its normal."""
        s = b.solid
        f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        n = s.normal(f)
        return {"kind": "face", "ids": [b.id], "pos": np.asarray(hit["pos"], float), "normal": n, "dir": n}

    def _begin_edge_drag(self, x, y, hit):
        """Move near an edge of a shaped building: raise or lower that edge."""
        e = self._edge_under(x, y, hit["bid"])
        if e is None:
            return None
        a, b, at = e
        return {"kind": "edge", "ids": [hit["bid"]], "a": a, "b": b, "pos": at, "dir": np.array([0.0, 0.0, 1.0])}

    def _face_drag_update(self, d, o, ray, snap):
        prj = self.project
        t = snap(line_ray_param(d["pos"], d["dir"], o, ray))
        if d["kind"] == "face":
            prj.push_pull_face(d["ids"][0], d["pos"], d["normal"], t, checkpoint=False, base=d["base"])
            if t:
                d["sign"] = 1.0 if t > 0 else -1.0  # a typed distance goes the way the face was dragged
            return f"Face {'pulled out' if t >= 0 else 'pushed in'} {abs(t):.2f} m · type a distance to make it exact"
        prj.move_edge(d["ids"][0], d["a"], d["b"], (0.0, 0.0, t), checkpoint=False, base=d["base"])
        return f"Edge {'raised' if t >= 0 else 'lowered'} {abs(t):.2f} m · type a height to make it exact"

    def _face_drag_typed(self, d, value):
        if d["kind"] == "face":
            value *= d.get("sign", 1.0)  # as SketchUp: along the drag (a face dragged in goes in), minus turns it
            self.project.push_pull_face(d["ids"][0], d["pos"], d["normal"], value, checkpoint=False, base=d["base"])
            return f"Face {'pulled out' if value >= 0 else 'pushed in'} exactly {abs(value):.2f} m"
        self.project.move_edge(d["ids"][0], d["a"], d["b"], (0.0, 0.0, value), checkpoint=False, base=d["base"])
        return f"Edge raised exactly {value:.2f} m"

    # ------------------------------------------------------------------ Auto 3D model
    def auto_model(self):
        prj = self.project
        if not prj.is_point_cloud:
            return self.error("Auto 3D model works on point clouds: open a LAS, LAZ, XYZ, PTS or BIN scan first. "
                              "(For a mesh, use Find outlines.)")
        if self.is_presenting:
            self.leave_present()
        self.cancel_command(quiet=True)
        self.run_task("Making the 3D model from the scan…", lambda: prj.auto_model(), self._auto_model_done)

    def _auto_model_done(self, report):
        self.selected_models, self.hidden_models = set(), set()
        if hasattr(self, "show_points"):
            self.show_points.setChecked(False)  # the model in front; P shows the scan again
        self._after_model_change()
        self.reset_view()
        roofs = ", ".join(f"{n} {k}" for k, n in sorted(report["roofs"].items(), key=lambda kv: -kv[1]))
        parts = [f"{report['blocks']} building(s)"]
        if roofs:
            parts.append(f"roofs: {roofs}")
        if report.get("shaped"):
            parts.append(f"{report['shaped']} with their own roof faces (Push/Pull and Move work on them)")
        if report["trees"]:
            parts.append(f"{report['trees']} tree(s)")
        msg = "Auto 3D model: " + " · ".join(parts)
        self.cmd_bar.log(msg + f" (points every {report['spacing']:.2f} m, cell {report['cell']:.2f} m)")
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        self._hint("Shape it further like SketchUp: draw on a face with Rectangle or Line, then Push/Pull (P) or "
                   "Move (M) it. The ground and trees are on their own layers.")

    # ------------------------------------------------------------------ commands
    def _cmd_line(self):
        self.set_mode("line")

    def _cmd_inset(self):
        self.set_mode("offset")

    def _cmd_auto(self):
        self.auto_model()

    def _cmd_block(self):
        from ..cad import CadInputError

        bids, _mids = yield from self._select_step("buildings")
        shaped = [i for i in bids
                  if self.project.building(i) is not None and self.project.building(i).solid is not None]
        if not shaped:
            raise CadInputError("BLOCK works on shaped buildings (sloping roofs or face edits): select one first")
        for bid in shaped:
            self.project.make_block(bid)
        self._items_after_change(shaped, [], f"{len(shaped)} building(s) back to plain blocks")
