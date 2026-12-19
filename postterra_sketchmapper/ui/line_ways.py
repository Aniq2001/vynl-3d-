"""The Line tool's Up and Down arrows (a part of the main window).

Up draws straight up: on an upright wall the line stays on the wall; anywhere else the 3D Line takes over from the last
point, as a building's outline lies on the ground. Down holds the next piece parallel to the edge under the mouse, Down
again square to it, and once more lets go."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from .. import cad
from .sketchup_extras import ARROW_AXES, project_to_display

MAGENTA = "#d946ef"
NEAR = 1.5  # times the eraser's few pixels: this near an edge is on it


class LineWays:
    _edge_way_dir = None  # the direction the next piece is held to
    _edge_way_kind = None  # "parallel", "square" or "up"
    _edge_way_at = None  # how many points the line had then: it lasts one piece

    def arrow_lock(self, key) -> bool:
        if (self.click_mode in ("line", "poly") and not self.is_presenting and not self.command_running
                and self._drag is None and getattr(self, "_il", None) is None):  # (a Line on the ground: inge_line.py)
            axis = ARROW_AXES.get(key, key)
            if axis == "z":
                return self._line_up()
            if axis is None and self._line_down():
                return True
            self._edge_way_off()
        return super().arrow_lock(key)

    def _edge_way_off(self):
        if self._edge_way_dir is not None and self._draw_pts:
            self._infer_lock = None
        self._edge_way_dir = self._edge_way_kind = self._edge_way_at = None

    def _line_count(self) -> int:
        fd = self._face_draw
        return len(fd["path"]) if fd is not None and fd.get("mode") == "line" else len(self._draw_pts)

    def _line_up(self) -> bool:
        fd = self._face_draw
        if fd is not None and fd.get("mode") == "line":
            if abs(float(np.asarray(fd["normal"], float)[2])) < 0.05:
                if self._edge_way_kind == "up":
                    self._edge_way_off()
                    self.statusBar().showMessage("The line goes any way")
                else:
                    self._edge_way_dir, self._edge_way_kind = np.array([0.0, 0.0, 1.0]), "up"
                    self._edge_way_at = self._line_count()
                    self.statusBar().showMessage("Straight up or down the wall · Up again lets go")
                self._line_again()
                return True
            pts = [np.asarray(p, float) for p in fd["path"]]
        elif self._draw_pts:
            z = float(self.project.ground_z())
            pts = [np.array([p[0], p[1], z], float) for p in self._draw_pts]
        else:
            self.statusBar().showMessage("Click the first point, then Up draws straight up")
            return True
        mouse = getattr(self, "_last_mouse", None)
        self._edge_way_off()
        self._cancel_drawing()
        self._tool_chosen("line3d")
        for p in pts:
            self._md_line_add(p)
        self._md_state["lock"], self._md_state["way"] = "z", np.array([0.0, 0.0, 1.0])
        if mouse is not None:
            self._md_line_move(*mouse)
        self.statusBar().showMessage("3D Line: straight up · click, or type the height · Enter ends the line")
        return True

    def _line_again(self):
        if getattr(self, "_last_mouse", None) is not None and (self._draw_pts or self._face_draw is not None):
            self._update_preview(*self._last_mouse)

    # ------------------------------------------------------------------ Down: along an edge, then square to it
    def _edge_dir_under(self, x, y):
        """The direction of the edge (of anything shown) under the mouse, or None."""
        snap = self._pp_scene_near(x, y)
        A, B = np.asarray(snap.edges_a, float), np.asarray(snap.edges_b, float)
        if not len(A):
            return None
        ren = self._renderer_at(x, y)
        (pa, fa), (pb, fb) = project_to_display(ren, A), project_to_display(ren, B)
        d, m = pb - pa, np.array([x, y], float)
        t = np.clip(np.einsum("ij,ij->i", m - pa, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-9), 0.0, 1.0)
        gap = np.where(fa & fb, np.linalg.norm(m - (pa + t[:, None] * d), axis=1), np.inf)
        k = int(np.argmin(gap))
        if gap[k] > NEAR * self._er_px():
            return None
        w = B[k] - A[k]
        return w / max(float(np.linalg.norm(w)), 1e-12)

    def _edge_way_next(self, normal) -> str | None:
        """The kind now on ("parallel", "square"), "" when it was let go, None when there is no edge to follow."""
        if self._edge_way_kind == "parallel":
            w = np.cross(normal, self._edge_way_dir)
            size = float(np.linalg.norm(w))
            if size > 1e-6:
                self._edge_way_dir, self._edge_way_kind = w / size, "square"
                return "square"
        if self._edge_way_kind is not None:
            self._edge_way_off()
            return ""
        mouse = getattr(self, "_last_mouse", None)
        w = None if mouse is None else self._edge_dir_under(*mouse)
        if w is None:
            return None
        self._edge_way_dir, self._edge_way_kind = w, "parallel"
        return "parallel"

    def _edge_way_say(self, kind):
        self.statusBar().showMessage({"": "The line goes any way",
                                      "parallel": "Parallel to that edge · Down again: square to it",
                                      "square": "Square to that edge · Down again lets go"}[kind])

    def _line_down(self) -> bool:
        fd = self._face_draw
        on_face = fd is not None and fd.get("mode") == "line"
        if self._axis_lock is not None or not (on_face or self._draw_pts):
            return False
        kind = self._edge_way_next(np.asarray(fd["normal"], float) if on_face else np.array([0.0, 0.0, 1.0]))
        if kind is None:
            return False
        if kind and not on_face:
            from ..inference import InferenceLock

            w = self._edge_way_dir[:2]
            if float(np.hypot(*w)) < 1e-6:
                self._edge_way_off()
                self.statusBar().showMessage("That edge goes straight up: press Up to draw that way")
                return True
            w = w / float(np.hypot(*w))
            o = np.asarray(self._draw_pts[-1], float)[:2]
            self._infer_lock = InferenceLock((float(o[0]), float(o[1])), (float(w[0]), float(w[1])), kind,
                                             kind.title(), MAGENTA)
        self._edge_way_at = self._line_count()
        self._edge_way_say(kind)
        self._line_again()
        return True

    def _su_draw_move(self, x, y) -> bool:
        if self._edge_way_at is not None and self._line_count() != self._edge_way_at:  # it lasted one piece
            self._edge_way_off()
        return super()._su_draw_move(x, y)

    def _line_point(self, fd, p, prev):
        """Where a Line on a face goes: held to the direction Up or Down chose, it ends where that meets an edge."""
        if (self._edge_way_dir is None or prev is None or self.click_mode != "line"
                or self._edge_way_at != self._line_count()):
            return super()._line_point(fd, p, prev)
        poly, o, u, v = fd["solid"].polygon2d(fd["face"])
        w = np.array([self._edge_way_dir @ u, self._edge_way_dir @ v])
        size = float(np.hypot(*w))
        if size < 1e-6:
            return super()._line_point(fd, p, prev)
        w = w / size
        a = np.array([(prev - o) @ u, (prev - o) @ v])
        t = float((np.array([(p - o) @ u, (p - o) @ v]) - a) @ w)
        x0, y0, x1, y1 = poly.bounds
        far = 4.0 * max(x1 - x0, y1 - y0, 1.0)
        way = -1.0 if t < 0 else 1.0
        ray = LineString([a + w * way * 1e-6, a + w * way * far])
        hits = [float((h - a) @ w) for h in shapely.get_coordinates(ray.intersection(poly.boundary))]
        hits = sorted((h for h in hits if abs(h) > 1e-4), key=abs)
        tol, kind = self._line_tol(fd), "inside"
        if hits and (abs(t) > abs(hits[0]) or abs(t - hits[0]) <= tol):
            t, kind = hits[0], "edge"
        else:
            t = self._md_stepped(t)
        q = a + w * t
        if abs(t) < 1e-6 or not poly.buffer(1e-6).covers(Point(*q)):
            return None, None
        return o + q[0] * u + q[1] * v, kind

    def _face_line_length(self, fd, text):
        """su_keys.py: a typed length, along the direction the line is held to."""
        if self._edge_way_dir is None or self._edge_way_at != self._line_count():
            return super()._face_line_length(fd, text)
        try:
            size = cad.parse_length(text)
        except cad.CadInputError:
            return None
        n = np.asarray(fd["normal"], float)
        w = self._edge_way_dir - n * float(self._edge_way_dir @ n)
        p = None if getattr(self, "_last_mouse", None) is None else self._on_face_plane(*self._last_mouse, fd)
        if p is not None and float((p - fd["path"][-1]) @ w) < 0:
            w = -w
        long = float(np.linalg.norm(w))
        if long < 1e-6 or size <= 0:
            self._hint("Type a length above 0")
            return True
        q = np.asarray(fd["path"][-1], float) + w / long * size
        self._edge_way_off()
        self._line_click(fd, q)
        return True

    def _line3d_down(self, st) -> bool:
        """more_drawing.arrow_lock: Down in the 3D Line. False when there is no edge to follow."""
        if st["lock"] not in (None, "edge"):
            return False
        if st["lock"] is None:
            self._edge_way_dir = self._edge_way_kind = None
        kind = self._edge_way_next(np.array([0.0, 0.0, 1.0]))
        if kind is None:
            return False
        st["lock"] = "edge" if kind else None
        self._edge_way_say(kind)
        if getattr(self, "_last_mouse", None) is not None:
            self._md_line_move(*self._last_mouse)
        return True
