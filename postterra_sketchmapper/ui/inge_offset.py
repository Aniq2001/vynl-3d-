"""Offset on a face as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL,
only what its tool does on screen was looked at.

* Before the click the **reference edge** shows: the face's edge nearest the mouse, thick blue with a red square on it.
* The first click fixes that edge. The distance is how far the mouse is from **that edge's line**, square to it:
  on the face's side it goes inwards, across the line outwards (before, it was the distance to the nearest point of
  the whole outline, rounded to the grid). No grid rounding.
* While moving: a red dashed line from the clicked spot to the mouse with a white dot at its end.
* The second click makes it; a click too near the edge does nothing. **No double-click repeat**.
* **Typed**: the side is the one the mouse is on (inwards to begin with); minus turns it round; 0 is ignored.
* **Retype**: a number typed straight after an offset (nothing done in between) makes it again at that distance, as one
  undo step; if that does not fit, the offset made stays.
"""
from __future__ import annotations

import numpy as np

REF, DASH, DOT = "ig_off_ref", "ig_off_dash", "ig_off_dot"
BLUE, RED = (0.15, 0.45, 0.95), (0.90, 0.20, 0.15)
HINT_PICK = "Click a face to offset"
HINT_MOVE = "Move to set the offset, or type it and Enter"


class IngeOffset:
    _ig_off_again = None  # after an offset: {"fd", "d", "top"} so a typed number makes it again

    def _install_inge_offset(self) -> tuple:
        return [], {}

    # ------------------------------------------------------------------ the reference edge
    def _ig_off_ref(self, fd, p) -> dict | None:
        """The face's outline edge nearest *p* (2D on the face): ends a, b, the inward normal n, the nearest point c."""
        poly, o, u, v, q = self._face_2d(fd, p)
        ring = poly.exterior
        xy = np.asarray(ring.coords, float)[:, :2]
        qq = np.array([q.x, q.y])
        best = None
        for a, b in zip(xy[:-1], xy[1:]):
            ab = b - a
            n2 = float(ab @ ab)
            if n2 < 1e-12:
                continue
            c = a + float(np.clip(((qq - a) @ ab) / n2, 0.0, 1.0)) * ab
            dist = float(np.linalg.norm(qq - c))
            if best is None or dist < best[0]:
                best = (dist, a, b, c)
        if best is None:
            return None
        _dist, a, b, c = best
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([-t[1], t[0]]) if ring.is_ccw else np.array([t[1], -t[0]])  # the face is on this side
        return {"a": a, "b": b, "n": n, "c": c}

    def _ig_off_3d(self, fd, xy, lift=0.03):
        _poly, o, u, v = fd["solid"].polygon2d(fd["face"])
        xy = np.atleast_2d(np.asarray(xy, float))
        return o + np.asarray(fd["normal"], float) * lift + xy[:, :1] * u + xy[:, 1:2] * v

    def _offset_distance(self, fd, p):
        ref = fd.get("ig_ref") if isinstance(fd, dict) else None
        if ref is None:
            return super()._offset_distance(fd, p)
        _poly, _o, _u, _v, q = self._face_2d(fd, p)
        d = float((np.array([q.x, q.y]) - ref["a"]) @ ref["n"])  # + inwards, - outwards; no grid rounding
        return d if abs(d) >= 1e-6 else 0.0

    # ------------------------------------------------------------------ clicks
    def _face_tool_click(self, mode, x, y):
        if mode != "offset":
            return super()._face_tool_click(mode, x, y)
        fd = self._face_draw
        if fd is None:
            self._ig_off_again = None  # a new pick ends the retype
            if not super()._face_tool_click(mode, x, y):
                return False
            fd = self._face_draw
            if fd is not None and fd.get("mode") == "offset":
                fd["ig_ref"] = self._ig_off_ref(fd, fd["pos"])
                fd["ig_at"] = (float(x), float(y))
                fd.pop("click", None)  # (no double-click repeat)
                self._hint(HINT_MOVE)
                self._face_preview(x, y)
            return True
        if fd.get("ig_ref") is None:
            return super()._face_tool_click(mode, x, y)
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return False
        d = self._offset_distance(fd, p)
        if not d:
            return True  # too near the edge: still moving
        return self._ig_off_commit(fd, d)

    def _ig_off_commit(self, fd, d) -> bool:
        prj = self.project
        keep = dict(fd)
        top = prj._undo[-1] if prj._undo else None
        self._ig_off_clear()
        ok = self._finish_offset(d)
        if ok and prj._undo and prj._undo[-1] is not top:
            self._ig_off_again = {"fd": keep, "d": float(d), "top": prj._undo[-1]}
        return ok

    # ------------------------------------------------------------------ typed
    def _ig_off_typed(self, text):
        """ui/offset_more._face_typed asks here first: None when it is not a plain distance for this Offset."""
        from .. import cad

        fd = self._face_draw
        if fd is None or fd.get("mode") != "offset" or fd.get("ig_ref") is None:
            return None
        try:
            size = cad.parse_length(text)
        except ValueError:
            return None
        if not size:
            return True  # 0 is ignored
        side = 1.0  # inwards until the mouse has moved
        mouse = getattr(self, "_last_mouse", None)
        if mouse is not None and fd.get("ig_moved"):
            p = self._on_face_plane(*mouse, fd)
            d = self._offset_distance(fd, p) if p is not None else 0.0
            side = -1.0 if (d or 0.0) < 0 else 1.0
        return self._ig_off_commit(fd, side * size) or True

    def _su_draw_typed(self, text) -> bool:
        again = self._ig_off_again
        if (again is not None and getattr(self, "click_mode", None) == "offset" and self._face_draw is None
                and getattr(self, "_lo", None) is None):
            got = self._ig_off_retype(again, text)
            if got is not None:
                return got
        return super()._su_draw_typed(text)

    def _ig_off_retype(self, again, text):
        from .. import cad

        prj = self.project
        if not prj._undo or prj._undo[-1] is not again["top"]:
            self._ig_off_again = None  # something was done in between
            return None
        try:
            size = cad.parse_length(text)
        except ValueError:
            return None
        if not size:
            return True
        side = 1.0 if again["d"] > 0 else -1.0
        d = side * abs(size) * (-1.0 if size < 0 else 1.0)  # the same side; minus turns it round
        prj.undo()
        self._after_model_change()
        self._face_draw = dict(again["fd"])
        if self._ig_off_commit(self._face_draw, d):
            return True
        self._face_draw = None
        prj.redo()  # that did not fit: the offset made comes back, the retype stays open
        self._after_model_change()
        self._ig_off_again = again
        again["top"] = prj._undo[-1] if prj._undo else None
        return True

    # ------------------------------------------------------------------ what shows
    def _face_preview(self, x, y):
        super()._face_preview(x, y)
        fd = self._face_draw
        if fd is None or fd.get("mode") != "offset" or fd.get("ig_ref") is None:
            return
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return
        ref = fd["ig_ref"]
        if fd.get("ig_at") is not None and (float(x), float(y)) != fd["ig_at"]:
            fd["ig_moved"] = True
        _poly, _o, _u, _v, q = self._face_2d(fd, p)
        qq = np.array([q.x, q.y])
        self._ig_off_draw(fd, ref, qq)

    def _ig_off_draw(self, fd, ref, to=None):
        from ..gui import lines_mesh

        pl = self.plotter
        for name in (REF, DASH, DOT):
            pl.remove_actor(name, render=False)
        edge = self._ig_off_3d(fd, [ref["a"], ref["b"]], lift=0.035)
        lines = [edge]
        if to is None:  # before the click: a small red square on the edge
            r = 0.12
            t = (ref["b"] - ref["a"]) / np.linalg.norm(ref["b"] - ref["a"])
            n = ref["n"]
            c = ref["c"]
            sq = [c + r * (t + n), c + r * (t - n), c + r * (-t - n), c + r * (-t + n), c + r * (t + n)]
            dash = [self._ig_off_3d(fd, sq, lift=0.04)]
        else:
            a, b = ref["c"], np.asarray(to, float)
            dash = []
            k = 16
            for i in range(0, k, 2):
                dash.append(self._ig_off_3d(fd, [a + (b - a) * i / k, a + (b - a) * (i + 1) / k], lift=0.04))
        actor = pl.add_mesh(lines_mesh(lines), color=BLUE, line_width=6, name=REF, pickable=False,
                            reset_camera=False, lighting=False, render=False)
        actor2 = pl.add_mesh(lines_mesh(dash), color=RED, line_width=3, name=DASH, pickable=False,
                             reset_camera=False, lighting=False, render=False)
        for act in (actor, actor2):
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(act)
        if to is not None:
            import pyvista as pv

            dot = pv.PolyData(self._ig_off_3d(fd, [to], lift=0.045))
            pl.add_mesh(dot, color="white", point_size=9, render_points_as_spheres=True, name=DOT,
                        pickable=False, reset_camera=False, lighting=False, render=False)

    def _ig_off_clear(self, render=False):
        for name in (REF, DASH, DOT):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=render)

    def _su_draw_move(self, x, y):
        super()._su_draw_move(x, y)
        if getattr(self, "click_mode", None) != "offset":
            return
        if self._face_draw is not None or getattr(self, "_lo", None) is not None:
            if self._face_draw is None:
                self._ig_off_clear()
            return
        fd = self._face_under(x, y)
        if fd is None:
            if REF in self.plotter.actors:
                self._ig_off_clear(render=True)
            return
        ref = self._ig_off_ref(fd, fd["pos"])
        if ref is not None:
            self._ig_off_draw(fd, ref)
            self.plotter.render()

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._ig_off_again = None
        self._ig_off_clear()
        if mode == "offset":
            self._hint(HINT_PICK)
