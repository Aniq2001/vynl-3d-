"""The Eraser as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL, only
what its tool does on screen was looked at.

* A **sweep marks in red**: lines, edges, guides, guide points, measurements, dimensions, texts, stickers and the box of
  a model or group it crosses turn red; **letting go erases** all of them, in one undo step; **Esc** clears the marks
  and nothing is erased. (Before, guides, labels and lines went at once while the mouse crossed them.)
* Letting go replays the sweep along the same mouse path with the old per-point erasing (ui/sketchtools.py,
  ui/erase_edges.py), so what goes is the same as before, only later.
* With nothing pressed, the **edge under the mouse lights blue**, so it is plain what a click takes.
* Ctrl (soften), Shift (hide) and Ctrl+Shift (show) sweeps work as before.
"""
from __future__ import annotations

import math

import numpy as np

RED = (0.90, 0.20, 0.15)
BLUE = (0.15, 0.45, 0.95)
MARKS = "ig_er_marks"
HOVER = "ig_er_hover"


class IngeEraser:
    def _install_inge_eraser(self) -> tuple:
        return [], {}

    # ------------------------------------------------------------------ the sweep: mark, then erase on release
    def _ig_er_plain(self, d) -> bool:
        return isinstance(d, dict) and d.get("kind") == "eraser" and "mark" in d and d.get("sweep") is None

    def _eraser_drag_to(self, x, y):
        d = self._drag
        if not self._ig_er_plain(d):
            return super()._eraser_drag_to(x, y)
        x, y = float(x), float(y)
        d.setdefault("ig_path", []).append((x, y))
        px, py = d["press"]
        if not d.get("ig_moved"):
            if abs(x - px) + abs(y - py) <= 4:
                return
            d["ig_moved"] = d["moved"] = True
            self._ig_er_hover_off()
            lx, ly, first = px, py, True
        else:
            (lx, ly), first = d["ig_last"], False
        steps = max(1, min(64, int(math.ceil(math.hypot(x - lx, y - ly) / 4.0))))
        for k in range(0 if first else 1, steps + 1):
            self._ig_er_mark(d, lx + (x - lx) * k / steps, ly + (y - ly) * k / steps)
        d["ig_last"] = (x, y)
        self._ig_er_show(d)

    def _end_eraser_drag(self, d):
        path = d.pop("ig_path", None) if isinstance(d, dict) else None
        self._ig_er_clear()
        if path and d.get("ig_moved"):
            d["moved"], d["last"] = False, d["press"]
            was, self._drag = self._drag, d
            try:
                for x, y in path:  # what was marked goes now, along the same path (one undo step: _er_sweep_end)
                    super()._eraser_drag_to(x, y)
            finally:
                self._drag = was
            if not d["moved"]:
                d["moved"] = True
        return super()._end_eraser_drag(d)

    def _ig_er_mark(self, d, x, y):
        """What the old sweep would take at (x, y), drawn red; nothing is erased here."""
        marks = d.setdefault("ig_marks", {})
        try:
            got = self._ig_er_found(d, x, y)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return
        for key, segs in got:
            if key not in marks and segs:
                marks[key] = segs

    def _ig_er_found(self, d, x, y) -> list:
        out = []
        prj = self.project
        hit = self.label_at(x, y) if hasattr(self, "label_at") else None
        if hit is not None:
            out.append((("label",) + tuple(hit), self._ig_er_label_segs(hit)))
        if getattr(prj, "dimensions", None) and getattr(self, "show_dims_act", None) is not None \
                and self.show_dims_act.isChecked():
            i = self._dimension_near(x, y)
            if i is not None:
                dm = prj.dimensions[i]
                off = np.asarray(dm["offset"], float)
                out.append((("dim", i), [np.vstack([np.asarray(dm["a"], float) + off,
                                                    np.asarray(dm["b"], float) + off])]))
        i = self._annotation_at(x, y)
        if i is not None:
            out.append((("text", i), self._ig_er_cross(prj.annotations[i]["point"], 0.3)))
        edge = self._coplanar_edge_at(x, y)
        if edge is not None:
            bid, a3, b3, _roof = edge
            out.append((("edge", bid, tuple(np.round(a3, 4)), tuple(np.round(b3, 4))),
                        [np.vstack([np.asarray(a3, float), np.asarray(b3, float)])]))
            return out
        st = self._sticker_at(x, y)
        if st is not None:
            if not getattr(st, "backdrop", False):
                out.append((("sticker", id(st)), self._ig_er_cross(st.center, 0.4)))
            d["ig_over"] = (None, 0.0)
            return out
        mhit = self._model_hit(x, y)
        loose = self._er_loose_edge(x, y, mhit) if hasattr(self, "_er_loose_edge") else None
        if loose is not None:  # an edge of an exploded building (Aniq's Explode): only that edge goes, on release
            _bid, a, b = loose
            d["ig_over"] = None
            return [(("loose",) + tuple(loose), [np.vstack([np.asarray(a, float), np.asarray(b, float)])])]
        key = self._er_key(mhit)
        found = set()
        on = self._er_on_edge(x, y, mhit, outline=False)
        if on is not None:
            if not self._er_is_line_thing(on):
                found.add(on)
            else:
                is_line = on[0] == "model" and hasattr(self, "_er_piece") and self._ig_er_lines(on[1])
                seg = self._er_piece(on[1], x, y) if is_line else self._er_segment(on, x, y, mhit)
                if seg is not None:
                    a, b, _q = seg
                    out.append((("line", on, tuple(np.round(a, 4)), tuple(np.round(b, 4))),
                                [np.vstack([np.asarray(a, float), np.asarray(b, float)])]))
                d["ig_over"] = None
                return out
        if key is not None:
            o, ray = self._display_ray(x, y)
            here = float((np.asarray(mhit["pos"], float) - o) @ ray)
        else:
            here = math.inf
        was = d.get("ig_over")
        if was is not None and was[0] != key and abs(was[1] - here) > 0.01 * min(was[1], here):
            found.add(was[0] if was[1] < here else key)
        d["ig_over"] = (key, here)
        found = {k for k in found if k is not None and not self._er_is_line_thing(k)}
        for k in found:
            bids, mids, roofs = self._er_things({k})
            lo, hi = self._selection_bounds(set(bids) | set(roofs), set(mids))
            if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
                out.append((("thing",) + tuple(k), self._ig_er_box(lo, hi)))
        return out

    def _ig_er_lines(self, mid) -> bool:
        from ..lines3d import is_lines

        return is_lines(self.project.model(mid))

    def _ig_er_label_segs(self, hit) -> list:
        kind, idx = hit[0], hit[1]
        prj = self.project
        if kind == "measure" and 0 <= idx < len(self.measurements):
            a, b, _ = self.measurements[idx]
            return [np.vstack([np.asarray(a, float), np.asarray(b, float)])]
        if kind == "guide" and 0 <= idx < len(prj.guides):
            pa, pb = self._guide_segment_3d(prj.guides[idx], self._guide_reach())
            return [np.vstack([pa, pb])]
        if kind == "gpoint" and 0 <= idx < len(prj.guide_points):
            return self._ig_er_cross(prj.guide_points[idx], 0.4)
        return []

    @staticmethod
    def _ig_er_cross(p, r) -> list:
        q = np.asarray(p, float)[:3]
        return [np.vstack([q - v, q + v]) for v in np.eye(3) * r]

    @staticmethod
    def _ig_er_box(lo, hi) -> list:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                      [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
        ij = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        return [np.vstack([c[i], c[j]]) for i, j in ij]

    def _ig_er_show(self, d):
        from ..gui import lines_mesh

        segs = [s for v in d.get("ig_marks", {}).values() for s in v]
        self.plotter.remove_actor(MARKS, render=False)
        if segs:
            actor = self.plotter.add_mesh(lines_mesh(segs), color=RED, line_width=5, name=MARKS, pickable=False,
                                          reset_camera=False, lighting=False, render=False)
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)
            self.statusBar().showMessage("Let go to erase what is red · Esc keeps it")
        self.plotter.render()

    def _ig_er_clear(self, render=False):
        self.plotter.remove_actor(MARKS, render=render)

    # ------------------------------------------------------------------ the edge under the mouse lights blue
    def _hover_label_update(self, x, y, render=True) -> bool:
        lit = super()._hover_label_update(x, y, render=render)
        if getattr(self, "click_mode", None) != "eraser" or lit or self._drag is not None:
            self._ig_er_hover_off(render=render)
            return lit
        try:
            seg = self._ig_er_hover_seg(x, y)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            seg = None
        if seg is None:
            self._ig_er_hover_off(render=render)
            return lit
        from ..gui import lines_mesh

        self.plotter.remove_actor(HOVER, render=False)
        actor = self.plotter.add_mesh(lines_mesh([seg]), color=BLUE, line_width=4, name=HOVER, pickable=False,
                                      reset_camera=False, lighting=False, render=False)
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        if render:
            self.plotter.render()
        return lit

    def _ig_er_hover_seg(self, x, y):
        edge = self._coplanar_edge_at(x, y)
        if edge is not None:
            return np.vstack([np.asarray(edge[1], float), np.asarray(edge[2], float)])
        hit = self._model_hit(x, y)
        on = self._er_on_edge(x, y, hit, outline=False)
        if on is None or not self._er_is_line_thing(on):
            return None
        seg = self._er_piece(on[1], x, y) if on[0] == "model" and self._ig_er_lines(on[1]) else \
            self._er_segment(on, x, y, hit)
        return None if seg is None else np.vstack([np.asarray(seg[0], float), np.asarray(seg[1], float)])

    def _ig_er_hover_off(self, render=False):
        if HOVER in self.plotter.actors:
            self.plotter.remove_actor(HOVER, render=render)

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode != "eraser":
            self._ig_er_hover_off()
            self._ig_er_clear()
