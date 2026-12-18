"""Follow Me as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL, only
what its tool does on screen was looked at.

* Picking Follow Me starts the **profile and path** way (ui/followme_own.py), not a ready-made moulding; the ready-made
  shapes stay in the Follow Me menu (Tab still steps through them).
* After the profile face is clicked, **moving over edges** makes the path: the edges touched join up into a path drawn
  **red**, with the sweep shown along it. The first edge starts at its end nearest the profile; an edge at the path's
  end adds on; going back over the last edge takes it off; an edge earlier on the path cuts the path back to it; an
  edge that comes back to the first point closes the path. Edges lying in the profile's own plane are never path.
* A **click finishes** the sweep along the touched path ("touch the path edges" when there are not two points yet).
  Clicking points in space, as before, still works when no edge was touched.
"""
from __future__ import annotations

import numpy as np

from .. import followme as fm

PATH = "ig_fm_path"
RED = (0.90, 0.20, 0.15)
TOL = 1e-4
HINT_START = ("Follow Me: click the profile and drag along the path (it highlights red), click to finish - or select the "
              "path first, then click the profile")
HINT_DRAG = ("Follow Me: drag along the path (it highlights red) - click to finish, Esc to cancel · Alt+click a face: "
             "round its edge")
HINT_TOUCH = "Follow Me: touch the path edges to extrude along them"


def _same(p, q) -> bool:
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float))) < TOL


class IngeFollowMe:
    def _install_inge_followme(self) -> tuple:
        from .followme_own import OWN

        self.fm_profile = OWN  # the profile-and-path way first, as IngeTrazo's
        return [], {}

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._ig_fm_path_off()
        if mode == "followme" and getattr(self, "fm_profile", None) == "own" and self._own_state() is None \
                and not self._selection()[1]:
            self._hint(HINT_START)

    def own_take_shape(self, *a, **k) -> bool:
        ok = super().own_take_shape(*a, **k)
        if ok:
            self._hint(HINT_DRAG)
        return ok

    # ------------------------------------------------------------------ the path from the edges touched
    def _own_move(self, x, y):
        st = self._own_state()
        if st is None or (st["pts"] and not st.get("ig_edges")):
            return super()._own_move(x, y)  # points clicked in space: as before
        try:
            seg = self._ig_fm_edge(x, y, st)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            seg = None
        if seg is not None and self._ig_fm_grow(st, *seg):
            st["ig_edges"] = bool(st["pts"])
            self._own_preview()
            self._ig_fm_path_show(st)

    def _ig_edge_under(self, x, y):
        """The straight edge (a, b) under the mouse: of a building, a drawn 3D line, or a line drawn on a face."""
        hit = self._model_hit(x, y)
        on = self._er_on_edge(x, y, hit, outline=False)
        seg = None
        if on is not None:
            from ..lines3d import is_lines

            if on[0] == "model" and is_lines(self.project.model(on[1])):
                seg = self._er_piece(on[1], x, y)
            else:
                seg = self._er_segment(on, x, y, hit)
        if seg is None and hasattr(self, "_md_line_at"):  # a drawn 3D line (it has no face to hit)
            found = self._md_line_at(x, y)
            if found is not None:
                from .more_drawing import _addr

                mid = next((int(o.model_id) for act, o in zip(self.model_actors, self.model_objs)
                            if _addr(act) == _addr(found[0])), None)
                if mid is not None:
                    seg = self._er_piece(mid, x, y)
        if seg is None:
            edge = self._coplanar_edge_at(x, y)
            if edge is None:
                return None
            seg = (edge[1], edge[2], None)
        a, b = np.asarray(seg[0], float), np.asarray(seg[1], float)
        return None if _same(a, b) else (a, b)

    def _ig_fm_edge(self, x, y, st):
        """The edge (a, b) under the mouse, not in the profile's plane."""
        seg = self._ig_edge_under(x, y)
        if seg is None:
            return None
        a, b = seg
        shape = st["shape"]
        n, o = np.asarray(shape.normal, float), np.asarray(shape.anchor, float)
        if abs(float((a - o) @ n)) < 1e-6 and abs(float((b - o) @ n)) < 1e-6:
            return None  # in the profile's plane (its own outline above all)
        return a, b

    @staticmethod
    def _ig_fm_grow(st, a, b) -> bool:
        """Join edge a-b to the path (IngeTrazo's rules); True when the path changed."""
        P = st["pts"]
        if st.get("ig_closed"):
            if len(P) >= 2 and ((_same(a, P[-1]) and _same(b, P[0])) or (_same(b, P[-1]) and _same(a, P[0]))):
                return False
            st["ig_closed"] = False  # moving off the closing edge opens it again
        if not P:
            o = np.asarray(st["shape"].anchor, float)
            near, far = (a, b) if np.linalg.norm(a - o) <= np.linalg.norm(b - o) else (b, a)
            P += [near, far]
            return True
        end = P[-1]
        if len(P) >= 2 and ((_same(a, P[-2]) and _same(b, end)) or (_same(b, P[-2]) and _same(a, end))):
            if len(P) > 2:
                P.pop()  # back over the last edge: it comes off
                return True
            return False
        for i in range(len(P) - 2):  # an edge earlier on the path: back to it
            if (_same(a, P[i]) and _same(b, P[i + 1])) or (_same(b, P[i]) and _same(a, P[i + 1])):
                del P[i + 2:]
                return True
        if _same(a, end) or _same(b, end):
            other = b if _same(a, end) else a
            if len(P) >= 3 and _same(other, P[0]):
                st["ig_closed"] = True
                return True
            if any(_same(other, p) for p in P):
                return False
            P.append(other)
            return True
        return False

    def _ig_fm_path_show(self, st):
        from ..gui import lines_mesh

        self.plotter.remove_actor(PATH, render=False)
        P = [np.asarray(p, float) for p in st["pts"]]
        if len(P) < 2:
            self.plotter.render()
            return
        if st.get("ig_closed"):
            P = P + [P[0]]
        actor = self.plotter.add_mesh(lines_mesh([np.array(P)]), color=RED, line_width=5, name=PATH,
                                      pickable=False, reset_camera=False, lighting=False, render=False)
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        n = len(st["pts"])
        self.statusBar().showMessage(f"Follow Me: {n - 1 + bool(st.get('ig_closed'))} edge"
                                     f"{'s' if n > 2 or st.get('ig_closed') else ''} on the path"
                                     + (", closed" if st.get("ig_closed") else "") + " · click to finish")
        self.plotter.render()

    def _ig_fm_path_off(self):
        if PATH in self.plotter.actors:
            self.plotter.remove_actor(PATH, render=False)

    # ------------------------------------------------------------------ a click finishes
    def _own_click(self, x, y) -> bool:
        st = self._own_state()
        if st is None or not st.get("ig_edges"):
            return super()._own_click(x, y)
        P = np.array(st["pts"], float)
        if len(P) < 2:
            self._hint(HINT_TOUCH)
            return False
        closed = bool(st.get("ig_closed"))
        shape = st["shape"]
        ok = self._own_make(lambda **k: fm.follow(shape, P, closed, **k))
        self._ig_fm_path_off()
        now = self._own_state()
        if ok and now is not None:
            now.pop("ig_edges", None)  # the shape stays in hand for another path
            now.pop("ig_closed", None)
        if not ok:
            self.statusBar().showMessage("Follow Me: could not sweep along that path (reversal or degenerate segment)")
        self.plotter.render()
        return ok

    def _own_preview(self, q=None):
        super()._own_preview(q)
        st = self._own_state()
        if st is None or len(st["pts"]) < 2:
            self._ig_fm_path_off()

    def _own_reset(self):
        self._ig_fm_path_off()
        return super()._own_reset()
