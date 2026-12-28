"""Move on an edge or a corner of a building takes it any way (a part of the main window).

Going up the screen along the blue axis raises or lowers it, as before; any other way it slides level, along the red or
green axis when the mouse nearly goes that way. An arrow key holds it to one axis. What stands on the ground stays on the
ground. A plain block that is not selected gives its edge or corner, too; a selected one moves whole."""
from __future__ import annotations

import numpy as np

from .sketchup_extras import ARROW_AXES, AXIS_UNITS, AXIS_WORDS, project_to_display

UP_DEGREES = 14.0  # this near the blue axis on the screen is up or down
STEEP = 0.97  # looked down on steeper than this (the sine: 76 degrees) it only slides level
ROOF_STEEP = 0.77  # the same for a roof's line (50 degrees): from above it is put where the photo on the roof has it
SIDE_DEGREES = 7.0  # this near the red or green axis is along it
EDGE_PX, CORNER_PX = 6.0, 8.0
FAR = 5000.0


class EdgeDrags:
    def _edge_press(self, x, y, hit):
        """facetools._begin_edge_drag, when no raised edge of a shaped building is there: an edge or a corner on the
        ground, or any of a plain block that is not selected. (a, b, the point pressed), or None."""
        prj, bid = self.project, hit.get("bid")
        b = None if bid is None else prj.building(bid)
        if b is None or hit.get("pos") is None or bid in prj.locked_items()[0]:
            return None
        if b.solid is None and (b.roof is not None or bid in self._selection()[0] or self._copy_wanted()):
            return None
        from ..project import _solid_of

        s = _solid_of(b)
        pos, n = np.asarray(hit["pos"], float), np.asarray(hit["normal"], float)
        edges = np.array(list(s.edges()), int).reshape(-1, 2)
        V = s.vertices
        on = np.abs((V - pos) @ n) < 0.02  # on the face under the mouse
        edges = edges[on[edges].all(axis=1)]
        if not len(edges):
            return None
        xy, front = project_to_display(self._renderer_at(x, y), V)
        k = float(self.plotter.interactor.devicePixelRatioF() or 1.0)
        m = np.array([x, y], float)
        ids = np.unique(edges)
        gap = np.where(front[ids], np.linalg.norm(xy[ids] - m, axis=1), np.inf)
        i = int(np.argmin(gap))
        if gap[i] <= CORNER_PX * k:
            p = V[ids[i]]
            return p.copy(), p.copy(), p.copy()
        edges = edges[front[edges].all(axis=1)]
        if not len(edges):
            return None
        A, B = xy[edges[:, 0]], xy[edges[:, 1]]
        d = B - A
        t = np.clip(np.einsum("ij,ij->i", m - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-9), 0.0, 1.0)
        gap = np.linalg.norm(m - (A + t[:, None] * d), axis=1)
        i = int(np.argmin(gap))
        if gap[i] > EDGE_PX * k:
            return None
        a, c = V[edges[i, 0]], V[edges[i, 1]]
        return a.copy(), c.copy(), a + t[i] * (c - a)

    def _edge_on_ground(self, d) -> bool:
        if "ground" not in d:
            b = (d.get("base") or {}).get("buildings", {}).get(d["ids"][0]) or self.project.building(d["ids"][0])
            d["ground"] = bool(min(d["a"][2], d["b"][2]) - float(b.base_z) < 1e-6)
        return d["ground"]

    def _edge_way(self, d, o, ray):
        """The axis ("x", "y", "z") the mouse takes the edge along, or None for a level slide."""
        lock = d.get("lock")
        if "lock" not in d:
            lock = self._move_lock(d)  # an arrow pressed before the drag
        if lock is not None:
            return lock
        at = np.asarray(d["pos"], float)
        reach = max(float(np.linalg.norm(at - o)), 1.0)
        q = np.asarray(o, float) + np.asarray(ray, float) * reach
        ren = self._renderer_at(*self.plotter.iren.interactor.GetEventPosition())
        xy, _front = project_to_display(ren, np.array([at, at + [0, 0, 1.0], q]))
        m, up = xy[2] - xy[0], xy[1] - xy[0]
        size, lz = float(np.linalg.norm(m)), float(np.linalg.norm(up))
        ground = self._edge_on_ground(d)
        if not ground and lz > 1e-3 and size > 1e-6:
            away = abs(float(m @ up)) / (size * lz)
            down, steep = np.asarray(ray), STEEP
            if d.get("roof"):  # how the view looks, not this ray: both ends of a ridge go the same way
                down, steep = ren.GetActiveCamera().GetDirectionOfProjection(), ROOF_STEEP
            if away > np.cos(np.radians(UP_DEGREES)) and abs(float(down[2])) < steep:
                return "z"
        p = self._plane_point_n(o, ray, at, (0.0, 0.0, 1.0))
        if p is None or float(np.linalg.norm(p - at)) > FAR:
            if d.get("roof") and size > 1e-6:  # seen from the side (Front): along the axis the mouse goes
                xy, _front = project_to_display(ren, np.array([at, at + [1.0, 0, 0], at + [0, 1.0, 0]]))
                x, y = (abs(float(m @ (v - xy[0]))) for v in xy[1:])
                if max(x, y) > 1e-3 * size:
                    return "x" if x >= y else "y"
            return "x" if ground else "z"
        v = p[:2] - at[:2]
        r = float(np.linalg.norm(v))
        if r > 1e-9:
            c = np.cos(np.radians(0.0 if getattr(self, "ortho_on", False) else SIDE_DEGREES))
            if getattr(self, "ortho_on", False):
                return "x" if abs(v[0]) >= abs(v[1]) else "y"
            if abs(v[0]) / r > c:
                return "x"
            if abs(v[1]) / r > c:
                return "y"
        return None

    def _edge_drag_to(self, d, o, ray, snap) -> str:
        """facetools._face_drag_update for an edge or a corner."""
        from ..modeling import line_ray_param

        at = np.asarray(d["pos"], float)
        way = self._edge_way(d, o, ray)
        if way == "z" and self._edge_on_ground(d):
            return "It stands on the ground: slide it level, or lock it with Right (red) or Left (green)"
        if way is not None:
            u = np.array(AXIS_UNITS[way], float)
            delta = u * snap(line_ray_param(at, u, o, ray))
        else:
            p = self._plane_point_n(o, ray, at, (0.0, 0.0, 1.0))
            delta = np.array([snap(p[0] - at[0]), snap(p[1] - at[1]), 0.0])
        note = self._edge_meets(d, way, delta)
        if note is not None:
            delta, note = note
        self._edge_move(d, delta)
        d["delta"], d["t"] = delta, float(np.linalg.norm(delta))
        if d.get("lock") is not None:
            self._show_lock_line(at, d["lock"])
        return self._edge_words(d) + (note or "") + " · type a distance to make it exact"

    def _edge_move(self, d, delta) -> None:
        """Move the edge or corner of drag *d* by *delta* from where it was: a building's, or the selected roof's."""
        move = self.project.move_roof_line if d.get("roof") else self.project.move_edge
        move(d["ids"][0], d["a"], d["b"], tuple(delta), checkpoint=False, base=d["base"])

    def _edge_meets(self, d, way, delta):
        """(move, words) onto a corner or a middle of something else under the mouse, or None."""
        if not getattr(self, "osnap_on", True):
            return None
        self._pp_left_out = frozenset({int(d["ids"][0])})  # its own corners go along: it stuck to where it just was
        self._pp_left_out_models = frozenset(self._push_models(d))  # (and so do those of the doors on its walls)
        try:
            hit = self.pinpoint_pick_3d(*self.plotter.iren.interactor.GetEventPosition(), allow_face=False)
        finally:
            self._pp_left_out = self._pp_left_out_models = frozenset()
        if hit is None or hit.kind not in ("endpoint", "midpoint", "center", "intersection", "guide"):
            return None
        if d.get("roof"):  # not onto what the roof hides: the corner of a lower wing, the ground under it
            b = self.project.building(d["ids"][0])
            ren = self._renderer_at(*self.plotter.iren.interactor.GetEventPosition())
            if b is not None and not self._roof_dot_seen(b, np.asarray(hit.point, float), ren):
                return None
        v = np.asarray(hit.point, float) - np.asarray(d["pos"], float)
        if float(np.linalg.norm(v)) < 1e-6:
            return None
        if way is not None:
            u = np.array(AXIS_UNITS[way], float)
            v = u * float(v @ u)
        elif self._edge_on_ground(d):
            v[2] = 0.0
        return v, f" · {hit.label}"

    @staticmethod
    def _edge_words(d, exactly="") -> str:
        what = "Point" if d.get("point") else "Line" if d.get("roof") else "Edge"
        v = np.asarray(d.get("delta", (0.0, 0.0, 0.0)), float)
        size = float(np.linalg.norm(v))
        if np.hypot(v[0], v[1]) < 1e-9:
            return f"{what} {'raised' if v[2] >= 0 else 'lowered'} {exactly}{abs(v[2]):.2f} m"
        along = next((f" along the {AXIS_WORDS[k]} axis" for k, u in AXIS_UNITS.items()
                      if size and abs(abs(float(v @ np.array(u, float))) - size) < 1e-9), "")
        return f"{what} moved {exactly}{size:.2f} m{along}"

    def _edge_drag_typed(self, d, value) -> str:
        """A typed distance: the way the edge was dragged (up when it did not move yet)."""
        v = np.asarray(d.get("delta", (0.0, 0.0, 0.0)), float)
        size = float(np.linalg.norm(v))
        if "sign_way" not in d:
            if size < 1e-9:
                lock = d.get("lock")
                d["sign_way"] = np.array(AXIS_UNITS[lock or ("x" if self._edge_on_ground(d) else "z")], float)
            elif np.hypot(v[0], v[1]) < 1e-9:
                d["sign_way"] = np.array([0.0, 0.0, 1.0])  # plus is up and minus is down, as ever
            else:
                d["sign_way"] = v / size
        delta = d["sign_way"] * float(value)
        self._edge_move(d, delta)
        d["delta"], d["t"] = delta, abs(float(value))
        return self._edge_words(d, "exactly ")

    def arrow_lock(self, key) -> bool:
        d = self._drag
        if not isinstance(d, dict) or d.get("kind") != "edge" or key not in ARROW_AXES:
            return super().arrow_lock(key)
        axis = ARROW_AXES[key]
        if axis == "z" and self._edge_on_ground(d):
            self.statusBar().showMessage("It stands on the ground: slide it level, or lock it with Right (red) or "
                                         "Left (green)")
            return True
        self._move_lock(d)
        d["lock"] = None if axis is None or d.get("lock") == axis else axis
        self._clear_lock_line()
        self._drag_update(*self.plotter.iren.interactor.GetEventPosition())
        if d["lock"] is None:
            self.statusBar().showMessage("Axis lock off")
        return True
