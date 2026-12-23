"""The selected roof's corners and lines, moved by hand (a part of the main window): "that the roof that the user
circle want it can be editable all type roof can be editable" (the owner's video of 23 December: a hip roof whose
ridge was not where the photo on it has it).

A roof selected on its own (ui/roofsel.py) shows a dot on every corner, in Select and in Move. A drag that starts on
a dot moves that corner, one that starts on a line of the roof moves the line: the same drag as an edge's in Move
(ui/edge_drags.py: up and down, level, an axis with an arrow key, a typed distance). Pressed anywhere else the roof
moves whole, as before, and so does a roof that is small on the screen: it has no dots until it is seen from nearer. The
change itself is Project.move_roof_line (roof_points.py), for every type of roof."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt

from .. import depth_order, roof_points
from .selectmove import _alt_held
from .sketchup_extras import project_to_display

DOT_PX, LINE_PX = 10.0, 6.0  # this near a dot or a line (on a screen of 100 %) the mouse is on it
DOT_SIZE, HOT_SIZE = 9, 14
SMALL_PX, FULL_PX = 160.0, 300.0  # a roof less long than the first has no dots; under the second they reach less far
DRAWN = ("roof_dots", "roof_dots_rim", "roof_dot_hot", "roof_dot_hot_rim")
NEARER = -4.0  # VTK depth units: the dots are drawn this much in front of the slopes they are on, as VTK draws a line
MODES = ("select", "movebld")
HAND_MADE = "The roof is hand-made now: its pitch isn't typed any more (Ctrl+Z puts it back)"


def _nearest_on_line(a, b, o, ray) -> np.ndarray:
    """The point of the line *a* to *b* nearest the mouse's ray."""
    u, w = b - a, a - o
    uu, ur, uw, rw = float(u @ u), float(u @ ray), float(u @ w), float(ray @ w)
    down = uu - ur * ur
    t = (ur * rw - uw) / down if down > 1e-9 * max(uu, 1e-9) else 0.5
    return a + float(np.clip(t, 0.0, 1.0)) * u


class RoofDots:
    # ------------------------------------------------------------------ what can be taken hold of
    def _roof_with_dots(self):
        """The building whose selected roof shows its dots now, or None."""
        if getattr(self, "click_mode", None) not in MODES or getattr(self, "is_presenting", False):
            return None
        if getattr(self, "selected_roof", None) is None or getattr(self, "selected_models", None):
            return None  # (a model selected too: they move together)
        b = self.selected_roof_building()
        if b is None or b.id in self.hidden_ids or b.id in getattr(self, "hidden_roof_ids", ()):
            return None
        return None if b.id in self.project.locked_items()[0] else b

    def _roof_dot_reach(self, ren, points) -> float:
        """How far the dots at *points* reach in the view *ren*: 1 as DOT_PX says, less on a small roof, 0 none."""
        xy, front = project_to_display(ren, np.asarray(points, float))
        if not front.all():
            return 1.0
        size = float(np.ptp(xy, axis=0).max()) / float(self.plotter.interactor.devicePixelRatioF() or 1.0)
        return 0.0 if size < SMALL_PX else min(1.0, size / FULL_PX)

    def _roof_dot_at(self, x, y, press: bool = False):
        """(a, b, at): the corner (*a* and *b* the same) or the line of the selected roof under the mouse and the point
        of it the drag holds, or None. *press*: also look whether something else is in front of it."""
        b = self._roof_with_dots()
        if b is None or self._in_plan(x, y):
            return None
        points, lines = roof_points.handles(b.roof)
        if not points:
            return None
        m = np.array([x, y], float)
        ren = self._renderer_at(x, y)
        P = np.array(points)
        k = float(self.plotter.interactor.devicePixelRatioF() or 1.0) * self._roof_dot_reach(ren, P)
        if k <= 0:
            return None
        xy, front = project_to_display(ren, P)
        gap = np.where(front, np.linalg.norm(xy - m, axis=1), np.inf)
        o, ray = self._display_ray(x, y)
        found = next((P[i] for i in np.argsort(gap) if gap[i] <= DOT_PX * k and self._roof_dot_seen(b, P[i], ren)), None)
        if found is not None:
            e = found.copy(), found.copy(), found.copy()
        else:
            L = np.array(lines).reshape(-1, 2, 3)
            ends, ok = project_to_display(ren, L.reshape(-1, 3))
            ends, ok = ends.reshape(-1, 2, 2), ok.reshape(-1, 2).all(axis=1)
            d = ends[:, 1] - ends[:, 0]
            t = np.clip(np.einsum("ij,ij->i", m - ends[:, 0], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-9), 0, 1)
            gap = np.where(ok, np.linalg.norm(m - (ends[:, 0] + t[:, None] * d), axis=1), np.inf)
            e = None
            for i in np.argsort(gap):
                if gap[i] > LINE_PX * k:
                    break
                at = _nearest_on_line(L[i, 0], L[i, 1], o, ray)
                if self._roof_dot_seen(b, at, ren):
                    e = L[i, 0].copy(), L[i, 1].copy(), at
                    break
        if e is None or not press:
            return e
        hit = self._model_hit(x, y)
        if hit is not None and (hit.get("mid") is not None or hit.get("bid") != b.id):
            if float((np.asarray(hit["pos"], float) - o) @ ray) < float((e[2] - o) @ ray) - 0.05:
                return None  # (something else is in front of it)
        return e

    def _roof_dot_seen(self, b, p, ren=None) -> bool:
        """Is the point *p* of building *b*'s roof on this side of the roof (in the view *ren*)?"""
        ren = self.plotter.renderer if ren is None else ren
        cuts = self._roof_dot_cuts()
        if any(c @ (*p, 1.0) < -1e-6 for c in cuts):
            return False  # a section plane has cut it away
        cam = ren.GetActiveCamera()
        away = np.asarray(cam.GetDirectionOfProjection(), float)
        if cam.GetParallelProjection():
            o, far = p - away * 1e4, 1e4
        else:
            o = np.asarray(cam.GetPosition(), float)
            far = float(np.linalg.norm(p - o))
            away = (p - o) / max(far, 1e-9)
        s = b.roof.solid
        V, F, _owner = s.kept("roof_dot_faces", s.triangles)
        A, B, C = (V[F[:, i]] for i in range(3))
        e1, e2 = B - A, C - A
        h = np.cross(away, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-12
        inv = 1.0 / np.where(ok, det, 1.0)
        w = o - A
        u = np.einsum("ij,ij->i", w, h) * inv
        q = np.cross(w, e1)
        v = (q @ away) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        before = ok & (u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6) & (t > 0) & (t < far - 0.05)
        for c in cuts:  # (nor is what it cut away in front of anything)
            before &= (o + t[:, None] * away) @ c[:3] + c[3] >= 0
        return not bool(before.any())

    def _roof_dot_cuts(self) -> list:
        """[(a, b, c, d)] of the section planes that cut the model now: what is under 0 is not drawn."""
        planes = self.model_actors[0].GetMapper().GetClippingPlanes() if self.model_actors else None
        out = []
        for i in range(planes.GetNumberOfItems() if planes is not None else 0):
            n, o = (np.array(v, float) for v in (planes.GetItem(i).GetNormal(), planes.GetItem(i).GetOrigin()))
            out.append(np.array([*n, -float(n @ o)]))
        return out

    # ------------------------------------------------------------------ drawn
    def _roof_dots_draw(self, render: bool = False) -> None:
        """The dots of the selected roof (none when no roof is selected, or in another tool)."""
        b = self._roof_with_dots()
        points = roof_points.handles(b.roof)[0] if b is not None else []
        self._roof_dot_mark(None)
        if points:
            self._roof_dots_at = np.array(points)
            self._roof_dot_actor("roof_dots", self._roof_dots_at, None, DOT_SIZE)
        else:
            self._roof_dot_gone("roof_dots")
        if render:
            self.plotter.render()

    def _roof_dot_actor(self, name, points, line, size) -> None:
        """Squares with a white rim at *points*, or a thick *line*. (Round points, drawn as spheres, didn't show at all
        on the owner's graphics card.)"""
        import pyvista as pv

        from ..gui import lines_mesh

        looks = [(name, self.view_style.highlight, size, NEARER - 1.0)]
        if line is None:
            looks.append((name + "_rim", "white", size + 4, NEARER))
        for n, colour, wide, near in looks:
            mesh = pv.PolyData(points) if line is None else lines_mesh([line])
            look = {"point_size": wide} if line is None else {"line_width": 6}
            actor = self.plotter.add_mesh(mesh, color=colour, name=n, pickable=False, reset_camera=False,
                                          lighting=False, **look)
            depth_order.from_its_middle(actor)
            actor.GetMapper().SetRelativeCoincidentTopologyPointOffsetParameter(near)
            planes = self.model_actors[0].GetMapper().GetClippingPlanes() if self.model_actors else None
            for i in range(planes.GetNumberOfItems() if planes is not None else 0):
                actor.GetMapper().AddClippingPlane(planes.GetItem(i))

    def _roof_dot_actors(self) -> list:
        """What is drawn here, for the section planes to cut (sketchtools._apply_section)."""
        return [self.plotter.actors.get(n) for n in DRAWN]

    def _roof_dots_follow(self, ren, _event=None) -> None:
        """A frame of *ren* starts: the dots show in it only while the roof is big enough there."""
        dots = self.plotter.actors.get("roof_dots")
        if dots is None:
            return
        points = getattr(self, "_roof_dots_at", None)
        show = points is not None and self._roof_dot_reach(ren, points) > 0
        for n in DRAWN[:2]:
            if n in self.plotter.actors and bool(self.plotter.actors[n].GetVisibility()) != show:
                self.plotter.actors[n].SetVisibility(show)

    def _roof_dot_gone(self, name) -> None:
        for n in (name, name + "_rim"):
            if n in self.plotter.actors:
                self.plotter.remove_actor(n, render=False)

    def _roof_dot_mark(self, e) -> bool:
        """Mark what the mouse is on (None: nothing). True when that changed."""
        key = None if e is None else tuple(np.round(np.concatenate(e[:2]), 6))
        if key == getattr(self, "_roof_dot_hot", None):
            return False
        self._roof_dot_hot = key
        self._roof_dot_gone("roof_dot_hot")
        if e is None:
            if self._roof_hand:
                self._roof_hand = False
                self.plotter.interactor.unsetCursor()
            return True
        point = np.allclose(e[0], e[1])
        self._roof_dot_actor("roof_dot_hot", e[0][None], None if point else np.array(e[:2]), HOT_SIZE)
        self._roof_hand = True
        self.plotter.interactor.setCursor(Qt.PointingHandCursor)
        self.statusBar().showMessage(f"Drag this {'corner' if point else 'line'} of the roof to move it")
        return True

    _roof_hand = False  # the mouse pointer is a hand because of a dot

    def _roof_dot_hover(self, x, y) -> None:
        """gui._on_mouse_move, nothing being dragged or drawn."""
        if getattr(self, "selected_roof", None) is None and getattr(self, "_roof_dot_hot", None) is None:
            return
        if self._roof_dot_mark(self._roof_dot_at(x, y)):
            self.plotter.render()

    # ------------------------------------------------------------------ dragged
    def _begin_roof_dot_drag(self, x, y) -> bool:
        """gui._begin_drag in Move: pressed on a dot or a line of the selected roof."""
        if self.click_mode != "movebld" or self._copy_wanted():
            return False
        e = self._roof_dot_at(x, y, press=True)
        return e is not None and self._roof_dot_drag(e, up=_alt_held(self))

    def _roof_dot_drag(self, e, up: bool = False) -> bool:
        """Start the drag of the corner or line *e* (_roof_dot_at)."""
        b = self._roof_with_dots()
        if b is None:
            return False
        a, c, at = e
        point = bool(np.allclose(a, c))
        self.project.checkpoint()
        self._drag = {"kind": "edge", "roof": True, "ids": [b.id], "a": a, "b": c, "pos": at,
                      "dir": np.array([0.0, 0.0, 1.0]), "point": point, "ground": False,
                      "typed_roof": b.roof.parametric, "base": self.project.building_pose([b.id])}
        if up:
            self._drag.update(lock="z", alt_vertical=True)
        self._roof_dot_mark(None)
        self._hint(f"Moving this {'corner' if point else 'line'} of the roof · up the screen raises it, any other way "
                   "it slides level · arrow keys lock it: Right = red, Left = green, Up = up or down")
        return True

    def _roof_dot_done(self, d) -> None:
        """gui._end_drag: say once that a typed roof became a hand-made one."""
        if d.get("roof") and d.get("typed_roof") and d.get("t"):
            self._hint(HAND_MADE)
