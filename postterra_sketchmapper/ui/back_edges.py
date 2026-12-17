"""SketchUp's Back Edges (K): the edges behind the faces as dashed lines, with any face style (a part of SketchTools).

Every edge is drawn dashed in front of everything, half see-through; the edges you can see are drawn whole under the
dashes, so only the ones behind a face look dashed. The dashes keep about the same size on the screen: when the view
comes to rest twice as near or far, they are made again.
"""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv

PERIOD_PX = 13.0  # a dash and its gap on the screen
DASH_SHARE = 0.57  # how much of it is the dash
DASH_LIMIT = 200_000  # more dashes than this and they get longer
IN_FRONT = -1.0e6  # units towards the eye: in front of every face
OPACITY = 0.55


def dash_lines(P, Q, period: float, limit: int = DASH_LIMIT) -> tuple:
    """(starts, ends) of the dashes along the edges P[i] -> Q[i], a dash and a gap about *period* metres. A dash ends
    at both corners of an edge; an edge shorter than a period gets one dash with room at each end."""
    P, Q = np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3)
    length = np.linalg.norm(Q - P, axis=1)
    keep = length > 1e-9
    P, Q, length = P[keep][:limit], Q[keep][:limit], length[keep][:limit]
    if not len(P):
        return np.zeros((0, 3)), np.zeros((0, 3))
    period = max(float(period), 1e-6)
    while True:
        n = np.maximum(1, np.round(length / period)).astype(np.int64)
        if n.sum() <= limit or n.max() == 1:
            break
        period *= 2.0
    i = np.repeat(np.arange(len(P)), n)
    k = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)
    gap = (1.0 - DASH_SHARE) / DASH_SHARE
    dash = 1.0 / (n + (n - 1) * gap)  # as a share of the edge
    t0 = k * (dash * (1.0 + gap))[i]
    t1 = t0 + dash[i]
    alone = (n == 1)[i] & (length < period)[i]
    t0[alone], t1[alone] = (1.0 - DASH_SHARE) / 2.0, (1.0 + DASH_SHARE) / 2.0
    d = (Q - P)[i]
    return P[i] + d * t0[:, None], P[i] + d * t1[:, None]


class BackEdges:
    back_edges = False
    _back_edges_drawn = False
    _back_edges_period = 0.0

    def toggle_back_edges(self):
        """K: the edges behind the faces, dashed, on or off; the face style stays."""
        self.set_back_edges(not self.back_edges)

    def set_back_edges(self, on: bool):
        self.back_edges = bool(on)
        for box in (getattr(self, "back_edges_act", None), getattr(self, "style_back_edges", None)):
            if box is not None and box.isChecked() != self.back_edges:
                box.blockSignals(True)
                box.setChecked(self.back_edges)
                box.blockSignals(False)
        self._render_style_edges()
        self._render_back_edges()
        self.render_outlines()  # the edges in sight are drawn too, even with Edges off; it renders
        self.statusBar().showMessage("Back Edges on: the edges behind the faces are dashed (K)" if self.back_edges
                                     else "Back Edges off")

    def _back_edges_wanted(self) -> bool:
        return self.back_edges and not self.is_presenting

    def _back_edges_sync(self):
        """Present has started or ended since they were drawn."""
        if self._back_edges_drawn != self._back_edges_wanted():
            self._render_style_edges()
            self._render_back_edges()
        elif getattr(self, "_style_edges_presented", False) != bool(self.is_presenting):
            self._render_style_edges()  # the outlines of drawn flat faces

    def _back_edge_segments(self) -> tuple:
        P, Q = [], []
        hidden = self._hidden_now()[0]
        for line in self._outline_polylines([b for b in self.project.buildings if b.id not in hidden]):
            line = np.asarray(line, float)
            P.append(line[:-1])
            Q.append(line[1:])
        for mesh in self._model_edge_meshes():
            ends = np.asarray(mesh.lines).reshape(-1, 3)[:, 1:]  # every line of these is two points
            pts = np.asarray(mesh.points, float)
            P.append(pts[ends[:, 0]])
            Q.append(pts[ends[:, 1]])
        return (np.vstack(P), np.vstack(Q)) if P else (np.zeros((0, 3)), np.zeros((0, 3)))

    def _back_edges_step(self, lo, hi) -> float:
        """Metres on the model for a dash and its gap, in steps of two so a small move changes nothing."""
        cam = self._main_camera()
        height = max(1, int(self.plotter.interactor.height()))
        if cam.GetParallelProjection():
            seen = 2.0 * float(cam.GetParallelScale())
        else:
            eye = np.array(cam.GetPosition(), float)
            near = np.linalg.norm(eye - np.clip(eye, lo, hi))
            middle = np.linalg.norm(eye - (lo + hi) / 2.0)
            far = max((near + middle) / 2.0, 0.1 * float(np.linalg.norm(hi - lo)), 0.5)
            seen = 2.0 * far * math.tan(math.radians(float(cam.GetViewAngle())) / 2.0)
        return 2.0 ** round(math.log2(max(PERIOD_PX * seen / height, 1e-4)))

    def _render_back_edges(self):
        self.plotter.remove_actor("back_edges", render=False)
        self._back_edges_drawn = self._back_edges_wanted()
        self._back_edges_box = None
        if not self._back_edges_drawn:
            return
        P, Q = self._back_edge_segments()
        if not len(P):
            return
        both = np.vstack([P, Q])
        self._back_edges_box = (both.min(0), both.max(0))
        self._back_edges_period = self._back_edges_step(*self._back_edges_box)
        a, b = dash_lines(P, Q, self._back_edges_period)
        if not len(a):
            return
        pts = np.empty((2 * len(a), 3))
        pts[0::2], pts[1::2] = a, b
        k = np.arange(len(a)) * 2
        mesh = pv.PolyData(pts, lines=np.column_stack([np.full(len(a), 2), k, k + 1]).ravel())
        actor = self.plotter.add_mesh(mesh, color=self._edge_colour_hex(self.view_style.outline), line_width=1.5,
                                      opacity=OPACITY, pickable=False, name="back_edges", reset_camera=False,
                                      lighting=False)
        actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(0.0, IN_FRONT)

    def _back_edges_settled(self):
        """The view has come to rest: dashes that are now twice too long or short are made again."""
        box = getattr(self, "_back_edges_box", None)
        if self._back_edges_drawn and box is not None and self._back_edges_step(*box) != self._back_edges_period:
            self._render_back_edges()
            self._apply_section()
            self.plotter.render()
