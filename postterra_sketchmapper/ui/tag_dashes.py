"""A tag's dashes (Default Tray > Tags > Dashes): the edges of everything on the tag drawn dashed, dotted, dash-dot or
in long dashes in the 3D view (a part of SketchTools).

As with Back Edges (ui/back_edges.py) the dashes keep about the same size on the screen: when the view comes to rest
twice as near or far, they are made again.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from .. import depth_order, group_tags, line_erase

# the tag's style: (pixels from one dash to the next like it, the parts drawn of each such stretch)
PATTERNS = {
    "Dashed": (13.0, ((0.0, 0.57),)),
    "Dotted": (6.0, ((0.0, 0.3),)),
    "Dash-Dot": (22.0, ((0.0, 0.5), (0.7, 0.8))),
    "Long Dash": (30.0, ((0.0, 0.72),)),
}
LIMIT = 200_000  # more stretches than this and they get longer


def pattern_lines(P, Q, period: float, parts, limit: int = LIMIT) -> tuple:
    """(starts, ends) of the dashes along the edges P[i] -> Q[i]: about *period* metres from one to the next, *parts*
    ((from, to) in shares of it) drawn. An edge starts and ends with its first dash; a very short one is whole."""
    P, Q = np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3)
    length = np.linalg.norm(Q - P, axis=1)
    keep = length > 1e-9
    P, Q, length = P[keep], Q[keep], length[keep]
    if not len(P):
        return np.zeros((0, 3)), np.zeros((0, 3))
    first = parts[0][1]
    period = max(float(period), 1e-6)
    while True:
        n = np.maximum(0, np.round(length / period - first)).astype(np.int64)  # whole stretches, then one dash more
        if n.sum() <= limit:
            break
        period *= 2.0
    whole = n == 0
    unit = 1.0 / (n + first)  # a stretch as a share of its edge
    i = np.repeat(np.arange(len(P)), n)
    k = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)
    starts, ends = [P[whole], (Q - (Q - P) * (first * unit)[:, None])[~whole]], [Q[whole], Q[~whole]]
    d = (Q - P)[i]
    for a, b in parts:
        starts.append(P[i] + d * ((k + a) * unit[i])[:, None])
        ends.append(P[i] + d * ((k + b) * unit[i])[:, None])
    return np.vstack(starts), np.vstack(ends)


class TagDashes:
    _tag_dash_edges = ()  # (style, (points, points), RGB 0..1) of what is drawn dashed now
    _tag_dash_drawn = None  # the length they were made for

    def _dashed_tags(self) -> dict:
        """{tag: its dash style} of the tags whose edges are dashed."""
        return {lay.name: lay.dash for lay in getattr(self.project, "layers", ())
                if getattr(lay, "dash", "") in PATTERNS}

    def _dashed_model(self, m) -> bool:
        return group_tags.tag_of(self.project, "model", m.id) in self._dashed_tags()

    def _draw_tag_dashes(self, blocks):
        """Draw the edges of *blocks* [(style, points, points in each line, RGB 0..1)] as dashes, with those of the
        models on dashed tags where the style shows model edges; None: edges are not shown, take them all away."""
        edges = []
        for style, P, n, rgb in blocks or ():
            if len(P):
                last = np.cumsum(n) - 1
                starts = np.ones(len(P), bool)
                starts[last] = False
                at = np.flatnonzero(starts)
                edges.append((style, (P[at], P[at + 1]), rgb))
        edges += self._model_tag_dashes() if blocks is not None else []
        self._tag_dash_edges = edges
        self._make_tag_dashes()

    def _model_tag_dashes(self) -> list:
        from .sketchtools import EDGE_STYLES

        tags = self._dashed_tags()
        if not tags:
            return []
        every = self.face_style in EDGE_STYLES or self._back_edges_wanted()
        from PySide6 import QtGui

        rgb = np.array(QtGui.QColor(self._edge_colour_hex(self.view_style.outline)).getRgbF()[:3])
        out = []
        for m, mesh in self._model_edges(lambda m: self._dashed_model(m) and (every or line_erase.is_drawn_face(m))):
            ends = np.asarray(mesh.lines).reshape(-1, 3)[:, 1:]  # every line of these is two points
            pts = np.asarray(mesh.points, float)
            out.append((tags[group_tags.tag_of(self.project, "model", m.id)], (pts[ends[:, 0]], pts[ends[:, 1]]), rgb))
        return out

    def _make_tag_dashes(self):
        self.plotter.remove_actor("tag_dashes", render=False)
        self._tag_dash_drawn = None
        if not self._tag_dash_edges:
            return
        ends = np.vstack([p for _s, pq, _c in self._tag_dash_edges for p in pq])
        self._tag_dash_box = (ends.min(0), ends.max(0))
        self._tag_dash_drawn = step = self._back_edges_step(*self._tag_dash_box)
        starts, stops, cols = [], [], []
        for style, (P, Q), rgb in self._tag_dash_edges:
            px, parts = PATTERNS[style]
            a, b = pattern_lines(P, Q, step * px / PATTERNS["Dashed"][0], parts)
            starts.append(a)
            stops.append(b)
            cols.append(np.repeat((np.asarray(rgb, float).reshape(1, 3) * 255).astype(np.uint8), 2 * len(a), axis=0))
        a, b = np.vstack(starts), np.vstack(stops)
        pts = np.empty((2 * len(a), 3))
        pts[0::2], pts[1::2] = a, b
        k = np.arange(len(a)) * 2
        mesh = pv.PolyData(pts, lines=np.column_stack([np.full(len(a), 2), k, k + 1]).ravel())
        mesh["rgb"] = np.vstack(cols)
        depth_order.line_on_face(self.plotter.add_mesh(mesh, scalars="rgb", rgb=True, line_width=2, pickable=False,
                                                       name="tag_dashes", reset_camera=False, lighting=False))

    def _tag_dashes_settled(self):
        """The view has come to rest: dashes that are now twice too long or short are made again."""
        if self._tag_dash_drawn is not None and self._back_edges_step(*self._tag_dash_box) != self._tag_dash_drawn:
            self._make_tag_dashes()
            self._apply_section()
            self.plotter.render()
