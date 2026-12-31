"""The drawing axes in the 3D view, as SketchUp shows them (a part of RectAxes). Our own code.

Three hairlines through the axes' origin, red (X), green (Y) and blue (Z): solid the positive way, dotted the other way,
and without an end, so they run to the edge of the picture or to the horizon. View > Axes shows or hides them.

They are laid out again at the start of each frame that looks from somewhere else (each view has its own):

* the dots keep their size on the screen, near and far (ui/guide_look.py's dashes, one pixel or so long);
* only what the picture shows is drawn, and what lies outside the camera's depth range is pulled onto its near or far
  plane along the line of sight: it stays where it is on the screen. So lines without an end neither count as part of
  the design (Fit, the depth range, which would get too coarse to work close by) nor are cut off behind it.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from .guide_look import clip_matrix, screen_dashes

NAMES = ("draw_axes_red", "draw_axes_green", "draw_axes_blue")
COLOURS = ("#d8232f", "#12954f", "#2458c8")
COLOURS_ON_DARK = ("#ff5a5f", "#3ecf7a", "#6f9bff")
WIDTH = 1.0  # pixels
DOT_PX, DOT_GAP_PX = 1.5, 4.0
REACH_NAME = "ground_reach"  # stands in for the ground while it is hidden
REACH = 1e5  # metres: past the horizon of any design
WHOLE = 1e9  # a "dash" this many pixels long is the whole line


def _depth(P, cam) -> np.ndarray:
    return (P - np.array(cam.GetPosition(), float)) @ np.array(cam.GetDirectionOfProjection(), float)


def _cut(a, b, cam, depths) -> tuple:
    """The line a -> b in pieces, cut where it passes the *depths*."""
    da, db = _depth(np.vstack([a, b]), cam)
    ts = [0.0, 1.0]
    if abs(db - da) > 1e-12:
        ts += [t for d in depths if 0.0 < (t := (d - da) / (db - da)) < 1.0]
    P = a + (b - a) * np.sort(ts)[:, None]
    return P[:-1], P[1:]


def into_depth(P, cam, near: float, far: float) -> np.ndarray:
    """*P* moved along the line of sight to a depth between *near* and *far*: the same places on the screen."""
    P = np.asarray(P, float).reshape(-1, 3)
    d = _depth(P, cam)
    to = np.clip(d, near, far)
    if cam.GetParallelProjection():
        return P + np.array(cam.GetDirectionOfProjection(), float) * (to - d)[:, None]
    eye = np.array(cam.GetPosition(), float)
    return eye + (P - eye) * (to / np.maximum(d, 1e-9))[:, None]


def axis_mesh(origin, direction, ren, px: float = 1.0) -> pv.PolyData:
    """What *ren* shows of one axis: a solid line along *direction* from *origin* and dots the other way. *px*: screen
    pixels to a pixel at 100 %."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    cam, to_clip, size = ren.GetActiveCamera(), clip_matrix(ren), ren.GetSize()
    near, far = cam.GetClippingRange()
    near, far = near + (far - near) * 1e-6, far - (far - near) * 1e-3
    A, B = screen_dashes([o], [o + d * REACH], to_clip, size, WHOLE, 0.0)
    if len(A):
        A, B = _cut(A[0], B[0], cam, (near, far))
    a, b = screen_dashes([o], [o - d * REACH], to_clip, size, DOT_PX * px, DOT_GAP_PX * px)
    A, B = into_depth(np.vstack([A, a]), cam, near, far), into_depth(np.vstack([B, b]), cam, near, far)
    if not len(A):  # out of the picture: an empty mesh would make VTK complain
        A = B = into_depth([o], cam, near, far)
    pts = np.empty((2 * len(A), 3))
    pts[0::2], pts[1::2] = A, B
    k = np.arange(len(A)) * 2
    return pv.PolyData(pts, lines=np.column_stack([np.full(len(A), 2), k, k + 1]).ravel())


def reach_mesh(cx: float, cy: float, z: float, size: float) -> pv.PolyData:
    """As far as a ground of *size* metres round (cx, cy) reaches, with nothing to see: a triangle without an area at
    each corner. The camera's depth range comes from what is in the scene; round a small design alone it is so tight
    that a building dragged a few metres towards the eye would leave it, and be cut away."""
    h = size / 2.0
    pts = np.repeat([[cx + i * h, cy + j * h, z] for i in (-1, 1) for j in (-1, 1)], 3, axis=0)
    return pv.PolyData(pts, faces=np.column_stack([np.full(4, 3), np.arange(12).reshape(4, 3)]).ravel())


class SceneAxes:
    _axis_rows = None  # actor name -> {"actor", "origin", "direction", "key" (the view it is drawn for)}

    def _axes_wanted(self) -> bool:
        """View > Axes, but not while presenting to a customer, nor over scan points (as the ground)."""
        act = getattr(self, "show_axes_act", None)
        points = self.points_actor is not None and self.show_points.isChecked()
        return (act is None or act.isChecked()) and not self.is_presenting and not points

    def _render_draw_axes(self) -> None:
        """gui.render_ground: the axes through their origin, on the ground unless they were placed at a height."""
        if not self._axes_wanted():
            self._axis_rows = None
            for name in NAMES:
                self.plotter.remove_actor(name, render=False)
            return
        o, *ways = self.draw_axes_3d()
        if not self.axes_tilted() and abs(float(o[2])) < 1e-6:
            o = np.array([o[0], o[1], self.project.base_ground_z()], float)
        dark = sum(pv.Color(self.view_style.bg).float_rgb) / 3.0 < 0.5
        ren, rows = self.plotter.renderer, {}
        for name, way, colour in zip(NAMES, ways, COLOURS_ON_DARK if dark else COLOURS):
            mesh = axis_mesh(o, way, ren, self._guide_px())
            actor = self.plotter.actors.get(name)
            if actor is None:
                actor = self.plotter.add_mesh(mesh, color=colour, name=name, pickable=False, reset_camera=False,
                                              lighting=False, render=False)
                actor.UseBoundsOff()  # never a part of the design (Fit, the camera's depth range)
                # as the grid (gui.render_ground): behind a face lying on the ground, in front of the ground; and just in
                # front of the grid, whose own line may run in the same place
                actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(0.0, 11.0)
            else:
                actor.GetMapper().GetInput().ShallowCopy(mesh)
                actor.GetProperty().SetColor(*pv.Color(colour).float_rgb)
            actor.GetProperty().SetLineWidth(WIDTH * self._guide_px())
            rows[name] = {"actor": actor, "origin": o, "direction": way, "key": self._axes_view_key(ren)}
        self._axis_rows = rows

    def _axes_view_key(self, ren) -> tuple:
        cam = ren.GetActiveCamera()
        return clip_matrix(ren).tobytes(), tuple(ren.GetSize()), cam.GetClippingRange(), self._guide_px()

    def _axes_follow(self, ren, _event=None) -> None:
        """A frame of *ren* starts: lay the axes out for where it looks from, if that is new."""
        if not self._axis_rows:
            return
        key = self._axes_view_key(ren)
        for name, row in self._axis_rows.items():
            if row["key"] != key and self.plotter.actors.get(name) is row["actor"]:
                row["actor"].GetMapper().GetInput().ShallowCopy(
                    axis_mesh(row["origin"], row["direction"], ren, self._guide_px()))
                row["key"] = key
