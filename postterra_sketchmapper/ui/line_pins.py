"""A start pin and a finish pin on every new line (a part of the main window, in ui/more_tools.PARTS). Our own code.

The owner asked: "every time do a new line make sure it have start pin point to finish pin point". So:

* **while drawing** (Line, 3D Line): the start pin shows at the first click, every point clicked keeps its pin and a
  pin follows the mouse as the finish of the piece under way (``_lp_preview``, actor ``preview_pins``; the window's
  ``_cancel_drawing`` takes it away with the other preview actors);
* **after**: a line the Line or 3D Line tool made is a free-lines model with ``source == lines3d.DRAWN``. Each of its
  points (start, finish and every corner, where two pieces meet and share one pin) is a round dot drawn by the line's
  own actor (``_lp_pin_lines``), so the pins move, hide, fade and are undone with the line and come back on open,
  and they take the line's colour, which is made to read on the light and the dark theme.

Lines from other commands (section cuts, edges of faces, DXF, curves) keep no pins: a curve would be all dots.
Only line actors whose shape changed are looked at, so a big design pays nothing per frame.
"""
from __future__ import annotations

import logging

import numpy as np

from .. import lines3d

log = logging.getLogger(__name__)

PIN_PX = 9.0  # the pin of a kept line, in screen pixels
PREVIEW_PIN_PX = 11.0  # the pins while drawing
PREVIEW_PIN_RGB = "#00e5ff"  # as the preview line


def is_drawn(m) -> bool:
    """Was the line model *m* drawn with the Line or 3D Line tool (so it shows its pins)?"""
    return m is not None and lines3d.is_lines(m) and str(getattr(m, "source", "")).startswith(lines3d.DRAWN)


def pin_points(m) -> np.ndarray:
    """(N, 3) world points of the pins of line model *m*: the start, the finish and every corner of each run, a point
    two runs share once."""
    out = []
    for P, _closed in lines3d.runs_of(m):
        for q in np.asarray(P, float):
            if not any(float(np.linalg.norm(q - o)) <= lines3d.SAME for o in out):
                out.append(q)
    return np.array(out, float).reshape(-1, 3)


def _front(actor) -> None:
    """Pins over the ground photo and faces they lie on (as _pull_line_in_front does for lines)."""
    mapper = actor.GetMapper()
    if hasattr(mapper, "SetRelativeCoincidentTopologyPointOffsetParameter"):
        mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-8.0)


class LinePins:
    # ------------------------------------------------------------------ pins on kept lines
    def _sketch_after_render(self):
        try:
            self._lp_pin_lines()
        except Exception:  # noqa: BLE001 (no pins rather than no picture)
            log.exception("line pins")
        super()._sketch_after_render()

    def _lp_scale(self) -> float:
        try:
            return float(self._md_scale(self.plotter.renderer))
        except Exception:  # noqa: BLE001
            return 1.0

    def _lp_pin_lines(self):
        """Put the pins in the actors of drawn lines that were made again since the last time (ui/more_drawing.py)."""
        drawn = getattr(self, "_md_drawn", None)
        if not drawn:
            return
        import pyvista as pv

        size = None
        for mid, (key, actor, *_rest) in list(drawn.items()):
            mesh = actor.GetMapper().GetInput()
            if getattr(actor, "_lp_key", None) == key and (mesh is None or not getattr(actor, "_lp_on", False)
                                                           or mesh.GetNumberOfVerts() > 0):
                continue  # looked at already, and still as it was
            m = self.project.model(mid)
            actor._lp_key, actor._lp_on = key, is_drawn(m)
            if not actor._lp_on or mesh is None:
                continue
            P = pin_points(m)
            if not len(P):
                continue
            mesh = pv.wrap(mesh)
            n = int(mesh.n_points)
            pins = pv.PolyData(np.vstack([np.asarray(mesh.points, float).reshape(-1, 3), P]),
                               lines=mesh.lines if mesh.n_lines else None,
                               verts=np.column_stack([np.ones(len(P), np.int64), n + np.arange(len(P))]).ravel())
            actor.GetMapper().SetInputData(pins)
            if size is None:
                size = PIN_PX * self._lp_scale()
            prop = actor.GetProperty()
            prop.SetPointSize(size)
            prop.SetRenderPointsAsSpheres(True)
            _front(actor)

    # ------------------------------------------------------------------ pins while drawing
    def _lp_preview(self, points):
        """Pins at *points* (the clicked ones, then the one under the mouse) while a line is drawn."""
        try:
            import pyvista as pv

            P = np.asarray([p for p in points if p is not None], float).reshape(-1, 3)
            if not len(P):
                self.plotter.remove_actor("preview_pins", render=False)
                return
            mesh = pv.PolyData(P)  # (bare points: a vertex cell each)
            actor = self.plotter.actors.get("preview_pins")
            if actor is not None and self.plotter.renderer.HasViewProp(actor):
                actor.GetMapper().GetInput().ShallowCopy(mesh)
                return
            actor = self.plotter.add_mesh(mesh, color=PREVIEW_PIN_RGB, point_size=PREVIEW_PIN_PX * self._lp_scale(),
                                          render_points_as_spheres=True, pickable=False, name="preview_pins",
                                          reset_camera=False, lighting=False, render=False)
            _front(actor)
        except Exception:  # noqa: BLE001 (the line is drawn without its pins rather than not at all)
            log.exception("line pins while drawing")
