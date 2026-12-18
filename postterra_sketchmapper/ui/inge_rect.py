"""The Rectangle tool's square cue and typed side as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS).
Our own code: IngeTrazo is GPL, only what its tool does on screen was looked at.

* **Square**: when the two sides are within 4 % of the longer one, the far corner goes to a perfect square (the
  longer side wins, the corner stays on the mouse's side); the label says "Square" and a diagonal shows. A corner or
  middle the mouse snapped to wins over the square.
* **A lone typed number** sets the side the mouse was stretching; the other side keeps its shown size (from the
  centre: the whole side). ``w,h`` works as before.
"""
from __future__ import annotations

import numpy as np

from .. import cad

SQUARE_TOL = 0.04  # sides this close (of the longer one) make a square
DIAG = "ig_rect_diag"
DIAG_RGB = "#d946ef"
POINT_SNAPS = (cad.ENDPOINT, cad.MIDPOINT, cad.CENTER, cad.INTERSECTION)


class IngeRect:
    _ig_square = False
    _ig_typed_rect = False  # a typed size is exact: no square
    _ig_rect_side = None  # "w" or "h": the side the mouse stretched last
    _ig_rect_wh = None
    _ig_rect_cur = None
    _ig_snap_kind = None

    def _install_inge_rect(self) -> tuple:
        return [], {}

    def _ig_plain_rect(self) -> bool:
        return (getattr(self, "click_mode", None) == "rect" and bool(self._draw_pts)
                and not (hasattr(self, "_rect_is_turned") and self._rect_is_turned()))

    def _ig_square_xy(self, xy):
        """(*xy*, or *xy* moved so the rectangle is a square, is it one?)."""
        xy = np.asarray(xy, float)[:2]
        if not self._ig_plain_rect() or self._ig_typed_rect or self._ig_snap_kind in POINT_SNAPS:
            return xy, False
        first = np.asarray(self._draw_pts[0], float)[:2]
        d = xy - first
        w, h = abs(float(d[0])), abs(float(d[1]))
        big = max(w, h)
        if big < 1e-6 or abs(w - h) > SQUARE_TOL * big:
            return xy, False
        return first + np.array([big if d[0] >= 0 else -big, big if d[1] >= 0 else -big]), True

    # ------------------------------------------------------------------ hooks
    def _cad_xy(self, xy, base=None, screen=None):
        out = super()._cad_xy(xy, base, screen)
        snap = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        self._ig_snap_kind = getattr(snap, "kind", None)
        return out

    def _rect_poly(self, xy):
        xy, self._ig_square = self._ig_square_xy(xy)
        return super()._rect_poly(xy)

    def _rect_label(self, xy) -> str:
        if self._ig_plain_rect():
            first = np.asarray(self._draw_pts[0], float)[:2]
            raw = np.asarray(xy, float)[:2]
            w, h = np.abs(raw - first)
            if self._ig_rect_wh is not None:  # which side the mouse is stretching
                dw, dh = abs(w - self._ig_rect_wh[0]), abs(h - self._ig_rect_wh[1])
                if max(dw, dh) > 1e-6:
                    self._ig_rect_side = "w" if dw >= dh else "h"
            self._ig_rect_wh, self._ig_rect_cur = (float(w), float(h)), raw
        sq_xy, square = self._ig_square_xy(xy)
        text = super()._rect_label(sq_xy)
        return text + " · Square" if square else text

    def _su_draw_move(self, x, y) -> bool:
        done = super()._su_draw_move(x, y)
        self._ig_rect_diagonal()
        return done

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._ig_rect_side = self._ig_rect_wh = self._ig_rect_cur = None
        self._ig_rect_diagonal(off=True)

    def _ig_rect_diagonal(self, off=False):
        """The square's diagonal, while the square cue is on."""
        try:
            if off or not (self._ig_plain_rect() and self._ig_square and self._ig_rect_cur is not None):
                if DIAG in self.plotter.actors:
                    self.plotter.remove_actor(DIAG, render=False)
                return
            import pyvista as pv

            first = np.asarray(self._draw_pts[0], float)[:2]
            far, _sq = self._ig_square_xy(self._ig_rect_cur)
            a = first - (far - first) if getattr(self, "_rect_from_centre", False) else first
            z = float(self._ground_overlay_z(float(self.project.ground_z()), 0.002))
            self.plotter.add_mesh(pv.Line((*a, z), (*far, z)), name=DIAG, color=DIAG_RGB, line_width=2,
                                  pickable=False, reset_camera=False, render=False)
        except Exception:  # noqa: BLE001 (a cue only)
            pass

    def _rect_typed_size(self, text):
        t = str(text).strip()
        if (self._ig_plain_rect() and t and self._ig_rect_cur is not None
                and not any(c in t for c in ",;@<x ")):
            try:
                size = float(cad.parse_length(t))
            except Exception:  # noqa: BLE001 (not a length: as before)
                size = None
            if size is not None and size > 0:
                return self._ig_rect_one_side(size)
        self._ig_typed_rect = True
        try:
            return super()._rect_typed_size(text)
        finally:
            self._ig_typed_rect = False

    def _ig_rect_one_side(self, size) -> bool:
        """A lone number: the side the mouse was stretching gets it, the other keeps its shown size."""
        first = np.asarray(self._draw_pts[0], float)[:2]
        d = np.asarray(self._ig_rect_cur, float) - first
        w, h = abs(float(d[0])), abs(float(d[1]))
        side = self._ig_rect_side or ("w" if w >= h else "h")
        part = size / 2.0 if getattr(self, "_rect_from_centre", False) else size
        if side == "w":
            w = part
        else:
            h = part
        if min(w, h) < 1e-6:
            self.statusBar().showMessage("Rectangle needs two sides: move the mouse to show the other side")
            return True
        corner = first + np.array([w if d[0] >= 0 else -w, h if d[1] >= 0 else -h])
        self.cmd_bar.log(f"Rectangle: {'width' if side == 'w' else 'height'} {size:g}")
        self._ig_typed_rect = True
        try:
            return self._rect_xy(corner)
        finally:
            self._ig_typed_rect = False
            self._ig_rect_diagonal(off=True)
