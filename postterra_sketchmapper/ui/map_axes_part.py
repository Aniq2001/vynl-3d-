"""The drawing axes follow the building on the map (a part of the main window, in ui/more_tools.PARTS).

The owner's video of 18 December: tracing a turned building on an orthophoto, each side snapped to the map's north
and east and the shape came out crooked. Now, while a shape started on a ground map is drawn (Line, Polygon,
Freehand by clicks, ...), the red and green axes are turned to the direction the photo's edges run in round its first
point (map_axes.py), so every side snaps along the building or square to it. AXIS (F6) off, or axes turned by hand
(Axes tool), leaves them as they are.
"""
from __future__ import annotations

import numpy as np

from .. import map_axes


class MapAxesPart:
    _mxa_cache = None  # ((project id, x, y), angle or None) for the shape under way

    def _install_map_axes(self) -> tuple:
        return [], {}

    def _infer_axes_angle(self) -> float:
        base = super()._infer_axes_angle()
        if abs(base) > 1e-9 or not getattr(self, "axis_snap_on", True):
            return base  # turned by hand (Axes tool), or AXIS off
        start = self._mxa_start()
        if start is None:
            return base
        key = (id(self.project), round(float(start[0]), 2), round(float(start[1]), 2))
        c = self._mxa_cache
        if c is None or c[0] != key:
            try:
                ang = map_axes.map_angle_at(self.project, float(start[0]), float(start[1]))
            except Exception:  # noqa: BLE001 (no map, or a picture that can't be read: the axes stay)
                ang = None
            self._mxa_cache = c = (key, ang)
            if ang is not None and abs(ang) >= 0.5:
                self.statusBar().showMessage(f"The axes follow the building on the map: turned {ang:.1f}° · AXIS "
                                             "(F6) turns axis snapping off", 8000)
        return base if c[1] is None else float(c[1])

    def map_axes_angle(self) -> float | None:
        """The angle the axes are turned to for the shape under way (None: not turned by the map)."""
        c = self._mxa_cache
        return None if c is None or self._mxa_start() is None else c[1]

    def _mxa_start(self):
        """The first point of the shape under way (Freehand, Line, Polygon ...), else None."""
        st = getattr(self, "_su_state", None)
        if isinstance(st, dict) and st.get("pts"):
            return np.asarray(st["pts"][0], float)
        il = getattr(self, "_il", None)
        if isinstance(il, dict) and il.get("pts"):
            return np.asarray(il["pts"][0], float)
        pts = getattr(self, "_draw_pts", None)
        if pts:
            return np.asarray(pts[0], float)
        return None
