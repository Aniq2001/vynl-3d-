"""Circle, Polygon and the arcs as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code:
IngeTrazo is GPL, only what its tools do on screen was looked at.

* Circle: one corner points at the mouse (as the Polygon's did); the label reads "R 3.00 m (24 sides)", no spoke;
  3 sides or more.
* Circle / Polygon: a whole number typed **before the centre** is the number of sides ("8 sides").
* 2 Point and 3 Point Arc: **16 pieces** unless a count is typed (12s); the count stays for the next arcs.
* 3 Point Arc on the ground leaves the **arc** (an open curve), no longer goes on into a Polygon outline.
"""
from __future__ import annotations

import numpy as np

ARC_PIECES = 16
ROUND = ("circle", "ngon")


class IngeRound:
    def _install_inge_round(self) -> tuple:
        if getattr(self, "_arc3_pieces", None) is None:
            self._arc3_pieces = ARC_PIECES
        if getattr(self, "_arc2_pieces", None) is None:
            self._arc2_pieces = ARC_PIECES
        box = getattr(self, "circle_sides", None)
        if box is not None:
            box.setMinimum(3)
        return [], {}

    def _round_outline(self, centre, radius):
        from ..modeling import regular_polygon

        if getattr(self, "click_mode", None) != "circle":
            return super()._round_outline(centre, radius)
        return regular_polygon(centre, radius, sides=self.circle_sides.value(),
                               start_deg=getattr(self, "_ngon_turn", 0.0))  # a corner at the mouse

    def _sketch_mouse_move(self, x, y):
        got = super()._sketch_mouse_move(x, y)
        if getattr(self, "click_mode", None) in ROUND and self._circle_center is not None and \
                getattr(self, "_face_draw", None) is None:
            self._ig_round_preview(x, y)
        return got

    def _ig_round_preview(self, x, y):
        """The ring only, and "R 3.00 m (24 sides)" by the mouse."""
        p = self._ground_point(x, y)
        if p is None:
            return
        c = np.asarray(self._circle_center, float)[:2]
        xy = np.asarray(self._cad_xy(p[:2], np.array([*c, p[2]]), (x, y))[0], float)[:2]
        r = float(np.linalg.norm(xy - c))
        if r < 0.05:
            return
        ring = np.asarray(self._round_outline(c, r).exterior.coords)
        z = self._ground_overlay_z(p[2], 0.002) if hasattr(self, "_ground_overlay_z") else p[2] + 0.002
        sides = self._round_sides_box().value()
        self._show_preview([np.column_stack([ring, np.full(len(ring), z)])], [[*xy, z]],
                           [f"R {r:.2f} m ({sides} sides)"])

    def _su_draw_typed(self, text) -> bool:
        t = str(text).strip()
        if (getattr(self, "click_mode", None) in ROUND and self._circle_center is None
                and getattr(self, "_face_draw", None) is None and getattr(self, "_pd", None) is None
                and t.isdigit()):
            n = int(t)
            if n < 3:
                self.statusBar().showMessage("3 sides or more")
                return True
            box = self._round_sides_box()
            box.setValue(min(n, box.maximum()))
            self.statusBar().showMessage(f"{box.value()} sides · click the centre")
            self.cmd_bar.log(f"{box.value()} sides")
            return True
        return super()._su_draw_typed(text)

    def _arc3_finish(self) -> bool:
        st = self._arc3_state()
        if st is None or st.get("face") is not None:
            return super()._arc3_finish()
        a, t, b = st["pts"]
        arc = self._arc3_arc(a, t, b)
        if arc is None:
            return super()._arc3_finish()  # (a straight line: it says so)
        pts, _c, r, _arrive = arc
        z = float(np.asarray(a, float)[2]) if len(np.asarray(a)) > 2 else float(self.project.ground_z())
        line = [np.array([*np.asarray(q, float)[:2], z]) for q in [a, *pts]]
        self._su_state = None
        self._cancel_drawing()
        ok = self._pd_finish(np.asarray(line, float), False)
        if ok:
            self._hint(f"Arc drawn: radius {r:.2f} m, {len(line) - 1} pieces · click to start another")
        return ok
