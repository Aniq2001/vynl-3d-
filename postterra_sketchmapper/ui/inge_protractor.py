"""The Protractor as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL,
only what its tool does on screen was looked at.

* **Snapping by distance**: with the mouse near the vertex (within 75 px on screen, 1.25 x the disc) the angle snaps
  to the 15 degree ticks; farther out it is free, to 0.1 degree (before, it snapped only with the grid on).
* **Typed** with the base line set: the size typed goes the way the mouse is (its side of the base line); the sign
  typed is not used. Before the base line, typing does nothing.
* **Retype**: straight after a guide is made, a number typed turns THAT guide to the new angle (minus: to the other
  side of the base line), one undo step each, until the next click or another tool.
* Picking the tool always starts with guides on; a tap of Ctrl says "Create guides: on" / "Create guides: off -
  measure only"; measuring only says "Angle: +30.0°".
"""
from __future__ import annotations

import numpy as np

TICK_PX = 1.25 * 60.0
HINT_IDLE = "Click the vertex of the angle"
HINT_STARTED = "Click the start of the angle, then the end; or type the degrees"


class IngeProtractor:
    _ig_pr_hot = None  # the guide just made: {"guide", "c", "n", "u", "u3", "flat", "side"}

    def _install_inge_protractor(self) -> tuple:
        return [], {}

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._ig_pr_hot = None
        if mode == "protractor":
            self._protractor_measure = False  # guides on, each time the tool is picked
            self._hint(HINT_IDLE)

    # ------------------------------------------------------------------ the angle
    def _ig_pr_near(self) -> bool:
        """Is the mouse within the disc's tick zone of the vertex (screen pixels)?"""
        from ..gui import _world_to_display

        st, mouse = self._su_state, getattr(self, "_last_mouse", None)
        if st is None or mouse is None:
            return True
        try:
            sx, sy = _world_to_display(self.plotter, np.asarray(st["c"], float), self._renderer_at(*mouse))[:2]
            dpr = self.plotter.interactor.devicePixelRatioF()
        except (AttributeError, TypeError, ValueError):
            return True
        return float(np.hypot(sx - mouse[0], sy - mouse[1])) <= TICK_PX * dpr

    def _protractor_angle(self, q) -> float:
        from .protractor_gizmo import signed_angle_in_plane
        from .sketchup_tools import signed_angle

        st = self._su_state
        if getattr(self, "click_mode", None) != "protractor" or st is None:
            return super()._protractor_angle(q)
        n = np.asarray(st.get("n", (0.0, 0.0, 1.0)), float)[:3]
        if abs(n[2]) >= 0.999 and st.get("u3") is None:
            a = signed_angle(st["u"], q[:2] - st["c"][:2])
        else:
            u3 = st.get("u3")
            if u3 is None:
                u3 = np.array([st["u"][0], st["u"][1], 0.0], float)
            a = signed_angle_in_plane(u3, np.asarray(q, float)[:3] - np.asarray(st["c"], float)[:3], n)
        return round(a / 15.0) * 15.0 if self._ig_pr_near() else round(a, 1)

    # ------------------------------------------------------------------ clicks, typed
    def _protractor_click(self, x, y) -> bool:
        self._ig_pr_hot = None  # a click ends the retype
        ok = super()._protractor_click(x, y)
        st = self._su_state
        if ok and st is not None and st.get("mode") == "protractor":
            self._hint(HINT_STARTED)
        return ok

    def _protractor_typed(self, text) -> bool:
        from .sketchup_tools import parse_angle

        st = self._su_state
        a = parse_angle(text)
        if a is None:
            return False
        if st.get("u") is None:
            self.statusBar().showMessage("Click the start of the angle first")
            return True  # before the base line typing does nothing
        side = 1.0
        mouse = getattr(self, "_last_mouse", None)
        if mouse is not None:
            c = np.asarray(st["c"], float)[:3]
            q = self._protractor_plane_point(*mouse, c, np.asarray(st.get("n", (0.0, 0.0, 1.0)), float)[:3])
            if q is not None and self._protractor_angle(np.asarray(q, float)[:3]) < 0:
                side = -1.0
        return super()._protractor_typed(f"{side * abs(a):g}")

    def _su_typed(self, text) -> bool:
        hot = self._ig_pr_hot
        if hot is not None and self.click_mode == "protractor" and self._su_state is None:
            got = self._ig_pr_retype(hot, text)
            if got is not None:
                return got
        return super()._su_typed(text)

    def _ig_pr_retype(self, hot, text):
        from .sketchup_tools import parse_angle

        a = parse_angle(text)
        if a is None:
            return None
        prj = self.project
        i = next((k for k, g in enumerate(prj.guides) if g is hot["guide"]), None)
        if i is None:
            self._ig_pr_hot = None
            return True  # that guide was deleted meanwhile: nothing
        deg = hot["side"] * abs(a) * (-1.0 if a < 0 else 1.0)
        before = len(prj._undo)
        prj._view_checkpoint()
        del prj.guides[i]
        self._ig_pr_hot = None
        if hot["flat"]:
            ok = super().add_angle_guide(hot["c"], hot["u"], deg)
        else:
            ok = super().add_3d_angle_guide(hot["c"], hot["n"], hot["u3"], deg)
        del prj._undo[before + 1:]  # one undo step
        if ok and prj.guides:
            self._ig_pr_hot = dict(hot, guide=prj.guides[-1], side=1.0 if deg >= 0 else -1.0)
            self.statusBar().showMessage(f"Guide line turned to {deg:+.1f}° (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ results
    def _ig_pr_made(self, before, c, n, u, u3, flat, degrees):
        prj = self.project
        if len(prj.guides) > before:
            self._ig_pr_hot = {"guide": prj.guides[-1], "c": np.asarray(c, float), "n": n, "u": u, "u3": u3,
                               "flat": flat, "side": 1.0 if degrees >= 0 else -1.0}
        self._hint(HINT_IDLE)

    def _ig_pr_measured(self, degrees) -> bool:
        self._su_state = None
        self._cancel_drawing()
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        msg = f"Angle: {float(degrees):+.1f}°"
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg, 4000)
        self._hint(HINT_IDLE)
        return True

    def add_angle_guide(self, centre, base_u, degrees: float) -> bool:
        if self.click_mode == "protractor" and getattr(self, "_protractor_measure", False):
            return self._ig_pr_measured(degrees)
        before = len(self.project.guides)
        ok = super().add_angle_guide(centre, base_u, degrees)
        if ok and self.click_mode == "protractor":
            self._ig_pr_made(before, centre, None, np.asarray(base_u, float), None, True, degrees)
        return ok

    def add_3d_angle_guide(self, centre, normal, base_u, degrees: float) -> bool:
        if self.click_mode == "protractor" and getattr(self, "_protractor_measure", False):
            return self._ig_pr_measured(degrees)
        before = len(self.project.guides)
        ok = super().add_3d_angle_guide(centre, normal, base_u, degrees)
        if ok and self.click_mode == "protractor":
            self._ig_pr_made(before, centre, np.asarray(normal, float), None, np.asarray(base_u, float), False, degrees)
        return ok

    def _ctrl_tapped(self):
        if self.click_mode != "protractor":
            return super()._ctrl_tapped()
        done = super()._ctrl_tapped()
        measure = getattr(self, "_protractor_measure", False)
        self.statusBar().showMessage("Create guides: off - measure only" if measure else "Create guides: on", 3000)
        return done
