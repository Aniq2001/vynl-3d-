"""The Section Plane tool as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo
is GPL, only what its tool does on screen was looked at.

* Before the click a **glyph** follows the mouse: a 2.4 m square on the face under it (on open ground: level), with a
  0.6 m whisker toward the side that is cut away; red / green / blue when it is square to an axis, magenta otherwise.
* The click puts the plane **exactly there** (before: 0.3 m inside the wall, then dragged), named "Section N"; it is the
  one active cut (the others are switched off, in the same undo step); the tool then goes back to **Select**.
  Move / Rotate place it after that; a double-click on its frame turns the cut on or off.
* On open ground the plane lies level and cuts away the side the camera is on.
"""
from __future__ import annotations

import numpy as np

GLYPH = "ig_sec_glyph"
HINT = "Click a face to place the section plane"
PLACED = "Section plane placed - double-click toggles the cut; Move/Rotate reposition it"
AXIS_INK = ((0.85, 0.15, 0.15), (0.10, 0.65, 0.20), (0.15, 0.35, 0.95))
MAGENTA = (0.85, 0.20, 0.85)


class IngeSection:
    def _install_inge_section(self) -> tuple:
        return [], {}

    def _ig_sec_at(self, x, y):
        """(point, unit normal toward the camera) where a plane would go, or None."""
        hit = self._surface_hit(x, y)
        if hit is not None:
            pos, n, _two = hit
            n = np.asarray(n, float)
            return np.asarray(pos, float), n / max(float(np.linalg.norm(n)), 1e-12)
        p = self._ground_point(x, y)
        if p is None:
            return None
        o, _ray = self._display_ray(x, y)
        up = 1.0 if float(o[2]) >= float(p[2]) else -1.0
        return np.asarray(p, float), np.array([0.0, 0.0, up])

    def _begin_section_drag(self, x, y):
        if getattr(self, "click_mode", None) != "section":
            return super()._begin_section_drag(x, y)
        got = self._ig_sec_at(x, y)
        if got is None:
            self._hint(HINT)
            return False
        pos, toward = got
        prj = self.project
        others = [int(sp["id"]) for sp in prj.active_section_planes()]
        sp = prj.add_section_plane(pos, -toward, name=f"Section {len(prj.section_planes) + 1}", active=True,
                                   visible=True, checkpoint=True)
        for sid in others:  # one active cut: the others go off, in the same undo step
            prj.update_section_plane(sid, active=False, checkpoint=False)
        self._selected_section_id = int(sp["id"])
        self._ig_sec_glyph_off()
        self._sync_section_from_project(render=True)
        self.set_mode("select")  # one plane per pick-up
        self.statusBar().showMessage(PLACED, 4000)
        return True

    # ------------------------------------------------------------------ the glyph before the click
    def _su_draw_move(self, x, y):
        super()._su_draw_move(x, y)
        if getattr(self, "click_mode", None) != "section" or self._drag is not None:
            return
        try:
            got = self._ig_sec_at(x, y)
        except (AttributeError, IndexError, TypeError, ValueError):
            got = None
        if got is None:
            if GLYPH in self.plotter.actors:
                self._ig_sec_glyph_off(render=True)
            return
        self._ig_sec_glyph(*got)

    def _ig_sec_glyph(self, p, n):
        from ..gui import lines_mesh
        from .protractor_gizmo import plane_basis

        _n, u, v = plane_basis(n)
        c = np.asarray(p, float) + n * 0.02
        h = 1.2
        sq = np.array([c + h * (u + v), c + h * (u - v), c + h * (-u - v), c + h * (-u + v), c + h * (u + v)])
        whisker = np.array([c, c + n * 0.6])
        k = int(np.argmax(np.abs(n)))
        ink = AXIS_INK[k] if abs(float(n[k])) > 0.999 else MAGENTA
        self.plotter.remove_actor(GLYPH, render=False)
        actor = self.plotter.add_mesh(lines_mesh([sq, whisker]), color=ink, line_width=3, name=GLYPH, pickable=False,
                                      reset_camera=False, lighting=False, render=False)
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        self.plotter.render()

    def _ig_sec_glyph_off(self, render=False):
        if GLYPH in self.plotter.actors:
            self.plotter.remove_actor(GLYPH, render=render)

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode == "section":
            self._hint(HINT)
        else:
            self._ig_sec_glyph_off()
