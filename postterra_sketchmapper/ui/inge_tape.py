"""The Tape Measure's modes as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code:
IngeTrazo is GPL, only what its tool does on screen was looked at.

* Picking the Tape always starts in **guide lines**: from an edge or a guide line, the second click leaves a parallel
  guide; from a corner, a guide point.
* A tap of **Ctrl cycles** guide lines -> guide points -> measure only -> guide lines, with "Guides: guide lines",
  "Guides: guide points", "Guides: off - measure only".
* In **guide points** the second click leaves a guide point wherever it is.
* Started on open space (not an edge or a corner), or from a corner to a corner, the second click only measures, as in
  IngeTrazo.
"""
from __future__ import annotations

import numpy as np

MODES = ("lines", "points", "measure")
SAY = {"lines": "Guides: guide lines", "points": "Guides: guide points", "measure": "Guides: off - measure only"}


class IngeTape:
    _ig_tape = "lines"

    def _install_inge_tape(self) -> tuple:
        return [], {}

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode == "tape":  # each pick-up starts with guide lines
            self._ig_tape = "lines"
            self._guide_mode = True

    def toggle_guide_mode(self) -> bool:
        if getattr(self, "click_mode", None) != "tape":
            return super().toggle_guide_mode()
        self._ig_tape = MODES[(MODES.index(self._ig_tape) + 1) % len(MODES)]
        self._guide_mode = self._ig_tape != "measure"
        self.statusBar().showMessage(SAY[self._ig_tape], 3000)
        self._hint(f"Tape [{SAY[self._ig_tape].split(': ', 1)[1]}]: click a point or an edge · tap Ctrl for the next "
                   "mode")
        return self._guide_mode

    def _guide_click(self, x, y) -> bool:
        tape = getattr(self, "click_mode", None) == "tape"
        if tape and self._guide is None and self._tape_start is not None:
            return False  # the second click of a plain measurement (gui._tape_at)
        first = self._guide is None or self._tape_start is None
        g = self._guide
        if (not first and getattr(self, "click_mode", None) == "tape" and self._ig_tape == "lines"
                and isinstance(g, dict) and g.get("kind") == "point"):
            p = self._tape_point(x, y)
            if p is not None and self._ig_on_corner(np.asarray(p, float), x, y):
                self._guide = None  # from a corner to a corner: it only measures
                return False
        if first and getattr(self, "click_mode", None) == "tape" and self._ig_tape == "points":
            p = self._tape_point(x, y)
            if p is None:
                return False
            self._guide = {"kind": "point", "start": np.asarray(p, float)}  # a guide point wherever the 2nd click is
            self._tape_start = np.asarray(p, float)
            self._hint("Click where the guide point goes, or type its distance · Esc cancels")
            return True
        done = super()._guide_click(x, y)
        g = self._guide
        if (done and first and getattr(self, "click_mode", None) == "tape" and self._ig_tape == "lines"
                and isinstance(g, dict) and g.get("kind") == "point" and not self._ig_on_corner(g["start"], x, y)):
            self._guide = None  # open space: the second click only measures
            self._hint("Click the second point · Esc cancels")
        return done

    def _ig_on_corner(self, p, x, y) -> bool:
        try:
            near = self._edge_near(np.asarray(p, float)[:2], self._pick_tolerance((x, y)), z=float(p[2]))
        except Exception:  # noqa: BLE001 (no corner known: as a corner, so the guide stays)
            return True
        return near is not None and near[1] is None  # (a, None, z): a corner
