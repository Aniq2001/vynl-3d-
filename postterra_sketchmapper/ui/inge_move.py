"""Move and Rotate as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL,
only what its tools do on screen was looked at.

* **Move is two clicks**: the first click picks the thing up, the second puts it down. A press, drag and let go no
  longer drops it: it stays on the mouse until the next click (ui/click_drags.py).
* **Rotate**: a click on the thing sets the centre there (not only on a corner), then the direction to turn from, then
  the angle (ui/click_drags.py).
* **Ctrl copies for one move, turn or push**: tapped, it says "Move a copy: on" / "off" ("Rotate a copy: ...", Push/Pull
  "Keep the base: on" / "off"), and it is off again after that one ends (gui._end_drag calls _ig_drag_done).
"""
from __future__ import annotations

WHAT = {"movebld": "Move", "rotatebld": "Rotate"}


class IngeMove:
    def _install_inge_move(self) -> tuple:
        return [], {}

    def toggle_copy_mode(self) -> bool:
        on = super().toggle_copy_mode()
        name = WHAT.get(getattr(self, "click_mode", None))
        if name:
            self.statusBar().showMessage(f"{name} a copy: {'on' if on else 'off'}")
        return on

    def _ctrl_tapped(self):
        got = super()._ctrl_tapped()
        if getattr(self, "click_mode", None) == "pushpull":
            on = getattr(self, "_copy_mode", None) == "pushpull"
            self.statusBar().showMessage(f"Keep the base: {'on' if on else 'off'}")
        return got

    def _ig_drag_done(self, d):
        """gui._end_drag: copying lasts one move, turn or push, as in IngeTrazo."""
        mode = getattr(self, "click_mode", None)
        if (mode in WHAT or mode == "pushpull") and getattr(self, "_copy_mode", None) == mode:
            self._copy_mode = None
