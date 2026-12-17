"""Paste (Ctrl+V, the menus): what is pasted hangs on the mouse by its corner until a click puts it down (a part of the
main window). Esc leaves it out, with nothing changed. It is a Move held between two clicks (ui/click_drags.py), so
arrow keys, snapping and typed values work. paste_selection() called by a script still pastes at once."""
from __future__ import annotations

import numpy as np


class PasteHang:
    def paste_by_mouse(self) -> bool:
        if self._drag is not None:
            self._cancel_active_drag()
        prj, was = self.project, self._drag_snapshot()
        count = getattr(self, "_paste_count", 0)
        old = {b.id for b in prj.buildings}, {m.id for m in prj.models}
        done = self.paste_selection()
        if not done or self.project is not prj:
            return done
        bids = [b.id for b in prj.buildings if b.id not in old[0]]
        mids = [m.id for m in prj.models if m.id not in old[1]]
        before = was["undo"][-1] if was["undo"] else None
        if not (bids or mids) or not prj._undo or prj._undo[-1] is before:  # a sticker's picture on the Stickers step
            return done
        said = self.statusBar().currentMessage()
        mode = self.click_mode
        if mode != "movebld":
            self.set_mode("movebld")
        self._set_selection(set(bids), set(mids))
        lo, _hi = self._selection_bounds(bids, mids)
        self._copy_force = False  # the pasted things move, whatever Ctrl says (it is down for Ctrl+V)
        prj.checkpoint = lambda: None  # one undo step: the paste's own
        try:
            ok = self._begin_item_drag({"bid": bids[0] if bids else None, "mid": None if bids else mids[0],
                                        "pos": np.asarray(lo, float)})
        finally:
            del prj.checkpoint
            self._copy_force = None
        d = self._drag
        if not ok or d is None:
            self.statusBar().showMessage(said)
            return done
        d.update(held=True, far=True, was=was, top=prj._undo[-1] if prj._undo else None,
                 paste={"mode": mode, "count": count, "n": len(bids) + len(mids)})
        self._press_pos = None
        self.cmd_bar.set_prompt("Type a distance")
        if getattr(self, "_last_mouse", None) is not None:
            self._drag_update(*self.plotter.iren.interactor.GetEventPosition())
        self.statusBar().showMessage("Pasted: click where it goes · Esc leaves it out")
        return True

    def _drag_changed(self, d) -> bool:
        return bool(d.get("paste")) or super()._drag_changed(d)

    def _ctrl_tapped(self):
        d = self._drag_held()
        if d is not None and d.get("paste"):  # Ctrl let go after Ctrl+V
            return False
        return super()._ctrl_tapped()

    def _held_end(self, d, typed: bool = False):
        super()._held_end(d, typed)
        paste = d.get("paste")
        if not paste or typed:
            return
        bids, mids = self._selection()
        if paste["mode"] != "movebld" and self.click_mode == "movebld":
            self.set_mode(paste["mode"])
            self._set_selection(set(bids), set(mids))
        n = paste["n"]
        self.statusBar().showMessage(f"Pasted {n} item{'' if n == 1 else 's'} (Ctrl+Z to undo)")

    def _dragged_back(self, d) -> bool:
        done = super()._dragged_back(d)
        if done and d.get("paste"):
            self._paste_count = d["paste"]["count"]
        return done

    def escape_pressed(self):
        d = self._drag_held()
        if d is None or not d.get("paste"):
            return super().escape_pressed()
        self._cancel_active_drag()
        if self.click_mode != d["paste"]["mode"]:
            self.set_mode(d["paste"]["mode"])
        self.statusBar().showMessage("Nothing pasted")
