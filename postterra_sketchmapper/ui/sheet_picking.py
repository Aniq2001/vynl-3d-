"""Choosing and moving what is on a sheet, on the preview of the Drawing sheets window: a click chooses, Shift and a click
chooses more, a drag on empty paper chooses all inside, a drag on a thing moves it (onto guides and the grid when they are
near), the arrow keys move it 1 mm (10 with Shift), Delete takes it off. The wheel zooms, the middle button pans.

A part of ui/sheets_window.py's window, with ui/sheet_canvas.py.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt

from ..sheets import arrange, handdims, model
from ..sheets.drawing import Drawing
from .sheet_canvas import MANY, SNAP_PX

DRAG_PX = 4
PICK_PX = 5.0


class SheetPicking:
    """Mixed into SheetsWindow."""

    # ---- choosing ----------------------------------------------------------------------------------------------------
    def pick(self, refs) -> None:
        """Choose these things on the sheet, and all that is grouped with them."""
        sh = self._cur_sheet()
        self._picked = [] if sh is None else \
            arrange.with_groups(sh, [r for r in refs if arrange.thing(sh, r) is not None])
        rows = [r[1] for r in self._picked if r[0] == "view"]
        busy, self._busy = self._busy, True
        try:
            if rows and self.view_list.currentRow() != rows[-1]:
                self.view_list.setCurrentRow(rows[-1])
            self.view_list.clearSelection()
            for i in rows:
                self.view_list.item(i).setSelected(True)
        finally:
            self._busy = busy
        if rows:
            self.flush_spin()
            self._show_view()
        self._cv_over()

    def picked(self) -> list:
        """What is chosen on the sheet; with nothing chosen there, the current view of the list."""
        self._cv_forget()
        if self._picked or self._cur_view() is None:
            return list(self._picked)
        return [("view", self.view_list.currentRow())]

    def _cv_list_picked(self) -> None:
        """Views chosen in the list (several with Shift or Ctrl) are chosen on the sheet too."""
        sh = self._cur_sheet()
        if self._busy or sh is None or not self._full:
            return
        self._picked = arrange.with_groups(sh, [("view", i.row()) for i in self.view_list.selectedIndexes()])
        self._cv_over()

    def _say_locked(self, refs) -> bool:
        if refs and all(arrange.locked(self._cur_sheet(), r) for r in refs):
            self._warn(["It is locked. Unlock it first: right click on it, Arrange, Unlock."])
            return True
        return False

    def move_picked(self, dx: float, dy: float) -> int:
        """Move what is chosen (mm on the paper); how many things moved."""
        sd, sh = self._cv_now(), self._cur_sheet()
        if sd is None or self._say_locked(self._picked):
            return 0
        n = arrange.move(sh, sd, self._picked, dx, dy)
        if n:
            self._cv_commit()
        return n

    def delete_picked(self) -> int:
        """Take what is chosen off the sheet; how many things went."""
        self._cv_forget()
        refs, sh = list(self._picked), self._cur_sheet()
        if not refs or self._say_locked(refs):
            return 0
        row = self.view_list.currentRow()
        n = arrange.delete(sh, refs)
        self._picked = []
        if any(r[0] == "view" for r in refs):
            self._commit()
            self._show_sheet(row)
        else:
            self._cv_commit()
        return n

    # ---- the mouse and the keys --------------------------------------------------------------------------------------
    def _cv_event(self, e) -> bool:
        """An event of the preview; True when it was for this."""
        if not self._full or self._cur_sheet() is None:
            return False
        k = e.type()
        if k == QtCore.QEvent.KeyPress:
            return self._cv_key(e)
        if k == QtCore.QEvent.Wheel:
            if e.angleDelta().y():
                self.zoom_sheet(1.25 if e.angleDelta().y() > 0 else 0.8, e.position())
            return True
        if k == QtCore.QEvent.ContextMenu:
            skip, self._skip_menu = self._skip_menu, False
            if not skip:
                self.show_canvas_menu(QtCore.QPointF(e.pos()), e.globalPos())
            return True
        if k == QtCore.QEvent.Leave and self._tool is not None:
            self._hover = None
            self._cv_over()
            return False
        if k == QtCore.QEvent.MouseMove:
            if self._press is not None and not e.buttons():  # it was let go somewhere else
                self._press = None
                self._cv_over()
            return self._cv_move(e.position(), bool(e.modifiers() & Qt.ShiftModifier))
        if k == QtCore.QEvent.MouseButtonRelease:
            return self._cv_release(e.position())
        if k in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick):
            return self._cv_down(e, k == QtCore.QEvent.MouseButtonDblClick)
        return False

    def _cv_down(self, e, double: bool) -> bool:
        pos, shift = e.position(), bool(e.modifiers() & Qt.ShiftModifier)
        x, y = self._cv_paper(pos)
        if e.button() == Qt.MiddleButton:
            self._press = {"kind": "pan", "px": pos, "centre": self._centre}
            return True
        if e.button() == Qt.RightButton:
            self._skip_menu = self._tool is not None  # it ends the tool; the next one opens the menu
            if self._tool is not None:
                if self._tool["name"] in MANY:
                    self.finish_tool()
                self.stop_tool()
            return True
        if e.button() != Qt.LeftButton or self._cv_now() is None:
            return False
        if self._tool is not None:
            self.finish_tool() if double and self._tool["name"] in MANY else self.tool_click(x, y, shift)
            return True
        sd, sh = self._cv_now(), self._cur_sheet()
        ref = arrange.at_point(sh, sd, x, y, PICK_PX / self._cv_frame()[0])
        if double:
            self._press = None
            if ref is not None:
                self.edit_thing(ref, (x, y))
            return True
        if ref is None:
            if not shift:
                self.pick([])
            self._press = {"kind": "band", "px": pos, "at": (x, y), "keep": list(self._picked) if shift else []}
        elif shift:
            whole = arrange.with_groups(sh, [ref])
            self.pick([r for r in self._picked if r not in whole] if ref in self._picked else [*self._picked, ref])
        else:
            if ref not in self._picked:
                self.pick([ref])
            self._press = {"kind": "wait", "px": pos, "at": (x, y), "ref": ref}
        return True

    def _cv_move(self, pos, shift: bool) -> bool:
        x, y = self._cv_paper(pos)
        t, k = self._tool, self._press
        if t is not None and self._cv_now() is not None:
            hit = self._cv_snap(*self._cv_straight(x, y, shift), t["view"])
            if hit["view"] is not None:
                hit["world"] = self._cv_world(hit)
            self._hover = {**hit, "raw": (x, y), "shift": shift}
            self._cv_over()
            return True
        if k is None:
            return False
        if k["kind"] == "pan":
            if self._zoom > 1:
                s, d = self._cv_frame()[0], pos - k["px"]
                self._centre = (k["centre"][0] - d.x() / s, k["centre"][1] + d.y() / s)
                self._show_image()
            return True
        if k["kind"] == "wait":
            if (pos - k["px"]).manhattanLength() < DRAG_PX:
                return True
            if self._say_locked(self._picked):
                self._press = None
                return True
            k["kind"] = {"dim": "dim", "guide": "guide"}.get(k["ref"][0], "move")
        if k["kind"] == "band":
            k["to"] = (x, y)
        else:
            self._cv_drag(k, x, y)
        self._cv_over()
        return True

    def _cv_drag(self, k: dict, x: float, y: float) -> None:
        sh, sd = self._cur_sheet(), self._sd
        if k["kind"] == "move":
            box = arrange.union([arrange.box_of(sd, r) for r in self._picked
                                 if r[0] in ("view", "shape") and not arrange.locked(sh, r)])
            if box is not None:
                k["by"] = arrange.snap_move(sh, box, x - k["at"][0], y - k["at"][1], SNAP_PX / self._cv_frame()[0])
            return
        d = k["ghost"] = Drawing()
        if k["kind"] == "guide":
            axis = arrange.guides(sh)[k["ref"][1]][0]
            k["value"] = x if axis == "x" else y
            w, h = model.sheet_size(sh)
            d.line("dim", [(x, 0), (x, h)] if axis == "x" else [(0, y), (w, y)], rgb=(0, 150, 160))
            return
        _d, i, j = k["ref"]
        spec, ctx = sh.views[i], sd.results[i].ctx
        dim = k["dim"] = dict(handdims.of(spec)[j])
        P, _ok = handdims.points(self.prj, dim, ctx)
        at, was = np.array([x, y]) - sd.places[i], np.array(k["at"]) - sd.places[i]  # it moves as far as the mouse
        if not len(P):
            return
        if dim.get("kind") == "angle":
            dim["off"] = round(max(abs(dim["off"]) + math.dist(at, P[0]) - math.dist(was, P[0]), 4.0), 3)
        else:
            u = handdims.along(dim, P, handdims.turn_of(spec))
            if u is not None:
                dim["off"] = round(dim["off"] + handdims.offset_at(P, u, at) - handdims.offset_at(P, u, was), 3)
        for _n, g in handdims.draw(self.prj, spec, dim, ctx)[0]:
            d.extend(g.moved(*sd.places[i]))

    def _cv_release(self, pos) -> bool:
        k, self._press = self._press, None
        if k is None:
            return self._tool is not None
        sh = self._cur_sheet()
        if k["kind"] == "band" and k.get("to"):
            self.pick([*k["keep"], *arrange.in_box(sh, self._cv_now(), (*k["at"], *self._cv_paper(pos)))])
        elif k["kind"] == "move" and k.get("by"):
            self.move_picked(*k["by"])
        elif k["kind"] == "dim" and k.get("dim"):
            self.set_dim(k["ref"], k["dim"])
        elif k["kind"] == "guide" and k.get("value") is not None:
            self._cv_move_guide(k["ref"][1], k["value"])
        elif k["kind"] == "wait" and len(self._picked) > 1:
            self.pick([k["ref"]])  # a plain click on one of several: only that one
        self._cv_over()
        return True

    def set_dim(self, ref, dim: dict) -> bool:
        """Put a changed dimension in the place of the one named."""
        spec = self._cur_sheet().views[ref[1]]
        ds = handdims.of(spec)
        ds[ref[2]] = dim
        spec.extra[handdims.KEY] = ds
        return self._cv_commit()

    def _cv_move_guide(self, i: int, value: float) -> None:
        """A guide to another place; dragged off the paper it is gone."""
        sh = self._cur_sheet()
        g, size = arrange.guides(sh), model.sheet_size(sh)
        if 0 <= value <= size[0 if g[i][0] == "x" else 1]:
            g[i][1] = value
        else:
            del g[i]
            self._picked = []
        arrange.set_guides(sh, g)
        self._cv_commit()

    def _cv_key(self, e) -> bool:
        key, shift = e.key(), bool(e.modifiers() & Qt.ShiftModifier)
        if key == Qt.Key_Escape:
            if self._placing is not None:
                self._wait_for_click(None)
                self._warn(getattr(self._sd, "warnings", None) or [])
            elif self._tool is not None:
                self.stop_tool()
            elif self._press is not None or self._picked:
                self._press = None
                self.pick([])
            else:
                return False
            return True
        if key in (Qt.Key_Return, Qt.Key_Enter) and self._tool is not None:
            self.finish_tool()
            return True
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and self._picked:
            self.delete_picked()
            return True
        way = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}.get(key)
        if way is not None and self._picked:
            n = 10.0 if shift else 1.0
            self.move_picked(way[0] * n, way[1] * n)
            return True
        return False
