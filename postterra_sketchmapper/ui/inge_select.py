"""Select as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL, only what
its tool does on screen was looked at.

* Inside an opened group a click on empty space first **clears the selection**; the next one leaves the group, one
  level (before, the first click left the group at once).
* **Backspace** in Select deletes the selection (never what is under the mouse); a typing box keeps its Backspace.
* The Lasso's direction and the box colours are in ui/sketchup_extras.py: anticlockwise / crossing = what it touches,
  dashed green; clockwise / window = only what is wholly inside, solid blue.
"""
from __future__ import annotations

from PySide6 import QtCore
from PySide6.QtCore import Qt


class _BackspaceDeletes(QtCore.QObject):
    """Backspace over the 3D view in Select: the selection goes, as Delete."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Backspace and not e.modifiers():
            w = self.win
            if getattr(w, "click_mode", None) == "select" and w._has_selection() and w._drag is None:
                w.delete_act.trigger()
                return True
        return False


class IngeSelect:
    def _install_inge_select(self) -> tuple:
        self._ig_backspace = _BackspaceDeletes(self)
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            interactor.installEventFilter(self._ig_backspace)
        return [], {}

    def _group_click(self, hit, ctrl, x, y):
        if hit is None and getattr(self, "edit_path", None) and not ctrl and self._has_selection():
            self._is_double_click(x, y)  # (this click counts, so a quick second one still leaves the group)
            self._set_selection(set(), set())
            self.statusBar().showMessage("Selection cleared · click empty space again to leave the group")
            return True
        return super()._group_click(hit, ctrl, x, y)
