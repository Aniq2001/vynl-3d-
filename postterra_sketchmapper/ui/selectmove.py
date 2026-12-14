"""Select tool: move what is already selected without picking the Move tool (a mixin for the main window).

* **Drag it.** Press on a building or model that is selected (highlighted in the view or in the Scene list) and drag:
  it moves over the ground with the mouse, with its stickers. Snap and Ortho work as in Move; while dragging, the
  arrow keys lock it to an axis as in SketchUp (Right = red, Left = green, Up = straight up or down; the same arrow
  again or Down lets go). Then type a distance to make the move exact. One undo step. A press on something that is
  not selected still draws a selection box, and a click without moving still selects.
* **Nudge it with the keys** while the 3D view has the keyboard: Left / Right / Up / Down move the selection one Snap
  step (0.1 m with Snap off) left, right, away or nearer as the view looks; Shift moves ten steps; Ctrl+Up / Ctrl+Down
  raise and lower it (Page Up / Page Down stay the Scenes keys). Presses one after another are one undo step.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt

SELECT_MOVE_PX = 4  # the mouse moves this far (pixels) before a press on the selection becomes a move
NUDGE_STEP = 0.1  # m: one arrow-key press with Snap off
NUDGE_KEYS = (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down)


def nudge_vector(key, view_dir, step: float, vertical: bool = False) -> tuple:
    """(dx, dy, dz) one press of *key* moves the selection, with the camera looking along *view_dir*: Left / Right
    along the screen's sideways direction on the ground, Up / Down away from / towards the viewer (straight north /
    south when looking straight down); with *vertical* (Ctrl held) Up / Down go straight up / down."""
    if vertical and key in (Qt.Key_Up, Qt.Key_Down):
        return 0.0, 0.0, step if key == Qt.Key_Up else -step
    f = np.array([float(view_dir[0]), float(view_dir[1])])
    if np.hypot(*f) < 1e-6:  # straight down: the screen's up is north
        f = np.array([0.0, 1.0])
    f = f / np.hypot(*f)
    if abs(f[0]) >= abs(f[1]):  # the ground axis nearest the way the camera looks: moves stay on the grid
        f = np.array([math.copysign(1.0, f[0]), 0.0])
    else:
        f = np.array([0.0, math.copysign(1.0, f[1])])
    r = np.array([f[1], -f[0]])  # to the right of looking along f
    v = {Qt.Key_Up: f, Qt.Key_Down: -f, Qt.Key_Right: r, Qt.Key_Left: -r}.get(key)
    if v is None:
        return 0.0, 0.0, 0.0
    return float(v[0] * step), float(v[1] * step), 0.0


class _NudgeKeys(QtCore.QObject):
    """The arrow keys (Shift: ten steps, Ctrl+Up / Down: up and down) on the 3D view, for SelectMove.nudge_selection."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.KeyPress and e.key() in NUDGE_KEYS:
            shift = bool(e.modifiers() & Qt.ShiftModifier)
            ctrl = bool(e.modifiers() & Qt.ControlModifier)
            if self.win.nudge_selection(e.key(), 10 if shift else 1, vertical=ctrl):
                return True
        return False


class SelectMove:
    def _init_select_move(self):
        self._nudge_undo = None  # (undo length, the selection) after the last nudge: the next one adds to it
        self._nudge_keys = _NudgeKeys(self)
        self.plotter.interactor.installEventFilter(self._nudge_keys)

    # ------------------------------------------------------------------ dragging the selection
    def _begin_select_move(self, x, y) -> bool:
        """gui._on_left_press (Select): a press on something already selected may become a move of the selection."""
        if self.click_mode != "select" or getattr(self, "is_presenting", False):
            return False
        if getattr(self, "_size_boxes", None) and self._size_box_at(x, y) is not None:
            return False  # a press on a size box is for typing the size (ui/sizeboxes.py), not for moving
        bids, mids = self._selection()
        if not bids and not mids:
            return False
        hit = self._model_hit(x, y)
        if hit is None:
            return False
        bid, mid = hit.get("bid"), hit.get("mid")
        if not ((mid is not None and mid in mids) or (mid is None and bid is not None and bid in bids)):
            return False
        self._drag = {"kind": "selmove", "press": (x, y), "pos": np.asarray(hit["pos"], float)}
        return True

    def _select_move_to(self, x, y):
        """gui._drag_update: once the mouse has moved a few pixels, the press becomes a Move of the selection."""
        d = self._drag
        px, py = d["press"]
        if abs(x - px) + abs(y - py) <= SELECT_MOVE_PX:
            return
        bids, mids = self._selection()
        locked = self.project.locked_items() if hasattr(self.project, "locked_items") else (set(), set())
        if set(bids) & set(locked[0]) or set(mids) & set(locked[1]):
            self._drag = None
            self.statusBar().showMessage("Part of the selection is on a locked layer: unlock it to move it")
            return
        self.project.checkpoint()
        pose = getattr(self, "_pose_for", None)  # a selected free roof moves alone (ui/roofobject.py)
        self._drag = {"kind": "move", "ids": list(bids), "mids": list(mids), "pos": d["pos"], "copy": None,
                      "origin": np.asarray(d["pos"][:2], float), "a0": 0.0, "r0": 1.0, "selmove": True,
                      "base": (pose or self.project.item_pose)(list(bids), list(mids))}
        self._hint("Moving the selection · arrow keys lock it: Right = red, Left = green, Up = up or down · then type "
                   "a distance to make it exact")
        self._drag_update(x, y)

    def _end_select_move(self, d):
        """gui._end_drag: a press on the selection that never moved is a click (it selects what is under it)."""
        x, y = d["press"]
        ctrl = bool(self.plotter.iren.interactor.GetControlKey())
        QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))

    # ------------------------------------------------------------------ arrow keys
    def nudge_selection(self, key, times: int = 1, vertical: bool = False) -> bool:
        """Move the selection one Snap step (times *times*) for an arrow key (*vertical*: Ctrl+Up / Down, straight up
        or down), in the Select tool with nothing being dragged or drawn. True when it moved (or said why it could
        not)."""
        if (self.click_mode != "select" or self._drag is not None or getattr(self, "is_presenting", False)
                or getattr(self, "command_running", False) or self._draw_pts):
            return False
        bids, mids = self._selection()
        if not bids and not mids:
            return False
        step = (self._snap_step() or NUDGE_STEP) * max(1, int(times))
        cam = self.plotter.camera
        view = np.asarray(cam.focal_point, float) - np.asarray(cam.position, float)
        dx, dy, dz = nudge_vector(key, view, step, vertical)
        prj = self.project
        mark = (tuple(sorted(bids)), tuple(sorted(mids)))
        again = self._nudge_undo is not None and self._nudge_undo == (len(prj._undo), mark)
        try:
            roof = getattr(self, "_roof_pose_for", None)  # a selected free roof moves alone (ui/roofobject.py)
            prj.move_items(bids, mids, dx, dy, dz, checkpoint=not again,
                           base=roof(bids, mids) if roof is not None else None)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        self._nudge_undo = (len(prj._undo), mark)
        self._after_model_change()
        self._set_selection(set(bids), set(mids))
        what = ("raised" if dz > 0 else "lowered") if dz else "moved"
        self.statusBar().showMessage(f"Selection {what} {step:.2f} m · arrow keys move it, Shift 10 steps, Ctrl+Up / "
                                     "Ctrl+Down raise or lower it (Ctrl+Z to undo)")
        return True
