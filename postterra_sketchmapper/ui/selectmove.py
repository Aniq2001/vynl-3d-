"""Select tool: move what is already selected without picking the Move tool (a mixin for the main window).

* **Drag it (Free 3D + Z snap).** Press on a building or model that is selected (highlighted in the view or in the
  Scene list) and drag: with Free 3D on a model moves in 3D and snaps onto trusses, rafters and buildings at any
  height (a building, with all that is chosen with it, and a flat face on the ground slide along the ground); hold
  **Alt** to lift/lower strictly along Z; Snap and Ortho work as in Move; while dragging, the arrow keys lock it
  to an axis as in SketchUp (Right = red, Left = green, Up = straight up or down; the same arrow again or Down lets
  go). Then type a distance, ``dx,dy,dz`` or ``z=height`` to make the move exact. One undo step. A press on something
  that is not selected still draws a selection box, and a click without moving still selects.
* **Nudge it with the keys** while the 3D view has the keyboard: Left / Right / Up / Down move the selection one Snap
  step (0.1 m with Snap off) left, right, away or nearer as the view looks; Shift moves ten steps; Ctrl+Up / Ctrl+Down
  (or Alt+Up / Alt+Down) raise and lower it smoothly along Z, and Ctrl+Alt+Up / Down nudge by 0.1× step for fine
  elevation alignment (Page Up / Page Down stay the Scenes keys). Presses one after another are one undo step.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

SELECT_MOVE_PX = 4  # the mouse moves this far (pixels) before a press on the selection becomes a move
NUDGE_STEP = 0.1  # m: one arrow-key press with Snap off
NUDGE_KEYS = (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down)


def nudge_vector(key, view_dir, step: float, vertical: bool = False) -> tuple:
    """(dx, dy, dz) one press of *key* moves the selection, with the camera looking along *view_dir*: Left / Right
    along the screen's sideways direction on the ground, Up / Down away from / towards the viewer (straight north /
    south when looking straight down); with *vertical* (Ctrl or Alt held) Up / Down go straight up / down."""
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
    """Arrow-key nudging (Shift: 10×, Ctrl/Alt+Up/Down: vertical Z, Ctrl+Alt: fine Z) and held Alt vertical drag."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        t = e.type()
        if t == QtCore.QEvent.KeyPress and e.key() in NUDGE_KEYS:
            mods = e.modifiers()
            shift = bool(mods & Qt.ShiftModifier)
            ctrl = bool(mods & Qt.ControlModifier)
            alt = bool(mods & Qt.AltModifier)
            if self.win.nudge_selection(e.key(), 10 if shift else 1, vertical=(ctrl or alt), fine=(ctrl and alt)):
                return True
        elif t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease) and e.key() == Qt.Key_Alt and not e.isAutoRepeat():
            if self.win._select_move_alt_lock(t == QtCore.QEvent.KeyPress):
                return False
        return False


def _alt_held(win) -> bool:
    """True when Alt is currently held on *win*'s 3D interactor or keyboard."""
    try:
        if win.plotter.iren.interactor.GetAltKey():
            return True
    except AttributeError:
        pass
    app = QtWidgets.QApplication.instance()
    return bool(app is not None and (QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier))


class SelectMove:
    def _init_select_move(self):
        self._nudge_undo = None  # (undo length, the selection) after the last nudge: the next one adds to it
        self._nudge_keys = _NudgeKeys(self)
        self.plotter.interactor.installEventFilter(self._nudge_keys)

    def _select_move_alt_lock(self, pressed: bool) -> bool:
        """Hold Alt during an active Move drag (or that of a roof's corner or line) to lock smoothly along vertical Z;
        release Alt to let go."""
        d = getattr(self, "_drag", None)
        if d is None or not (d.get("kind") == "move" or d.get("kind") == "edge" and d.get("roof")):
            return False
        base = d.get("base")
        if isinstance(base, dict) and base.get("wall") is not None:  # glued to a wall: Alt takes it off (shape_tools.py)
            base["off"] = bool(pressed)
        elif pressed:
            if d.get("lock") is not None:
                return False
            d["lock"] = "z"
            d["alt_vertical"] = True
        else:
            if not d.get("alt_vertical"):
                return False
            d["lock"] = None
            d.pop("alt_vertical", None)
            if hasattr(self, "_clear_lock_line"):
                self._clear_lock_line()
        try:
            x, y = self.plotter.iren.interactor.GetEventPosition()
            self._drag_update(x, y)
        except AttributeError:
            pass
        return True

    # ------------------------------------------------------------------ dragging the selection
    def _begin_select_move(self, x, y) -> bool:
        """gui._on_left_press (Select): a press on something already selected may become a move of the selection."""
        if self.click_mode != "select" or getattr(self, "is_presenting", False):
            return False
        bids, mids = self._selection()
        if not bids and not mids:
            return False
        dot = None
        if getattr(self, "selected_roof", None) is not None:
            dot = self._roof_dot_at(x, y, press=True)  # a corner or a line of the selected roof (ui/roofdots.py)
        if dot is None and getattr(self, "_size_boxes", None) and self._size_box_at(x, y) is not None:
            return False  # a press on a size box is for typing the size (ui/sizeboxes.py), not for moving
        if dot is not None:  # (also under a size box: a click there still types the size)
            self._drag = {"kind": "selmove", "press": (x, y), "pos": dot[2], "alt": _alt_held(self), "roof_dot": dot}
            return True
        hit = self._model_hit(x, y)
        if hit is None:
            return False
        bid, mid = hit.get("bid"), hit.get("mid")
        if not ((mid is not None and mid in mids) or (mid is None and bid is not None and bid in bids)):
            return False
        self._drag = {
            "kind": "selmove",
            "press": (x, y),
            "pos": np.asarray(hit["pos"], float),
            "alt": _alt_held(self),
        }
        return True

    def _select_move_to(self, x, y):
        """gui._drag_update: once the mouse has moved a few pixels, the press becomes a Move of the selection."""
        d = self._drag
        px, py = d["press"]
        if abs(x - px) + abs(y - py) <= SELECT_MOVE_PX:
            return
        dot = d.get("roof_dot")
        if dot is not None and self._roof_dot_drag(dot, up=bool(d.get("alt")) or _alt_held(self)):
            return self._drag_update(x, y)
        bids, mids = self._selection()
        locked = self.project.locked_items() if hasattr(self.project, "locked_items") else (set(), set())
        if set(bids) & set(locked[0]) or set(mids) & set(locked[1]):
            self._drag = None
            self.statusBar().showMessage("Part of the selection is locked (or on a locked layer): unlock it to move it")
            return
        self.project.checkpoint()
        from .freemove_tools import follows_mouse

        pose = getattr(self, "_pose_for", None)  # a selected free roof moves alone (ui/roofobject.py)
        free_3d = bool(getattr(self, "_free_3d", True)) and follows_mouse(self.project, bids, mids) != "ground"
        alt_vert = bool(d.get("alt")) or _alt_held(self)
        drag = {
            "kind": "move",
            "ids": list(bids),
            "mids": list(mids),
            "pos": d["pos"],
            "copy": None,
            "origin": np.asarray(d["pos"][:2], float),
            "a0": 0.0,
            "r0": 1.0,
            "selmove": True,
            "free_3d": free_3d,
            "base": (pose or self.project.item_pose)(list(bids), list(mids)),
        }
        if alt_vert:
            drag["lock"] = "z"
            drag["alt_vertical"] = True
        self._drag = drag
        self._hint(
            "Moving the selection · Free 3D snap on · hold Alt to lift/lower (Z) · arrow keys lock it: "
            "Right = red, Left = green, Up = up or down · type distance, dx,dy,dz or z=height"
            if free_3d else
            "Moving the selection · arrow keys lock it: Right = red, Left = green, Up = up or down · "
            "hold Alt to lift/lower (Z) · type a distance to make it exact"
        )
        self._drag_update(x, y)

    def _end_select_move(self, d):
        """gui._end_drag: a press on the selection that never moved is a click (it selects what is under it)."""
        x, y = d["press"]
        ctrl = bool(self.plotter.iren.interactor.GetControlKey())
        QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))

    # ------------------------------------------------------------------ arrow keys
    def nudge_selection(self, key, times: int = 1, vertical: bool = False, fine: bool = False) -> bool:
        """Move the selection one Snap step (times *times*, or 0.1× when *fine* is True) for an arrow key
        (*vertical*: Ctrl/Alt+Up or Down, straight up or down), in the Select tool with nothing being dragged or
        drawn. True when it moved (or said why it could not)."""
        if (self.click_mode != "select" or self._drag is not None or getattr(self, "is_presenting", False)
                or getattr(self, "command_running", False) or self._draw_pts):
            return False
        bids, mids = self._selection()
        if not bids and not mids:
            return False
        base_step = self._snap_step() or NUDGE_STEP
        step = base_step * (0.1 if fine else 1.0) * max(1, int(times))
        cam = self.plotter.camera
        view = np.asarray(cam.focal_point, float) - np.asarray(cam.position, float)
        dx, dy, dz = nudge_vector(key, view, step, vertical)
        prj = self.project
        from .. import overlap
        from .photo_grips import is_only_photo_grounds

        clamped_note = None
        roof = getattr(self, "_roof_pose_for", None)  # a selected free roof moves alone (ui/roofobject.py)
        roof_base = roof(bids, mids) if roof is not None else None
        if not is_only_photo_grounds(prj, bids, mids) and not (roof_base and roof_base.get("roofs")) and hasattr(self, "_overlap_colliders"):
            static = self._overlap_colliders(ignore_buildings=bids, ignore_models=mids)
            moving = overlap.colliders_from_pose(prj, prj.item_pose(bids, mids, holes=False), bids, mids)
            static = overlap.let_go(moving, static)
            cdx, cdy, cdz, clamped, blocker = overlap.clamp_move_delta(moving, dx, dy, dz, static)
            if clamped:
                if math.sqrt(cdx * cdx + cdy * cdy + cdz * cdz) < 1e-4:
                    self._overlap_notify_blocked(blocker)
                    return True
                dx, dy, dz = cdx, cdy, cdz
                clamped_note = overlap.stopped_msg(blocker) if blocker else overlap.BLOCKED_MSG
        mark = (tuple(sorted(bids)), tuple(sorted(mids)))
        again = self._nudge_undo is not None and self._nudge_undo == (len(prj._undo), mark)
        try:
            prj.move_items(bids, mids, dx, dy, dz, checkpoint=not again, base=roof_base)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        self._nudge_undo = (len(prj._undo), mark)
        self._after_model_change()
        self._set_selection(set(bids), set(mids))
        if hasattr(self, "_freemove_bar_update"):
            self._freemove_bar_update()
        if clamped_note:
            self.statusBar().showMessage(clamped_note)
            return True
        what = ("raised" if dz > 0 else "lowered") if dz else "moved"
        z_note = ""
        if dz:
            bounds = prj._items_bounds(set(bids), set(mids)) if hasattr(prj, "_items_bounds") else None
            if bounds is not None:
                z_note = f" (Z = {float(bounds[0][2]):.2f} m)"
        self.statusBar().showMessage(
            f"Selection {what} {step:.2f} m{z_note} · arrow keys move it, Shift 10×, "
            "Ctrl/Alt+Up or Down raise/lower it, Ctrl+Alt fine Z (Ctrl+Z to undo)"
        )
        return True
