"""Flip: three planes through the middle of the selection, one for each direction (a part of the main window).

A click on the red, green or blue one mirrors the selection in it; Ctrl+click leaves the original and flips a copy. A
click on a thing selects it. The Flip Along menu entries still flip at once."""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui

from ..solid_ops import _OneStep
from .sketchup_extras import AXIS_WORDS

FLIP = "flip"
FLIP_LABEL = "Flip with Planes"
FLIP_HINT = "Flip: click the red, green or blue plane to flip the selection · Ctrl+click flips a copy · Esc: done"
FLIP_INSTRUCTOR = ("Flip the selection in one of three planes.",
                   ["Select what to flip (or click it).", "Click the red, green or blue plane through its middle."],
                   ["Ctrl+click: the original stays and a copy is flipped", "Esc: done"])
COLOURS = {"x": "#e11d48", "y": "#16a34a", "z": "#2563eb"}
OVER = 0.15  # the planes stand out this much round the selection


class FlipPlanes:
    START = "_install_flip_planes"
    _fp_rects = None  # {axis: (centre, half width a, half width b, normal)} of the planes shown
    _fp_key = None
    _fp_on = None  # the plane under the mouse

    def _init_flip_planes(self):
        """Before the large tool set is made: its Flip button is this tool."""
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS[FLIP] = FLIP_HINT
        _tray.INSTRUCTOR.setdefault(FLIP, FLIP_INSTRUCTOR)
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **{FLIP: FLIP_LABEL})
        act = QtGui.QAction(FLIP_LABEL, self, checkable=True, toolTip=f"{FLIP_LABEL} · {FLIP_HINT}")
        act.triggered.connect(lambda *_: self._tool_chosen(FLIP))
        group = self.tool_actions["select"].actionGroup()
        if group is not None:
            group.addAction(act)
        self.tool_actions[FLIP] = act
        self.flip_along_menu.addSeparator()
        self.flip_along_menu.addAction(act)

    def _install_flip_planes(self) -> tuple:
        def run(_text=""):
            self._tool_chosen(FLIP)
            return self.click_mode == FLIP

        return [("flipplanes", "flipp flip3", "Flip the selection: click one of the three planes through its middle.",
                 FLIP_LABEL)], {"flipplanes": run}

    # ------------------------------------------------------------------ the planes
    def _fp_show(self):
        """The planes of what is selected now; nothing is drawn again while that stays the same."""
        bids, mids = self._selection() if self.click_mode == FLIP else ((), ())
        rects = None
        if bids or mids:
            lo, hi = (np.asarray(v, float) for v in self._selection_bounds(bids, mids))
            c, half = (lo + hi) / 2.0, (hi - lo) / 2.0
            half = half + max(0.2, OVER * float(half.max()))
            rects = {a: (c, half, i) for i, a in enumerate("xyz")}
        key = None if rects is None else tuple(np.round([*c, *half], 4))
        if key == (None if self._fp_key is None else self._fp_key[0]) and (
                self._fp_key is None or self._fp_key[1] == self._fp_on):
            return
        self._fp_key, self._fp_rects = None if key is None else (key, self._fp_on), rects
        for a in "xyz":
            self.plotter.remove_actor(f"flip_{a}", render=False)
            if rects is not None:
                self.plotter.add_mesh(pv.PolyData(self._fp_corners(a), [4, 0, 1, 2, 3]), color=COLOURS[a],
                                      opacity=0.55 if a == self._fp_on else 0.2, lighting=False, show_edges=True,
                                      edge_color=COLOURS[a], pickable=False, name=f"flip_{a}", render=False,
                                      reset_camera=False)
        self.plotter.render()

    def _fp_corners(self, axis) -> np.ndarray:
        c, half, i = self._fp_rects[axis]
        j, k = [n for n in range(3) if n != i]
        out = np.tile(c, (4, 1))
        out[:, j] += half[j] * np.array([-1, 1, 1, -1])
        out[:, k] += half[k] * np.array([-1, -1, 1, 1])
        return out

    def _fp_at(self, x, y):
        """The plane under the mouse (the nearest to the eye), or None."""
        if not self._fp_rects:
            return None
        o, ray = (np.asarray(v, float) for v in self._display_ray(x, y))
        best = None
        for a, (c, half, i) in self._fp_rects.items():
            if abs(ray[i]) < 1e-9 * float(np.linalg.norm(ray)):
                continue
            t = (c[i] - o[i]) / ray[i]
            p = o + ray * t
            if t > 0 and all(abs(p[n] - c[n]) <= half[n] for n in range(3) if n != i) and (
                    best is None or t < best[0]):
                best = (t, a)
        return None if best is None else best[1]

    # ------------------------------------------------------------------ the tool's hooks
    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode != FLIP:
            return False
        self._fp_show()
        axis = self._fp_at(x, y)
        if axis is None:  # a click on a thing selects it (gui.click_at)
            QtCore.QTimer.singleShot(0, self, self._fp_show)
            return False
        self._fp_flip(axis, ctrl)
        self._fp_show()
        return True

    def _fp_flip(self, axis, copy: bool) -> bool:
        if axis != "z" or not copy:
            return bool(self.flip_selection(axis, copy=bool(copy)))
        from ..quick_ops import flip_z

        prj = self.project
        bids, mids = self._selection()
        if not mids and not any(prj.building(b).solid is not None for b in bids):
            return bool(self.flip_selection("z", copy=False))  # says that a plain block looks the same
        with _OneStep(prj):
            nb, nm = prj.copy_items(bids, mids, 0.0, 0.0)
            flip_z(prj, nb, nm)
        self._after_model_change(select=list(nb))
        self._set_selection(set(nb), set(nm))
        self.statusBar().showMessage(f"Flipped a copy along the {AXIS_WORDS['z']} direction (Ctrl+Z to undo)")
        return True

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode != FLIP:
            return super()._su_draw_move(x, y)
        self._fp_show()
        on = self._fp_at(x, y)
        if on != self._fp_on:
            self._fp_on = on
            self._fp_show()
            self.statusBar().showMessage(FLIP_HINT if on is None else
                                         f"Click: flip along the {AXIS_WORDS[on]} direction · Ctrl+click: a copy")
        return True

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode == FLIP or self._fp_key is not None:
            self._fp_on = None
            self._fp_show()
            if mode == FLIP and self._fp_rects is None:
                self.statusBar().showMessage("Click the thing to flip, then one of the three planes")
