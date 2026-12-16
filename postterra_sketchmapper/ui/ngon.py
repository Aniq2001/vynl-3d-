"""SketchUp's Polygon: a building with equal sides, drawn from its centre (a part of SketchTools, beside the Circle).

Click the centre, then click a corner or type the radius (to the corners, as SketchUp measures it); the corner points
at the mouse. ``8s`` sets the number of sides, before or right after. The app's own Polygon (Shift+L) draws an outline
corner by corner and stays as it is.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtGui, QtWidgets

ROUND_MODES = ("circle", "ngon")  # drawn from a centre and a radius
NGON_LABEL = "Equal-sided Polygon"
NGON_HINT = ("Equal-sided Polygon: click the centre, then click a corner or type the radius · 8s: 8 sides · "
             "Esc cancels")
NGON_INSTRUCTOR = ("Draw a building with equal sides (SketchUp's Polygon).",
                   ["Type the number of sides, like 8s (3 to 96).", "Click the centre.",
                    "Click where a corner goes, or type the radius."],
                   ["8s right after drawing one makes it again with 8 sides", "Esc: cancel"])


class EqualPolygon:
    def _ngon_row(self, form):
        self.ngon_sides = QtWidgets.QSpinBox()
        self.ngon_sides.setRange(3, 96)
        self.ngon_sides.setValue(6)
        self.ngon_sides.setToolTip("How many sides the Equal-sided Polygon tool draws (or type 8s)")
        form.addRow("Polygon sides", self.ngon_sides)

    def _init_ngon(self):
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS["ngon"] = NGON_HINT
        _tray.INSTRUCTOR.setdefault("ngon", NGON_INSTRUCTOR)
        self.tool_labels = dict(getattr(self, "tool_labels", {}), ngon=NGON_LABEL)
        act = QtGui.QAction(NGON_LABEL, self, checkable=True, toolTip=f"Polygon · {NGON_HINT}")
        act.setProperty("tablerIcon", "polygon")
        act.triggered.connect(lambda _=False: self._tool_chosen("ngon"))
        group = self.tool_actions["select"].actionGroup()
        if group is not None:
            group.addAction(act)
        self.tool_actions["ngon"] = act
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        if menus.get("Tools") is not None:
            menus["Tools"].addAction(act)  # extension_tools puts it after Polygon

    def _cmd_ngon(self):
        self.tool_actions["ngon"].trigger()

    def _round_sides_box(self):
        """The box with the number of sides of the tool in use."""
        return self.ngon_sides if self.click_mode == "ngon" else self.circle_sides

    def _round_outline(self, centre, radius):
        """The Circle or the Polygon being drawn; a polygon's corner points at the mouse."""
        from ..modeling import regular_polygon

        turn = getattr(self, "_ngon_turn", 0.0) if self.click_mode == "ngon" else 0.0
        return regular_polygon(centre, radius, sides=self._round_sides_box().value(), start_deg=turn)

    def _ngon_aim(self, xy):
        d = np.asarray(xy, float)[:2] - np.asarray(self._circle_center, float)[:2]
        if float(np.linalg.norm(d)) > 1e-6:
            self._ngon_turn = math.degrees(math.atan2(d[1], d[0]))
