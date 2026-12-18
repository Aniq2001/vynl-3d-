"""Tools re-made from SketchUp's Tools and Extensions menus (a mixin like SketchUpTools), with plain names of our own:
Lasso, Tag, Dimension, Pipe Along Path, Copy Along Path, Curtain wall, Lattice, Solid Tools, Check solid, Round
Corner and the small model clean-ups (see docs/superpowers/specs/2026-12-10-sketchup-tools-extensions-design.md).

The geometry lives in Qt-free modules (quick_ops.py, dimensions.py, pathtools.py, curtain.py, csg.py,
solid_ops.py); this mixin is the mouse, the typed values and the menus.

How it hooks in: no window part may define a method another part has (tests/test_window_parts.py), so SketchUpTools
calls ``_ext_tools_mode_changed``, ``_ext_tools_click``, ``_ext_tools_move`` and ``_ext_typed`` first, and
SketchTools calls ``_ext_after_render`` at the end of ``_sketch_after_render``. gui.py sends clicks here for the modes
in ``EXT_CLICK_TOOLS``.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad
from .. import curtain as cw
from .. import dimension_style
from .. import dimensions as dims
from .. import pathtools
from .. import quick_ops as qo
from .. import solid_ops as so

SOLID_MODES = ("solid_union", "solid_subtract", "solid_intersect", "solid_trim", "solid_split", "solid_shell")
EXT_CLICK_TOOLS: tuple = ("tagtool", "dimension", "pipe", "copypath", "curtain", "lattice",
                          *SOLID_MODES)  # modes whose clicks come to _su_tools_click
SOLID_BIG = 5000  # triangles: more than this and a Solid Tools job runs on a helper thread
CHECK_BIG = 20_000  # triangles: Check solid and Fix solid on a bigger model run on a helper thread
SNAP_PIXELS = 10  # a Dimension or path click this close to a corner or an edge middle goes onto it
ROUND_STYLE_WORDS = {"round": "Round", "bevel": "Cut off"}
ROUND_WHICH_WORDS = {"corners": "Corners", "roof": "Roof edge", "both": "Both"}
ROUND_CHOICES = [(s, w) for w in so.ROUND_WHICH for s in so.ROUND_STYLES]  # Tab: the style, then which edges
EXT_LABELS: dict = {  # mode -> the tool's name in the menus
    "lasso": "Lasso",
    "tagtool": "Tag",
    "dimension": "Dimension",
    "pipe": "Pipe Along Path",
    "copypath": "Copy Along Path",
    "curtain": "Curtain wall",
    "lattice": "Lattice",
}
PATH_TOOLS = ("pipe", "copypath")
FACE_TOOLS = ("curtain", "lattice")
CURTAIN_FRAMES = (0.06, 0.1, 0.15)  # m: Tab goes round these frame widths
LATTICE_COLOUR = (150, 112, 74)
PIPE_COLOUR = (150, 155, 160)
PIPE_RADIUS = 0.05  # m, until a radius is typed
EXT_HINTS: dict = {  # mode -> the status bar hint while it is on
    "lasso": "Draw a loop round things to select them · drawn anticlockwise: what it touches · clockwise: only "
             "what is wholly inside · Ctrl or Alt adds, Shift adds or takes out, Ctrl+Shift or Shift+Alt takes out · a click "
             "selects as Select does",
    "tagtool": "Click a building, model or group to put it on the current tag (Tags panel) · Alt+click takes "
               "a thing's tag as the current one",
    "dimension": "Click the two points to measure, then where the dimension line goes · type a text right after "
                 "to replace its label (<> stands for the length) · Eraser removes one",
    "pipe": "Click the points of the pipe's path · Enter ends it, a click on the first point closes it · type the "
            "radius (like 5cm) any time · Alt+click a building: a pipe round its roof edge",
    "copypath": "Select what to copy first, then click the points of a path · Enter ends it, then type how many "
                "copies (10) or the spacing (2.5m) · Tab: the copies keep facing the same way",
    "curtain": "Click a building's wall to cover it with glass and frames · type the panes (4,3) or their size "
               "(1.5m,1.2m) before or right after · Tab: thinner or thicker frames",
    "lattice": "Click a wall or roof to put a lattice on it · type the bays (4,3) or their size (0.6m,0.6m) "
               "before or right after · Tab: square or diagonal",
}
SOLID_HINTS = {  # the Solid Tools' two clicks (no buttons of their own: picked from Tools > Solid Tools)
    "solid_union": "Union: click the first thing, then the second · they become one",
    "solid_intersect": "Intersect: click the first thing, then the second · only what they share stays",
    "solid_split": "Split: click the first thing, then the second · three pieces: each alone and what they share",
    "solid_subtract": "Subtract: click the cutter, then what it cuts · the cutter goes",
    "solid_trim": "Trim: click the cutter, then what it cuts · the cutter stays",
}
EXT_INSTRUCTOR: dict = {  # mode -> (what it does, steps, keys) for the Instructor panel
    "lasso": ("Select things by drawing a loop round them.",
              ["Press and draw a loop round what you want.",
               "Go round clockwise to take whatever the loop touches (the line is dashed).",
               "Go round anticlockwise to take only what is wholly inside it (the line is solid).",
               "A click without drawing selects the thing under the mouse, as Select does."],
              ["Ctrl or Alt: add", "Shift: add or take out", "Ctrl+Shift or Shift+Alt: take out"]),
    "tagtool": ("Put things on a tag by clicking them.",
                ["Pick the tag in the Tags panel (it becomes the current tag).",
                 "Click a building, model or group: it goes on that tag (a group: everything in it).",
                 "Alt+click a thing to make its tag the current one."],
                ["Alt+click: take the tag", "Things on locked tags stay"]),
    "dimension": ("Put a dimension in the model that stays there.",
                  ["Click the first point (it snaps like Measure).",
                   "Click the second point.",
                   "Move the mouse off the line and click where the dimension line goes.",
                   "Type a text right away to replace the label; <> in it stands for the length."],
                  ["Esc: start again", "Eraser: remove a dimension", "View > Dimensions: show or hide them"]),
    "pipe": ("Make a round pipe along a path you click.",
             ["Click the points of the path (they snap like Measure).",
              "Press Enter to end it, or click the first point again to close it into a loop.",
              "Type the radius (like 5cm) before or right after: the pipe is remade."],
             ["Enter: end", "Alt+click a building: round its roof edge", "Esc: start again"]),
    "copypath": ("Copy what is selected along a path.",
                 ["Select the things to copy, then pick Copy Along Path.",
                  "Click the points of the path and press Enter.",
                  "Type how many copies (10: from start to end) or the spacing (2.5m)."],
                 ["Tab: copies keep facing the same way (or turn with the path)", "Esc: start again"]),
    "curtain": ("Cover a wall with a curtain wall: frames and glass panes.",
                ["Type the panes across and up (4,3) or a pane size (1.5m,1.2m), or keep the last ones.",
                 "Click a building's wall: the curtain wall goes on it and moves with the building.",
                 "Type new numbers right after to remake it."],
                ["Tab: frame 6 / 10 / 15 cm", "Openings in the wall are left open"]),
    "lattice": ("Put a lattice (bars, no glass) on a wall or roof.",
                ["Type the bays across and up (4,3) or a bay size (0.6m,0.6m).",
                 "Click a building's wall or roof: the lattice goes on it and moves with the building.",
                 "Type new numbers right after to remake it."],
                ["Tab: square or diagonal bars"]),
}
EXT_KEYS: dict = {  # mode -> its shortcut (only when the window doesn't use that key yet)
    "lasso": "Shift+Space",
}


class ExtensionTools:
    def _init_extension_tools(self):
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS.update(EXT_HINTS)
        _gui.STEP_HINTS.update(SOLID_HINTS)
        _tray.INSTRUCTOR.update({k: v for k, v in EXT_INSTRUCTOR.items() if k not in _tray.INSTRUCTOR})
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **EXT_LABELS)
        self._ext_state = None  # the clicks the current tool has had so far
        self._ext_tool_actions()
        self._ext_menu()
        self._ext_view_switches()
        self._solid_menus()
        self._pipe_radius = PIPE_RADIUS
        self._curtain_cfg = {"cells": (4, 3), "sizes": None, "frame": 0.1, "pattern": "square"}
        self._ext_keys = _ExtKeys(self)
        self.plotter.interactor.installEventFilter(self._ext_keys)
        self.cmd_bar.edit.installEventFilter(self._ext_keys)  # Round Corner's Tab while the radius is typed

    def _key_taken(self, key: str) -> bool:
        seq = QtGui.QKeySequence(key)
        acts = list(self.actions()) + list(self.tool_actions.values())
        return any(seq in a.shortcuts() for a in acts)

    def _ext_tool_actions(self):
        group = self.tool_actions["select"].actionGroup()
        for mode, label in EXT_LABELS.items():
            act = QtGui.QAction(label, self, checkable=True, toolTip=f"{label} · {EXT_HINTS[mode]}")
            key = EXT_KEYS.get(mode)
            if key and not self._key_taken(key):
                act.setShortcut(QtGui.QKeySequence(key))
                act.setToolTip(f"{label} ({key}) · {EXT_HINTS[mode]}")
                self.addAction(act)
            act.triggered.connect(lambda _=False, m=mode: self._tool_chosen(m))
            if group is not None:
                group.addAction(act)
            self.tool_actions[mode] = act

    def _ext_menu(self):
        """The ☰ menu's Extensions menu, right after Tools."""
        self.extensions_menu = QtWidgets.QMenu("&Extensions", self)
        self.extensions_menu.setToolTipsVisible(True)
        acts = self.main_menu.actions()
        tools = next((i for i, a in enumerate(acts) if a.menu() is not None
                      and a.menu().title().replace("&", "") == "Tools"), None)
        before = acts[tools + 1] if tools is not None and tools + 1 < len(acts) else None
        if before is not None:
            self.main_menu.insertMenu(before, self.extensions_menu)
        else:
            self.main_menu.addMenu(self.extensions_menu)
        edit = next((a.menu() for a in acts if a.menu() is not None and a.menu().title().replace("&", "") == "Edit"),
                    None)
        if edit is not None:
            self.select_same_menu = edit.addMenu("Select")
            for text, what, tip in (
                    ("Same material", "material", "Everything painted like the selected thing"),
                    ("Same tag", "tag", "Everything on the selected thing's tag"),
                    ("All buildings", "buildings", "Every building (not the models)"),
                    ("All models", "models", "Every model (not the buildings)")):
                a = self.select_same_menu.addAction(text, lambda w=what: self.select_same(w))
                a.setToolTip(tip)
            self.select_same_menu.setToolTipsVisible(True)

    # ---- what a click or the selection is about
    def _first_selected(self):
        """("building" | "model", id) of the first selected thing, or None."""
        bids, mids = self._selection()
        if bids:
            return "building", sorted(bids)[0]
        if mids:
            return "model", sorted(mids)[0]
        return None

    def _hit_thing(self, hit):
        if hit is None:
            return None
        if hit.get("mid") is not None:
            return "model", int(hit["mid"])
        if hit.get("bid") is not None:
            return "building", int(hit["bid"])
        return None

    def _thing_members(self, kind, iid) -> tuple:
        """(building ids, model ids) a click on the thing means: a thing in a group means the whole group."""
        prj = self.project
        gid = prj.pick_target(kind, iid, getattr(self, "edit_context", None)) if prj.groups else None
        if gid is not None:
            return prj.group_items(gid)
        return ({iid}, set()) if kind == "building" else (set(), {iid})

    # ---- Select same, Show only this material (Edit > Select, right-click)
    def select_same(self, what: str) -> int:
        prj = self.project
        if what == "buildings":
            bids, mids = {b.id for b in prj.buildings}, set()
        elif what == "models":
            bids, mids = set(), {m.id for m in prj.models}
        else:
            thing = self._first_selected()
            if thing is None:
                self.statusBar().showMessage("Select something first: then everything with its " + what)
                return 0
            bids, mids = (qo.same_material if what == "material" else qo.same_tag)(prj, *thing)
        hb, hm = self._hidden_now()
        bids, mids = set(bids) - hb, set(mids) - hm
        self._set_selection(bids, mids)
        n = len(bids) + len(mids)
        self.statusBar().showMessage(f"{n} selected")
        self.plotter.render()
        return n

    def show_only_material(self, kind=None, iid=None) -> int:
        """Hide everything not painted like the thing (Unhide brings it back). How many were hidden."""
        thing = (kind, iid) if kind is not None else self._first_selected()
        if thing is None:
            self.statusBar().showMessage("Select something first: everything not painted like it is hidden")
            return 0
        prj = self.project
        bids, mids = qo.same_material(prj, *thing)
        return self._hide({b.id for b in prj.buildings} - bids, {m.id for m in prj.models} - mids,
                          "{n} hidden: only this material shows · Edit > Unhide > All brings them back")

    def _ext_context_items(self, menu):
        thing = self._first_selected()
        if thing is None:
            return
        menu.addAction("Select same material", lambda: self.select_same("material"))
        menu.addAction("Select same tag", lambda: self.select_same("tag"))
        menu.addAction("Show only this material", lambda: self.show_only_material())

    # ---- Purge unused, Remove all paint, Stretch to area (Extensions menu)
    def purge_unused(self) -> dict:
        gone = qo.purge_unused(self.project)
        parts = [f"{len(v)} unused {k}" for k, v in gone.items() if v]
        if parts:
            self._after_model_change()
            self.statusBar().showMessage("Purged " + " and ".join(parts) + " (Ctrl+Z to undo)")
        else:
            self.statusBar().showMessage("Nothing unused to purge")
        return gone

    def remove_all_paint(self, ask: bool = True) -> int:
        if ask and QtWidgets.QMessageBox.question(
                self, "Remove all paint",
                "Put every building back to the materials for all buildings, and every model back to its own "
                "colours?", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return 0
        n = qo.remove_all_paint(self.project)
        if n:
            self._after_model_change()
        self.statusBar().showMessage(f"Paint removed from {n} (Ctrl+Z to undo)" if n else "Nothing is painted")
        return n

    def start_stretch(self) -> bool:
        """Stretch to area: one building selected, then type its floor area (120, or 120,x / 120,y)."""
        bids, _mids = self._selection()
        if len(bids) != 1:
            self.statusBar().showMessage("Select one building, then type its new floor area")
            return False
        b = self.project.building(sorted(bids)[0])
        self._ext_state = {"mode": "stretch", "bid": b.id, "rev": self.project._rev}
        prompt = f"Floor area now {b.area:.1f} m² · type the new area, like 120 (120,x or 120,y: one way only)"
        self.cmd_bar.set_prompt(prompt)
        self.statusBar().showMessage(prompt)
        self.focus_command_line()
        return True

    def _stretch_typed(self, text) -> bool:
        import re

        m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*(?:m2|m²|sqm)?\s*(?:,\s*([xXyY]))?\s*", text)
        if m is None:
            return False
        st = self._ext_state
        bids = self._selection()[0]
        if len(bids) != 1:  # the selection changed: the number is not for Stretch any more
            self._ext_state = None
            return False
        st["bid"] = next(iter(bids))  # it follows the selection, like Round Corner
        try:
            b = qo.stretch_to_area(self.project, st["bid"], float(m.group(1)), m.group(2))
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        st["rev"] = self.project._rev
        self._after_model_change(select=[b.id])
        self.statusBar().showMessage(f"Floor area {b.area:.1f} m² (Ctrl+Z to undo)")
        return True

    # ---- Dimension tool
    def _ext_view_switches(self):
        self.show_dims_act = QtGui.QAction("Dimensions", self, checkable=True, checked=True,
                                           toolTip="Show the dimensions placed with the Dimension tool")
        self.show_dims_act.toggled.connect(lambda _on: self.render_dimensions())
        view = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.menu().title().replace("&", "") == "View"), None)
        if view is not None:
            view.addAction(self.show_dims_act)

    def _dimension_labels(self) -> list:
        return [dimension_style.text(self.project, d) for d in getattr(self.project, "dimensions", [])]

    def _dimension_lines(self, ds) -> list:
        segs = []
        for d in ds:
            pts, pairs = dims.dimension_geometry(d)
            segs += [pts[[i, j]] for i, j in pairs]
        return segs

    def render_dimensions(self, render=True):
        from ..gui import lines_mesh

        for name in ("dimensions", "dimension_labels", "dimension_labels-labels"):  # pyvista adds "-labels"
            self.plotter.remove_actor(name, render=False)
        ds = getattr(self.project, "dimensions", [])
        self._draw_styled_dimensions(())  # those with a look of their own (ui/dimension_part.py)
        if ds and self.show_dims_act.isChecked():
            vs = self.view_style
            if self._draw_styled_dimensions(ds):
                ds = []
        if ds and self.show_dims_act.isChecked():
            self.plotter.add_mesh(lines_mesh(self._dimension_lines(ds)), color=vs.label_text, line_width=1.5,
                                  pickable=False, name="dimensions", reset_camera=False, lighting=False)
            self.plotter.add_point_labels(np.array([dims.label_point(d) for d in ds]), self._dimension_labels(),
                                          name="dimension_labels", font_size=13, text_color=vs.label_text,
                                          shape_color=vs.label_bg, shape_opacity=0.92, show_points=False,
                                          always_visible=True, reset_camera=False)
        if render:
            self.plotter.render()

    def _dimension_preview(self, d=None):
        from ..gui import lines_mesh

        self.plotter.remove_actor("dimension_preview", render=False)
        if d is not None:
            self.plotter.add_mesh(lines_mesh(self._dimension_lines([d])), color=self.view_style.label_text,
                                  line_width=1.5, pickable=False, name="dimension_preview", reset_camera=False,
                                  lighting=False)
        self.plotter.render()

    def _dimension_offset_point(self, x, y, a, b):
        """Where the mouse is on the flat or upright plane through AB that faces the view most."""
        o, ray = self._display_ray(x, y)
        u = b - a
        u = u / np.linalg.norm(u)
        best = None
        for e in np.eye(3):
            n = e - np.dot(e, u) * u
            if np.linalg.norm(n) < 0.3:
                continue
            n = n / np.linalg.norm(n)
            score = abs(float(np.dot(n, ray)))
            if best is None or score > best[0]:
                best = (score, n)
        if best is None or best[0] < 1e-6:
            return self._tape_point(x, y)
        n = best[1]
        t = float(np.dot(a - o, n)) / float(np.dot(ray, n))
        return o + ray * t

    def _dimension_point(self, x, y):
        st = self._ext_state or {}
        pts = st.get("pts", [])
        if len(pts) == 2:
            return self._dimension_offset_point(x, y, *pts)
        return self._ext_snap(self._tape_point(x, y), x, y)

    def _ext_snap(self, p, x, y, pixels: float = SNAP_PIXELS):
        """Where a Dimension or path click at world point *p* (screen x, y) really goes: onto the nearest corner,
        else edge middle, of the buildings and models there, the path's own points and the Tape Measure guide
        points, when one is within *pixels* on the screen; else *p*."""
        from ..gui import _world_to_display

        if p is None:
            return None
        p = np.asarray(p, float)
        ren = self._renderer_at(x, y)
        cam = np.asarray(ren.GetActiveCamera().GetPosition(), float)
        corners, middles = self._ext_snap_points(p, max(1.0, 0.05 * float(np.linalg.norm(cam - p))))

        def screen(P):
            return np.array([[*_world_to_display(self.plotter, q, ren), 0.0] for q in P], float).reshape(-1, 3)

        Sc, Sm = screen(corners), screen(middles)
        q, kind = dims.snap_point((x, y, 0.0), Sc, Sm, pixels)
        if kind is None:
            return p
        P, S = (corners, Sc) if kind == "corner" else (middles, Sm)
        return np.asarray(P[int(np.flatnonzero(np.all(S == q, axis=1))[0])], float)

    def _ext_snap_points(self, p, reach: float) -> tuple:
        """(corners, edge middles) within *reach* metres of world point *p*."""
        prj = self.project
        hidden_b, hidden_m = self._hidden_now()
        cs, ms = [], []
        for b in prj.buildings:
            lo, hi = dims.building_box(b)
            if b.id in hidden_b or np.any(p < lo - reach) or np.any(p > hi + reach):
                continue
            c, m = dims.snap_points_of_building(b)
            cs.append(c)
            ms.append(m)
        for m in prj.models:
            lo, hi = (np.asarray(v, float) for v in m.bounds())
            if m.id in hidden_m or np.any(p < lo - reach) or np.any(p > hi + reach):
                continue
            V = np.asarray(m.world_mesh()[0], float)
            cs.append(V[np.linalg.norm(V - p, axis=1) <= reach][:5000])
        st = self._ext_state or {}
        if st.get("pts"):
            cs.append(np.asarray(st["pts"], float))
        if getattr(self, "guide_points", None):
            cs.append(np.asarray(self.guide_points, float))

        def near(L):
            L = [np.asarray(a, float).reshape(-1, 3) for a in L if len(a)]
            A = np.vstack(L) if L else np.zeros((0, 3))
            return A[np.linalg.norm(A - p, axis=1) <= reach]

        return near(cs), near(ms)

    def dimension_click_at(self, p) -> bool:
        """The Dimension tool's click at world point *p*: the first point, the second, then where the line goes."""
        st = self._ext_state
        if st is None or st.get("mode") != "dimension":
            st = self._ext_state = {"mode": "dimension", "pts": []}
        if p is None:
            self._hint("dimension")
            return False
        p = np.asarray(p, float)
        pts = st["pts"]
        if len(pts) == 1 and np.linalg.norm(p - pts[0]) < 1e-6:
            self.statusBar().showMessage("Click a second point away from the first")
            return False
        pts.append(p)
        if len(pts) == 1:
            self.statusBar().showMessage("Click the second point · Esc starts again")
            return True
        if len(pts) == 2:
            self.statusBar().showMessage(f"{np.linalg.norm(pts[1] - pts[0]):.2f} m · click where the dimension "
                                         "line goes")
            return True
        a, b, q = pts
        prj = self.project
        i = prj.add_dimension(a, b, dims.offset_towards(a, b, q), owner=dims.owner_of(prj, a, b))
        self._ext_state = {"mode": "dimension", "pts": [], "last": i, "undo": len(prj._undo)}
        self.plotter.remove_actor("dimension_preview", render=False)
        if not self.show_dims_act.isChecked():
            self.show_dims_act.setChecked(True)  # a new dimension shows them again (and draws them)
        else:
            self.render_dimensions()
        self.statusBar().showMessage(f"Dimension {dimension_style.text(prj, prj.dimensions[i])} · type a text now to "
                                     "replace its label (<> keeps the length) · Ctrl+Z to undo")
        return True

    def _dimension_move(self, x, y):
        st = self._ext_state
        if st is None or st.get("mode") != "dimension" or not st.get("pts"):
            return
        q = self._dimension_point(x, y)
        if q is None:
            return
        pts = st["pts"]
        if len(pts) == 1:
            if np.linalg.norm(q - pts[0]) > 1e-9:
                self._dimension_preview(dims.make_dimension(pts[0], q, (0, 0, 0)))
            return
        a, b = pts
        self._dimension_preview(dims.make_dimension(a, b, dims.offset_towards(a, b, q)))

    def _dimension_typed(self, text) -> bool:
        st = self._ext_state
        if (st is None or st.get("mode") != "dimension" or st.get("pts") or st.get("last") is None
                or len(self.project._undo) != st.get("undo")):
            return False
        self.project.set_dimension_text(st["last"], text)
        st["undo"] = len(self.project._undo)
        self.render_dimensions()
        self.statusBar().showMessage(f"Label: {dimension_style.text(self.project, self.project.dimensions[st['last']])}")
        return True

    def _dimension_near(self, x, y, pixels=10):
        """Index of the dimension whose label or line is within *pixels* of display point (x, y), else None."""
        from ..gui import _world_to_display

        ren = self._renderer_at(x, y)
        tol = pixels * self.plotter.interactor.devicePixelRatioF()
        best = None
        for i, d in enumerate(getattr(self.project, "dimensions", [])):
            a = np.asarray(d["a"], float) + np.asarray(d["offset"], float)
            b = np.asarray(d["b"], float) + np.asarray(d["offset"], float)
            sa = np.array(_world_to_display(self.plotter, a, ren)[:2], float)
            sb = np.array(_world_to_display(self.plotter, b, ren)[:2], float)
            sl = np.array(_world_to_display(self.plotter, dims.label_point(d), ren)[:2], float)
            p = np.array([x, y], float)
            seg = sb - sa
            t = float(np.clip(np.dot(p - sa, seg) / max(float(np.dot(seg, seg)), 1e-12), 0.0, 1.0))
            dist = min(float(np.linalg.norm(p - (sa + seg * t))), float(np.linalg.norm(p - sl)) - 2 * pixels / 3)
            if dist <= tol and (best is None or dist < best[0]):
                best = (dist, i)
        return None if best is None else best[1]

    def _ext_erase_at(self, x, y) -> bool:
        """The Eraser's click on a dimension (ui/sketchtools.py asks here first)."""
        if not getattr(self.project, "dimensions", None) or not self.show_dims_act.isChecked():
            return False
        i = self._dimension_near(x, y)
        if i is None:
            return False
        label = dimension_style.text(self.project, self.project.dimensions[i])
        self.project.remove_dimension(i)
        self.render_dimensions()
        self.statusBar().showMessage(f"Dimension {label} erased (Ctrl+Z to undo)")
        return True

    # ---- Pipe Along Path, Copy Along Path
    def _path_state(self) -> dict:
        st = self._ext_state
        if st is None or st.get("mode") != self.click_mode:
            st = self._ext_state = {"mode": self.click_mode, "pts": []}
        st.setdefault("pts", [])
        return st

    def _ext_preview(self, lines=None):
        from ..gui import lines_mesh

        self.plotter.remove_actor("ext_preview", render=False)
        lines = [ln for ln in (lines or []) if len(ln) >= 2]
        if lines:
            self.plotter.add_mesh(lines_mesh(lines), color="#00e5ff", line_width=3, pickable=False,
                                  name="ext_preview", reset_camera=False, lighting=False)
        self.plotter.render()

    def path_click_at(self, p) -> bool:
        """A point of the path for Pipe Along Path or Copy Along Path; the first point again closes the path."""
        st = self._path_state()
        if p is None:
            self._hint(self.click_mode)
            return False
        if st.get("ready"):
            self.statusBar().showMessage("Type how many copies (10) or the spacing (2.5m) · Esc starts again")
            return False
        if self.click_mode == "copypath" and not (st.get("bids") or st.get("mids")):
            self.statusBar().showMessage("Select what to copy first, then pick Copy Along Path")
            return False
        p = np.asarray(p, float)
        pts = st["pts"]
        if pts and np.linalg.norm(p - pts[-1]) < 1e-6:
            return False
        if len(pts) >= 3 and np.linalg.norm(p - pts[0]) < 1e-6:
            st["closed"] = True
            return self._ext_finish()
        pts.append(p)
        self._ext_preview([np.array(pts)])
        n = len(pts)
        self.statusBar().showMessage(f"{n} point{'s' if n > 1 else ''} · Enter ends the path, the first point "
                                     "closes it · Esc starts again")
        return True

    def _path_move(self, x, y):
        st = self._ext_state
        if st is None or st.get("mode") != self.click_mode or not st.get("pts") or st.get("ready"):
            return
        q = self._tape_point(x, y)
        if q is not None:
            self._ext_preview([np.vstack([*st["pts"], q])])

    def _ext_finish(self) -> bool:
        """Enter: ends the path of Pipe Along Path or Copy Along Path (gui.finish_polygon asks here)."""
        if self.click_mode == "followme":  # your own shape's path (ui/followme_own.py)
            return self._own_finish()
        if self.click_mode not in PATH_TOOLS:
            return False
        st = self._ext_state
        if st is None or st.get("mode") != self.click_mode or len(st.get("pts", [])) < 2 or st.get("ready"):
            return False
        pts, closed = np.array(st["pts"]), bool(st.get("closed"))
        self._ext_preview([np.vstack([pts, pts[:1]]) if closed else pts])
        if self.click_mode == "pipe":
            ok = self._make_pipe(pts, closed)
            self._ext_preview()
            return ok
        if closed:
            pts = np.vstack([pts, pts[:1]])
        st["path"], st["ready"] = pts, True
        prompt = "Type how many copies (10: from the start to the end) or the spacing (2.5m)"
        self.cmd_bar.set_prompt(prompt)
        self.statusBar().showMessage(prompt)
        self.focus_command_line()
        return True

    def _make_pipe(self, pts, closed, attach_to=None) -> bool:
        try:
            V, F = pathtools.pipe_mesh(pts, self._pipe_radius, closed=closed)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        m = self._add_shape_model("Pipe", V, F, PIPE_COLOUR, "pipe")
        if attach_to is not None:
            self.project.attach_model(m.id, attach_to)
        self._ext_state = {"mode": "pipe", "pts": [],
                           "last": {"mid": m.id, "undo": len(self.project._undo), "path": np.array(pts),
                                    "closed": closed}}
        self.statusBar().showMessage(f"Pipe made, radius {self._pipe_radius * 100:.0f} cm · type a radius now to "
                                     "change it · Ctrl+Z to undo")
        return True

    def pipe_round_roof(self, bid) -> bool:
        """A closed pipe round building *bid*'s roof edge, belonging to the building."""
        b = self.project.building(int(bid))
        if b is None:
            return False
        ring = np.array([(x, y, float(b.roof_z)) for x, y in list(b.polygon.exterior.coords)[:-1]], float)
        return self._make_pipe(ring, True, attach_to=b.id)

    def _pipe_typed(self, text) -> bool:
        try:
            r = cad.parse_length(text)
        except Exception:
            return False
        if not np.isfinite(r) or r <= 0:
            self.statusBar().showMessage("The radius must be above 0")
            return True
        self._pipe_radius = float(r)
        last = (self._ext_state or {}).get("last")
        if last is not None and self.project.model(last["mid"]) is not None:
            V, F = pathtools.pipe_mesh(last["path"], self._pipe_radius, closed=last["closed"])
            if self._replace_shape_model(last, V, F):
                self.statusBar().showMessage(f"Pipe radius {r * 100:.1f} cm (Ctrl+Z to undo)")
                return True
        self.statusBar().showMessage(f"Pipe radius {r * 100:.1f} cm")
        return True

    def _start_copypath(self):
        bids, mids = self._selection()
        self._ext_state = {"mode": "copypath", "pts": [], "bids": set(bids), "mids": set(mids), "turn": True}
        if not bids and not mids:
            self.statusBar().showMessage("Select what to copy first, then pick Copy Along Path")

    def copypath_toggle_turn(self) -> bool:
        st = self._path_state()
        st["turn"] = not st.get("turn", True)
        self.statusBar().showMessage("Copies turn with the path" if st["turn"] else
                                     "Copies keep facing the same way")
        return st["turn"]

    def _copypath_typed(self, text) -> bool:
        st = self._ext_state
        if st is None or st.get("mode") != "copypath" or not st.get("ready"):
            return False
        t = text.strip()
        try:
            closed = bool(st.get("closed"))  # round a loop: never two copies on its start
            if t.isdigit():
                pos, head = pathtools.points_along(st["path"], count=int(t), closed=closed)
            else:
                pos, head = pathtools.points_along(st["path"], spacing=cad.parse_length(t), closed=closed)
        except Exception as e:
            self.statusBar().showMessage(str(e) if isinstance(e, ValueError) else
                                         "Type how many copies (10) or the spacing (2.5m)")
            return True
        from .. import copy_rows

        how = {"path": st["path"], "closed": closed, "turn": st.get("turn", True),
               **({"count": int(t)} if t.isdigit() else {"spacing": cad.parse_length(t)})}
        if st.get("row") is not None:  # another path for copies that are there (ui/rows_part.py)
            return self._px_row_path_given(st["row"], how)
        bids, mids = st["bids"], st["mids"]
        try:
            transforms = copy_rows.transforms(self.project, bids, mids, "path", how)
            new_b, new_m = self.project._copy_with(bids, mids, transforms)
            copy_rows.record(self.project, (new_b, new_m), len(transforms), bids, mids, "path", **how)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        self._after_model_change(select=list(new_b))
        self._set_selection(set(new_b), set(new_m))
        self._ext_preview()
        self._ext_state = {"mode": "copypath", "pts": [], "bids": bids, "mids": mids, "turn": st.get("turn", True)}
        self.statusBar().showMessage(f"{len(transforms)} copies along the path (Ctrl+Z to undo) · click another "
                                     "path to copy again")
        return True

    def _path_click(self, x, y) -> bool:
        if (self.click_mode == "pipe" and QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier):
            hit = self._model_hit(x, y)
            if hit is not None and hit.get("bid") is not None:
                return self.pipe_round_roof(hit["bid"])
        return self.path_click_at(self._ext_snap(self._tape_point(x, y), x, y))

    # ---- Curtain wall, Lattice
    def _curtain_parts_for(self, outline, normal, holes, mode, cols=None, rows=None) -> list:
        cfg = self._curtain_cfg
        lattice = mode == "lattice"
        if cols is None or rows is None:
            if cfg["sizes"] is not None:
                O, u, v = cw.face_frame(outline, normal)
                P = np.asarray(outline, float) - O
                cols, rows = cw.cells_for_sizes(float(np.ptp(P @ u)), float(np.ptp(P @ v)), *cfg["sizes"])
            else:
                cols, rows = cfg["cells"]
        return cw.curtain_parts(outline, normal, cols, rows, frame=cfg["frame"], glass=not lattice,
                                pattern=cfg["pattern"] if lattice else "square", holes=holes,
                                frame_colour=LATTICE_COLOUR if lattice else cw.FRAME_COLOUR)

    @staticmethod
    def _mesh_parts(parts) -> list:
        from ..loaders import MeshPart

        return [MeshPart(vertices=V, faces=F, color=tuple(rgb), name=name) for name, V, F, rgb in parts]

    def curtain_on_face(self, bid, point, normal=None, cols=None, rows=None):
        """A curtain wall (or a lattice, in that tool) on the face of building *bid* at *point*; it belongs to the
        building. One undo step; returns the new model's id, or None when it can't go there."""
        from ..project import _solid_of

        prj = self.project
        mode = self.click_mode if self.click_mode in FACE_TOOLS else "curtain"
        b = prj.building(int(bid))
        if b is None:
            return None
        if b.id in prj.locked_items()[0]:
            self.statusBar().showMessage("That building is locked (its tag or its group): unlock it first")
            return None
        s = _solid_of(b)
        f = s.face_at(point, normal)
        if f is None:
            self.statusBar().showMessage("Click a face of the building")
            return None
        n = s.normal(f)
        if mode == "curtain" and abs(float(n[2])) > 0.3:
            self.statusBar().showMessage("Click a wall: a curtain wall goes on walls (Lattice goes on roofs too)")
            return None
        outline = s.loop_points(f, 0)
        holes = [s.loop_points(f, i) for i in range(1, len(s.faces[f]))]
        try:
            parts = self._curtain_parts_for(outline, n, holes, mode, cols, rows)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return None
        name = "Curtain wall" if mode == "curtain" else "Lattice"
        prj.checkpoint()
        m = prj._add_geo_model(name, self._mesh_parts(parts), mode)
        prj.attach_model(m.id, b.id)
        self._ext_state = {"mode": mode, "last": {"mid": m.id, "undo": len(prj._undo), "outline": outline,
                                                  "normal": n, "holes": holes, "bid": b.id, "mode": mode}}
        self._after_model_change()
        self._set_selection(set(), {m.id})
        self.plotter.render()
        self.statusBar().showMessage(f"{name} made · type the panes (4,3) or their size (1.5m,1.2m) now to "
                                     "remake it · Ctrl+Z to undo")
        return m.id

    def _remake_curtain(self) -> bool:
        """The last curtain wall or lattice again with the new settings (the same undo step)."""
        last = (self._ext_state or {}).get("last")
        prj = self.project
        if (last is None or "outline" not in last or len(prj._undo) != last["undo"]
                or prj.model(last["mid"]) is None):
            return False
        parts = self._curtain_parts_for(last["outline"], last["normal"], last["holes"], last["mode"])
        old = prj.model(last["mid"])
        prj.models.remove(old)
        prj.attached.pop(old.id, None)
        new = prj._add_geo_model(old.name, self._mesh_parts(parts), old.source)
        new.layer = old.layer
        prj.attach_model(new.id, last["bid"])
        last["mid"] = new.id
        self._after_model_change()
        self._set_selection(set(), {new.id})
        self.plotter.render()
        return True

    def _curtain_typed(self, text) -> bool:
        bits = [t.strip() for t in text.replace(";", ",").split(",")]
        if len(bits) != 2 or not all(bits):
            return False
        cfg = self._curtain_cfg
        try:
            if all(t.isdigit() for t in bits):
                cols, rows = int(bits[0]), int(bits[1])
                if cols < 1 or rows < 1:
                    raise ValueError("Type at least 1 across and 1 up, like 4,3.")
                cfg["cells"], cfg["sizes"] = (cols, rows), None
                said = f"{cols} × {rows}"
            else:
                su, sv = cad.parse_length(bits[0]), cad.parse_length(bits[1])
                if su <= 0 or sv <= 0:
                    raise ValueError("Pane sizes must be above 0.")
                cfg["sizes"] = (su, sv)
                said = f"about {su:g} m × {sv:g} m each"
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        except Exception:
            return False
        if self._remake_curtain():
            self.statusBar().showMessage(f"Remade: {said} (Ctrl+Z to undo)")
        else:
            self.statusBar().showMessage(f"Next one: {said} · click a {'wall' if self.click_mode == 'curtain' else 'face'}")
        return True

    def curtain_tab(self) -> str:
        """Tab: the curtain wall's frame width goes round 6 / 10 / 15 cm; the lattice turns square or diagonal."""
        cfg = self._curtain_cfg
        if self.click_mode == "lattice":
            cfg["pattern"] = "diagonal" if cfg["pattern"] == "square" else "square"
            said = f"{cfg['pattern'].capitalize()} bars"
        else:
            i = min(range(len(CURTAIN_FRAMES)), key=lambda k: abs(CURTAIN_FRAMES[k] - cfg["frame"]))
            cfg["frame"] = CURTAIN_FRAMES[(i + 1) % len(CURTAIN_FRAMES)]
            said = f"Frames {cfg['frame'] * 100:.0f} cm"
        self._remake_curtain()
        self.statusBar().showMessage(said)
        return said

    def _curtain_click(self, x, y) -> bool:
        hit = self._model_hit(x, y)
        if hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            self.statusBar().showMessage("Click a building's " + ("wall" if self.click_mode == "curtain"
                                                                 else "wall or roof"))
            return False
        return self.curtain_on_face(hit["bid"], hit["pos"], hit.get("normal")) is not None

    # ---- Solid Tools, Check solid, Fix solid
    def _solid_menus(self):
        tools = next((a.menu() for a in self.main_menu.actions()
                      if a.menu() is not None and a.menu().title().replace("&", "") == "Tools"), None)
        self.solid_tools_menu = QtWidgets.QMenu("Solid Tools", self)
        self.solid_tools_menu.setToolTipsVisible(True)
        self.solid_actions = {}
        for op, tip in (("union", "Join two things into one"),
                        ("subtract", "Cut one thing out of another: click the cutter first (it goes)"),
                        ("intersect", "Keep only what two things share"),
                        ("trim", "Cut one thing out of another: click the cutter first (it stays)"),
                        ("split", "Three pieces: each thing alone, and what they share"),
                        ("shell", "Join everything selected into one shape, the faces inside it gone")):
            act = QtGui.QAction(so.WORDS[op], self, toolTip=tip)
            act.triggered.connect(lambda _=False, o=op: self.run_solid_op(o))
            if op == "shell":
                self.solid_tools_menu.addSeparator()
            self.solid_tools_menu.addAction(act)
            self.solid_actions[op] = act
        if tools is not None:
            tools.addMenu(self.solid_tools_menu)
        self.check_solid_act = QtGui.QAction("Check solid", self, toolTip="Is the selected model a closed solid? "
                                             "Its open edges are drawn in red")
        self.check_solid_act.triggered.connect(lambda: self.check_solid())
        self.fix_solid_act = QtGui.QAction("Fix solid", self, toolTip="Mend the selected model: close its holes, "
                                           "turn its faces the same way, drop specks and doubled faces")
        self.fix_solid_act.triggered.connect(lambda: self.fix_solid())
        self.extensions_menu.addAction(self.check_solid_act)
        self.extensions_menu.addAction(self.fix_solid_act)
        self.round_act = QtGui.QAction("Round Corner", self, toolTip="Round or cut off the selected buildings' "
                                       "corners and roof edges: type the radius, Tab for the choices")
        self.round_act.triggered.connect(lambda: self.start_round())
        self.extensions_menu.addAction(self.round_act)

    def _solid_say(self, text):
        self.statusBar().showMessage(text)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(text)

    def _solid_items(self) -> list:
        """The selection as Solid Tools items: a thing in a group stands for the whole group."""
        bids, mids = self._selection()
        items = []
        for kind, ids in (("building", sorted(bids)), ("model", sorted(mids))):
            for i in ids:
                gid = self._group_target(kind, i) if self.project.groups else None
                it = ("g", gid) if gid is not None else (kind[0], int(i))
                if it not in items:
                    items.append(it)
        return items

    def run_solid_op(self, op, first=None, second=None):
        """Tools > Solid Tools: with two things given (or two selected for Union, Intersect and Split, two or more
        for Outer Shell) it runs at once; else the tool waits for two clicks (Subtract and Trim always do)."""
        if op == "shell":
            items = self._solid_items()
            if len(items) < 2:
                self._solid_say("Select two or more things that touch, then Outer Shell")
                return False
            return self._do_solid("shell", items=items)
        if first is not None and second is not None:
            return self._do_solid(op, first, second)
        items = self._solid_items()
        if op in ("union", "intersect", "split") and len(items) == 2:
            return self._do_solid(op, *items)
        self.set_mode(f"solid_{op}")
        self._ext_state = {"mode": f"solid_{op}", "picked": []}
        self._solid_say("Click the cutter" if op in ("subtract", "trim") else "Click the first thing")
        return None

    def solid_pick(self, item) -> bool:
        """A click of a Solid Tools mode on *item* ("b"/"m"/"g", id): the first, then the second runs it."""
        op = self.click_mode[len("solid_"):]
        st = self._ext_state
        if st is None or st.get("mode") != self.click_mode:
            st = self._ext_state = {"mode": self.click_mode, "picked": []}
        if item in st["picked"]:
            return False
        st["picked"].append(item)
        if len(st["picked"]) == 1:
            self._solid_say("Click what it cuts" if op in ("subtract", "trim") else "Click the second thing")
            return True
        first, second = st["picked"]
        st["picked"] = []
        return bool(self._do_solid(op, first, second))

    def _solid_click(self, x, y) -> bool:
        thing = self._hit_thing(self._model_hit(x, y))
        if thing is None:
            self._solid_say("Click a building, a model or a group")
            return False
        kind, iid = thing
        gid = self._group_target(kind, iid) if self.project.groups else None
        return self.solid_pick(("g", gid) if gid is not None else (kind[0], int(iid)))

    def _do_solid(self, op, first=None, second=None, items=None):
        prj = self.project
        todo = items if items is not None else [first, second]

        def work():
            try:
                return so.prepare(prj, op, first, second, items=items)
            except ValueError as e:
                return e

        def done(plan):
            if isinstance(plan, Exception):
                self._solid_failed(op, str(plan))
                return False
            try:
                out = so.apply(prj, plan)
            except ValueError as e:
                self._solid_failed(op, str(e))
                return False
            self._after_model_change(select=list(out["buildings"]))
            self._set_selection(set(out["buildings"]), set(out["models"]))
            self.plotter.render()
            self._solid_say(out["message"])
            self._solid_done(op, out)
            return True

        if so.triangles_in(prj, todo) > SOLID_BIG and not self.synchronous:
            self.run_task("Working…", work, done)
            return None
        return done(work())

    def _solid_failed(self, op, text):
        """A Solid Tools operation *op* was refused; *text* says why (a window part may say it its own way)."""
        self._solid_say(text)

    def _solid_done(self, op, out):
        """A Solid Tools operation *op* went in; *out* is solid_ops.apply's answer (for window parts)."""

    def _drop_problems(self):
        if "solid_problems" in self.plotter.actors:
            self.plotter.remove_actor("solid_problems", render=False)

    def check_solid(self):
        """Extensions > Check solid on the selected thing: its open edges (and edges shared by more than two
        faces) in red, and what is wrong in the status bar."""
        from ..gui import lines_mesh

        self._drop_problems()
        items = self._solid_items()
        if not items or items[0][0] == "g":
            self._solid_say("Select one building or model to check")
            return None
        prj, item = self.project, items[0]

        def work():
            try:
                return so.check_item(prj, *item)
            except ValueError as e:
                return e

        def done(r):
            if isinstance(r, Exception):
                self._solid_say(str(r))
                return None
            edges = [e for e in (r["open_edges"], r["many_edges"]) if len(e)]
            if edges:
                E = np.vstack(edges)
                self.plotter.add_mesh(lines_mesh([r["vertices"][list(e)] for e in E]), color="#e53935",
                                      line_width=4, pickable=False, name="solid_problems", reset_camera=False,
                                      lighting=False)
            self.plotter.render()
            self._solid_say(r["message"])
            return r

        if so.triangles_in(prj, [item]) > CHECK_BIG and not self.synchronous:
            self.run_task("Checking…", work, done)
            return None
        return done(work())

    def fix_solid(self):
        """Extensions > Fix solid on the selected model (one undo step)."""
        items = self._solid_items()
        if not items or items[0][0] != "m":
            self._solid_say("Select one model to fix (buildings are always closed solids)")
            return None
        prj, mid = self.project, items[0][1]
        rev = prj._rev

        def work():
            try:
                return so.mend_model(prj, mid)
            except ValueError as e:
                return e

        def done(res):
            if isinstance(res, Exception):
                self._solid_say(str(res))
                return None
            if prj._rev != rev:
                self._solid_say("The model changed while that was worked out: try again.")
                return None
            try:
                return self._fixed(mid, so.put_mended(prj, mid, *res))
            except ValueError as e:
                self._solid_say(str(e))
                return None

        if so.triangles_in(prj, items[:1]) > CHECK_BIG and not self.synchronous:
            self.run_task("Mending…", work, done)
            return None
        return done(work())

    def _fixed(self, mid, info):
        """Fix solid's model *mid* is mended: show it and say what was done."""
        items = [("m", mid)]
        self._drop_problems()
        self._after_model_change()
        self._set_selection(set(), {items[0][1]})
        done = [f"{info['filled']} holes filled" if info["filled"] else "",
                f"{info['turned']} faces turned" if info["turned"] else "",
                f"{info['dropped']} specks dropped" if info["dropped"] else ""]
        said = ", ".join(x for x in done if x) or "Nothing needed mending"
        left = info["left"]
        self._solid_say(f"{said} · " + ("now a closed solid (Ctrl+Z to undo)" if left["closed"] else
                                         left["message"]))
        return info

    # ---- the ☰ Tools menu in SketchUp's order, the Extensions menu, the typed commands
    def _menu_named(self, title):
        return next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.menu().title().replace("&", "") == title), None)

    def arrange_tools_menu(self):
        """Tools in SketchUp's order (the items are moved, never made again; what isn't named keeps its order at
        the end) and the Extensions menu filled. Run at the end of the window's setup; again: no change."""
        tools = self._menu_named("Tools")
        if tools is None:
            return
        if getattr(self, "flip_along_menu", None) is None:
            self.flip_along_menu = QtWidgets.QMenu("Flip Along", self)
            for text, axis in (("Red Direction", "x"), ("Green Direction", "y"), ("Blue Direction", "z")):
                self.flip_along_menu.addAction(text, lambda a=axis: self.flip_selection(a))
        old = list(tools.actions())

        def item(text):
            return next((a for a in old if not a.isSeparator() and a.text().replace("&", "") == text), None)

        ta = self.tool_actions
        groups = [
            [item("Select"), ta.get("lasso"), item("Eraser"), item("Paint"), ta.get("tagtool")],
            [item("Move"), item("Rotate"), item("Scale"), item("Scale Manager…"), self.flip_along_menu.menuAction()],
            [item("Push/Pull"), item("Follow Me"), item("Offset"), item("Fillet")],
            [self.solid_actions["shell"], self.solid_tools_menu.menuAction(), item("Split with Plane"),
             item("Split at the Section Plane")],
            [item("Measure"), item("Guide Point"), item("Protractor"), item("North"), item("Axes")],
            [ta.get("dimension"), item("Text"), item("3D Text…")],
            [item("Section"), item("Section Box")],
            [item("Rectangle"), item("Rotated Rectangle"), item("Polygon"), ta.get("ngon"), item("Circle"),
             item("3 Point Arc"), item("2 Point Arc"), item("GeoPath"),
             item("Arc"), item("Pie"), item("Curve"), item("Line"), item("Freehand"), item("Cut"), item("Roof"), ta.get("room")],
            [item("Sandbox")],
            [item("Place sticker"), item("Move sticker")],
        ]
        placed = [a for g in groups for a in g if a is not None]
        rest = [a for a in old if a not in placed]
        for a in old:
            tools.removeAction(a)
        for g in groups:
            g = [a for a in g if a is not None]
            if g and tools.actions():
                tools.addSeparator()
            for a in g:
                tools.addAction(a)
        first, gap = True, False
        for a in rest:  # Auto 3D model … List the commands, as they were
            if a.isSeparator():
                gap = True
                continue
            if first or gap:
                tools.addSeparator()
            first = gap = False
            tools.addAction(a)
        self._fill_extensions_menu()

    def _fill_extensions_menu(self):
        if getattr(self, "_ext_menu_groups", None) is None:
            def new(text, fn, tip):
                a = QtGui.QAction(text, self, toolTip=tip)
                a.triggered.connect(lambda _=False: fn())
                return a

            ta = self.tool_actions
            self.stretch_act = new("Stretch to area", self.start_stretch,
                                   "Make the selected building's floor area what you type (120, or 120,x one way)")
            self.purge_act = new("Purge unused", self.purge_unused, "Take away the components and tags nothing uses")
            self.no_paint_act = new("Remove all paint", self.remove_all_paint,
                                    "Take every texture and colour off the buildings and models")
            unhide = getattr(self, "unhide_all_act", None) or new("Unhide All", self.unhide_all, "Show everything")
            self._ext_menu_groups = [
                [self.check_solid_act, self.fix_solid_act],
                [ta["pipe"], ta["copypath"], ta["curtain"], ta["lattice"], self.round_act, self.stretch_act],
                [self.purge_act, self.no_paint_act,
                 new("Show only this material", self.show_only_material,
                     "Hide everything not painted like the selected thing"),
                 new("Select same material", lambda: self.select_same("material"),
                     "Select everything painted like the selected thing"),
                 new("Select same tag", lambda: self.select_same("tag"),
                     "Select everything on the selected thing's tag")],
                [new("Stairs and doors (Designs…)", self.open_designs,
                     "Ready stairs, doors, windows and more to place"),
                 new("Mirror", lambda: self.run_command("mirror"), "Flip the selection across a line you pick"),
                 new("Tilt…", lambda: self.run_command("tilt"),
                     "Tilt the selected models round the red, green or blue axis by an angle you type"),
                 new("Turn the scan…", lambda: self.run_command("turnscan"),
                     "Turn the loaded scan round its middle by an angle you type"),
                 ta.get("rrect") or new("Rotated Rectangle", lambda: self.run_command("box"),
                                        "A rectangle at any angle"),
                 unhide,
                 new("Units (Model Info)", lambda: self.open_panel("modelinfo"),
                     "The model's units, name, location and statistics"),
                 new("North angle (Location on Earth…)", self.ask_location,
                     "Where the model is on Earth, and which way is north")],
            ]
        ext = self.extensions_menu
        for a in list(ext.actions()):
            ext.removeAction(a)
        for i, g in enumerate(self._ext_menu_groups):
            if i:
                ext.addSeparator()
            for a in g:
                ext.addAction(a)

    def _cmd_lasso(self):
        self.tool_actions["lasso"].trigger()

    def _cmd_tag(self):
        self.tool_actions["tagtool"].trigger()

    def _cmd_dimension(self):
        self.tool_actions["dimension"].trigger()

    def _cmd_pipe(self):
        self.tool_actions["pipe"].trigger()

    def _cmd_copypath(self):
        self.tool_actions["copypath"].trigger()

    def _cmd_curtain(self):
        self.tool_actions["curtain"].trigger()

    def _cmd_lattice(self):
        self.tool_actions["lattice"].trigger()

    def _cmd_union(self):
        self.run_solid_op("union")

    def _cmd_subtract(self):
        self.run_solid_op("subtract")

    def _cmd_intersect(self):
        self.run_solid_op("intersect")

    def _cmd_trim(self):
        self.run_solid_op("trim")

    def _cmd_split(self):
        self.run_solid_op("split")

    def _cmd_shell(self):
        self.run_solid_op("shell")

    def _cmd_checksolid(self):
        self.check_solid()

    def _cmd_fixsolid(self):
        self.fix_solid()

    def _cmd_round(self):
        if self.start_round():  # the command's end puts the idle prompt back: ask for the radius again after it
            QtCore.QTimer.singleShot(0, lambda: self._ext_state and self._round_prompt())

    def _cmd_stretch(self):
        if self.start_stretch():
            QtCore.QTimer.singleShot(0, lambda: self._ext_state and self.start_stretch())

    def _cmd_purge(self):
        self.purge_unused()

    def _cmd_nopaint(self):
        self.remove_all_paint()

    # ---- Round Corner
    def start_round(self) -> bool:
        """Extensions > Round Corner on the selected buildings: type the radius; Tab changes round / cut off and
        corners / roof edge / both."""
        bids, _mids = self._selection()
        if not bids:
            self.statusBar().showMessage("Select buildings, then Round Corner")
            return False
        if getattr(self, "_round_cfg", None) is None:
            self._round_cfg = ROUND_CHOICES[0]
        self._ext_state = {"mode": "round", "bids": sorted(bids), "rev": self.project._rev}
        self._round_prompt()
        self.focus_command_line()
        return True

    def _round_prompt(self):
        style, which = self._round_cfg
        now = f"{ROUND_STYLE_WORDS[style]} · {ROUND_WHICH_WORDS[which]}"
        self.cmd_bar.set_prompt(f"Round Corner radius · {now} (Tab changes)")
        self.statusBar().showMessage(f"Type the radius, like 0.5 · Tab: Round / Cut off · Corners / Roof edge / Both"
                                     f" · now {now}")

    def round_tab(self):
        self._round_cfg = ROUND_CHOICES[(ROUND_CHOICES.index(self._round_cfg) + 1) % len(ROUND_CHOICES)]
        self._round_prompt()

    def round_selected(self, r) -> int:
        """Round every building of the tool (or the selection) by *r*, all in one undo step; how many were done."""
        st = self._ext_state if (self._ext_state or {}).get("mode") == "round" else None
        bids = sorted(self._selection()[0]) or (st["bids"] if st is not None else [])
        if st is not None:
            st["bids"] = bids
        style, which = getattr(self, "_round_cfg", None) or ROUND_CHOICES[0]
        prj, done, said = self.project, [], []
        with so._OneStep(prj):
            for bid in bids:
                try:
                    so.round_building(prj, bid, r, style, which)
                    done.append(bid)
                except ValueError as e:
                    said.append(str(e))
            if not done:
                prj._undo.pop()  # nothing changed: no undo step
        if st is not None:
            st["rev"] = prj._rev  # a number typed next is still a radius, until something else changes
        if done:
            self._after_model_change(select=done)
        n = len(done)
        text = (f"Rounded {n} building{'s' if n != 1 else ''} (Ctrl+Z to undo)" if done else "Nothing rounded")
        self._solid_say(" · ".join([text] + said[:1]) if said else text)
        return n

    def _round_typed(self, text) -> bool:
        try:
            r = cad.parse_length(text)
        except Exception:
            return False
        if not np.isfinite(r) or r <= 0:
            self.statusBar().showMessage("The radius must be above 0")
            return True
        self.round_selected(float(r))
        return True

    # ---- Tag tool
    def tag_hit(self, hit, take: bool = False) -> bool:
        """The Tag tool's click on *hit* (_model_hit's): put the thing on the current tag, or take its tag."""
        thing = self._hit_thing(hit)
        if thing is None:
            self._hint("tagtool")
            return False
        prj = self.project
        if take:
            tag = qo.tag_of(prj, *thing)
            prj.set_current_layer(tag)
            self._after_model_change()
            self.statusBar().showMessage(f"The current tag is now {tag}")
            return True
        bids, mids = self._thing_members(*thing)
        tag = prj.current_layer
        n = qo.tag_items(prj, bids, mids, tag, getattr(self, "edit_context", None))
        if n:
            self._after_model_change()
            self.statusBar().showMessage(f"{n} put on tag {tag} (Ctrl+Z to undo)")
        else:
            self.statusBar().showMessage(f"Already on tag {tag}, or on a locked tag")
        return bool(n)

    def _tagtool_click(self, x, y) -> bool:
        if self._sticker_at(x, y) is not None:
            self.statusBar().showMessage("Stickers follow their wall: tag the building or model they are on")
            return False
        alt = bool(QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier)
        return self.tag_hit(self._model_hit(x, y), take=alt)

    # ---- hooks (see the module notes)
    # ---- hooks the SketchUp tools part calls (sketchup_tools.py, sketchtools.py): never the same names as theirs
    def _ext_tools_mode_changed(self, mode):
        self._ext_state = None
        self._turn_axis = "z"  # Rotate starts on the blue axis again (ui/turntools.py)
        self._drop_problems()
        for name in ("dimension_preview", "ext_preview"):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)
        if mode == "copypath":
            self._start_copypath()

    def _ext_tools_click(self, mode, x, y):
        """A click of one of these tools: True / False; None when *mode* isn't one of them."""
        if mode == "tagtool":
            return self._tagtool_click(x, y)
        if mode == "dimension":
            return self.dimension_click_at(self._dimension_point(x, y))
        if mode in PATH_TOOLS:
            return self._path_click(x, y)
        if mode in FACE_TOOLS:
            return self._curtain_click(x, y)
        if mode in SOLID_MODES:
            return self._solid_click(x, y)
        return None

    def _ext_tools_move(self, x, y) -> bool:
        if self.click_mode == "dimension":
            self._dimension_move(x, y)
            return True
        if self.click_mode in PATH_TOOLS:
            self._path_move(x, y)
            return True
        return False

    def _ext_typed(self, text) -> bool:
        st = self._ext_state
        if st is not None and st.get("mode") in ("stretch", "round") and st.get("rev") != self.project._rev:
            self._ext_state = st = None  # the design changed since (a drag, an undo): the number is for that
        if st is not None and st.get("mode") == "stretch" and self._stretch_typed(text):
            return True
        if st is not None and st.get("mode") == "round" and self._round_typed(text):
            return True
        if self._dimension_typed(text):
            return True
        if self.click_mode == "copypath" and self._copypath_typed(text):
            return True
        if self.click_mode == "pipe" and self._pipe_typed(text):
            return True
        if self.click_mode in FACE_TOOLS and self._curtain_typed(text):
            return True
        return False

    def _ext_after_render(self):
        self.render_dimensions(render=False)
        self._drop_problems()  # Check solid's red edges last until the model changes


class _ExtKeys(QtCore.QObject):
    """Tab: Copy Along Path turns the copies or not; Curtain wall and Lattice change the frame or the bars."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Tab:
            if (self.win._ext_state or {}).get("mode") == "round":
                self.win.round_tab()
                return True
            if obj is not self.win.plotter.interactor:
                return False
            if self.win.click_mode == "copypath":
                self.win.copypath_toggle_turn()
                return True
            if self.win.click_mode in FACE_TOOLS:
                self.win.curtain_tab()
                return True
        return False
