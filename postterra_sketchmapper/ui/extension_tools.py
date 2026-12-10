"""Tools re-made from SketchUp's Tools and Extensions menus (a mixin like SketchUpTools), with plain names of our own:
Lasso, Tag, Dimension, Pipe Along Path, Copy Along Path, Curtain wall, Lattice, Solid Tools, Check solid, Round
Corner and the small model clean-ups (see docs/superpowers/specs/2026-12-10-sketchup-tools-extensions-design.md).

The geometry lives in Qt-free modules (quick_ops.py, dimensions.py, pathtools.py, curtain.py, csg.py,
solid_ops.py); this mixin is the mouse, the typed values and the menus.

How it hooks in: ``ExtensionTools`` comes before ``SketchUpTools`` (and so before ``SketchTools``) in
``MainWindow``'s bases, so its ``_su_tools_mode_changed``, ``_su_tools_click``, ``_su_tools_move``, ``_su_typed`` and
``_sketch_after_render`` run first: each handles this mixin's tools and hands everything else on with ``super()``.
gui.py sends clicks here for the modes in ``EXT_CLICK_TOOLS``.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import dimensions as dims
from .. import quick_ops as qo

EXT_CLICK_TOOLS: tuple = ("tagtool", "dimension")  # modes whose clicks come to _su_tools_click
EXT_LABELS: dict = {  # mode -> the tool's name in the menus
    "lasso": "Lasso",
    "tagtool": "Tag",
    "dimension": "Dimension",
}
EXT_HINTS: dict = {  # mode -> the status bar hint while it is on
    "lasso": "Draw a loop round things to select them: what is wholly inside · drawn anticlockwise: what it "
             "touches · Ctrl adds, Shift adds or takes out · a click selects as Select does",
    "tagtool": "Click a building, model or group to put it on the current tag (Tags panel) · Alt+click takes "
               "a thing's tag as the current one",
    "dimension": "Click the two points to measure, then where the dimension line goes · type a text right after "
                 "to replace its label (<> stands for the length) · Eraser removes one",
}
EXT_INSTRUCTOR: dict = {  # mode -> (what it does, steps, keys) for the Instructor panel
    "lasso": ("Select things by drawing a loop round them.",
              ["Press and draw a loop round what you want: what is wholly inside is selected.",
               "Go round anticlockwise to take whatever the loop touches (the line turns dashed).",
               "A click without drawing selects the thing under the mouse, as Select does."],
              ["Ctrl: add", "Shift: add or take out", "Ctrl+Shift: take out"]),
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
}
EXT_KEYS: dict = {  # mode -> its shortcut (only when the window doesn't use that key yet)
    "lasso": "Shift+Space",
}


class ExtensionTools:
    def _init_extension_tools(self):
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS.update(EXT_HINTS)
        _tray.INSTRUCTOR.update({k: v for k, v in EXT_INSTRUCTOR.items() if k not in _tray.INSTRUCTOR})
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **EXT_LABELS)
        self._ext_state = None  # the clicks the current tool has had so far
        self._ext_tool_actions()
        self._ext_menu()
        self._ext_view_switches()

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
        self._ext_state = {"mode": "stretch", "bid": b.id}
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
        try:
            b = qo.stretch_to_area(self.project, self._ext_state["bid"], float(m.group(1)), m.group(2))
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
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
        return [dims.dimension_text(d) for d in getattr(self.project, "dimensions", [])]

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
        if ds and self.show_dims_act.isChecked():
            vs = self.view_style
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
        return self._tape_point(x, y)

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
        self.statusBar().showMessage(f"Dimension {dims.dimension_text(prj.dimensions[i])} · type a text now to "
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
        self.statusBar().showMessage(f"Label: {dims.dimension_text(self.project.dimensions[st['last']])}")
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
        label = dims.dimension_text(self.project.dimensions[i])
        self.project.remove_dimension(i)
        self.render_dimensions()
        self.statusBar().showMessage(f"Dimension {label} erased (Ctrl+Z to undo)")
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
        n = qo.tag_items(prj, bids, mids, tag)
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
    def _su_tools_mode_changed(self, mode):
        self._ext_state = None
        if "dimension_preview" in self.plotter.actors:
            self.plotter.remove_actor("dimension_preview", render=False)
        super()._su_tools_mode_changed(mode)

    def _su_tools_click(self, mode, x, y, ctrl=False) -> bool:
        if mode == "tagtool":
            return self._tagtool_click(x, y)
        if mode == "dimension":
            return self.dimension_click_at(self._dimension_point(x, y))
        return super()._su_tools_click(mode, x, y, ctrl)

    def _su_tools_move(self, x, y):
        if self.click_mode == "dimension":
            self._dimension_move(x, y)
            return
        super()._su_tools_move(x, y)

    def _su_typed(self, text) -> bool:
        st = self._ext_state
        if st is not None and st.get("mode") == "stretch" and self._stretch_typed(text):
            return True
        if self._dimension_typed(text):
            return True
        return super()._su_typed(text)

    def _sketch_after_render(self):
        super()._sketch_after_render()
        self.render_dimensions(render=False)
