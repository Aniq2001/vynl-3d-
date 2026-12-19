# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Marco Sumari Tellez and IngeTrazo contributors.
# Changed for PostTerra SketchMapper, 2026-12-18: IngeTrazo's LiveCutTool, LiveUnionTool, LiveIntersectTool
# (tools/solid_tools.py), the ghosts and piece editing (tools/live_cut_tool.py) and the live-boolean right-click menu
# (views/main_window.py) ported to SketchMapper's window parts; the kept data is live_bool.py.
"""Live Union, Live Subtract, Live Intersect (a part of the main window, in ui/more_tools.PARTS; Tools > Solid Tools).

The same two clicks as the Solid Tools: the **piece** first, then the object it acts on. The piece then leaves the view
but keeps acting, and the result follows it when it is moved or changed: "Done. Click the ghost of the piece to move
or change it". While a Live tool is in hand the pieces show as ghosts; a label by the pointer says what the tool does,
and over a piece already made, "Click: edit <name>" (it is outlined): a click opens it as a model for Move, Rotate,
Scale and Push/Pull, with Select in hand; Esc (or selecting something else) puts it back. Right-click a live result:
Live Pieces > (Edit Piece, Live Operation, Take Out of the Live Boolean), Apply Live Boolean, Remove Live Boolean.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui

from .. import live_bool as lb
from .inge_solid import ERRORS, ORDER, ig_words, solid_cursor

LIVE = {"solid_live_union": "union", "solid_live_subtract": "subtract", "solid_live_intersect": "intersect"}
LIVE_MODES = tuple(LIVE)
WORDS = {"union": "Live Union", "subtract": "Live Subtract", "intersect": "Live Intersect"}
TIPS = {"union": "Add the first solid clicked to the second and hide it: what it adds follows it when it is moved or "
                 "changed",
        "subtract": "Cut the first solid clicked out of the second and hide it: the hole follows it when it is moved or "
                    "changed",
        "intersect": "Keep only what the first solid clicked shares with the second, and hide it: the result follows "
                     "it when it is moved or changed"}
SAYS = {"union": "Union: adds the piece", "subtract": "Subtract: the piece cuts a hole",
        "intersect": "Intersect: only what both share stays"}
HINTS = ("Click the live piece (1).", "Click the solid it acts on (2). The piece hides and keeps acting.")
DONE = "Done. Click the ghost of the piece to move or change it"
EDIT = "Click: edit «{name}»"
EDITING = "Editing «{name}»: Move, Rotate, Scale or Push/Pull change it and the result follows · Esc puts it back"
GHOST = (0.35, 0.6, 0.9)  # IngeTrazo's colour of a piece: the blue of glass
ACTORS = ("ig_live_ghosts", "ig_live_hover", "ig_live_label", "ig_live_label-labels")


class IngeLive:
    _ig_live: dict = {}  # {"first": item, "hover": (key, index)}
    _ig_live_loops = 0

    def _install_inge_live(self) -> tuple:
        from .. import gui as _gui

        _gui.STEP_HINTS.update({mode: HINTS[0] for mode in LIVE_MODES})
        self._ig_live = {}
        menu = getattr(self, "solid_tools_menu", None)
        if menu is not None:
            menu.addSeparator()
            for op in ("union", "subtract", "intersect"):
                act = QtGui.QAction(WORDS[op], self, toolTip=TIPS[op])
                act.triggered.connect(lambda _=False, o=op: self.start_live(o))
                menu.addAction(act)
        specs = [(f"live{op}", f"l{op}", TIPS[op] + ".", WORDS[op]) for op in ("union", "subtract", "intersect")]
        runs = {f"live{op}": (lambda _t="", o=op: (self.start_live(o), True)[1])
                for op in ("union", "subtract", "intersect")}
        return specs, runs

    # ---- the tool is picked
    def start_live(self, op) -> None:
        mode = f"solid_live_{op}"
        picked = self._solid_items()
        self._ig_sol_badge = "no"
        self.set_mode(mode)
        self._ig_live = {}
        if picked and op == "subtract":
            self._ig_sol_flash(ORDER, 4000)
        self._set_selection(set(), set())
        self._ig_live_step(mode)
        self._ig_live_ghosts()

    def _ig_live_step(self, mode):
        if mode in LIVE:
            self._hint(HINTS[0 if self._ig_live.get("first") is None else 1])

    def _ig_live_item(self, item):
        """A Solid Tools item as a live piece or target: a building or a model (a group of one thing is that thing)."""
        if item is None or item[0] != "g":
            return item
        bids, mids = self.project.group_items(item[1])
        if len(bids) + len(mids) != 1:
            return None
        return ("b", next(iter(bids))) if bids else ("m", next(iter(mids)))

    def _ig_live_ok(self, item) -> bool:
        return (item is not None and self._ig_is_solid(item)
                and not (item[0] == "m" and lb.open_piece_of(self.project, item[1])))

    # ---- the pieces already made
    def _ig_live_piece_at(self, x, y):
        """(target key, piece index) of the piece a click here would open: its ghost, or the hole's side it made."""
        prj = self.project
        if not lb.records(prj):
            return None
        o, d = self._display_ray(x, y)
        best = None
        for key, i, mesh in lb.pieces_shown(prj):
            t = lb.ray_hits(mesh, o, d)
            if t is not None and (best is None or t < best[0]):
                best = (t, key, i)
        at = self._surface_hit(x, y)
        far = None if at is None else float(np.linalg.norm(np.asarray(at[0], float) - o))
        if best is not None and (far is None or best[0] <= far + 1e-6):
            return best[1], best[2]
        thing = self._hit_thing(self._model_hit(x, y)) if at is not None else None
        if thing is None:
            return None
        key = lb.key_of(thing[0], thing[1])
        for k, i, mesh in lb.pieces_shown(prj):
            if k == key and lb.on_surface(mesh, at[0]):
                return k, i
        return None

    def _ig_live_name(self, key, i) -> str:
        return lb.records(self.project)[key]["pieces"][i].get("name") or "Piece"

    def _ig_live_edit(self, key, i) -> bool:
        """Open piece *i* of *key* for editing, with Select in hand."""
        name = self._ig_live_name(key, i)
        mid = lb.open_piece(self.project, key, i)
        if mid is None:
            return False
        self.set_mode("select")
        self._after_model_change()
        self._set_selection(set(), {mid})
        self.plotter.render()
        self.statusBar().showMessage(EDITING.format(name=name), 8000)
        return True

    def _ig_live_close(self, keep=()) -> bool:
        if not lb.close_pieces(self.project, keep):
            return False
        self._after_model_change()
        return True

    def _ig_live_open_ids(self) -> set:
        return {p["open"] for rec in lb.records(self.project).values() for p in rec["pieces"]
                if p.get("open") is not None}

    # ---- the ghosts, the outline and the label
    def _ig_live_ghosts(self, render=True):
        for name in ("ig_live_ghosts", "ig_live_hover"):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)
        if getattr(self, "click_mode", None) in LIVE:
            shown = lb.pieces_shown(self.project)
            if shown:
                self.plotter.add_mesh(self._ig_live_poly([m for _k, _i, m in shown]), color=GHOST, opacity=0.18,
                                      show_edges=True, edge_color=GHOST, line_width=1, lighting=False,
                                      pickable=False, name="ig_live_ghosts", reset_camera=False, render=False)
            hover = self._ig_live.get("hover")
            mesh = next((m for k, i, m in shown if (k, i) == hover), None) if hover else None
            if mesh is not None:
                edges = self._ig_live_poly([mesh]).extract_feature_edges(boundary_edges=True, feature_edges=True,
                                                                         manifold_edges=False, feature_angle=20)
                self.plotter.add_mesh(edges, color="#ff7a1a", line_width=3,
                                      lighting=False, pickable=False, name="ig_live_hover", reset_camera=False,
                                      render=False)
        if render:
            self.plotter.render()

    @staticmethod
    def _ig_live_poly(meshes):
        V, F, k = [], [], 0
        for m in meshes:
            V.append(m[0])
            F.append(np.hstack([np.full((len(m[1]), 1), 3), m[1] + k]))
            k += len(m[0])
        return pv.PolyData(np.vstack(V), np.vstack(F).ravel())

    def _ig_live_label(self, at, text):
        for name in ("ig_live_label", "ig_live_label-labels"):  # (pyvista names the labels' actor so)
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)
        if at is None or not text:
            return
        vs = self.view_style
        self.plotter.add_point_labels(np.asarray(at, float)[None], [text], name="ig_live_label", font_size=12,
                                      text_color=vs.label_text, shape_color=vs.label_bg, shape_opacity=0.92,
                                      show_points=False, always_visible=True, reset_camera=False, render=False)

    def _ig_live_off(self):
        for name in ACTORS:
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)

    # ---- the hooks
    def _ext_tools_mode_changed(self, mode):
        super()._ext_tools_mode_changed(mode)
        self._ig_live = {}
        if mode in LIVE:
            self._ig_live_ghosts(render=False)
        else:
            self._ig_live_off()

    def _ext_tools_click(self, mode, x, y):
        if mode not in LIVE:
            return super()._ext_tools_click(mode, x, y)
        if self._ig_live.get("first") is None:
            hit = self._ig_live_piece_at(x, y)
            if hit is not None:
                return self._ig_live_edit(*hit)
        return self.live_pick(self._ig_sol_item_at(x, y))

    def live_pick(self, item) -> bool:
        """A click of a Live tool on *item*: the piece first (selected), then what it acts on makes it."""
        mode = getattr(self, "click_mode", None)
        op = LIVE.get(mode)
        if op is None:
            return False
        st = self._ig_live
        first = st.get("first")
        if first is not None and not self._ig_solid_check(first):
            st["first"] = first = None
        if item is None or item == first:
            return False
        live = self._ig_live_item(item)
        if not self._ig_live_ok(live):
            self._ig_sol_flash(ERRORS["not a solid"], 4000)
            return False
        self._ig_sol_badge_set("no")
        if first is None:
            st["first"] = live
            self._ig_sol_select([live])
            self._ig_live_step(mode)
            return True
        st.pop("first", None)
        try:
            lb.make(self.project, first, live, op)
        except ValueError as e:
            text = str(e)
            self._ig_sol_flash(lb.ERRORS.get(text) or ig_words(text), 5000)
            self._set_selection(set(), set())
            self.plotter.render()
            self._ig_live_step(mode)
            return False
        self._after_model_change()
        self._ig_sol_select([live])
        self._ig_sol_flash(DONE, 6000)
        self._ig_live_step(mode)
        self._ig_live_ghosts()
        return True

    def _ext_tools_move(self, x, y) -> bool:
        mode = getattr(self, "click_mode", None)
        if mode not in LIVE:
            return super()._ext_tools_move(x, y)
        st = self._ig_live
        first = st.get("first")
        piece = self._ig_live_piece_at(x, y) if first is None else None
        if piece != st.get("hover"):
            st["hover"] = piece
            self._ig_live_ghosts(render=False)
        at = self._surface_hit(x, y)
        point = at[0] if at is not None else self._ground_point(x, y)
        text = EDIT.format(name=self._ig_live_name(*piece)) if piece is not None else SAYS[LIVE[mode]]
        self._ig_live_label(point, text)
        item = self._ig_live_item(self._ig_sol_item_at(x, y))
        ok = piece is None and item is not None and item != first and self._ig_live_ok(item)
        self._ig_sol_badge_set(("1" if first is None else "2") if ok else "no")
        self.plotter.render()
        return True

    def _own_tool_cursor(self, mode):
        if mode in LIVE:
            return solid_cursor(self._ig_sol_badge, LIVE[mode])
        return super()._own_tool_cursor(mode)

    def escape_pressed(self):
        mode = getattr(self, "click_mode", None)
        if mode in LIVE and self._ig_live.get("first") is not None:
            self._ig_live = {}
            self._set_selection(set(), set())
            self.plotter.render()
            self._ig_live_step(mode)
            return
        if self._ig_live_open_ids() and not self._tool_busy() and self._ig_live_close():
            self._set_selection(set(), set())
            return
        super().escape_pressed()

    def _set_selection(self, bids, mids):
        super()._set_selection(bids, mids)
        opened = self._ig_live_open_ids()
        if opened and not opened & {int(i) for i in mids}:  # something else selected: the piece goes back
            QtCore.QTimer.singleShot(0, self, self._ig_live_close_later)

    def _ig_live_close_later(self):
        opened = self._ig_live_open_ids()
        if opened and not opened & set(self._selection()[1]) and not self._tool_busy():
            self._ig_live_close()

    def _sketch_after_render(self):
        super()._sketch_after_render()
        if not lb.records(self.project) or getattr(self, "_in_fast_drag", False):
            return
        if lb.sync(self.project):
            self._ig_live_loops += 1
            if self._ig_live_loops <= 3:  # the redraw finds it in step (a guard against going round and round)
                QtCore.QTimer.singleShot(0, self, self._after_model_change)
        else:
            self._ig_live_loops = 0
        if getattr(self, "click_mode", None) in LIVE:
            self._ig_live_ghosts(render=False)

    def _ext_context_items(self, menu):
        super()._ext_context_items(menu)
        prj = self.project
        recs = lb.records(prj)
        if not recs:
            return
        bids, mids = self._selection()
        if len(bids) + len(mids) != 1:
            return
        kind, iid = ("b", bids[0]) if bids else ("m", mids[0])
        opened = lb.open_piece_of(prj, iid) if kind == "m" else None
        if opened is not None:
            menu.addSeparator()
            self._ig_live_piece_items(menu, *opened)
            return
        key = lb.key_of(kind, iid)
        rec = recs.get(key)
        if rec is None:
            return
        menu.addSeparator()
        pieces = menu.addMenu("Live Pieces")
        for i, p in enumerate(rec["pieces"]):
            sub = pieces.addMenu(f"{p.get('name') or 'Piece'} — {lb.NAMES[p['op']]}")
            self._ig_live_piece_items(sub, key, i)
        menu.addAction("Apply Live Boolean", lambda: self._ig_live_run(lb.apply, key))
        menu.addAction("Remove Live Boolean", lambda: self._ig_live_run(lb.remove, key))
        if rec.get("error"):
            menu.addAction("The live result could not be updated").setEnabled(False)

    def _ig_live_piece_items(self, menu, key, i):
        menu.addAction("Edit Piece", lambda: self._ig_live_edit(key, i))
        now = lb.records(self.project)[key]["pieces"][i]["op"]
        sub = menu.addMenu("Live Operation")
        for op in lb.OPS:
            act = sub.addAction(lb.NAMES[op])
            act.setCheckable(True)
            act.setChecked(op == now)
            act.triggered.connect(lambda _=False, o=op: self._ig_live_run(lb.set_op, key, i, o))
        menu.addAction("Take Out of the Live Boolean", lambda: self._ig_live_run(lb.take_out, key, i))

    def _ig_live_run(self, fn, *args):
        got = fn(self.project, *args)
        self._after_model_change()
        return got
