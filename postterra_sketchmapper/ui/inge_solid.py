# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Marco Sumari Tellez and IngeTrazo contributors.
# Changed for PostTerra SketchMapper, 2026-12-18: IngeTrazo's tools/solid_tools.py (SolidTool, SplitPlaneTool),
# core/cut_plane.py, views/icons.py (solid_cursor) and views/status_hints.py ported to SketchMapper's buildings, models
# and groups and its window parts.
"""Solid Tools as IngeTrazo has them: Outer Shell, Union, Subtract, Trim, Intersect, Split (a part of the main
window, in ui/more_tools.PARTS; the operations are solid_ops.py, the menus ui/extension_tools.py).

Two ways in:

* **Pre-selection** - select the solids, then pick the tool: Outer Shell, Union and Intersect run at once on every
  solid selected (two or more); Split on exactly two. Then the tool goes back to Select. Subtract and Trim need to
  know which solid cuts, and a selection has no order, so they fall to the clicks (and say so).
* **Clicks** - pick the tool, click solid 1, then solid 2. For Subtract and Trim the FIRST one is the cutter. Union and
  Outer Shell keep going: every further click adds another solid to the result.

A solid is a building (always closed), a model closed all round, or a group whose every piece is one. The pointer
says what a click would do: a grey cross badge over anything that is not a solid, a 1 or 2 over a solid. The first
pick is selected; clicking it again or empty space does nothing; Esc drops it and clears the selection. A refusal is
flashed for 5 s in IngeTrazo's words and the selection cleared.

**Split with Plane** takes no clicks of its own. Picked with solids selected, it puts a *cut plane* through the middle
of them (a model holding one level rectangle, a fifth wider than them each way, orange and see-through) and hands over
to Move to place it. Picked with a cut plane selected (or one model that is a single flat face), it cuts in two every
solid the plane's rectangle goes through (or the other solids selected), all the way across, and the plane goes away:
one undo step; then Select. Right-click the plane > Split with This Plane, or Enter while it is selected, does the
same. Split at the Section Plane (ui/batch5_part.py) stays as an extra.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from .. import solid_ops as so

OPS = ("shell", "union", "subtract", "trim", "intersect", "split")
MODES = tuple(f"solid_{op}" for op in OPS)
CHAINS = ("union", "shell")  # more clicks add more solids to the result

ERRORS = {  # how the user is told why an operation did not run (IngeTrazo's words)
    "not a solid": "That is not a solid — a group or component closed all round, with nothing nested inside",
    "no overlap": "The two solids do not overlap",
    "empty": "The operation leaves nothing",
    "not manifold": "That solid has a flaw the operation cannot read",
    "two solids": "Pick two solids",
}
ORDER = "Click the solid that cuts, then the one it cuts"
SPLIT_MODE = "splitplane"  # the Split with Plane tool (ui/batch5_part.py makes its button and menu item)
CUT_SOURCE = "cutplane"  # a cut plane is a model with this source (it stays so when saved, copied or moved)
CUT_NAME = "Cut plane"
CUT_COLOR = (217, 89, 48)  # IngeTrazo's plane: its accent orange, see-through
CUT_OPACITY = 0.35
CUT_MARGIN = 1.2  # how much wider than the solids the plane is
NOT_PLANE = "That is not a plane \u2014 a group holding one flat face"
NO_CUT = "The plane does not cut any solid"
SELECT_FIRST = "Select the solids to cut, then pick Split with Plane"
PLACE = "Place the plane with Move or Rotate, then right-click it \u25b8 Split with This Plane (or Enter)"
SPLIT_WORD = "Split with This Plane"
HINTS = {  # mode -> (before the first pick, after it)
    "solid_shell": ("Click a solid group or component (1).", "Click another solid (2) — and more to add them."),
    "solid_union": ("Click a solid group or component (1).", "Click another solid (2) — and more to add them."),
    "solid_subtract": ("Click the solid that cuts (1).", "Click the solid to cut (2). The first one goes away."),
    "solid_trim": ("Click the solid that cuts (1).", "Click the solid to cut (2). The first one stays."),
    "solid_intersect": ("Click a solid group or component (1).",
                        "Click another solid (2): only what they share stays."),
    "solid_split": ("Click a solid group or component (1).", "Click another solid (2): three pieces come out."),
}
_OURS = (  # solid_ops' own sentences -> the reason IngeTrazo gives
    (("don't overlap", "don't touch", "don't all touch"), "no overlap"),
    (("Nothing would be left",), "empty"),
    (("isn't a closed solid", "group is empty", "Pick buildings, models or groups"), "not a solid"),
    (("didn't come out as a closed shape",), "not manifold"),
    (("Pick two different things", "Pick two or more"), "two solids"),
)


def ig_words(text: str) -> str:
    """solid_ops' refusal *text* in IngeTrazo's words (a sentence it has no word for stays as it is)."""
    for bits, key in _OURS:
        if any(b in text for b in bits):
            return ERRORS[key]
    return text


def plane_of(V, F):
    """(origin, unit normal, outline points) when the triangles (V, F) all lie in one plane, else None."""
    V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return None
    tri = V[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    k = int(np.argmax(np.linalg.norm(cr, axis=1)))
    size = float(np.linalg.norm(cr[k]))
    if size < 1e-12:
        return None
    n = cr[k] / size
    d = V @ n
    reach = float(np.ptp(V, axis=0).max()) if len(V) else 0.0
    if np.abs(d - d[0]).max() > 1e-6 * max(1.0, reach):
        return None
    return V[0].copy(), n, V


def crosses(V, origin, normal, outline) -> bool:
    """Whether the plane's rectangle goes through the points V: they lie on both sides of the plane, and what of them
    projects onto the plane overlaps the rectangle (boxes in the plane's own axes). IngeTrazo's cut_plane._crosses."""
    V = np.asarray(V, float).reshape(-1, 3)
    if not len(V):
        return False
    o, n = np.asarray(origin, float), np.asarray(normal, float)
    side = (V - o) @ n
    tol = 1e-9 * max(1.0, float(np.abs(V - o).max()) or 1.0)
    if not (side.max() > tol and side.min() < -tol):
        return False
    helper = np.array((1.0, 0.0, 0.0)) if abs(n[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    rect, obj = np.asarray(outline, float) - o, V - o
    ru, rw, ou, ow = rect @ u, rect @ w, obj @ u, obj @ w
    return bool(ou.min() <= ru.max() and ou.max() >= ru.min() and ow.min() <= rw.max() and ow.max() >= rw.min())


_cursors: dict = {}


def solid_cursor(state: str, op: str | None = None) -> QtGui.QCursor:
    """The Solid Tools pointer: an arrow with a grey cross badge over anything that is not a solid ("no"), and a 1 or
    2 on an accent disc over a solid, for the pick it will be (IngeTrazo's solid_cursor; our accent colour). The Live
    tools add their operation (*op*) as a small + - n mark at the top right."""
    from . import theme

    accent = theme.qcolor(theme.palette().get("accent", "#185FA5"))
    key = (state, accent.name(), op)
    cur = _cursors.get(key)
    if cur is not None:
        return cur
    pm = QtGui.QPixmap(32, 32)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    arrow = QtGui.QPainterPath()
    arrow.moveTo(1, 1)
    for x, y in ((1, 17), (5, 13), (8, 20), (10.5, 19), (7.5, 12), (13, 12)):
        arrow.lineTo(x, y)
    arrow.closeSubpath()
    p.setPen(QtGui.QPen(Qt.white, 1.2))
    p.setBrush(Qt.black)
    p.drawPath(arrow)
    if state == "no":
        p.setPen(QtGui.QPen(Qt.white, 1.2))
        p.setBrush(QtGui.QColor(90, 94, 102))
        p.drawRoundedRect(QtCore.QRectF(15, 15, 14, 14), 3, 3)
        p.setPen(QtGui.QPen(Qt.white, 2.2))
        p.drawLine(QtCore.QPointF(18.5, 18.5), QtCore.QPointF(25.5, 25.5))
        p.drawLine(QtCore.QPointF(25.5, 18.5), QtCore.QPointF(18.5, 25.5))
    else:
        p.setPen(QtGui.QPen(Qt.white, 1.2))
        p.setBrush(accent)
        p.drawEllipse(QtCore.QPointF(22, 22), 7.5, 7.5)
        p.setPen(Qt.white)
        font = p.font()
        font.setPixelSize(11)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QtCore.QRectF(14.5, 14.5, 15, 15), Qt.AlignCenter, state)
    if op is not None:  # IngeTrazo's _op_mark: strokes on a dark tile (a font glyph blurs at this size)
        p.setPen(QtGui.QPen(Qt.white, 1.0))
        p.setBrush(QtGui.QColor(40, 44, 52))
        p.drawRoundedRect(QtCore.QRectF(17, 1, 12, 12), 3, 3)
        pen = QtGui.QPen(Qt.white, 1.8)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if op == "intersect":
            arch = QtGui.QPainterPath()
            arch.moveTo(19.8, 10.5)
            arch.lineTo(19.8, 7.0)
            arch.arcTo(QtCore.QRectF(19.8, 3.8, 6.4, 6.4), 180.0, -180.0)
            arch.lineTo(26.2, 10.5)
            p.drawPath(arch)
        else:
            p.drawLine(QtCore.QPointF(19.5, 7.0), QtCore.QPointF(26.5, 7.0))
            if op == "union":
                p.drawLine(QtCore.QPointF(23.0, 3.5), QtCore.QPointF(23.0, 10.5))
    p.end()
    cur = QtGui.QCursor(pm, 1, 1)
    _cursors[key] = cur
    return cur


class IngeSolid:
    _ig_sol: dict = {}  # {"first": item or None, "back": op that ran on the selection}
    _ig_sol_badge = "no"
    _ig_sol_memo = None  # ((project, revision), {item: is a solid})

    def _install_inge_solid(self) -> tuple:
        from .. import gui as _gui

        from . import tray as _tray

        _gui.STEP_HINTS.update({mode: words[0] for mode, words in HINTS.items()})
        _gui.STEP_HINTS[SPLIT_MODE] = "Select solids first: a cut plane goes through them."
        _tray.INSTRUCTOR[SPLIT_MODE] = (
            "Put a plane through the selected solids; place it, then split them in two along it.",
            ["Select the solids to cut, then pick Split with Plane: a cut plane goes through them.",
             "Place it with Move or Rotate.", f"Right-click it \u25b8 {SPLIT_WORD}, or press Enter."],
            ["A model that is one flat face works as a cut plane too",
             "Split at the Section Plane: cuts along the active section plane"])
        self._ig_sol = {}
        return [], {}

    # ---- what a solid is
    def _ig_sol_item_at(self, x, y):
        """The Solid Tools item under the mouse: ("b" / "m", id), or ("g", id) for a thing in a group; or None."""
        thing = self._hit_thing(self._model_hit(x, y))
        if thing is None:
            return None
        kind, iid = thing
        gid = self._group_target(kind, iid) if self.project.groups else None
        return ("g", gid) if gid is not None else (kind[0], int(iid))

    def _ig_is_solid(self, item) -> bool:
        """Remembered until the project changes: the hover asks on every move."""
        prj = self.project
        key = (id(prj), getattr(prj, "_rev", None))
        if self._ig_sol_memo is None or self._ig_sol_memo[0] != key:
            self._ig_sol_memo = (key, {})
        memo = self._ig_sol_memo[1]
        if item not in memo:
            memo[item] = self._ig_solid_check(item)
        return memo[item]

    def _ig_solid_check(self, item) -> bool:
        prj = self.project
        kind, iid = item
        if kind == "b":
            return prj.building(iid) is not None
        if kind == "m":
            m = prj.model(iid)
            if m is None:
                return False
            V, F = so.mesh_of_model(m)[:2]
            return len(F) > 0 and so._closed(V, F)
        if kind == "g" and prj.group(iid) is not None:
            bids, mids = prj.group_items(iid)
            return bool(bids or mids) and all(self._ig_solid_check(("b", i)) for i in bids) and all(
                self._ig_solid_check(("m", i)) for i in mids)
        return False

    # ---- small helpers
    def _ig_sol_flash(self, text, ms):
        self.statusBar().showMessage(text, ms)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(text)

    def _ig_sol_select(self, items):
        bids, mids = set(), set()
        for kind, iid in items:
            if kind == "b":
                bids.add(iid)
            elif kind == "m":
                mids.add(iid)
            else:
                b, m = self.project.group_items(iid)
                bids |= set(b)
                mids |= set(m)
        self._set_selection(bids, mids)
        self.plotter.render()

    def _ig_sol_badge_set(self, badge):
        if badge != self._ig_sol_badge:
            self._ig_sol_badge = badge
            self._tool_cursor_apply()

    def _ig_sol_step(self, mode):
        """The hint for where *mode* stands: before the first pick, or after it."""
        if mode in HINTS:
            self._hint(HINTS[mode][0 if self._ig_sol.get("first") is None else 1])

    # ---- the tool is picked
    def run_solid_op(self, op, first=None, second=None):
        """Tools > Solid Tools > *op*: runs at once on a selection of solids that it can take (then Select), else
        waits for the clicks. With *first* and *second* given it runs on those (as before)."""
        if first is not None and second is not None:
            return super().run_solid_op(op, first, second)
        picked = self._solid_items()
        solid = [it for it in picked if self._ig_is_solid(it)]
        runs = (op in ("union", "shell", "intersect") and len(solid) >= 2) or (op == "split" and len(solid) == 2)
        if runs and len(solid) == len(picked):
            self._ig_sol = {"first": None, "back": op}
            if op == "shell" or len(solid) > 2:
                got = self._do_solid(op, items=solid)
            else:
                got = self._do_solid(op, *solid)
            return got  # done (then Select), working on a helper thread, or refused (then the clicks)
        self._ig_sol_badge = "no"
        self.set_mode(f"solid_{op}")
        self._ext_state = {"mode": f"solid_{op}", "picked": []}
        self._ig_sol = {"first": None}
        if picked and op in ("subtract", "trim"):
            self._ig_sol_flash(ORDER, 4000)
        self._set_selection(set(), set())
        self.plotter.render()
        self._ig_sol_step(f"solid_{op}")
        return None

    # ---- the clicks
    def _solid_click(self, x, y) -> bool:
        if getattr(self, "click_mode", None) in MODES:
            return self.solid_pick(self._ig_sol_item_at(x, y))  # empty space: nothing, silently
        return super()._solid_click(x, y)

    def solid_pick(self, item) -> bool:
        """A click of a Solid Tools mode on *item*: the first pick waits (selected), the second runs it."""
        mode = getattr(self, "click_mode", None)
        if mode not in MODES:
            return super().solid_pick(item)
        op = mode[len("solid_"):]
        st = self._ig_sol
        first = st.get("first")
        if first is not None and not self._ig_solid_check(first):  # gone since (an undo): start again
            st["first"] = first = None
        if item is None or item == first:
            return False
        if not self._ig_is_solid(item):
            self._ig_sol_flash(ERRORS["not a solid"], 4000)
            return False
        self._ig_sol_badge_set("no")
        if first is None:
            st["first"] = item
            self._ig_sol_select([item])
            self._ig_sol_step(mode)
            return True
        st.pop("back", None)
        got = self._do_solid(op, items=[first, item]) if op == "shell" else self._do_solid(op, first, item)
        return got is not False

    def _solid_done(self, op, out):
        super()._solid_done(op, out)
        st = self._ig_sol
        if st.get("back") == op:  # it ran on the selection: back to Select
            self._ig_sol = {}
            self.set_mode("select")
            return
        mode = getattr(self, "click_mode", None)
        if mode not in MODES:
            return
        made = [("b", i) for i in out["buildings"]] + [("m", i) for i in out["models"]]
        st["first"] = made[0] if made and op in CHAINS else None  # Union and Outer Shell: keep adding to it
        self._ig_sol_step(mode)

    def _solid_failed(self, op, text):
        words = ig_words(text)
        super()._solid_failed(op, words)
        self.statusBar().showMessage(words, 5000)
        st = self._ig_sol
        back = st.get("back") == op
        st.clear()
        self._set_selection(set(), set())
        self.plotter.render()
        if back and getattr(self, "click_mode", None) != f"solid_{op}":  # it ran on the selection: now the clicks
            self.set_mode(f"solid_{op}")
            self._ext_state = {"mode": f"solid_{op}", "picked": []}
        self._ig_sol_step(getattr(self, "click_mode", None))

    # ---- Esc, the hover and the pointer
    def escape_pressed(self):
        mode = getattr(self, "click_mode", None)
        if mode in MODES and self._ig_sol.get("first") is not None:
            self._ig_sol = {}
            self._set_selection(set(), set())
            self.plotter.render()
            self._ig_sol_step(mode)
            return
        super().escape_pressed()

    def _ext_tools_mode_changed(self, mode):
        super()._ext_tools_mode_changed(mode)
        if mode not in MODES:
            self._ig_sol_badge = "no"
            if self._ig_sol.get("first") is not None:
                self._ig_sol = {}

    def _ext_tools_move(self, x, y) -> bool:
        if getattr(self, "click_mode", None) in MODES:
            item = self._ig_sol_item_at(x, y)
            first = self._ig_sol.get("first")
            ok = item is not None and item != first and self._ig_is_solid(item)
            self._ig_sol_badge_set(("1" if first is None else "2") if ok else "no")
            return True
        return super()._ext_tools_move(x, y)

    def _own_tool_cursor(self, mode):
        """ToolCursors asks this first: the Solid Tools' pointer shows the pick a click would be."""
        return solid_cursor(self._ig_sol_badge) if mode in MODES else None

    # ---- Split with Plane
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode == SPLIT_MODE:  # the tool takes no clicks: it acts once set_mode is done, then Select or Move
            QtCore.QTimer.singleShot(0, self, self._ig_split_go)

    def _ig_split_go(self):
        if getattr(self, "click_mode", None) == SPLIT_MODE:
            self.split_plane_tool()

    def _ig_points(self, item):
        prj = self.project
        kind, iid = item
        if kind == "b":
            return so.mesh_of_building(prj.building(iid))[0]
        if kind == "m":
            return so.mesh_of_model(prj.model(iid))[0]
        bids, mids = prj.group_items(iid)
        return np.vstack([self._ig_points(("b", i)) for i in bids] + [self._ig_points(("m", i)) for i in mids])

    def _ig_plane_of(self, mid):
        m = self.project.model(mid)
        return None if m is None else plane_of(*so.mesh_of_model(m)[:2])

    def _ig_selected_cut_plane(self):
        """The model in the selection to split with: a cut plane this tool made, or the one thing selected when it is
        a single flat face; else None."""
        bids, mids = self._selection()
        marked = [i for i in mids if getattr(self.project.model(i), "source", "") == CUT_SOURCE]
        if marked:
            return marked[0]
        if not bids and len(mids) == 1 and self._ig_plane_of(mids[0]) is not None:
            return mids[0]
        return None

    def split_plane_tool(self):
        """Tools > Split with Plane: split along the selected cut plane, else put one through the selected solids."""
        plane = self._ig_selected_cut_plane()
        if plane is not None:
            others = [it for it in self._solid_items() if it != ("m", plane) and self._ig_is_solid(it)]
            self.set_mode("select")
            return self.split_with_plane(plane, others or None)
        picked = self._solid_items()
        solid = [it for it in picked if self._ig_is_solid(it)]
        if not solid:
            self.set_mode("select")
            self._ig_sol_flash(ERRORS["not a solid"] if picked else SELECT_FIRST, 5000)
            return False
        pts = np.vstack([self._ig_points(it) for it in solid])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        c = (lo + hi) / 2.0
        half = np.maximum((hi - lo) / 2.0 * CUT_MARGIN, 0.05)
        x0, x1, y0, y1, z = c[0] - half[0], c[0] + half[0], c[1] - half[1], c[1] + half[1], float(c[2])
        from ..loaders import MeshPart

        quad = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
        prj = self.project
        prj.checkpoint()  # one undo step: the plane comes in
        m = prj._add_geo_model(CUT_NAME, [MeshPart(vertices=quad, faces=np.array([[0, 1, 2], [0, 2, 3]], np.int64),
                                                   color=CUT_COLOR, name=CUT_NAME)], CUT_SOURCE)
        self.set_mode("movebld")
        self._after_model_change()
        self._set_selection(set(), {m.id})
        self.plotter.render()
        self._ig_sol_flash(PLACE, 8000)
        return True

    def split_with_plane(self, plane, targets=None) -> bool:
        """Cut the solids the plane model *plane* goes through (or *targets*, Solid Tools items) in two along it, the
        plane going away: one undo step. False, saying why, when it can't."""
        from .. import batch5 as b5

        prj = self.project
        got = self._ig_plane_of(plane)
        if got is None:
            self._ig_sol_flash(NOT_PLANE, 5000)
            return False
        origin, normal, outline = got
        if not targets:
            lb, lm = prj.locked_items()
            hid_b, hid_m = set(getattr(self, "hidden_ids", ())), set(getattr(self, "hidden_models", ()))
            cands = [("b", b.id) for b in prj.buildings if b.id not in lb | hid_b]
            cands += [("m", m.id) for m in prj.models if m.id != plane and m.id not in lm | hid_m]
            targets = [it for it in cands if crosses(self._ig_points(it), origin, normal, outline)
                       and self._ig_is_solid(it)]
        if not targets:
            self._ig_sol_flash(NO_CUT, 5000)
            return False
        bids, mids = set(), set()
        for kind, iid in targets:
            if kind == "g":
                gb, gm = prj.group_items(iid)
                bids |= set(gb)
                mids |= set(gm)
            else:
                (bids if kind == "b" else mids).add(iid)
        steps = len(prj._undo)
        try:
            with so._OneStep(prj):
                out = b5.split_by_plane(prj, bids, mids, origin, normal)
                prj.remove_models([plane])
        except ValueError as e:
            if len(prj._undo) > steps:  # nothing changed: no empty undo step
                prj._undo.pop()
            text = str(e)
            self._ig_sol_flash(NO_CUT if "doesn't go through" in text else ig_words(text), 5000)
            return False
        self._after_model_change(select=list(out["buildings"]))
        self._set_selection(set(out["buildings"]), set(out["models"]))
        self.plotter.render()
        self._ig_sol_flash(f"Split into {len(out['buildings']) + len(out['models'])} pieces (Ctrl+Z to undo)", 5000)
        return True

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        if getattr(self, "click_mode", None) not in ("select", "movebld", "rotatebld") or self._tool_busy():
            return False
        plane = self._ig_selected_cut_plane()
        if plane is None or getattr(self.project.model(plane), "source", "") != CUT_SOURCE:
            return False  # Enter splits with a plane this tool made (a flat face of one's own: right-click)
        others = [it for it in self._solid_items() if it != ("m", plane) and self._ig_is_solid(it)]
        self.set_mode("select")
        self.split_with_plane(plane, others or None)
        return True

    def _ext_context_items(self, menu):
        super()._ext_context_items(menu)
        plane = self._ig_selected_cut_plane()
        if plane is not None:
            others = [it for it in self._solid_items() if it != ("m", plane) and self._ig_is_solid(it)]
            menu.addSeparator()
            menu.addAction(SPLIT_WORD, lambda: self.split_with_plane(plane, others or None))

    def _sketch_after_render(self):
        super()._sketch_after_render()
        planes = {m.id for m in self.project.models if getattr(m, "source", "") == CUT_SOURCE}
        if planes:
            for actor, mid in zip(self.model_actors, getattr(self, "_model_mids", ())):
                if mid in planes:
                    actor.GetProperty().SetOpacity(CUT_OPACITY)
